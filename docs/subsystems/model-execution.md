# Model execution

Runs one scheduled batch through the model and samples the next tokens.
Source: [`dvllm/engine/run_model.py`](../../dvllm/engine/run_model.py),
[`dvllm/models/`](../../dvllm/models/), [`dvllm/layers/`](../../dvllm/layers/),
[`dvllm/utils/`](../../dvllm/utils/).

## RunModel

`RunModel.__init__` picks the device, sets the default dtype to the HF
config's `torch_dtype` (bf16 for Qwen3), builds the model, loads weights
(`utils/loader.py`), warms up (`warmup_model`, smaller on MPS), allocates
the KV cache, and on CUDA without `enforce_eager` captures CUDA graphs.

`run(seqs, is_prefill)`:

1. `prepare_prefill` / `prepare_decode` flatten the batch into `input_ids`,
   `positions`, `cu_seqlens_*`, `slot_mapping` (where each token's K/V goes
   in the cache), `context_lens` and `block_tables`, and store them in the
   global context (`utils/context.py`) that attention layers read.
2. `run_model` runs the model and computes logits (last position per
   sequence).
3. The sampler picks tokens (rank 0 only).

With `tensor_parallel_size > 1`, rank 0 sends each call to the other ranks
over shared memory (`write_shm` / `loop`).

`Context` may also receive the original host tuples as `cu_seqlens_q_host`,
`cu_seqlens_k_host`, `context_lens_host`, `slot_mapping_host` and
`block_tables_host`. Input preparation supplies host lengths and slots
before making device tensors. Production fallback decode still copies the
block table from device once per step; the context shares that host copy and
the resulting cache runs across layers.
Metadata and its tensors are immutable within a step; create a new context
when lengths or mappings change. CUDA flash/Triton paths keep using device
metadata, including graph capture.

## Model

The active model is `Qwen3ForCausalLM_V2` in
[qwen3_v2.py](../../dvllm/models/qwen3_v2.py). Its forward path is `Qwen3ForCausalLM_V2` → `Qwen3Model` →
`TransfomerBlock.forward` → `self.attn` (`layers.attention.Attention`).
On MPS, the block requests chunking when the flattened prefill length
exceeds `chunked_threshold` (4096 by default); `Attention` implements it in
`_fallback_chunked_prefill_sequence`, masking each query chunk against the
full key history. The normal MPS config caps context at 2048 tokens, so a
single request with that config does not reach the default threshold.

## Attention backends

| Device | Prefill | Decode | KV write |
| --- | --- | --- | --- |
| CUDA + flash-attn | `flash_attn_varlen_func` | `flash_attn_with_kvcache` | Triton `store_kvcache` |
| MPS / CPU | `F.scaled_dot_product_attention`, chunked for long prompts | SDPA over slices of the cache | Slice copy per contiguous slot run |

These backends live in [layers/attention.py](../../dvllm/layers/attention.py).
Without flash-attn, CUDA also uses the SDPA fallback; its KV write uses
Triton when available. The model's `_sdpa`, `_debug_sdpa` and
`_chunked_attention` helpers are outside the active forward path. A change
to one device path is checked against the others.

Fallback writes flatten the cache's page/offset dimensions and copy one slice
per contiguous run of slots. Don't replace this with `index_copy_`: on MPS it
rewrites the whole cache layer, which made decode several times slower on Qwen3-0.6B. `slot_mapping == -1` means padding and never writes a
physical slot; nonnegative slots must be unique within the step. The fallback rejects a slot outside either cache before writing
any rows. The cache
layout is contiguous `[num_blocks, block_size, num_kv_heads, head_dim]`.

Fallback decode reads each history as slices of neighbouring pages
(`Context.history_runs`), because freed pages are reused in reverse order and
a history is rarely one run. Pages required by the history must be within
both caches; unused padding entries do not count. Block tables and context
lengths must each have one entry per decode query. Query heads that share a KV head are passed to
SDPA as extra query rows, so KV heads are never repeated. This works only for
a single unmasked token; prefill still repeats them.

For prefill, `cu_seqlens_q` counts fresh queries and `cu_seqlens_k` counts
full histories through the current scheduled suffix. Their per-sequence
length difference is the absolute query offset. When that difference is
positive, attention gathers the full history through `block_tables`, including
partial and noncontiguous pages, after writing fresh K/V. Each query chunk
uses an offset causal mask against its allowed history; plain unequal-length
`is_causal=True` SDPA would align queries to the beginning of the history.
Sequences in a flattened batch never attend to one another. Fresh prefill
uses projected K/V directly, including cache-free warmup.

Paged CUDA flash-prefill receives rank-four cache K/V, rather than fresh
projected rows. It is selected only when the installed varlen function
exposes `block_table` and the page size is a multiple of 256; otherwise
prefill uses SDPA. CPU interface mocks cover this dispatch, but CUDA kernel
correctness still requires parity on CUDA hardware.

`test/test_attention.py` compares tiny dense references with paged prefix,
chunked prefill, decode and masked physical writes. Run with
`DVLLM_TEST_DEVICE=mps` for local Metal checks. `test/profile_attention.py`
compares warm cache-write and decode-attention timings with a named baseline
commit, including metadata preparation once per simulated step. These
microbenchmarks do not establish end-to-end throughput, TTFT or memory gains.

## Sampling

[layers/sampler.py](../../dvllm/layers/sampler.py): temperature +
Gumbel-max, one temperature for the whole batch, and greedy isn't allowed
(`SParams` asserts `temperature > 1e-10`). The server replaces it with
`RequestSampler` (greedy, top-p, top-k, penalties) for one sequence.

## Debugging numerics

When output is nonsense or NaN:

1. Run `test/parity.py` to confirm the model diverges from the reference,
   and on which prompt.
2. Enable the existing NaN/Inf checks on selected layers, keeping the
   complete output and exit status:

   ```shell
   DV_DEBUG_LAYERS="0-5" uv run python test/parity.py --device mps
   ```

   `TransfomerBlock.forward` checks its input hidden states and projected
   `q`, `k`, `v` before Q/K normalization. It logs errors when those tensors
   contain NaN/Inf. A clean log does not establish numerical correctness:
   these checks do not measure attention scores, ranges, or finite output
   drift. Move the selected range deeper to narrow down a nonfinite tensor.
   For score or cache diagnostics, instrument `Attention.forward` and its
   active fallback helpers; `_debug_sdpa` is not called by this path.
3. Compare with float32 on CPU or MPS. In a temporary local edit to
   `RunModel.__init__`, set `hf_config.torch_dtype = torch.float32`
   immediately before the existing
   `torch.set_default_dtype(hf_config.torch_dtype)` call. This makes the
   model initialization and `allocate_kv_cache` both use float32; changing
   only the PyTorch default leaves the cache at the checkpoint dtype and
   crashes decode. Run `test/parity.py` again on the same device: it loads
   the HF reference with the engine model's dtype. Check that the model
   parameters and `model_runner.kv_cache.dtype` are both float32, then
   revert the temporary edit after diagnosis. Float32 uses more memory.

   If float32 behaves better, investigate precision, scaling and dtype
   conversions; this comparison alone does not rule out a logic bug. SDPA
   uses a stable softmax, so a large raw score alone does not prove that
   attention overflowed.
4. `tools/get_params.py` lists the checkpoint's weight names and shapes, to
   check them against the model's parameters.

## Adding a model

1. Add `dvllm/models/<name>.py` with a `...ForCausalLM` exposing
   `forward(input_ids, positions)` and `compute_logits`, built from
   `dvllm/layers/` so it uses the paged KV cache through the context.
2. Map its weights in `utils/loader.py` (`load_model` merges HF's separate
   `q_proj`/`k_proj`/`v_proj` into `qkv_proj` by name; a model with other
   names or fused layers needs its own mapping).
3. Select it in `RunModel.__init__`. Today `Qwen3ForCausalLM_V2` is
   hard-coded there; the first new model adds a dispatch on
   `hf_config.model_type`.
4. Make `test/parity.py` pass against HF transformers with the model's chat
   template, on CPU and MPS, and record its numbers in
   [benchmarks.md](../benchmarks.md).
