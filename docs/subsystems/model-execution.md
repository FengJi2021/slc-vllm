# Model execution

Runs one scheduled batch through the model and samples the next tokens.
Source: [`dvllm/engine/run_model.py`](../../dvllm/engine/run_model.py),
[`dvllm/models/`](../../dvllm/models/), [`dvllm/layers/`](../../dvllm/layers/),
[`dvllm/utils/`](../../dvllm/utils/).

## RunModel

`RunModel.__init__` picks the device, sets the default dtype to the HF
config's `torch_dtype` (bf16 for Qwen3), builds the model, loads weights
(`utils/loader.py`), optionally packs eligible dense linear weights when
`Config.weight_bits` is 4 or 8, warms up (`warmup_model`, smaller on MPS), allocates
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
`cu_seqlens_k_host`, `context_lens_host` and `slot_mapping_host`. Input
preparation should supply these before converting its lists to device tensors.
Fallback attention otherwise copies each needed metadata tensor once per
context, then shares the host values and cache-write runs across layers.
Metadata and its tensors are immutable within a step; create a new context
when lengths or mappings change. CUDA flash/Triton paths keep using device
metadata, including graph capture.

Packed weights are an explicit experimental CPU/MPS mode. They preserve the
ordinary loader and its floating-point loading peak, exclude heads/shared
weights, and reconstruct a dense matrix on each linear forward. See
[quantization](../quantization.md) for storage, limits and verification.

## Model

`utils/model_registry.py:create_model` dispatches on the exact HF `model_type`.
`qwen3` keeps `Qwen3ForCausalLM_V2` in
[qwen3_v2.py](../../dvllm/models/qwen3_v2.py), whose forward path is
`Qwen3ForCausalLM_V2` → `Qwen3Model` → `TransfomerBlock.forward` →
`self.attn` (`layers.attention.Attention`). `qwen2` (including Qwen2.5),
`llama` and `gemma3_text` use `DenseForCausalLM` in
[dense.py](../../dvllm/models/dense.py), with HF parameter names and the same
paged cache contract. Unsupported architecture types and quantized configs
fail explicitly. Dense model loading currently requires tensor parallel size 1.
See [model coverage and validation](../models.md) for precise limits.

`compute_logits(hidden_states, indices=...)` selects flattened hidden rows
before projection and returns `[N, vocab_size]`. `all_tokens=True` returns one
logit row per flattened token. Omitting both options preserves the legacy
single-sequence runner behavior: only the last prefill row, and all decode
rows in its existing layout. Batched serving must select each sequence's last
query row explicitly.

Gemma3 local/global layers use separate RoPE frequencies, offset RMSNorm,
embedding scaling and extra residual norms. Its `WindowAttention` subclass
uses causal SDPA with local masks on every device; score softcapping uses an
explicit bounded query-chunk matrix. These layers do not use Flash Attention
or CUDA graphs. All global KV positions remain in the paged cache.

For the existing Qwen3 implementation,
On MPS, the block requests chunking when the flattened prefill length
exceeds `chunked_threshold` (4096 by default); `Attention` implements it in
`_fallback_chunked_prefill_sequence`, masking each query chunk against the
full key history. The normal MPS config caps context at 2048 tokens, so a
single request with that config does not reach the default threshold.

## Attention backends

| Device | Prefill | Decode | KV write |
| --- | --- | --- | --- |
| CUDA + flash-attn | `flash_attn_varlen_func` | `flash_attn_with_kvcache` | Triton `store_kvcache` |
| MPS / CPU | `F.scaled_dot_product_attention`, chunked for long prompts | SDPA over the gathered cache | Slice copy per contiguous slot run |

These backends live in [layers/attention.py](../../dvllm/layers/attention.py).
Without flash-attn, CUDA also uses the SDPA fallback; its KV write uses
Triton when available. The model's `_sdpa`, `_debug_sdpa` and
`_chunked_attention` helpers are outside the active forward path. A change
to one device path is checked against the others.

Fallback writes flatten the cache's page/offset dimensions and copy one slice
per contiguous run of slots. Don't replace this with `index_copy_`: on MPS it
rewrites the whole cache layer, which made decode 2-5x slower on Qwen3-0.6B. `slot_mapping == -1` means padding and never writes a
physical slot; nonnegative slots must be unique within the step. The cache
layout is contiguous `[num_blocks, block_size, num_kv_heads, head_dim]`.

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

[layers/sampler.py](../../dvllm/layers/sampler.py) consumes `[N, vocab]`
next-token logits and the corresponding sequences. Each sequence supplies
its own greedy (`temperature=0`), temperature, top-p, top-k, presence and
frequency settings. Penalties count completion history independently.
Prefill selects the last query hidden row for **each** sequence before the
vocabulary projection; incomplete chunks are not sampled. Decode projects
one hidden row per sequence. `run` returns one token or `None` per scheduled
sequence and always resets context, including on failure. Invalid cardinality
or nonfinite logits fail explicitly rather than generating a fallback token.
The server uses the same sampler; `RequestSampler` is a compatibility
adapter for older single-request verification tools.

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
2. Use HF parameter names or add a mapping in `utils/loader.py`. Loading
   validates every name and shape from safetensors headers before copying,
   then streams one tensor at a time into its destination. Qwen3's separate
   Q/K/V tensors copy directly into disjoint slices of its fused parameter;
   no checkpoint-sized tensor dictionary or merged copy is retained. Missing,
   unexpected, duplicate and mismatched tensors fail; tied aliases may be
   omitted but must agree if both are saved. Indexed shards are supported.
3. Register the exact `hf_config.model_type` in `utils/model_registry.py`.
   Add offline tiny HF prefill and paged decode parity cases in
   `test/test_models.py`, crossing physical cache blocks and any sliding window.
4. Make `test/parity.py` pass against HF transformers with the model's chat
   template, on CPU and MPS, and record its numbers in
   [benchmarks.md](../benchmarks.md).
