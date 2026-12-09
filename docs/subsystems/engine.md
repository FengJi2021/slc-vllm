# Engine

Turns prompts into token sequences, one `step()` at a time. Source:
[`dvllm/engine/`](../../dvllm/engine/), config in
[`dvllm/config.py`](../../dvllm/config.py).

## Parts

- **`LLMEngine`** ([llm_engine.py](../../dvllm/engine/llm_engine.py)) builds
  the `Config`, the tokenizer, one `RunModel` and the `Scheduler`. Startup
  rejects `tensor_parallel_size` other than 1. `step()` asks the
  scheduler for a batch, runs it, and hands the sampled tokens back.
  `generate()` loops `step()` until every sequence finishes. `LLM` in
  [llm.py](../../dvllm/llm.py) is an alias. The generation config's EOS
  ID or list (including scalar `0`) takes precedence over the model config's
  EOS, and the tokenizer's EOS is also included.
- **`Sequence`** ([seq.py](../../dvllm/engine/seq.py)) holds prompt and
  completion tokens, status, sampling parameters, its block table and the
  exact number of computed KV tokens (`num_cached_tokens`).
  `num_scheduled_tokens` is the query length for the current engine call.
- **`Scheduler`** ([scheduler.py](../../dvllm/engine/scheduler.py)) bounds
  resident sequences by `max_num_seqs`, admits waiting requests each step,
  and returns homogeneous prefill or decode batches. `prefill_chunk_size=0`
  computes whole prompts; a positive value bounds each sequence's prefill
  chunk. `max_num_batched_tokens` bounds total query tokens per call and may
  be smaller than the model context. A ready decode batch runs after at
  most one prefill batch. Partial prefills append no generated token.
  A decode lacking a free page preempts a resident sequence, frees its
  pages, and later recomputes its full history.
- **`BlockManager`** ([block_manager.py](../../dvllm/engine/block_manager.py))
  owns physical page ids and reference counts. Prefix reuse is opt-in via
  `enable_prefix_cache=False` by default. Only computed full pages are
  published after a successful step; simultaneous initial prefills have
  distinct writable pages. Reuse always leaves a final query page to
  compute next-token logits. Partial pages are never shared. Finish,
  cancellation and model errors release pages through `Scheduler.abort`.

## KV cache sizing

`RunModel.allocate_kv_cache` sets `num_kvcache_blocks`: from free memory and
`gpu_memory_utilization` on CUDA; the configured value if one is given
(the server's `--kv-blocks`); else at most 4 blocks on MPS and 64 on CPU.
`Config.__post_init__` also caps MPS at `max_num_seqs=16`,
`max_num_batched_tokens=2048` and `max_model_len=2048`.
CUDA sizing subtracts current device use, the warmup's transient allocation
peak, and headroom of 5% of total VRAM capped at 1 GiB. If that leaves less
than one block, startup reports an insufficient-memory error. The sizing
arithmetic has mocked-memory tests; GPU allocation still needs CUDA
runtime validation.

## Opt-in serving paths

Batching (`max_num_seqs`), chunked prefill (`prefill_chunk_size`) and prefix
reuse (`enable_prefix_cache`) are off in the server by default. With
Qwen3-0.6B on CPU and MPS, batches of 2 and 4, 31- and 257-token chunks, and
prefix reuse match Hugging Face. Flash-attn has no runtime check yet.

## Verification

`test/parity.py` compares greedy tokens with HF transformers one sequence
at a time, including 250-, 773- and 1,300-token inventory-recall prompts.
Their answers depend on varied entries in the first block, so corrupting
early cache contents cannot be hidden by an unrelated counting question.
The shortest requires decode across a block boundary, the next prefills four
blocks, and the longest takes the history past 1,024 tokens. These cases do not validate batching or prefix reuse.

Greedy tokens alone are not a complete cache-write check.
`test/test_slot_mapping.py` verifies actual K/V storage in noncontiguous
physical pages and the last two/first two slots around a decode boundary.
It catches misplaced writes even when the greedy answer is unchanged.
`test/test_kv_cache.py` checks memory budgeting without GPU hardware. CI
runs these unit tests before model parity. `test/benchmark.py` measures a
single sequence by default; `--batch-sizes` measures larger batches.

`test/test_batching.py` checks mixed lengths, per-row sampling and penalties,
partial prefills at noncontiguous page boundaries, continuous admission,
EOS, preemption, prefix publication timing, cancellation, stop strings and
batch failure recovery. These deterministic checks do not replace checkpoint
parity on each device.
