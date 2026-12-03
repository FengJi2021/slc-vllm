# Engine

Turns prompts into token sequences, one `step()` at a time. Source:
[`dvllm/engine/`](../../dvllm/engine/), config in
[`dvllm/config.py`](../../dvllm/config.py).

## Parts

- **`LLMEngine`** ([llm_engine.py](../../dvllm/engine/llm_engine.py)) builds
  the `Config`, the tokenizer, the `RunModel` (rank 0, plus spawned ranks for
  `tensor_parallel_size > 1`) and the `Scheduler`. `step()` asks the
  scheduler for a batch, runs it, and hands the sampled tokens back.
  `generate()` loops `step()` until every sequence finishes. `LLM` in
  [llm.py](../../dvllm/llm.py) is an alias.
- **`Sequence`** ([seq.py](../../dvllm/engine/seq.py)) holds prompt and
  completion tokens, status, sampling parameters, its block table and the
  exact number of computed KV tokens (`num_cached_tokens`).
  `num_scheduled_tokens` is the query length for the current engine call.
  Full token history survives serialization so a preempted TP sequence can
  prefill its completion again.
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

## Experimental serving paths

The server defaults to one active request, unchunked prefill, and no prefix
reuse. Batching, chunking and prefix reuse are explicit opt-ins while their
checkpoint/device acceptance matrix is being completed. CUDA runtime
validation is required separately; CPU/MPS evidence does not establish
flash-attn or tensor-parallel correctness.

## Verification

`test/parity.py` compares greedy tokens with HF transformers one sequence
at a time, including 250-token and 773-token inventory-recall prompts.
Their answers depend on varied entries in the first block, so corrupting
early cache contents cannot be hidden by an unrelated counting question.
The shorter case requires decode across a block boundary; the longer one
prefills four blocks. These cases do not validate batching or prefix reuse.

Greedy tokens alone are not a complete cache-write check.
`test/test_slot_mapping.py` verifies actual K/V storage in noncontiguous
physical pages and the last two/first two slots around a decode boundary.
It catches misplaced writes even when the greedy answer is unchanged.
`test/test_kv_cache.py` checks memory budgeting without GPU hardware. CI
runs these unit tests before model parity. `test/benchmark.py` measures a
single sequence by default; larger batches are labelled unvalidated.

`test/test_batching.py` checks mixed lengths, per-row sampling and penalties,
partial prefills at noncontiguous page boundaries, continuous admission,
EOS, preemption, prefix publication timing, cancellation, stop strings and
batch failure recovery. These deterministic checks do not replace checkpoint
parity on each device.
