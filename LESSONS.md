# Lessons from merged work

What earlier work got wrong, and the rule that would have caught it. Read
this before changing code. Each lesson is a rule, then why, then the
evidence (commit, file or issue). "Seen" counts the separate times it
happened; a lesson seen 3 times moves into
[docs/code-standards.md](docs/code-standards.md).

Add a lesson when a fix had to be fixed again, when a bug reached `main`, or
when a check would have caught a problem sooner. Keep each one short.

## Numerics

**Check a new attention path against a reference before reading anything
else into its output.**
- The chunked MPS attention ignored the KV history of earlier chunks, and the
  model produced nonsense until it was found layer by layer
  (`dvllm/models/qwen3_v2.py` `_chunked_attention`).
- `test/parity.py` now compares greedy tokens with HF transformers; run it
  first.
- Seen 1×.

**A precision experiment changes the model and KV cache together.**
- PR #1's original float32 recipe changed only the PyTorch default. The
  local review reproduced a decode crash: float32 queries met a bf16 KV
  cache, whose dtype comes from `hf_config.torch_dtype`.
- Set that HF config field before model initialization so both allocations
  agree. A better float32 result is evidence to investigate precision, not
  proof that the logic is correct. See
  [Debugging numerics](docs/subsystems/model-execution.md#debugging-numerics).
- Seen 1× (2026-11-28).

**On MPS, test prompts past 1,024 tokens.**
- With torch 2.9, Metal attention for a single query over 1,024 or more
  history tokens can return garbage. Nearby code decides whether it shows: an
  unrelated change to the norms and rotary layers made a 1,047-token prompt
  fail every time. Parity stopped at 773 tokens and passed.
- To reproduce on an M4: check out e1e2c88 (before the fix), set
  `TORCH_COMPILE_DISABLE=1`, and greedily decode a 1,011-token item list that
  ends "Repeat the first three items." on MPS. The text turns to garbage as
  the history reaches 1,024 tokens. With compiled layers it stays correct.
- Call `sdpa` in `dvllm/layers/attention.py`, which avoids that kernel, not
  `F.scaled_dot_product_attention`.
- Seen 1× (2026-12-04).

**Use an explicit missing-value check for token IDs.**
- The EOS config fallback treated scalar ID `0` as absent while accepting
  `[0]` (PR #8 review). Test both forms and fall back only on `None`.
- Seen 1× (2026-12-09).

## Cache coverage

**A paged-cache correctness gate must cross a block boundary.**
- PR #3's review truncated decode history to its first block. The old
  short-prompt parity suite still passed because no case needed a second
  block. `test/parity.py` now includes a 250-token prompt whose decode must
  cross the boundary and a 773-token prompt spanning four blocks.
- A follow-up review on the same day redirected prefill writes into the
  first block. Repeated filler plus a counting question still passed:
  the answer did not depend on the missing data. The cases now recall
  varied inventory items from the first block. Direct cache-write tests
  also check physical slots, because token parity can miss a decode-write
  error even with content-dependent prompts.
- Require generated tokens past the boundary; a reference that ends early
  must not silently count as coverage. Check both truncated reads and
  misplaced prefill/decode writes against the unmodified implementation.
- Seen 1× (2026-12-02).

## Batching

**A path that runs one sequence correctly isn't correct for a batch until a
batch is tested.**
- Multi-sequence prefill used to sample only the last position of the
  flattened batch, the built-in `Sampler` applied one temperature to the whole
  batch, and the non-CUDA prefill attention ignored prefix-cached blocks. The
  server served one request at a time until those were fixed.
- Test batch sizes 1 and >1, with different prompt lengths and sampling
  settings per sequence, and a shared prefix.
- Seen 1×.

**Publish reusable prefix pages only after their KV is computed.**
- Allocating a full block used to publish its hash before prefill ran. A
  second arrival in the same batch could then read unwritten KV; chunking
  made the uncomputed interval span multiple steps. Publish full computed
  pages in postprocess, keep partial pages private, and leave a final query
  for logits even when an entire prompt matches. The deterministic batching
  tests check simultaneous prefixes and publication after a partial prefill.
- Seen 1× (2026-12-03).

**Compare logits in float32 before calling a bf16 token mismatch a bug, or
rounding.**
- Chunked and batched MPS runs picked different tokens than the serial run on
  one prompt. Following the same tokens in every mode, the float32 logits
  agreed with Hugging Face to 1e-4 and the choices were identical. In bf16 the
  serial run also changed tokens, only where the top two candidates were about
  0.1 apart.
- Seen 1× (2026-12-03).

## Memory

**Size warmup and the KV cache for the device that runs it.**
- Warmup with the CUDA-sized batch ran out of memory on MPS (964ac08); MPS
  now warms up with one sequence of at most 256 tokens
  (`RunModel.warmup_model`).
- The same batch took over 3 minutes on a CPU-only machine and timed out
  PR #8's CI. A Mac with a GPU hid it. CPU now warms up like MPS.
- Seen 2× (latest 2026-12-04).

## Performance

**Profile a hot path at its real tensor sizes, then confirm end to end.**
- PR #5 first replaced the per-token KV write with `index_copy_`. A toy-sized
  microbenchmark showed 3.5x faster writes, but Qwen3-0.6B decoded several
  times slower: on MPS `index_copy_` rewrites the whole cache layer on each call.
- `test/profile_attention.py` now uses the real cache shape and dtype;
  `test/benchmark_latency.py` measures the full engine.
- Seen 1× (2026-12-03).

## Code paths nobody runs

**A path CI never runs is assumed broken.**
- `LLMEngine` started tensor-parallel workers with `target=ModelRunner`, a
  name that didn't exist, so `tensor_parallel_size > 1` crashed. The fatal
  lint in CI (`flake8 --select=E9,F63,F7,F82`) catches undefined names now.
- Seen 1×.
