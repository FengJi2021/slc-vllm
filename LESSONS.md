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

**Validate config options that change model numerics.**
- PR #7 accepted Qwen3 sliding-window configs but built full attention in
  every layer, so a valid checkpoint could silently disagree with HF.
- Check resolved `layer_types`, not just window flags or sizes: those fields
  can be set even when every layer uses full attention. Test both cases.
- A later review found that Qwen3 accepted GELU but used SiLU. Reject config
  options a fixed implementation cannot honor, and test the supported default.
- Seen 2× (PR #7).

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
- Multi-sequence prefill samples only the last position of the flattened
  batch; the built-in `Sampler` applies one temperature to the whole batch
  (`dvllm/server/worker.py` docstring). Until PR #5, non-CUDA prefill also
  ignored prefix-cached blocks. The server serializes requests to stay
  correct.
- Test batch sizes 1 and >1, with different prompt lengths and sampling
  settings per sequence, and a shared prefix.
- Seen 1×.

## Memory

**Size warmup and the KV cache for the device that runs it.**
- Warmup with the CUDA-sized batch ran out of memory on MPS (964ac08); MPS
  now warms up with one sequence of at most 256 tokens
  (`RunModel.warmup_model`).
- Seen 1×.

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
