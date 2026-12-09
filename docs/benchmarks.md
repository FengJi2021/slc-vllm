# Benchmarks

Where dvllm stands against the official [mlx-lm](https://github.com/ml-explore/mlx-lm)
on the same Mac and model. Update this page when a change moves a headline
number, in the same PR.

## How to measure

Warm runs only (exclude model load and the first iteration), same model
weights and dtype, nothing else heavy running on the machine.

**dvllm, engine only** (prefill and decode tok/s, batch size 1):

```shell
uv run python test/benchmark.py --device mps --batch-sizes 1 --trials 3 --max-tokens 128
```

The default is one sequence, with prefix hashes cleared between trials.
Explicit larger batch sizes are diagnostic only: batched prefill and
sampling have known correctness limits. The benchmark labels those rows
`UNVALIDATED`; do not use them as serving-throughput or speedup claims.

**dvllm, through the server** (TTFT and decode tok/s for one request, as a
client sees it):

```shell
uv run slc-server --model ~/huggingface/Qwen3-0.6B &
uv run python test/server_smoke.py      # the [stream] line prints ttft and decode tok/s
```

**mlx-lm reference** (in its own environment, not this repo's):

```shell
uvx --from mlx-lm mlx_lm.generate --model Qwen/Qwen3-0.6B \
  --prompt "Explain what a KV cache is in about 100 words." --max-tokens 160
# prints prompt tok/s, generation tok/s and peak memory
```

mlx-lm uses its own bf16 conversion of the weights; note the exact model id.

## Results

Qwen3-0.6B, bf16, batch size 1. Fill a row per machine; keep old rows when a
number moves so the trend stays visible.

| Date | Commit | Machine | Engine | Prompt tokens | TTFT (s) | Prefill tok/s | Decode tok/s | Peak mem |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-10-08 | 9cdee86 | Mac mini M4 16 GB | dvllm (server, MPS) | short | 0.1–0.3 | | 21–24 | |
| 2026-10-08 | 9cdee86 | Mac mini M4 16 GB | dvllm (server, MPS) | ~1500 | ~3.8 | | 21–24 | |
| 2026-12-03 | e1e2c88 | Mac mini M4 16 GB | dvllm (engine, MPS) | 128 | 0.081 | 1605 | 27.8 | 2.36 GB |
| 2026-12-03 | e1e2c88 | Mac mini M4 16 GB | dvllm (engine, MPS) | 512 | 0.244 | 2099 | 20.5 | 2.40 GB |
| 2026-12-03 | e1e2c88 | Mac mini M4 16 GB | dvllm (engine, MPS) | 1536 | 0.986 | 1558 | 12.6 | 2.76 GB |
| 2026-12-03 | 1fe5b9c | Mac mini M4 16 GB | dvllm (engine, MPS) | 128 | 0.083 | 1550 | 31.8 | 2.36 GB |
| 2026-12-03 | 1fe5b9c | Mac mini M4 16 GB | dvllm (engine, MPS) | 512 | 0.242 | 2112 | 30.5 | 2.40 GB |
| 2026-12-03 | 1fe5b9c | Mac mini M4 16 GB | dvllm (engine, MPS) | 1536 | 0.968 | 1588 | 24.0 | 2.76 GB |
| 2026-12-04 | 964d8b0 | Mac mini M4 16 GB | dvllm (engine, MPS) | 128 | 0.413 | 311 | 20.2 | 2.36 GB |
| 2026-12-04 | 964d8b0 | Mac mini M4 16 GB | dvllm (engine, MPS) | 512 | 1.552 | 330 | 16.3 | 2.41 GB |
| 2026-12-04 | 964d8b0 | Mac mini M4 16 GB | dvllm (engine, MPS) | 1536 | 3.862 | 398 | 11.0 | 2.77 GB |
| 2026-12-04 | eccb5e9 (PR #5) | Mac mini M4 16 GB | dvllm (engine, MPS) | 128 | 0.071 | 1815 | 31.6 | 2.36 GB |
| 2026-12-04 | eccb5e9 (PR #5) | Mac mini M4 16 GB | dvllm (engine, MPS) | 512 | 0.231 | 2221 | 22.3 | 2.41 GB |
| 2026-12-04 | eccb5e9 (PR #5) | Mac mini M4 16 GB | dvllm (engine, MPS) | 1536 | 0.915 | 1678 | 12.9 | 2.85 GB |
| 2026-12-03 | mlx-lm 0.32.2 | Mac mini M4 16 GB | mlx-lm | 128 | 0.061 | 2110 | 77.3 | 1.39 GB |
| 2026-12-03 | mlx-lm 0.32.2 | Mac mini M4 16 GB | mlx-lm | 512 | 0.173 | 2964 | 73.4 | 1.60 GB |
| 2026-12-03 | mlx-lm 0.32.2 | Mac mini M4 16 GB | mlx-lm | 1536 | 0.507 | 3031 | 68.5 | 1.88 GB |

The December rows use the same checkpoint and exact prompt token ids: one
warmup, then the mean of three trials of 64 greedy tokens. The 2026-12-04 rows
average two such runs per commit, alternating between the commits. Run the dvllm rows
with `uv run python test/benchmark_latency.py --output result.json`; add
`--engine-root <checkout>` to measure another commit. TTFT excludes
tokenization and HTTP. Memory isn't comparable across engines: dvllm is
sampled Metal driver allocation, mlx-lm is its allocator's peak.

The e1e2c88 and 1fe5b9c rows are the mean of two alternating runs each, on a
machine with other work running (load average 4-6). Compare them with each
other, not the later PR #5 rows (which use different revisions). A separate
matched 128-token comparison of d32ddc0 and 1be35ee found 81.6 vs 85.4 ms
median TTFT and 28.37 vs 32.21 tok/s median decode. The baseline run medians
differed by 6.2 ms, so this does not establish a first-token regression.
See [the PR #9 follow-up](https://github.com/FengJi2021/slc-vllm/pull/9#issuecomment-7414603215)
for the run order, trial counts and latency spread.
