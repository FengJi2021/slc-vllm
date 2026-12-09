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
`--batch-sizes 1,2,4` adds batches; their decode tok/s is the total across
the batch.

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

### Concurrent requests

Qwen3-0.6B, bf16, Mac mini M4 16 GB (MPS), 2026-12-03, `feat/batched-serving`.
128-token prompts, 64 greedy tokens each, mean of three trials after one
warmup. Total tok/s counts all requests and includes prefill.

| Requests at once | Total tok/s | Time to finish all (s) |
| --- | --- | --- |
| 1 | 28.9 | 2.21 |
| 2 | 41.8 | 3.06 |
| 4 | 56.5 | 4.53 |
