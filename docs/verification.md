# Local verification

CI has no Metal and runs one small model, so most evidence comes from runs on
a Mac. A result covers only the model, device and mode that ran.

| Question | Command |
| --- | --- |
| Is the output correct? | `uv run python test/parity.py --device mps` |
| Is it correct for the supported local checkpoints? | `uv run python tools/local_verify.py` |
| What are mlx-lm’s streaming timings on the same prompts? | `python test/reference_mlx.py --output mlx.json`, in an environment with mlx-lm |
| How does throughput change with batch size? | `uv run python test/benchmark.py --device mps` |
| What is the single-request engine latency? | `uv run python test/benchmark_latency.py --device mps --output result.json` |

## One job at a time

Scripts that load a model hold a lock on
`~/.cache/slc-vllm/verification.lock`, so parallel jobs don't share memory or
disturb each other's timings. A queued job waits until the lock is free. The
system releases the lock when its holder exits; never delete the file.

`test/server_smoke.py` talks to a server you start yourself and takes no lock.

## Parity

`test/parity.py` compares greedy tokens with HF transformers. The engine is
freed before HF loads, so both fit on a 16 GB machine. The first 16 tokens must
match; later ones may differ where bf16 rounding decides between two candidates.

Three inventory-recall prompts cover a decode page crossing, multi-page
prefill, and a history above 1,024 tokens. The last case requires at least
two generated tokens so it includes a decode step, not just prefill. All
their tokens must match even with `--min-match`. Both completions must repeat
the first inventory item; otherwise the case fails, because a corrupt first
block could go unnoticed.

| Option | What it checks |
| --- | --- |
| `--mode batch` | Different prompt lengths and sampling settings in one batch |
| `--mode prefix` | Each prompt cold, then again from the prefix cache |
| `--prefill-chunk-size N` | Prefill split into chunks of at most N tokens |
| `--logits` | Logits at every step with shared token history, within `--logit-atol` and `--logit-rtol`; missing scores fail |
| `--output FILE` | Writes the result, commits and machine as JSON |

An engine that lacks a requested feature exits with status 2, which is not a
pass. To check another checkout with these scripts, set `SLC_ENGINE_ROOT` to
its Git worktree root, not a subdirectory. Parity rejects a package that
resolves outside that checkout.

`tools/local_verify.py` runs serial parity for each model and device in
`config/verification.json`. It doesn't download models. The default matrix
contains Qwen3 checkpoints; it does not claim support for Qwen2.5. Each
invocation prints its fresh evidence directory and writes `summary.json` there.
Each model and device gets a separate JSON file; a crash without evidence is
recorded as failed in the summary, never as an older passing result.

The throughput benchmark includes every generated token in total tok/s. Its
separate decode rate excludes the first token produced by prefill.

`test/reference_mlx.py` reports streaming-generator timing, not a matched
engine-step comparison with `test/benchmark_latency.py`. MLX schedules the
next token before yielding the first token; the remaining-yield rate times
through iterator exhaustion and synchronization, including the final
lookahead. The JSON names those boundaries and records them under `timing`.
