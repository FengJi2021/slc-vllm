# Local verification

CI has no Metal and runs one small model, so most evidence comes from runs on
a Mac. A result covers only the model, device and mode that ran.

| Question | Command |
| --- | --- |
| Is the output correct? | `uv run python test/parity.py --device mps` |
| Is it correct for every local checkpoint? | `uv run python tools/local_verify.py` |
| How fast is one request (headline numbers)? | `test/benchmark_latency.py`, added by PR #5 |
| How fast is mlx-lm on the same prompts? | `python test/reference_mlx.py --output mlx.json`, in an environment with mlx-lm |
| How does throughput change with batch size? | `uv run python test/benchmark.py --device mps` |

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

Two inventory-recall prompts cross KV-block boundaries, and all their tokens
must match. The reference has to
repeat the first inventory item within the compared tokens; otherwise the case
fails, because a corrupt first block could go unnoticed.

| Option | What it checks |
| --- | --- |
| `--mode batch` | Different prompt lengths and sampling settings in one batch |
| `--mode prefix` | Each prompt cold, then again from the prefix cache |
| `--prefill-chunk-size N` | Prefill split into chunks of at most N tokens |
| `--logits` | Logits as well as tokens, within `--logit-atol` and `--logit-rtol` |
| `--output FILE` | Writes the result, commits and machine as JSON |

An engine that lacks a requested feature exits with status 2, which is not a
pass. To check another checkout with these scripts, set `SLC_ENGINE_ROOT` to
its path.

`tools/local_verify.py` runs serial parity for each model and device in
`config/verification.json`. It doesn't download models.
