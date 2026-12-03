# Local verification

A feature is accepted only for the model, dtype, device and configuration
actually exercised. A timing result does not certify correctness. The local
harness records the machine, engine and harness commits, dirty-tree state,
command, configuration, package versions, status and per-case evidence as JSON.
Keep these detailed files local; summarize relevant results in the PR.

## One resource slot

All model-loading, CPU, MPS and reference jobs use an exclusive `fcntl.flock`
on `~/.cache/slc-vllm/verification.lock`. The file is persistent: never remove
it to release a job. Kernel descriptor cleanup releases ownership when a
process exits. Unit tests use temporary locks and mocked model execution.

`tools/local_verify.py` owns one slot for an entire matrix and executes each
job in a separate process, in order. It passes the open lock descriptor with
`pass_fds` and `SLC_VERIFICATION_LOCK_FD`; nested harnesses verify its inode and
reuse ownership. Setting the environment variable without an inherited open
descriptor does not bypass the lock. A timeout terminates the child's process
group before the next job begins. Do not wrap a harness in a separately held
lock unless you also propagate that descriptor.

```shell
# Generate a small matrix without loading any weights or downloading anything.
uv run python test/model_matrix.py \
  --models ~/huggingface/Qwen3-0.6B \
  --devices cpu mps --modes serial --output /tmp/slc-matrix.json
uv run python tools/local_verify.py \
  --manifest /tmp/slc-matrix.json --output /tmp/slc-evidence/matrix.json
```

The checked-in `config/verification.json` lists the first checkpoint milestone:
Qwen3 0.6B and 1.7B, Qwen2.5 0.5B on CPU/MPS, then local Llama and Gemma tiny
fixtures or accessible checkpoints. Llama and Gemma entries are explicitly
unsupported until a concrete local fixture and architecture checks are supplied.
Gated checkpoints require access arranged outside this runner. The full manifest
therefore fails until every requested entry is supported and passes; it never
silently turns missing coverage into success.

Each job specifies a wall-clock timeout and optional minimum physical RAM in
GiB. This is a coarse admission threshold, not a promise of free memory. Choose
budgets for the checkpoint, dtype and KV cache; run no unrelated heavy workload.
Model paths must already exist locally. The runner does not download weights,
change engine configuration implicitly, or delete another job's state.

## Parity and numerical evidence

```shell
uv run python test/parity.py --model ~/huggingface/Qwen3-0.6B \
  --device mps --output /tmp/slc-evidence/parity.json
uv run python test/parity.py --device cpu --logits \
  --logit-atol 0.1 --logit-rtol 0.02 --output /tmp/slc-evidence/logits.json
```

The tokenizer's native chat template is used without a model-specific wrapper.
A tokenizer without a chat template receives plain text with its normal special
tokens. Cache-boundary cases keep exact 250- and 773-token inputs, constructed
from varied inventory content so early KV history matters. The 250-token case
must generate at least eight tokens to read the next block. Early reference EOS
does not satisfy boundary coverage.

The engine finishes and unregisters its retaining `atexit` callback before HF
loads. Only token IDs and optional CPU logit snapshots survive. HF uses the
engine's dtype and CPU by default; `--reference-device mps` or `cuda` changes
that explicitly. The two checkpoints and their KV caches are never deliberately
resident together. Each matrix job exits before the next model is loaded.

Default parity requires the complete reference generation to match, including
length. `--min-match` retains a weaker diagnostic prefix threshold; using it
must be disclosed and never excuses a missed cache boundary. Logit checking
compares every available next-token distribution while both runs have the same
history, including the first divergent prediction. It reports finite values,
maximum/mean absolute error and the reference top-two margin. Configured
absolute/relative tolerances determine numerical acceptance; matching argmax
alone does not pass a logit test. Tolerances need calibration for each device
and dtype and are not a universal model-coverage guarantee.

Feature checks are explicit and fail with status `unsupported` and exit 2 if
the checkout lacks their required interfaces or execution evidence:

```shell
# Mixed prompt lengths; native per-sequence greedy/top-k=1 settings.
uv run python test/parity.py --device mps --mode batch --output /tmp/batch.json
# Each prompt cold then repeated warm; requires an observed prefix cache hit.
uv run python test/parity.py --device mps --mode prefix --output /tmp/prefix.json
# Checks the requested query bound, unchunked equivalence, and HF parity.
uv run python test/parity.py --device mps --prefill-chunk-size 128 \
  --output /tmp/chunk.json
```

Batch checking requires an observed multi-sequence engine call and compares
all sequences with serial output and HF. Different temperature values with
`top_k=1` make this comparison deterministic; stochastic sampling distribution
and penalties still need dedicated sampler tests. Prefix checking requires an
explicit `enable_prefix_cache` configuration field and a real hit; it compares
warm/cold output and HF. Chunk checking requires `prefill_chunk_size`, verifies
the actual per-sequence query bound and compares with a separate unchunked
engine run. Logit checking currently accepts serial mode only.

To verify an unmerged feature with the same harness, set
`SLC_ENGINE_ROOT=/absolute/path/to/feature-checkout`. Imports use that engine;
evidence records its commit separately from the harness commit. Both trees'
dirty states matter when interpreting local experimental results.

## Feature acceptance matrix

These are acceptance requirements and the state at the base of this work,
not declarations that pending implementation PRs passed. Record separate
CPU/MPS JSON for every checkpoint/configuration that changes a row.

| Feature | CPU gate | MPS gate | State / remaining evidence |
| --- | --- | --- | --- |
| Qwen3 0.6B serial bf16 | Complete HF tokens; block edges | Same | Existing baseline path; rerun improved harness for new changes |
| Qwen3 1.7B | Same, sequential checkpoint lifetime | Same, bounded KV allocation | First local checkpoint milestone; measurements required |
| Qwen2.5 0.5B | Dispatch + native/base tokenizer + HF | Same | Depends on architecture dispatch and local checkpoint |
| Llama / Gemma | Reproducible tiny fixture and HF | Same | Pending local fixtures; full gated checkpoints untested |
| Batched engine | Every sequence vs serial/HF, mixed lengths/settings | Same | Pending native per-sequence sampler/logit selection; exit 2 on base |
| Prefix reuse | Observed hit, warm vs cold + HF | Same | Pending cached-prefill attention/config; exit 2 on base |
| Chunked prefill | Actual chunk bound, unchunked + HF | Same | Pending scheduler/input offsets; exit 2 on base |
| Concurrent serving | HTTP stream/nonstream, stop, cancel, bounded TTFT | Same | Baseline queues requests; continuous acceptance requires observed overlap |
| Quantized weights | Explicit dtype/format reference and token checks | Same + memory/latency | Pending format-specific verifier; bf16 parity cannot certify int8/int4 |
| Larger / hybrid models | Model-specific architecture and reference | Same within memory | Later milestone; checkpoint size or model name never implies support |
| CUDA | Separate backend gates | n/a | Local CPU/MPS evidence does not certify flash-attn/Triton |

## Server load and cancellation

```shell
# Own startup, the complete client workload, and shutdown within one slot.
uv run python test/server_load.py --launch-model ~/huggingface/Qwen3-0.6B \
  --device mps --concurrency 4 --max-short-ttft 60 \
  --output /tmp/slc-evidence/server.json
# After continuous serving lands, require a short request to finish while a
# long request remains active. Choose a long-output budget that the model uses.
uv run python test/server_load.py --launch-model ~/huggingface/Qwen3-0.6B \
  --device mps --require-overlap --output /tmp/slc-evidence/continuous.json
```

`--server-arg=--flag --server-arg=value` passes extra launch options. Without
`--launch-model`, the client checks an already running, otherwise idle local
server while owning the slot. Do not separately start that server under a lock
that the client cannot inherit. Authentication uses `SLC_API_KEY` from the
environment and is omitted from evidence.

Checks use only HTTP behavior: greedy stream/nonstream text and usage equality,
SSE terminal events, a stop string selected from an observed baseline response,
stream disconnect after first output, recovery within a configured TTFT bound,
and short requests submitted after a long stream starts. Results include each
request's timings/counts and whether a short request finished before the long
one. Baseline FIFO serving can pass bounded liveness without claiming continuous
batching; `--require-overlap` makes observed overlap mandatory. This is one
finite load scenario, not a proof of starvation freedom under arbitrary load.
Model-generated text is excluded from evidence. Streaming decode rates use
usage tokens minus the first token, never SSE chunk counts.

## Benchmark comparison

See [benchmarks.md](benchmarks.md) for historical results and the exact latency
workload maintained by the attention performance track. The general benchmark
reports actual native-template lengths, model-runner prefill/decode durations,
full-step per-sequence TTFT and wall time, generated tokens by phase, dtype,
cache sizing, and memory scopes. It forces the requested output length with
`ignore_eos=True`, excludes at least one warmup, and retains every trial.
Decode throughput uses tokens appended during decode calls; prefill-produced
first tokens are counted separately. Larger batches remain `UNVALIDATED`
diagnostic measurements regardless of elapsed time.

```shell
uv run python test/benchmark.py --device mps --prompt-len 128 \
  --max-tokens 64 --trials 3 --kv-blocks 8 \
  --save-prompt /tmp/slc-evidence/prompt.json \
  --output /tmp/slc-evidence/engine.json
```

Prefix policy is explicit: `--prefix-cache cold` clears hashes before every
trial. `warm` requires explicit engine support and retained prefix state from
warmup; keep it separate from cold headline numbers. MPS end-of-run allocated
and driver bytes are snapshots, not peaks. Process peak RSS includes loading
and warmup. CUDA peak allocated bytes and MLX allocator peak have their own
scopes; do not compare unlike memory numbers as a reduction claim.

Run the official mlx-lm reference in a separate environment. Version 0.32.2
with MLX 0.32.5 was used to validate the generation API; keep exact versions in
an experiment's evidence. Installation is outside the measurement slot, and
model downloads/conversion are completed before timing.

```shell
uv venv /tmp/slc-mlx-env --python 3.12
uv pip install --python /tmp/slc-mlx-env/bin/python mlx-lm==0.32.2 mlx==0.32.5
/tmp/slc-mlx-env/bin/python test/reference_mlx.py \
  --model ~/huggingface/Qwen3-0.6B --prompt-ids /tmp/slc-evidence/prompt.json \
  --max-tokens 64 --trials 3 --output /tmp/slc-evidence/mlx.json
```

The reference uses the same local weights and exact prompt ID array, creates
a fresh KV cache per trial, generates a fixed count including EOS if emitted,
and excludes warmup. Both runners record a SHA-256 of prompt IDs for workload
identity. MLX `generate_step` yields materialized Python token IDs and pipelines
lookahead; the runner times first yield without synchronizing that extra work,
then synchronizes at completion. Retain the implementation/version when
comparing timing conventions. Quantized MLX weights are a different experiment
and require their exact conversion format and quality evidence.
