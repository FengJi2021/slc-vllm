# Roadmap

Known gaps, in rough priority order. Each item lands only with parity
passing and benchmark numbers ([benchmarks.md](benchmarks.md)). Remove an
item when it's done; its record is the PR and the benchmark row.

## Latency (MPS)

1. **Stop copying the KV history every decode step.** MPS/CPU decode gathers
   each sequence's full history and repeats its KV heads in every layer
   (`layers/attention.py`), so decode slows as the context grows (26 tok/s at
   128 prompt tokens, 13 at 1536, on an M4).
2. **Cut per-step Python overhead in decode.** Profile one decode step
   (`prepare_decode`, context setup, sampler, `.tolist()` syncs) and remove
   host work and device syncs from the hot path.
3. **Metal kernels where SDPA isn't enough**, e.g. paged decode attention
   (custom Metal via `torch.mps` or an MLX backend), only after 1 and 2 are
   measured.

## Throughput

4. **Correct batched serving.** Batched prefill samples every sequence;
   per-sequence sampling params in the engine sampler; MPS/CPU attention
   reads prefix-cached blocks. Then let the server batch concurrent requests
   and keep the prefix cache across requests.
5. **Continuous batching with mixed prefill/decode steps** and chunked
   prefill, so a long prompt doesn't stall running decodes.

## Model coverage

6. **Gemma3 parity on published weights.** Gemma3 is experimental until a
   Google checkpoint (gated) passes `test/parity.py`; see [models.md](models.md).
7. **Larger Qwen3 sizes** (4B, 8B) on MPS within memory, then
   quantized weights (int8 / int4) to reach the sizes mlx-lm runs.

## Infra

8. A CUDA runner for parity and benchmarks on the flash-attn path.
9. `black --check` in CI once the tree is formatted in one commit.
