# Roadmap

Known gaps, in rough priority order. Each item lands only with parity
passing and benchmark numbers ([benchmarks.md](benchmarks.md)). Remove an
item when it's done; its record is the PR and the benchmark row.

## Latency (MPS)

1. **Stop copying the KV history in SDPA.** MPS/CPU decode reads the history
   as slices and no longer repeats KV heads, but decode still slows with
   context (32 tok/s at 128 prompt tokens, 24 at 1536, on an M4). MPS SDPA
   copies any K/V that isn't one dense block, even a head-major slice: 12 ms
   a step at 1544 tokens, against 2.6 ms for dense K/V.
2. **Cut the rest of the decode step.** Measured per step on an M4: linear
   layers 14 ms, logits 4 ms, norms 2.5 ms (`F.rms_norm` took 0.9 ms with the
   same output in a microbenchmark), NaN/min/max checks on the logits 1.3 ms,
   input preparation and host reads 1.2 ms. `prepare_decode` can also pass
   `block_tables_host` to save a device read.
3. **Metal kernels where SDPA isn't enough**, e.g. paged decode attention
   (custom Metal via `torch.mps` or an MLX backend), only after 1 and 2 are
   measured.

## Throughput

4. **Correct batched serving.** Batched prefill samples every sequence;
   per-sequence sampling params in the engine sampler; a fully cached prompt
   keeps one token to prefill. Then let the server batch concurrent requests
   and keep the prefix cache across requests.
5. **Continuous batching with mixed prefill/decode steps** and chunked
   prefill, so a long prompt doesn't stall running decodes.

## Model coverage

6. **Model dispatch on `model_type`** and a second architecture (e.g. Llama
   or Qwen2.5), each with parity.
7. **Larger Qwen3 sizes** (1.7B, 4B, 8B) on MPS within memory, then
   quantized weights (int8 / int4) to reach the sizes mlx-lm runs.

## Infra

8. A CUDA runner for parity and benchmarks on the flash-attn path.
9. `black --check` in CI once the tree is formatted in one commit.
