# Server

`slc-server`, an OpenAI-compatible HTTP server over the engine. Source:
[`dvllm/server/`](../../dvllm/server/). User-facing flags and request fields
are documented in the [README](../../README.md#run-the-openai-compatible-server).

## Parts

- **[cli.py](../../dvllm/server/cli.py)** parses flags, resolves the device
  (CUDA > MPS > CPU), sizes `max_model_len` and the KV cache for it, builds
  the `LLMEngine`, and runs uvicorn.
- **[app.py](../../dvllm/server/app.py)** (`create_app`) serves
  `/health`, `/v1/models` and `/v1/chat/completions`. It validates the
  request, applies the chat template (thinking off unless
  `chat_template_kwargs.enable_thinking`), rejects prompts over the
  context with `400 context_length_exceeded`, and shapes the reply:
  `split_reasoning` moves `<think>` text to `reasoning_content`,
  `extract_tool_calls` turns `<tool_call>` blocks into `tool_calls`.
  Streaming is SSE in OpenAI chunk format ending with `data: [DONE]`.
  Optional bearer auth (`--api-key` / `SLC_API_KEY`).
- **[worker.py](../../dvllm/server/worker.py)** (`EngineWorker`) owns the
  engine on one thread and continuously admits `Job`s from a bounded FIFO queue.
  A completed prefill or decode yields one token per selected request;
  incomplete chunks yield none. Each request owns its sampling and stream
  state. The worker decodes, checks stop
  tokens and stop strings, holds back partial UTF-8 and stop-string
  prefixes, and emits `text` / `done` / `error` events to the request's
  asyncio queue. A disconnected client sets `cancelled`, and the sequence is
  aborted and its blocks freed.

## Bounded continuous batching

`--max-active-requests` defaults to 1. Values above 1 opt into batching;
requests arriving during generation are admitted between engine steps,
subject to the resident limit and available KV pages. Each selected request
has independent greedy/temperature/top-p/top-k/penalty settings.
`--prefill-chunk-size` defaults to 0 (whole prompts); a positive value bounds
prefill work between decode batches. `--enable-prefix-cache` reuses
computed 256-token blocks and defaults off. Greedy output can differ from a
request served alone where bf16 leaves two tokens nearly tied.

`--max-queued-requests` defaults to 128. A full queue returns HTTP 503 with
`server_overloaded`. The CLI sizes the default CPU/MPS cache for the active
request limit; `--kv-blocks` can impose a smaller shared cache. The engine
may preempt and recompute a request under page pressure.

Cancellation releases only that request's pages. A failed batched forward
fails all resident jobs, releases their pages and clears reusable prefix
hashes, then continues serving queued jobs. Shutdown releases residents and
reports errors to queued requests. EOS ids come from the tokenizer and model
generation configuration, including models with multiple stop ids; unknown
Qwen-specific token aliases are not used as stop tokens for other models.

## Metrics

Each request logs `queue`, `ttft`, `total` and decode tok/s at `info`.

## Verification

Start the server, then `test/server_smoke.py` (non-stream, stream with TTFT,
stop string, unknown fields, thinking, tools, concurrency, `/health`).

`test/test_batching.py` deterministically covers continuous admission,
independent stop strings, cancellation, queue bounds and recovery after a
batch error. Real HTTP/model smoke remains a separate required check.
