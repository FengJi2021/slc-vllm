# Dense text model coverage

Models are selected by HF `config.json`'s exact `model_type`, never by a
checkpoint directory name. Use local, floating-point HF safetensors checkpoints
with their tokenizer files, and `tensor_parallel_size=1`.

| Family | `model_type` | Implementation coverage | Checkpoint certification in this change |
| --- | --- | --- | --- |
| Qwen3 dense | `qwen3` | Existing Q/K norm and fused QKV path; config-sized heads and RMS epsilon | Tiny HF CPU parity; 1.7B/4B config shape compatibility only until full checkpoint results are recorded |
| Qwen2 / Qwen2.5 dense | `qwen2` | Biased Q/K/V, unbiased output projection, tied/untied heads | Tiny HF CPU parity; full checkpoint validation pending |
| Llama, including Llama 3.2 text | `llama` | Standard, linear and Llama3 scaled RoPE; tied/untied heads | Locally generated tiny HF weights only; no gated real-weight certification |
| Gemma3 text, including 1B | `gemma3_text` | Offset RMSNorm, embedding scaling, extra residual norms, global/local RoPE, sliding windows, final logit softcap | Locally generated tiny HF weights only; no gated real-weight certification |

Qwen3.5/hybrid, Qwen3-Next, MoE, multimodal `gemma3`, quantized checkpoint
formats and unknown architectures fail explicitly. Qwen3's existing path only
accepts default RoPE; other families accept default, linear and Llama3 scaling.
Dynamic, YaRN and LongRoPE are rejected until separately validated. Gemma3
bidirectional attention is unsupported. Score softcapping has a direct numeric
reference test; HF 4.57.1 does not forward Gemma3's optional attention softcap
config to its eager attention function, so that option's test uses an explicit
reference rather than claiming HF checkpoint certification.

The new dense families run eagerly. Gemma3 windowed attention uses the same
causal SDPA implementation on CPU, MPS and CUDA (explicit score computation
when a softcap is configured); CUDA execution is untested locally. The model
registry does not enable server batching. Batched serving still requires the
separate scheduler, sampler and prefix-cache correctness work.

## Local tests

No downloads or authentication are required. The test creates actual tiny HF
models, saves their safetensors (including indexed shards), loads through the
production loader, and compares prefill and paged decode logits in float32.

```shell
uv run python -m unittest test.test_models -v
DVLLM_TEST_DEVICE=mps uv run python -m unittest test.test_models -v
```

The test uses different prompt lengths, non-contiguous physical cache blocks,
nonzero biases/norm offsets, prompt and decode block crossings, a four-token
Gemma3 window, and a real Llama3-scaled RoPE config. It checks row selection
before the vocabulary projection and completeness/shape failures in loading.
The ordinary unit suite discovers these cases:

```shell
uv run python -m unittest discover -s test -p 'test_*.py'
```

For full checkpoints, run the existing greedy parity harness on the exact local
path and device. Tiny numeric parity establishes architecture implementation
coverage; certification of a specific downloaded checkpoint additionally needs
its tokenizer/chat template and full greedy parity.

```shell
uv run python test/parity.py --model ~/huggingface/Qwen2.5-0.5B-Instruct --device mps
uv run slc-server --model ~/huggingface/Qwen2.5-0.5B-Instruct
```

## Memory and model size

A configuration shape check allocates no weights and establishes no memory
fit. Rough bf16 weight storage is two bytes per parameter: around 1 GiB for
0.5B, 3.2 GiB for 1.7B and 7.5 GiB for 4B, before runtime/OS headroom, KV cache,
activations and temporary buffers. Float32 doubles weight storage. Full HF
parity may keep both the engine and reference resident and needs more memory
than serving one model. Gemma3's large vocabulary also makes output projection
and embeddings substantial even at 1B. There is no certified memory fit for
1.7B/4B or gated Gemma/Llama checkpoints in this change until local measurements
are recorded. Strict tensor-at-a-time loading avoids retaining a second full
CPU checkpoint dictionary, but does not reduce parameter or KV storage.
