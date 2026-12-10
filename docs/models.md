# Dense text model coverage

Models are selected by HF `config.json`'s exact `model_type`, never by a
checkpoint directory name. Use local, floating-point HF safetensors checkpoints
with their tokenizer files, and `tensor_parallel_size=1`.
Legacy Llama checkpoints may include per-layer rotary frequency buffers. The
loader permits these only for existing layers, with the expected shape and a
floating dtype; inference uses frequencies derived from the config instead.

| Family | `model_type` | Implementation coverage | Checkpoint certification in this change |
| --- | --- | --- | --- |
| Qwen3 dense | `qwen3` | Full attention and SiLU only; Q/K norm and fused QKV, with config-sized heads and RMS epsilon | Published 0.6B and 1.7B checkpoints passed CPU and MPS greedy parity against HF CPU. The 4B config passed a parameter shape check. |
| Qwen2 / Qwen2.5 dense | `qwen2` | Biased Q/K/V, unbiased output projection, tied/untied heads | Published Qwen2.5-0.5B-Instruct passed same-device CPU and MPS greedy parity. The MPS comparison against HF CPU has one failing case. |
| Llama, including Llama 3.2 text | `llama` | Standard, linear and Llama3 scaled RoPE, with tied/untied heads | Published SmolLM2-360M-Instruct (`model_type: llama`) passed CPU and MPS greedy parity against HF CPU. Meta's gated Llama weights, and scaled RoPE on published weights, have not been run. |

Qwen3.5/hybrid, Qwen3-Next, MoE, Gemma3 (including text-only), quantized
checkpoint formats and unknown architectures fail explicitly. Qwen3's existing path only
accepts default RoPE; other families accept default, linear and Llama3 scaling.
Dynamic, YaRN and LongRoPE are rejected until separately validated.

The new dense families run eagerly. Qwen2 configurations with sliding-window
layers use masked SDPA for those layers; CUDA execution is untested. The model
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
nonzero biases, prompt and decode block crossings, a four-token Qwen2 window,
and a real Llama3-scaled RoPE config. It checks row selection before the
vocabulary projection and completeness/shape failures in loading.
The ordinary unit suite discovers these cases:

```shell
uv run python -m unittest discover -s test -p 'test_*.py'
```

For full checkpoints, run the existing greedy parity harness on the exact local
path and device. Tiny numeric parity establishes architecture implementation
coverage; certification of a specific downloaded checkpoint additionally needs
its tokenizer/chat template and full greedy parity.

```shell
uv run python test/parity.py --model ~/huggingface/Qwen2.5-0.5B-Instruct --device cpu
uv run slc-server --model ~/huggingface/Qwen2.5-0.5B-Instruct
```

## Published-checkpoint parity

The five-case greedy check uses each checkpoint's chat template, a 32-token
limit, the default 16-token matching threshold and two paged-cache cases.
The saved runs used an Apple M4 with 16 GiB, PyTorch 2.9.1 and Transformers
4.57.1. Counts below are consecutive matching tokens / reference tokens, in
prompt order.

| Checkpoint | dvllm / HF device | Dtype | Matches | Result |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B | CPU / CPU and MPS / CPU | bf16 | 10/10, 32/32, 27/32, 32/32, 32/32 | Pass on both |
| Qwen3-1.7B | CPU / CPU and MPS / CPU | bf16 | 8/8, 32/32, 29/29, 32/32, 32/32 | Pass on both |
| SmolLM2-360M-Instruct | CPU / CPU, MPS / CPU and MPS / MPS | bf16 | 8/8, 32/32, 28/28, 32/32, 32/32 | Pass on all |
| Qwen2.5-0.5B-Instruct | CPU / CPU and MPS / MPS | bf16 | 8/8, 32/32, 32/32, 32/32, 32/32 | Pass on both |
| Qwen2.5-0.5B-Instruct | MPS / CPU | bf16 | 8/8, 32/32, 5/32, 32/32, 32/32 | Fails the KV-cache explanation prompt |
| Qwen2.5-0.5B-Instruct | MPS / CPU | float32 | 8/8, 32/32, 32/32, 32/32, 32/32 | Pass with a diagnostic dtype override |

`test/parity.py` uses an HF CPU reference by default, so it reports the Qwen2.5
bf16 failure on MPS. HF itself writes different text on CPU and MPS for that
prompt; dvllm matches HF 32/32 when both run on the same device:

```shell
uv run python test/parity.py --model ~/huggingface/Qwen2.5-0.5B-Instruct --device mps --reference-device mps
```

The float32 row used a local dtype override that the script doesn't have.

## Memory and model size

A configuration shape check allocates no weights and establishes no memory
fit. Rough bf16 weight storage is two bytes per parameter: around 1 GiB for
0.5B, 3.2 GiB for 1.7B and 7.5 GiB for 4B, before runtime/OS headroom, KV cache,
activations and temporary buffers. Float32 doubles weight storage. Full HF
parity may keep both the engine and reference resident and needs more memory
than serving one model. The 1.7B parity runs fit on the test machine. Peak
memory was unmeasured, and 4B weights were untested. Strict tensor-at-a-time
loading avoids retaining a second full CPU checkpoint dictionary. Parameter
and KV storage still apply.
