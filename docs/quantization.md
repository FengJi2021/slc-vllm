# Experimental packed weights

`weight_bits=4` or `weight_bits=8` enables portable weight-only storage for
plain dense `torch.nn.Linear` layers on a single CPU or MPS device. The default
is `weight_bits=0`, which preserves ordinary floating-point execution.
This mode is experimental: quantization changes the weights and can change
answers. It is not a speedup or a claim that larger checkpoints now fit.

```python
from dvllm import LLM

llm = LLM("/path/to/local/model", device_type="mps", enforce_eager=True,
          weight_bits=4, weight_group_size=64)
```

```shell
uv run slc-server --model ~/huggingface/Qwen3-0.6B --device mps \
  --weight-bits 4 --weight-group-size 64
```

Bits must be 0, 4, or 8. Group size must be a positive integer; partial groups
and odd matrix dimensions are padded internally and trimmed when reconstructed.
Enabled CUDA and tensor-parallel configurations fail explicitly. A model with
no eligible layers fails rather than silently accepting the option.

## Storage and execution

[`PackedLinear`](../dvllm/layers/quantization.py) uses symmetric quantization
per output row and input-column group. The scale is the group's absolute maximum
divided by 7 (int4) or 127 (int8). Codes are rounded to the nearest integer;
all-zero groups use scale 1. Int8 codes occupy one signed byte each. Int4 codes
are offset by 8 and packed with the earlier value in the low nibble; an odd final
value is followed by a zero-code padding nibble. Scales are float32 initially.
Packing rejects weights that become nonfinite when narrowed to float32 or
when reconstructed in float32. Biases keep their loaded dtype and values.

Integer codes, scales and optional bias are registered buffers. Moving a module
moves these buffers; changing its floating dtype preserves integer codes and
converts floating buffers. `state_dict` includes quantization metadata and can
be restored into a `PackedLinear` with matching dimensions, bits, groups and
bias configuration. This is not a standalone Hugging Face checkpoint format;
the normal loader still requires an ordinary local floating-point checkpoint.

The engine loads the complete floating-point model first, then replaces eligible
layers before warmup and KV-cache allocation. This reduces resident stored
weights **after loading** with the default group size on normal dense matrices.
Scales and padding cost extra space: a group stores `group_size * bits / 8 + 4`
bytes before row/final-byte padding, so very small groups can use more space
than the original dtype. Embeddings and heads remain dense. The loading peak
is not reduced, and conversion needs
additional temporary memory. During every linear forward, the layer reconstructs
one complete dense matrix in the activation dtype and calls ordinary `F.linear`.
The matrix is not cached. Reconstruction creates temporary floating-point and
integer tensors, increases work and can make generation slower. No latency or
throughput improvement is claimed.

Embeddings, `lm_head`, custom linear subclasses, and any linear weight sharing
storage with another parameter registration are excluded, including duplicate
registrations on the same module. Aliases of the module itself are preserved.
This preserves tied embedding/head semantics and avoids dropping tensor-parallel
reductions. For a tiny standalone layer, use `PackedLinear.from_linear` directly;
`quantize_model` replaces eligible child modules in a loaded model and returns
their count.

## Verification

```shell
uv run python -m unittest test.test_quantization -v
# Run under the local exclusive GPU verification slot:
SLC_TEST_MPS=1 uv run python -m unittest test.test_quantization -v
# Real Qwen3 checkpoint; run both bits on CPU and MPS:
uv run python test/quantization_parity.py --device cpu --bits 4
uv run python test/quantization_parity.py --device mps --bits 8
```

Tests independently unpack bytes, check reconstruction error against half a
quantization step, compare outputs against an independently reconstructed dense
matrix, and cover odd dimensions, zero groups, biases, aliases, serialization,
dtype changes and opt-in tiny float32/bfloat16 MPS execution.

Ordinary greedy parity continues to compare the unquantized engine with the
original HF weights; its threshold must not be weakened for this feature.
`test/quantization_parity.py` checks exact hashes of the reconstructed engine
matrices against independently rounded HF matrices (including fused QKV splits),
then checks all five ordinary prompts and reports original-HF prefix drift.
This checkpoint harness currently covers Qwen3 only.
Quantized checkpoint acceptance must compare against HF with the **same
independently quantized and dequantized weights**, and separately report drift
from the original model. A short generation or tiny layer check alone does not
establish checkpoint accuracy or general architecture support.

## Measured results

Qwen3-0.6B (bf16) on an Apple M4 with 16 GB, torch 2.9.1, group size 64, a
128-token prompt and 64 generated tokens, averaged over three warm trials
(2026-12-04):

| Weights | Resident weights | MPS decode | CPU decode |
| --- | --- | --- | --- |
| Unquantized | 1213 MB | 26.8 tok/s | 18.8 tok/s |
| int8 | 800 MB | 6.8 tok/s | 6.7 tok/s |
| int4 | 580 MB | 4.4 tok/s | 3.3 tok/s |

`test/quantization_parity.py` passes for int8 on CPU and MPS. **int4 fails one
of the five prompts on both devices**, at the first token of the 250-token
prompt. In float32 the engine and the quantized HF model agree on all 32
tokens there; in bf16 the top two candidates are within 0.25 of each other.
int4 also changes answers: only two of the five prompts still match the
original model.
