"""Explicit config dispatch: architecture names are never guessed from paths."""

import torch.distributed as dist

from dvllm.models.dense import DenseForCausalLM
from dvllm.models.qwen3_v2 import Qwen3ForCausalLM_V2


MODEL_REGISTRY = {
    "qwen3": Qwen3ForCausalLM_V2,
    "qwen2": DenseForCausalLM,
    "llama": DenseForCausalLM,
}


def create_model(config):
    model_type = getattr(config, "model_type", None)
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. Supported dense text models: "
            f"{', '.join(sorted(MODEL_REGISTRY))}. Qwen3.5/hybrid, MoE, multimodal "
            "and quantized architectures require separate implementations."
        )
    if getattr(config, "quantization_config", None):
        raise ValueError(
            "Quantized checkpoints are unsupported; use dense floating-point safetensors"
        )
    if dist.is_initialized() and dist.get_world_size() != 1:
        raise ValueError(
            "Dense model loading currently supports tensor_parallel_size=1 only"
        )
    if getattr(config, "use_bidirectional_attention", False):
        raise ValueError(
            "Bidirectional attention is unsupported for causal text generation"
        )
    head_dim = (
        getattr(config, "head_dim", None)
        or config.hidden_size // config.num_attention_heads
    )
    if head_dim % 2 or config.num_attention_heads % config.num_key_value_heads:
        raise ValueError(
            "RoPE needs an even head_dim and query heads divisible by KV heads"
        )
    hidden_act = getattr(config, "hidden_act", "silu")
    if model_type == "qwen3" and hidden_act != "silu":
        raise ValueError(f"Qwen3 supports only hidden_act='silu'; got {hidden_act!r}")
    # HF resolves window flags and explicit overrides into per-layer types.
    layer_types = getattr(config, "layer_types", None) or ()
    if model_type == "qwen3" and "sliding_attention" in layer_types:
        raise ValueError(
            "Qwen3 sliding-window layers are unsupported; use a full-attention checkpoint"
        )
    scaling = getattr(config, "rope_scaling", None)
    if (
        model_type == "qwen3"
        and scaling
        and scaling.get("rope_type", scaling.get("type", "default")) != "default"
    ):
        raise ValueError(
            "Qwen3 scaled RoPE is not yet validated; use its default RoPE config"
        )
    return MODEL_REGISTRY[model_type](config)
