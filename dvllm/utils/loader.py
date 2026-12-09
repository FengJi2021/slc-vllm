"""Strict, tensor-at-a-time safetensors loading for supported dense models."""

import json
import logging
import re
from pathlib import Path

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

# Older Llama checkpoints save this buffer; the model derives it from the config.
LEGACY_INV_FREQ = re.compile(r"model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq")


def default_weight_loader(param, loaded_weight, shard_id=None):
    if shard_id is not None:
        loaded_weight = loaded_weight[shard_id]
    if param.shape != loaded_weight.shape:
        raise ValueError(
            f"Weight shape mismatch: expected {tuple(param.shape)}, got {tuple(loaded_weight.shape)}"
        )
    with torch.no_grad():
        param.copy_(loaded_weight)


def _checkpoint_files(path):
    root = Path(path).expanduser().resolve()
    index = root / "model.safetensors.index.json"
    weight_map = None
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        # Hub snapshots link to blobs in the same repository's cache directory.
        allowed_parents = {root}
        if root.parent.name == "snapshots":
            allowed_parents.add(root.parent.parent / "blobs")
        files = []
        for name in sorted(set(weight_map.values())):
            file = root / name
            if (
                name in {"", ".", ".."}
                or Path(name).name != name
                or file.resolve().parent not in allowed_parents
            ):
                raise ValueError(
                    "Safetensors index must name files in the checkpoint or its Hub cache blobs"
                )
            files.append(file)
    else:
        files = sorted(root.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors checkpoint found in {root}")
    for file in files:
        if not file.is_file():
            raise ValueError(f"Missing safetensors shard: {file.name}")
    return files, weight_map


def _targets(model):
    """HF tensor name -> (parameter, destination slice, completeness key)."""
    targets = {}
    required = {}
    legacy_qwen = hasattr(model.model, "final_norm")
    for name, param in model.named_parameters():
        if legacy_qwen:
            hf_name = name.replace("model.final_norm.", "model.norm.")
            if ".layers." in name:
                prefix, suffix = name.rsplit(".", 2)[0], ".".join(
                    name.rsplit(".", 2)[1:]
                )
                field, kind = suffix.split(".")
                if field == "qkv_proj":
                    layer = model.get_submodule(prefix)
                    q_size = layer.num_heads * layer.head_dim
                    kv_size = layer.num_kv_heads * layer.head_dim
                    for projection, start, size in (
                        ("q", 0, q_size),
                        ("k", q_size, kv_size),
                        ("v", q_size + kv_size, kv_size),
                    ):
                        key = (id(param), projection)
                        targets[f"{prefix}.self_attn.{projection}_proj.{kind}"] = (
                            param,
                            slice(start, start + size),
                            key,
                        )
                        required[key] = f"{name} ({projection})"
                    continue
                if field in {"attn_norm", "ffn_norm"}:
                    field = {
                        "attn_norm": "input_layernorm",
                        "ffn_norm": "post_attention_layernorm",
                    }[field]
                elif field in {"o_proj", "q_norm", "k_norm"}:
                    field = "self_attn." + field
                elif field in {"gate_proj", "up_proj", "down_proj"}:
                    field = "mlp." + field
                hf_name = f"{prefix}.{field}.{kind}"
        else:
            hf_name = name
        key = (id(param), None)
        targets[hf_name] = (param, None, key)
        required[key] = name
    # HF normally omits the tied lm_head; either alias initializes that one
    # parameter. If both are saved, verify that they agree rather than overwrite.
    if model.lm_head.weight is model.model.embed_tokens.weight:
        targets["lm_head.weight"] = targets["model.embed_tokens.weight"]
    return targets, required


def load_model(model: torch.nn.Module, path: str, device: torch.device | None = None):
    """Validate complete names/shapes before copying, then stream one tensor.

    Qwen3's separate HF Q/K/V tensors copy directly into disjoint slices of
    its fused parameter, avoiding a full checkpoint dictionary or merged copy.
    The destination parameter determines device and dtype; callers place the
    model before loading. No tensor is silently skipped, truncated or broadcast.
    """
    files, weight_map = _checkpoint_files(path)
    targets, required = _targets(model)
    seen_names, covered = set(), set()
    manifest = []
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            entries = []
            for name in handle.keys():
                if name in seen_names:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                seen_names.add(name)
                if weight_map is not None and weight_map.get(name) != file.name:
                    raise ValueError(
                        f"Safetensors index disagrees with shard for {name}"
                    )
                if LEGACY_INV_FREQ.fullmatch(name):
                    continue
                if name not in targets:
                    raise ValueError(f"Unexpected checkpoint tensor: {name}")
                param, part, key = targets[name]
                expected = param.shape if part is None else param[part].shape
                shape = tuple(handle.get_slice(name).get_shape())
                if tuple(expected) != shape:
                    raise ValueError(
                        f"Weight shape mismatch for {name}: expected {tuple(expected)}, got {shape}"
                    )
                if handle.get_slice(name).get_dtype() not in {
                    "F64",
                    "F32",
                    "F16",
                    "BF16",
                }:
                    raise ValueError(
                        f"Unsupported non-floating checkpoint tensor: {name}"
                    )
                covered.add(key)
                entries.append(name)
            manifest.append((file, entries))
    if weight_map is not None and set(weight_map) != seen_names:
        raise ValueError("Safetensors index references missing tensors")
    missing = [required[key] for key in required.keys() - covered]
    if missing:
        raise ValueError("Missing checkpoint tensors: " + ", ".join(sorted(missing)))

    loaded = set()
    with torch.no_grad():
        for file, entries in manifest:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for name in entries:
                    param, part, key = targets[name]
                    target = param if part is None else param[part]
                    weight = handle.get_tensor(name).to(
                        device=target.device, dtype=target.dtype
                    )
                    if key in loaded:
                        if not torch.equal(target, weight):
                            raise ValueError(
                                f"Conflicting tied checkpoint tensors for {name}"
                            )
                    else:
                        target.copy_(weight)
                        loaded.add(key)
                    del weight
    logger.info(
        "Loaded %d safetensors tensors; all %d parameter regions covered",
        len(seen_names),
        len(required),
    )
