"""Experimental portable weight storage; each forward reconstructs one dense matrix."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


def validate_quantization(bits: int, group_size: int) -> None:
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("weight bits must be 4 or 8")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("weight group size must be a positive integer")


class PackedLinear(nn.Module):
    """Symmetric per-row, per-input-group quantization of a loaded nn.Linear.

    This is storage compression, not a quantized matmul kernel. Integer buffers
    move with the module; forward reconstructs weights in the activation dtype.
    """

    def __init__(
        self,
        in_features,
        out_features,
        bits=8,
        group_size=64,
        bias=False,
        *,
        device=None,
        dtype=None,
    ):
        super().__init__()
        validate_quantization(bits, group_size)
        if in_features <= 0 or out_features <= 0:
            raise ValueError("linear dimensions must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.groups = (in_features + group_size - 1) // group_size
        count = out_features * self.groups * group_size
        packed_shape = (count,) if bits == 8 else ((count + 1) // 2,)
        self.register_buffer(
            "codes",
            torch.zeros(
                packed_shape,
                dtype=torch.int8 if bits == 8 else torch.uint8,
                device=device,
            ),
        )
        self.register_buffer(
            "scales",
            torch.ones(out_features, self.groups, dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "bias",
            torch.zeros(out_features, dtype=dtype, device=device) if bias else None,
        )

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, bits=8, group_size=64):
        validate_quantization(bits, group_size)
        if type(linear) is not nn.Linear:
            raise TypeError("only plain nn.Linear forward semantics are supported")
        weight = linear.weight.detach().float()
        if not torch.isfinite(weight).all():
            raise ValueError("cannot quantize weights that become nonfinite in float32")
        result = cls(
            linear.in_features,
            linear.out_features,
            bits,
            group_size,
            linear.bias is not None,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )
        padded = F.pad(
            weight,
            (0, result.groups * group_size - linear.in_features),
        ).reshape(linear.out_features, result.groups, group_size)
        qmax = 2 ** (bits - 1) - 1
        scales = padded.abs().amax(dim=-1) / qmax
        # At the float32 limit, rounding a scale up can overflow reconstruction.
        if not torch.isfinite(scales * qmax).all():
            raise ValueError("cannot reconstruct weights finitely in float32")
        # All-zero groups use scale 1, so division stays finite and reconstructs 0.
        scales = torch.where(scales == 0, torch.ones_like(scales), scales)
        codes = (padded / scales.unsqueeze(-1)).round().clamp(-qmax, qmax)
        codes = codes.to(torch.int8).flatten()
        if bits == 4:
            unsigned = (codes.to(torch.int16) + 8).to(torch.uint8)
            if unsigned.numel() % 2:
                unsigned = F.pad(unsigned, (0, 1), value=8)
            codes = unsigned[0::2] | (unsigned[1::2] << 4)
        result.codes.copy_(codes)
        result.scales.copy_(scales)
        if linear.bias is not None:
            result.bias.copy_(linear.bias.detach())
        result.train(linear.training)
        return result

    def dequantize(self, dtype=None):
        """Reconstruct the matrix without retaining it on the module."""
        codes = self.codes
        if self.bits == 4:
            codes = torch.stack((codes & 15, codes >> 4), dim=-1)
            codes = codes.flatten()[: self.out_features * self.groups * self.group_size]
            codes = codes.to(torch.int16) - 8
        values = codes.reshape(self.out_features, self.groups, self.group_size)
        weight = values.to(self.scales.dtype) * self.scales.unsqueeze(-1)
        return weight.reshape(self.out_features, -1)[:, : self.in_features].to(
            dtype=dtype or self.scales.dtype
        )

    def forward(self, x):
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, self.dequantize(dtype=x.dtype), bias)

    def get_extra_state(self):
        # Equal byte shapes can describe different matrices or quantization groups.
        return (self.in_features, self.out_features, self.bits, self.group_size)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(
                "packed linear state has incompatible quantization metadata"
            )


@torch.no_grad()
def quantize_model(model: nn.Module, bits=8, group_size=64) -> int:
    """Replace eligible loaded dense layers; leave heads and shared storage intact.

    Plain nn.Linear only: custom subclasses may have tensor-parallel reductions
    or other forward behavior. Shared parameter/storage aliases are excluded,
    including embeddings tied to an output head. Return the replacement count;
    reject models with no eligible layers instead of silently ignoring the mode.
    """
    validate_quantization(bits, group_size)
    if type(model) is nn.Linear:
        raise ValueError("use PackedLinear.from_linear for a root nn.Linear")
    # Ancestor aliases (Qwen3 exposes model.layers again as layers) are not
    # independent parameter owners. Count each leaf's registration slots once.
    parameters = [
        parameter
        for module in model.modules()
        for _, parameter in module.named_parameters(recurse=False, remove_duplicate=False)
    ]

    def storage_key(parameter):
        return (parameter.device, parameter.untyped_storage().data_ptr())

    aliases = Counter(storage_key(parameter) for parameter in parameters)
    replacements = []
    modules = list(model.named_modules(remove_duplicate=False))
    excluded = {
        id(module) for name, module in modules if name.rsplit(".", 1)[-1] == "lm_head"
    }
    seen_sites = set()
    for name, module in modules:
        if (
            type(module) is nn.Linear
            and id(module) not in excluded
            and aliases[storage_key(module.weight)] == 1
        ):
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            site = (id(parent), child_name)
            if site not in seen_sites:
                replacements.append((parent, child_name, module))
                seen_sites.add(site)
    if not replacements:
        raise ValueError("model has no eligible unshared nn.Linear layers")
    packed = {}
    for parent, child_name, module in replacements:
        if id(module) not in packed:
            packed[id(module)] = PackedLinear.from_linear(module, bits, group_size)
        setattr(parent, child_name, packed[id(module)])
    return len(packed)
