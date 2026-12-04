#!/usr/bin/env python3
"""Experimental weight acceptance against independently dequantized HF weights.

Ordinary parity is intentionally separate and unchanged. Run this local checkpoint
check with --device cpu or mps and --bits 4 or 8 under the verification lock.
"""

import argparse
import gc
import hashlib
import os
import sys

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from dvllm import LLM, SParams
from dvllm.engine.seq import Sequence
from dvllm.layers.quantization import PackedLinear
from dvllm.server.worker import RequestSampler, SamplingConfig
from parity import BLOCK_SIZE, MAX_MODEL_LEN, build_cases


def matrix_digest(weight):
    # Rounding small negatives gives -0.0 in the dense reference, but integer codes
    # can only give +0.0. Adding 0.0 makes these equal values hash the same.
    weight = weight.detach().cpu().contiguous() + 0.0
    return hashlib.sha256(weight.view(torch.uint8).numpy().tobytes()).hexdigest()


def engine_signatures(model, dtype):
    """Map Qwen3's fused dense matrices to individual HF projection names."""
    config = model.model.config
    if config.model_type != "qwen3":
        raise ValueError(
            "this checkpoint acceptance harness currently covers Qwen3 only"
        )
    signatures = {}
    q_rows = config.num_attention_heads * config.head_dim
    kv_rows = config.num_key_value_heads * config.head_dim
    for name, layer in model.named_modules():
        if not isinstance(layer, PackedLinear):
            continue
        prefix, _, projection = name.rpartition(".")
        dense = layer.dequantize(dtype)
        if projection == "qkv_proj":
            for label, weight in zip(
                ("q", "k", "v"), dense.split((q_rows, kv_rows, kv_rows))
            ):
                signatures[f"{prefix}.self_attn.{label}_proj"] = matrix_digest(weight)
        else:
            part = "self_attn" if projection == "o_proj" else "mlp"
            signatures[f"{prefix}.{part}.{projection}"] = matrix_digest(dense)
    return signatures


@torch.no_grad()
def independently_round_hf_weights(model, bits, group_size):
    """Use dense HF matrices and independent rounding, never PackedLinear helpers."""
    count = 0
    for name, layer in model.named_modules():
        if type(layer) is not nn.Linear or name.rsplit(".", 1)[-1] == "lm_head":
            continue
        weight = layer.weight.detach().float()
        rows, columns = weight.shape
        groups = (columns + group_size - 1) // group_size
        grouped = F.pad(weight, (0, groups * group_size - columns))
        grouped = grouped.reshape(rows, groups, group_size)
        maximum = grouped.abs().max(dim=2).values
        scale = maximum / ((1 << (bits - 1)) - 1)
        scale[maximum == 0] = 1
        rounded = torch.round(grouped / scale[:, :, None])
        dense = (rounded * scale[:, :, None]).reshape(rows, -1)[:, :columns]
        layer.weight.copy_(dense.to(layer.weight.dtype))
        count += 1
    return count


@torch.inference_mode()
def hf_generate(model, cases, max_tokens):
    outputs = []
    for case in cases:
        ids = torch.tensor([case.prompt_ids], device=model.device)
        result = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.0,  # plain argmax, as in parity.py
            pad_token_id=model.config.eos_token_id,
        )
        outputs.append(result[0, ids.shape[1] :].tolist())
    return outputs


def matching_prefix(left, right):
    return next(
        (i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
        min(len(left), len(right)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--bits", type=int, choices=(4, 8), required=True)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.group_size <= 0 or args.max_tokens < 16:
        parser.error("require positive group-size and max-tokens >= 16")
    model_dir = os.path.expanduser(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    cases = build_cases(tokenizer)
    engine = LLM(
        model_dir,
        enforce_eager=True,
        tensor_parallel_size=1,
        device_type=args.device,
        max_model_len=MAX_MODEL_LEN,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=8,
        weight_bits=args.bits,
        weight_group_size=args.group_size,
    )
    dtype = engine.model_runner.model.lm_head.weight.dtype
    signatures = engine_signatures(engine.model_runner.model, dtype)
    sampler = RequestSampler()
    sampler.cfg = SamplingConfig(temperature=0.0)
    engine.model_runner.sampler = sampler
    actual = []
    for case in cases:
        engine.scheduler.block_manager.hash_to_block_id.clear()
        seq = Sequence(
            case.prompt_ids, SParams(temperature=1e-5, max_tokens=args.max_tokens)
        )
        sampler.seq = seq
        engine.scheduler.add(seq)
        while not seq.is_finished:
            engine.step()
        actual.append(seq.completion_token_ids)
    layers = [
        module
        for module in engine.model_runner.model.modules()
        if isinstance(module, PackedLinear)
    ]
    packed_bytes = sum(
        buffer.numel() * buffer.element_size()
        for layer in layers
        for buffer in layer.buffers()
    )
    original_bytes = sum(
        layer.in_features
        * layer.out_features
        * torch.empty((), dtype=dtype).element_size()
        for layer in layers
    )
    print(
        f"packed_layers={len(layers)} packed_weight_bytes={packed_bytes} "
        f"original_dense_weight_bytes={original_bytes}",
        flush=True,
    )
    # Free the engine before loading HF; avoid measuring or promising load-peak savings.
    del layers, engine.model_runner.model
    gc.collect()
    if args.device == "mps":
        torch.mps.empty_cache()
    reference = (
        AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
        .to(args.device)
        .eval()
    )
    original = hf_generate(reference, cases, args.max_tokens)
    count = independently_round_hf_weights(reference, args.bits, args.group_size)
    actual_signatures = {
        name: matrix_digest(layer.weight)
        for name, layer in reference.named_modules()
        if type(layer) is nn.Linear and name.rsplit(".", 1)[-1] != "lm_head"
    }
    if signatures != actual_signatures:
        mismatched = sorted(
            name
            for name in signatures.keys() | actual_signatures.keys()
            if signatures.get(name) != actual_signatures.get(name)
        )
        raise AssertionError(f"engine/HF effective weights differ: {mismatched}")
    print(
        f"independently_quantized_hf_layers={count} effective_weight_digests=exact",
        flush=True,
    )
    expected = hf_generate(reference, cases, args.max_tokens)
    failed = False
    for case, got, want, baseline in zip(
        cases, actual, expected, original, strict=True
    ):
        matching = matching_prefix(got, want)
        required = max(case.min_generated, min(16, len(want)))
        covered = min(len(got), len(want)) >= case.min_generated
        okay = covered and matching >= required
        failed |= not okay
        drift = matching_prefix(want, baseline)
        print(
            f"[{'ok' if okay else 'FAIL'}] quantized-HF {matching}/{len(want)} "
            f"original-HF prefix {drift}/{len(baseline)} prompt={len(case.prompt_ids)} "
            f"{case.name!r}",
            flush=True,
        )
        if not okay:
            print(
                f"  engine={tokenizer.decode(got)!r}\n  quantized_hf={tokenizer.decode(want)!r}"
            )
    print(
        f"bits={args.bits} group_size={args.group_size} dtype={dtype} device={args.device}"
    )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
