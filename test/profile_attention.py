"""Warm isolated timings; these are not end-to-end throughput claims."""

import argparse
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
import types

import torch

from dvllm.layers.attention import Attention
from dvllm.utils.context import Context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--baseline-ref", default="964d8b0")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--kv-blocks", type=int, default=16)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    baseline = types.ModuleType("baseline_attention")
    source = subprocess.check_output(
        ["git", "show", f"{args.baseline_ref}:dvllm/layers/attention.py"],
        cwd=root,
        text=True,
    )
    exec(compile(source, "baseline_attention.py", "exec"), baseline.__dict__)
    device = torch.device(args.device)
    torch.manual_seed(23)
    # Match Qwen3-0.6B and the benchmark's cache. A toy cache once hid a write
    # whose cost grew with total cache size.
    new = Attention(16, 128, 128**-0.5, 8)
    old = baseline.Attention(16, 128, 128**-0.5, 8)
    dtype = getattr(torch, args.dtype)
    new.k_cache = torch.randn(
        args.kv_blocks, 256, 8, 128, device=device, dtype=dtype
    )
    new.v_cache = torch.randn_like(new.k_cache)
    old.k_cache, old.v_cache = new.k_cache, new.v_cache
    k = torch.randn(args.tokens, 8, 128, device=device, dtype=dtype)
    v = torch.randn_like(k)
    slots_host = tuple(range(args.tokens))
    slots = torch.tensor(slots_host, device=device, dtype=torch.int32)
    q = torch.randn(2, 16, 128, device=device, dtype=dtype)
    lengths_host = (513, 255)
    lengths = torch.tensor(lengths_host, device=device, dtype=torch.int32)
    tables_host = ([2, 0, 3], [1, -1, -1])
    tables = torch.tensor(tables_host, device=device, dtype=torch.int32)

    def sync():
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    def measure(fn):
        for _ in range(3):
            fn()
        sync()
        times = []
        for _ in range(args.repeats):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - start) * 1000)
        return {"mean_ms": statistics.mean(times), "trials_ms": times}

    def old_writes():
        for _ in range(args.layers):
            for i, slot in enumerate(slots.cpu().tolist()):
                if slot == -1:
                    continue
                old.k_cache.view(-1, 1024)[slot] = k[i].reshape(-1).to(device)
                old.v_cache.view(-1, 1024)[slot] = v[i].reshape(-1).to(device)

    def new_writes():
        ctx = Context(slot_mapping=slots, slot_mapping_host=slots_host)
        for _ in range(args.layers):
            new._store_kvcache(k, v, ctx)

    def decode(attn, host):
        ctx = Context(
            context_lens=lengths,
            block_tables=tables,
            context_lens_host=lengths_host if host else None,
            block_tables_host=tables_host if host else None,
        )
        for _ in range(args.layers):
            attn._fallback_decode_attention(q, attn.k_cache, attn.v_cache, ctx)

    with torch.inference_mode():
        result = {
            "device": str(device),
            "dtype": str(k.dtype),
            "platform": platform.platform(),
            "baseline_ref": args.baseline_ref,
            "head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "working_tree": subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, text=True
            ).strip(),
            "tokens": args.tokens,
            "layers": args.layers,
            "repeats": args.repeats,
            "cache_write_before": measure(old_writes),
            "cache_write_after": measure(new_writes),
            "decode_before": measure(lambda: decode(old, False)),
            "decode_after_legacy_metadata": measure(lambda: decode(new, False)),
            "decode_after_host_metadata": measure(lambda: decode(new, True)),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
