#!/usr/bin/env python3
"""Warm engine timings with exact token accounting and local JSON evidence."""
import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if os.environ.get("SLC_ENGINE_ROOT"):
    sys.path.insert(0, os.environ["SLC_ENGINE_ROOT"])
import torch
from dvllm import LLM, SParams
from dvllm.config import Config
from dvllm.engine.seq import Sequence
from tools.verification import (Unsupported, build_prompt, close_engine, metadata, read_prompt_ids,
                                verification_lock, write_evidence)


def pick_device(requested):
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def rates(result):
    return {
        "prefill_tokens_per_second": result["evaluated_prefill_tokens"] / result["prefill_seconds"] if result["prefill_seconds"] else None,
        "decode_tokens_per_second": result["decode_tokens"] / result["decode_seconds"] if result["decode_seconds"] else None,
        "output_tokens_per_second": result["generated_tokens"] / result["wall_seconds"],
    }


def run_trial(llm, prompts, max_tokens, device, prefix_cache="cold"):
    """Count tokens actually appended in each phase, including preemption."""
    if prefix_cache == "cold":
        llm.scheduler.block_manager.hash_to_block_id.clear()
    sequences = [Sequence(ids, SParams(temperature=1e-5, max_tokens=max_tokens, ignore_eos=True)) for ids in prompts]
    result = {"prompt_tokens": [len(ids) for ids in prompts], "evaluated_prefill_tokens": 0,
              "prefill_seconds": 0.0, "decode_seconds": 0.0, "prefill_generated_tokens": 0,
              "decode_tokens": 0, "decode_steps": 0, "ttft_seconds": [None] * len(sequences)}
    original = llm.model_runner.run
    phase = None

    def timed_run(seqs, is_prefill, *args, **kwargs):
        nonlocal phase
        phase = "prefill" if is_prefill else "decode"
        if is_prefill:
            result["evaluated_prefill_tokens"] += sum(
                getattr(s, "num_scheduled_tokens", len(s) - s.num_cached_tokens) for s in seqs)
        sync(device)
        start = time.perf_counter()
        output = original(seqs, is_prefill, *args, **kwargs)
        sync(device)
        result[phase + "_seconds"] += time.perf_counter() - start
        return output

    llm.model_runner.run = timed_run
    sync(device)
    started = time.perf_counter()
    try:
        for seq in sequences:
            llm.scheduler.add(seq)
        while not llm.is_finished():
            previous = [s.num_completion_tokens for s in sequences]
            phase = None
            llm.step()
            if phase is None:
                raise RuntimeError("engine step did not call the instrumented runner")
            elapsed = time.perf_counter() - started
            delta = sum(s.num_completion_tokens - n for s, n in zip(sequences, previous))
            result["prefill_generated_tokens" if phase == "prefill" else "decode_tokens"] += delta
            result["decode_steps"] += phase == "decode"
            for i, seq in enumerate(sequences):
                if seq.num_completion_tokens and result["ttft_seconds"][i] is None:
                    result["ttft_seconds"][i] = elapsed
        sync(device)
    finally:
        llm.model_runner.run = original
    result["wall_seconds"] = time.perf_counter() - started
    result["generated_tokens_per_sequence"] = [s.num_completion_tokens for s in sequences]
    result["generated_tokens"] = sum(result["generated_tokens_per_sequence"])
    if result["generated_tokens"] != result["prefill_generated_tokens"] + result["decode_tokens"]:
        raise RuntimeError("generated-token phase accounting disagrees")
    if any(n != max_tokens for n in result["generated_tokens_per_sequence"]):
        raise RuntimeError("fixed-length benchmark did not generate the requested tokens")
    result.update(rates(result))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    ap.add_argument("--batch-sizes", default="1")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--warmup-trials", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--prompt-ids", help="JSON token array shared with reference_mlx.py")
    ap.add_argument("--save-prompt", help="write actual prompt token array for an identical reference workload")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--kv-blocks", type=int, default=0)
    ap.add_argument("--prefix-cache", choices=["cold", "warm"], default="cold")
    ap.add_argument("--output", help="local JSON evidence path")
    args = ap.parse_args()
    try:
        batches = [int(s) for s in args.batch_sizes.split(",")]
    except ValueError:
        ap.error("batch-sizes must be comma-separated integers")
    if not batches or min(batches) < 1 or min(args.trials, args.warmup_trials, args.prompt_len, args.max_tokens) < 1 or args.kv_blocks < 0:
        ap.error("require positive batch sizes/trials/warmup/prompt/max-tokens and nonnegative kv-blocks")
    logging.disable(logging.CRITICAL)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = pick_device(args.device)
    payload = metadata(dict(vars(args), resolved_device=device))
    payload["results"] = []
    try:
        if args.prefix_cache == "warm" and "enable_prefix_cache" not in Config.__dataclass_fields__:
            raise Unsupported("warm prefix measurement requires explicit enable_prefix_cache support")
        with verification_lock():
            options = {"enforce_eager": True, "tensor_parallel_size": 1, "device_type": device,
                       "max_num_seqs": max(batches)}
            if "enable_prefix_cache" in Config.__dataclass_fields__:
                options["enable_prefix_cache"] = args.prefix_cache == "warm"
            if args.kv_blocks:
                options["num_kvcache_blocks"] = args.kv_blocks
            llm = LLM(os.path.expanduser(args.model), **options)
            try:
                prompt = read_prompt_ids(args.prompt_ids) if args.prompt_ids else build_prompt(llm.tokenizer, args.prompt_len)
                if args.save_prompt:
                    write_evidence(args.save_prompt, prompt)
                payload["prompt_ids_sha256"] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                capacity = llm.model_runner.config.max_model_len
                if len(prompt) + args.max_tokens > capacity:
                    raise ValueError(f"actual prompt ({len(prompt)}) + output exceeds context ({capacity})")
                needed = math.ceil((len(prompt) + args.max_tokens) / Sequence.block_size) * max(batches)
                if needed > llm.model_runner.config.num_kvcache_blocks:
                    raise ValueError(f"benchmark needs {needed} KV blocks; increase --kv-blocks")
                payload["dtype"] = str(llm.model_runner.model.lm_head.weight.dtype)
                payload["max_model_len"] = capacity
                payload["num_kvcache_blocks"] = llm.model_runner.config.num_kvcache_blocks
                payload["engine_config"] = {key: getattr(llm.model_runner.config, key) for key in options if hasattr(llm.model_runner.config, key)}
                for batch in batches:
                    for _ in range(args.warmup_trials):
                        run_trial(llm, [prompt] * batch, args.max_tokens, device, args.prefix_cache)
                    trials = [run_trial(llm, [prompt] * batch, args.max_tokens, device, args.prefix_cache) for _ in range(args.trials)]
                    row = {"batch_size": batch, "validation": "UNVALIDATED" if batch > 1 else "single sequence timing only",
                           "prefix_cache": args.prefix_cache, "trials": trials}
                    row["mean"] = {key: statistics.mean(t[key] for t in trials) for key in (
                        "prefill_tokens_per_second", "decode_tokens_per_second", "output_tokens_per_second") if all(t[key] is not None for t in trials)}
                    payload["results"].append(row)
                    print(f"batch={batch} prompt={len(prompt)} {row['validation']} {row['mean']}")
                if device == "mps":
                    payload["device_allocated_bytes_at_end"] = torch.mps.current_allocated_memory()
                    payload["device_driver_bytes_at_end"] = torch.mps.driver_allocated_memory()
                if device == "cuda":
                    payload["device_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                payload["status"] = "measured"
            finally:
                close_engine(llm)
    except Unsupported as exc:
        payload.update(status="unsupported", error=str(exc))
    except Exception as exc:
        payload.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    payload["process_peak_rss_bytes"] = metadata()["process_peak_rss_bytes"]
    if args.output:
        write_evidence(args.output, payload)
    if payload["status"] != "measured":
        print(payload["error"], file=sys.stderr)
        return 2 if payload["status"] == "unsupported" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
