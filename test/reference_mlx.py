#!/usr/bin/env python3
"""Run in an isolated mlx-lm environment on the same weights and prompt IDs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verification import (build_prompt, metadata, read_prompt_ids,
                                verification_lock, write_evidence)


def run_trial(model, ids, max_tokens):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler
    mx.synchronize()
    mx.reset_peak_memory()
    started = time.perf_counter()
    first = None
    tokens = []
    # generate_step creates a fresh KV cache for each call and yields Python
    # ints. It pipelines lookahead; synchronizing at first yield would charge
    # that extra work to TTFT. The int already establishes first-token readiness.
    for token, _ in generate_step(mx.array(ids), model, max_tokens=max_tokens,
                                  sampler=make_sampler(temp=0)):
        if first is None:
            first = time.perf_counter()
        tokens.append(int(token))
    mx.synchronize()
    end = time.perf_counter()
    if len(tokens) != max_tokens or first is None:
        raise RuntimeError("reference did not generate the fixed requested token count")
    return {"prompt_tokens": len(ids), "generated_tokens": len(tokens),
            "prefill_generated_tokens": 1, "decode_tokens": len(tokens) - 1,
            "ttft_seconds": first - started, "prefill_seconds": first - started,
            "decode_seconds": end - first, "wall_seconds": end - started,
            "prefill_tokens_per_second": len(ids) / (first - started),
            "decode_tokens_per_second": (len(tokens) - 1) / (end - first),
            "output_tokens_per_second": len(tokens) / (end - started),
            "allocator_peak_memory_bytes": mx.get_peak_memory()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--prompt-ids", help="JSON token array exported by benchmark.py --save-prompt")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup-trials", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if min(args.prompt_len, args.max_tokens, args.trials, args.warmup_trials) < 1:
        parser.error("lengths and trial counts must be positive")
    payload = metadata(vars(args))
    payload.update(engine="mlx-lm", prefix_cache="cold", device="gpu")
    try:
        with verification_lock():
            import mlx.core as mx
            from mlx_lm import load
            from mlx.utils import tree_flatten
            model_path = Path(args.model).expanduser()
            if not model_path.is_dir():
                raise ValueError("reference requires local weights; download separately")
            model, tokenizer = load(str(model_path))
            ids = read_prompt_ids(args.prompt_ids) if args.prompt_ids else build_prompt(tokenizer, args.prompt_len)
            payload["prompt_ids_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            payload["mlx_version"] = mx.__version__
            payload["parameter_dtypes"] = sorted({str(value.dtype) for _, value in tree_flatten(model.parameters())})
            for _ in range(args.warmup_trials):
                run_trial(model, ids, args.max_tokens)
                gc.collect()
                mx.clear_cache()
            trials = []
            for _ in range(args.trials):
                trials.append(run_trial(model, ids, args.max_tokens))
                gc.collect()
                mx.clear_cache()
            payload["trials"] = trials
            payload["mean"] = {key: statistics.mean(t[key] for t in trials) for key in (
                "ttft_seconds", "prefill_tokens_per_second", "decode_tokens_per_second",
                "output_tokens_per_second", "allocator_peak_memory_bytes")}
            payload["status"] = "measured"
            payload["limitations"] = [
                "MLX allocator peak and PyTorch process RSS/driver allocation have different scopes.",
                "Timing includes the library's pipelined token generation; first yield is a materialized token.",
                "Each trial creates a fresh KV cache; warmup excludes model load and first iteration.",
            ]
    except Exception as exc:
        payload.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    write_evidence(args.output, payload)
    print(json.dumps({"status": payload["status"], "mean": payload.get("mean"), "error": payload.get("error")}))
    return 0 if payload["status"] == "measured" else 1


if __name__ == "__main__":
    sys.exit(main())
