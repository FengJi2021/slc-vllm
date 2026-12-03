#!/usr/bin/env python3
"""Measure mlx-lm on the workload of test/benchmark_latency.py (PR #5).

Run it in an environment that has mlx-lm, not this repo's:

    python test/reference_mlx.py --output /tmp/mlx.json
"""
import argparse
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verification import metadata, verification_lock, write_evidence

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

MAX_TOKENS = 64


def build_prompt(tokenizer, length):
    """The same token ids as benchmark_latency.py; change both together."""
    marker = "PAYLOAD_MARKER"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Read the following and explain it. "
          + marker + "\nExplain the main points."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prefix, suffix = (tokenizer.encode(part, add_special_tokens=False) for part in template.split(marker))
    filler = tokenizer.encode("Cache blocks hold previous keys and values. " * 400, add_special_tokens=False)
    return prefix + filler[:length - len(prefix) - len(suffix)] + suffix


def run_trial(model, ids):
    mx.reset_peak_memory()
    start = time.perf_counter()
    first, count = None, 0
    # generate_step computes the next token ahead of time, so synchronizing at
    # the first yield would charge that extra work to TTFT.
    for _ in generate_step(mx.array(ids), model, max_tokens=MAX_TOKENS, sampler=make_sampler(temp=0)):
        first = first or time.perf_counter()
        count += 1
    mx.synchronize()
    end = time.perf_counter()
    mx.clear_cache()
    return {"ttft_s": first - start, "prefill_tps": len(ids) / (first - start),
            "decode_tps": (count - 1) / (end - first), "peak_memory_bytes": mx.get_peak_memory()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows = []
    with verification_lock():
        model, tokenizer = load(str(Path(args.model).expanduser()))
        for length in (128, 512, 1536):
            ids = build_prompt(tokenizer, length)
            run_trial(model, ids)  # warmup
            trials = [run_trial(model, ids) for _ in range(3)]
            mean = {key: statistics.mean(t[key] for t in trials) for key in trials[0]}
            rows.append({"prompt_tokens": len(ids), "trials": trials, "mean": mean})
            print(len(ids), mean, flush=True)
    write_evidence(args.output, {**metadata(vars(args)), "rows": rows})


if __name__ == "__main__":
    main()
