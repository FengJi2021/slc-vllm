#!/usr/bin/env python3
"""Time the MLX generator on the same prompts as benchmark_latency.py.

These are streaming-generator timings, not matched engine-step timings.
Run it in an environment that has mlx-lm, not this repo's:

    python test/reference_mlx.py --output mlx.json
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
TIMING = {
    "mode": "mlx_generate_step_stream",
    "first_yield": "Includes scheduling the next token before yielding the first token.",
    "remaining_yields": "Ends after iterator exhaustion and synchronization, including final lookahead work.",
    "comparison": "Not matched to the synchronized dvllm engine-step timing boundary.",
}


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
    # The generator schedules the next token before yielding each token.
    # The first yield is a streaming boundary, not the end of prefill alone.
    for _ in generate_step(mx.array(ids), model, max_tokens=MAX_TOKENS, sampler=make_sampler(temp=0)):
        first = first or time.perf_counter()
        count += 1
    mx.synchronize()
    end = time.perf_counter()
    mx.clear_cache()
    if count != MAX_TOKENS:
        raise RuntimeError(f"expected {MAX_TOKENS} yielded tokens, got {count}")
    return {"first_yield_s": first - start, "prompt_tokens_per_first_yield_s": len(ids) / (first - start),
            "remaining_yield_tps": (count - 1) / (end - first), "peak_memory_bytes": mx.get_peak_memory()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    evidence = metadata(vars(args))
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
    write_evidence(args.output, {**evidence, "timing": TIMING, "rows": rows})


if __name__ == "__main__":
    main()
