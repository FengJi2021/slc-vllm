#!/usr/bin/env python3
"""Warm, fresh-prefill latency/throughput measurements with exact token counts.

PYTHONPATH=. python test/benchmark_latency.py --device mps --output result.json
The shared verification lock serializes model runs on the same host.
"""
import argparse
import atexit
import fcntl
import gc
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def hardware():
    chip = platform.processor() or platform.machine()
    memory = None
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    return chip, memory


def check_engine_root(path):
    """Return the checkout to measure, or exit if timings could be misattributed.

    The result records the commit of ``--engine-root``. A nested directory
    would report its enclosing repository's commit, and a checkout without a
    package would fall through to another dvllm on the path. Run this before
    importing any engine module.
    """
    root = Path(path).expanduser().resolve()
    try:
        top = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                                      stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        top = ""
    if not top or Path(top).resolve() != root:
        raise SystemExit(f"--engine-root must be a Git worktree root: {root}")
    sys.path.insert(0, str(root))
    spec = importlib.util.find_spec("dvllm")
    if not (spec and spec.origin and Path(spec.origin).resolve().is_relative_to(root / "dvllm")):
        raise SystemExit(f"dvllm does not resolve inside --engine-root: {root}")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "huggingface/Qwen3-0.6B")
    parser.add_argument("--device", default="mps", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout to import and measure (for baseline comparisons)")
    args = parser.parse_args()
    root = check_engine_root(args.engine_root)

    import torch
    from dvllm import LLM, SParams
    from dvllm.engine.seq import Sequence
    from dvllm.server.worker import RequestSampler, SamplingConfig

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()
        elif args.device == "cuda":
            torch.cuda.synchronize()

    def memory():
        if args.device == "mps":
            return torch.mps.driver_allocated_memory()
        if args.device == "cuda":
            return torch.cuda.memory_reserved()
        return None

    lock_path = Path.home() / ".cache/slc-vllm/verification.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        llm = LLM(str(args.model.expanduser()), enforce_eager=True, device_type=args.device,
                  max_model_len=2048, num_kvcache_blocks=16, max_num_seqs=1)
        sampler = RequestSampler()
        sampler.cfg = SamplingConfig(temperature=0.0)
        llm.model_runner.sampler = sampler
        rows = []
        memory_key = ("sampled_driver_memory_bytes" if args.device == "mps"
                      else "sampled_reserved_memory_bytes")
        try:
            for target in (128, 512, 1536):
                marker = "PAYLOAD_MARKER"
                template = llm.tokenizer.apply_chat_template(
                    [{"role": "user", "content": "Read the following and explain it. "
                      + marker + "\nExplain the main points."}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                prefix, suffix = template.split(marker)
                prefix_ids = llm.tokenizer.encode(prefix, add_special_tokens=False)
                suffix_ids = llm.tokenizer.encode(suffix, add_special_tokens=False)
                filler = llm.tokenizer.encode("Cache blocks hold previous keys and values. " * 400,
                                              add_special_tokens=False)
                ids = prefix_ids + filler[:target - len(prefix_ids) - len(suffix_ids)] + suffix_ids
                if len(ids) != target:
                    raise ValueError("Chat template does not fit the requested prompt length")
                trials = []
                for trial in range(4):
                    llm.scheduler.block_manager.hash_to_block_id.clear()
                    seq = Sequence(ids, SParams(temperature=1e-5, max_tokens=64, ignore_eos=True))
                    sampler.seq = seq
                    llm.scheduler.add(seq)
                    sync()
                    start = time.perf_counter()
                    llm.step()
                    sync()
                    first = time.perf_counter()
                    observed_memory = memory()
                    while not seq.is_finished:
                        llm.step()
                        sample = memory()
                        if sample is not None:
                            observed_memory = max(observed_memory, sample)
                    sync()
                    end = time.perf_counter()
                    if seq.num_completion_tokens != 64:
                        raise RuntimeError("Trial did not generate the required 64 tokens")
                    row = dict(prompt_tokens=len(ids), output_tokens=seq.num_completion_tokens,
                               prefill_s=first-start, decode_s=end-first, ttft_s=first-start,
                               prefill_tps=len(ids)/(first-start),
                               decode_tps=(seq.num_completion_tokens-1)/(end-first))
                    if observed_memory is not None:
                        row[memory_key] = observed_memory
                    print(json.dumps(dict(target=target, trial=trial, warmup=trial == 0, **row)), flush=True)
                    if trial:
                        trials.append(row)
                    gc.collect()
                metrics = ["ttft_s", "prefill_tps", "decode_tps"]
                if observed_memory is not None:
                    metrics.append(memory_key)
                rows.append(dict(prompt_tokens=target, trials=trials,
                                 mean={key: statistics.mean(row[key] for row in trials) for key in metrics}))
            chip, unified_memory = hardware()
            result = dict(
                engine="dvllm", model=args.model.name, device=args.device,
                dtype=str(llm.model_runner.model.lm_head.weight.dtype),
                commit=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
                dirty=bool(subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip()),
                chip=chip, unified_memory_bytes=unified_memory,
                python=platform.python_version(), torch=torch.__version__, max_tokens=64,
                warmups_per_length=1, trials_per_length=3, rows=rows,
                limitations=["Application and OS workloads are not controlled; interpret small changes cautiously.",
                             "Memory is sampled device allocation, not an instrumented peak.",
                             "TTFT is engine step latency; it excludes tokenization and HTTP transport."],
            )
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        finally:
            atexit.unregister(llm.exit)
            llm.exit()


if __name__ == "__main__":
    main()
