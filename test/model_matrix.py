#!/usr/bin/env python3
"""Expand local checkpoints/devices into serial verification jobs (no downloads)."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verification import write_evidence
from tools.local_verify import validate_manifest


def build_manifest(models, devices, modes, chunk_sizes, timeout, memory_gib):
    jobs = []
    for index, model in enumerate(models):
        for device in devices:
            for mode in modes:
                for chunk in chunk_sizes:
                    name = f"model{index}-{device}-{mode}-chunk{chunk}"
                    command = ["{python}", "test/parity.py", "--model", model,
                               "--device", device, "--mode", mode,
                               "--prefill-chunk-size", str(chunk),
                               "--output", "{output_dir}/" + name + ".json"]
                    job = {"name": name, "command": command, "timeout_seconds": timeout,
                           "minimum_memory_gib": memory_gib}
                    if not Path(model).expanduser().is_dir():
                        job.update(state="unsupported", reason="local checkpoint not present; no automatic download")
                    jobs.append(job)
    manifest = {"schema_version": 1, "jobs": jobs}
    validate_manifest(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["~/huggingface/Qwen3-0.6B"])
    parser.add_argument("--devices", nargs="+", choices=["cpu", "mps", "cuda"], default=["cpu", "mps"])
    parser.add_argument("--modes", nargs="+", choices=["serial", "batch", "prefix"], default=["serial"])
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[0])
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--minimum-memory-gib", type=float, default=8)
    parser.add_argument("--output", required=True, help="generated manifest JSON, then pass to tools/local_verify.py")
    args = parser.parse_args()
    if min(args.chunk_sizes) < 0:
        parser.error("chunk sizes must be nonnegative")
    manifest = build_manifest(args.models, args.devices, args.modes, args.chunk_sizes,
                              args.timeout, args.minimum_memory_gib)
    write_evidence(args.output, manifest)
    print(json.dumps({"manifest": args.output, "jobs": len(manifest["jobs"])}))


if __name__ == "__main__":
    main()
