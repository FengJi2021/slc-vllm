#!/usr/bin/env python3
"""Run test/parity.py for every model and device in config/verification.json.

    uv run python tools/local_verify.py

Each run is its own process, so one model's memory is gone before the next
loads. Results go to ~/.cache/slc-vllm/verification as JSON.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path.home() / ".cache/slc-vllm/verification"


def main():
    config = json.loads((ROOT / "config/verification.json").read_text())
    results = {}
    for model in config["models"]:
        for device in config["devices"]:
            name = f"{Path(model).name}-{device}"
            print(f"== {name}", flush=True)
            results[name] = subprocess.run([
                sys.executable, str(ROOT / "test/parity.py"), "--model", model,
                "--device", device, "--output", str(OUTPUT / f"{name}.json"),
            ]).returncode
    for name, code in results.items():
        print(f"[{'ok' if code == 0 else 'FAIL'}] {name}")
    return 1 if any(results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
