#!/usr/bin/env python3
"""Run test/parity.py for every model and device in config/verification.json.

    uv run python tools/local_verify.py

Each run is its own process, so one model's memory is gone before the next
loads. Each matrix gets a new directory under ~/.cache/slc-vllm/verification.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path.home() / ".cache/slc-vllm/verification"
sys.path.insert(0, str(ROOT))
from tools.verification import write_evidence


def run_matrix(config, output):
    pairs = [(str(Path(model).expanduser().resolve()), device)
             for model in config["models"] for device in config["devices"]]
    if not pairs:
        raise ValueError("verification matrix must have at least one model and device")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=output))
    print(f"Evidence: {run_dir}", flush=True)
    results = []
    for i, (model, device) in enumerate(pairs, 1):
        evidence = run_dir / f"{i:03d}.json"
        print(f"== {model} ({device})", flush=True)
        row = {"model": model, "device": device, "exit_code": None,
               "status": "failed", "evidence": None}
        try:
            row["exit_code"] = subprocess.run([
                sys.executable, str(ROOT / "test/parity.py"), "--model", model,
                "--device", device, "--output", str(evidence),
            ]).returncode
            report = json.loads(evidence.read_text())
            status = {0: "passed", 1: "failed", 2: "unsupported"}.get(row["exit_code"])
            if not isinstance(report, dict) or status is None or report.get("status") != status:
                raise ValueError("result does not match the parity process exit code")
            row.update(status=status, evidence=evidence.name)
        except (OSError, ValueError) as exc:
            row["error"] = str(exc)
        results.append(row)
        print(f"[{row['status']}] {model} ({device})", flush=True)
    passed = all(row["status"] == "passed" for row in results)
    write_evidence(run_dir / "summary.json", {"status": "passed" if passed else "failed", "runs": results})
    return 0 if passed else 1


def main():
    config = json.loads((ROOT / "config/verification.json").read_text())
    return run_matrix(config, OUTPUT)


if __name__ == "__main__":
    sys.exit(main())
