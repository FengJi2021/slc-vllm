#!/usr/bin/env python3
"""Run a local model/device matrix sequentially under the common resource lock."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verification import (LOCK_ENV, metadata, physical_memory_bytes,
                                verification_lock, write_evidence)


def validate_manifest(manifest):
    if manifest.get("schema_version") != 1 or not manifest.get("jobs"):
        raise ValueError("manifest requires schema_version=1 and nonempty jobs")
    names = set()
    for job in manifest["jobs"]:
        name = job.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("job names must be nonempty and unique")
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("job name must be a filename")
        names.add(name)
        command = job.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(s, str) for s in command):
            raise ValueError("command must be a nonempty string array")
        if job.get("timeout_seconds", 0) <= 0 or job.get("minimum_memory_gib", 0) < 0:
            raise ValueError("require positive timeout_seconds and nonnegative minimum_memory_gib")


def run_job(job, fd, output_dir):
    result = {"name": job["name"], "command": job["command"], "status": "failed"}
    if physical_memory_bytes() < job.get("minimum_memory_gib", 0) * 1024**3:
        return dict(result, status="unsupported", reason="host memory below configured minimum")
    if job.get("state", "ready") != "ready":
        return dict(result, status="unsupported", reason=job.get("reason", "feature awaits certification"))
    command = [sys.executable if s == "{python}" else os.path.expanduser(s.replace("{output_dir}", str(output_dir))) for s in job["command"]]
    log_path = output_dir / (job["name"] + ".log")
    started = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, **{LOCK_ENV: str(fd)}),
                                   pass_fds=(fd,), start_new_session=True,
                                   cwd=Path(__file__).resolve().parents[1])
        try:
            code = process.wait(timeout=job["timeout_seconds"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            # Kill descendants too: a timed-out model must not overlap the next job.
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            # A parent can exit while a descendant ignores TERM. Always reap
            # the entire group before releasing the resource slot.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return dict(result, status="timeout", elapsed_seconds=time.monotonic() - started,
                        log=str(log_path))
    return dict(result, status="passed" if code == 0 else "unsupported" if code == 2 else "failed",
                returncode=code, elapsed_seconds=time.monotonic() - started, log=str(log_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="config/verification.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--lock-timeout", type=float, default=600)
    parser.add_argument("--command", nargs=argparse.REMAINDER,
                        help="hold the same lock for one external command (e.g. a server lifetime)")
    args = parser.parse_args()
    evidence = metadata(vars(args))
    evidence["jobs"] = []
    try:
        Path(args.output).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        if args.command:
            manifest = {"schema_version": 1, "jobs": [{"name": "external", "command": args.command,
                         "timeout_seconds": 3600}]}
        else:
            with open(args.manifest) as handle:
                manifest = json.load(handle)
        validate_manifest(manifest)
        evidence["manifest"] = manifest
        with verification_lock(args.lock_timeout) as fd:
            for job in manifest["jobs"]:
                result = run_job(job, fd, Path(args.output).expanduser().resolve().parent)
                evidence["jobs"].append(result)
                print(f"[{result['status']}] {job['name']}", flush=True)
                evidence["status"] = "passed" if all(j["status"] == "passed" for j in evidence["jobs"]) else "failed"
                write_evidence(args.output, evidence)
    except (OSError, ValueError, TimeoutError) as exc:
        evidence.update(status="failed", error=str(exc))
    except KeyboardInterrupt:
        evidence.update(status="failed", error="interrupted")
    write_evidence(args.output, evidence)
    return 0 if evidence.get("status") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
