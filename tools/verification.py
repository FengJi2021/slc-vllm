"""Shared local verification plumbing; imports no inference libraries."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

LOCK_PATH = Path.home() / ".cache/slc-vllm/verification.lock"
LOCK_ENV = "SLC_VERIFICATION_LOCK_FD"


class Unsupported(RuntimeError):
    """Requested coverage cannot be established by this checkout."""


@contextmanager
def verification_lock(timeout=600):
    """Serialize heavy jobs, including descendants; never unlink the lock.

    An orchestrator passes the open descriptor explicitly with pass_fds. An
    environment variable alone cannot bypass the lock: its inode must match.
    """
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    inherited = os.environ.get(LOCK_ENV)
    valid_inherited = False
    if inherited:
        try:
            fd = int(inherited)
            actual, expected = os.fstat(fd), LOCK_PATH.stat()
            valid_inherited = (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
        except (ValueError, OSError):
            pass
    if valid_inherited:
        yield fd
        return
    with LOCK_PATH.open("a+") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"verification resource busy: {LOCK_PATH}")
                time.sleep(0.1)
        previous = os.environ.get(LOCK_ENV)
        os.environ[LOCK_ENV] = str(handle.fileno())
        try:
            yield handle.fileno()
        finally:
            if previous is None:
                os.environ.pop(LOCK_ENV, None)
            else:
                os.environ[LOCK_ENV] = previous
            fcntl.flock(handle, fcntl.LOCK_UN)


def native_prompt(tokenizer, text, *, tokenize=True):
    """Use a checkpoint's own chat template, or plain text for base models."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=tokenize,
            add_generation_prompt=True,
        )
    return tokenizer.encode(text, add_special_tokens=True) if tokenize else text



def build_prompt(tokenizer, target_len):
    """Keep the native template intact; report its actual tokenized length."""
    body = "Explain what a KV cache is. "
    while True:
        ids = native_prompt(tokenizer, body)
        if len(ids) >= target_len:
            return ids
        body += "Include a detailed technical explanation. "


def read_prompt_ids(path):
    with open(path) as handle:
        ids = json.load(handle)
    if not isinstance(ids, list) or not ids or not all(type(token) is int and token >= 0 for token in ids):
        raise ValueError("prompt IDs must be a nonempty JSON array of nonnegative integers")
    return ids


def close_engine(llm):
    # A bound atexit method retains model + cache even after del llm.
    import atexit
    atexit.unregister(llm.exit)
    llm.exit()


def release_memory(device):
    import gc
    import torch
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def physical_memory_bytes():
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def metadata(config=None):
    harness_root = Path(__file__).resolve().parents[1]
    root = Path(os.environ.get("SLC_ENGINE_ROOT", harness_root)).resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    chip = platform.processor()
    if sys.platform == "darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    packages = {}
    for name in ("torch", "transformers", "mlx-lm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "commit": git("rev-parse", "HEAD"),
        "harness_commit": subprocess.check_output(["git", "-C", str(harness_root), "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(git("status", "--porcelain")),
        "command": [sys.executable, *sys.argv],
        "machine": {"system": platform.system(), "release": platform.release(),
                    "architecture": platform.machine(), "processor": chip,
                    "memory_bytes": physical_memory_bytes()},
        "python": platform.python_version(), "packages": packages,
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "config": config or {},
    }


def write_evidence(path, payload):
    """Atomic publication avoids half-written results after interruption."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
