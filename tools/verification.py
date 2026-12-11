"""Shared helpers for the local verification scripts (no model code here)."""
import atexit
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gc
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

HARNESS_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = Path.home() / ".cache/slc-vllm/verification.lock"


class Unsupported(RuntimeError):
    """The engine under test lacks a feature this check needs."""


@contextmanager
def verification_lock():
    """Run one heavy job at a time on this machine; later jobs queue.

    Waiting has no timeout: queueing behind an hour-long run is normal. The
    kernel releases the lock when its holder exits, so never delete the file.
    """
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("waiting for another verification job to finish", file=sys.stderr, flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def native_prompt(tokenizer, text, *, tokenize=True):
    """Use the checkpoint's own chat template, or plain text for base models.

    Thinking is off so that the answer, not a reasoning preamble, falls inside
    the compared tokens. Templates without that switch ignore it.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=tokenize,
            add_generation_prompt=True, enable_thinking=False,
        )
    return tokenizer.encode(text) if tokenize else text


def close_engine(llm):
    # LLMEngine registers its own exit with atexit, which would keep the model
    # and KV cache alive after the last reference here is gone.
    atexit.unregister(llm.exit)
    llm.exit()


def release_memory(device):
    import torch
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def engine_root(path=None):
    """The engine checkout to measure: SLC_ENGINE_ROOT, or ``path`` if given.

    It must be a Git worktree root, so the commit recorded with the evidence is
    the commit of the code that ran (a nested directory reports its parent's).
    """
    name = "SLC_ENGINE_ROOT" if path is None else "Engine root"
    source = os.environ.get("SLC_ENGINE_ROOT", HARNESS_ROOT) if path is None else path
    root = Path(source).expanduser().resolve()
    try:
        top = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        top = ""
    if not top or Path(top).resolve() != root:
        raise SystemExit(f"{name} must be a Git worktree root: {root}")
    return root


def use_engine_checkout(root):
    """Put ``root`` first on the import path and check dvllm resolves inside it.

    Python can fall through to the harness or an installed engine if the
    checkout has no package. Call this before importing any engine module.
    """
    sys.path.insert(0, str(root))
    spec = importlib.util.find_spec("dvllm")
    if not (spec and spec.origin and Path(spec.origin).resolve().is_relative_to(root / "dvllm")):
        raise SystemExit(f"dvllm does not resolve inside the selected engine checkout: {root}")


def metadata(config):
    """What was measured, and on which machine."""
    def git(root, *args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    root = engine_root()
    chip = platform.processor()
    if sys.platform == "darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "engine_commit": git(root, "rev-parse", "HEAD"),
        "engine_dirty": bool(git(root, "status", "--porcelain")),
        "harness_commit": git(HARNESS_ROOT, "rev-parse", "HEAD"),
        "chip": chip,
        "packages": {name: version(name) for name in ("torch", "transformers", "mlx-lm")},
        "config": config,
    }


def write_evidence(path, payload):
    """Write JSON with home-relative paths, so it can be shared as is."""
    text = json.dumps(payload, indent=2, allow_nan=False).replace(str(Path.home()), "~")
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n")
