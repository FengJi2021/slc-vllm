"""One engine thread with bounded opt-in continuous request batching.

Every request owns its sampling and streaming state. The engine is only
called on this thread; arrivals and cancellations are observed between steps.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from dvllm.engine.seq import Sequence
from dvllm.sparams import SParams
from dvllm.layers.sampler import Sampler

logger = logging.getLogger(__name__)


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0


class RequestSampler(Sampler):
    """Compatibility adapter for older single-request parity tools."""

    def __init__(self):
        super().__init__()
        self.cfg = SamplingConfig()
        self.seq = None

    def forward(self, logits, temperatures=None, *, seqs=None):
        if seqs is not None and len(seqs) != 1:
            raise ValueError(
                "RequestSampler supports one request; use Sampler for batches"
            )
        seq = self.seq or (seqs[0] if seqs else None)
        state = SimpleNamespace(
            sampling_params=SParams(**vars(self.cfg)),
            completion_token_ids=seq.completion_token_ids if seq is not None else [],
        )
        return super().forward(logits.reshape(-1, logits.shape[-1])[-1:], seqs=[state])


@dataclass
class Job:
    prompt_ids: list[int]
    max_tokens: int
    sampling: SamplingConfig
    stop: list[str]
    stop_token_ids: set[int]
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue
    cancelled: threading.Event = field(default_factory=threading.Event)
    enqueued_at: float = field(default_factory=time.perf_counter)

    def emit(self, *event):
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)


def _partial_suffix_len(text: str, needles: list[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a needle."""
    best = 0
    for n in needles:
        for k in range(min(len(n) - 1, len(text)), 0, -1):
            if text.endswith(n[:k]):
                best = max(best, k)
                break
    return best


@dataclass
class _Active:
    job: Job
    seq: Sequence
    started_at: float = field(default_factory=time.perf_counter)
    first_at: float | None = None
    emitted_len: int = 0
    observed_tokens: int = 0


class EngineWorker:
    """The default remains serialized; max_active > 1 opts into batching."""

    def __init__(self, engine, max_active=1, max_queue_size=128):
        if max_active < 1 or max_queue_size < 1:
            raise ValueError("worker limits must be positive")
        if max_active > engine.scheduler.max_num_seqs:
            raise ValueError("worker concurrency exceeds scheduler capacity")
        self.engine = engine
        self.tokenizer = engine.tokenizer
        self.scheduler = engine.scheduler
        self.max_active = max_active
        self.jobs: queue.Queue[Job | None] = queue.Queue(maxsize=max_queue_size)
        self.active: dict[int, _Active] = {}
        self.stopping = threading.Event()
        self.thread = threading.Thread(
            target=self._loop, name="dvllm-worker", daemon=True
        )

    def start(self):
        self.thread.start()

    def close(self):
        self.stopping.set()
        if self.thread.is_alive():
            self.thread.join()

    def submit(self, job: Job):
        self.jobs.put_nowait(job)

    def queue_size(self) -> int:
        return self.jobs.qsize() + len(self.active)

    def _abort(self, seq):
        self.scheduler.abort(seq)

    def _admit(self, job):
        if job.cancelled.is_set():
            return
        try:
            sp = SParams(max_tokens=job.max_tokens, **vars(job.sampling))
            seq = Sequence(job.prompt_ids, sp)
            self.scheduler.add(seq)
            self.active[seq.seq_id] = _Active(job, seq)
        except Exception as exc:
            job.emit("error", f"{type(exc).__name__}: {exc}")

    def _loop(self):
        try:
            while not self.stopping.is_set():
                if not self.active:
                    try:
                        job = self.jobs.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if job is None:
                        break
                    self._admit(job)
                while len(self.active) < self.max_active:
                    try:
                        job = self.jobs.get_nowait()
                    except queue.Empty:
                        break
                    if job is None:
                        self.stopping.set()
                        break
                    self._admit(job)
                for key, state in list(self.active.items()):
                    if state.job.cancelled.is_set():
                        self._abort(state.seq)
                        del self.active[key]
                if not self.active or self.stopping.is_set():
                    continue
                try:
                    self.engine.step()
                    for key, state in list(self.active.items()):
                        if self._advance(state):
                            del self.active[key]
                except Exception as exc:
                    logger.exception("generation failed")
                    # A failed batched forward may have written any page in the
                    # batch. Release all residents and invalidate cached hashes.
                    for state in self.active.values():
                        self._abort(state.seq)
                        state.job.emit("error", f"{type(exc).__name__}: {exc}")
                    self.active.clear()
                    self.scheduler.block_manager.hash_to_block_id.clear()
        finally:
            for state in self.active.values():
                self._abort(state.seq)
                state.job.emit("error", "server shutting down")
            self.active.clear()
            while True:
                try:
                    job = self.jobs.get_nowait()
                except queue.Empty:
                    break
                if job is not None and not job.cancelled.is_set():
                    job.emit("error", "server shutting down")

    def _advance(self, state):
        job, seq = state.job, state.seq
        if seq.num_completion_tokens == state.observed_tokens:
            return False  # an incomplete prefill chunk emits no token/event
        state.observed_tokens = seq.num_completion_tokens
        if state.first_at is None:
            state.first_at = time.perf_counter()
        ids = seq.completion_token_ids
        reason = None
        if ids and ids[-1] in job.stop_token_ids:
            ids = ids[:-1]
            reason = "stop"
        elif seq.is_finished:
            reason = "length"
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        if job.stop:
            max_stop = max(len(s) for s in job.stop)
            search_from = max(0, state.emitted_len - max_stop)
            hits = [i for s in job.stop if (i := text.find(s, search_from)) != -1]
            if hits:
                text = text[: min(hits)]
                reason = "stop"
        if reason is None:
            safe = text.rstrip("�")
            if job.stop:
                safe = safe[: len(safe) - _partial_suffix_len(safe, job.stop)]
            if len(safe) > state.emitted_len:
                state.emitted_len = len(safe)
                job.emit("text", safe)
            return False
        self._abort(seq)
        ended = time.perf_counter()
        n_out = seq.num_completion_tokens
        stats = {
            "prompt_tokens": len(job.prompt_ids),
            "completion_tokens": n_out,
            "queue_s": state.started_at - job.enqueued_at,
            "ttft_s": state.first_at - state.started_at,
            "total_s": ended - state.started_at,
            "decode_tps": (n_out - 1) / (ended - state.first_at) if n_out > 1 else 0.0,
        }
        logger.info(
            "done: prompt=%d completion=%d queue=%.2fs ttft=%.2fs total=%.2fs decode=%.1f tok/s finish=%s",
            stats["prompt_tokens"],
            n_out,
            stats["queue_s"],
            stats["ttft_s"],
            stats["total_s"],
            stats["decode_tps"],
            reason,
        )
        job.emit("done", text, reason, stats)
        return True
