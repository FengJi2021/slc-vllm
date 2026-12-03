from collections import deque

from dvllm.config import Config
from dvllm.engine.seq import Sequence, SequenceStatus
from dvllm.engine.block_manager import BlockManager


class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.prefill_chunk_size = config.prefill_chunk_size
        self.max_model_len = config.max_model_len
        self.eos = config.eos
        self.eos_token_ids = set(
            config.eos if isinstance(config.eos, (list, tuple, set)) else [config.eos]
        )
        self.block_manager = BlockManager(
            config.num_kvcache_blocks,
            config.kvcache_block_size,
            config.enable_prefix_cache,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self._last_was_prefill = False

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        capacity = min(
            self.max_model_len,
            len(self.block_manager.blocks) * self.block_manager.block_size,
        )
        if len(seq) + seq.max_tokens > capacity:
            raise ValueError(
                "prompt plus max_tokens exceeds model or KV cache capacity"
            )
        seq.block_size = self.block_manager.block_size
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # Bound resident requests, not only the number selected for one step.
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            if not self.block_manager.can_allocate(seq):
                break
            self.waiting.popleft()
            self.block_manager.allocate(seq)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
        prefills = [
            s
            for s in self.running
            if s.num_cached_tokens < len(s) - 1 or not s.num_completion_tokens
        ]
        decodes = [s for s in self.running if s not in prefills]
        # Separate calls keep CUDA and SDPA metadata homogeneous. At most one
        # bounded prefill batch can run between decode batches.
        if prefills and not (decodes and self._last_was_prefill):
            budget = self.max_num_batched_tokens
            scheduled = []
            for seq in prefills:
                if budget == 0:
                    break
                count = min(len(seq) - seq.num_cached_tokens, budget)
                if self.prefill_chunk_size:
                    count = min(count, self.prefill_chunk_size)
                seq.num_scheduled_tokens = count
                budget -= count
                scheduled.append(seq)
            self._last_was_prefill = True
            return scheduled, True
        scheduled = []
        for seq in decodes:
            if seq not in self.running:
                continue
            if len(scheduled) >= self.max_num_batched_tokens:
                break
            while not self.block_manager.can_append(seq):
                victims = [
                    s
                    for s in reversed(self.running)
                    if s is not seq and s not in scheduled
                ]
                if not victims:
                    self.running.remove(seq)
                    self.preempt(seq)
                    break
                victim = victims[0]
                self.running.remove(victim)
                self.preempt(victim)
            else:
                self.block_manager.may_append(seq)
                seq.num_scheduled_tokens = 1
                scheduled.append(seq)
        self._last_was_prefill = False
        if not scheduled and not self.is_finished():
            # Preemption freed pages; retry without making an empty model call.
            return self.schedule()
        return scheduled, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def abort(self, seq: Sequence):
        for collection in (self.running, self.waiting):
            if seq in collection:
                collection.remove(seq)
        if seq.block_table:
            self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.FINISHED

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None]):
        # Validate the whole result before mutating any request.
        if len(seqs) != len(token_ids):
            raise RuntimeError("runner must return one result per scheduled sequence")
        for seq, token_id in zip(seqs, token_ids):
            ready = seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq)
            if ready != (token_id is not None):
                raise RuntimeError(
                    "runner sampled an incomplete prefill or omitted a ready sequence"
                )
        for seq, token_id in zip(seqs, token_ids):
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            self.block_manager.mark_computed(seq)
            if token_id is None:
                continue
            seq.append_token(token_id)
            if (
                not seq.ignore_eos and token_id in self.eos_token_ids
            ) or seq.num_completion_tokens >= seq.max_tokens:
                self.abort(seq)
