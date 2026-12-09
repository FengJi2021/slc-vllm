from collections import deque
import xxhash
import numpy as np

from dvllm.engine.seq import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_cache=False):
        self.enable_prefix_cache = enable_prefix_cache
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        assert not seq.block_table
        h = -1
        cache_miss = not self.enable_prefix_cache
        for i in range(seq.num_blocks):
            tokens = seq.block(i)
            h = self.compute_hash(tokens, h) if len(tokens) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            # Keep at least one query token to compute next-token logits. Only
            # full, computed blocks are published, never partial writable pages.
            if (i + 1) * self.block_size >= len(seq):
                cache_miss = True
            if block_id == -1 or self.blocks[block_id].token_ids != tokens:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                self._allocate_block(block_id)
            else:
                block = self.blocks[block_id]
                if block.ref_count:
                    block.ref_count += 1
                else:
                    self.free_block_ids.remove(block_id)
                    self.used_block_ids.add(block_id)
                    block.ref_count = 1
                seq.num_cached_tokens += self.block_size
            seq.block_table.append(block_id)

    def mark_computed(self, seq: Sequence):
        if not self.enable_prefix_cache:
            return
        prefix = -1
        for i in range(seq.num_cached_tokens // self.block_size):
            block = self.blocks[seq.block_table[i]]
            tokens = seq.block(i)
            h = self.compute_hash(tokens, prefix)
            block.update(h, tokens)
            self.hash_to_block_id[h] = block.block_id
            prefix = h

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.num_scheduled_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        needed = seq.num_blocks - len(seq.block_table)
        return len(self.free_block_ids) >= needed

    def may_append(self, seq: Sequence):
        while len(seq.block_table) < seq.num_blocks:
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            seq.block_table.append(block_id)
