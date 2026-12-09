"""Validate physical KV writes even when a token-level parity check is insensitive."""
import unittest

import torch

from dvllm.engine.run_model import RunModel
from dvllm.engine.seq import Sequence
from dvllm.layers.attention import Attention
from dvllm.utils.context import get_context, reset_context


class CacheWrites(unittest.TestCase):
    def setUp(self):
        self.runner = RunModel.__new__(RunModel)
        self.runner.device = torch.device("cpu")
        self.runner.block_size = 256
        self.attention = Attention(num_heads=1, head_dim=1, scale=1.0, num_kv_heads=1)
        self.attention.k_cache = torch.full((8, 256, 1, 1), float("nan"))
        self.attention.v_cache = torch.full((8, 256, 1, 1), float("nan"))

    def tearDown(self):
        reset_context()

    def write(self, values):
        # NaN sentinels detect stray/missing cache writes. Decode's attention
        # output is not under test, since its earlier history is unwritten.
        k = torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1)
        self.attention(torch.zeros_like(k), k, -k)

    def assert_rows(self, slots, values):
        expected = torch.tensor(values, dtype=torch.float32)
        torch.testing.assert_close(self.attention.k_cache.flatten()[slots], expected)
        torch.testing.assert_close(self.attention.v_cache.flatten()[slots], -expected)

    def test_prefill_stores_distinct_tokens_in_noncontiguous_physical_blocks(self):
        seq = Sequence(list(range(773)))
        # Logical blocks are mapped out of order; an implementation that
        # assumes contiguous storage or reuses the first block must fail.
        seq.block_table = [4, 1, 7, 2]
        _, positions = self.runner.prepare_prefill([seq])
        slots = list(range(1024, 1280)) + list(range(256, 512))
        slots += list(range(1792, 2048)) + list(range(512, 517))
        self.assertEqual(get_context().slot_mapping.tolist(), slots)
        # Host copies spare every step a device read.
        self.assertEqual(get_context().slot_mapping_host, tuple(slots))
        self.assertEqual(get_context().cu_seqlens_q_host, (0, 773))
        self.assertEqual(get_context().cu_seqlens_k_host, (0, 773))
        self.assertEqual(positions.tolist(), list(range(773)))
        self.write(list(range(773)))
        self.assert_rows(slots, list(range(773)))
        for block in (0, 3, 5, 6):
            self.assertTrue(torch.isnan(self.attention.k_cache[block]).all())
            self.assertTrue(torch.isnan(self.attention.v_cache[block]).all())

    def test_decode_writes_first_new_block_slots_without_overwriting_old_block(self):
        seq = Sequence(list(range(255)))
        seq.block_table = [4]
        # Last two slots in block 4, then first two in the mapped next block 1.
        slots = [1278, 1279, 256, 257]
        for step, slot in enumerate(slots):
            if step:
                seq.append_token(100 + step)
            if step == 2:
                seq.block_table.append(1)
            _, positions = self.runner.prepare_decode([seq])
            self.assertEqual(get_context().slot_mapping.tolist(), [slot])
            self.assertEqual(get_context().slot_mapping_host, (slot,))
            self.assertEqual(get_context().context_lens_host, (255 + step,))
            self.assertEqual(positions.tolist(), [254 + step])
            self.write([1000 + step])
            self.assert_rows(slots[:step + 1], list(range(1000, 1001 + step)))
        # The next logical block must not reuse offsets 0 and 1 of block 4.
        self.assertTrue(torch.isnan(self.attention.k_cache[4, :2]).all())
        self.assertTrue(torch.isnan(self.attention.v_cache[4, :2]).all())


if __name__ == "__main__":
    unittest.main()
