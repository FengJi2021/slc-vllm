"""Hardware-free checks of KV-cache sizing; GPU execution is tested separately."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from dvllm.engine.run_model import RunModel

GiB = 1024**3


class CacheSizing(unittest.TestCase):
    def runner(self, device="cuda", blocks=-1):
        runner = RunModel.__new__(RunModel)
        runner.config = SimpleNamespace(
            hf_config=SimpleNamespace(num_key_value_heads=1, num_hidden_layers=1,
                                      head_dim=128, hidden_size=128,
                                      num_attention_heads=1, torch_dtype=torch.float16),
            gpu_memory_utilization=0.9, num_kvcache_blocks=blocks, max_model_len=1024,
        )
        runner.world_size = 1
        runner.block_size = 256
        runner.device = torch.device(device)
        runner.model = MagicMock()
        runner.model.modules.return_value = []
        return runner

    def allocate(self, runner, total=8 * GiB, free=6 * GiB, peak=2 * GiB, current=GiB):
        cache = MagicMock()
        cache.numel.return_value = 1
        cache.element_size.return_value = 2
        with patch("torch.cuda.mem_get_info", return_value=(free, total)) as info, \
             patch("torch.cuda.memory_stats", return_value={
                 "allocated_bytes.all.peak": peak, "allocated_bytes.all.current": current,
             }), patch("torch.empty", return_value=cache) as empty:
            runner.allocate_kv_cache()
        return info, empty

    def test_eight_gib_gpu_can_allocate_with_measured_headroom(self):
        runner = self.runner()
        _, empty = self.allocate(runner)
        blocks = runner.config.num_kvcache_blocks
        self.assertGreater(blocks, 0)  # fixed 10 GiB reserve failed before allocation
        block_bytes = 2 * 1 * 256 * 1 * 128 * torch.float16.itemsize
        allocated = blocks * block_bytes
        self.assertLessEqual(allocated, 6 * GiB)
        self.assertLess(allocated + 2 * GiB + GiB, int(8 * GiB * 0.9))
        self.assertEqual(empty.call_args.args[2], blocks)

    def test_exhausted_budget_fails_before_allocating(self):
        runner = self.runner()
        with patch("torch.cuda.mem_get_info", return_value=(GiB // 10, 8 * GiB)), \
             patch("torch.cuda.memory_stats", return_value={
                 "allocated_bytes.all.peak": GiB, "allocated_bytes.all.current": GiB,
             }), patch("torch.empty") as empty, \
             self.assertRaisesRegex(RuntimeError, "Insufficient CUDA memory"):
            runner.allocate_kv_cache()
        empty.assert_not_called()

    def test_cpu_and_mps_keep_explicit_block_counts_without_cuda_queries(self):
        for device in ("cpu", "mps"):
            with self.subTest(device=device):
                runner = self.runner(device=device, blocks=3)
                info, empty = self.allocate(runner)
                info.assert_not_called()
                self.assertEqual(runner.config.num_kvcache_blocks, 3)
                self.assertEqual(empty.call_args.args[2], 3)


if __name__ == "__main__":
    unittest.main()
