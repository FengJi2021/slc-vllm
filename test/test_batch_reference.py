"""Tiny random checkpoint parity; DVLLM_TEST_DEVICE=mps selects Metal."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dvllm.engine.llm_engine import LLMEngine
from dvllm.engine.run_model import RunModel
from dvllm.engine.scheduler import Scheduler
from dvllm.layers.sampler import Sampler
from dvllm.sparams import SParams
from dvllm.utils.context import get_context, reset_context
from dvllm.utils.loader import load_model


class BatchedReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(19)
        cls.hf_config = Qwen3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=1024,
            torch_dtype=torch.float32,
            eos_token_id=2,
            tie_word_embeddings=False,
        )
        cls.reference = Qwen3ForCausalLM(cls.hf_config).eval()
        cls.checkpoint = tempfile.TemporaryDirectory()
        cls.reference.save_pretrained(cls.checkpoint.name)
        cls.hf_config.torch_dtype = torch.float32
        prefix = [4 + (i * 13 + i // 7) % 37 for i in range(520)]
        cls.prompts = [[4, 9, 8], prefix[:260] + [10], prefix[:514] + [11, 12]]
        cls.expected = [cls.reference_tokens(prompt, 4) for prompt in cls.prompts]

    @classmethod
    def tearDownClass(cls):
        cls.checkpoint.cleanup()
        torch.set_num_threads(cls.old_threads)

    @classmethod
    @torch.inference_mode()
    def reference_tokens(cls, prompt, count):
        history = list(prompt)
        output = []
        for _ in range(count):
            token = cls.reference(torch.tensor([history])).logits[0, -1].argmax().item()
            output.append(token)
            history.append(token)
        return output

    def make_engine(self, chunk_size, prefix_cache):
        from dvllm.utils.model_registry import create_model

        cfg = SimpleNamespace(
            hf_config=self.hf_config,
            max_num_seqs=3,
            max_num_batched_tokens=2048 if chunk_size == 0 else 67,
            prefill_chunk_size=chunk_size,
            max_model_len=1024,
            num_kvcache_blocks=16,
            kvcache_block_size=256,
            enable_prefix_cache=prefix_cache,
            eos=[2],
        )
        runner = RunModel.__new__(RunModel)
        runner.config = cfg
        runner.device = torch.device(os.environ.get("DVLLM_TEST_DEVICE", "cpu"))
        runner.block_size = 256
        runner.world_size = 1
        runner.rank = 0
        runner.enforce_eager = True
        runner.sampler = Sampler()
        runner.model = create_model(self.hf_config).to(runner.device).eval()
        load_model(runner.model, self.checkpoint.name, device=runner.device)
        runner.allocate_kv_cache()
        actual_run = runner.run_model

        def checked_run(*args, **kwargs):
            slots = get_context().slot_mapping.tolist()
            self.assertEqual(
                len(slots), len(set(slots)), "two queries wrote the same physical slot"
            )
            return actual_run(*args, **kwargs)

        runner.run_model = checked_run
        engine = LLMEngine.__new__(LLMEngine)
        engine.model_runner = runner
        engine.scheduler = Scheduler(cfg)
        engine.dump_path = None
        return engine

    def run_prompts(self, engine, prompts, max_tokens=4):
        parameters = [
            SParams(
                temperature=0 if i == 0 else 0.5 * i,
                top_k=0 if i == 0 else 1,
                max_tokens=max_tokens,
                ignore_eos=True,
            )
            for i in range(len(prompts))
        ]
        ids = [
            engine.add_request(prompt, sp) for prompt, sp in zip(prompts, parameters)
        ]
        results = {}
        for _ in range(200):
            if engine.is_finished():
                break
            output, _ = engine.step()
            results.update(output)
            manager = engine.scheduler.block_manager
            self.assertEqual(
                len(manager.free_block_ids) + len(manager.used_block_ids),
                len(manager.blocks),
            )
            for block in manager.blocks:
                references = sum(
                    s.block_table.count(block.block_id)
                    for s in engine.scheduler.running
                )
                self.assertEqual(block.ref_count, references)
        self.assertTrue(engine.is_finished(), "scheduler did not make progress")
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 16)
        return [results[i] for i in ids]

    def tearDown(self):
        reset_context()

    def test_batch_and_chunked_prefill_match_hf_each_sequence(self):
        for chunk in (0, 31, 257):
            with self.subTest(chunk=chunk):
                engine = self.make_engine(chunk, False)
                self.assertEqual(self.run_prompts(engine, self.prompts), self.expected)

    def test_computed_prefix_reuse_with_chunks_matches_hf(self):
        engine = self.make_engine(31, True)
        self.assertEqual(self.run_prompts(engine, self.prompts), self.expected)
        prompt = self.prompts[-1][:-1] + [17]
        request_id = engine.add_request(
            prompt, SParams(temperature=0, max_tokens=4, ignore_eos=True)
        )
        seqs, _ = engine.scheduler.schedule()
        self.assertGreaterEqual(seqs[0].num_cached_tokens, 256)
        # Execute this already-scheduled chunk before using the public step loop.
        tokens = engine.model_runner.run(seqs, True)
        engine.scheduler.postprocess(seqs, tokens)
        results = {}
        while not engine.is_finished():
            outputs, _ = engine.step()
            results.update(outputs)
        self.assertEqual(results[request_id], self.reference_tokens(prompt, 4))
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 16)


if __name__ == "__main__":
    unittest.main()
