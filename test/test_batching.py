"""Deterministic batching, scheduling, and lifecycle regression tests."""

import pickle
import queue
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from dvllm.engine.llm_engine import LLMEngine
from dvllm.engine.run_model import RunModel
from dvllm.engine.scheduler import Scheduler
from dvllm.engine.seq import Sequence
from dvllm.layers.sampler import Sampler
from dvllm.server.worker import EngineWorker, Job, SamplingConfig
from dvllm.sparams import SParams
from dvllm.utils.context import get_context, reset_context


def config(**kwargs):
    defaults = dict(
        max_num_seqs=3,
        max_num_batched_tokens=16,
        prefill_chunk_size=4,
        max_model_len=1024,
        num_kvcache_blocks=16,
        kvcache_block_size=256,
        enable_prefix_cache=False,
        eos=[2, 3],
    )
    return SimpleNamespace(**(defaults | kwargs))


def complete_step(scheduler):
    seqs, prefill = scheduler.schedule()
    tokens = [
        9 if s.num_cached_tokens + s.num_scheduled_tokens == len(s) else None
        for s in seqs
    ]
    counts = [s.num_scheduled_tokens for s in seqs]
    scheduler.postprocess(seqs, tokens)
    return seqs, prefill, counts


class Scheduling(unittest.TestCase):
    def test_chunks_are_bounded_and_do_not_starve_decode(self):
        sch = Scheduler(config())
        short = Sequence([1], SParams(temperature=0, max_tokens=8))
        long = Sequence(list(range(21)), SParams(temperature=0, max_tokens=2))
        sch.add(short)
        complete_step(sch)
        sch.add(long)
        saw_partial = False
        for _ in range(30):
            before = short.num_completion_tokens
            seqs, prefill, counts = complete_step(sch)
            self.assertLessEqual(sum(counts), 16)
            if prefill:
                self.assertLessEqual(max(counts), 4)
                if long.num_cached_tokens < long.num_prompt_tokens:
                    saw_partial = True
                    self.assertEqual(long.num_completion_tokens, 0)
            elif not short.is_finished:
                self.assertGreater(short.num_completion_tokens, before)
            if sch.is_finished():
                break
        self.assertTrue(saw_partial)
        self.assertTrue(sch.is_finished())
        self.assertEqual(len(sch.block_manager.free_block_ids), 16)

    def test_eos_releases_only_finished_sequence(self):
        sch = Scheduler(config(prefill_chunk_size=0))
        a, b = [Sequence([1], SParams(max_tokens=4)) for _ in range(2)]
        sch.add(a)
        sch.add(b)
        seqs, _ = sch.schedule()
        sch.postprocess(seqs, [3, 10])
        self.assertTrue(a.is_finished)
        self.assertFalse(b.is_finished)
        self.assertEqual(list(sch.running), [b])
        self.assertFalse(a.block_table)
        sch.abort(b)
        self.assertEqual(len(sch.block_manager.free_block_ids), 16)

    def test_resident_limit_and_invalid_results_are_atomic(self):
        sch = Scheduler(config(max_num_seqs=1))
        a, b = [Sequence([1], SParams(max_tokens=1)) for _ in range(2)]
        sch.add(a)
        sch.add(b)
        seqs, _ = sch.schedule()
        self.assertEqual(seqs, [a])
        with self.assertRaises(RuntimeError):
            sch.postprocess(seqs, [])
        self.assertEqual(a.num_completion_tokens, 0)
        sch.postprocess(seqs, [4])
        self.assertEqual(sch.schedule()[0], [b])

    def test_preempted_sequence_retains_history_and_releases_pages(self):
        sch = Scheduler(
            config(
                num_kvcache_blocks=3, prefill_chunk_size=0, max_num_batched_tokens=1024
            )
        )
        a, b = [Sequence(list(range(256)), SParams(max_tokens=3)) for _ in range(2)]
        sch.add(a)
        sch.add(b)
        complete_step(sch)
        complete_step(sch)
        self.assertIn(b, sch.waiting)
        self.assertFalse(b.block_table)
        restored = pickle.loads(pickle.dumps(b))
        self.assertEqual(restored.token_ids, b.token_ids)
        for _ in range(20):
            if sch.is_finished():
                break
            complete_step(sch)
        self.assertTrue(sch.is_finished())
        self.assertEqual(len(sch.block_manager.free_block_ids), 3)

    def test_prefixes_publish_after_compute_and_leave_final_query(self):
        sch = Scheduler(
            config(
                enable_prefix_cache=True,
                prefill_chunk_size=256,
                max_num_batched_tokens=1024,
            )
        )
        prompt = list(range(512))
        a, b = [Sequence(prompt, SParams(max_tokens=1)) for _ in range(2)]
        sch.add(a)
        sch.add(b)
        seqs, _ = sch.schedule()
        self.assertEqual(a.num_cached_tokens, 0)
        self.assertEqual(b.num_cached_tokens, 0)
        self.assertTrue(set(a.block_table).isdisjoint(b.block_table))
        self.assertFalse(sch.block_manager.hash_to_block_id)
        sch.postprocess(seqs, [None, None])
        c = Sequence(prompt, SParams(max_tokens=1))
        sch.add(c)
        sch.schedule()
        self.assertEqual(c.num_cached_tokens, 256)
        self.assertEqual(c.num_scheduled_tokens, 256)
        self.assertNotEqual(c.block_table[-1], a.block_table[-1])

    def test_disabled_prefix_cache_never_shares_pages(self):
        sch = Scheduler(config(prefill_chunk_size=0, max_num_batched_tokens=1024))
        prompt = list(range(300))
        a = Sequence(prompt, SParams(max_tokens=1))
        sch.add(a)
        complete_step(sch)
        b = Sequence(prompt, SParams(max_tokens=1))
        sch.add(b)
        sch.schedule()
        self.assertEqual(b.num_cached_tokens, 0)


class Generate(unittest.TestCase):
    def test_rejected_prompt_leaves_nothing_queued(self):
        engine = LLMEngine.__new__(LLMEngine)
        engine.scheduler = Scheduler(config())
        prompts, sp = [[1, 2], list(range(2000))], SParams(max_tokens=4)
        with self.assertRaisesRegex(ValueError, "capacity"):
            engine.generate(prompts, sp, use_tqdm=False)
        self.assertTrue(engine.scheduler.is_finished())


class Sampling(unittest.TestCase):
    def test_greedy_and_penalties_are_per_sequence(self):
        a = Sequence([0], SParams(temperature=0))
        b = Sequence(
            [0], SParams(temperature=0, presence_penalty=2, frequency_penalty=1)
        )
        a.append_token(0)
        b.append_token(0)
        logits = torch.tensor([[4.0, 3.0, 1.0], [4.0, 3.0, 1.0]])
        self.assertEqual(Sampler()(logits, seqs=[a, b]).tolist(), [0, 1])

    def test_temperature_and_filters_use_each_row(self):
        a = Sequence([0], SParams(temperature=0.5, top_k=2, top_p=0.6))
        b = Sequence([0], SParams(temperature=2, top_k=1))
        recorded = []

        def choose(probs, count):
            recorded.append(probs.clone())
            return torch.tensor([0])

        with patch("torch.multinomial", side_effect=choose):
            tokens = Sampler()(
                torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 3.0]]), seqs=[a, b]
            )
        self.assertEqual(tokens.tolist(), [0, 2])
        torch.testing.assert_close(recorded[0], torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(recorded[1], torch.tensor([1.0]))

    def test_temperature_scaling_preserves_row_settings(self):
        seqs = [Sequence([0], SParams(temperature=t)) for t in (0.5, 2.0)]
        recorded = []

        def choose(probs, count):
            recorded.append(probs.clone())
            return torch.tensor([0])

        with patch("torch.multinomial", side_effect=choose):
            Sampler()(torch.tensor([[2.0, 1.0], [2.0, 1.0]]), seqs=seqs)
        torch.testing.assert_close(
            recorded[0], torch.softmax(torch.tensor([4.0, 2.0]), -1)
        )
        torch.testing.assert_close(
            recorded[1], torch.softmax(torch.tensor([1.0, 0.5]), -1)
        )

    def test_bad_cardinality_raises(self):
        with self.assertRaises(ValueError):
            Sampler()(torch.ones(2, 3), seqs=[Sequence([1])])


class FakeModel:
    def __call__(self, inputs, positions, dump_path=None):
        return torch.nn.functional.one_hot(inputs % 16, 16).float()

    def compute_logits(self, hidden, indices=None, all_tokens=False):
        return hidden[indices] if indices is not None else hidden


class ModelInputs(unittest.TestCase):
    def setUp(self):
        self.runner = RunModel.__new__(RunModel)
        self.runner.device = torch.device("cpu")
        self.runner.block_size = 256
        self.runner.enforce_eager = True
        self.runner.rank = 0
        self.runner.sampler = Sampler()
        self.runner.model = FakeModel()

    def tearDown(self):
        reset_context()

    def test_prefill_samples_each_last_uncached_row(self):
        a = Sequence([1, 5], SParams(temperature=0))
        b = Sequence([2, 3, 9], SParams(temperature=0))
        self.assertEqual(self.runner.run([a, b], True), [5, 9])

    def test_chunk_positions_and_slots_cross_noncontiguous_pages(self):
        a = Sequence(list(range(600)))
        a.num_cached_tokens = 253
        a.num_scheduled_tokens = 7
        a.block_table = [4, 1, 7]
        inputs, positions = self.runner.prepare_prefill([a])
        self.assertEqual(inputs.tolist(), list(range(253, 260)))
        self.assertEqual(positions.tolist(), list(range(253, 260)))
        ctx = get_context()
        self.assertEqual(
            ctx.slot_mapping.tolist(), [1277, 1278, 1279, 256, 257, 258, 259]
        )
        self.assertEqual(ctx.cu_seqlens_k.tolist(), [0, 260])
        self.assertEqual(ctx.cu_seqlens_q.tolist(), [0, 7])

    def test_only_suffix_prefill_passes_block_tables(self):
        fresh = Sequence([1, 2, 3])
        fresh.block_table = [5]
        self.runner.prepare_prefill([fresh])
        self.assertIsNone(get_context().block_tables)
        suffix = Sequence(list(range(300)))
        suffix.num_cached_tokens = 256
        suffix.block_table = [2, 6]
        self.runner.prepare_prefill([fresh, suffix])
        self.assertEqual(get_context().block_tables.tolist(), [[5, -1], [2, 6]])

    def test_partial_chunk_does_not_sample(self):
        a = Sequence([1, 2, 3, 4], SParams(temperature=0))
        a.num_scheduled_tokens = 2
        self.assertEqual(self.runner.run([a], True), [None])

    def test_nonfinite_failure_resets_context(self):
        self.runner.run_model = lambda *a, **k: torch.tensor([[float("nan")]])
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            self.runner.run([Sequence([1])], True)
        self.assertIsNone(get_context().slot_mapping)


class Initialization(unittest.TestCase):
    def test_only_cuda_warms_up_with_a_full_batch(self):
        for device, expected in (("cpu", [256]), ("mps", [256]), ("cuda", [512] * 32)):
            with self.subTest(device=device):
                runner = RunModel.__new__(RunModel)
                runner.device = torch.device(device)
                runner.config = SimpleNamespace(
                    max_num_batched_tokens=16384, max_model_len=1024, max_num_seqs=512
                )
                runner.run = MagicMock()
                with (
                    patch("torch.cuda.empty_cache"),
                    patch("torch.cuda.reset_peak_memory_stats"),
                ):
                    runner.warmup_model()
                lengths = [len(seq) for seq in runner.run.call_args.args[0]]
                self.assertEqual(lengths, expected)

    def test_warmup_failure_restores_default_dtype_and_device(self):
        previous_dtype = torch.get_default_dtype()
        previous_device = torch.get_default_device()
        cfg = config(
            tensor_parallel_size=1,
            enforce_eager=True,
            device_type="cpu",
            hf_config=SimpleNamespace(torch_dtype=torch.float32),
            model="unused",
            weight_bits=0,
        )
        try:
            torch.set_default_dtype(torch.float64)
            with (
                patch(
                    "dvllm.engine.run_model.create_model",
                    return_value=torch.nn.Linear(2, 2),
                ),
                patch("dvllm.engine.run_model.load_model"),
                patch.object(
                    RunModel, "warmup_model", side_effect=RuntimeError("warmup failed")
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                    RunModel(cfg, 0, [])
            self.assertEqual(torch.get_default_dtype(), torch.float64)
            self.assertEqual(torch.get_default_device(), previous_device)
        finally:
            torch.set_default_dtype(previous_dtype)
            torch.set_default_device(previous_device)


class ImmediateLoop:
    def call_soon_threadsafe(self, fn, *args):
        fn(*args)


class FakeEngine:
    def __init__(self):
        self.scheduler = Scheduler(config(prefill_chunk_size=2))
        self.tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "".join(map(chr, ids))
        )
        self.trace = []
        self.on_step = None
        self.fail = False

    def step(self):
        if self.fail:
            self.fail = False
            raise RuntimeError("injected forward failure")
        seqs, prefill = self.scheduler.schedule()
        self.trace.append(([s.seq_id for s in seqs], prefill))
        tokens = [
            (
                65 + s.num_completion_tokens
                if s.num_cached_tokens + s.num_scheduled_tokens == len(s)
                else None
            )
            for s in seqs
        ]
        self.scheduler.postprocess(seqs, tokens)
        if self.on_step:
            self.on_step()


def job(prompt=None, max_tokens=4, stop=None):
    return Job(
        prompt or [1],
        max_tokens,
        SamplingConfig(temperature=0),
        stop or [],
        set(),
        ImmediateLoop(),
        queue.Queue(),
    )


def done(request):
    while True:
        event = request.events.get(timeout=5)
        if event[0] in ("done", "error"):
            return event


class WorkerLifecycle(unittest.TestCase):
    def test_arrival_during_decode_is_admitted_and_streams_independently(self):
        engine = FakeEngine()
        worker = EngineWorker(engine, max_active=2)
        a, b = job(max_tokens=8), job([1, 2, 3, 4, 5], stop=["BC"])

        def arrival():
            if len(engine.trace) == 1:
                worker.submit(b)

        engine.on_step = arrival
        worker.submit(a)
        worker.start()
        try:
            self.assertEqual(done(b)[:3], ("done", "A", "stop"))
            self.assertEqual(done(a)[:3], ("done", "ABCDEFGH", "length"))
        finally:
            worker.close()
        first_id = engine.trace[0][0][0]
        self.assertTrue(any(first_id not in ids for ids, _ in engine.trace[1:]))
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 16)

    def test_cancellation_releases_only_cancelled_job(self):
        engine = FakeEngine()
        worker = EngineWorker(engine, max_active=2)
        a, b = job(), job()
        engine.on_step = lambda: a.cancelled.set()
        worker.submit(a)
        worker.submit(b)
        worker.start()
        try:
            self.assertEqual(done(b)[0], "done")
        finally:
            worker.close()
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 16)
        self.assertFalse(any(ev[0] == "done" for ev in list(a.events.queue)))

    def test_forward_failure_fails_batch_and_worker_recovers(self):
        engine = FakeEngine()
        engine.fail = True
        worker = EngineWorker(engine, max_active=2)
        a, b = job(), job()
        worker.submit(a)
        worker.submit(b)
        worker.start()
        try:
            self.assertEqual(done(a)[0], "error")
            self.assertEqual(done(b)[0], "error")
            c = job()
            worker.submit(c)
            self.assertEqual(done(c)[0], "done")
        finally:
            worker.close()
        self.assertTrue(engine.scheduler.is_finished())
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 16)

    def test_queue_is_bounded(self):
        worker = EngineWorker(FakeEngine(), max_queue_size=1)
        worker.submit(job())
        with self.assertRaises(queue.Full):
            worker.submit(job())


if __name__ == "__main__":
    unittest.main()
