"""Verification must fail honestly and serialize real descendant processes."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import benchmark
import model_matrix
import parity
import server_load
from tools import local_verify, verification


class PromptAndAccounting(unittest.TestCase):
    def test_native_template_and_base_special_tokens(self):
        calls = []
        class Tokenizer:
            chat_template = "native"
            def apply_chat_template(self, messages, **kwargs):
                calls.append((messages, kwargs))
                return [3, 5]
            def encode(self, text, **kwargs):
                calls.append((text, kwargs))
                return [8, 9]
        tokenizer = Tokenizer()
        self.assertEqual(verification.native_prompt(tokenizer, "hello"), [3, 5])
        self.assertNotIn("enable_thinking", calls[-1][1])
        tokenizer.chat_template = None
        self.assertEqual(verification.native_prompt(tokenizer, "hello"), [8, 9])
        self.assertEqual(calls[-1], ("hello", {"add_special_tokens": True}))

    def test_prefill_output_is_excluded_from_decode_numerator(self):
        sequences = []
        manager = SimpleNamespace(hash_to_block_id={"old": 2})
        def run(seqs, is_prefill, *args, **kwargs):
            for seq in seqs:
                seq.append_token(7)
        runner = SimpleNamespace(run=run)
        scheduler = SimpleNamespace(block_manager=manager, add=sequences.append)
        llm = SimpleNamespace(model_runner=runner, scheduler=scheduler)
        llm.is_finished = lambda: bool(sequences) and all(s.num_completion_tokens == 4 for s in sequences)
        llm.step = lambda: runner.run(sequences, sequences[0].num_completion_tokens == 0)
        result = benchmark.run_trial(llm, [[1, 2], [3, 4, 5]], 4, "cpu")
        self.assertEqual(result["generated_tokens"], 8)
        self.assertEqual(result["decode_tokens"], 6)
        self.assertEqual(result["prefill_generated_tokens"], 2)
        self.assertEqual(result["prompt_tokens"], [2, 3])
        self.assertEqual(result["evaluated_prefill_tokens"], 5)
        self.assertEqual(manager.hash_to_block_id, {})
        self.assertIs(runner.run, run)

    def test_instrumentation_restored_after_engine_failure(self):
        def fail(*args):
            raise RuntimeError("model failure")
        runner = SimpleNamespace(run=fail)
        llm = SimpleNamespace(model_runner=runner,
                              scheduler=SimpleNamespace(block_manager=SimpleNamespace(hash_to_block_id={}), add=lambda _: None),
                              is_finished=lambda: False, step=lambda: runner.run([], True))
        with self.assertRaisesRegex(RuntimeError, "model failure"):
            benchmark.run_trial(llm, [[1]], 1, "cpu")
        self.assertIs(runner.run, fail)

    def test_logit_check_rejects_nonfinite_and_finite_drift(self):
        reference = torch.tensor([1.0, 2.0, 2.01])
        self.assertFalse(parity.compare_logits(torch.tensor([1.0, float("nan"), 2.0]), reference, 0.1, 0.0)["passed"])
        result = parity.compare_logits(reference + 0.2, reference, 0.01, 0.0)
        self.assertFalse(result["passed"])
        self.assertTrue(result["argmax_matches"])
        self.assertAlmostEqual(result["reference_top_two_margin"], 0.01, places=5)

    def test_engine_cleanup_unregisters_retaining_callback(self):
        engine = SimpleNamespace(exit=lambda: None)
        with patch("atexit.unregister") as unregister, patch.object(engine, "exit") as exit_engine:
            verification.close_engine(engine)
            unregister.assert_called_once_with(exit_engine)
            exit_engine.assert_called_once()


class ResourceSerialization(unittest.TestCase):
    def test_exclusion_and_explicit_descriptor_inheritance(self):
        script = """from pathlib import Path
import sys
from tools import verification
verification.LOCK_PATH = Path(sys.argv[1])
try:
    with verification.verification_lock(0.02):
        print('acquired')
except TimeoutError:
    sys.exit(7)
"""
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock"
            with patch.object(verification, "LOCK_PATH", lock):
                with verification.verification_lock() as fd:
                    command = [sys.executable, "-c", script, str(lock)]
                    # No pass_fds means an environment variable cannot claim ownership.
                    blocked = subprocess.run(command, capture_output=True, text=True)
                    self.assertEqual(blocked.returncode, 7, blocked.stderr)
                    inherited = subprocess.run(command, pass_fds=(fd,), capture_output=True, text=True)
                    self.assertEqual(inherited.returncode, 0, inherited.stderr)
                self.assertTrue(lock.exists())
                with verification.verification_lock(0):
                    pass

    def test_nested_exception_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(verification, "LOCK_PATH", Path(directory) / "lock"):
            with verification.verification_lock():
                with self.assertRaisesRegex(ValueError, "inner failure"):
                    with verification.verification_lock():
                        raise ValueError("inner failure")

    def test_manifest_validation_and_missing_checkpoint_fail_closed(self):
        with self.assertRaises(ValueError):
            local_verify.validate_manifest({"schema_version": 1, "jobs": []})
        with tempfile.TemporaryDirectory() as directory:
            manifest = model_matrix.build_manifest([directory + "/missing"], ["cpu", "mps"], ["serial"], [0], 10, 0)
            self.assertEqual(len(manifest["jobs"]), 2)
            for job in manifest["jobs"]:
                result = local_verify.run_job(job, 0, Path(directory))
                self.assertEqual(result["status"], "unsupported")

    def test_child_failure_and_unsupported_are_not_passes(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(verification, "LOCK_PATH", Path(directory) / "lock"):
            with verification.verification_lock() as fd:
                for code, expected in ((0, "passed"), (1, "failed"), (2, "unsupported")):
                    job = {"name": f"exit{code}", "command": ["{python}", "-c", f"raise SystemExit({code})"], "timeout_seconds": 10}
                    result = local_verify.run_job(job, fd, Path(directory))
                    self.assertEqual(result["status"], expected)

    def test_job_timeout_terminates_process_group(self):
        process = SimpleNamespace(pid=123, wait=None)
        from unittest.mock import Mock
        process.wait = Mock(side_effect=[subprocess.TimeoutExpired("model", 1), 0, 0])
        job = {"name": "timeout", "command": ["{python}", "-c", "pass"], "timeout_seconds": 1}
        with tempfile.TemporaryDirectory() as directory, patch.object(local_verify, "physical_memory_bytes", return_value=16 * 1024**3), patch.object(local_verify.subprocess, "Popen", return_value=process), patch.object(local_verify.os, "killpg") as kill:
            result = local_verify.run_job(job, 9, Path(directory))
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(kill.call_args_list[0].args, (123, local_verify.signal.SIGTERM))
        self.assertEqual(kill.call_args_list[1].args, (123, local_verify.signal.SIGKILL))

    def test_atomic_evidence_rejects_nan_without_replacing_previous_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            verification.write_evidence(path, {"status": "failed"})
            with self.assertRaises(ValueError):
                verification.write_evidence(path, {"throughput": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"status": "failed"})
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["evidence.json"])


class HTTPContracts(unittest.TestCase):
    def client(self, events):
        client = object.__new__(server_load.Client)
        client.model = "test"
        @contextmanager
        def open_response(_):
            yield io.BytesIO(events.encode())
        client.open = open_response
        return client

    def test_stream_requires_terminal_event_and_usage(self):
        events = 'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n\n'
        with self.assertRaisesRegex(AssertionError, "missing DONE"):
            self.client(events).complete("prompt", 4, stream=True)

    def test_stream_uses_usage_not_chunk_count_and_closes_on_cancel(self):
        events = '\n\n'.join([
            'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"hello world"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
            'data: {"choices":[],"usage":{"completion_tokens":5,"prompt_tokens":2}}',
            'data: [DONE]',
        ])
        result = self.client(events).complete("prompt", 5, stream=True)
        self.assertEqual(result["usage"]["completion_tokens"], 5)
        self.assertEqual(result["content"], "hello world")
        result = self.client(events).complete("prompt", 5, stream=True, cancel=True)
        self.assertTrue(result["cancelled"])

    def test_stop_requires_observed_boundary_and_finish_reason(self):
        baseline = {"content": "one, two, three"}
        server_load.check_stop(baseline, {"content": "one, ", "finish_reason": "stop"}, "two")
        with self.assertRaises(AssertionError):
            server_load.check_stop(baseline, {"content": "one, two", "finish_reason": "stop"}, "two")


if __name__ == "__main__":
    unittest.main()
