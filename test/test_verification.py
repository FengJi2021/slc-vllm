"""The shared verification helpers: prompts, lock, evidence and parity checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import parity
from tools import verification


class Prompts(unittest.TestCase):
    def test_chat_models_answer_without_thinking_first(self):
        calls = []
        tokenizer = SimpleNamespace(chat_template="native",
                                    apply_chat_template=lambda messages, **kw: calls.append(kw) or [3, 5])
        self.assertEqual(verification.native_prompt(tokenizer, "hello"), [3, 5])
        self.assertIs(calls[0]["enable_thinking"], False)

    def test_base_models_get_plain_text(self):
        tokenizer = SimpleNamespace(chat_template=None, encode=lambda text: [8, 9])
        self.assertEqual(verification.native_prompt(tokenizer, "hello"), [8, 9])
        self.assertEqual(verification.native_prompt(tokenizer, "hello", tokenize=False), "hello")


class Lock(unittest.TestCase):
    def test_second_job_waits_for_the_first(self):
        script = ("import sys; from pathlib import Path; from tools import verification as v\n"
                  "v.LOCK_PATH = Path(sys.argv[1])\n"
                  "with v.verification_lock(): print('ran')")
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "lock"
            with patch.object(verification, "LOCK_PATH", lock), verification.verification_lock():
                job = subprocess.Popen([sys.executable, "-c", script, str(lock)], text=True,
                                       cwd=verification.HARNESS_ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE)
                self.assertIn("waiting", job.stderr.readline())
                self.assertIsNone(job.poll())
            output, errors = job.communicate(timeout=30)
            self.assertEqual((job.returncode, output), (0, "ran\n"), errors)


class Evidence(unittest.TestCase):
    def test_paths_are_home_relative(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            verification.write_evidence(path, {"config": {"model": str(Path.home() / "huggingface/m")}})
            self.assertEqual(json.loads(path.read_text()), {"config": {"model": "~/huggingface/m"}})


class Logits(unittest.TestCase):
    def test_drift_and_nan_fail_even_when_the_argmax_matches(self):
        want = torch.tensor([1.0, 2.0, 2.01])
        self.assertTrue(parity.compare_logits(want, want, 0.01, 0.0)["passed"])
        self.assertFalse(parity.compare_logits(want + 0.2, want, 0.01, 0.0)["passed"])
        self.assertFalse(parity.compare_logits(want * float("nan"), want, 0.01, 0.0)["passed"])


if __name__ == "__main__":
    unittest.main()
