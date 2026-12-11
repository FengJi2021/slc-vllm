"""Matrix failures and checkout selection must not present false evidence."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import local_verify


class Matrix(unittest.TestCase):
    def run_matrix(self, directory, models, children):
        calls = []
        children = iter(children)

        def run(args):
            code, status = next(children)
            path = Path(args[args.index("--output") + 1])
            calls.append(path)
            if status is not None:
                path.write_text(json.dumps({"status": status}))
            return SimpleNamespace(returncode=code)

        with patch.object(local_verify.subprocess, "run", side_effect=run), redirect_stdout(io.StringIO()):
            code = local_verify.run_matrix({"models": models, "devices": ["cpu"]}, directory)
        return code, calls, json.loads((calls[0].parent / "summary.json").read_text())

    def test_crash_never_reuses_previous_passing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            _, first, _ = self.run_matrix(directory, ["m"], [(0, "passed")])
            code, second, summary = self.run_matrix(directory, ["m"], [(1, None)])
            self.assertEqual(code, 1)
            self.assertNotEqual(first[0].parent, second[0].parent)
            self.assertFalse(second[0].exists())
            self.assertEqual(summary["runs"][0]["status"], "failed")
            self.assertIsNone(summary["runs"][0]["evidence"])

    def test_equal_basenames_keep_both_results_and_the_failed_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            models = [str(Path(directory) / parent / "same") for parent in ("first", "second")]
            code, calls, summary = self.run_matrix(directory, models, [(1, "failed"), (0, "passed")])
            self.assertEqual(code, 1)
            self.assertNotEqual(*calls)
            self.assertEqual([Path(row["model"]).expanduser() for row in summary["runs"]],
                             [Path(model).resolve() for model in models])
            self.assertEqual([row["status"] for row in summary["runs"]], ["failed", "passed"])

    def test_successful_exit_without_evidence_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            code, _, summary = self.run_matrix(directory, ["m"], [(0, None)])
            self.assertEqual(code, 1)
            self.assertEqual(summary["status"], "failed")


class EngineCheckout(unittest.TestCase):
    def test_invalid_engine_checkout_cannot_fall_back_to_harness(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "init", "-q", directory], check=True)
            run = subprocess.run([sys.executable, str(local_verify.ROOT / "test/parity.py"), "--help"],
                                 env={**os.environ, "SLC_ENGINE_ROOT": directory}, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("does not resolve inside the selected engine checkout", run.stderr)

    def test_nested_checkout_rejected_before_selected_package_import(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            nested = repo / "different-engine"
            package = nested / "dvllm"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("raise RuntimeError('selected package was imported')\n")
            run = subprocess.run([sys.executable, str(local_verify.ROOT / "test/parity.py"), "--help"],
                                 env={**os.environ, "SLC_ENGINE_ROOT": str(nested)},
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("SLC_ENGINE_ROOT must be a Git worktree root", run.stderr)
            self.assertNotIn("selected package was imported", run.stderr)


class LatencyRunnerCheckout(unittest.TestCase):
    """The latency runner credits timings to --engine-root's commit."""

    def run_latency(self, engine_root, output):
        return subprocess.run([sys.executable, str(local_verify.ROOT / "test/benchmark_latency.py"),
                               "--output", str(output), "--engine-root", str(engine_root)],
                              capture_output=True, text=True, timeout=120)

    def test_nested_engine_root_rejected_before_import_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            package = repo / "different-engine" / "dvllm"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("raise RuntimeError('selected package was imported')\n")
            output = repo / "result.json"
            run = self.run_latency(package.parent, output)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Engine root must be a Git worktree root", run.stderr)
            self.assertNotIn("selected package was imported", run.stderr)
            self.assertFalse(output.exists())

    def test_worktree_root_without_package_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "init", "-q", directory], check=True)
            output = Path(directory) / "result.json"
            run = self.run_latency(directory, output)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("does not resolve inside the selected engine checkout", run.stderr)
            self.assertFalse(output.exists())

    def test_harness_root_is_accepted(self):
        from tools.verification import HARNESS_ROOT, engine_root
        self.assertEqual(engine_root(HARNESS_ROOT), HARNESS_ROOT)
        self.assertEqual(engine_root(str(HARNESS_ROOT / "test" / "..")), HARNESS_ROOT)
