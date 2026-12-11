"""The latency runner must credit its timings to the checkout that ran."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "test" / "benchmark_latency.py"


def run_latency(engine_root, output):
    return subprocess.run([sys.executable, str(RUNNER), "--output", str(output),
                           "--engine-root", str(engine_root)],
                          capture_output=True, text=True, timeout=300)


class EngineRoot(unittest.TestCase):
    def test_nested_directory_rejected_before_import_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            package = repo / "different-engine" / "dvllm"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("raise RuntimeError('selected package was imported')\n")
            output = repo / "result.json"
            run = run_latency(package.parent, output)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("--engine-root must be a Git worktree root", run.stderr)
            self.assertNotIn("selected package was imported", run.stderr)
            self.assertFalse(output.exists())

    def test_worktree_root_without_package_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "init", "-q", directory], check=True)
            output = Path(directory) / "result.json"
            run = run_latency(directory, output)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("dvllm does not resolve inside --engine-root", run.stderr)
            self.assertFalse(output.exists())

    def test_this_checkout_is_accepted(self):
        sys.path.insert(0, str(RUNNER.parent))
        try:
            from benchmark_latency import check_engine_root
            self.assertEqual(check_engine_root(ROOT / "test" / ".."), ROOT)
        finally:
            sys.path.remove(str(RUNNER.parent))


if __name__ == "__main__":
    unittest.main()
