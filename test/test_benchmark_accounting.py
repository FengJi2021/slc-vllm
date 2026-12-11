"""The first generated token belongs to total, not decode, throughput."""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark


class BenchmarkAccounting(unittest.TestCase):
    def test_single_output_token_counts_toward_total_throughput(self):
        trial = {"n_prompt_tokens": 9, "n_output_tokens": 1, "prefill_s": 1.0,
                 "decode_tok": 0, "decode_steps": 0, "decode_s": 0.0}
        out = io.StringIO()
        tokenizer = SimpleNamespace(encode=lambda _: list(range(9)))
        with patch("sys.argv", ["benchmark.py", "--device", "cpu", "--max-tokens", "1",
                                "--warmup-trials", "0", "--trials", "1"]), \
             patch.object(benchmark, "LLM", return_value=SimpleNamespace(tokenizer=tokenizer)), \
             patch.object(benchmark, "build_prompt", return_value="prompt"), \
             patch.object(benchmark, "run_trial", return_value=trial), \
             patch.object(benchmark.logging, "disable"), redirect_stdout(out):
            benchmark.main()
        row = next(line for line in out.getvalue().splitlines() if line.endswith("single sequence"))
        self.assertEqual([field.strip() for field in row.split("|")],
                         ["1", "9.0", "n/a", "n/a", "10.0", "single sequence"])

    def test_trial_counts_output_returned_by_generator(self):
        tokenizer = SimpleNamespace(encode=lambda _: list(range(9)))
        manager = SimpleNamespace(hash_to_block_id={})
        llm = SimpleNamespace(tokenizer=tokenizer, scheduler=SimpleNamespace(block_manager=manager),
                              generate=lambda *args, **kwargs: [{"token_ids": [1]}])
        trial = benchmark.run_trial(llm, ["prompt"], max_tokens=1, device="cpu")
        self.assertEqual((trial["n_prompt_tokens"], trial["n_output_tokens"], trial["decode_tok"]), (9, 1, 0))
