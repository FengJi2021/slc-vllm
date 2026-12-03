"""The parity gate must require evidence beyond a KV-block boundary."""
from contextlib import redirect_stdout, nullcontext
import io
import unittest
from unittest.mock import patch

import torch

import parity


class BoundaryCoverage(unittest.TestCase):
    def run_case(self, got, want, max_tokens=32, min_match=16, recall=""):
        case = parity.Case("boundary", [1] * 250, min_generated=8, recall=recall)
        output = io.StringIO()
        with patch("sys.argv", ["parity.py", "--max-tokens", str(max_tokens),
                                "--min-match", str(min_match)]), \
             patch.object(parity.AutoTokenizer, "from_pretrained") as tokenizer, \
             patch.object(parity, "build_cases", return_value=[case]), \
             patch.object(parity, "dvllm_greedy", return_value={"runs": {"serial": [got]}, "dtype": torch.float32, "observed": {}}), \
             patch.object(parity, "verification_lock", return_value=nullcontext()), \
             patch.object(parity, "release_memory"), \
             patch.object(parity, "reference", return_value={"tokens": [want]}), \
             redirect_stdout(output), self.assertRaises(SystemExit) as result:
            tokenizer.return_value.decode.return_value = "Item 1: red fox."
            parity.main()
        return result.exception.code, output.getvalue()

    def test_early_eos_does_not_count_as_boundary_coverage(self):
        code, output = self.run_case([4] * 7, [4] * 7)
        self.assertEqual(code, 1)
        self.assertIn("ended before the required cache-boundary coverage", output)

    def test_lowered_match_threshold_still_checks_the_new_block(self):
        code, _ = self.run_case([4] * 7 + [9], [4] * 8, min_match=1)
        self.assertEqual(code, 1)

    def test_matching_tokens_beyond_boundary_pass(self):
        code, output = self.run_case([4] * 16, [4] * 16)
        self.assertEqual(code, 0)
        self.assertIn("[ok]", output)

    def test_near_ties_are_tolerated_only_outside_recall_cases(self):
        got, want = [4] * 20 + [9] * 12, [4] * 32
        self.assertTrue(parity.compare_case(parity.Case("plain", [1]), got, want)["passed"])
        self.assertFalse(parity.compare_case(parity.Case("recall", [1], recall="red fox"), got, want)["passed"])

    def test_generating_past_the_reference_end_fails(self):
        self.assertFalse(parity.compare_case(parity.Case("plain", [1]), [4] * 11, [4] * 10)["passed"])

    def test_reference_must_recall_the_first_block(self):
        self.assertEqual(self.run_case([4] * 16, [4] * 16, recall="red fox")[0], 0)
        self.assertEqual(self.run_case([4] * 16, [4] * 16, recall="blue owl")[0], 1)


if __name__ == "__main__":
    unittest.main()
