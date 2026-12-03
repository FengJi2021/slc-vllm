"""The parity gate must require evidence beyond a KV-block boundary."""
from contextlib import redirect_stdout, nullcontext
import io
import unittest
from unittest.mock import patch

import torch

import parity


class BoundaryCoverage(unittest.TestCase):
    def run_case(self, got, want, max_tokens=32, min_match=16):
        case = parity.Case("boundary", [1] * 250, min_generated=8)
        output = io.StringIO()
        with patch("sys.argv", ["parity.py", "--max-tokens", str(max_tokens),
                                "--min-match", str(min_match)]), \
             patch.object(parity.AutoTokenizer, "from_pretrained"), \
             patch.object(parity, "build_cases", return_value=[case]), \
             patch.object(parity, "dvllm_greedy", return_value={"tokens": [got], "dtype": torch.float32, "observed": {}, "engine_config": {}}), \
             patch.object(parity, "verification_lock", return_value=nullcontext()), \
             patch.object(parity, "release_memory"), \
             patch.object(parity, "metadata", return_value={}), \
             patch.object(parity, "reference", return_value={"tokens": [want]}), \
             redirect_stdout(output), self.assertRaises(SystemExit) as result:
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


if __name__ == "__main__":
    unittest.main()
