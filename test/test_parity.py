"""The parity gate must require evidence beyond a KV-block boundary."""
from contextlib import redirect_stdout, nullcontext
import io
import unittest
from unittest.mock import patch

import torch

import parity


class BoundaryCoverage(unittest.TestCase):
    def run_case(self, got, want, max_tokens=32, min_match=16, recall="", scores=None):
        case = parity.Case("boundary", [1] * 250, min_generated=8, recall=recall)
        output = io.StringIO()
        argv = ["parity.py", "--max-tokens", str(max_tokens), "--min-match", str(min_match)]
        engine = {"runs": {"serial": [got]}, "dtype": torch.float32, "observed": {}}
        reference = {"tokens": [want]}
        if scores is not None:
            argv.append("--logits")
            engine["logits"], reference["logits"] = scores
        with patch("sys.argv", argv), \
             patch.object(parity.AutoTokenizer, "from_pretrained") as tokenizer, \
             patch.object(parity, "build_cases", return_value=[case]), \
             patch.object(parity, "dvllm_greedy", return_value=engine), \
             patch.object(parity, "verification_lock", return_value=nullcontext()), \
             patch.object(parity, "release_memory"), \
             patch.object(parity, "reference", return_value=reference), \
             redirect_stdout(output), self.assertRaises(SystemExit) as result:
            tokenizer.return_value.decode.return_value = "Item 1: red fox."
            parity.main()
        return result.exception.code, output.getvalue()

    def test_early_eos_does_not_count_as_boundary_coverage(self):
        code, output = self.run_case([4] * 7, [4] * 7)
        self.assertEqual(code, 1)
        self.assertIn("ended before the required cache-boundary coverage", output)

    def test_long_history_requires_a_decode_token(self):
        class Tokenizer:
            def encode(self, text, *, add_special_tokens=False):
                return list(text.encode())

        def prompt(tokenizer, text, tokenize=True):
            return tokenizer.encode(text) if tokenize else text

        with patch.object(parity, "native_prompt", side_effect=prompt):
            [case] = [c for c in parity.build_cases(Tokenizer()) if len(c.prompt_ids) == 1300]

        # An identical EOS from the prefill step provides no decode evidence.
        one_token = parity.compare_case(case, [0], [0], min_match=1)
        self.assertFalse(one_token["coverage"])
        self.assertFalse(one_token["passed"])
        two_tokens = parity.compare_case(case, [4, 0], [4, 0], min_match=1)
        self.assertTrue(two_tokens["coverage"])
        self.assertTrue(two_tokens["passed"])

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

    def test_recall_requires_full_match_even_with_threshold_override(self):
        code, _ = self.run_case([4] * 20 + [9] * 12, [4] * 32, min_match=1, recall="red fox")
        self.assertEqual(code, 1)

    def test_matching_tokens_do_not_pass_without_all_comparable_scores(self):
        tokens = [4] * 8
        scores = [torch.tensor([0.0, 1.0])] * len(tokens)
        for left, right in (([], [scores]), ([[]], [scores]), ([scores], [scores[:-1]])):
            with self.subTest(left=len(left), right=len(right)):
                code, output = self.run_case(tokens, tokens, scores=(left, right))
                self.assertEqual(code, 1)
                self.assertIn("missing comparable logits", output)
        self.assertEqual(self.run_case(tokens, tokens, scores=([scores], [scores]))[0], 0)

    def test_logits_include_first_divergent_step_but_not_later_histories(self):
        got, want = [4] * 20 + [9] * 12, [4] * 32
        shared = [torch.tensor([0.0, 1.0])] * 21
        later = [torch.tensor([1.0, 0.0])] * 11
        self.assertEqual(self.run_case(got, want, scores=([shared + later], [shared + shared[:11]]))[0], 0)
        self.assertEqual(self.run_case(got, want, scores=([shared[:-1]], [shared]))[0], 1)

    def test_generating_past_the_reference_end_fails(self):
        self.assertFalse(parity.compare_case(parity.Case("plain", [1]), [4] * 11, [4] * 10)["passed"])

    def test_reference_must_recall_the_first_block(self):
        self.assertEqual(self.run_case([4] * 16, [4] * 16, recall="red fox")[0], 0)
        self.assertEqual(self.run_case([4] * 16, [4] * 16, recall="blue owl")[0], 1)


if __name__ == "__main__":
    unittest.main()
