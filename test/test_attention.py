"""Tiny references; set DVLLM_TEST_DEVICE=mps for local Metal checks."""

import os
import unittest
from unittest.mock import PropertyMock, patch

import torch

from dvllm.layers.attention import Attention, sdpa
from dvllm.utils.context import Context, get_context, reset_context, set_context


class AttentionReference(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.device = torch.device(os.environ.get("DVLLM_TEST_DEVICE", "cpu"))
        self.attn = Attention(4, 4, 0.5, 2)
        self.attn.k_cache = torch.full((8, 4, 2, 4), float("nan"), device=self.device)
        self.attn.v_cache = torch.full_like(self.attn.k_cache, float("nan"))

    def tearDown(self):
        reset_context()

    def rand(self, length, heads=2):
        return torch.randn(length, heads, 4, device=self.device)

    def reference(self, q, k, v, offset):
        q = q.transpose(0, 1)
        k = k.repeat_interleave(2, 1).transpose(0, 1)
        v = v.repeat_interleave(2, 1).transpose(0, 1)
        scores = q @ k.transpose(-2, -1) * 0.5
        mask = torch.arange(k.shape[1], device=self.device)[None, :] > (
            torch.arange(q.shape[1], device=self.device)[:, None] + offset
        )
        return (scores.masked_fill(mask, -float("inf")).softmax(-1) @ v).transpose(0, 1)

    def slots(self, table, start, end):
        return [table[p // 4] * 4 + p % 4 for p in range(start, end)]

    def seed_cache(self, table, k, v, end):
        slots = torch.tensor(self.slots(table, 0, end), device=self.device)
        self.attn.k_cache.flatten(0, 1)[slots] = k[:end]
        self.attn.v_cache.flatten(0, 1)[slots] = v[:end]

    def prefill_context(self, q_lens, k_lens, tables, slots, host=False):
        cu_q, cu_k = [0], [0]
        for q_len, k_len in zip(q_lens, k_lens):
            cu_q.append(cu_q[-1] + q_len)
            cu_k.append(cu_k[-1] + k_len)
        kwargs = {}
        if host:
            kwargs = dict(
                cu_seqlens_q_host=tuple(cu_q),
                cu_seqlens_k_host=tuple(cu_k),
                slot_mapping_host=tuple(slots),
            )
        set_context(
            True,
            torch.tensor(cu_q, device=self.device),
            torch.tensor(cu_k, device=self.device),
            slot_mapping=torch.tensor(slots, device=self.device, dtype=torch.int32),
            block_tables=torch.tensor(tables, device=self.device, dtype=torch.int32),
            **kwargs,
        )

    def test_multiple_prefix_hits_noncontiguous_pages_and_query_offsets(self):
        tables = [[4, 1, 6], [4, 3, -1]]
        keys, values = [self.rand(9), self.rand(7)], [self.rand(9), self.rand(7)]
        keys[1][:4], values[1][:4] = keys[0][:4], values[0][:4]
        offsets = [5, 4]
        queries = [self.rand(4, 4), self.rand(3, 4)]
        expected = torch.cat(
            [
                self.reference(q, k, v, off)
                for q, k, v, off in zip(queries, keys, values, offsets)
            ]
        )
        slots = self.slots(tables[0], 5, 9) + self.slots(tables[1], 4, 7)
        for chunk in (None, 1, 2, 3):
            with self.subTest(chunk=chunk):
                self.attn.k_cache.fill_(float("nan"))
                self.attn.v_cache.fill_(float("nan"))
                for table, k, v, off in zip(tables, keys, values, offsets):
                    self.seed_cache(table, k, v, off)
                self.prefill_context([4, 3], [9, 7], tables, slots)
                actual = self.attn(
                    torch.cat(queries),
                    torch.cat([keys[0][5:], keys[1][4:]]),
                    torch.cat([values[0][5:], values[1][4:]]),
                    chunk,
                )
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                for table, k, v in zip(tables, keys, values):
                    got_k, got_v = self.attn._gather_cache(
                        self.attn.k_cache,
                        self.attn.v_cache,
                        torch.tensor(table, device=self.device),
                        len(k),
                    )
                    torch.testing.assert_close(got_k, k)
                    torch.testing.assert_close(got_v, v)

    def test_scheduled_partial_page_chunks_equal_full_causal_attention(self):
        q, k, v = self.rand(11, 4), self.rand(11), self.rand(11)
        table = [7, 2, 5]
        outputs = []
        for start, end in ((0, 3), (3, 5), (5, 10), (10, 11)):
            self.prefill_context(
                [end - start], [end], [table], self.slots(table, start, end)
            )
            outputs.append(self.attn(q[start:end], k[start:end], v[start:end], 2))
        torch.testing.assert_close(
            torch.cat(outputs), self.reference(q, k, v, 0), atol=2e-6, rtol=2e-5
        )

    def test_decode_matches_dense_history_with_different_lengths(self):
        lengths = [10, 5]
        for tables in (
            [[6, 2, 4], [3, 7, -1]],  # scattered pages
            [[1, 2, 3], [5, 6, -1]],  # one contiguous run
            [[7, 6, 5], [1, 0, -1]],  # reused pages, in reverse
        ):
            with self.subTest(tables=tables):
                self.attn.k_cache.fill_(float("nan"))
                self.attn.v_cache.fill_(float("nan"))
                queries, keys, values, slots, expected = [], [], [], [], []
                for table, length in zip(tables, lengths):
                    k, v, q = self.rand(length), self.rand(length), self.rand(1, 4)
                    self.seed_cache(table, k, v, length - 1)
                    slots += self.slots(table, length - 1, length)
                    queries.append(q)
                    keys.append(k[-1:])
                    values.append(v[-1:])
                    expected.append(self.reference(q, k, v, length - 1))
                set_context(
                    False,
                    slot_mapping=torch.tensor(slots, device=self.device),
                    context_lens=torch.tensor(lengths, device=self.device),
                    block_tables=torch.tensor(tables, device=self.device),
                )
                actual = self.attn(
                    torch.cat(queries), torch.cat(keys), torch.cat(values)
                )
                torch.testing.assert_close(
                    actual, torch.cat(expected), atol=2e-6, rtol=2e-5
                )

    def test_decode_rejects_mismatched_metadata_batch_sizes(self):
        q = self.rand(2, 4)
        k_cache = torch.zeros_like(self.attn.k_cache)
        v_cache = torch.zeros_like(self.attn.v_cache)
        for lengths, tables in (
            ([1, 1], [[0]]),              # missing block-table row
            ([1], [[0], [1]]),            # missing context length
            ([1], [[0]]),                 # both metadata arrays too short
            ([1, 1], [[0], [1], [2]]),   # extra block-table row
            ([1, 1, 1], [[0], [1], [2]]),
        ):
            with self.subTest(lengths=lengths, tables=tables):
                ctx = Context(
                    context_lens=torch.tensor(lengths, device=self.device),
                    block_tables=torch.tensor(tables, device=self.device),
                )
                with self.assertRaisesRegex(ValueError, "batch size"):
                    self.attn._fallback_decode_attention(q, k_cache, v_cache, ctx)

    def test_decode_rejects_an_invalid_earlier_history_page(self):
        q = self.rand(1, 4)
        for k_pages, v_pages in ((2, 2), (3, 2), (2, 3)):
            k_cache = torch.zeros(k_pages, 4, 2, 4, device=self.device)
            v_cache = torch.zeros(v_pages, 4, 2, 4, device=self.device)
            for page in (-1, 2):
                with self.subTest(k_pages=k_pages, v_pages=v_pages, page=page):
                    ctx = Context(
                        context_lens=torch.tensor([5], device=self.device),
                        block_tables=torch.tensor([[page, 0]], device=self.device),
                    )
                    with self.assertRaisesRegex(IndexError, "history page"):
                        self.attn._fallback_decode_attention(q, k_cache, v_cache, ctx)

    def test_history_runs_merge_neighbouring_pages(self):
        ctx = Context(
            context_lens=torch.tensor([10, 5, 4, 0]),
            block_tables=torch.tensor(
                [[1, 2, 5], [3, 2, -1], [0, -1, -1], [0, 0, 0]]
            ),
        )
        self.assertEqual(
            ctx.history_runs(4, 6),
            (((4, 12), (20, 22)), ((12, 16), (8, 9)), ((0, 4),), ((0, 0),)),
        )

    def test_empty_cache_warmup_and_chunked_fresh_prefill(self):
        self.attn.k_cache = self.attn.v_cache = torch.tensor([], device=self.device)
        q, k, v = self.rand(7, 4), self.rand(7), self.rand(7)
        set_context(True)
        expected = self.reference(q, k, v, 0)
        for chunk in (None, 1, 3):
            torch.testing.assert_close(
                self.attn(q, k, v, chunk), expected, atol=2e-6, rtol=2e-5
            )

    def test_masked_cache_writes_and_noncontiguous_projection(self):
        self.attn.k_cache.fill_(321)
        self.attn.v_cache.fill_(-321)
        k, v = self.rand(8)[::2], self.rand(8)[::2]
        for slots in ([19, -1, 3, -1], [-1, -1, -1, -1]):
            with self.subTest(slots=slots):
                before_k, before_v = (
                    self.attn.k_cache.clone(),
                    self.attn.v_cache.clone(),
                )
                set_context(True, slot_mapping=torch.tensor(slots, device=self.device))
                self.attn(self.rand(4, 4), k, v)
                for row, slot in enumerate(slots):
                    if slot >= 0:
                        before_k.flatten(0, 1)[slot] = k[row]
                        before_v.flatten(0, 1)[slot] = v[row]
                torch.testing.assert_close(self.attn.k_cache, before_k)
                torch.testing.assert_close(self.attn.v_cache, before_v)

    def test_host_metadata_avoids_scalar_extraction_and_is_reused(self):
        k, v, q = self.rand(3), self.rand(3), self.rand(3, 4)
        self.prefill_context([3], [3], [[0]], [0, 1, 2], host=True)
        with (
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host copy")),
            patch.object(
                torch.Tensor, "item", side_effect=AssertionError("scalar sync")
            ),
        ):
            self.attn(q, k, v)
            first = get_context().cache_write_runs()
            self.attn(q, k, v)
            self.assertIs(first, get_context().cache_write_runs())
        set_context(
            False,
            context_lens=torch.tensor([3], device=self.device),
            context_lens_host=(3,),
            block_tables=torch.tensor([[0]], device=self.device),
            slot_mapping=torch.tensor([2], device=self.device),
            block_tables_host=([0],),
            slot_mapping_host=(2,),
        )
        with (
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("host copy")),
            patch.object(
                torch.Tensor, "item", side_effect=AssertionError("scalar sync")
            ),
        ):
            self.attn(q[-1:], k[-1:], v[-1:])

    def test_legacy_host_lengths_copy_once_and_reset_per_step(self):
        ctx = Context(context_lens=torch.tensor([3, 5], device=self.device))
        first = ctx.host_values("context_lens")
        self.assertEqual(first, (3, 5))
        with patch.object(
            torch.Tensor, "cpu", side_effect=AssertionError("repeat copy")
        ):
            self.assertIs(first, ctx.host_values("context_lens"))
        set_context(False, context_lens=torch.tensor([7], device=self.device))
        self.assertEqual(get_context().host_values("context_lens"), (7,))

    def test_invalid_or_duplicate_slots_fail_before_writing(self):
        self.attn.k_cache.zero_()
        self.attn.v_cache.zero_()
        for slots in ([1, 1, 2], [1, -2, 2]):
            with self.subTest(slots=slots):
                ctx = Context(slot_mapping=torch.tensor(slots, device=self.device))
                with self.assertRaisesRegex(ValueError, "slot_mapping"):
                    self.attn._store_kvcache(self.rand(3), self.rand(3), ctx)
                self.assertEqual(self.attn.k_cache.count_nonzero().item(), 0)
                self.assertEqual(self.attn.v_cache.count_nonzero().item(), 0)

    def test_out_of_range_slot_leaves_both_caches_unchanged(self):
        for k_pages, v_pages in ((8, 8), (9, 8), (8, 9)):
            self.attn.k_cache = torch.zeros(k_pages, 4, 2, 4, device=self.device)
            self.attn.v_cache = torch.zeros(v_pages, 4, 2, 4, device=self.device)
            for slots in ([32], [1, 32], [1, 31, 32]):
                with self.subTest(k_pages=k_pages, v_pages=v_pages, slots=slots):
                    ctx = Context(slot_mapping_host=tuple(slots))
                    with self.assertRaisesRegex(IndexError, "slot_mapping"):
                        self.attn._store_kvcache(
                            self.rand(len(slots)), self.rand(len(slots)), ctx
                        )
                    self.assertEqual(self.attn.k_cache.count_nonzero().item(), 0)
                    self.assertEqual(self.attn.v_cache.count_nonzero().item(), 0)

    def test_mapping_row_count_matches_both_projections(self):
        self.attn.k_cache.zero_()
        self.attn.v_cache.zero_()
        for key_rows, value_rows in ((2, 3), (3, 2), (4, 4)):
            with self.subTest(key_rows=key_rows, value_rows=value_rows):
                ctx = Context(slot_mapping=torch.tensor([1, 2, 3], device=self.device))
                with self.assertRaisesRegex(ValueError, "slot_mapping"):
                    self.attn._store_kvcache(
                        self.rand(key_rows), self.rand(value_rows), ctx
                    )
                self.assertEqual(self.attn.k_cache.count_nonzero().item(), 0)
                self.assertEqual(self.attn.v_cache.count_nonzero().item(), 0)

    def test_write_runs_split_at_page_jumps_and_padding(self):
        ctx = Context(slot_mapping=torch.tensor([6, 7, 20, 21, -1, 22, 3]))
        self.assertEqual(
            ctx.cache_write_runs(), ((0, 2, 6), (2, 4, 20), (5, 6, 22), (6, 7, 3))
        )

    def test_vector_writes_preserve_cache_precision_and_empty_mapping(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.attn.k_cache = self.attn.k_cache.to(dtype).zero_()
                self.attn.v_cache = self.attn.v_cache.to(dtype).zero_()
                k, v = self.rand(2).to(dtype), self.rand(2).to(dtype)
                ctx = Context(slot_mapping=torch.tensor([17, 3], device=self.device))
                self.attn._store_kvcache(k, v, ctx)
                slots = torch.tensor([17, 3], device=self.device)
                torch.testing.assert_close(self.attn.k_cache.flatten(0, 1)[slots], k)
                torch.testing.assert_close(self.attn.v_cache.flatten(0, 1)[slots], v)
                empty = Context(
                    slot_mapping=torch.empty(0, device=self.device, dtype=torch.int32)
                )
                self.attn._store_kvcache(k[:0], v[:0], empty)
                torch.testing.assert_close(self.attn.k_cache.flatten(0, 1)[slots], k)


class LongHistory(unittest.TestCase):
    device = os.environ.get("DVLLM_TEST_DEVICE", "cpu")

    def test_few_queries_over_long_history(self):
        # On MPS this must not reach the kernel that garbles long histories.
        torch.manual_seed(3)
        native = torch.nn.functional.scaled_dot_product_attention
        for rows, length in ((1, 1023), (1, 1024), (3, 1100)):
            for masked in (False, True):
                with self.subTest(rows=rows, length=length, masked=masked):
                    q = torch.randn(1, 4, rows, 8, device=self.device)
                    k, v = torch.randn(2, 1, 4, length, 8, device=self.device)
                    mask = None
                    if masked:
                        mask = torch.rand(rows, length, device=self.device) > 0.3
                    with patch(
                        "torch.nn.functional.scaled_dot_product_attention",
                        side_effect=native,
                    ) as call:
                        out = sdpa(q, k, v, 0.5, mask)
                    if self.device == "mps" and length >= 1024:
                        self.assertGreater(call.call_args.args[0].shape[2], 8)
                    scores = q @ k.transpose(-2, -1) * 0.5
                    if masked:
                        scores = scores.masked_fill(~mask, -float("inf"))
                    torch.testing.assert_close(
                        out, scores.softmax(-1) @ v, rtol=1e-4, atol=1e-5
                    )


class FlashPrefillInterface(unittest.TestCase):
    """Interface-only mocks do not establish CUDA kernel correctness."""

    def tearDown(self):
        reset_context()

    def run_flash(self, page_size, function, paged=True):
        attn = Attention(2, 4, 0.5, 1)
        attn.k_cache = torch.zeros(3, page_size, 1, 4)
        attn.v_cache = torch.ones_like(attn.k_cache)
        q, k, v = torch.zeros(2, 2, 4), torch.zeros(2, 1, 4), torch.ones(2, 1, 4)
        set_context(
            True,
            torch.tensor([0, 2]),
            torch.tensor([0, 5 if paged else 2]),
            block_tables=torch.tensor([[2]]) if paged else None,
        )
        with (
            patch("dvllm.layers.attention.HAS_FLASH_ATTN", True),
            patch("dvllm.layers.attention.HAS_TRITON", False),
            patch("dvllm.layers.attention.flash_attn_varlen_func", function),
            patch.object(attn, "_store_kvcache"),
            patch.object(attn, "_fallback_prefill_attention", return_value="fallback"),
            patch.object(
                torch.Tensor,
                "device",
                new_callable=PropertyMock,
                return_value=torch.device("cuda"),
            ),
        ):
            result = attn(q, k, v)
        return result, attn, k

    def test_paged_api_gets_rank_four_cache_and_block_table(self):
        calls = []

        def flash(q, k, v, block_table=None, **kwargs):
            calls.append((k, v, block_table))
            return "flash"

        result, attn, _ = self.run_flash(256, flash)
        self.assertEqual(result, "flash")
        self.assertIs(calls[0][0], attn.k_cache)
        self.assertIs(calls[0][1], attn.v_cache)
        self.assertIs(calls[0][2], get_context().block_tables)

    def test_unsupported_page_size_or_interface_uses_fallback(self):
        def flash(q, k, v, block_table=None, **kwargs):
            raise AssertionError("unsupported page size")

        self.assertEqual(self.run_flash(4, flash)[0], "fallback")

        def old_flash(q, k, v, **kwargs):
            raise AssertionError("unsupported paged interface")

        self.assertEqual(self.run_flash(256, old_flash)[0], "fallback")

    def test_fresh_flash_api_receives_unpaged_projected_keys(self):
        calls = []

        def flash(q, k, v, **kwargs):
            calls.append((k, kwargs))
            return "flash"

        result, _, fresh_k = self.run_flash(256, flash, paged=False)
        self.assertEqual(result, "flash")
        self.assertIs(calls[0][0], fresh_k)
        self.assertNotIn("block_table", calls[0][1])


if __name__ == "__main__":
    unittest.main()
