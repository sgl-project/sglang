"""Nemotron Shortcut logit-space routing, SDSA index-key sidecar invariants and the
SDSA decode-select per-forward tables on CPU."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.sdsa_kv_pool import index_key_pool_info  # noqa: E402
from sglang.srt.models.nemotron_shortcut import route_logit_space  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLogitSpaceRouting(CustomTestCase):
    def test_selects_on_biased_logits_and_weights_unbiased_scores(self):
        # topk(logits + bias) picks experts {0, 2}; topk(sigmoid(logits) + bias)
        # would pick {0, 1}, so this case tells the two bias spaces apart.
        logits = torch.tensor([[4.0, 0.0, 3.5]])
        bias = torch.tensor([0.0, 0.6, 0.0])
        weights, ids = route_logit_space(
            hidden_states=torch.zeros(1, 8),
            gating_output=logits,
            topk=2,
            renormalize=True,
            bias=bias,
        )
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(sorted(ids[0].tolist()), [0, 2])
        expected = logits[0, ids[0].long()].sigmoid()
        torch.testing.assert_close(weights[0], expected / expected.sum())


class TestSdsaIndexKeySidecar(CustomTestCase):
    def test_index_keys_are_an_indexer_sidecar_of_the_kv_pool(self):
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        index_k_buffer_pool = list(torch.zeros(3, 128, 16).unbind(0))
        info = index_key_pool_info(64, (0, 3, 7), index_k_buffer_pool)
        self.assertIs(info.pool_name, PoolName.INDEXER)
        self.assertIs(info.indices_from_pool, PoolName.KV)
        self.assertEqual(info.layer_ids, (0, 3, 7))
        # A dense MTP draft has no index keys of its own.
        self.assertTrue(info.draft_may_omit)
        buffer_info = info.buffer_info
        self.assertIsInstance(buffer_info, IndexKeyBufferInfo)
        self.assertIs(buffer_info.key_layout, IndexKeyLayout.KEY_ROWS)
        self.assertEqual(buffer_info.compress_ratio, 1)
        # One key per KV slot, viewed as [slots, 1, dim] rows without a copy.
        for buffer, source in zip(buffer_info.buffers, index_k_buffer_pool):
            self.assertEqual(tuple(buffer.shape), (128, 1, 16))
            self.assertEqual(buffer.data_ptr(), source.data_ptr())


try:
    from sglang.srt.layers.attention import sdsa_decode_select as sds
except ImportError:  # no triton
    sds = None

TOPK, INDEX_DIM, PAGE = 2048, 128, 64


def _pool(num_pool_rows, width, lens, device):
    """req_to_token rows made of whole shuffled pages; returns (req_to_token, num_slots)."""
    num_pages = sum(-(-n // PAGE) for n in lens) + 1
    pages = (torch.randperm(num_pages - 1) + 1).tolist()
    r2t = torch.zeros(num_pool_rows, width, dtype=torch.int32)
    for row, n in enumerate(lens):
        own = torch.tensor([pages.pop() for _ in range(-(-n // PAGE))])
        toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n]
        r2t[row, :n] = toks.to(torch.int32)
    return r2t.to(device), num_pages * PAGE


@unittest.skipIf(sds is None, "needs triton")
class TestDecodeSelectPrep(CustomTestCase):
    """The per-forward tables, on CPU."""

    def test_prep(self):
        lens = [3000, 5000, 70]
        r2t, _ = _pool(4, 5120, lens, "cpu")
        sel = sds.SdsaDecodeSelect(r2t, 5120, TOPK, "cpu", 1 << 30)
        self.assertTrue(sel.ok)
        rpi = torch.tensor([2, 0, 1])
        # two rows per request; the second sees one more key. One value is out of range.
        ctx = torch.tensor([3000, 3001, 5000, 9999, 70, 71], dtype=torch.int32)
        page_table, group_lens, group_req, offsets, clamped = sel.prep(rpi, ctx, 2)
        self.assertEqual(page_table.shape, (3, 5120 // PAGE))
        self.assertEqual(page_table[0, 0].item(), r2t[2, 0].item() // PAGE)
        self.assertEqual(page_table[1, 3].item(), r2t[0, 3 * PAGE].item() // PAGE)
        self.assertEqual(group_lens.tolist(), [3001, 5120, 71])
        self.assertEqual(group_req.tolist(), [0, 1, 2])
        self.assertEqual(offsets.tolist(), [2 * 5120] * 2 + [0] * 2 + [5120] * 2)
        self.assertEqual(clamped.tolist(), [3000, 3001, 5000, 5120, 70, 71])

    def test_get_prep_is_cached_per_forward(self):
        r2t, _ = _pool(2, 4096, [3000, 4000], "cpu")
        sel = sds.SdsaDecodeSelect(r2t, 4096, TOPK, "cpu", 1 << 30)
        fb = SimpleNamespace(
            req_pool_indices=torch.tensor([1, 0]),
            seq_lens=torch.tensor([4000, 3000]),
            positions=None,
        )
        rows = SimpleNamespace(
            context_lens=torch.tensor([4000, 3000], dtype=torch.int32)
        )
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):  # CPU-only torch builds cannot query the CUDA stream
            a = sel.get_prep(fb, rows, 1, None)
            self.assertIs(sel.get_prep(fb, rows, 1, a), a)
            fb.req_pool_indices.add_(0)  # in-place update bumps the tensor version
            self.assertIsNot(sel.get_prep(fb, rows, 1, a), a)
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):  # a cache built eagerly is never reused by the graph capture
            self.assertIsNot(sel.get_prep(fb, rows, 1, a), a)

    def test_get_prep_with_inference_tensors(self):
        # SGLANG_ENABLE_TORCH_INFERENCE_MODE: the scheduler's tensors keep no version
        r2t, _ = _pool(2, 4096, [3000, 4000], "cpu")
        sel = sds.SdsaDecodeSelect(r2t, 4096, TOPK, "cpu", 1 << 30)
        with torch.inference_mode():
            fb = SimpleNamespace(
                req_pool_indices=torch.tensor([1, 0]),
                seq_lens=torch.tensor([4000, 3000]),
                positions=torch.tensor([3999, 2999]),
            )
            rows = SimpleNamespace(
                context_lens=torch.tensor([4000, 3000], dtype=torch.int32)
            )
            self.assertTrue(fb.req_pool_indices.is_inference())
            with patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ):
                a = sel.get_prep(fb, rows, 1, None)
                self.assertIs(sel.get_prep(fb, rows, 1, a), a)

    def test_requests_per_chunk(self):
        r2t = torch.zeros(2, 1024, dtype=torch.int32)
        # 1 GiB of FP32 scores at a 1M-wide score row = 256 rows.
        sel = sds.SdsaDecodeSelect(r2t, 1 << 20, TOPK, "cpu", 1 << 30)
        self.assertEqual(sel.requests_per_chunk(1), 256)
        self.assertEqual(sel.requests_per_chunk(4), 64)
        self.assertEqual(sel.requests_per_chunk(8), 32)
        tiny = sds.SdsaDecodeSelect(r2t, 1 << 20, TOPK, "cpu", 1)
        self.assertEqual(tiny.requests_per_chunk(8), 1)  # never below one request

    def _applicable(self, rows_per_req, capturing, batch=2):
        r2t = torch.zeros(batch, 4096, dtype=torch.int32)
        sel = sds.SdsaDecodeSelect(r2t, 4096, TOPK, "cpu", 1 << 30)
        n = batch * rows_per_req
        q = torch.zeros(n, INDEX_DIM, dtype=torch.bfloat16)
        keys = torch.zeros(4, PAGE, INDEX_DIM, dtype=torch.bfloat16)
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=capturing
        ):
            return sel.applicable(q, keys, n, batch)

    def test_applicable_is_the_same_in_capture_and_eager(self):
        for r, want in ((0, False), (1, True), (8, True), (9, False)):
            for capturing in (True, False):
                self.assertEqual(self._applicable(r, capturing), want, (r, capturing))

    def test_overflow_guard(self):
        r2t = torch.zeros(2, 2**30, dtype=torch.int32, device="meta")
        sel = sds.SdsaDecodeSelect(r2t, 2**30, TOPK, "cpu", 1 << 30)
        self.assertFalse(sel.ok)

    def test_applicable_routing(self):
        # Static routing: dtype / rows per request / index dim, and the short-page-table
        # many-rows region where the generic path is faster.
        def applicable(width, batch, r, dtype=torch.bfloat16, dim=INDEX_DIM):
            sel = sds.SdsaDecodeSelect(
                torch.zeros(2, width, dtype=torch.int32, device="cpu"),
                width,
                TOPK,
                torch.device("cpu"),
                1 << 30,
            )
            q = torch.zeros(batch * r, dim, dtype=dtype, device="cpu")
            return sel.applicable(q, q, batch * r, batch)

        wide = 262144
        self.assertTrue(applicable(wide, 256, 1))
        self.assertTrue(applicable(wide, 8, 1))  # 8 rows: fused
        self.assertFalse(applicable(wide, 7, 1))  # 7 rows: default
        self.assertFalse(applicable(wide, 1, 4))  # 4 rows: default
        self.assertTrue(applicable(wide, 2, 4))  # 8 rows
        self.assertTrue(applicable(wide, 64, 8))
        self.assertFalse(applicable(wide, 64, 9))  # more than 8 rows per request
        self.assertFalse(applicable(wide, 64, 1, dtype=torch.float16))
        self.assertFalse(applicable(wide, 64, 1, dim=64))
        # Short table: fused below 128 rows, default from 128.
        self.assertTrue(applicable(8192, 127, 1))
        self.assertFalse(applicable(8192, 128, 1))
        self.assertTrue(applicable(8193, 128, 1))
        self.assertTrue(applicable(8193, 256, 1))
        self.assertTrue(applicable(4096, 16, 4))  # 64 rows
        self.assertFalse(applicable(4096, 32, 4))  # 128 rows
        self.assertTrue(applicable(1024, 8, 1))
        self.assertFalse(applicable(1024, 7, 1))


if __name__ == "__main__":
    unittest.main()
