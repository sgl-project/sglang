import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import flashinfer_throwaway_topk as ft
from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import (
    _ThrowawayPrefillCandidates,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestFlashInferThrowawayTopKCPU(unittest.TestCase):
    @staticmethod
    def _clear_caches():
        ft.is_sm10x.cache_clear()
        ft._has_flashinfer_attn_score_cls.cache_clear()

    def setUp(self):
        self._clear_caches()
        self.addCleanup(self._clear_caches)

    def test_refuses_non_sm10x(self):
        mock_arch = MagicMock()
        mock_arch.is_sm.return_value = False
        with patch.object(ft, "current_arch", return_value=mock_arch):
            self.assertFalse(ft.is_sm10x())
            self.assertFalse(ft.has_flashinfer_mqa_topk())
            self.assertFalse(ft.has_flashinfer_paged_mqa_topk())
            with envs.SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK.override(True):
                self.assertFalse(ft.throwaway_topk_enabled())
                self.assertFalse(ft.can_use_ml5_throwaway_primsts())
                self.assertFalse(ft.can_use_dsv41_throwaway_prefill())
            with self.assertRaises(RuntimeError):
                ft.ML5ThrowawayTopK()
            with self.assertRaises(RuntimeError):
                ft.DSv41ThrowawayTopK()

    def test_sm10x_enabled_gate(self):
        mock_arch = MagicMock()
        mock_arch.is_sm.return_value = True
        with patch.object(ft, "current_arch", return_value=mock_arch):
            self.assertTrue(ft.is_sm10x())
            with envs.SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK.override(False):
                self.assertFalse(ft.throwaway_topk_enabled())
            with envs.SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK.override(True):
                self.assertTrue(ft.throwaway_topk_enabled())

    def test_verify_seq_lens_b1_alignment(self):
        context_lens = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
        next_n = 4
        raw_view = context_lens[next_n - 1 :: next_n]
        self.assertNotEqual(raw_view.contiguous().data_ptr() % 16, 0)
        cloned = raw_view.clone(memory_format=torch.contiguous_format)
        self.assertEqual(cloned.data_ptr() % 16, 0)
        self.assertEqual(cloned.tolist(), [13])

    def test_ml5_contract_guards(self):
        with (
            patch.object(ft, "is_sm10x", return_value=True),
            patch.object(ft, "has_flashinfer_mqa_topk", return_value=True),
            patch.object(ft, "has_flashinfer_paged_mqa_topk", return_value=True),
        ):
            ok = ft.ML5ThrowawayTopK(num_heads=8, top_k=2048, page_size=64)
            # Small prefill shapes stay on DeepGEMM (PrimsTS ~0.40 ms fixed overhead).
            self.assertFalse(ok.can_prefill(1024, 1, 512))
            self.assertFalse(ok.can_prefill(16384, 1, 512))
            self.assertTrue(ok.can_prefill(32768, 1, 2048))
            self.assertTrue(ok.can_prefill(16384, 1, 10000))
            self.assertFalse(ok.can_prefill(16384, 2, 10000))
            self.assertFalse(ok.can_prefill(0, 1, 512))
            self.assertFalse(ok.can_prefill((1 << 20) + 1, 1, 512))
            self.assertFalse(ok.can_prefill(32768, 0, 512))
            self.assertFalse(ok.can_prefill(32768, 1, 0))
            self.assertTrue(ok.can_paged_decode(16, 1, 32768))
            self.assertTrue(ok.can_paged_decode(8, 8, 1 << 20))
            self.assertFalse(ok.can_paged_decode(0, 1, 1024))
            self.assertFalse(ok.can_paged_decode(257, 1, 1024))
            self.assertFalse(ok.can_paged_decode(4, 9, 1024))
            self.assertFalse(ok.can_paged_decode(4, 1, (1 << 20) + 1))

            # H=16 is supported by paged decode only, not prefill.
            h16 = ft.ML5ThrowawayTopK(num_heads=16, top_k=2048, page_size=64)
            self.assertFalse(h16.can_prefill(1024, 1, 64))
            self.assertTrue(h16.can_paged_decode(4, 1, 1024))

            bad_topk = ft.ML5ThrowawayTopK(num_heads=8, top_k=256, page_size=64)
            self.assertFalse(bad_topk.can_prefill(1024, 1, 64))
            self.assertFalse(bad_topk.can_paged_decode(4, 1, 1024))

            bad_page = ft.ML5ThrowawayTopK(num_heads=8, top_k=2048, page_size=16)
            self.assertFalse(bad_page.can_paged_decode(4, 1, 1024))

    def test_ml5_prefill_chunking_and_alignment(self):
        calls = []

        class _FakeWrapper:
            def plan_ranges(
                self, starts, ends, qo_indptr=None, physical_kv_indptr=None
            ):
                calls.append(("plan", starts.shape[0], qo_indptr, physical_kv_indptr))

            def run_scaled(self, q, kv, w, out=None):
                calls.append(("run", q.shape[0], out is not None))
                res = torch.full((q.shape[0], 2048), 7, dtype=torch.int32)
                if out is not None:
                    out.copy_(res)
                    return out
                return res

        with patch.object(ft, "is_sm10x", return_value=True):
            helper = ft.ML5ThrowawayTopK(num_heads=8, top_k=2048, page_size=64)
            with patch.object(
                helper, "_get_prefill_wrapper", return_value=_FakeWrapper()
            ):
                num_rows = 8200
                q = torch.zeros((num_rows, 8, 128), dtype=torch.float8_e4m3fn)
                w = torch.ones((num_rows, 8), dtype=torch.float32)
                k = torch.zeros((1024, 128), dtype=torch.float8_e4m3fn)
                ks = torch.ones((1024,), dtype=torch.float32)
                starts = torch.zeros((num_rows,), dtype=torch.int32)
                ends = torch.full((num_rows,), 1024, dtype=torch.int32)
                out = helper.prefill_topk(
                    q_fp8=q,
                    weights=w,
                    k_fp8=k,
                    k_scale=ks,
                    starts=starts,
                    ends=ends,
                    qo_indptr=None,
                    kv_indptr=None,
                    max_context_length=1024,
                    batch_size=1,
                    deterministic=True,
                    sort=False,
                )
        self.assertEqual(out.shape, (num_rows, 2048))
        self.assertTrue((out == 7).all())
        # Chunk 1: 8192 (aligned to 32), chunk 2: 8 padded to 32.
        self.assertEqual(
            calls,
            [
                ("plan", 8192, None, None),
                ("run", 8192, True),
                ("plan", 32, None, None),
                ("run", 32, False),
            ],
        )

    def test_dsv41_contract_and_prepare_inputs(self):
        with (
            patch.object(ft, "is_sm10x", return_value=True),
            patch.object(ft, "has_flashinfer_mqa_topk", return_value=True),
        ):
            helper = ft.DSv41ThrowawayTopK(num_heads=32, top_k=512)
            self.assertTrue(
                helper.can_prefill(
                    num_heads=32,
                    top_k=512,
                    compression_ratio=2,
                    expected_ratio=2,
                    has_row_shard=False,
                )
            )
            self.assertFalse(
                helper.can_prefill(
                    num_heads=32,
                    top_k=512,
                    compression_ratio=2,
                    expected_ratio=2,
                    has_row_shard=True,
                )
            )
            self.assertFalse(
                helper.can_prefill(
                    num_heads=64,
                    top_k=512,
                    compression_ratio=1,
                    expected_ratio=1,
                    has_row_shard=False,
                )
            )

            prep = helper._prepare_inputs(
                q_fp4=torch.zeros((5, 32, 64), dtype=torch.int8),
                q_sf=torch.zeros((5, 32), dtype=torch.int32),
                weights=torch.ones((5, 32), dtype=torch.float32),
                k_fp4=torch.zeros((300, 64), dtype=torch.int8),
                k_sf=torch.zeros((300,), dtype=torch.int32),
                request_starts=torch.tensor([0, 0, 100, 100, 100], dtype=torch.int32),
                compress_lens=torch.tensor([1, 2, 1, 2, 3], dtype=torch.int32),
                lens_per_request=[100, 200],
                rows_per_request=[2, 3],
            )
            self.assertEqual(prep.num_rows, 5)
            self.assertEqual(prep.padded_rows, 8)
            self.assertEqual(prep.k_fp4.shape[0], 512)
            self.assertEqual(prep.k_sf.shape[0], 512)
            self.assertEqual(prep.qo_indptr.tolist(), [0, 2, 5])
            self.assertEqual(prep.kv_indptr.tolist(), [0, 100, 300])

            prep_single = helper._prepare_inputs(
                q_fp4=torch.zeros((8, 32, 64), dtype=torch.int8),
                q_sf=torch.zeros((8, 32), dtype=torch.int32),
                weights=torch.ones((8, 32), dtype=torch.float32),
                k_fp4=torch.zeros((256, 64), dtype=torch.int8),
                k_sf=torch.zeros((256,), dtype=torch.int32),
                request_starts=torch.zeros((8,), dtype=torch.int32),
                compress_lens=torch.full((8,), 10, dtype=torch.int32),
                lens_per_request=[256],
                rows_per_request=[8],
            )
            self.assertIsNone(prep_single.qo_indptr)
            self.assertIsNone(prep_single.kv_indptr)

    def test_throwaway_prefill_candidates_tail(self):
        blocks = torch.arange(10, dtype=torch.int32).unsqueeze(1).expand(10, 4).clone()
        valid_lens = torch.arange(10, dtype=torch.int32)
        cand = _ThrowawayPrefillCandidates(
            blocks=blocks, valid_lens=valid_lens, rows_per_request=[4, 6]
        )
        tail = cand.tail([2, 3])
        self.assertEqual(tail.rows_per_request, [2, 3])
        self.assertEqual(tail.valid_lens.tolist(), [2, 3, 7, 8, 9])
        self.assertEqual(tail.blocks[:, 0].tolist(), [2, 3, 7, 8, 9])

    def test_pad_heads_for_deepgemm(self):
        q = torch.randn(4, 8, 128, dtype=torch.float32).to(torch.float8_e4m3fn)
        w = torch.randn(4, 8, dtype=torch.float32)
        q_p, w_p = ft._pad_heads_for_deepgemm(q, w, target_heads=32)
        self.assertEqual(q_p.shape, (4, 32, 128))
        self.assertEqual(w_p.shape, (4, 32))
        self.assertTrue(torch.equal(q_p[:, :8].view(torch.uint8), q.view(torch.uint8)))
        self.assertTrue(torch.equal(w_p[:, :8], w))
        self.assertTrue((w_p[:, 8:] == 0).all())

    def test_pack_page_slots(self):
        positions = torch.tensor([[0, 63, 64, -1], [128, 1, -1, -1]], dtype=torch.int32)
        requests = torch.tensor([0, 1], dtype=torch.int32)
        page_table = torch.tensor([[10, 20, 30], [5, 7, 9]], dtype=torch.int32)
        out = torch.empty_like(positions)
        ft._pack_page_slots(positions, requests, page_table, 64, out)
        expected = torch.tensor(
            [[640, 703, 1280, -1], [576, 321, -1, -1]], dtype=torch.int32
        )
        self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
