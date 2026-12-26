import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import flashinfer_throwaway_topk as ft


class TestFlashInferThrowawayTopKCPU(unittest.TestCase):
    def setUp(self):
        ft.is_sm100_plus.cache_clear()
        ft.has_flashinfer_mqa_topk.cache_clear()
        ft.has_flashinfer_paged_mqa_topk.cache_clear()

    def tearDown(self):
        ft.is_sm100_plus.cache_clear()
        ft.has_flashinfer_mqa_topk.cache_clear()
        ft.has_flashinfer_paged_mqa_topk.cache_clear()

    def test_refuses_pre_sm100(self):
        mock_arch = MagicMock()
        mock_arch.is_sm_at_least.return_value = False
        with patch.object(ft, "current_arch", return_value=mock_arch):
            self.assertFalse(ft.is_sm100_plus())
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

    def test_sm100_enabled_gate(self):
        mock_arch = MagicMock()
        mock_arch.is_sm_at_least.return_value = True
        with patch.object(ft, "current_arch", return_value=mock_arch):
            self.assertTrue(ft.is_sm100_plus())
            with envs.SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK.override(False):
                self.assertFalse(ft.throwaway_topk_enabled())
            with envs.SGLANG_OPT_FLASHINFER_THROWAWAY_TOPK.override(True):
                self.assertTrue(ft.throwaway_topk_enabled())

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
