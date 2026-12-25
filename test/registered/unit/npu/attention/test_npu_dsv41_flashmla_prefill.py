import types
import unittest

import torch

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE


def _make_stub_backend(sliding_window: int = 128):
    be = object.__new__(DeepseekV4AscendAttnBackend)
    be._dsv4_sliding_window_size = sliding_window
    be._dsv41_prefill_gather = {}
    return be


class TestNpuDsv41FlashMLAPrefill(unittest.TestCase):
    def test_rope_cos_sin_cache(self):
        angles = torch.linspace(0.0, 3.0, 16 * 32).view(16, 32)
        freqs = torch.complex(angles.cos(), angles.sin())
        rope = Dsv4NpuRoPE(freqs)
        cache = rope.ensure_cos_sin_cache()
        self.assertEqual(tuple(cache.shape), (16, 64))
        self.assertEqual(cache.dtype, torch.float32)
        self.assertTrue(torch.allclose(cache[:, :32], angles.cos()))
        self.assertTrue(torch.allclose(cache[:, 32:], angles.sin()))
        # Cached hit returns identical tensor object
        self.assertIs(rope.ensure_cos_sin_cache(allow_build=False), cache)

    def test_prefill_swa_plan_paged_bs1_and_bs2(self):
        be = _make_stub_backend(sliding_window=128)
        page = 128
        win_cache = torch.empty((16, page, 1, 544), dtype=torch.uint8)

        # bs=1: seq_len=300, q_len=100 -> first_pos=200 -> min_pos=73, last_pos=299
        fm = types.SimpleNamespace(
            request_window_layout=None,
            swa_page_table=torch.tensor([[3, 7, 11, 0]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 100],
            dsv41_win_sparse_indices=torch.full((100, 1, 128), 200, dtype=torch.int32),
        )
        fb = types.SimpleNamespace(
            seq_lens_cpu=[300],
            extend_seq_lens_cpu=[100],
            extend_prefix_lens_cpu=[200],
        )
        win_size, segs, win_idx = be._dsv41_prefill_swa_plan(fm, fb, win_cache, 100)
        self.assertEqual(win_size, 299 - 73 + 1)
        expected_segs = torch.tensor(
            [[3, 73, 128, 0], [7, 0, 128, 55], [11, 0, 44, 183]], dtype=torch.int32
        )
        self.assertTrue(torch.equal(segs, expected_segs))
        self.assertTrue(torch.equal(win_idx, torch.full((100, 128), 200 - 73, dtype=torch.int32)))

        # bs=2 multi-request
        fm2 = types.SimpleNamespace(
            request_window_layout=None,
            swa_page_table=torch.tensor([[1, 2, 0], [4, 5, 6]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 40, 100],
            dsv41_win_sparse_indices=torch.cat(
                [
                    torch.full((40, 1, 128), 10, dtype=torch.int32),
                    torch.full((60, 1, 128), 250, dtype=torch.int32),
                ],
                dim=0,
            ),
        )
        fb2 = types.SimpleNamespace(
            seq_lens_cpu=[150, 300],
            extend_seq_lens_cpu=[40, 60],
            extend_prefix_lens_cpu=[110, 240],
        )
        win_size2, segs2, win_idx2 = be._dsv41_prefill_swa_plan(fm2, fb2, win_cache, 100)
        # req0: [0, 149] -> 150 rows; req1: [113, 299] -> 187 rows
        self.assertEqual(win_size2, 150 + 187)
        self.assertEqual(int(win_idx2[0, 0]), 10)
        self.assertEqual(int(win_idx2[40, 0]), 150 + (250 - 113))
        self.assertEqual(int(segs2.shape[0]), 2 + 3)

    def test_prefill_cmp_plan_bs1_and_bs2(self):
        be = _make_stub_backend()
        page = 128
        cmp_cache = torch.empty((16, page, 1, 320), dtype=torch.uint8)
        fm = types.SimpleNamespace(
            c2_page_table=torch.tensor([[2, 9, 0], [5, 6, 0]], dtype=torch.int32),
            actual_seq_lengths_q_pa_cpu=[0, 32, 80],
        )
        fb = types.SimpleNamespace(
            seq_lens_cpu=[300, 400],  # cmp_lens = [150, 200]
            extend_seq_lens_cpu=[32, 48],
        )
        cmp_size, segs, row_base = be._dsv41_prefill_cmp_plan(fm, fb, 2, cmp_cache, 80)
        self.assertEqual(cmp_size, 350)
        self.assertEqual(int(row_base[0, 0]), 0)
        self.assertEqual(int(row_base[32, 0]), 150)
        expected_segs = torch.tensor(
            [[2, 0, 128, 0], [9, 0, 22, 128], [5, 0, 128, 150], [6, 0, 72, 278]],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(segs, expected_segs))


if __name__ == "__main__":
    unittest.main()
