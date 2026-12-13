from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

import unittest

import torch

from sglang.kernels.ops.speculative.dflash_candidates import (
    merge_candidates,
    topk_packed,
)


def _ref_merge(gathered: torch.Tensor, k: int, multiplier: float, softcap):
    n, width = gathered.shape
    tp = width // (2 * k)
    ids_out = torch.empty((n, k), dtype=torch.int64)
    vals_out = torch.empty((n, k), dtype=torch.float32)
    g_cpu = gathered.cpu()
    for i in range(n):
        cands = []
        for r in range(tp):
            for j in range(k):
                v = g_cpu[i, r * 2 * k + j].item()
                cid = int(g_cpu[i, r * 2 * k + k + j].item())
                cands.append((-v, r, j, v, cid))
        cands.sort()
        for t in range(k):
            _, _, _, v, cid = cands[t]
            x = v * multiplier
            if softcap is not None:
                x = (
                    torch.tanh(torch.tensor(x / softcap, dtype=torch.float32)).item()
                    * softcap
                )
            ids_out[i, t] = cid
            vals_out[i, t] = x
    return ids_out, vals_out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDFlashCandidates(unittest.TestCase):
    def test_neginf_and_narrow_trailing_chunk_no_duplicates(self):
        logits = torch.full(
            (4, 1025), float("-inf"), dtype=torch.float32, device="cuda"
        )
        logits[:, 5] = 3.5
        logits[:, 1024] = 2.0
        packed = topk_packed(logits, k=8, start=100)
        expected_ids = [105, 1124, 100, 101, 102, 103, 104, 106]
        for row in range(4):
            self.assertEqual(packed[row, 8:].long().tolist(), expected_ids)
            self.assertEqual(packed[row, 0].item(), 3.5)
            self.assertEqual(packed[row, 1].item(), 2.0)
            self.assertTrue(torch.isneginf(packed[row, 2:8]).all())

        # All -inf row across multiple chunks.
        all_neginf = torch.full(
            (3, 1030), float("-inf"), dtype=torch.bfloat16, device="cuda"
        )
        packed_inf = topk_packed(all_neginf, k=6, start=50)
        for row in range(3):
            self.assertEqual(
                packed_inf[row, 6:].long().tolist(), [50, 51, 52, 53, 54, 55]
            )

        # Merge -inf ties across non-power-of-two TP ranks without duplicates.
        shards = [topk_packed(logits, k=8, start=r * 1025) for r in range(3)]
        gathered = torch.cat(shards, dim=-1)
        ids, vals = merge_candidates(gathered, k=8, multiplier=1.5, softcap=10.0)
        ref_ids, ref_vals = _ref_merge(gathered, k=8, multiplier=1.5, softcap=10.0)
        self.assertTrue(torch.equal(ids.cpu(), ref_ids))
        torch.testing.assert_close(vals.cpu(), ref_vals, atol=1e-5, rtol=1e-5)

    def test_non_power_of_two_tp_and_k(self):
        torch.manual_seed(42)
        for tp in (1, 2, 3, 5, 6, 7, 12):
            for k in (1, 3, 5, 8):
                gathered = torch.randn(
                    (4, tp * 2 * k), dtype=torch.float32, device="cuda"
                )
                for r in range(tp):
                    gathered[:, r * 2 * k + k : (r + 1) * 2 * k] = torch.arange(
                        r * k, (r + 1) * k, device="cuda", dtype=torch.float32
                    )
                ids, vals = merge_candidates(
                    gathered, k=k, multiplier=0.75, softcap=None
                )
                ref_ids, ref_vals = _ref_merge(
                    gathered, k=k, multiplier=0.75, softcap=None
                )
                self.assertTrue(torch.equal(ids.cpu(), ref_ids))
                torch.testing.assert_close(vals.cpu(), ref_vals, atol=1e-5, rtol=1e-5)

    def test_non_contiguous_strided_and_expanded_views(self):
        torch.manual_seed(7)
        # Transposed logits (stride(1) != 1).
        transposed = torch.randn((32, 4), dtype=torch.float32, device="cuda").T
        torch.testing.assert_close(
            topk_packed(transposed, k=6, start=10),
            topk_packed(transposed.contiguous(), k=6, start=10),
        )

        # Expanded logits (stride(0) == 0).
        expanded_logits = torch.randn(
            (1, 2050), dtype=torch.float32, device="cuda"
        ).expand(5, 2050)
        torch.testing.assert_close(
            topk_packed(expanded_logits, k=5, start=0),
            topk_packed(expanded_logits.contiguous(), k=5, start=0),
        )

        # Column-sliced gathered (stride(0) > width).
        g_full = torch.randn((4, 64), dtype=torch.float32, device="cuda")
        g_slice = g_full[:, 8:32]  # TP=3, K=4
        ids_s, vals_s = merge_candidates(g_slice, k=4, multiplier=1.0, softcap=None)
        ids_c, vals_c = merge_candidates(
            g_slice.contiguous(), k=4, multiplier=1.0, softcap=None
        )
        self.assertTrue(torch.equal(ids_s, ids_c))
        self.assertTrue(torch.equal(vals_s, vals_c))

        # Expanded gathered (stride(0) == 0).
        g_exp = g_slice[:1].expand(7, 24)
        ids_e, vals_e = merge_candidates(g_exp, k=4, multiplier=1.0, softcap=None)
        ids_ec, vals_ec = merge_candidates(
            g_exp.contiguous(), k=4, multiplier=1.0, softcap=None
        )
        self.assertTrue(torch.equal(ids_e, ids_ec))
        self.assertTrue(torch.equal(vals_e, vals_ec))

        # Transposed gathered (stride(1) != 1).
        g_trans = torch.randn((24, 4), dtype=torch.float32, device="cuda").T
        ids_t, vals_t = merge_candidates(g_trans, k=4, multiplier=1.0, softcap=None)
        ids_tc, vals_tc = merge_candidates(
            g_trans.contiguous(), k=4, multiplier=1.0, softcap=None
        )
        self.assertTrue(torch.equal(ids_t, ids_tc))
        self.assertTrue(torch.equal(vals_t, vals_tc))

    def test_multipass_reduction_and_large_grid_y(self):
        # Multi-pass candidate reduction (n_cand = 586 * 16 = 9376 > 4096).
        big = torch.full(
            (2, 600_000), float("-inf"), dtype=torch.float32, device="cuda"
        )
        big[0, 123] = 5.0
        big[0, 599_999] = 9.0
        big[1, 300_000] = 7.0
        packed = topk_packed(big, k=16, start=10)
        self.assertEqual(packed[0, 16:18].long().tolist(), [600_009, 133])
        self.assertEqual(len(set(packed[0, 16:].long().tolist())), 16)
        self.assertEqual(packed[1, 16].long().item(), 300_010)
        self.assertEqual(len(set(packed[1, 16:].long().tolist())), 16)

        # Exceeds CUDA gridDim.y limit of 65535 (n_chunks = 65536).
        huge = torch.full((1, 65536 * 1024), -1.0, dtype=torch.float32, device="cuda")
        huge[0, 0] = 5.0
        huge[0, 65536 * 1024 - 1] = 10.0
        packed_huge = topk_packed(huge, k=4, start=0)
        self.assertEqual(packed_huge[0, 0].item(), 10.0)
        self.assertEqual(packed_huge[0, 1].item(), 5.0)
        del huge

    def test_empty_zero_k_and_validation(self):
        self.assertEqual(
            topk_packed(torch.empty((0, 16), device="cuda"), k=4, start=0).shape,
            (0, 8),
        )
        self.assertEqual(
            topk_packed(torch.empty((3, 16), device="cuda"), k=0, start=0).shape,
            (3, 0),
        )
        m_ids, m_vals = merge_candidates(
            torch.empty((0, 8), device="cuda"), k=4, multiplier=1.0, softcap=None
        )
        self.assertEqual(m_ids.shape, (0, 4))
        self.assertEqual(m_vals.shape, (0, 4))
        m_ids0, m_vals0 = merge_candidates(
            torch.empty((3, 0), device="cuda"), k=0, multiplier=1.0, softcap=None
        )
        self.assertEqual(m_ids0.shape, (3, 0))
        self.assertEqual(m_vals0.shape, (3, 0))

        with self.assertRaises(ValueError):
            topk_packed(torch.empty((2, 3), device="cuda"), k=4, start=0)
        with self.assertRaises(ValueError):
            topk_packed(torch.empty((2, 3), device="cuda"), k=-1, start=0)
        with self.assertRaises(ValueError):
            merge_candidates(
                torch.empty((2, 7), device="cuda"), k=4, multiplier=1.0, softcap=None
            )
        with self.assertRaises(ValueError):
            merge_candidates(
                torch.empty((2, 8), device="cuda"), k=-1, multiplier=1.0, softcap=None
            )
        with self.assertRaises(ValueError):
            merge_candidates(
                torch.empty((2, 8), device="cuda"), k=0, multiplier=1.0, softcap=None
            )


if __name__ == "__main__":
    unittest.main()
