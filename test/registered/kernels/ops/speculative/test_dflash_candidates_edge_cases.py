import unittest

import torch
from sglang.kernels.ops.speculative.dflash_candidates import (
    merge_candidates,
    topk_packed,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _ref_topk_lowest_id(logits: torch.Tensor, k: int, start: int):
    n, v = logits.shape
    vals_out = torch.empty((n, k), dtype=torch.float32, device=logits.device)
    ids_out = torch.empty((n, k), dtype=torch.int64, device=logits.device)
    cpu = logits.float().cpu()
    for r in range(n):
        row = cpu[r].tolist()
        order = sorted(range(v), key=lambda idx: (-row[idx], idx))[:k]
        for j, idx in enumerate(order):
            vals_out[r, j] = row[idx]
            ids_out[r, j] = idx + start
    return vals_out, ids_out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDFlashCandidatesEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def test_neg_inf_rows_emit_distinct_candidate_ids(self):
        # Grammar-masked rows with < k finite values and a 1-column trailing chunk.
        logits = torch.full(
            (4, 1025), float("-inf"), dtype=torch.float32, device=self.device
        )
        logits[:, 5] = 3.5
        logits[:, 1024] = 2.0
        k = 8
        packed = topk_packed(logits, k=k, start=100)
        ref_vals, ref_ids = _ref_topk_lowest_id(logits, k=k, start=100)
        torch.testing.assert_close(packed[:, :k], ref_vals)
        self.assertTrue(torch.equal(packed[:, k:].to(torch.int64), ref_ids))

        # Merge across TP=4 when most candidates are -inf.
        parts = [
            topk_packed(logits, k=4, start=0),
            topk_packed(torch.full_like(logits, float("-inf")), k=4, start=1025),
            topk_packed(torch.full_like(logits, float("-inf")), k=4, start=2050),
            topk_packed(torch.full_like(logits, float("-inf")), k=4, start=3075),
        ]
        gathered = torch.cat(parts, dim=-1)
        ids, _ = merge_candidates(gathered, k=4, multiplier=1.0, softcap=None)
        for row in ids.tolist():
            self.assertEqual(len(set(row)), 4)

    def test_non_power_of_two_tp_merge(self):
        torch.manual_seed(0)
        n, shard_v, k = 16, 128, 8
        for tp in (1, 3, 6):
            shards = [
                torch.randn((n, shard_v), dtype=torch.bfloat16, device=self.device)
                for _ in range(tp)
            ]
            gathered = torch.cat(
                [topk_packed(s, k=k, start=r * shard_v) for r, s in enumerate(shards)],
                dim=-1,
            )
            ids, vals = merge_candidates(gathered, k=k, multiplier=0.5, softcap=30.0)
            full_logits = torch.cat(shards, dim=-1)
            ref_vals, ref_ids = _ref_topk_lowest_id(full_logits, k=k, start=0)
            ref_vals = torch.tanh(ref_vals * 0.5 / 30.0) * 30.0
            self.assertTrue(torch.equal(ids, ref_ids))
            torch.testing.assert_close(vals, ref_vals, atol=1e-5, rtol=1e-5)

    def test_strided_and_expanded_views(self):
        torch.manual_seed(1)
        n, tp, k = 8, 4, 8
        parts = [
            topk_packed(
                torch.randn((n, 64), dtype=torch.float32, device=self.device),
                k=k,
                start=r * 64,
            )
            for r in range(tp)
        ]
        gathered_contig = torch.cat(parts, dim=-1)
        big = torch.full(
            (n, gathered_contig.shape[1] * 2),
            999.0,
            dtype=torch.float32,
            device=self.device,
        )
        big[:, : gathered_contig.shape[1]] = gathered_contig
        gathered_strided = big[:, : gathered_contig.shape[1]]

        ref_ids, ref_vals = merge_candidates(
            gathered_contig, k=k, multiplier=1.0, softcap=None
        )
        got_ids, got_vals = merge_candidates(
            gathered_strided, k=k, multiplier=1.0, softcap=None
        )
        self.assertTrue(torch.equal(got_ids, ref_ids))
        self.assertTrue(torch.equal(got_vals, ref_vals))

        # Broadcast/expanded gathered view (stride(0) == 0).
        g_exp = gathered_contig[:1].expand(n, gathered_contig.shape[1])
        exp_ids, exp_vals = merge_candidates(g_exp, k=k, multiplier=1.0, softcap=None)
        self.assertTrue(torch.equal(exp_ids, ref_ids[:1].expand(n, k)))
        self.assertTrue(torch.equal(exp_vals, ref_vals[:1].expand(n, k)))

        # Transposed logits (stride(1) != 1).
        logits_t = torch.randn((64, 8), dtype=torch.float32, device=self.device).T
        self.assertTrue(
            torch.equal(
                topk_packed(logits_t, k=4, start=0),
                topk_packed(logits_t.contiguous(), k=4, start=0),
            )
        )

    def test_grid_dim_y_above_65535_and_int64_offsets(self):
        n_cols = 65536 * 1024
        logits = torch.zeros((1, n_cols), dtype=torch.bfloat16, device=self.device)
        logits[0, n_cols - 1] = 10.0
        logits[0, 12345] = 5.0
        packed = topk_packed(logits, k=2, start=0)
        self.assertEqual(packed[0, 0].item(), 10.0)
        self.assertEqual(packed[0, 1].item(), 5.0)
        self.assertEqual(int(packed[0, 3].item()), 12345)
        del logits
        torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if free_bytes < 16 * (1024**3):
            self.skipTest("Requires >= 16 GiB free GPU memory for >2^31 merge test")
        n, tp, k = 33_554_433, 4, 8
        gathered = torch.zeros((n, tp * 2 * k), dtype=torch.float32, device=self.device)
        gathered[-1, 0] = 7.0
        gathered[-1, k] = 42.0
        ids, vals = merge_candidates(gathered, k=k, multiplier=1.0, softcap=None)
        self.assertEqual(int(ids[-1, 0].item()), 42)
        self.assertAlmostEqual(vals[-1, 0].item(), 7.0, places=5)

    def test_empty_and_validation(self):
        empty_logits = torch.empty((0, 64), dtype=torch.bfloat16, device=self.device)
        self.assertEqual(topk_packed(empty_logits, k=4, start=0).shape, (0, 8))
        self.assertEqual(topk_packed(empty_logits, k=0, start=0).shape, (0, 0))
        ids, vals = merge_candidates(
            torch.empty((0, 32), dtype=torch.float32, device=self.device),
            k=4,
            multiplier=1.0,
            softcap=None,
        )
        self.assertEqual(ids.shape, (0, 4))
        self.assertEqual(vals.shape, (0, 4))
        with self.assertRaises(ValueError):
            merge_candidates(
                torch.zeros((2, 17), dtype=torch.float32, device=self.device),
                k=4,
                multiplier=1.0,
                softcap=None,
            )


if __name__ == "__main__":
    unittest.main()
