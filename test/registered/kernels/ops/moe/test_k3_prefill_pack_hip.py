"""The packed MXFP8 + top-k gather row must unpack to exactly what the per-field gathers give,
whole or in the two rank-major chunks of the pipelined row-sharded front."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the Kimi-K3 gfx950 row-sharded MoE front is the only caller.
register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

# Kimi-K3.1 TP8: the experts' MXFP8 input (3584 bytes, one e8m0 per 32), top-16
H_LAT, H_SCALE, TOP_K, TP = 3584, 112, 16, 8


def _rank_inputs(g, rows, ids_dtype, weights_dtype):
    u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
    a = torch.randint(0, 256, (rows, H_LAT), **u8)
    a_scale = torch.randint(0, 256, (rows, H_SCALE), **u8)
    ids = torch.randint(0, 896, (rows, TOP_K), device="cuda", generator=g)
    weights = torch.rand(rows, TOP_K, device="cuda", generator=g)
    # NaN-pattern and negative-zero bits must survive the trip too
    weights[0, 0], weights[0, 1] = float("nan"), -0.0
    return a, a_scale, ids.to(ids_dtype), weights.to(weights_dtype)


def _reference(per_rank, num_tokens):
    """The per-field values every rank holds after the gather, as the front reads them."""
    a, a_scale, ids, weights = (torch.cat(f)[:num_tokens] for f in zip(*per_rank))
    return (a, a_scale), ids.to(torch.int32), weights.to(torch.float32)


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU for Triton")
class TestK3PrefillPack(CustomTestCase):
    def test_gather_of_packed_rows_unpacks_bitwise(self):
        from sglang.kernels.ops.moe.k3_prefill_pack_hip import (
            pack_mxfp8_topk,
            unpack_mxfp8_topk,
        )

        g = torch.Generator(device="cuda").manual_seed(0)
        # 4096 rows a rank (a 32K-token TP8 batch); 37 tokens leave padding rows
        cases = [
            (4096 * TP, torch.int32, torch.float32),
            (37, torch.int64, torch.bfloat16),
        ]
        for num_tokens, ids_dtype, weights_dtype in cases:
            with self.subTest(num_tokens=num_tokens, ids=ids_dtype, w=weights_dtype):
                rows = -(-num_tokens // TP)
                per_rank = [
                    _rank_inputs(g, rows, ids_dtype, weights_dtype) for _ in range(TP)
                ]
                packed = [pack_mxfp8_topk(*fields) for fields in per_rank]
                self.assertEqual(packed[0].shape[1] % 16, 0)
                # the all-gather of every rank's packed rows
                packed_all = torch.cat(packed)
                (a, a_scale), ids, weights = unpack_mxfp8_topk(
                    packed_all, num_tokens, H_LAT, H_SCALE, TOP_K
                )
                (ref_a, ref_scale), ref_ids, ref_weights = _reference(
                    per_rank, num_tokens
                )
                self.assertTrue(torch.equal(a, ref_a))
                self.assertTrue(torch.equal(a_scale, ref_scale))
                self.assertTrue(torch.equal(ids, ref_ids))
                self.assertEqual(weights.dtype, torch.float32)
                self.assertTrue(
                    torch.equal(
                        weights.view(torch.int32), ref_weights.view(torch.int32)
                    )
                )
                for t in (a, a_scale, ids, weights):
                    self.assertTrue(t.is_contiguous())

    def test_rank_halves_unpack_bitwise(self):
        """Chunk A holds the first rows // 2 rows of every rank, chunk B the rest, rank-major;
        rows past the last token unpack as zeros (weight 0 adds nothing to the latent)."""
        from sglang.kernels.ops.moe.k3_prefill_pack_hip import (
            pack_mxfp8_topk,
            unpack_mxfp8_topk_rank_halves,
        )

        g = torch.Generator(device="cuda").manual_seed(1)
        for num_tokens in (3072 * TP, 3073 * TP - 5):
            with self.subTest(num_tokens=num_tokens):
                rows = -(-num_tokens // TP)
                per_rank = [
                    _rank_inputs(g, rows, torch.int32, torch.float32) for _ in range(TP)
                ]
                packed_all = torch.cat([pack_mxfp8_topk(*f) for f in per_rank])
                chunk_a, chunk_b, rows_a, rows_b = unpack_mxfp8_topk_rank_halves(
                    packed_all, num_tokens, TP, rows, H_LAT, H_SCALE, TOP_K
                )
                self.assertEqual((rows_a, rows_b), (rows // 2, rows - rows // 2))
                (a, a_scale), ids, weights = _reference(per_rank, TP * rows)
                valid = torch.arange(TP * rows, device="cuda") < num_tokens
                fields = [
                    f * valid.view(-1, 1).to(f.dtype)
                    for f in (a, a_scale, ids, weights)
                ]
                for chunk, (lo, hi) in (
                    (chunk_a, (0, rows_a)),
                    (chunk_b, (rows_a, rows)),
                ):
                    (c_a, c_scale), c_ids, c_weights = chunk
                    for got, ref in zip((c_a, c_scale, c_ids, c_weights), fields):
                        ref = ref.view(TP, rows, -1)[:, lo:hi].reshape(-1, ref.shape[1])
                        self.assertTrue(
                            torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
                        )

    @unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
    def test_a8w4_rows_do_not_depend_on_the_chunk(self):
        """The routed experts of a token must give the same bits whether its row runs in
        the whole batch or in one of the two chunks (another block_m and row padding)."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe

        E, K, I, N = 896, H_LAT, 384, 3584
        g = torch.Generator(device="cuda").manual_seed(2)
        u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
        w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
        w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
        w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
        w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)
        num_tokens = 1536 * TP
        x = torch.randn(num_tokens, K, device="cuda", generator=g).to(torch.bfloat16)
        wt, ids = torch.rand(num_tokens, E, device="cuda", generator=g).topk(TOP_K, 1)
        ids, wt = ids.to(torch.int32), (wt / wt.sum(1, keepdim=True)).contiguous()
        run = lambda rows: k3_a8w4_moe(
            x[rows], ids[rows], wt[rows], w13, w13s, w2, w2s, beta=4.0, linear_beta=25.0
        )
        whole = run(slice(None))
        rows = num_tokens // TP
        rank_rows = torch.arange(num_tokens, device="cuda").view(TP, rows)
        for half in (rank_rows[:, : rows // 2], rank_rows[:, rows // 2 :]):
            half = half.flatten()
            self.assertTrue(torch.equal(run(half), whole[half]))


if __name__ == "__main__":
    unittest.main()
