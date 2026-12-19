"""The packed MXFP8 + top-k gather row must unpack to exactly what the per-field gathers give."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the Kimi-K3 gfx950 row-sharded MoE front is the only caller.
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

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


if __name__ == "__main__":
    unittest.main()
