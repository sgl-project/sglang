import unittest

import torch

from sglang.kernels.ops.attention.dsv4.triton_sparse_decode.triton_mla_kernels_decode_fused import (
    fused_gather_attn_decode_dsv4,
    fused_gather_attn_decode_dsv4_dual_scope,
    fused_gather_attn_decode_dsv4_dual_scope_low_overhead,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _decode(fn, q, kv, indices, lengths=None):
    if fn is fused_gather_attn_decode_dsv4:
        return fn(q, kv, indices, 16, 0.1, lengths)
    return fn(q, kv, indices, 16, kv[:0], indices, 16, 0.1, lengths, None)


class TestSparseDecode(CustomTestCase):
    def test_invalid_slots(self):
        """Only slot zero contributes, even across splits and empty extra scopes."""
        q = torch.zeros(2, 16, 512, device="cuda", dtype=torch.bfloat16)
        # A backing page past the logical cache keeps a broken gather in storage.
        kv = torch.zeros(2, 16 * 584, device="cuda", dtype=torch.uint8)
        kv[:, 16 * 576 :] = 127
        kv[0, :448] = 56  # e4m3fn 1.0
        for fn, k in (
            (fused_gather_attn_decode_dsv4, 32),
            (fused_gather_attn_decode_dsv4, 8192),
            (fused_gather_attn_decode_dsv4_dual_scope, 32),
            (fused_gather_attn_decode_dsv4_dual_scope_low_overhead, 512),
        ):
            with self.subTest(fn=fn.__name__, k=k):
                idx = torch.full((2, k), -1, device="cuda", dtype=torch.int32)
                idx[:, 0] = -2
                idx[:, -1] = 16
                idx[0, 1] = 0
                out, lse = _decode(fn, q, kv[:1], idx)
                expected = torch.zeros_like(q)
                expected[0, :, :448] = 1
                self.assertTrue(torch.equal(out, expected))
                self.assertTrue((lse[0] == 0).all())
                self.assertTrue(lse[1].isposinf().all())

    def test_empty(self):
        for fn in (
            fused_gather_attn_decode_dsv4,
            fused_gather_attn_decode_dsv4_dual_scope,
            fused_gather_attn_decode_dsv4_dual_scope_low_overhead,
        ):
            for n, k in ((0, 32), (2, 0)):
                q = torch.empty(n, 16, 512, device="cuda", dtype=torch.bfloat16)
                kv = torch.empty(1, 16 * 584, device="cuda", dtype=torch.uint8)
                idx = torch.empty(n, k, device="cuda", dtype=torch.int32)
                out, lse = _decode(fn, q, kv, idx)
                self.assertEqual(out.shape, q.shape)
                self.assertEqual(lse.shape, q.shape[:2])
                self.assertFalse(out.any())
                self.assertTrue(lse.isposinf().all())

    def test_large_grid(self):
        """Token count can exceed the CUDA grid Y limit."""
        n = 65536
        q = torch.zeros(n, 1, 512, device="cuda", dtype=torch.bfloat16)
        kv = torch.zeros(1, 16 * 584, device="cuda", dtype=torch.uint8)
        kv[:, 16 * 576 :] = 127
        kv[0, :448] = 56  # e4m3fn 1.0
        idx = torch.zeros(n, 1, device="cuda", dtype=torch.int32)
        lengths = torch.ones(n, device="cuda", dtype=torch.int32)
        out, lse = fused_gather_attn_decode_dsv4(q, kv, idx, 16, 0.1, lengths)
        self.assertTrue((out[..., :448] == 1).all())
        self.assertFalse(out[..., 448:].any())
        self.assertFalse(lse.any())


if __name__ == "__main__":
    unittest.main()
