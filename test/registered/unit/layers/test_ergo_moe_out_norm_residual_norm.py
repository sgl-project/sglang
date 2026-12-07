"""ergo_moe_out_norm_residual_norm equals the launches it replaces, bit for bit:
fused_rmsnorm(shared, w, eps, residual=routed), its cast to the compute dtype, then
ergo_norm_residual_norm, with shared / routed in the compute dtype or in fp32."""

import unittest

import torch

from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm

HIDDEN = 8192
EPS = 1e-6
ROWS = (1, 7, 14, 28, 35, 56, 112, 238)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestErgoMoeOutNormResidualNorm(unittest.TestCase):
    def _case(self, rows: int, parts_dtype: torch.dtype) -> None:
        g = torch.Generator(device="cuda").manual_seed(rows)
        rand = lambda *shape: torch.randn(*shape, device="cuda", generator=g)
        shared = rand(rows, HIDDEN).to(parts_dtype)
        routed = rand(rows, HIDDEN).to(parts_dtype)
        residual = rand(rows, HIDDEN) * 4
        shared_w, branch_w, next_w = (1 + 0.1 * rand(HIDDEN) for _ in range(3))
        branch_c, residual_c = 0.5 + 0.1 * rand(HIDDEN), 1 + 0.1 * rand(HIDDEN)

        ffn_output = fused_rmsnorm(shared, shared_w, EPS, residual=routed).to(torch.bfloat16)
        want_residual, want_next = ergo_norm_residual_norm(
            ffn_output,
            residual,
            branch_norm_weight=branch_w,
            branch_coefficient=branch_c,
            residual_coefficient=residual_c,
            next_norm_weight=next_w,
            eps=EPS,
        )
        got_residual, got_next = ergo_moe_out_norm_residual_norm(
            shared,
            routed,
            residual,
            shared_norm_weight=shared_w,
            branch_norm_weight=branch_w,
            branch_coefficient=branch_c,
            residual_coefficient=residual_c,
            next_norm_weight=next_w,
            eps=EPS,
            compute_dtype=torch.bfloat16,
        )
        self.assertEqual(got_next.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(got_residual, want_residual))
        self.assertTrue(torch.equal(got_next, want_next))

    def test_bf16_parts(self) -> None:
        for rows in ROWS:
            self._case(rows, torch.bfloat16)

    def test_fp32_parts(self) -> None:
        for rows in ROWS:
            self._case(rows, torch.float32)


if __name__ == "__main__":
    unittest.main()
