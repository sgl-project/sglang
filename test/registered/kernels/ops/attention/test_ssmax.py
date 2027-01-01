"""Correctness tests for Triton SSMax scaling kernels (Mistral Large 4)."""

import unittest

import torch

from sglang.kernels.ops.attention.ssmax import ssmax_scale_q
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.utils import assert_max_ulp
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEV = "cuda"
MAX_POS = 262144


def _positions(n: int) -> torch.Tensor:
    pos = torch.randint(0, MAX_POS, (n,), device=DEV, dtype=torch.int64)
    if n > 0:
        pos[0] = 0
    return pos


def _ssmax_params(heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.empty(heads, device=DEV, dtype=torch.float32).uniform_(0.02, 0.12)
    b = torch.empty(heads, device=DEV, dtype=torch.float32).uniform_(0.6, 1.0)
    return s, b


class TestSSMax(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(42)

    def test_ssmax_scale_q_matches_reference(self):
        heads = 16
        # 192 = RoPE layer qk_head_dim (128 + 64); 128 = NoPE layer qk_nope_head_dim.
        for head_dim in (192, 128):
            for tokens in (0, 1, 7, 3001, 8192):
                for inplace in (True, False):
                    positions = _positions(tokens)
                    s, b = _ssmax_params(heads)
                    q = (
                        torch.randn(
                            tokens, heads, head_dim, device=DEV, dtype=torch.bfloat16
                        )
                        * 2
                    )
                    factor = (
                        torch.log1p(positions.to(torch.float32)).unsqueeze(-1) * s + b
                    )
                    ref = q * factor.unsqueeze(-1).to(q.dtype)

                    log1p_pos = torch.log1p(positions.to(torch.float32))
                    q_in = q.clone()
                    out = ssmax_scale_q(q_in, log1p_pos, s, b, inplace=inplace)
                    if tokens > 0:
                        self.assertEqual(out.data_ptr() == q_in.data_ptr(), inplace)
                    # Triton may contract lp * s + b to an FMA; a 1-ULP shift in the
                    # bf16-rounded factor can shift q * factor by up to 2 bf16 ULP.
                    assert_max_ulp(out, ref, max_ulp=2)
                    if not inplace:
                        self.assertTrue(torch.equal(q_in, q))

    def test_ssmax_scale_q_strided_view(self):
        tokens, heads, head_dim, extra = 17, 16, 192, 576
        buf = torch.randn(
            tokens, heads * head_dim + extra, device=DEV, dtype=torch.bfloat16
        )
        tail_before = buf[:, heads * head_dim :].clone()
        q = buf[:, : heads * head_dim].view(tokens, heads, head_dim)
        positions = _positions(tokens)
        s, b = _ssmax_params(heads)
        factor = torch.log1p(positions.to(torch.float32)).unsqueeze(-1) * s + b
        ref = q * factor.unsqueeze(-1).to(q.dtype)

        out = ssmax_scale_q(
            q, torch.log1p(positions.to(torch.float32)), s, b, inplace=True
        )
        self.assertEqual(out.data_ptr(), q.data_ptr())
        assert_max_ulp(out, ref, max_ulp=2)
        self.assertTrue(torch.equal(buf[:, heads * head_dim :], tail_before))


if __name__ == "__main__":
    unittest.main()
