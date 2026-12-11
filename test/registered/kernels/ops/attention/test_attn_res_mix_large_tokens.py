"""The attention-residual score/combine kernels index the [T, 8, 7168] bank with
pid_t * stride_bm, which overflows int32 at 37,451 rows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attn_residual import _mix_fused
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_H, _NB, _NVB = 7168, 8, 7
_T = 2**31 // (_NB * _H) + 2  # 37,451: the first row count whose offset overflows


class TestAttnResMixLargeTokens(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def test_rows_past_int32_offset(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        prefix = torch.randn(_T, _H, generator=g, device="cuda").bfloat16()
        bank = torch.randn(_T, _NB, _H, generator=g, device="cuda").bfloat16()
        proj = SimpleNamespace(weight=torch.randn(1, _H, device="cuda") * _H**-0.5)
        norm = SimpleNamespace(
            weight=1 + 0.1 * torch.randn(_H, device="cuda"), variance_epsilon=1e-6
        )

        out = _mix_fused(prefix, bank, _NVB, proj, norm)
        torch.cuda.synchronize()

        # Rows are independent, so the tail must match a run on the tail alone,
        # whose offsets fit in int32.
        n = 4096
        tail = _mix_fused(prefix[-n:], bank[-n:], _NVB, proj, norm)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out[-n:], tail))

    def test_non_multiple_of_block_h(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        t, nb, nvb, eps = 16, 8, 3, 1e-6
        for h in (1, 17, 512, 1023, 1024, 1025, 1536):
            with self.subTest(h=h):
                prefix = torch.randn(t, h, generator=g, device="cuda").bfloat16()
                bank = torch.randn(t, nb, h, generator=g, device="cuda").bfloat16()
                proj = SimpleNamespace(
                    weight=torch.randn(1, h, generator=g, device="cuda") * h**-0.5
                )
                norm = SimpleNamespace(
                    weight=1 + 0.1 * torch.randn(h, generator=g, device="cuda"),
                    variance_epsilon=eps,
                )

                out = _mix_fused(prefix, bank, nvb, proj, norm)

                rows = torch.cat(
                    [bank[:, :nvb].float(), prefix.unsqueeze(1).float()], dim=1
                )
                rms = torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
                cw = norm.weight.float() * proj.weight.float()
                scores = (rows * rms * cw).sum(-1)
                ref = (torch.softmax(scores, dim=-1).unsqueeze(-1) * rows).sum(1)

                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
