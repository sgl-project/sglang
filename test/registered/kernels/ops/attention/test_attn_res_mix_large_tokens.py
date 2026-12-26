"""The attention-residual score/combine kernels index the [T, 8, 7168] bank with
pid_t * stride_bm, which overflows int32 at 37,451 rows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attn_residual import _aggregate_online_fused, _mix_fused
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_H, _NB, _NVB = 7168, 8, 7
_T = 2**31 // (_NB * _H) + 2  # 37,451: the first row count whose offset overflows


def _attn_res_ref(prefix, bank_rows, cw, out_w, score_eps, out_eps):
    rows = torch.cat([bank_rows.float(), prefix.unsqueeze(1).float()], dim=1)
    rms = torch.rsqrt(rows.square().mean(-1) + score_eps)
    scores = (rows * cw.float()).sum(-1) * rms
    mixed = (torch.softmax(scores, dim=-1).unsqueeze(-1) * rows).sum(1)
    return (
        mixed
        * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + out_eps)
        * out_w.float()
    )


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

    def test_online_fused_correctness_and_write(self):
        g = torch.Generator(device="cuda").manual_seed(42)
        T = 64
        for nvb in [1, 4, 7]:
            for has_addend in [False, True]:
                for write_bank_row in [False, True]:
                    with self.subTest(
                        nvb=nvb, has_addend=has_addend, write_bank_row=write_bank_row
                    ):
                        pa = torch.randn(T, _H, generator=g, device="cuda").bfloat16()
                        pb = (
                            torch.randn(T, _H, generator=g, device="cuda").bfloat16()
                            if has_addend
                            else None
                        )
                        bank = torch.randn(
                            T, _NB, _H, generator=g, device="cuda"
                        ).bfloat16()
                        proj = SimpleNamespace(
                            weight=torch.randn(1, _H, generator=g, device="cuda")
                            * _H**-0.5
                        )
                        score_norm = SimpleNamespace(
                            weight=1 + 0.1 * torch.randn(_H, generator=g, device="cuda"),
                            variance_epsilon=1e-6,
                        )
                        out_norm = SimpleNamespace(
                            weight=(
                                1 + 0.1 * torch.randn(_H, generator=g, device="cuda")
                            ).bfloat16(),
                            variance_epsilon=1e-5,
                        )

                        expected_prefix = pa if pb is None else (pa + pb)
                        cw = (
                            score_norm.weight.float() * proj.weight.squeeze().float()
                        ).contiguous()
                        expected_out = _attn_res_ref(
                            expected_prefix,
                            bank[:, :nvb, :],
                            cw,
                            out_norm.weight,
                            score_norm.variance_epsilon,
                            out_norm.variance_epsilon,
                        )

                        out, prefix_out = _aggregate_online_fused(
                            pa,
                            pb,
                            bank,
                            nvb,
                            proj,
                            score_norm,
                            out_norm,
                            write_bank_row=write_bank_row,
                        )
                        torch.testing.assert_close(
                            out.float(), expected_out, rtol=2e-2, atol=4e-2
                        )
                        self.assertTrue(torch.equal(prefix_out, expected_prefix))
                        if write_bank_row:
                            self.assertTrue(
                                torch.equal(bank[:, nvb, :], expected_prefix)
                            )


if __name__ == "__main__":
    unittest.main()
