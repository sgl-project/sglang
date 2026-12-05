import unittest

import torch

from sglang.srt.layers.attn_residual import (
    _supports_attn_res_sm90,
    _supports_attn_res_tma,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestAttnResSM90(unittest.TestCase):
    def test_capability_dispatch(self):
        self.assertTrue(_supports_attn_res_sm90((9, 0)))
        self.assertFalse(_supports_attn_res_tma((9, 0)))
        self.assertFalse(_supports_attn_res_sm90((10, 0)))
        self.assertTrue(_supports_attn_res_tma((10, 0)))
        self.assertFalse(_supports_attn_res_sm90((8, 0)))
        self.assertFalse(_supports_attn_res_tma((12, 0)))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
        "Requires Hopper SM90 CUDA GPU",
    )
    def test_attn_res_fused_sm90_matches_reference(self):
        from sglang.kernels.ops.attention.attn_res import attn_res_fused_sm90

        device = torch.device("cuda")
        H = 7168
        eps = 1e-6
        torch.manual_seed(0)

        for T in (1, 17, 64, 300):
            for nvb in (1, 2, 5, 8):
                for has_add in (False, True):
                    for write_prefix in (False, True):
                        nb = nvb + 1
                        prefix_a = torch.randn(
                            T, H, dtype=torch.bfloat16, device=device
                        )
                        prefix_b = (
                            torch.randn(T, H, dtype=torch.bfloat16, device=device)
                            if has_add
                            else None
                        )
                        bank_ref = torch.randn(
                            T, nb, H, dtype=torch.bfloat16, device=device
                        )
                        bank_got = bank_ref.clone()
                        cw = torch.randn(H, dtype=torch.float32, device=device)
                        ow = torch.randn(H, dtype=torch.bfloat16, device=device)

                        prefix_ref = prefix_a + prefix_b if has_add else prefix_a
                        rows = torch.cat(
                            [bank_ref[:, :nvb, :], prefix_ref.unsqueeze(1)], dim=1
                        ).float()
                        rrms = torch.rsqrt(rows.pow(2).mean(dim=-1, keepdim=True) + eps)
                        scores = (rows * rrms * cw).sum(dim=-1)
                        probs = torch.softmax(scores, dim=-1)
                        mixed = (probs.unsqueeze(-1) * rows).sum(dim=1)
                        rrms_out = torch.rsqrt(
                            mixed.pow(2).mean(dim=-1, keepdim=True) + eps
                        )
                        out_ref = (mixed * rrms_out * ow.float()).to(torch.bfloat16)

                        out_got = torch.empty_like(prefix_a)
                        prefix_out = torch.empty_like(prefix_a) if has_add else None
                        attn_res_fused_sm90(
                            prefix_a,
                            bank_got,
                            cw,
                            ow,
                            out_got,
                            nvb,
                            eps,
                            addend=prefix_b,
                            prefix_out=prefix_out,
                            write_prefix=write_prefix,
                        )

                        torch.testing.assert_close(
                            out_got, out_ref, rtol=2e-2, atol=2e-2
                        )
                        if has_add:
                            torch.testing.assert_close(
                                prefix_out, prefix_ref, rtol=0, atol=0
                            )
                        if write_prefix:
                            torch.testing.assert_close(
                                bank_got[:, nvb, :], prefix_ref, rtol=0, atol=0
                            )


if __name__ == "__main__":
    unittest.main()
