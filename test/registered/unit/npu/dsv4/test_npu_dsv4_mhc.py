"""CPU unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post_torch, pre_with_stats
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestNpuDsv4Mhc(CustomTestCase):
    def test_dsv4_mhc_post_torch(self):
        gen = torch.Generator().manual_seed(0)
        batch, streams, hidden = 3, 4, 8
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.randn(batch, hidden, generator=gen).to(dtype)
                residual = torch.randn(batch, streams, hidden, generator=gen).to(dtype)
                post_mix = torch.randn(batch, streams, generator=gen).to(dtype)
                comb = torch.randn(batch, streams, streams, generator=gen).to(dtype)

                out = post_torch(x, residual, post_mix, comb)
                expected = (
                    torch.bmm(comb.float().transpose(1, 2), residual.float())
                    + post_mix.float().unsqueeze(-1) * x.float().unsqueeze(1)
                ).to(dtype)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(tuple(out.shape), (batch, streams, hidden))
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_mega_mhc_requires_a_compatible_npu_provider(self):
        """The Ascend kernel rejects nonempty calls on 28-core cards."""
        from sglang.srt.hardware_backend.npu import utils as npu_utils
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cfg = SimpleNamespace(cp_prefill=False, mult=4, hidden=5120)
        supported = SimpleNamespace(get_num_sms=lambda: 32, mega_mhc=lambda: None)
        cases = (
            (None, True, False),
            (SimpleNamespace(get_num_sms=lambda: 32), True, False),
            (
                SimpleNamespace(get_num_sms=lambda: 28, mega_mhc=lambda: None),
                True,
                False,
            ),
            (supported, False, False),
            (supported, True, True),
        )
        for provider, arch35, expected in cases:
            with (
                self.subTest(provider=provider, arch35=arch35),
                patch.dict(sys.modules, {"deep_gemm": provider}),
                patch.object(mhc, "_is_npu", True),
                patch.object(
                    mhc, "is_batch_invariant_mode_enabled", return_value=False
                ),
                patch.object(npu_utils, "is_npu_arch35", return_value=arch35),
            ):
                self.assertEqual(mhc._can_use_mega_mhc(cfg), expected)

    def test_pre_uses_kernel_default_with_shifted_mix(self):
        """Pinning a backend by CANN version bypassed the fused pre-mix on 9.3."""
        hc = SimpleNamespace(
            cfg=SimpleNamespace(mult=4, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6),
            fn=torch.zeros(24, 32),
            scale=torch.ones(3),
            base=torch.zeros(24),
        )
        x = torch.arange(64, dtype=torch.bfloat16).reshape(2, 4, 8)
        pre = torch.full((2, 4), 0.25)
        post = torch.ones(2, 4)
        comb = torch.eye(4).expand(2, -1, -1)

        def kernel(rows, *args, pre_mix, return_pre, impl="auto"):
            self.assertEqual(impl, "auto")
            self.assertTrue(return_pre)
            mixed = (rows.float() * pre_mix.unsqueeze(-1)).sum(1).to(rows.dtype)
            return mixed, post, comb, pre

        modules = {
            "sgl_kernel_npu.operators.hyper_conn": SimpleNamespace(
                mhc_pre_dpskv4=kernel
            ),
            "sgl_kernel_npu.operators.utils.cann": SimpleNamespace(
                detect_cann_version=lambda: "9.3.0"
            ),
        }
        with patch.dict(sys.modules, modules):
            first, stats = pre_with_stats(hc, x, None)
            second, _ = pre_with_stats(hc, x, stats[0])
        torch.testing.assert_close(first, x[:, 0])
        torch.testing.assert_close(second, x.mean(dim=1))
        self.assertIs(stats[1], post)
        self.assertIs(stats[2], comb)


if __name__ == "__main__":
    unittest.main()
