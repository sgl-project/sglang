# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.backends import (
    aiter as aiter_backend,
    aiter_mha_v4,
)


class TestRocmMhaV4Fp8Mode(unittest.TestCase):
    """Unit tests for opt-in SGLANG_ROCM_MHA_V4_FP8_MODE quantized attention."""

    def test_disabled_by_default_and_zero_cuda_footprint(self):
        q = torch.randn(1, 2048, 4, 128, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        with mock.patch.object(aiter_mha_v4, "_ROCM_MHA_V4_FP8_MODE", ""):
            self.assertFalse(aiter_mha_v4.is_mha_v4_optin_fp8_active())
            self.assertIsNone(
                aiter_mha_v4.try_mha_v4_optin_quant_forward(q, k, v, 0.088)
            )
        # Strictly off on non-gfx950 / CUDA even when mode is set
        with (
            mock.patch.object(aiter_mha_v4, "USE_AITER_GFX95", False),
            mock.patch.object(aiter_mha_v4, "_ROCM_MHA_V4_FP8_MODE", "mxfp8"),
        ):
            self.assertFalse(aiter_mha_v4.is_mha_v4_optin_fp8_active())
            self.assertIsNone(
                aiter_mha_v4.try_mha_v4_optin_quant_forward(q, k, v, 0.088)
            )

    def test_suspend_flag_short_seq_and_contiguous_guard(self):
        calls = {}

        def _fake_mha_v4(q, k, v, qf, kf, vf, **kwargs):
            calls["contiguous"] = (
                q.is_contiguous(),
                k.is_contiguous(),
                v.is_contiguous(),
            )
            calls["formats"] = (qf, kf, vf)
            calls["kwargs"] = kwargs
            return torch.zeros_like(q)

        fake_mod = SimpleNamespace(
            AttentionFormat=SimpleNamespace(
                BF16="BF16", INT8="INT8", MXFP6="MXFP6", FP8_E4M3="FP8_E4M3"
            ),
            AttentionScaleMode=SimpleNamespace(
                E8M0_PER_1X32="E8M0_PER_1X32", F32_PER_TENSOR="F32_PER_TENSOR"
            ),
            native_fp8_format=lambda: "FP8_E4M3",
            mha_v4=_fake_mha_v4,
        )
        q_short = torch.randn(1, 512, 4, 128, dtype=torch.bfloat16)
        q_long = torch.randn(1, 1024, 4, 128, dtype=torch.bfloat16)
        q_nc = q_long.transpose(1, 2).contiguous().transpose(1, 2)
        self.assertFalse(q_nc.is_contiguous())

        with (
            mock.patch.object(aiter_mha_v4, "USE_AITER_GFX95", True),
            mock.patch.object(aiter_mha_v4, "_MHA_V4", fake_mod),
            mock.patch.object(aiter_mha_v4, "_ROCM_MHA_V4_FP8_MODE", "mxfp8"),
            mock.patch.object(aiter_mha_v4, "_SUSPEND_OPTIN_FP8_ATTN", False),
        ):
            self.assertTrue(aiter_mha_v4.is_mha_v4_optin_fp8_active())
            # Tail split automatically suppressed while quantized mode is active
            self.assertIsNone(
                aiter_backend._tail_split_rows(37888, 7, 128, torch.device("cpu"))
            )
            # Short sequence stays in BF16 (returns None)
            self.assertIsNone(
                aiter_mha_v4.try_mha_v4_optin_quant_forward(
                    q_short, q_short, q_short, 0.088
                )
            )
            # Long non-contiguous input gets made contiguous and uses mxfp8 scale modes
            out = aiter_mha_v4.try_mha_v4_optin_quant_forward(
                q_nc, q_long, q_long, 0.088
            )
            self.assertIsNotNone(out)
            self.assertEqual(calls["contiguous"], (True, True, True))
            self.assertEqual(calls["kwargs"]["kv_splits"], "auto")
            self.assertEqual(calls["kwargs"]["q_scale_mode"], "E8M0_PER_1X32")
            self.assertEqual(calls["kwargs"]["k_scale_mode"], "E8M0_PER_1X32")
            self.assertEqual(calls["kwargs"]["v_scale_mode"], "F32_PER_TENSOR")

            # Suspend flag disables quantized attention (for SDMA _first_sight)
            with mock.patch.object(aiter_mha_v4, "_SUSPEND_OPTIN_FP8_ATTN", True):
                self.assertFalse(aiter_mha_v4.is_mha_v4_optin_fp8_active())
                self.assertIsNone(
                    aiter_mha_v4.try_mha_v4_optin_quant_forward(
                        q_long, q_long, q_long, 0.088
                    )
                )

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.version.hip is not None),
        reason="requires ROCm GPU",
    )
    def test_gfx950_mha_v4_mxfp8_and_fp8_accuracy(self):
        if aiter_mha_v4._MHA_V4 is None or not aiter_mha_v4.USE_AITER_GFX95:
            self.skipTest("MHA v4 on gfx950 not available")

        torch.manual_seed(0)
        q = torch.randn(1, 2048, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        scale = 128.0**-0.5
        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            scale=scale,
        ).transpose(1, 2)

        for mode in ("mxfp8", "fp8"):
            with (
                mock.patch.object(aiter_mha_v4, "_ROCM_MHA_V4_FP8_MODE", mode),
                mock.patch.object(aiter_mha_v4, "_SUSPEND_OPTIN_FP8_ATTN", False),
            ):
                out = aiter_mha_v4.try_mha_v4_optin_quant_forward(q, k, v, scale)
                self.assertIsNotNone(out)
                self.assertEqual(out.dtype, torch.bfloat16)
                cos = F.cosine_similarity(
                    out.float().flatten(), ref.flatten(), dim=0
                )
                self.assertGreater(cos.item(), 0.99, msg=f"mode={mode}")


if __name__ == "__main__":
    unittest.main()
