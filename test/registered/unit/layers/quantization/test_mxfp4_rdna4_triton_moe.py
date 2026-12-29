# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Unit tests for RDNA4 (gfx1200/gfx1201) fused W4A16 MXFP4 Triton MoE."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import device as device_utils


def _ref_dequant_mxfp4(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Reference OCP MXFP4 (E2M1 + UE8M0 block-32) dequantization in FP32."""
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )

    s = scale_u8.to(torch.int32)
    bits = torch.where(
        s == 255,
        torch.full_like(s, 0x7FC00000),
        torch.where(s == 0, torch.full_like(s, 0x00400000), s << 23),
    )
    scales = bits.view(torch.float32).repeat_interleave(32, dim=-1)
    return vals * scales


class TestRDNA4Mxfp4Gate(unittest.TestCase):
    def tearDown(self):
        device_utils.is_gfx120_supported.cache_clear()

    def test_is_gfx120_supported_arches(self):
        cases = [
            (True, "gfx1201", True),
            (True, "gfx1200:sramecc-:xnack-", True),
            (True, "gfx1250", False),
            (True, "gfx950", False),
            (True, "gfx942", False),
            (True, "gfx1151", False),
            (False, "gfx1201", False),
        ]
        for hip_val, arch, expected in cases:
            device_utils.is_gfx120_supported.cache_clear()
            with (
                patch.object(device_utils, "is_hip", return_value=hip_val),
                patch.object(
                    torch.cuda,
                    "get_device_properties",
                    return_value=SimpleNamespace(gcnArchName=arch),
                ),
            ):
                self.assertEqual(
                    device_utils.is_gfx120_supported(),
                    expected,
                    msg=f"hip={hip_val} arch={arch}",
                )

    def test_mxfp4_config_accepts_gfx120(self):
        from sglang.srt.layers.quantization import mxfp4 as mxfp4_mod

        with (
            patch.object(mxfp4_mod, "_is_hip", True),
            patch.object(mxfp4_mod, "is_gfx95_supported", return_value=False),
            patch.object(mxfp4_mod, "is_gfx120_supported", return_value=True),
        ):
            cfg = mxfp4_mod.Mxfp4Config.from_config({"quant_method": "mxfp4"})
            self.assertTrue(cfg.is_checkpoint_mxfp4_serialized)

    def test_process_weights_keeps_packed_mxfp4_on_rdna4(self):
        from sglang.srt.layers.quantization import mxfp4 as mxfp4_mod

        method = mxfp4_mod.Mxfp4MoEMethod.__new__(mxfp4_mod.Mxfp4MoEMethod)
        method.use_hpc_ops = False
        method.use_rdna4_mxfp4_w4a16 = True

        layer = SimpleNamespace(
            w13_weight=torch.zeros((2, 64, 32), dtype=torch.uint8),
            w2_weight=torch.zeros((2, 64, 16), dtype=torch.uint8),
            w13_weight_scale=torch.full((2, 64, 2), 127, dtype=torch.uint8),
            w2_weight_scale=torch.full((2, 64, 1), 127, dtype=torch.uint8),
        )
        with patch.object(
            mxfp4_mod,
            "get_moe_a2a_backend",
            return_value=SimpleNamespace(is_mori=lambda: False),
        ):
            method.process_weights_after_loading(layer)

        self.assertEqual(layer._mxfp4_backend, "rdna4_triton_w4a16")
        self.assertEqual(layer.w13_weight.dtype, torch.uint8)
        self.assertEqual(layer.w2_weight.dtype, torch.uint8)


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA/ROCm GPU")
class TestRDNA4Mxfp4TritonKernels(unittest.TestCase):
    def test_gemv_and_gemm_match_fp32_reference_and_e8m0_nan(self):
        from sglang.kernels.ops.moe.mxfp4_fused_triton_moe import (
            fused_mxfp4_w4a16_moe,
            invoke_fused_mxfp4_moe_gemm,
            invoke_fused_mxfp4_moe_gemv,
        )
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        device = torch.device("cuda")
        torch.manual_seed(0)
        num_experts, top_k, hidden, inter = 4, 2, 128, 64
        w13 = torch.randint(
            0,
            256,
            (num_experts, 2 * inter, hidden // 2),
            dtype=torch.uint8,
            device=device,
        )
        w13_s = torch.randint(
            122,
            128,
            (num_experts, 2 * inter, hidden // 32),
            dtype=torch.uint8,
            device=device,
        )
        w2 = torch.randint(
            0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device
        )
        w2_s = torch.randint(
            122,
            128,
            (num_experts, hidden, inter // 32),
            dtype=torch.uint8,
            device=device,
        )

        for num_tokens in (1, 8):
            x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
            logits = torch.randn((num_tokens, num_experts), device=device)
            vals, topk_ids = torch.topk(logits, top_k, dim=-1)
            topk_w = torch.softmax(vals, dim=-1)

            actual = fused_mxfp4_w4a16_moe(
                x, w13, w2, w13_s, w2_s, topk_w, topk_ids.to(torch.int32)
            )

            w13_f = _ref_dequant_mxfp4(w13, w13_s)
            w2_f = _ref_dequant_mxfp4(w2, w2_s)
            expected = torch.zeros(
                (num_tokens, hidden), dtype=torch.float32, device=device
            )
            for t in range(num_tokens):
                for k_i in range(top_k):
                    eid = int(topk_ids[t, k_i].item())
                    h = x[t].float() @ w13_f[eid].t()
                    g, u = h.chunk(2, dim=-1)
                    act = torch.nn.functional.silu(g) * u
                    expected[t] += topk_w[t, k_i].float() * (act @ w2_f[eid].t())

            torch.testing.assert_close(actual.float(), expected, rtol=5e-2, atol=5e-2)

        # OCP MX v1.0 reserved E8M0 scale 0xFF must decode to NaN, not +inf.
        w_nan = w13.clone()
        s_nan = w13_s.clone()
        s_nan[0, 0, 0] = 255
        x1 = torch.ones((1, hidden), dtype=torch.bfloat16, device=device)
        ids = torch.zeros((1, 1), dtype=torch.int32, device=device)
        wts = torch.ones((1, 1), dtype=torch.float32, device=device)
        c_gemv = torch.empty((1, 2 * inter), dtype=torch.bfloat16, device=device)
        invoke_fused_mxfp4_moe_gemv(
            x1,
            w_nan,
            s_nan,
            c_gemv,
            ids,
            wts,
            a_is_expanded=False,
            mul_routed_weight=False,
        )
        self.assertTrue(torch.isnan(c_gemv[0, 0]).item())
        self.assertTrue(torch.isfinite(c_gemv[0, 1:]).all().item())

        sorted_ids, expert_ids, num_post = moe_align_block_size(ids, 16, num_experts)
        c_gemm = torch.empty((1, 2 * inter), dtype=torch.bfloat16, device=device)
        invoke_fused_mxfp4_moe_gemm(
            x1,
            w_nan,
            s_nan,
            c_gemm,
            wts,
            sorted_ids,
            expert_ids,
            num_post,
            top_k_div=1,
            num_valid_tokens=1,
            mul_routed_weight=False,
        )
        self.assertTrue(torch.isnan(c_gemm[0, 0]).item())
        self.assertTrue(torch.isfinite(c_gemm[0, 1:]).all().item())


if __name__ == "__main__":
    unittest.main()
