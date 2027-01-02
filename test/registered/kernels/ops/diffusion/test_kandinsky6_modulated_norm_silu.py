"""Kandinsky 6 SR upscaler modulated RMSNorm + SiLU fused kernel vs the eager chain."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_channel_rmsnorm_modulated_silu,
    channel_rmsnorm_modulated_silu,
)
from sglang.multimodal_gen.configs.models.upsamplers.kandinsky6_sr import (
    Kandinsky6SRLatentUpscalerEntryConfig,
)
from sglang.multimodal_gen.runtime.models.upsampler import (
    kandinsky6_sr_latent_upscaler as k6,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _ref_site(x, gamma, scale, y, b):
    normalized = F.normalize(x.float(), dim=1).to(x.dtype)
    return F.silu(normalized * scale * gamma * y + b)


class TestKandinsky6ModulatedNormSiLU(CustomTestCase):
    def test_kernel_bit_exact_vs_eager(self):
        torch.manual_seed(0)
        dev = "cuda"
        for c, hw in ((512, 16), (2048, 8), (256, 32)):
            x = torch.randn(1, c, 1, hw, hw, device=dev, dtype=torch.bfloat16)
            gamma = torch.randn(c, 1, 1, 1, device=dev, dtype=torch.bfloat16) + 0.5
            y = torch.randn_like(x)
            b = torch.randn_like(x)
            scale = c**0.5
            self.assertTrue(can_use_channel_rmsnorm_modulated_silu(x, gamma, y, b))
            out = channel_rmsnorm_modulated_silu(x, gamma, scale, y, b)
            self.assertEqual(out.dtype, x.dtype)
            self.assertEqual(tuple(out.shape), tuple(x.shape))
            self.assertTrue(_bit_equal(out, _ref_site(x, gamma, scale, y, b)))
            # zero-norm column: F.normalize clamps to 1e-12, the kernel clamps too.
            xz = torch.zeros_like(x)
            self.assertTrue(
                _bit_equal(
                    channel_rmsnorm_modulated_silu(xz, gamma, scale, y, b),
                    _ref_site(xz, gamma, scale, y, b),
                )
            )

    def test_predicate_rejections(self):
        x = torch.zeros(1, 64, 1, 4, 4, dtype=torch.bfloat16)
        gamma = torch.zeros(64, 1, 1, 1, dtype=torch.bfloat16)
        y = torch.zeros_like(x)
        b = torch.zeros_like(x)
        self.assertFalse(can_use_channel_rmsnorm_modulated_silu(x, gamma, y, b))
        dev = "cuda"
        xc = x.to(dev)
        gc = gamma.to(dev)
        yc, bc = y.to(dev), b.to(dev)
        self.assertFalse(
            can_use_channel_rmsnorm_modulated_silu(xc.float(), gc.float(), yc, bc)
        )
        self.assertFalse(can_use_channel_rmsnorm_modulated_silu(xc, gc[:32], yc, bc))
        self.assertFalse(
            can_use_channel_rmsnorm_modulated_silu(
                xc.transpose(-1, -2), gc, yc.transpose(-1, -2), bc.transpose(-1, -2)
            )
        )

    def test_modulated_rmsnorm_module_paths(self):
        torch.manual_seed(1)
        dev = "cuda"
        mod = k6.ModulatedRMSNorm(1024, 64).to(dev, torch.bfloat16).eval()
        x = torch.randn(1, 1024, 1, 12, 12, device=dev, dtype=torch.bfloat16)
        zq = torch.randn(1, 64, 1, 12, 12, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            zq_same = F.interpolate(zq, size=x.shape[2:], mode="nearest")
            y = mod.conv_y(zq_same)
            b = mod.conv_b(zq_same)
            ref = F.silu(mod.norm(x) * y + b)
            plain_ref = mod.norm(x) * y + b
            self.assertTrue(_bit_equal(mod(x, zq), plain_ref))
            out = mod(x, zq, apply_silu=True)
            self.assertTrue(_bit_equal(out, ref))
            self.assertTrue(
                k6._MODULATED_NORM_SILU.is_verified((x.device, x.dtype, tuple(x.shape)))
            )
            self.assertFalse(k6._MODULATED_NORM_SILU.disabled)
            self.assertTrue(_bit_equal(mod(x, zq, apply_silu=True), ref))

    def test_output_head_silu_uses_fused_path(self):
        torch.manual_seed(2)
        dev = "cuda"
        head = (
            k6.Kandinsky6SRLatentUpscalerOutputHead(256, 128, 32)
            .to(dev, torch.bfloat16)
            .eval()
        )
        x = torch.randn(1, 256, 1, 10, 10, device=dev, dtype=torch.bfloat16)
        zq = torch.randn(1, 32, 1, 10, 10, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            self.assertIsInstance(head.activation, torch.nn.SiLU)
            out = head(x, zq)
            ref = head.conv(F.silu(head.norm(x, zq)))
            self.assertTrue(_bit_equal(out, ref))
            self.assertTrue(
                k6._MODULATED_NORM_SILU.is_verified((x.device, x.dtype, tuple(x.shape)))
            )

    def test_full_upscaler_bitwise(self):
        torch.manual_seed(3)
        dev = "cuda"
        spec = {
            "target_scale": "4x",
            "model": {
                "architecture": "multi_scale",
                "bare_stem": True,
                "bottleneck_channels": None,
                "depthwise": False,
                "dims": 3,
                "enable_x2_entry": False,
                "expand_ratio": 1,
                "gradient_checkpointing": False,
                "grn": False,
                "hidden_channels": 128,
                "in_channels": 64,
                "input_skip": False,
                "kernel_size": 3,
                "layer_scale_init": None,
                "loss_weight_2x": 0.0,
                "loss_weight_4x": 1.0,
                "modulated_norm": True,
                "modulated_output_proj": True,
                "num_mid_blocks": 1,
                "num_post_blocks": 1,
                "num_pre_blocks": 1,
                "stage_channels": [128, 64, 32],
                "stochastic_depth_rate": 0.0,
                "temporal_mix": False,
                "temporal_padding": "replicate",
                "upsample_mode": "pxs_v2",
                "upsample_padding_mode": "zeros",
                "upscale_factor": 4,
            },
        }
        cfg = Kandinsky6SRLatentUpscalerEntryConfig.from_dict(spec, 0)
        up = k6.Kandinsky6SRLatentUpscaler(cfg).to(dev, torch.bfloat16).eval()
        z = torch.randn(1, 64, 1, 8, 8, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            fused_out = up(z, 4)
            was_disabled = k6._MODULATED_NORM_SILU.disabled
            k6._MODULATED_NORM_SILU.disabled = True
            try:
                eager_out = up(z, 4)
            finally:
                k6._MODULATED_NORM_SILU.disabled = was_disabled
            self.assertEqual(fused_out.shape, eager_out.shape)
            self.assertTrue(_bit_equal(fused_out, eager_out))


if __name__ == "__main__":
    unittest.main()
