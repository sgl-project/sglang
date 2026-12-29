import unittest

import torch

from sglang.kernels.ops.diffusion import (
    can_use_gemma_rmsnorm_bitexact,
    gemma_rmsnorm_bitexact,
)
from sglang.multimodal_gen.runtime.models.encoders import (
    gemma2,
    gemma_3,
    gemma_4_unified,
)
from sglang.multimodal_gen.runtime.models.encoders.gemma2 import Gemma2RMSNorm
from sglang.multimodal_gen.runtime.models.encoders.gemma_3 import Gemma3RMSNorm
from sglang.multimodal_gen.runtime.models.encoders.gemma_4_unified import (
    Gemma4UnifiedRMSNorm,
)


def _reference_one_plus(x: torch.Tensor, weight: torch.Tensor, eps: float):
    out = x.float()
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
    out = out * (1.0 + weight.float())
    return out.type_as(x)


def _reference_weight(x: torch.Tensor, weight, eps: float):
    h = x.float()
    h = h * torch.pow(h.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        h = h * weight.float()
    return h.type_as(x)


class TestGemmaRMSNormFusion(unittest.TestCase):
    def test_cpu_fallback_matches_reference(self):
        torch.manual_seed(0)
        x = torch.randn(32, 256)
        weight = torch.randn(256) * 0.05 + 0.02
        for norm in (
            Gemma2RMSNorm(256),
            Gemma3RMSNorm(256),
            Gemma4UnifiedRMSNorm(256, 1e-6),
            Gemma4UnifiedRMSNorm(256, 1e-6, with_scale=False),
        ):
            with torch.no_grad():
                if norm.weight is not None:
                    norm.weight.copy_(weight)
                out = norm(x)
            if isinstance(norm, Gemma4UnifiedRMSNorm):
                ref = _reference_weight(
                    x, None if norm.weight is None else norm.weight, norm.eps
                )
            else:
                ref = _reference_one_plus(x, norm.weight, norm.eps)
            self.assertTrue(torch.equal(out, ref))
        self.assertFalse(can_use_gemma_rmsnorm_bitexact(x, weight, one_plus=True))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gemma2_and_gemma3_norm_is_bit_exact(self):
        torch.manual_seed(0)
        device = torch.device("cuda")
        for cls, gate, dim, rows in (
            (Gemma2RMSNorm, gemma2._GEMMA2_RMSNORM, 2304, 300),
            (Gemma2RMSNorm, gemma2._GEMMA2_RMSNORM, 2304, 512),
            (Gemma3RMSNorm, gemma_3._GEMMA3_RMSNORM, 1152, 1024),
            (Gemma3RMSNorm, gemma_3._GEMMA3_RMSNORM, 256, 4096),
            (Gemma3RMSNorm, gemma_3._GEMMA3_RMSNORM, 4096, 300),
        ):
            norm = cls(dim).to(device)
            with torch.no_grad():
                norm.weight.copy_(torch.randn(dim, device=device) * 0.05 + 0.02)
                x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
                out = norm(x)
                ref = _reference_one_plus(x, norm.weight, norm.eps)
            self.assertTrue(
                torch.equal(out, ref),
                f"Gemma RMSNorm mismatch at dim={dim} rows={rows}",
            )
            self.assertTrue(gate.verified_sigs)
            self.assertFalse(gate.disabled)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gemma4_norm_is_bit_exact(self):
        torch.manual_seed(0)
        device = torch.device("cuda")
        gate = gemma_4_unified._GEMMA4_RMSNORM
        for dim, rows, with_scale in (
            (3840, 300, True),
            (3840, 512, True),
            (256, 1024, True),
            (256, 1024, False),
        ):
            norm = Gemma4UnifiedRMSNorm(dim, 1e-6, with_scale=with_scale).to(device)
            with torch.no_grad():
                if norm.weight is not None:
                    norm.weight.copy_(torch.randn(dim, device=device) * 0.05 + 0.02)
                x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
                out = norm(x)
                ref = _reference_weight(x, norm.weight, norm.eps)
            self.assertTrue(
                torch.equal(out, ref),
                f"Gemma4 RMSNorm mismatch at dim={dim} rows={rows}",
            )
            self.assertTrue(gate.verified_sigs)
            self.assertFalse(gate.disabled)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_kernel_matches_reference_directly(self):
        torch.manual_seed(0)
        device = torch.device("cuda")
        for dim, rows, one_plus in (
            (256, 64, True),
            (1152, 33, True),
            (3840, 48, False),
        ):
            x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
            weight = torch.randn(dim, device=device) * 0.05 + 0.02
            out = gemma_rmsnorm_bitexact(x, weight, 1e-6, one_plus)
            ref = (
                _reference_one_plus(x, weight, 1e-6)
                if one_plus
                else _reference_weight(x, weight, 1e-6)
            )
            self.assertTrue(torch.equal(out, ref))
        # 4-D input is flattened per row
        x = torch.randn(2, 8, 16, 256, device=device, dtype=torch.bfloat16)
        weight = torch.randn(256, device=device) * 0.05 + 0.02
        out = gemma_rmsnorm_bitexact(x, weight, 1e-6, True)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.equal(out, _reference_one_plus(x, weight, 1e-6)))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_ineligible_inputs_are_rejected(self):
        dev = torch.device("cuda")
        bf16 = torch.bfloat16
        weight = torch.zeros(96, device=dev)
        self.assertFalse(
            can_use_gemma_rmsnorm_bitexact(
                torch.zeros(32, 96, device=dev, dtype=bf16), weight, one_plus=True
            )
        )
        self.assertFalse(
            can_use_gemma_rmsnorm_bitexact(
                torch.zeros(8, 256, device=dev, dtype=bf16),
                torch.zeros(256, device=dev),
                one_plus=True,
            )
        )
        self.assertFalse(
            can_use_gemma_rmsnorm_bitexact(
                torch.zeros(32, 256, device=dev, dtype=torch.float16),
                torch.zeros(256, device=dev),
                one_plus=True,
            )
        )
        self.assertFalse(
            can_use_gemma_rmsnorm_bitexact(
                torch.zeros(256, 32, device=dev, dtype=bf16).t(),
                torch.zeros(256, device=dev),
                one_plus=True,
            )
        )
        x = torch.zeros(32, 256, device=dev, dtype=bf16)
        self.assertFalse(can_use_gemma_rmsnorm_bitexact(x, None, one_plus=True))
        self.assertTrue(can_use_gemma_rmsnorm_bitexact(x, None, one_plus=False))
        self.assertFalse(
            can_use_gemma_rmsnorm_bitexact(x, torch.zeros(128, device=dev), True)
        )


if __name__ == "__main__":
    unittest.main()
