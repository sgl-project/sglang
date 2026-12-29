"""Coverage for the FLUX.2 / Anima / Qwen-Image-2.1 gated residual normalization JIT kernels."""

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    anima_gated_resnorm,
    flux2_gated_resnorm_raw,
    qwen21_gated_resnorm_output_only_raw,
    qwen21_gated_resnorm_raw,
    residual_gate_add,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _is_sm80_plus() -> bool:
    return torch.cuda.is_available() and current_arch().is_sm_at_least(8)


def _is_blackwell() -> bool:
    return torch.cuda.is_available() and current_arch().is_sm_at_least(10)


@unittest.skipUnless(_is_blackwell(), "FLUX.2 gated residual fusion requires SM100+")
class TestFlux2GatedResnorm(CustomTestCase):
    def test_gated_residual_norm_modulate_is_bit_exact(self):
        import sglang.multimodal_gen.runtime.models.dits.flux_2 as flux2

        torch.manual_seed(0)
        hidden = 6144
        shape = (1, 64, hidden)
        residual = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        update = torch.randn_like(residual)
        params = torch.randn(1, 1, 3 * hidden, device="cuda").bfloat16()
        gate, scale, shift = params.chunk(3, dim=-1)
        norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6, device="cuda")

        expected_residual = residual_gate_add(residual, update, gate)
        expected = norm(expected_residual) * (1 + scale) + shift
        actual, actual_residual = flux2._flux2_gated_resnorm(
            norm, residual, update, gate, scale, shift
        )

        self.assertIsInstance(
            flux2._defer_gated_residual(residual, update, gate), tuple
        )
        self.assertTrue(torch.equal(actual_residual, expected_residual))
        self.assertTrue(torch.equal(actual, expected))

    def test_gated_residual_defer_rejects_unsupported_inputs(self):
        import sglang.multimodal_gen.runtime.models.dits.flux_2 as flux2

        torch.manual_seed(0)
        for batch, dtype in ((1, torch.float16), (2, torch.bfloat16)):
            residual = torch.randn(batch, 17, 6144, device="cuda", dtype=dtype)
            update = torch.randn_like(residual)
            gate = torch.randn(batch, 1, 6144, device="cuda", dtype=dtype)
            expected = residual_gate_add(residual, update, gate)
            actual = flux2._defer_gated_residual(residual, update, gate)

            self.assertIsInstance(actual, torch.Tensor)
            self.assertTrue(torch.equal(actual, expected))

        residual = torch.randn(1, 17, 6144, device="cuda", dtype=torch.bfloat16)
        update = torch.randn_like(residual)
        gate = torch.randn(1, 1, 6144, device="cuda", dtype=torch.bfloat16)
        with patch("torch.compiler.is_compiling", return_value=True):
            actual = flux2._defer_gated_residual(residual, update, gate)

        self.assertIsInstance(actual, torch.Tensor)
        self.assertTrue(torch.equal(actual, residual_gate_add(residual, update, gate)))


@unittest.skipUnless(_is_sm80_plus(), "requires CUDA SM80+")
class TestGatedResnormKernels(CustomTestCase):
    def test_shift_scale_kernels_are_bit_exact(self):
        torch.manual_seed(0)
        for hidden, fn in (
            (2048, anima_gated_resnorm),
            (6144, flux2_gated_resnorm_raw),
        ):
            residual = torch.randn(1, 64, hidden, device="cuda", dtype=torch.bfloat16)
            update = torch.randn_like(residual)
            params = torch.randn(1, 1, 3 * hidden, device="cuda", dtype=torch.bfloat16)
            gate, scale, shift = params.chunk(3, dim=-1)
            norm = nn.LayerNorm(
                hidden, elementwise_affine=False, eps=1e-6, device="cuda"
            )

            expected_residual = residual_gate_add(residual, update, gate)
            expected = norm(expected_residual) * (1 + scale) + shift
            actual, actual_residual = fn(residual, update, gate, scale, shift, norm.eps)

            self.assertTrue(torch.equal(actual_residual, expected_residual))
            self.assertTrue(torch.equal(actual, expected))

    def test_scale_only_gated_resnorm_is_bit_exact(self):
        torch.manual_seed(0)
        hidden = 4096
        norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6, device="cuda")
        for batch, tokens in ((1, 64), (1, 4096), (2, 33)):
            residual = torch.randn(
                batch, tokens, hidden, device="cuda", dtype=torch.bfloat16
            )
            update = torch.randn_like(residual)
            # Match prepare_modulation's strided chunk(4, dim=-1) views.
            mod = torch.randn(batch, 1, 4 * hidden, device="cuda", dtype=torch.bfloat16)
            scale, gate, _, _ = mod.chunk(4, dim=-1)
            gate = gate.tanh()

            expected_residual = residual_gate_add(residual, update, gate)
            expected = norm(expected_residual) * (1 + scale)

            actual, actual_residual = qwen21_gated_resnorm_raw(
                residual, update, gate, scale, norm.eps
            )
            actual_out_only = qwen21_gated_resnorm_output_only_raw(
                residual, update, gate, scale, norm.eps
            )

            self.assertTrue(torch.equal(actual_residual, expected_residual))
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(actual_out_only, expected))


if __name__ == "__main__":
    unittest.main()
