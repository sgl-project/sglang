"""HIP hc_combine_norm vs combine + per-branch Gemma RMSNorm."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_triton import (
    _hc_prefill_up_tile,
    hc_combine_norm,
    hc_combine_norm_supported,
    hc_mix_prefill,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

HC, HS, EPS = 4, 2048, 1e-6


def _torch_combine_norm(
    block_output, residual, normed_residual, inject_weight, norm_weight, eps, hc, hs
):
    # Match _hc_combine_norm_kernel: BF16-store the mix, then Gemma-RMSNorm that value.
    gates = (
        2 * torch.sigmoid(F.linear(normed_residual.float(), inject_weight.float()) / hc)
    ).view(-1, hc, 1)
    r = residual.float().view(-1, hc, hs)
    mixed = (r + gates * block_output.float().unsqueeze(1)).to(residual.dtype)
    x = mixed.float()
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    nw = norm_weight.float().view(1, hc, hs)
    normalized = (x * inv_rms * (1.0 + nw)).to(residual.dtype)
    return mixed.flatten(1), normalized.flatten(1)


class TestHcPrefillUpTileSelection(CustomTestCase):
    def test_gfx115_qwen4_shape_and_row_threshold(self):
        generic = (64, 64, 128, 4, 1)
        tuned = (16, 128, 64, 8, 1)
        self.assertEqual(_hc_prefill_up_tile(1023, 4, 2048, 256, True), generic)
        self.assertEqual(_hc_prefill_up_tile(1024, 4, 2048, 256, True), tuned)
        self.assertEqual(_hc_prefill_up_tile(8192, 4, 2048, 256, True), tuned)
        self.assertEqual(_hc_prefill_up_tile(8192, 4, 2048, 256, False), generic)

    def test_non_qwen4_shapes_keep_generic_tile(self):
        generic = (64, 64, 128, 4, 1)
        for rows, hc, hs, lowrank in (
            (1024, 3, 2048, 256),
            (1024, 4, 1024, 256),
            (1024, 4, 2048, 128),
        ):
            with self.subTest(rows=rows, hc=hc, hs=hs, lowrank=lowrank):
                self.assertEqual(
                    _hc_prefill_up_tile(rows, hc, hs, lowrank, True), generic
                )


def _torch_hc_mix_prefill(x, w_down, w_up, hc):
    hs = x.shape[1] // hc
    act = F.silu(F.linear(x.float(), w_down.float()) / hc)
    gate = torch.sigmoid(F.linear(act, w_up.float()))
    return (gate.unflatten(-1, (hc, hs)) * x.float().unflatten(-1, (hc, hs))).mean(-2)


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "ROCm-only kernel")
class TestHcCombineNormHip(CustomTestCase):
    def test_prefill_mix_matches_torch(self):
        torch.manual_seed(11)
        device = torch.device("cuda")
        for rows in (128, 1024):
            with self.subTest(rows=rows):
                x = (
                    torch.randn(rows, HC * HS, dtype=torch.bfloat16, device=device)
                    * 0.05
                )
                w_down = (
                    torch.randn(256, HC * HS, dtype=torch.bfloat16, device=device)
                    * 0.02
                )
                w_up = (
                    torch.randn(HC * HS, 256, dtype=torch.bfloat16, device=device)
                    * 0.02
                )
                got = hc_mix_prefill(x, w_down, w_up, HC, HS).float()
                expected = _torch_hc_mix_prefill(x, w_down, w_up, HC)
                torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)

    def test_combine_norm_matches_torch(self):
        torch.manual_seed(3)
        device = torch.device("cuda")
        for rows in (1, 8, 32):
            with self.subTest(rows=rows):
                block = torch.randn(rows, HS, dtype=torch.bfloat16, device=device)
                residual = torch.randn(
                    rows, HC * HS, dtype=torch.bfloat16, device=device
                )
                normed = torch.randn_like(residual)
                inject = (torch.randn(HC, HC * HS, device=device) * 0.02).to(
                    torch.bfloat16
                )
                weight = (torch.randn(HC * HS, device=device) * 0.02).to(torch.bfloat16)
                self.assertTrue(hc_combine_norm_supported(block, residual, normed, HS))
                got_c, got_n = hc_combine_norm(
                    block, residual, normed, inject, weight, EPS, HC, HS
                )
                ref_c, ref_n = _torch_combine_norm(
                    block, residual, normed, inject, weight, EPS, HC, HS
                )
                torch.testing.assert_close(
                    got_c.float(), ref_c.float(), rtol=2e-2, atol=2e-2
                )
                torch.testing.assert_close(
                    got_n.float(), ref_n.float(), rtol=2e-2, atol=2e-2
                )


if __name__ == "__main__":
    unittest.main()
