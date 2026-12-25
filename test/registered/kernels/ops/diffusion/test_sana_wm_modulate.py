# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness of the SANA-WM block adaLN modulate and gated residual."""

import unittest

import torch

from sglang.multimodal_gen.runtime.models.dits import sana_wm
from sglang.multimodal_gen.runtime.models.dits.sana_wm import SanaWMBlock
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSanaWMBlockModulation(CustomTestCase):
    def test_modulate_and_gated_residual_bitexact(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        for batch, tokens, hidden in ((1, 6160, 2240), (2, 6160, 2240)):
            x = torch.randn(
                batch,
                tokens,
                hidden,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            update = torch.randn(
                batch,
                tokens,
                hidden,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            scale = (
                torch.randn(
                    batch, 1, hidden, device="cuda", dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )
            shift = (
                torch.randn(
                    batch, 1, hidden, device="cuda", dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )
            gate = (
                torch.randn(
                    batch, 1, hidden, device="cuda", dtype=torch.bfloat16, generator=gen
                )
                * 0.1
            )
            with self.subTest(batch=batch):
                expected = x * (1 + scale) + shift
                actual = SanaWMBlock._modulate(x, shift, scale)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )
                expected = x + gate * update
                actual = SanaWMBlock._gated_residual(x, gate, update)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )

    def test_fast_path_mounted_after_first_call(self):
        gen = torch.Generator(device="cuda").manual_seed(1)
        x = torch.randn(1, 64, 2240, device="cuda", dtype=torch.bfloat16, generator=gen)
        scale = torch.randn(
            1, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        shift = torch.randn(
            1, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        gate = torch.randn(
            1, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        update = torch.randn(
            1, 64, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        SanaWMBlock._modulate(x, shift, scale)
        SanaWMBlock._gated_residual(x, gate, update)
        self.assertTrue(
            sana_wm._SANA_WM_MODULATE.is_verified((1, 64, 2240, torch.bfloat16))
        )
        self.assertTrue(
            sana_wm._SANA_WM_GATED_RESIDUAL.is_verified((1, 64, 2240, torch.bfloat16))
        )

    def test_framewise_and_unaligned_fall_back_to_eager(self):
        gen = torch.Generator(device="cuda").manual_seed(2)
        # Framewise (B, T, 1, C) modulation keeps the eager path.
        x = torch.randn(
            1, 8 * 6, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        scale = torch.randn(
            1, 8, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        shift = torch.randn(
            1, 8, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        gate = torch.randn(
            1, 8, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        update = torch.randn(
            1, 8 * 6, 2240, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        frames = x.unflatten(1, (8, -1))
        expected = (frames * (1 + scale) + shift).reshape_as(x)
        self.assertTrue(
            torch.equal(
                SanaWMBlock._modulate(x, shift, scale).view(torch.int16),
                expected.view(torch.int16),
            )
        )
        expected = x + (gate * update.unflatten(1, (8, -1))).reshape_as(x)
        self.assertTrue(
            torch.equal(
                SanaWMBlock._gated_residual(x, gate, update).view(torch.int16),
                expected.view(torch.int16),
            )
        )

        # Non-contiguous input keeps the eager chain.
        y = x.transpose(1, 2).contiguous().transpose(1, 2)
        s2 = torch.randn(1, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen)
        h2 = torch.randn(1, 1, 2240, device="cuda", dtype=torch.bfloat16, generator=gen)
        expected = y * (1 + s2) + h2
        self.assertTrue(
            torch.equal(
                SanaWMBlock._modulate(y, h2, s2).view(torch.int16),
                expected.view(torch.int16),
            )
        )


if __name__ == "__main__":
    unittest.main()
