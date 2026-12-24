"""``can_handle`` of the DFlash draft SWA verify kernel accepts only tiles the
kernel compiles: R = (q heads per tile) * next_pow2(L) rows must be a power of
two in [16, 128] (tl.arange / tl.dot), so other shapes fall back instead of
failing at JIT time. A tile holds all hq / hkv heads, or fewer for the 512-wide
value of an absorbed MLA draft."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import dflash_draft_swa_verify
from sglang.kernels.ops.attention.dflash_draft_swa_verify import can_handle
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _accepts(hq, hkv, l, d=128, bs=2, dv=None, cache=torch.bfloat16, scale=1.0):
    dv = d if dv is None else dv

    def t(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="meta")

    return can_handle(
        t(bs * l, hq, d), t(bs * l, hkv, d), t(bs * l, hkv, dv),
        t(64, hkv, d, dtype=cache), t(64, hkv, dv, dtype=cache),
        torch.empty(bs + 1, device="meta"), l, causal=True, sinks=None,
        logit_cap=0.0, xai_temperature_len=-1, score_mod=None, k_scale=scale,
        v_scale=scale,
    )  # fmt: skip


class TestDFlashDraftSwaVerifyCanHandle(CustomTestCase):
    def test_accepts_power_of_two_tiles(self):
        for hq, hkv, l in [
            (4, 1, 8),  # R = 32
            (16, 1, 1),  # R = 16
            (2, 1, 16),  # R = 32
            (8, 1, 5),  # L padded to 8: R = 64
            (32, 4, 16),  # R = 128
        ]:
            self.assertTrue(_accepts(hq, hkv, l), (hq, hkv, l))

    def test_rejects_tiles_the_kernel_cannot_compile(self):
        for hq, hkv, l in [
            (3, 1, 8),  # G = 3: R = 24
            (12, 2, 8),  # G = 6: R = 48
            (1, 1, 8),  # R = 8 < 16
            (4, 1, 2),  # R = 8 < 16
            (16, 1, 16),  # R = 256 > 128
            (4, 1, 17),  # L > 16
        ]:
            self.assertFalse(_accepts(hq, hkv, l), (hq, hkv, l))

    @mock.patch.object(dflash_draft_swa_verify, "_IS_GFX95", True)
    def test_accepts_mla_draft(self):
        fp8 = torch.float8_e4m3fn
        for hq, l, cache, scale in [
            (12, 8, torch.bfloat16, 1.0),  # 4 heads x 8 rows per tile
            (12, 8, fp8, 1.0),
            (12, 8, fp8, 1.25),
            (12, 16, fp8, 1.0),  # 2 heads x 16 rows
            (12, 1, fp8, 1.0),  # 16 head slots (12 used) x 1 row
            (6, 4, fp8, 1.0),  # 8 head slots (6 used) x 4 rows
        ]:
            self.assertTrue(
                _accepts(hq, 1, l, d=576, dv=512, cache=cache, scale=scale),
                (hq, l, cache, scale),
            )

    def test_rejects_unsupported_cache(self):
        fp8 = torch.float8_e4m3fn
        self.assertFalse(_accepts(4, 1, 8, cache=fp8))  # fp8 only for MLA
        self.assertFalse(_accepts(4, 1, 8, scale=1.25))  # bf16 cache, scaled
        self.assertFalse(_accepts(12, 1, 8, d=576, dv=256, cache=fp8))
        self.assertFalse(_accepts(12, 1, 8, d=512, dv=512, cache=fp8))

    def test_mla_draft_needs_gfx95(self):
        with mock.patch.object(dflash_draft_swa_verify, "_IS_GFX95", False):
            self.assertFalse(_accepts(12, 1, 8, d=576, dv=512))

    def test_gfx1250_stays_on_extend_kernel(self):
        with mock.patch.object(dflash_draft_swa_verify, "_IS_GFX1250", True):
            self.assertFalse(_accepts(4, 1, 8))


if __name__ == "__main__":
    unittest.main()
