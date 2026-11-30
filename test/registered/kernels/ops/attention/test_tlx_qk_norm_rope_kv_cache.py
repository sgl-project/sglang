"""Vendored gfx950 qk_norm_rope_kv_cache against Triton qk_norm_rope_cache, the kernel it replaces in Muse Spark:
FP8 K/V caches bitwise equal. q runs its per-head sums of squares in another order, so a few elements differ by one
BF16 ulp of the scaled normalized value before RoPE."""

import unittest

import torch

from sglang.kernels.ops.attention.qk_norm_rope_cache import qk_norm_rope_cache
from sglang.kernels.ops.attention.tlx import (
    qk_norm_rope_kv_cache,
    qk_norm_rope_kv_cache_supported,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

HQ, HK, D, PAGE = 16, 2, 64, 16
EPS, Q_SCALE, MAX_POS = 1e-6, 0.125, 32768


def _inputs(rows, swa):
    g = torch.Generator(device="cuda").manual_seed(rows * 2 + swa)
    qkv = torch.randn(
        rows, (2 * HQ + 2 * HK) * D, device="cuda", dtype=torch.bfloat16, generator=g
    )
    q, k, v, _ = qkv.split([HQ * D, HK * D, HK * D, HQ * D], dim=-1)
    num_blocks = max(64, 4 * rows // PAGE + 8)
    slots = torch.randperm(num_blocks * PAGE, device="cuda", generator=g)[:rows]
    remap = (
        torch.randperm(num_blocks * PAGE, device="cuda", generator=g) if swa else None
    )
    positions = torch.randint(0, MAX_POS, (rows,), device="cuda", generator=g)
    inv = 1.0 / (10000 ** (torch.arange(0, D, 2, device="cuda").float() / D))
    angles = torch.arange(MAX_POS, device="cuda").float()[:, None] * inv[None, :]
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    return q, k, v, num_blocks, slots, remap, positions, cos_sin


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "gfx950 kernel"
)
class TestTlxQkNormRopeKvCache(CustomTestCase):
    @torch.inference_mode()
    def test_matches_triton_qk_norm_rope_cache(self):
        k_scale = torch.tensor([0.05], device="cuda")
        v_scale = torch.tensor([0.04], device="cuda")
        for swa in (False, True):
            for rows in (1, 5, 64, 300, 2048):
                with self.subTest(swa=swa, rows=rows):
                    q, k, v, blocks, slots, remap, pos, cos_sin = _inputs(rows, swa)
                    caches = [
                        torch.zeros(
                            blocks,
                            PAGE,
                            HK,
                            D,
                            device="cuda",
                            dtype=torch.float8_e4m3fn,
                        )
                        for _ in range(4)
                    ]
                    self.assertTrue(qk_norm_rope_kv_cache_supported(q, k, v, caches[0]))
                    q_ref = qk_norm_rope_cache(
                        q, k, v, pos, cos_sin,
                        caches[0].view(-1, HK, D), caches[1].view(-1, HK, D),
                        slots, remap, EPS, Q_SCALE, k_scale, v_scale,
                    )[0]  # fmt: skip
                    q_tlx = qk_norm_rope_kv_cache(
                        q, k, v, caches[2], caches[3], slots, remap, pos, cos_sin,
                        EPS, Q_SCALE, k_scale, v_scale,
                    )  # fmt: skip
                    for ref, tlx in ((caches[0], caches[2]), (caches[1], caches[3])):
                        self.assertTrue(
                            torch.equal(ref.view(torch.uint8), tlx.view(torch.uint8))
                        )
                    diff = (q_tlx.float() - q_ref.float()).abs()
                    self.assertLessEqual(diff.max().item(), Q_SCALE * 2**-7)
                    self.assertLessEqual((diff > 0).float().mean().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
