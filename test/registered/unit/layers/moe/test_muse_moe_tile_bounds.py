"""CPU checks for the Muse Spark MoE tile choices at their boundaries (no launch).

BF16 FlyDSL experts use the BM32 BN64 BK64 verify tile (K unroll 2 / 4) for 33-320 tokens.
Gate/up and down both use 256-column tiles starting at 4096 prefill tokens.
"""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VERIFY_TILE = {
    "BLOCK_M": 32,
    "BLOCK_N": 64,
    "BLOCK_K": 64,
    "GEMM1_FLYDSL_K_UNROLL": 2,
    "GEMM2_FLYDSL_K_UNROLL": 4,
}


class TestMuseMoeTileBounds(CustomTestCase):
    def test_bf16_verify_tile_range(self):
        from sglang.srt.rocm_muse_spark.muse_moe_flydsl import _pick_flydsl_config

        for experts, upper in ((32, 320), (64, 320)):
            for m in (32, 33, 64, 65, 128, 129, 160, 320, 321, 352, 512, 513):
                with self.subTest(experts=experts, m=m):
                    cfg = _pick_flydsl_config(m, 8, experts, False)
                    tile = {k: cfg.get(k) for k in VERIFY_TILE}
                    if 32 < m <= upper:
                        self.assertEqual(tile, VERIFY_TILE)
                    else:
                        self.assertNotEqual(tile, VERIFY_TILE)

    def test_bf16_wide_prefill_tiles(self):
        from sglang.srt.rocm_muse_spark.muse_moe_flydsl import _pick_flydsl_config

        for m, wide in ((4096, True), (16384, True), (4095, False), (2048, False)):
            cfg = _pick_flydsl_config(m, 8, 64, False)
            for key in ("GEMM1_BLOCK_N", "GEMM2_BLOCK_N"):
                with self.subTest(m=m, stage=key):
                    block_n = cfg.get(key, cfg["BLOCK_N"])
                    self.assertEqual(block_n == 256, wide)


if __name__ == "__main__":
    unittest.main()
