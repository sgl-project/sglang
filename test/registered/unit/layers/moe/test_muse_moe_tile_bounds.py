"""CPU checks for the Muse Spark MoE tile choices at their boundaries (no launch).

BF16 FlyDSL experts: BM32 BN64 BK64 (K unroll 2 / 4) for 33-512 tokens at 64 local
experts (33-320 at other expert counts), not at 32 or above the range; the wide prefill
tile (4096 tokens or more) takes GEMM2_BLOCK_N 256, smaller widths do not.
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

        # 64 local experts (EP4) keep the verify tile through 512 tokens; other
        # expert counts stop at the 320-token bound.
        for experts, inside, outside in (
            (64, (33, 64, 65, 128, 129, 160, 320, 321, 352, 512), (32, 513, 1024)),
            (128, (33, 320), (32, 321, 512)),
        ):
            for m in inside:
                cfg = _pick_flydsl_config(m, 8, experts, False)
                with self.subTest(m=m, experts=experts):
                    self.assertEqual({k: cfg.get(k) for k in VERIFY_TILE}, VERIFY_TILE)
            for m in outside:
                with self.subTest(m=m, experts=experts):
                    cfg = _pick_flydsl_config(m, 8, experts, False)
                    self.assertNotEqual(
                        {k: cfg.get(k) for k in VERIFY_TILE}, VERIFY_TILE
                    )

    def test_bf16_wide_prefill_down_tile(self):
        from sglang.srt.rocm_muse_spark.muse_moe_flydsl import _pick_flydsl_config

        for m, wide in ((4096, True), (16384, True), (4095, False), (2048, False)):
            with self.subTest(m=m):
                block_n = _pick_flydsl_config(m, 8, 64, False).get("GEMM2_BLOCK_N")
                self.assertEqual(block_n == 256, wide)


if __name__ == "__main__":
    unittest.main()
