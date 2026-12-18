import unittest
from unittest.mock import patch

from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as cfg
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDeterministicMoeConfig(CustomTestCase):
    def test_gfx950_bf16_switches_above_small_m(self):
        with patch.object(cfg, "_is_gfx95", True):
            small = cfg._deterministic_config(
                cfg._DETERMINISTIC_GFX950_SMALL_M, None, False, None
            )
            large = cfg._deterministic_config(
                cfg._DETERMINISTIC_GFX950_SMALL_M + 1, None, False, None
            )
        self.assertEqual(small, cfg._DETERMINISTIC_CONFIG)
        self.assertEqual(large, cfg._DETERMINISTIC_CONFIG_GFX950_LARGE_M)

    def test_quantized_and_other_gpus_keep_one_config(self):
        """Only unquantized MoE on gfx950 was shown to give the same bits with both configs."""
        cases = [
            (True, "fp8_w8a8", False, None),
            (True, "fp8_w8a8", False, [128, 128]),
            (True, "int8_w8a16", False, None),
            (True, None, True, None),
            (True, None, False, [128, 128]),
            (False, None, False, None),
        ]
        for is_gfx95, dtype, is_marlin, block_shape in cases:
            with self.subTest(
                is_gfx95=is_gfx95,
                dtype=dtype,
                is_marlin=is_marlin,
                block_shape=block_shape,
            ):
                with patch.object(cfg, "_is_gfx95", is_gfx95):
                    for m in (1, 64, 65, 16384):
                        self.assertEqual(
                            cfg._deterministic_config(m, dtype, is_marlin, block_shape),
                            cfg._DETERMINISTIC_CONFIG,
                        )

    def test_returned_config_is_a_copy(self):
        """Callers pop keys from the config; the module constants must not change."""
        with patch.object(cfg, "_is_gfx95", True):
            c = cfg._deterministic_config(4096, None, False, None)
        c.pop("BLOCK_SIZE_M")
        self.assertIn("BLOCK_SIZE_M", cfg._DETERMINISTIC_CONFIG_GFX950_LARGE_M)


class TestDefaultMoeConfig(CustomTestCase):
    def test_scales_with_tokens_per_expert_across_tiers_and_boundaries(self):
        """Tile sizes, warps, and L2 grouping must scale with (M * topk) / E,
        not raw M, across exact tier boundaries and coarse vs fine-grained MoEs."""
        cases = [
            # (M, E, topk, dtype, expected_bm, expected_bn, expected_bk, expected_gm, expected_warps, expected_stages)
            # Edge guards: M=0 and E=0 must not divide by zero
            (0, 8, 2, None, 16, 64, 128, 1, 4, 4),
            (1, 0, 2, None, 16, 64, 128, 1, 4, 4),
            # Exact tier boundaries (tokens_per_expert = 10, 11, 24, 25, 48, 49)
            (40, 8, 2, None, 16, 64, 128, 1, 4, 3),  # tpe=10.0 -> BM=16
            (44, 8, 2, None, 32, 64, 128, 1, 4, 3),  # tpe=11.0 -> BM=32
            (96, 8, 2, None, 32, 64, 128, 1, 4, 3),  # tpe=24.0 -> BM=32
            (100, 8, 2, None, 64, 128, 64, 1, 8, 3),  # tpe=25.0 -> BM=64
            (192, 8, 2, None, 64, 128, 64, 1, 8, 3),  # tpe=48.0 -> BM=64
            (196, 8, 2, None, 128, 128, 64, 1, 8, 3),  # tpe=49.0 -> BM=128
            # Coarse MoE (E <= 32) L2 grouping thresholds: m_blocks=2 -> 8, m_blocks=4 -> 16
            (1024, 8, 2, None, 128, 128, 64, 8, 8, 3),  # tpe=256, mb=2.0 -> GM=8
            (2048, 8, 2, None, 128, 128, 64, 16, 8, 3),  # tpe=512, mb=4.0 -> GM=16
            (1024, 32, 8, None, 128, 128, 64, 8, 8, 3),  # E=32 is coarse -> GM=8
            # Fine-grained MoE (E > 32) defers grouping until m_blocks >= 8
            (256, 64, 6, None, 32, 64, 128, 1, 4, 3),  # tpe=24.0 -> BM=32
            (2048, 64, 8, None, 128, 128, 64, 1, 8, 3),  # tpe=256, mb=2.0 -> GM=1
            (4096, 64, 8, None, 128, 128, 64, 1, 8, 3),  # tpe=512, mb=4.0 -> GM=1
            (8192, 64, 8, None, 128, 128, 64, 16, 8, 3),  # tpe=1024, mb=8.0 -> GM=16
            # Small-M num_stages=4 guard: only when M <= 32 AND block_m == 16
            (32, 64, 8, None, 16, 64, 128, 1, 4, 4),  # M=32, tpe=4 -> stages=4
            (32, 1, 1, None, 64, 128, 64, 1, 8, 3),  # M=32, tpe=32 -> BM=64, stages=3
            # Per-channel int8_w8a8 keeps BK=128 at compute-bound tiers
            (256, 8, 2, "int8_w8a8", 128, 128, 128, 1, 8, 3),
            (128, 64, 8, "int8_w8a8", 32, 64, 128, 1, 4, 3),
        ]
        with (
            get_context().override_server_args(model_path="dummy"),
            patch.object(cfg, "_is_hip", False),
            patch.object(cfg, "_is_cuda", True),
            patch.object(cfg, "_get_cuda_device_sm", return_value=89),
        ):
            for (
                m,
                e,
                topk,
                dtype,
                exp_bm,
                exp_bn,
                exp_bk,
                exp_gm,
                exp_warps,
                exp_stages,
            ) in cases:
                with self.subTest(M=m, E=e, topk=topk, dtype=dtype):
                    got = cfg.get_default_config(m, e, 1408, 2048, topk, dtype, False)
                    self.assertEqual(
                        got,
                        {
                            "BLOCK_SIZE_M": exp_bm,
                            "BLOCK_SIZE_N": exp_bn,
                            "BLOCK_SIZE_K": exp_bk,
                            "GROUP_SIZE_M": exp_gm,
                            "num_warps": exp_warps,
                            "num_stages": exp_stages,
                        },
                    )

    def test_pre_ampere_cuda_keeps_legacy_tiles_and_hip_uses_two_stages(self):
        """SM75/T4 keeps legacy small tiles to avoid Triton scalar-FMA register
        spills; ROCm uses the scaled heuristic with 2 stages."""
        with (
            get_context().override_server_args(model_path="dummy"),
            patch.object(cfg, "_is_hip", False),
            patch.object(cfg, "_is_cuda", True),
            patch.object(cfg, "_get_cuda_device_sm", return_value=75),
        ):
            t4_large = cfg.get_default_config(512, 8, 1408, 2048, 2, None, False)
            t4_small = cfg.get_default_config(16, 64, 1408, 2048, 6, None, False)
        self.assertEqual(
            t4_large,
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
            },
        )
        self.assertEqual(
            t4_small,
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 32,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 1,
            },
        )

        with (
            get_context().override_server_args(model_path="dummy"),
            patch.object(cfg, "_is_hip", True),
            patch.object(cfg, "_is_cuda", False),
        ):
            hip_cfg = cfg.get_default_config(16, 64, 1408, 2048, 6, None, False)
        self.assertEqual(hip_cfg["BLOCK_SIZE_N"], 64)
        self.assertEqual(hip_cfg["num_stages"], 2)

    def test_fp8_marlin_wna16_and_fp32_keep_specialized_paths(self):
        """FP8 (per-tensor and block-wise), Marlin, WNA16, and FP32 must keep their specialized paths."""
        with (
            get_context().override_server_args(model_path="dummy"),
            patch.object(cfg, "_is_hip", False),
            patch.object(cfg, "_is_cuda", True),
            patch.object(cfg, "_is_xpu", False),
            patch.object(cfg, "_get_cuda_device_sm", return_value=89),
            patch.object(
                cfg, "_get_cuda_shared_memory_per_block_optin", return_value=99 * 1024
            ),
        ):
            pt_fp8_low = cfg.get_default_config(
                16, 64, 1408, 2048, 6, "fp8_w8a8", False
            )
            blk_fp8 = cfg.get_default_config(
                128, 64, 1408, 2048, 6, "fp8_w8a8", False, block_shape=[128, 128]
            )
            marlin_small = cfg.get_default_config(16, 8, 1408, 2048, 2, None, True)
            fp32_large = cfg.get_default_config(256, 8, 1408, 2048, 2, "float32", False)
            wna16_small = cfg.get_default_config(
                8, 64, 1408, 2048, 6, "int4_w4a16", False
            )
        self.assertEqual(pt_fp8_low["BLOCK_SIZE_K"], 256)
        self.assertEqual(blk_fp8["BLOCK_SIZE_N"], 128)
        self.assertEqual(blk_fp8["BLOCK_SIZE_K"], 128)
        self.assertEqual(marlin_small["BLOCK_SIZE_N"], 32)
        self.assertEqual(fp32_large["BLOCK_SIZE_K"], 32)
        self.assertEqual(wna16_small["BLOCK_SIZE_N"], 32)


if __name__ == "__main__":
    unittest.main()
