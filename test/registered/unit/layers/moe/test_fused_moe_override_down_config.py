"""Fused-MoE config resolution: down overrides and gfx115x fallback tiles.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file. When the override
dropped the down config, the tuner timed a pairing that serving never runs.

The gfx115x fallback must stay limited to the measured Qwen4 block-FP8 shape:
a wider predicate would silently change MI300/MI35x or other model shapes.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.moe_runner import triton_utils  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    fused_moe_triton_config,
    override_config,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (  # noqa: E402
    try_get_optimal_moe_config,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

UP_CONFIG = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 4,
}
DOWN_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 16,
    "num_warps": 4,
    "num_stages": 3,
    "USE_TMA": True,
}


def _resolve_configs():
    return try_get_optimal_moe_config(
        (257, 512, 6144),
        (257, 6144, 256),
        9,
        "fp8_w8a8",
        64,
        block_shape=[128, 128],
        return_down_config=True,
    )


class TestOverrideDownConfig(CustomTestCase):
    def test_override_pairs_up_config_with_given_down_config(self):
        with override_config(UP_CONFIG, down_config=DOWN_CONFIG):
            up, (down, _) = _resolve_configs()
        self.assertEqual(up, UP_CONFIG)
        # Both GEMMs share one moe_align_block_size sort, so the up config's
        # BLOCK_SIZE_M wins; the caller's dict is left as given.
        self.assertEqual(down, {**DOWN_CONFIG, "BLOCK_SIZE_M": 16})
        self.assertEqual(DOWN_CONFIG["BLOCK_SIZE_M"], 64)

    def test_override_without_down_config_reuses_up_config(self):
        with override_config(UP_CONFIG):
            _, (down, _) = _resolve_configs()
        self.assertIsNone(down)


class _CountingTable(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scans = 0

    def keys(self):
        self.scans += 1
        return super().keys()

    def values(self):
        self.scans += 1
        return super().values()


class TestDownConfigWithoutDownTable(CustomTestCase):
    def setUp(self):
        fused_moe_triton_config._get_down_max_block_m.cache_clear()
        self.addCleanup(fused_moe_triton_config._get_down_max_block_m.cache_clear)

    def test_missing_down_table_reuses_up_pick_without_rescanning(self):
        large_m = {**UP_CONFIG, "BLOCK_SIZE_M": 64}
        table = _CountingTable({1: UP_CONFIG, 64: large_m})
        # Without a `_down` file, get_moe_configs hands back the cached up table.
        with mock.patch.object(
            fused_moe_triton_config, "get_moe_configs", return_value=table
        ):
            for _ in range(3):
                up, (down, max_block_m) = _resolve_configs()
                self.assertIs(up, large_m)
                self.assertEqual(down, large_m)
                self.assertIsNot(down, large_m)
                self.assertEqual(max_block_m, 64)
        # One nearest-key scan per call, and one max over the table in total.
        self.assertEqual(table.scans, 3 + 1)


class TestGfx115BlockFp8DefaultConfig(CustomTestCase):
    def setUp(self):
        deterministic = SimpleNamespace(enable_deterministic_inference=False)
        self.exec_patcher = mock.patch.object(
            fused_moe_triton_config,
            "get_exec",
            return_value=SimpleNamespace(deterministic=deterministic),
        )
        self.exec_patcher.start()
        # No checked-in JSON may mask the heuristic under test.
        self.config_patcher = mock.patch.object(
            fused_moe_triton_config, "get_moe_configs", return_value=None
        )
        self.config_patcher.start()

    def tearDown(self):
        self.config_patcher.stop()
        self.exec_patcher.stop()
        triton_utils._config_lookup = None

    def _resolve(self, m=1, e=256, n=512, k=2048, block_shape=None):
        if block_shape is None:
            block_shape = [128, 128]
        return try_get_optimal_moe_config(
            (e, 2 * n, k),
            (e, k, n),
            9 if e == 257 else 8,
            "fp8_w8a8",
            m,
            block_shape=block_shape,
            return_down_config=True,
        )

    def test_measured_row_bands_apply_to_both_gemms(self):
        small_row = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
            "num_warps": 2,
            "num_stages": 1,
        }
        bands = (
            (1, small_row),
            (4, small_row),
            (
                5,
                {
                    "BLOCK_SIZE_M": 16,
                    "BLOCK_SIZE_N": 64,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": 1,
                    "num_warps": 4,
                    "num_stages": (2 if fused_moe_triton_config._is_hip else 3),
                },
            ),
            (
                1024,
                {
                    "BLOCK_SIZE_M": 16,
                    "BLOCK_SIZE_N": 64,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": 1,
                    "num_warps": 4,
                    "num_stages": (2 if fused_moe_triton_config._is_hip else 3),
                },
            ),
            (
                1025,
                {
                    "BLOCK_SIZE_M": 32,
                    "BLOCK_SIZE_N": 64,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": 1,
                    "num_warps": 4,
                    "num_stages": (2 if fused_moe_triton_config._is_hip else 3),
                },
            ),
            (
                8192,
                {
                    "BLOCK_SIZE_M": 32,
                    "BLOCK_SIZE_N": 64,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": 1,
                    "num_warps": 4,
                    "num_stages": (2 if fused_moe_triton_config._is_hip else 3),
                },
            ),
        )
        with mock.patch.object(fused_moe_triton_config, "_is_gfx115", True):
            for e in (256, 257):
                for m, expected in bands:
                    with self.subTest(e=e, m=m):
                        up, (down, _) = self._resolve(m=m, e=e)
                        self.assertEqual(up, expected)
                        # Without a _down.json, fused_experts_impl uses the up
                        # config for the second GEMM (`down_config or config`).
                        self.assertEqual(down or up, expected)

    def test_unmeasured_platforms_and_shapes_keep_the_generic_default(self):
        generic = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 2 if fused_moe_triton_config._is_hip else 3,
        }
        cases = (
            {"gfx115": False, "m": 1},
            {"gfx115": True, "m": 8193},
            {"gfx115": True, "e": 128},
            {"gfx115": True, "e": 258},
            {"gfx115": True, "n": 256},
            {"gfx115": True, "k": 4096},
            {"gfx115": True, "block_shape": [128, 64]},
        )
        for case in cases:
            gfx115 = case["gfx115"]
            kwargs = {key: value for key, value in case.items() if key != "gfx115"}
            expected = {
                **generic,
                "BLOCK_SIZE_K": (
                    kwargs["block_shape"][1] if "block_shape" in kwargs else 128
                ),
            }
            with self.subTest(**case):
                with mock.patch.object(fused_moe_triton_config, "_is_gfx115", gfx115):
                    up, (down, _) = self._resolve(**kwargs)
                self.assertEqual(up, expected)
                self.assertEqual(down or up, expected)

    def test_lookup_override_selects_the_graph_capture_row_band(self):
        with mock.patch.object(fused_moe_triton_config, "_is_gfx115", True):
            with triton_utils.override_config_lookup(2048, 8):
                up, _ = self._resolve(m=1)
        self.assertEqual(up["BLOCK_SIZE_M"], 32)

    def test_tuned_json_and_deterministic_mode_take_precedence(self):
        tuned = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64}
        with (
            mock.patch.object(fused_moe_triton_config, "_is_gfx115", True),
            mock.patch.object(
                fused_moe_triton_config, "get_moe_configs", return_value={1: tuned}
            ),
        ):
            up, _ = self._resolve(m=1)
        self.assertEqual(up, tuned)

        deterministic = SimpleNamespace(enable_deterministic_inference=True)
        with (
            mock.patch.object(fused_moe_triton_config, "_is_gfx115", True),
            mock.patch.object(
                fused_moe_triton_config,
                "get_exec",
                return_value=SimpleNamespace(deterministic=deterministic),
            ),
        ):
            up = fused_moe_triton_config.get_default_config(
                1, 256, 512, 2048, 8, "fp8_w8a8", False, [128, 128]
            )
        self.assertEqual(
            up,
            {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
            },
        )


if __name__ == "__main__":
    unittest.main()
