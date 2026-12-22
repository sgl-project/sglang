"""A fused-MoE config override must be able to carry a separate down-projection config.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file. When the override
dropped the down config, the tuner timed a pairing that serving never runs.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    fused_moe_triton_config,
    override_config,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (  # noqa: E402
    try_get_optimal_moe_config,
)
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.utils import device as device_utils  # noqa: E402
from sglang.srt.utils import is_gfx95_supported  # noqa: E402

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


# Kimi-K2.6 TP4 int4 group-32 experts: w1 [E, 2 * I, H / 2], w2 [E, H, I / 2].
INT4_E, INT4_TOP_K, INT4_M = 384, 8, 64


def _select_int4_up_config(device_index):
    config, _ = try_get_optimal_moe_config(
        (INT4_E, 1024, 3584),
        (INT4_E, 7168, 256),
        INT4_TOP_K,
        "int4_w4a16",
        INT4_M,
        block_shape=[0, 32],
        return_down_config=True,
        has_zp=False,
        device_index=device_index,
    )
    return config


class TestInt4DefaultsFollowExecutionDevice(CustomTestCase):
    """The gfx950 int4 defaults follow the GPU that runs the GEMM, not visible device 0."""

    def setUp(self):
        ctx = get_context().override_server_args()
        ctx.install()
        self.addCleanup(ctx.restore)
        self.archs = []
        for patcher in (
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                lambda index: SimpleNamespace(gcnArchName=self.archs[index]),
            ),
            mock.patch.object(device_utils, "is_hip", return_value=True),
            mock.patch.object(fused_moe_triton_config, "_is_hip", True),
            mock.patch.object(fused_moe_triton_config.triton, "__version__", "3.9.0"),
            mock.patch.object(
                fused_moe_triton_config, "get_moe_configs", return_value=None
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(is_gfx95_supported.cache_clear)

    def test_each_device_gets_its_own_choice_in_one_process(self):
        gfx950_up, _ = fused_moe_triton_config._get_hip_int4_w4a16_default_configs(
            INT4_M, INT4_E
        )
        for archs in (
            ["gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"],
            ["gfx950:sramecc+:xnack-", "gfx942:sramecc+:xnack-"],
        ):
            with self.subTest(archs=archs):
                self.archs = archs
                is_gfx95_supported.cache_clear()
                # Query both devices in turn, twice, without clearing the cache.
                for _ in range(2):
                    for index, arch in enumerate(archs):
                        on_gfx950 = arch.startswith("gfx950")
                        self.assertEqual(is_gfx95_supported(index), on_gfx950)
                        self.assertEqual(
                            _select_int4_up_config(index) == gfx950_up, on_gfx950
                        )
                # An unknown execution device keeps the existing default policy.
                self.assertNotEqual(_select_int4_up_config(None), gfx950_up)


if __name__ == "__main__":
    unittest.main()
