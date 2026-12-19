"""A fused-MoE config override must be able to carry a separate down-projection config.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file. When the override
dropped the down config, the tuner timed a pairing that serving never runs.
"""

import unittest
from unittest import mock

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


class TestSplitTunerConfig(CustomTestCase):
    def test_int8_configs_match_serving_lookup(self):
        """Both projections need the channel tag only for non-block INT8."""
        import json
        import sys
        from contextlib import chdir
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch

        import torch

        from sglang.srt.layers.moe.moe_runner.triton_utils import (
            fused_moe_triton_config as cfg,
        )

        tuner_dir = (
            Path(__file__).resolve().parents[5] / "benchmark/kernels/fused_moe_triton"
        )
        # Saving configs needs neither Ray workers nor a GPU.
        with (
            patch("sys.path", [str(tuner_dir), *sys.path]),
            patch.dict(
                sys.modules, {"ray": Mock(), "ray.experimental.tqdm_ray": Mock()}
            ),
            patch.object(cfg, "get_device_name", return_value="Test GPU"),
            TemporaryDirectory() as tmp,
            chdir(tmp),
        ):
            import tuning_fused_moe_triton_sep as tuner

            for block_shape, per_channel in [(None, True), ([128, 128], False)]:
                for down, config in [(False, UP_CONFIG), (True, DOWN_CONFIG)]:
                    tuner.save_configs_sep(
                        configs={4: config},
                        num_experts=8,
                        shard_intermediate_size=256,
                        hidden_size=256,
                        topk=2,
                        dtype=torch.bfloat16,
                        use_fp8_w8a8=False,
                        use_int8_w8a8=True,
                        use_int8_w8a16=False,
                        use_int4_w4a16=False,
                        block_shape=block_shape,
                        down_moe=down,
                    )
                    name = cfg.get_config_file_name(
                        8,
                        128,
                        "int8_w8a8",
                        block_shape,
                        per_channel_quant=per_channel,
                        down_moe=down,
                    )
                    self.assertEqual(json.loads(Path(name).read_text()), {"4": config})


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


if __name__ == "__main__":
    unittest.main()
