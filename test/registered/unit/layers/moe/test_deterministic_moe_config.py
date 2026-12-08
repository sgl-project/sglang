import unittest
from unittest.mock import patch

from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as cfg
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

W1_SHAPE, W2_SHAPE, TOPK = (128, 1536, 2048), (128, 2048, 768), 8
UP_TABLE = {
    1: {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1},
    4096: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 16,
    },
}
DOWN_TABLE = {
    4096: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "USE_TMA": True,
    }
}


def _select(m, is_sm90, tables, dtype=None, is_marlin=False, block_shape=None):
    """What deterministic mode hands the kernels, and how often it read tuned files."""
    up_table, down_table = tables

    def lookup(*args, down_moe, **kwargs):
        return down_table if down_moe else up_table

    with (
        patch.object(cfg, "_is_sm90", is_sm90),
        patch.object(cfg, "get_moe_configs", side_effect=lookup) as read,
        get_context().override_server_args(enable_deterministic_inference=True),
    ):
        config, (down_config, _) = cfg.try_get_optimal_moe_config(
            W1_SHAPE,
            W2_SHAPE,
            TOPK,
            dtype,
            m,
            is_marlin=is_marlin,
            block_shape=block_shape,
            return_down_config=True,
        )
    return config, down_config, read.call_count


class TestDeterministicMoeConfig(CustomTestCase):
    def test_sm90_unquantized_reads_tuned_tables(self):
        config, down_config, _ = _select(
            m=3000, is_sm90=True, tables=(UP_TABLE, DOWN_TABLE)
        )
        self.assertEqual(config, UP_TABLE[4096])
        self.assertEqual(down_config, DOWN_TABLE[4096])
        config, _, _ = _select(m=7, is_sm90=True, tables=(UP_TABLE, DOWN_TABLE))
        self.assertEqual(config, UP_TABLE[1])

    def test_sm90_unquantized_without_table_switches_above_small_m(self):
        small, large = (
            _select(m=m, is_sm90=True, tables=(None, None))
            for m in (
                cfg._DETERMINISTIC_SM90_SMALL_M,
                cfg._DETERMINISTIC_SM90_SMALL_M + 1,
            )
        )
        self.assertEqual(small[:2], (cfg._DETERMINISTIC_CONFIG_SM90_SMALL_M, None))
        self.assertEqual(large[:2], (cfg._DETERMINISTIC_CONFIG_SM90_LARGE_M, None))

    def test_quantized_and_other_gpus_keep_one_config(self):
        """Bit equality across configs was only shown for unquantized MoE on SM90."""
        cases = [
            (True, "fp8_w8a8", False, None),
            (True, "fp8_w8a8", False, [128, 128]),
            (True, "int8_w8a16", False, None),
            (True, "float32", False, None),
            (True, None, True, None),
            (True, None, False, [128, 128]),
            (False, None, False, None),
        ]
        for is_sm90, dtype, is_marlin, block_shape in cases:
            with self.subTest(
                is_sm90=is_sm90,
                dtype=dtype,
                is_marlin=is_marlin,
                block_shape=block_shape,
            ):
                for m in (1, 256, 257, 16384):
                    selected = _select(
                        m=m,
                        is_sm90=is_sm90,
                        tables=(UP_TABLE, DOWN_TABLE),
                        dtype=dtype,
                        is_marlin=is_marlin,
                        block_shape=block_shape,
                    )
                    self.assertEqual(selected, (cfg._DETERMINISTIC_CONFIG, None, 0))


if __name__ == "__main__":
    unittest.main()
