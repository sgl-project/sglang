"""A fused-MoE config override must be able to carry a separate down-projection config.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file. When the override
dropped the down config, the tuner timed a pairing that serving never runs.
"""

import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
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


class TestW4A16TunerConfig(CustomTestCase):
    def test_group_size_matches_local_expert(self):
        """GPTQ/AWQ store group_size directly. Both tuners need the per-shard group."""
        config = SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"],
            hidden_size=256,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=384,
            quantization_config={"bits": 4, "group_size": 128},
        )
        root = Path(__file__).resolve().parents[5]
        with patch("sglang.srt.hf_transformers.get_config", return_value=config):
            get_model_config = runpy.run_path(
                str(root / "benchmark/kernels/fused_moe_triton/common_utils.py")
            )["get_model_config"]

        self.assertIsNone(get_model_config("model", tp_size=1)["block_shape"])
        # TP=2 leaves 192 down-projection inputs, even though gate+up has 384 rows.
        for tp, ep, group in [(1, 1, 128), (2, 1, 64), (2, 2, 128)]:
            model = get_model_config(
                "model", tp_size=tp, ep_size=ep, use_int4_w4a16=True
            )
            self.assertEqual(model["block_shape"], [0, group])

        # TP=8 leaves 48 inputs, which cannot fit even a group of 32.
        with self.assertRaisesRegex(ValueError, "group_size"):
            get_model_config("model", tp_size=8, use_int4_w4a16=True)
        config.quantization_config["group_size"] = -1
        with self.assertRaisesRegex(ValueError, "group_size"):
            get_model_config("model", tp_size=1, use_int4_w4a16=True)
        config.quantization_config["weight_block_size"] = [0, 64]
        model = get_model_config("model", tp_size=1, use_int4_w4a16=True)
        self.assertEqual(model["block_shape"], [0, 64])
        config.quantization_config = {
            "config_groups": {"group_0": {"weights": {"group_size": 32}}},
            "group_size": 128,
        }
        model = get_model_config("model", tp_size=1, use_int4_w4a16=True)
        self.assertEqual(model["block_shape"], [0, 32])


if __name__ == "__main__":
    unittest.main()
