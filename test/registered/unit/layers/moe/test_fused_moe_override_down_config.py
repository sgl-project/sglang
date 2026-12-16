"""Unit tests for Triton fused-MoE config override and tuner model-config resolution.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file, and `get_model_config`
must resolve the routed-expert dimensions and activation modifiers serving runs.
"""

import functools
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.configs.hy_v4_flash import HYV4FlashConfig  # noqa: E402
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


@functools.lru_cache(maxsize=1)
def _load_tuner_common_utils():
    repo_root = Path(__file__).resolve().parents[5]
    module_path = repo_root / "benchmark/kernels/fused_moe_triton/common_utils.py"
    spec = importlib.util.spec_from_file_location(
        "_fused_moe_tuner_common_utils", module_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestHy4FlashTunerModelConfig(CustomTestCase):
    """Hy4-Flash runs routed experts on `routed_expert_hidden_size` and
    `moe_intermediate_size` with `swiglu_limit`, not the dense FFN shape."""

    def _make_config(self, routed_expert_hidden_size=1536):
        return HYV4FlashConfig(
            architectures=["HYV4FlashForConditionalGeneration"],
            text_config={
                "hidden_size": 3072,
                "routed_expert_hidden_size": routed_expert_hidden_size,
                "intermediate_size": 13824,
                "moe_intermediate_size": 1536,
                "n_routed_experts": 512,
                "num_experts_per_tok": 16,
                "num_hidden_layers": 42,
                "engram_layer_ids": [2, 12, 22, 32],
                "quantization_config": {
                    "quant_method": "fp8",
                    "fmt": "e4m3",
                    "weight_block_size": [128, 128],
                },
            },
        )

    def test_hy4_flash_uses_latent_hidden_and_moe_intermediate_size(self):
        common_utils = _load_tuner_common_utils()
        hf_cfg = self._make_config(routed_expert_hidden_size=1536)
        with patch.object(common_utils, "get_config", return_value=hf_cfg):
            mc = common_utils.get_model_config("tencent/Hy4-flash-FP8", tp_size=4)

        self.assertEqual(mc["num_experts"], 512)
        self.assertEqual(mc["topk"], 16)
        self.assertEqual(mc["hidden_size"], 1536)
        self.assertEqual(mc["shard_intermediate_size"], 768)
        self.assertEqual(
            common_utils.get_config_n(mc["shard_intermediate_size"], True, False), 384
        )
        self.assertEqual(mc["swiglu_limit"], 10.0)
        self.assertEqual(mc["block_shape"], [128, 128])
        self.assertEqual(mc["num_layers"], 42)
        self.assertEqual(mc["dense_layers"], 1)

    def test_hy4_flash_without_latent_falls_back_to_hidden_size(self):
        common_utils = _load_tuner_common_utils()
        hf_cfg = self._make_config(routed_expert_hidden_size=None)
        with patch.object(common_utils, "get_config", return_value=hf_cfg):
            mc = common_utils.get_model_config("tencent/Hy4-flash-FP8", tp_size=4)

        self.assertEqual(mc["hidden_size"], 3072)
        self.assertEqual(mc["shard_intermediate_size"], 768)
        self.assertEqual(mc["swiglu_limit"], 10.0)

        # A dict-backed text_config omitting routed_expert_hidden_size wraps to
        # SimpleNamespace without that attribute and must also fall back cleanly.
        raw_text_cfg = {
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "moe_intermediate_size": 1536,
            "n_routed_experts": 512,
            "num_experts_per_tok": 16,
            "num_hidden_layers": 42,
            "swiglu_limit": 10.0,
        }
        dict_cfg = SimpleNamespace(
            architectures=["HYV4FlashForCausalLM"],
            text_config=raw_text_cfg,
            get_text_config=lambda: raw_text_cfg,
        )
        with patch.object(common_utils, "get_config", return_value=dict_cfg):
            mc_dict = common_utils.get_model_config("tencent/Hy4-flash", tp_size=4)

        self.assertEqual(mc_dict["hidden_size"], 3072)
        self.assertEqual(mc_dict["shard_intermediate_size"], 768)
        self.assertEqual(mc_dict["swiglu_limit"], 10.0)


if __name__ == "__main__":
    unittest.main()
