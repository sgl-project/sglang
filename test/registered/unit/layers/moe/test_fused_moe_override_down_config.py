"""A fused-MoE config override must be able to carry a separate down-projection config.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file. When the override
dropped the down config, the tuner timed a pairing that serving never runs.
"""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.configs.hy_v4_flash import HYV4FlashConfig  # noqa: E402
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
    `moe_intermediate_size` with a clamped SwiGLU (`swiglu_limit`), not on the
    full residual `hidden_size` or dense FFN `intermediate_size`."""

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
        with mock.patch.object(common_utils, "get_config", return_value=hf_cfg):
            mc = common_utils.get_model_config(
                "tencent/Hy4-flash-FP8", tp_size=4, allow_split_block_shape=True
            )

        self.assertEqual(mc["num_experts"], 512)
        self.assertEqual(mc["topk"], 16)
        self.assertEqual(mc["hidden_size"], 1536)
        self.assertEqual(mc["shard_intermediate_size"], 768)
        self.assertEqual(
            common_utils.get_config_n(mc["shard_intermediate_size"], True, False), 384
        )
        self.assertEqual(mc["swiglu_limit"], 10.0)
        self.assertEqual(mc["block_shape"], [128, 128])
        self.assertIsNone(mc["w2_block_shape"])
        self.assertEqual(mc["num_layers"], 42)
        self.assertEqual(mc["dense_layers"], 1)

    def test_hy4_flash_tp8_refines_fp8_block_shapes_only_with_opt_in(self):
        common_utils = _load_tuner_common_utils()
        hf_cfg = self._make_config(routed_expert_hidden_size=1536)
        with mock.patch.object(common_utils, "get_config", return_value=hf_cfg):
            default_mc = common_utils.get_model_config(
                "tencent/Hy4-flash-FP8", tp_size=8
            )
            mc = common_utils.get_model_config(
                "tencent/Hy4-flash-FP8", tp_size=8, allow_split_block_shape=True
            )

        self.assertEqual(default_mc["block_shape"], [128, 128])
        self.assertIsNone(default_mc["w2_block_shape"])
        self.assertEqual(mc["shard_intermediate_size"], 384)
        self.assertEqual(
            common_utils.get_config_n(mc["shard_intermediate_size"], True, False), 192
        )
        self.assertEqual(mc["block_shape"], [64, 128])
        self.assertEqual(mc["w2_block_shape"], [128, 64])

    def test_block_refinement_skips_non_fp8_checkpoint(self):
        common_utils = _load_tuner_common_utils()
        non_fp8_cfg = self._make_config(routed_expert_hidden_size=1536)
        non_fp8_cfg.quantization_config["quant_method"] = "compressed-tensors"
        with mock.patch.object(common_utils, "get_config", return_value=non_fp8_cfg):
            mc = common_utils.get_model_config(
                "tencent/Hy4-flash-FP8", tp_size=8, allow_split_block_shape=True
            )
        self.assertEqual(mc["block_shape"], [128, 128])
        self.assertIsNone(mc["w2_block_shape"])

    def test_non_target_models_preserve_block_shape_and_swiglu_limit(self):
        common_utils = _load_tuner_common_utils()
        qwen_cfg = SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"],
            hidden_size=2048,
            num_experts=128,
            num_experts_per_tok=8,
            moe_intermediate_size=768,
            quantization_config={
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            },
        )
        with mock.patch.object(common_utils, "get_config", return_value=qwen_cfg):
            mc_qwen = common_utils.get_model_config(
                "Qwen/Qwen3-30B-A3B-FP8", tp_size=8, allow_split_block_shape=True
            )
        self.assertEqual(mc_qwen["block_shape"], [128, 128])
        self.assertIsNone(mc_qwen["w2_block_shape"])
        self.assertIsNone(mc_qwen["swiglu_limit"])

        dsv4_cfg = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            hidden_size=4096,
            n_routed_experts=256,
            num_experts_per_tok=8,
            moe_intermediate_size=512,
            first_k_dense_replace=1,
            num_hidden_layers=40,
            quantization_config={
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            },
        )
        with mock.patch.object(common_utils, "get_config", return_value=dsv4_cfg):
            mc_dsv4 = common_utils.get_model_config(
                "deepseek-ai/DeepSeek-V4", tp_size=8, allow_split_block_shape=True
            )
        self.assertEqual(mc_dsv4["block_shape"], [128, 128])
        self.assertIsNone(mc_dsv4["w2_block_shape"])
        self.assertEqual(mc_dsv4["swiglu_limit"], 10.0)

    def test_block_refinement_skips_expert_parallelism(self):
        common_utils = _load_tuner_common_utils()
        hf_cfg = self._make_config()
        with mock.patch.object(common_utils, "get_config", return_value=hf_cfg):
            mc = common_utils.get_model_config(
                "tencent/Hy4-flash-FP8",
                tp_size=16,
                ep_size=2,
                allow_split_block_shape=True,
            )
        self.assertEqual(mc["block_shape"], [128, 128])
        self.assertIsNone(mc["w2_block_shape"])

    def test_hy4_flash_without_latent_falls_back_to_hidden_size(self):
        common_utils = _load_tuner_common_utils()
        hf_cfg = self._make_config(routed_expert_hidden_size=None)
        with mock.patch.object(common_utils, "get_config", return_value=hf_cfg):
            mc = common_utils.get_model_config("tencent/Hy4-flash-FP8", tp_size=4)

        self.assertEqual(mc["hidden_size"], 3072)
        self.assertEqual(mc["shard_intermediate_size"], 768)


if __name__ == "__main__":
    unittest.main()
