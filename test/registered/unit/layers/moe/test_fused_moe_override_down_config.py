"""A fused-MoE config override must be able to carry a separate down-projection config.

The Triton MoE tuner times every candidate up config under `override_config`, while
the server pairs that up config with the `_down` config file. When the override
dropped the down config, the tuner timed a pairing that serving never runs.
"""

import contextlib
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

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


def _load_tuner_sep_module():
    repo_root = Path(__file__).resolve().parents[5]
    tuner_dir = repo_root / "benchmark/kernels/fused_moe_triton"
    module_path = tuner_dir / "tuning_fused_moe_triton_sep.py"

    ray_stub = ModuleType("ray")
    ray_stub.is_initialized = lambda: False
    ray_exp_stub = ModuleType("ray.experimental")
    tqdm_ray_stub = ModuleType("ray.experimental.tqdm_ray")
    tqdm_ray_stub.tqdm = lambda it, **_kwargs: it
    stub_modules = {
        "ray": ray_stub,
        "ray.experimental": ray_exp_stub,
        "ray.experimental.tqdm_ray": tqdm_ray_stub,
    }

    dummy_dev = SimpleNamespace(
        manual_seed_all=lambda _: None, device=contextlib.nullcontext
    )
    spec = importlib.util.spec_from_file_location("_fused_moe_tuner_sep", module_path)
    module = importlib.util.module_from_spec(spec)
    with (
        mock.patch.dict(sys.modules, stub_modules),
        mock.patch.object(sys, "path", [str(tuner_dir), *sys.path]),
        mock.patch("sglang.srt.utils.get_device_module", return_value=dummy_dev),
    ):
        spec.loader.exec_module(module)
    return module


class TestSepTunerSplitBlockSpace(CustomTestCase):
    def _make_candidates(self):
        return [
            {
                "BLOCK_SIZE_M": 16,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": 1,
                "num_warps": 4,
                "num_stages": 3,
            }
            for bk in (64, 128, 256)
        ]

    def _run_tune(self, sep, *, block_shape, w2_block_shape, enable_up_tma):
        calls = []

        def fake_bench(config, *_args, **kwargs):
            bk = config["BLOCK_SIZE_K"]
            calls.append((bk, kwargs["tune_round"], kwargs["enable_up_tma"]))
            up_no_tma = 10.0 if bk == 128 else 20.0
            up_tma = 12.0 if kwargs["enable_up_tma"] else float("inf")
            if kwargs["tune_round"] == "up":
                return up_no_tma, up_tma, float("inf"), float("inf")
            return up_no_tma, up_tma, 30.0, 15.0

        dummy_dev = SimpleNamespace(
            manual_seed_all=lambda _: None, device=contextlib.nullcontext
        )
        with (
            mock.patch.object(sep.torch, "set_default_device"),
            mock.patch.object(sep, "get_device", return_value="cpu"),
            mock.patch.object(sep, "device_module", dummy_dev),
            mock.patch.object(sep, "set_global_server_args_for_scheduler"),
            mock.patch.object(sep, "load_topk_ids", return_value=None),
            mock.patch.object(sep, "tqdm", side_effect=lambda it, **_kw: it),
            mock.patch.object(sep, "benchmark_config", side_effect=fake_bench),
        ):
            worker = sep.BenchmarkWorker(0, None)
            result = worker.tune(
                16,
                512,
                384,
                1536,
                16,
                torch.bfloat16,
                True,
                False,
                False,
                False,
                block_shape,
                self._make_candidates(),
                "/tmp/topk",
                ep_size=1,
                enable_up_tma=enable_up_tma,
                is_gated=True,
                w2_block_shape=w2_block_shape,
            )
        return result, calls

    def test_unsplit_model_leaves_search_space_unchanged(self):
        sep = _load_tuner_sep_module()
        _, calls = self._run_tune(
            sep,
            block_shape=[128, 128],
            w2_block_shape=None,
            enable_up_tma=False,
        )
        self.assertEqual(
            calls,
            [(64, "both", False), (128, "both", False), (256, "both", False)],
        )

    def test_split_block_single_round_keeps_up_k128_and_caps_down_k64(self):
        sep = _load_tuner_sep_module()
        (up_cfg, down_cfg, _, _), calls = self._run_tune(
            sep,
            block_shape=[64, 128],
            w2_block_shape=[128, 64],
            enable_up_tma=False,
        )
        self.assertEqual(calls, [(64, "both", False), (128, "up", False)])
        self.assertEqual(up_cfg["BLOCK_SIZE_K"], 128)
        self.assertNotIn("USE_TMA", up_cfg)
        self.assertEqual(down_cfg["BLOCK_SIZE_K"], 64)
        self.assertTrue(down_cfg["USE_TMA"])

    def test_split_block_two_round_searches_down_k64_and_up_k128(self):
        sep = _load_tuner_sep_module()
        (up_cfg, down_cfg, _, _), calls = self._run_tune(
            sep,
            block_shape=[64, 128],
            w2_block_shape=[128, 64],
            enable_up_tma=True,
        )
        self.assertEqual(
            calls,
            [(64, "down", True), (64, "up", True), (128, "up", True)],
        )
        self.assertEqual(up_cfg["BLOCK_SIZE_K"], 128)
        self.assertFalse(up_cfg["USE_TMA"])
        self.assertEqual(down_cfg["BLOCK_SIZE_K"], 64)
        self.assertTrue(down_cfg["USE_TMA"])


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
