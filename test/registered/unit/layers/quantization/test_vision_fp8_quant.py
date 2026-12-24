"""Unit tests for shared VLM vision-encoder FP8 quantization resolution."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.layers import linear
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import cutlass_fp8_supported
from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.vision import (
    VISION_ATTN_QKV_MAPPER,
    resolve_vision_quant_config,
)
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeVisionModel,
)
from sglang.srt.runtime_context import get_mm, get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _fake_group(world_size: int, rank: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world_size,
        rank_in_group=rank,
        is_first_rank=rank == 0,
        is_last_rank=rank == world_size - 1,
    )


def _qwen3_5_fp8_ignored_layers(num_blocks: int) -> list[str]:
    # mirrors Qwen/Qwen3.5-*-FP8 config.json: lists HF `attn.qkv` without
    # `attn.qkv_proj` or a top-level `visual` entry
    raw = [
        "model.visual.patch_embed.proj",
        "model.visual.pos_embed",
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
    ]
    for idx in range(num_blocks):
        raw.extend(
            [
                f"model.visual.blocks.{idx}.attn.qkv",
                f"model.visual.blocks.{idx}.attn.proj",
                f"model.visual.blocks.{idx}.mlp.linear_fc1",
                f"model.visual.blocks.{idx}.mlp.linear_fc2",
            ]
        )
    return raw


class _HybridFp8Subclass(Fp8Config):
    pass


class TestResolveVisionQuantConfig(CustomTestCase):
    def test_none_returns_none(self):
        self.assertIsNone(resolve_vision_quant_config(None))

    def test_online_fp8_sets_alignment_guard_without_mutating_source(self):
        src = Fp8Config(
            is_checkpoint_fp8_serialized=False,
            activation_scheme="dynamic",
            ignored_layers=["model.visual.blocks.0.attn.qkv"],
        )
        resolved = resolve_vision_quant_config(
            src,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        self.assertIsInstance(resolved, Fp8Config)
        self.assertIsNot(resolved, src)
        self.assertTrue(resolved.require_online_alignment_16)
        self.assertFalse(src.require_online_alignment_16)
        self.assertEqual(src.ignored_layers, ["model.visual.blocks.0.attn.qkv"])
        self.assertIn("model.visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)
        self.assertIn("visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)

    def test_serialized_fp8_gating(self):
        cfg = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignored_layers": _qwen3_5_fp8_ignored_layers(2),
            }
        )
        self.assertIsNone(resolve_vision_quant_config(cfg, allow_serialized_fp8=False))

        resolved = resolve_vision_quant_config(
            cfg,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        self.assertIsInstance(resolved, Fp8Config)
        self.assertFalse(resolved.require_online_alignment_16)
        self.assertIn("model.visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)
        self.assertIn("model.visual.blocks.1.attn.qkv_proj", resolved.ignored_layers)

    def test_idempotent_after_loader_hf_to_sglang_mapper(self):
        # Qwen3-VL applies hf_to_sglang_mapper in model_loader before __init__;
        # vision resolution must not turn attn.qkv_proj into attn.qkv_proj_proj
        cfg = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignored_layers": [
                    "model.visual.blocks.0.attn.qkv",
                    "visual.blocks.0.attn.qkv_proj",
                ],
            }
        )
        cfg.apply_weight_name_mapper(
            Qwen3VLForConditionalGeneration.hf_to_sglang_mapper
        )
        resolved = resolve_vision_quant_config(
            cfg,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        self.assertIn("visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)
        self.assertFalse(
            any("qkv_proj_proj" in entry for entry in resolved.ignored_layers)
        )

    def test_wildcard_ignored_layers_strip_trailing_star(self):
        cfg = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            ignored_layers=["model.visual.*"],
        )
        resolved = resolve_vision_quant_config(
            cfg,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        self.assertIn("model.visual", resolved.ignored_layers)

    def test_mxfp8_and_fp8_subclasses_respect_pass_through(self):
        mxfp8 = Fp8Config(use_mxfp8=True, is_checkpoint_fp8_serialized=False)
        self.assertIsNone(resolve_vision_quant_config(mxfp8))
        self.assertIs(
            resolve_vision_quant_config(mxfp8, pass_through_other=True), mxfp8
        )

        hybrid = _HybridFp8Subclass(is_checkpoint_fp8_serialized=True)
        self.assertIsNone(
            resolve_vision_quant_config(hybrid, allow_serialized_fp8=True)
        )
        self.assertIs(
            resolve_vision_quant_config(
                hybrid, allow_serialized_fp8=True, pass_through_other=True
            ),
            hybrid,
        )

    def test_modelslim_preserved_and_mapped(self):
        ms = ModelSlimConfig(
            {
                "model.visual.blocks.0.attn.qkv.weight": "W8A8_DYNAMIC",
            }
        )
        resolved = resolve_vision_quant_config(
            ms,
            preserved_types=(ModelSlimConfig,),
            preserved_name_mapper=Qwen3VLForConditionalGeneration.hf_to_sglang_mapper,
        )
        self.assertIsInstance(resolved, ModelSlimConfig)
        self.assertIsNot(resolved, ms)
        self.assertIn(
            "visual.blocks.0.attn.qkv_proj.weight", resolved.quant_description
        )
        self.assertNotIn("visual.blocks.0.attn.qkv_proj.weight", ms.quant_description)


class TestOnlineFp8AlignmentGuard(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)

    def tearDown(self):
        torch.set_default_dtype(self.old_dtype)
        super().tearDown()

    def test_qwen3_vl_mlp_tp_alignment(self):
        # Qwen3-VL / Qwen3.5 / Qwen3.6 ViT: hidden=1152, intermediate=4304
        # TP=1 -> (1152, 4304) aligned; TP=2/4/8 -> 2152/1076/538 unaligned
        online_cfg = resolve_vision_quant_config(
            Fp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic")
        )
        for tp_size, expect_mlp_fp8 in ((1, True), (2, False), (4, False), (8, False)):
            with self.subTest(tp_size=tp_size):
                group = _fake_group(tp_size)
                with patch.object(linear, "_resolve_linear_group", return_value=group):
                    qkv = QKVParallelLinear(
                        hidden_size=1152,
                        head_size=72,
                        total_num_heads=16,
                        total_num_kv_heads=16,
                        bias=True,
                        quant_config=online_cfg,
                        prefix="model.visual.blocks.0.attn.qkv_proj",
                    )
                    proj = RowParallelLinear(
                        1152,
                        1152,
                        bias=True,
                        quant_config=online_cfg,
                        prefix="model.visual.blocks.0.attn.proj",
                    )
                    fc1 = ColumnParallelLinear(
                        1152,
                        4304,
                        bias=True,
                        quant_config=online_cfg,
                        prefix="model.visual.blocks.0.mlp.linear_fc1",
                    )
                    fc2 = RowParallelLinear(
                        4304,
                        1152,
                        bias=True,
                        quant_config=online_cfg,
                        prefix="model.visual.blocks.0.mlp.linear_fc2",
                    )
                self.assertIsInstance(qkv.quant_method, Fp8LinearMethod)
                self.assertIsInstance(proj.quant_method, Fp8LinearMethod)
                expected_cls = (
                    Fp8LinearMethod if expect_mlp_fp8 else UnquantizedLinearMethod
                )
                self.assertIsInstance(fc1.quant_method, expected_cls)
                self.assertIsInstance(fc2.quant_method, expected_cls)

    def test_default_fp8_config_keeps_small_dims_quantized(self):
        default_cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
        with patch.object(linear, "_resolve_linear_group", return_value=_fake_group(1)):
            lin = ReplicatedLinear(8, 8, bias=False, quant_config=default_cfg)
        self.assertIsInstance(lin.quant_method, Fp8LinearMethod)


class TestQwen3VLMoeVisionModelFp8(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.group = _fake_group(1)

    def tearDown(self):
        torch.set_default_dtype(self.old_dtype)
        super().tearDown()

    @staticmethod
    def _small_vision_config() -> Qwen3VLVisionConfig:
        return Qwen3VLVisionConfig(
            depth=2,
            hidden_size=64,
            intermediate_size=128,
            num_heads=4,
            out_hidden_size=64,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
        )

    def _build_vision(self, quant_config):
        vision_qcfg = resolve_vision_quant_config(
            quant_config,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
            preserved_types=(ModelSlimConfig,),
            preserved_name_mapper=Qwen3VLForConditionalGeneration.hf_to_sglang_mapper,
        )
        with (
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=self.group,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=self.group,
                pp_size=1,
                pp_rank=0,
                pp_group=self.group,
            ),
            get_mm().override(mm_attention_backend="sdpa"),
            patch.object(linear, "_resolve_linear_group", return_value=self.group),
            patch.object(
                rope_base, "_is_cpu", rope_base._is_cpu or not torch.cuda.is_available()
            ),
        ):
            return Qwen3VLMoeVisionModel(
                self._small_vision_config(),
                quant_config=vision_qcfg,
                prefix="model.visual",
                use_data_parallel=False,
            )

    def test_online_fp8_quantizes_expected_vision_linears_only(self):
        vit = self._build_vision(
            Fp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic")
        )
        self.assertEqual(vit.dtype, torch.bfloat16)
        self.assertEqual(vit.patch_embed.proj.weight.dtype, torch.bfloat16)
        self.assertEqual(vit.pos_embed.weight.dtype, torch.bfloat16)
        for blk in vit.blocks:
            self.assertIsInstance(blk.attn.qkv_proj.quant_method, Fp8LinearMethod)
            self.assertIsInstance(blk.attn.proj.quant_method, Fp8LinearMethod)
            self.assertIsInstance(blk.mlp.linear_fc1.quant_method, Fp8LinearMethod)
            self.assertIsInstance(blk.mlp.linear_fc2.quant_method, Fp8LinearMethod)
        self.assertIsInstance(vit.merger.linear_fc1.quant_method, Fp8LinearMethod)
        self.assertIsInstance(vit.merger.linear_fc2.quant_method, Fp8LinearMethod)
        self.assertIsInstance(
            vit.deepstack_merger_list[0].linear_fc1.quant_method, Fp8LinearMethod
        )
        self.assertIsInstance(
            vit.deepstack_merger_list[0].linear_fc2.quant_method, Fp8LinearMethod
        )

    def test_serialized_fp8_with_qwen3_5_ignored_layers_keeps_vit_bf16(self):
        ignored = _qwen3_5_fp8_ignored_layers(2) + [
            "model.visual.deepstack_merger_list.0.linear_fc1",
            "model.visual.deepstack_merger_list.0.linear_fc2",
        ]
        cfg = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignored_layers": ignored,
            }
        )
        vit = self._build_vision(cfg)
        for blk in vit.blocks:
            self.assertIsInstance(
                blk.attn.qkv_proj.quant_method, UnquantizedLinearMethod
            )
            self.assertIsInstance(blk.attn.proj.quant_method, UnquantizedLinearMethod)
            self.assertIsInstance(
                blk.mlp.linear_fc1.quant_method, UnquantizedLinearMethod
            )
            self.assertIsInstance(
                blk.mlp.linear_fc2.quant_method, UnquantizedLinearMethod
            )
        self.assertIsInstance(
            vit.merger.linear_fc1.quant_method, UnquantizedLinearMethod
        )
        self.assertIsInstance(
            vit.merger.linear_fc2.quant_method, UnquantizedLinearMethod
        )
        self.assertFalse(
            any("weight_scale" in name for name, _ in vit.named_parameters())
        )

    def test_serialized_fp8_without_visual_ignore_creates_fp8_params(self):
        cfg = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignored_layers": ["lm_head"],
            }
        )
        vit = self._build_vision(cfg)
        self.assertIsInstance(vit.blocks[0].attn.qkv_proj.quant_method, Fp8LinearMethod)
        self.assertEqual(vit.blocks[0].attn.qkv_proj.weight.dtype, torch.float8_e4m3fn)
        self.assertIn(
            "blocks.0.attn.qkv_proj.weight_scale",
            dict(vit.named_parameters()),
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and cutlass_fp8_supported(),
        "requires CUDA GPU with CUTLASS FP8 support",
    )
    def test_cuda_online_fp8_vit_forward_matches_bf16(self):
        torch.manual_seed(0)
        vit_bf16 = self._build_vision(None).to("cuda").eval()
        with torch.no_grad():
            for name, param in vit_bf16.named_parameters():
                if name.endswith(".bias"):
                    param.zero_()
                elif "norm" in name:
                    param.fill_(1.0)
                else:
                    param.normal_(0.0, 0.02)
        vit_fp8 = (
            self._build_vision(
                Fp8Config(
                    is_checkpoint_fp8_serialized=False, activation_scheme="dynamic"
                )
            )
            .to("cuda")
            .eval()
        )
        vit_fp8.load_state_dict(vit_bf16.state_dict(), strict=True)
        for mod in vit_fp8.modules():
            if isinstance(mod, LinearBase) and mod.quant_method is not None:
                mod.quant_method.process_weights_after_loading(mod)

        grid = torch.tensor([[1, 4, 4]], dtype=torch.long, device="cuda")
        pv = torch.randn(16, 3 * 2 * 16 * 16, dtype=torch.bfloat16, device="cuda")
        with (
            torch.inference_mode(),
            get_parallel().override(tp_size=1, tp_rank=0, tp_group=self.group),
            get_mm().override(mm_attention_backend="sdpa"),
        ):
            y_bf16 = vit_bf16(pv, grid_thw=grid)
            y_fp8 = vit_fp8(pv, grid_thw=grid)
        self.assertEqual(y_fp8.shape, y_bf16.shape)
        self.assertEqual(y_fp8.dtype, torch.bfloat16)
        cos = F.cosine_similarity(y_bf16.float(), y_fp8.float(), dim=-1).mean().item()
        self.assertGreater(cos, 0.99)


if __name__ == "__main__":
    unittest.main()
