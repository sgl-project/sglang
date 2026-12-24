"""CPU unit tests for shared VLM vision-encoder FP8 quantization resolution."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.environ import envs
from sglang.srt.layers import linear
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.quantization.vision import (
    VISION_ATTN_QKV_MAPPER,
    resolve_vision_quant_config,
)
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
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


def _build_qwen3_block_linears(
    quant_config: Fp8Config, tp_size: int
) -> tuple[
    QKVParallelLinear, RowParallelLinear, ColumnParallelLinear, RowParallelLinear
]:
    group = _fake_group(tp_size)
    with patch.object(linear, "_resolve_linear_group", return_value=group):
        qkv = QKVParallelLinear(
            hidden_size=1152,
            head_size=72,
            total_num_heads=16,
            total_num_kv_heads=16,
            bias=True,
            quant_config=quant_config,
            prefix="model.visual.blocks.0.attn.qkv_proj",
        )
        proj = RowParallelLinear(
            1152,
            1152,
            bias=True,
            quant_config=quant_config,
            prefix="model.visual.blocks.0.attn.proj",
        )
        fc1 = ColumnParallelLinear(
            1152,
            4304,
            bias=True,
            quant_config=quant_config,
            prefix="model.visual.blocks.0.mlp.linear_fc1",
        )
        fc2 = RowParallelLinear(
            4304,
            1152,
            bias=True,
            quant_config=quant_config,
            prefix="model.visual.blocks.0.mlp.linear_fc2",
        )
    return qkv, proj, fc1, fc2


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
        self.assertTrue(resolved.require_online_shape_alignment)
        self.assertFalse(src.require_online_shape_alignment)
        self.assertEqual(src.ignored_layers, ["model.visual.blocks.0.attn.qkv"])
        self.assertIn("model.visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)
        self.assertIn("visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)

    def test_serialized_fp8_gating_and_raw_ignore_key(self):
        # raw HF checkpoints like Qwen/Qwen3.5-*-FP8 use `ignore` rather than
        # `ignored_layers` / `modules_to_not_convert`
        cfg = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignore": _qwen3_5_fp8_ignored_layers(2),
            }
        )
        self.assertIsNone(resolve_vision_quant_config(cfg, allow_serialized_fp8=False))

        resolved = resolve_vision_quant_config(
            cfg,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        self.assertIsInstance(resolved, Fp8Config)
        self.assertFalse(resolved.require_online_shape_alignment)
        self.assertIn("model.visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)
        self.assertIn("model.visual.blocks.1.attn.qkv_proj", resolved.ignored_layers)

    def test_idempotent_after_loader_hf_to_sglang_mapper(self):
        # Qwen2.5-VL and Qwen3-VL apply hf_to_sglang_mapper in model_loader
        # before __init__; bare `attn.qkv` must still skip runtime `attn.qkv_proj`
        # while `attn.qkv_proj` must never become `attn.qkv_proj_proj`
        for mapper in (
            Qwen2_5_VLForConditionalGeneration.hf_to_sglang_mapper,
            Qwen3VLForConditionalGeneration.hf_to_sglang_mapper,
        ):
            with self.subTest(mapper=mapper):
                with envs.SGLANG_FP8_IGNORED_LAYERS.override("attn.qkv"):
                    cfg = Fp8Config(
                        is_checkpoint_fp8_serialized=False,
                        activation_scheme="dynamic",
                        ignored_layers=[
                            "model.visual.blocks.0.attn.qkv",
                            "visual.blocks.0.attn.qkv_proj",
                        ],
                    )
                cfg.apply_weight_name_mapper(mapper)
                resolved = resolve_vision_quant_config(
                    cfg,
                    vision_name_mapper=VISION_ATTN_QKV_MAPPER,
                )
                self.assertIn("attn.qkv_proj", resolved.ignored_layers)
                self.assertIn("visual.blocks.0.attn.qkv_proj", resolved.ignored_layers)
                self.assertTrue(
                    is_layer_skipped(
                        "visual.blocks.3.attn.qkv_proj", resolved.ignored_layers
                    )
                )
                self.assertTrue(
                    is_layer_skipped(
                        "model.visual.blocks.3.attn.qkv_proj", resolved.ignored_layers
                    )
                )
                self.assertFalse(
                    any("qkv_proj_proj" in entry for entry in resolved.ignored_layers)
                )
                self.assertEqual(
                    mapper.apply_list(["attn.qkv", "attn.qkv.weight", "attn.qkv_proj"]),
                    ["attn.qkv_proj", "attn.qkv_proj.weight", "attn.qkv_proj"],
                )

    def test_wildcard_ignored_layers_strip_trailing_star(self):
        cfg = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            ignored_layers=["model.visual.*", "attn.qkv.*"],
        )
        resolved = resolve_vision_quant_config(
            cfg,
            allow_serialized_fp8=True,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
        )
        self.assertIn("model.visual", resolved.ignored_layers)
        self.assertIn("visual", resolved.ignored_layers)
        self.assertIn("attn.qkv_proj", resolved.ignored_layers)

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
        with patch.object(fp8_mod, "_use_marlin_fp8", return_value=False):
            for tp_size, expect_mlp_fp8 in (
                (1, True),
                (2, False),
                (4, False),
                (8, False),
            ):
                with self.subTest(tp_size=tp_size):
                    qkv, proj, fc1, fc2 = _build_qwen3_block_linears(
                        online_cfg, tp_size
                    )
                    self.assertIsInstance(qkv.quant_method, Fp8LinearMethod)
                    self.assertIsInstance(proj.quant_method, Fp8LinearMethod)
                    expected_cls = (
                        Fp8LinearMethod if expect_mlp_fp8 else UnquantizedLinearMethod
                    )
                    self.assertIsInstance(fc1.quant_method, expected_cls)
                    self.assertIsInstance(fc2.quant_method, expected_cls)

    def test_marlin_shape_alignment_keeps_unaligned_vision_shards_bf16(self):
        # on A100 (or SGLANG_FORCE_FP8_MARLIN=1), channelwise FP8 Marlin
        # supports (K % 128, N % 64) and (K % 64, N % 128) tiles:
        # - TP=1: qkv (1152, 3456) and proj (1152, 1152) stay FP8; fc1/fc2 (4304) stay BF16
        # - TP=2: qkv (1152, 1728) and proj (576, 1152, 64x128 tile) stay FP8; fc1/fc2 stay BF16
        # - TP=4: qkv (1152, 864) and proj (288, 1152) fail both tiles and stay BF16
        for mode in ("auto_a100", "force_env"):
            with self.subTest(mode=mode):
                online_cfg = resolve_vision_quant_config(
                    Fp8Config(
                        is_checkpoint_fp8_serialized=False, activation_scheme="dynamic"
                    )
                )
                with (
                    patch.object(fp8_mod, "_is_cuda", True),
                    patch.object(
                        fp8_mod,
                        "can_auto_enable_marlin_fp8",
                        return_value=(mode == "auto_a100"),
                    ),
                    envs.SGLANG_FORCE_FP8_MARLIN.override(mode == "force_env"),
                    self.assertLogs(fp8_mod.logger, level="INFO") as logs,
                ):
                    qkv1, proj1, fc1_1, fc2_1 = _build_qwen3_block_linears(
                        online_cfg, tp_size=1
                    )
                    self.assertIsInstance(qkv1.quant_method, Fp8LinearMethod)
                    self.assertIsInstance(proj1.quant_method, Fp8LinearMethod)
                    self.assertIsInstance(fc1_1.quant_method, UnquantizedLinearMethod)
                    self.assertIsInstance(fc2_1.quant_method, UnquantizedLinearMethod)

                    qkv2, proj2, fc1_2, fc2_2 = _build_qwen3_block_linears(
                        online_cfg, tp_size=2
                    )
                    self.assertIsInstance(qkv2.quant_method, Fp8LinearMethod)
                    self.assertIsInstance(proj2.quant_method, Fp8LinearMethod)
                    self.assertIsInstance(fc1_2.quant_method, UnquantizedLinearMethod)
                    self.assertIsInstance(fc2_2.quant_method, UnquantizedLinearMethod)

                    qkv4, proj4, fc1_4, fc2_4 = _build_qwen3_block_linears(
                        online_cfg, tp_size=4
                    )
                    self.assertIsInstance(qkv4.quant_method, UnquantizedLinearMethod)
                    self.assertIsInstance(proj4.quant_method, UnquantizedLinearMethod)
                    self.assertIsInstance(fc1_4.quant_method, UnquantizedLinearMethod)
                    self.assertIsInstance(fc2_4.quant_method, UnquantizedLinearMethod)

                fallback_logs = [
                    msg for msg in logs.output if "Keeping unaligned layer" in msg
                ]
                self.assertEqual(len(fallback_logs), 1)
                self.assertIn("local K=1152, N=4304", fallback_logs[0])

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

    def tearDown(self):
        torch.set_default_dtype(self.old_dtype)
        super().tearDown()

    @staticmethod
    def _vision_config(
        *, hidden_size: int = 64, intermediate_size: int = 128, num_heads: int = 4
    ) -> Qwen3VLVisionConfig:
        return Qwen3VLVisionConfig(
            depth=2,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=num_heads,
            out_hidden_size=hidden_size,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            num_position_embeddings=64,
            deepstack_visual_indexes=[0],
        )

    def _build_vision(
        self,
        quant_config,
        *,
        allow_serialized_fp8: bool = False,
        tp_size: int = 1,
        vision_config: Qwen3VLVisionConfig | None = None,
    ) -> Qwen3VLMoeVisionModel:
        group = _fake_group(tp_size)
        vision_qcfg = resolve_vision_quant_config(
            quant_config,
            allow_serialized_fp8=allow_serialized_fp8,
            vision_name_mapper=VISION_ATTN_QKV_MAPPER,
            preserved_types=(ModelSlimConfig,),
            preserved_name_mapper=Qwen3VLForConditionalGeneration.hf_to_sglang_mapper,
        )
        with (
            get_parallel().override(
                tp_size=tp_size,
                tp_rank=0,
                tp_group=group,
                attn_tp_size=tp_size,
                attn_tp_rank=0,
                attn_tp_group=group,
                moe_tp_size=tp_size,
                moe_tp_rank=0,
                moe_tp_group=group,
                pp_size=1,
                pp_rank=0,
                pp_group=_fake_group(1),
            ),
            get_mm().override(mm_attention_backend="sdpa"),
            patch.object(linear, "_resolve_linear_group", return_value=group),
            patch.object(
                rope_base, "_is_cpu", rope_base._is_cpu or not torch.cuda.is_available()
            ),
        ):
            return Qwen3VLMoeVisionModel(
                vision_config or self._vision_config(),
                quant_config=vision_qcfg,
                prefix="model.visual",
                use_data_parallel=False,
            )

    def test_online_fp8_quantizes_expected_vision_linears_only(self):
        with patch.object(fp8_mod, "_use_marlin_fp8", return_value=False):
            vit = self._build_vision(
                Fp8Config(
                    is_checkpoint_fp8_serialized=False, activation_scheme="dynamic"
                )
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

    def test_raw_serialized_fp8_ignore_and_text_only_configs_load_bf16_vit_at_tp2(self):
        # tests raw HF `quantization_config` dicts through Fp8Config.from_config
        # at TP=2 with real Qwen3-VL hidden_size=1152 (576-row QKV shard, which
        # fails 128-wide block validation if quantized) plus BF16 weight loading
        tp2_cfg = self._vision_config(
            hidden_size=1152, intermediate_size=4304, num_heads=16
        )
        # unsharded TP=1 BF16 reference supplies full checkpoint weights
        ref_vit = self._build_vision(None, tp_size=1, vision_config=tp2_cfg)
        ckpt_weights = [
            (k, torch.zeros_like(v)) for k, v in ref_vit.state_dict().items()
        ]
        raw_configs = {
            "qwen3_5_ignore": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignore": _qwen3_5_fp8_ignored_layers(2)
                + [
                    "model.visual.deepstack_merger_list.0.linear_fc1",
                    "model.visual.deepstack_merger_list.0.linear_fc2",
                ],
            },
            "text_only_fp8": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignore": ["lm_head"],
            },
        }
        for case_name, raw_cfg in raw_configs.items():
            with self.subTest(case=case_name):
                qcfg = Fp8Config.from_config(raw_cfg)
                vit = self._build_vision(
                    qcfg,
                    allow_serialized_fp8=False,
                    tp_size=2,
                    vision_config=tp2_cfg,
                )
                for blk in vit.blocks:
                    self.assertIsInstance(
                        blk.attn.qkv_proj.quant_method, UnquantizedLinearMethod
                    )
                    self.assertIsInstance(
                        blk.attn.proj.quant_method, UnquantizedLinearMethod
                    )
                    self.assertIsInstance(
                        blk.mlp.linear_fc1.quant_method, UnquantizedLinearMethod
                    )
                    self.assertIsInstance(
                        blk.mlp.linear_fc2.quant_method, UnquantizedLinearMethod
                    )
                self.assertFalse(
                    any("weight_scale" in name for name, _ in vit.named_parameters())
                )
                loaded = vit.load_weights(ckpt_weights)
                self.assertEqual(loaded, set(dict(vit.named_parameters()).keys()))
                for _, param in vit.named_parameters():
                    self.assertEqual(param.dtype, torch.bfloat16)

    def test_serialized_fp8_ignore_skips_ignored_vision_layers_when_forwarded(self):
        # models that forward serialized FP8 (Qwen2/2.5-VL, GLM4V/5/OCR) must
        # honor raw `ignore` entries parsed by Fp8Config.from_config
        ignored = _qwen3_5_fp8_ignored_layers(2) + [
            "model.visual.deepstack_merger_list.0.linear_fc1",
            "model.visual.deepstack_merger_list.0.linear_fc2",
        ]
        cfg = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "ignore": ignored,
            }
        )
        vit = self._build_vision(cfg, allow_serialized_fp8=True)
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
        self.assertFalse(
            any("weight_scale" in name for name, _ in vit.named_parameters())
        )

        cfg_quant = Fp8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "ignore": ["lm_head"],
            }
        )
        vit_quant = self._build_vision(cfg_quant, allow_serialized_fp8=True)
        self.assertIsInstance(
            vit_quant.blocks[0].attn.qkv_proj.quant_method, Fp8LinearMethod
        )
        self.assertEqual(
            vit_quant.blocks[0].attn.qkv_proj.weight.dtype, torch.float8_e4m3fn
        )
        self.assertIn(
            "blocks.0.attn.qkv_proj.weight_scale",
            dict(vit_quant.named_parameters()),
        )


if __name__ == "__main__":
    unittest.main()
