"""Unit tests for DeepSeek-V4.1 encoder disaggregation (EPD)."""

import asyncio
import os
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

import sglang.srt.models.deepseek_v4 as dsv4
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_encoder_disaggregation
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
)
from sglang.srt.disaggregation.encoder.server import (
    EncodeContext,
    InternalError,
    MMEncoder,
    _normalize_encoder_embeddings,
)
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    image_token_types,
    num_image_tokens,
)
from sglang.srt.multimodal.encoder_preprocessing import (
    EncoderPreprocessOutput,
    resolve_encoder_media_processor_config,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _make_v41_config(
    *,
    encoder_only: bool = False,
    language_only: bool = False,
    language_model_only: bool = False,
    vision_n_layers: int = 1,
    hidden_size: int = 16,
    vision_dim: int = 16,
    vision_n_heads: int = 2,
    vision_inter_dim: int = 16,
    vision_patch_size: int = 4,
    vision_downsample_ratio: int = 3,
    image_token_id: int = 129264,
    model_type: str = "deepseek_v41",
):
    return SimpleNamespace(
        model_type=model_type,
        architectures=["DeepseekV4ForCausalLM"],
        hidden_size=hidden_size,
        num_hidden_layers=2,
        n_routed_experts=4,
        n_shared_experts=1,
        q_lora_rank=8,
        vocab_size=256,
        tie_word_embeddings=False,
        vision_n_layers=vision_n_layers,
        vision_dim=vision_dim,
        vision_n_heads=vision_n_heads,
        vision_inter_dim=vision_inter_dim,
        vision_patch_size=vision_patch_size,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=vision_downsample_ratio,
        vision_max_n_token=64,
        vision_min_pixels=16,
        vision_max_wh_ratio=None,
        image_token_id=image_token_id,
        encoder_only=encoder_only,
        language_only=language_only,
        language_model_only=language_model_only,
    )


class _TestDeepseekV41ImageProcessor(DeepseekV41ImageProcessor):
    def __init__(self, image_token_id: int = 129264, downsample_ratio: int = 3):
        self.image_token_id = image_token_id
        self.hf_config = SimpleNamespace(
            image_token_id=image_token_id,
            vision_downsample_ratio=downsample_ratio,
        )
        self._processor = SimpleNamespace(
            encode=lambda text: [
                image_token_id if tok == "<image>" else (10 + idx)
                for idx, tok in enumerate(text.split())
            ]
        )


class _TestMMEncoder(MMEncoder):
    def __init__(self):
        self.model_type = "deepseek_v41"
        self.cache_namespace = "sha256:" + "0" * 64
        self.mm_cache = MagicMock()
        self.mm_cache_lock = asyncio.Lock()


class _TestEncoderPreprocessor(EncoderPreprocessor):
    def __init__(self, hf_config):
        self.model_type = "deepseek_v41"
        self.model_config = SimpleNamespace(hf_config=hf_config)
        self.image_processor = None


def _make_processor(image_token_id: int = 129264, downsample_ratio: int = 3):
    return _TestDeepseekV41ImageProcessor(
        image_token_id=image_token_id,
        downsample_ratio=downsample_ratio,
    )


def _fake_parallel():
    return SimpleNamespace(
        tp_size=1,
        attn_cp_size=1,
        pp_group=SimpleNamespace(world_size=1, is_first_rank=True, is_last_rank=True),
        enable_dp_lm_head=False,
    )


class TestDeepseekV41EncoderDisaggregationHook(CustomTestCase):
    def _run_hook(
        self,
        *,
        encoder_only: bool = False,
        language_only: bool = False,
        enable_adaptive_dispatch_to_encoder: bool = False,
        model_type: str = "deepseek_v41",
        vision_n_layers: int = 32,
    ):
        cfg = SimpleNamespace(
            enable_prefix_mm_cache=False,
            encoder_only=encoder_only,
            language_only=language_only,
            language_model_only=False,
            enable_token_space_processor=False,
            disaggregation_mode="null",
            encoder_urls=[],
            disaggregation_transfer_backend="mooncake",
            encoder_transfer_backend="mooncake",
            disaggregation_ib_device=None,
            tp_size=1,
            attn_dp_size=1,
            enable_adaptive_dispatch_to_encoder=enable_adaptive_dispatch_to_encoder,
        )
        hf_config = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            model_type=model_type,
            vision_n_layers=vision_n_layers,
        )
        with (
            patch(
                "sglang.srt.arg_groups.pd_disaggregation_hook.resolving_view",
                return_value=cfg,
            ),
            patch(
                "sglang.srt.arg_groups.pd_disaggregation_hook.model_config_of",
                return_value=SimpleNamespace(hf_config=hf_config),
            ),
            patch(
                "sglang.srt.arg_groups.pd_disaggregation_hook.declare_resolution",
            ),
            patch(
                "sglang.srt.arg_groups.model_hook.handle_language_model_only",
            ),
            patch(
                "sglang.srt.arg_groups.validation_hook.validate_ib_devices",
                return_value=None,
            ),
        ):
            handle_encoder_disaggregation(SimpleNamespace())

    def test_accepts_deepseek_v41_encoder_and_language_only(self):
        self._run_hook(encoder_only=True)
        self._run_hook(language_only=True)

    def test_rejects_text_only_deepseek_v4(self):
        with self.assertRaisesRegex(ValueError, "vision-enabled DeepSeek-V4.1"):
            self._run_hook(
                encoder_only=True, model_type="deepseek_v4", vision_n_layers=0
            )
        with self.assertRaisesRegex(ValueError, "vision-enabled DeepSeek-V4.1"):
            self._run_hook(
                language_only=True, model_type="deepseek_v41", vision_n_layers=0
            )

    def test_rejects_adaptive_dispatch_on_language_only(self):
        with self.assertRaisesRegex(
            ValueError, "--enable-adaptive-dispatch-to-encoder is not supported"
        ):
            self._run_hook(
                language_only=True,
                enable_adaptive_dispatch_to_encoder=True,
            )


def _build_encoder_only_model(config=None, mm_enable_dp_encoder: bool = False):
    config = config or _make_v41_config(encoder_only=True)
    fake_vit = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False))
    fake_vit.patch_embed = torch.nn.Module()
    fake_vit.patch_embed.proj = torch.nn.Linear(3 * 16, config.vision_dim)
    fake_vit.blocks = torch.nn.ModuleList([torch.nn.Module()])
    fake_vit.blocks[0].attn = torch.nn.Module()
    fake_vit.blocks[0].attn.qkv_proj = torch.nn.Linear(
        config.vision_dim, 3 * config.vision_dim, bias=False
    )
    fake_vit.blocks[0].attn.proj = torch.nn.Linear(
        config.vision_dim, config.vision_dim, bias=False
    )
    fake_aligner = torch.nn.Linear(config.vision_dim, config.hidden_size)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(
                dsv4,
                "get_mm",
                return_value=SimpleNamespace(mm_enable_dp_encoder=mm_enable_dp_encoder),
            ),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            patch.object(dsv4, "ViT", return_value=fake_vit),
            patch.object(dsv4, "Aligner", return_value=fake_aligner),
            patch.object(
                dsv4,
                "DeepseekV4Model",
                side_effect=AssertionError("LM must not be built in encoder_only"),
            ),
        ):
            return dsv4.DeepseekV4ForCausalLM(config)
    finally:
        torch.set_default_dtype(prev_dtype)


class TestDeepseekV41ModelEPD(CustomTestCase):
    def _build_encoder_only_model(
        self, config=None, mm_enable_dp_encoder: bool = False
    ):
        return _build_encoder_only_model(
            config, mm_enable_dp_encoder=mm_enable_dp_encoder
        )

    def test_encoder_only_init_and_lifecycle_guards(self):
        model = self._build_encoder_only_model()
        self.assertIsNotNone(model.vision)
        self.assertIsNotNone(model.aligner)
        self.assertFalse(model.use_data_parallel)
        self.assertTrue(
            self._build_encoder_only_model(mm_enable_dp_encoder=True).use_data_parallel
        )
        self.assertIsNone(model.model)
        self.assertIsNone(model.lm_head)
        self.assertIsNone(model.logits_processor)
        self.assertEqual(model.start_layer, 0)
        self.assertEqual(model.end_layer, 0)
        self.assertEqual(next(model.parameters()).dtype, torch.bfloat16)
        self.assertTrue(
            resolve_encoder_media_processor_config(model).preprocess_off_event_loop
        )
        self.assertFalse(model.wants_prefill_autotune())
        self.assertEqual(model.autotune_prefill_kernels(8, dtype=torch.bfloat16), 0)
        model.post_load_weights()
        model.precompile_kernels_after_loading()
        with self.assertRaises(RuntimeError):
            model.forward(
                torch.zeros(1, dtype=torch.long), torch.zeros(1), SimpleNamespace()
            )
        with self.assertRaises(AttributeError):
            model.get_input_embeddings()
        with self.assertRaises(AttributeError):
            model.get_embed_and_head()

    def test_encoder_only_rejects_text_only_config(self):
        cfg = _make_v41_config(encoder_only=True, vision_n_layers=0)
        with (
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            self.assertRaisesRegex(ValueError, "--encoder-only requires"),
        ):
            dsv4.DeepseekV4ForCausalLM(cfg)

    def test_encoder_only_shard_filter_and_load_weights(self):
        model = self._build_encoder_only_model()
        self.assertFalse(
            model.is_unused_checkpoint_weight("vision.patch_embed.proj.weight")
        )
        self.assertFalse(model.is_unused_checkpoint_weight("aligner.weight"))
        self.assertFalse(model.is_unused_checkpoint_weight("image_start"))
        self.assertFalse(model.is_unused_checkpoint_weight("image_end"))
        self.assertFalse(model.is_unused_checkpoint_weight("image_newline"))
        self.assertTrue(model.is_unused_checkpoint_weight("embed.weight"))
        self.assertTrue(model.is_unused_checkpoint_weight("layers.0.attn.wo_a.weight"))
        self.assertTrue(
            model.is_unused_checkpoint_weight("layers.1.engram.table.weight")
        )

        qkv = torch.full_like(model.vision.blocks[0].attn.qkv_proj.weight, 2.0)
        wo = torch.full_like(model.vision.blocks[0].attn.proj.weight, 3.0)
        img_start = torch.full_like(model.image_start, 5.0)
        weights = [
            # LLM FP8 / unmapped weights must be ignored cleanly.
            ("layers.0.attn.wo_a.weight", torch.zeros(4, 4, dtype=torch.bfloat16)),
            ("embed.weight", torch.zeros(4, 4, dtype=torch.bfloat16)),
            ("vision.blocks.0.attn.wqkv.weight", qkv),
            ("vision.blocks.0.attn.wo.weight", wo),
            ("image_start", img_start),
        ]
        model.load_weights(weights)
        torch.testing.assert_close(model.vision.blocks[0].attn.qkv_proj.weight, qkv)
        torch.testing.assert_close(model.vision.blocks[0].attn.proj.weight, wo)
        torch.testing.assert_close(model.image_start, img_start)

        # Verify DefaultModelLoader skips non-vision safetensors shards end-to-end.
        with tempfile.TemporaryDirectory() as tmpdir:
            s_vit = os.path.join(tmpdir, "model-00001.safetensors")
            s_img = os.path.join(tmpdir, "model-00002.safetensors")
            s_llm = os.path.join(tmpdir, "model-00003.safetensors")
            save_file({"vision.patch_embed.proj.weight": torch.zeros(2, 2)}, s_vit)
            save_file(
                {"embed.weight": torch.zeros(2, 2), "image_start": torch.zeros(2)},
                s_img,
            )
            save_file({"layers.0.attn.wo_a.weight": torch.zeros(2, 2)}, s_llm)

            loader = DefaultModelLoader(LoadConfig())
            src = DefaultModelLoader.Source.init_new(
                SimpleNamespace(model_path=tmpdir, revision=None), model
            )
            selected = loader._select_safetensors_files(src, [s_vit, s_img, s_llm])
            self.assertEqual(selected, [s_vit, s_img])

    def test_language_only_skips_vision_but_keeps_vl_bias_and_mm_injection(self):
        cfg = _make_v41_config(language_only=True)
        dummy_lm = torch.nn.Module()
        dummy_lm.start_layer = 0
        dummy_lm.end_layer = 1
        dummy_lm.layers = torch.nn.ModuleList([torch.nn.Module()])
        dummy_lm.layers[0].mlp = torch.nn.Module()
        dummy_lm.layers[0].mlp.gate = torch.nn.Module()
        dummy_lm.layers[0].mlp.gate.e_score_correction_bias_vl = torch.nn.Parameter(
            torch.zeros(4)
        )
        dummy_lm.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        dummy_lm.get_input_embeddings = lambda: dummy_lm.embed_tokens

        patches = [
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(dsv4, "_v41_vision_a2a_supported", return_value=True),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            patch.object(dsv4, "DeepseekV4Model", return_value=dummy_lm),
            patch.object(dsv4, "ParallelLMHead", return_value=torch.nn.Linear(16, 256)),
            patch.object(dsv4, "LogitsProcessor", return_value=torch.nn.Identity()),
            patch.object(
                dsv4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(init_context=lambda *a, **kw: None),
            ),
            patch.object(
                dsv4,
                "ViT",
                side_effect=AssertionError("ViT must not be built in language_only"),
            ),
        ]
        if hasattr(dsv4, "lm_head_vp_group"):
            patches.append(patch.object(dsv4, "lm_head_vp_group", return_value=None))
        with ExitStack() as stack:
            for ctx_mgr in patches:
                stack.enter_context(ctx_mgr)
            model = dsv4.DeepseekV4ForCausalLM(cfg)

        self.assertIsNone(model.vision)
        self.assertTrue(
            model.is_unused_checkpoint_weight("vision.patch_embed.proj.weight")
        )
        self.assertTrue(model.is_unused_checkpoint_weight("aligner.w1.weight"))
        self.assertTrue(model.is_unused_checkpoint_weight("image_start"))
        self.assertFalse(
            model.is_unused_checkpoint_weight(
                "layers.0.ffn.gate.e_score_correction_bias_vl"
            )
        )

        # Vision tower absent -> get_image_feature must raise clearly.
        with self.assertRaises(RuntimeError):
            model.get_image_feature([])

        # load_weights skips vision.* but loads .gate.e_score_correction_bias_vl.
        vl_bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
        with (
            patch.object(model, "post_load_weights"),
            patch.object(model, "_prewarm_mhc_kernels"),
        ):
            model.load_weights(
                [
                    ("vision.patch_embed.proj.weight", torch.ones(4, 4)),
                    ("aligner.w1.weight", torch.ones(4, 4)),
                    ("image_start", torch.ones(16)),
                    ("layers.0.ffn.gate.bias_vl", vl_bias),
                ]
            )
        torch.testing.assert_close(
            model.model.layers[0].mlp.gate.e_score_correction_bias_vl, vl_bias
        )

        # prepare_language_model_inputs injects precomputed embeddings AND remaps pad IDs.
        pad_id = MM_PAD_SHIFT_VALUE + 7
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(1, 2)],
            precomputed_embeddings=torch.full((2, cfg.hidden_size), 9.0),
            pad_value=pad_id,
            pad_values=(pad_id,),
            model_specific_data={"n_vit_h": 1, "n_vit_w": 1},
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mm_inputs=[
                MultimodalInputs(mm_items=[item], im_token_id=cfg.image_token_id)
            ],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[4],
            rids=["req-1"],
            mm_input_embeds=None,
        )
        ids = torch.tensor([5, pad_id, pad_id, 8], dtype=torch.long)
        remapped_ids, embeds = model.prepare_language_model_inputs(ids, batch)
        torch.testing.assert_close(
            remapped_ids,
            torch.tensor(
                [5, cfg.image_token_id, cfg.image_token_id, 8], dtype=torch.long
            ),
        )
        self.assertIsNotNone(embeds)
        torch.testing.assert_close(embeds[1:3], torch.full((2, cfg.hidden_size), 9.0))
        # Original scheduler IDs stay intact.
        self.assertEqual(ids[1].item(), pad_id)

        # Decode mode skips both embedding injection and remapping.
        decode_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            mm_inputs=None,
        )
        dec_ids = torch.tensor([5, 6], dtype=torch.long)
        out_ids, out_embeds = model.prepare_language_model_inputs(dec_ids, decode_batch)
        torch.testing.assert_close(out_ids, dec_ids)
        self.assertIsNone(out_embeds)

    def test_language_only_enforces_visual_moe_pp_and_a2a_guards(self):
        cfg = _make_v41_config(language_only=True)
        pp2 = SimpleNamespace(
            tp_size=1,
            pp_group=SimpleNamespace(world_size=2, is_last_rank=True),
            enable_dp_lm_head=False,
        )
        with (
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=pp2),
            patch.object(dsv4, "_v41_vision_a2a_supported", return_value=True),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            self.assertRaisesRegex(ValueError, "V4.1 vision supports"),
        ):
            dsv4.DeepseekV4ForCausalLM(cfg)

        with (
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(dsv4, "_v41_vision_a2a_supported", return_value=False),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            self.assertRaisesRegex(ValueError, "V4.1 vision supports"),
        ):
            dsv4.DeepseekV4ForCausalLM(cfg)

    def test_language_model_only_skips_vl_bias_and_mm_injection(self):
        cfg = _make_v41_config(language_model_only=True)
        dummy_lm = torch.nn.Module()
        dummy_lm.start_layer = 0
        dummy_lm.end_layer = 1
        dummy_lm.layers = torch.nn.ModuleList([torch.nn.Module()])
        dummy_lm.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        dummy_lm.get_input_embeddings = lambda: dummy_lm.embed_tokens
        patches = [
            patch.object(dsv4, "_is_hip", False),
            patch.object(dsv4, "get_parallel", return_value=_fake_parallel()),
            patch.object(dsv4, "get_num_fused_shared_experts", return_value=0),
            patch.object(dsv4, "DeepseekV4Model", return_value=dummy_lm),
            patch.object(dsv4, "ParallelLMHead", return_value=torch.nn.Linear(16, 256)),
            patch.object(dsv4, "LogitsProcessor", return_value=torch.nn.Identity()),
            patch.object(
                dsv4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(init_context=lambda *a, **kw: None),
            ),
        ]
        if hasattr(dsv4, "lm_head_vp_group"):
            patches.append(patch.object(dsv4, "lm_head_vp_group", return_value=None))
        with ExitStack() as stack:
            for ctx_mgr in patches:
                stack.enter_context(ctx_mgr)
            model = dsv4.DeepseekV4ForCausalLM(cfg)

        self.assertIsNone(model.vision)
        # language_model_only skips both vision.* and .gate.e_score_correction_bias_vl.
        with (
            patch.object(model, "post_load_weights"),
            patch.object(model, "_prewarm_mhc_kernels"),
        ):
            model.load_weights(
                [
                    ("vision.patch_embed.proj.weight", torch.ones(4, 4)),
                    ("layers.0.ffn.gate.bias_vl", torch.ones(4)),
                ]
            )
        pad_id = MM_PAD_SHIFT_VALUE + 1
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mm_inputs=[None],
        )
        ids = torch.tensor([5, pad_id, 8], dtype=torch.long)
        out_ids, out_embeds = model.prepare_language_model_inputs(ids, batch)
        torch.testing.assert_close(out_ids, ids)
        self.assertIsNone(out_embeds)

    def test_get_image_feature_and_encoder_normalization(self):
        cfg = _make_v41_config(
            encoder_only=True,
            hidden_size=8,
            vision_n_layers=1,
            vision_dim=8,
            vision_n_heads=2,
            vision_inter_dim=16,
            vision_patch_size=4,
            vision_downsample_ratio=3,
        )

        class _ConstVision(torch.nn.Module):
            def forward(self, patches, h, w):
                return torch.ones((h * w, 8), dtype=torch.float32)

        class _ConstAligner(torch.nn.Module):
            def forward(self, x, h, w):
                return torch.full(
                    (((h + 2) // 3) * ((w + 2) // 3), 8), 2.0, dtype=torch.float32
                )

        model = _build_encoder_only_model(cfg)
        model.vision = _ConstVision()
        model.aligner = _ConstAligner()
        model.image_start = torch.nn.Parameter(torch.full((8,), 10.0))
        model.image_newline = torch.nn.Parameter(torch.full((8,), 20.0))
        model.image_end = torch.nn.Parameter(torch.full((8,), 30.0))

        # Odd non-divisible grids: (4, 5) -> llm (2, 2) -> 2*(2+1)+2 = 8 tokens;
        # (1, 1) -> llm (1, 1) -> 1*(1+1)+2 = 4 tokens.
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros((20, 3, 4, 4)),
                model_specific_data={"n_vit_h": 4, "n_vit_w": 5},
            ),
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros((1, 3, 4, 4)),
                model_specific_data={"n_vit_h": 1, "n_vit_w": 1},
            ),
        ]
        spans = model.get_image_feature(items)
        self.assertIsInstance(spans, list)
        self.assertEqual([s.shape for s in spans], [(8, 8), (4, 8)])
        types0 = image_token_types(2, 2)
        torch.testing.assert_close(spans[0][types0 == 0], torch.full((1, 8), 10.0))
        torch.testing.assert_close(spans[0][types0 == 1], torch.full((4, 8), 2.0))
        torch.testing.assert_close(spans[0][types0 == 2], torch.full((2, 8), 20.0))
        torch.testing.assert_close(spans[0][types0 == 3], torch.full((1, 8), 30.0))

        # MMEncoder normalization concatenates list[Tensor] cleanly.
        merged = _normalize_encoder_embeddings(spans)
        self.assertEqual(merged.shape, (12, 8))
        torch.testing.assert_close(merged[:8], spans[0])
        torch.testing.assert_close(merged[8:], spans[1])
        # Single-element list avoids redundant concat.
        self.assertIs(_normalize_encoder_embeddings([spans[0]]), spans[0])
        # 3D tensor is flattened to 2D.
        self.assertEqual(
            _normalize_encoder_embeddings(torch.zeros(2, 3, 8)).shape, (6, 8)
        )
        # 0-d scalar tensor and empty sequence raise ValueError.
        with self.assertRaises(ValueError):
            _normalize_encoder_embeddings(torch.tensor(1.0))
        with self.assertRaises(ValueError):
            _normalize_encoder_embeddings([torch.tensor(1.0)])
        with self.assertRaises(ValueError):
            _normalize_encoder_embeddings([])
        # Legacy single aggregate tensor in a 1-element list is allowed for N>1 items.
        agg = _normalize_encoder_embeddings([torch.ones(12, 8)], expected_counts=[4, 8])
        self.assertEqual(agg.shape, (12, 8))
        # Wrong tensor count (1 < len != expected) raises InternalError.
        with self.assertRaises(InternalError):
            _normalize_encoder_embeddings(
                [torch.ones(4, 8), torch.ones(4, 8)], expected_counts=[2, 2, 4]
            )
        # Cross-image boundary splice (5+7 == 4+8) must raise InternalError, not splice!
        with self.assertRaises(InternalError):
            _normalize_encoder_embeddings(
                [torch.ones(5, 8), torch.ones(7, 8)], expected_counts=[4, 8]
            )

    def test_mm_encoder_direct_and_encode_missing_accept_list_output(self):
        enc = _TestMMEncoder()

        mm_items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros((20, 3, 4, 4)),
                model_specific_data={"n_vit_h": 4, "n_vit_w": 5},
            ),
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros((1, 3, 4, 4)),
                model_specific_data={"n_vit_h": 1, "n_vit_w": 1},
            ),
        ]
        preproc_out = EncoderPreprocessOutput(
            {
                "pixel_values": torch.zeros((21, 3, 4, 4)),
                "image_grid_thw": torch.tensor([[1, 4, 5], [1, 1, 1]]),
            },
            mm_items=mm_items,
        )
        preproc_res = EncoderPreprocessResult(
            mm_inputs=preproc_out,
            grid_thw=torch.tensor([[1, 4, 5], [1, 1, 1]]),
            token_counts=[8, 4],
        )

        def fake_get_feature(selected):
            return [
                torch.full(
                    (
                        num_image_tokens(
                            (int(it.n_vit_h) + 2) // 3, (int(it.n_vit_w) + 2) // 3
                        ),
                        8,
                    ),
                    float(idx + 1),
                )
                for idx, it in enumerate(selected)
            ]

        # Test _encode_missing on strict subset [1] (mixed cache hit/miss).
        slices = enc._encode_missing(
            preproc_out["pixel_values"],
            preproc_res,
            [1],
            Modality.IMAGE,
            get_feature_fn=fake_get_feature,
        )
        self.assertEqual(len(slices), 1)
        self.assertEqual(slices[0].shape, (4, 8))

        # Test _compute_direct_embedding (HEALTH_CHECK / TP>1 / cache=0 path).
        ctx = EncodeContext(
            req_id="HEALTH_CHECK_1",
            modality=Modality.IMAGE,
            preprocess_result=preproc_res,
            get_feature_fn=fake_get_feature,
            mm_feature=preproc_out["pixel_values"],
            num_items=2,
            items_per_req=[2],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=True,
        )
        with patch(
            "sglang.srt.disaggregation.encoder.server.get_mm",
            return_value=SimpleNamespace(enable_prefix_mm_cache=False),
        ):
            out = asyncio.run(enc._compute_direct_embedding(ctx, keep_on_gpu=False))
        self.assertEqual(out.shape, (12, 8))
        torch.testing.assert_close(out[:8], torch.full((8, 8), 1.0))
        torch.testing.assert_close(out[8:], torch.full((4, 8), 2.0))

        # Cross-image splice mismatch (5+7 == 8+4) must raise InternalError on both paths.
        def bad_splice_get_feature(_selected):
            return [torch.ones(5, 8), torch.ones(7, 8)]

        with self.assertRaises(InternalError):
            enc._encode_missing(
                preproc_out["pixel_values"],
                preproc_res,
                [0, 1],
                Modality.IMAGE,
                get_feature_fn=bad_splice_get_feature,
            )
        bad_ctx = EncodeContext(
            req_id="HEALTH_CHECK_BAD",
            modality=Modality.IMAGE,
            preprocess_result=preproc_res,
            get_feature_fn=bad_splice_get_feature,
            mm_feature=preproc_out["pixel_values"],
            num_items=2,
            items_per_req=[2],
            aux_data={},
            str_mm_hashes=None,
            use_global_cache=False,
            is_health_check=True,
        )
        with (
            patch(
                "sglang.srt.disaggregation.encoder.server.get_mm",
                return_value=SimpleNamespace(enable_prefix_mm_cache=False),
            ),
            self.assertRaises(InternalError),
        ):
            asyncio.run(enc._compute_direct_embedding(bad_ctx, keep_on_gpu=False))

        # On branches with per-item encoder cache, test mixed hit/miss + splice guard.
        if hasattr(MMEncoder, "_compute_item_cached_image_embedding"):
            from sglang.srt.disaggregation.encoder.server import _PerItemEmbeddingCache

            enc._item_embedding_cache = _PerItemEmbeddingCache(1024 * 1024)
            item_ctx = EncodeContext(
                req_id="item_cache_req",
                modality=Modality.IMAGE,
                preprocess_result=preproc_res,
                get_feature_fn=fake_get_feature,
                mm_feature=preproc_out["pixel_values"],
                num_items=2,
                items_per_req=[2],
                aux_data={},
                str_mm_hashes=None,
                use_global_cache=False,
                is_health_check=False,
            )
            # Prime item 0 via a single-item miss, then run 2-item mixed hit(0)+miss(1).
            item0_res = EncoderPreprocessResult(
                mm_inputs=EncoderPreprocessOutput(
                    {
                        "pixel_values": mm_items[0].feature,
                        "image_grid_thw": torch.tensor([[1, 4, 5]]),
                    },
                    mm_items=[mm_items[0]],
                ),
                grid_thw=torch.tensor([[1, 4, 5]]),
                token_counts=[8],
            )
            item0_ctx = EncodeContext(
                req_id="item0_req",
                modality=Modality.IMAGE,
                preprocess_result=item0_res,
                get_feature_fn=fake_get_feature,
                mm_feature=mm_items[0].feature,
                num_items=1,
                items_per_req=[1],
                aux_data={},
                str_mm_hashes=None,
                use_global_cache=False,
                is_health_check=False,
            )
            first = asyncio.run(
                enc._compute_item_cached_image_embedding(item0_ctx, keep_on_gpu=False)
            )
            self.assertEqual(first.shape, (8, 8))

            seen_miss_counts = []

            def tracking_get_feature(selected):
                seen_miss_counts.append(len(selected))
                return [
                    torch.full(
                        (
                            num_image_tokens(
                                (int(it.n_vit_h) + 2) // 3,
                                (int(it.n_vit_w) + 2) // 3,
                            ),
                            8,
                        ),
                        9.0,
                    )
                    for it in selected
                ]

            item_ctx.get_feature_fn = tracking_get_feature
            mixed = asyncio.run(
                enc._compute_item_cached_image_embedding(item_ctx, keep_on_gpu=False)
            )
            self.assertEqual(seen_miss_counts, [1])
            self.assertEqual(mixed.shape, (12, 8))
            torch.testing.assert_close(mixed[:8], torch.full((8, 8), 1.0))
            torch.testing.assert_close(mixed[8:], torch.full((4, 8), 9.0))

            # Cross-image splice mismatch on cold item-cache path raises InternalError.
            enc._item_embedding_cache = _PerItemEmbeddingCache(1024 * 1024)
            item_ctx.get_feature_fn = bad_splice_get_feature
            with self.assertRaises(InternalError):
                asyncio.run(
                    enc._compute_item_cached_image_embedding(
                        item_ctx, keep_on_gpu=False
                    )
                )
            self.assertEqual(len(enc._item_embedding_cache), 0)


class TestDeepseekV41ProcessorGetMMData(CustomTestCase):
    def test_single_and_multi_image_odd_grids_tokenized_and_str(self):
        proc = _make_processor(image_token_id=129264, downsample_ratio=3)
        # Grids: (1, 1) -> 1*(1+1)+2 = 4; (4, 5) -> 2*(2+1)+2 = 8; (7, 10) -> 3*(4+1)+2 = 17
        # Total = 29 tokens.
        img_grid_thw = torch.tensor(
            [[1, 1, 1], [1, 4, 5], [1, 7, 10]], dtype=torch.int64
        )
        embs = torch.arange(29 * 8, dtype=torch.float32).reshape(29, 8)
        prompt = [100, 129264, 200, 300, 129264, 129264, 400]

        out = proc.get_validated_mm_data(
            prompt, {Modality.IMAGE: embs}, img_grid_thw=img_grid_thw
        )
        self.assertEqual(out.im_token_id, 129264)
        self.assertIsNone(out.im_start_id)
        self.assertIsNone(out.im_end_id)
        self.assertEqual(
            out.input_ids,
            [100] + [129264] * 4 + [200, 300] + [129264] * 8 + [129264] * 17 + [400],
        )
        self.assertEqual(len(out.mm_items), 3)
        self.assertEqual(out.mm_items[0].offsets, [(1, 4)])
        self.assertEqual(out.mm_items[1].offsets, [(7, 14)])
        self.assertEqual(out.mm_items[2].offsets, [(15, 31)])
        self.assertEqual(
            [item.model_specific_data for item in out.mm_items],
            [
                {"n_vit_h": 1, "n_vit_w": 1},
                {"n_vit_h": 4, "n_vit_w": 5},
                {"n_vit_h": 7, "n_vit_w": 10},
            ],
        )
        torch.testing.assert_close(out.mm_items[0].precomputed_embeddings, embs[:4])
        torch.testing.assert_close(out.mm_items[1].precomputed_embeddings, embs[4:12])
        torch.testing.assert_close(out.mm_items[2].precomputed_embeddings, embs[12:29])

        # Also accepts 2D [h, w] rows, numpy integer scalars, and string prompt.
        out_str = proc.get_validated_mm_data(
            "hello <image> world",
            {Modality.IMAGE: embs[:8]},
            img_grid_thw=[[np.int64(1), np.int64(4), np.int64(5)]],
        )
        self.assertEqual(len(out_str.mm_items), 1)
        self.assertEqual(out_str.mm_items[0].offsets, [(1, 8)])
        self.assertEqual(
            out_str.mm_items[0].model_specific_data, {"n_vit_h": 4, "n_vit_w": 5}
        )
        self.assertIs(type(out_str.mm_items[0].model_specific_data["n_vit_h"]), int)
        self.assertIs(type(out_str.mm_items[0].model_specific_data["n_vit_w"]), int)

    def test_text_only_and_validation_errors(self):
        proc = _make_processor(image_token_id=129264, downsample_ratio=3)
        out = proc.get_validated_mm_data([1, 2, 3], {}, img_grid_thw=None)
        self.assertEqual(out.input_ids, [1, 2, 3])
        self.assertEqual(out.mm_items, [])

        # Placeholder/grid mismatch.
        with self.assertRaisesRegex(ValueError, "image placeholders"):
            proc.get_mm_data(
                [1, 129264, 2],
                {Modality.IMAGE: torch.zeros(8, 4)},
                img_grid_thw=[[1, 1, 1], [1, 1, 1]],
            )

        # Embedding row count mismatch (too short / too long).
        with self.assertRaisesRegex(ValueError, "shorter"):
            proc.get_mm_data(
                [129264],
                {Modality.IMAGE: torch.zeros(3, 4)},
                img_grid_thw=[[1, 1, 1]],
            )
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            proc.get_mm_data(
                [129264],
                {Modality.IMAGE: torch.zeros(5, 4)},
                img_grid_thw=[[1, 1, 1]],
            )

        # Invalid grid dimensions.
        with self.assertRaisesRegex(ValueError, "t=1"):
            proc.get_mm_data(
                [129264],
                {Modality.IMAGE: torch.zeros(4, 4)},
                img_grid_thw=[[2, 1, 1]],
            )
        with self.assertRaisesRegex(ValueError, "n_vit_h"):
            proc.get_mm_data(
                [129264],
                {Modality.IMAGE: torch.zeros(4, 4)},
                img_grid_thw=[[1, 0, 1]],
            )

        # Rejects video/audio modalities.
        with self.assertRaisesRegex(ValueError, "video"):
            proc.get_mm_data(
                [1, 2],
                {Modality.VIDEO: torch.zeros(4, 4)},
                video_grid_thw=[[1, 2, 2]],
            )
        with self.assertRaisesRegex(ValueError, "audio"):
            proc.get_mm_data(
                [1, 2],
                {Modality.AUDIO: torch.zeros(4, 4)},
                audio_feature_lens=[4],
            )


class TestDeepseekV41NativeEncoderPreprocess(CustomTestCase):
    def test_preprocess_mm_for_encoder_and_get_num_tokens(self):
        cfg = _make_v41_config(
            encoder_only=True,
            hidden_size=8,
            vision_n_layers=1,
            vision_dim=8,
            vision_n_heads=2,
            vision_inter_dim=16,
            vision_patch_size=14,
            vision_downsample_ratio=3,
        )
        cfg.vision_max_n_token = 1024
        cfg.vision_min_pixels = 14 * 14
        model = _build_encoder_only_model(cfg)

        img1 = Image.new("RGB", (45, 31), color=(64, 128, 192))
        img2 = Image.new("RGB", (28, 56), color=(10, 20, 30))
        out = model.preprocess_mm_for_encoder([img1, img2], Modality.IMAGE, {})
        self.assertIsInstance(out, EncoderPreprocessOutput)
        self.assertEqual(len(out.mm_items), 2)
        grid = out["image_grid_thw"]
        self.assertEqual(grid.shape, (2, 3))
        self.assertEqual(grid[:, 0].tolist(), [1, 1])

        prep = _TestEncoderPreprocessor(cfg)
        for idx, item in enumerate(out.mm_items):
            h, w = int(item.n_vit_h), int(item.n_vit_w)
            self.assertEqual(grid[idx].tolist(), [1, h, w])
            self.assertEqual(prep.get_num_patches(grid[idx], Modality.IMAGE), h * w)
            self.assertEqual(item.feature.shape, (h * w, 3, 14, 14))
            expected_tokens = num_image_tokens((h + 2) // 3, (w + 2) // 3)
            self.assertEqual(
                prep.get_num_tokens(grid[idx], Modality.IMAGE), expected_tokens
            )

        with self.assertRaisesRegex(ValueError, "image input only"):
            model.preprocess_mm_for_encoder([img1], Modality.VIDEO, {})


if __name__ == "__main__":
    unittest.main()
