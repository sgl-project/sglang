import json
import os
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

from sglang.multimodal_gen.configs.models.dits.ideogram import (
    Ideogram4DistilledDiTConfig,
    Ideogram4DiTConfig,
)
from sglang.multimodal_gen.configs.models.encoders.ideogram import (
    Ideogram4TextEncoderConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.ideogram import (
    LATENT_SCALE,
    LATENT_SHIFT,
    Ideogram4DistilledPipelineConfig,
    Ideogram4PipelineConfig,
    Ideogram46PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.ideogram import (
    IDEOGRAM4_PRESETS,
    Ideogram4FastSamplingParams,
    Ideogram4InstantSamplingParams,
    Ideogram4SamplingParams,
)
from sglang.multimodal_gen.registry import _get_config_info, get_model_info
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType, get_module_role
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
    _maybe_shard_bitsandbytes_4bit_quant_state,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    FP8_WEIGHT_DTYPE,
    W8A8_FP8_GEMM_ENV,
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8Linear,
    WeightOnlyFP8MergedColumnParallelLinear,
    WeightOnlyFP8RowParallelLinear,
    _maybe_promote_fp8_weight,
    dequantize_rowwise_fp8_weight,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    Qwen3VLTextRotaryEmbedding,
    qwen3_apply_rotary_pos_emb,
)
from sglang.multimodal_gen.runtime.loader.checkpoints.ideogram import (
    inspect_ideogram_safetensors,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader import (
    TransformerLoader,
    _server_args_for_transformer_component,
)
from sglang.multimodal_gen.runtime.loader.fsdp_load import (
    load_model_from_full_model_state_dict,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_param_names_mapping,
    hf_to_custom_state_dict,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.ideogram import (
    Ideogram4ColumnParallelLinear,
    Ideogram4MergedColumnParallelLinear,
    Ideogram4RMSNorm,
    Ideogram4RowParallelLinear,
    Ideogram4Transformer2DModel,
    _gate_residual,
    _norm_scale,
)
from sglang.multimodal_gen.runtime.models.encoders.ideogram import (
    IdeogramQwen3VLTextEncoder,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import (
    Qwen3VLForConditionalGeneration,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl_text import (
    Qwen3VLTextModel,
)
from sglang.multimodal_gen.runtime.pipelines.ideogram import (
    Ideogram4FastPipeline,
    _resolve_ideogram4_distilled_components_path,
    _resolve_ideogram4_unconditional_transformer_weights_path,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingContext,
    DenoisingStage,
    DenoisingStepState,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ideogram import (
    IMAGE_POSITION_OFFSET,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    Ideogram4DecodingStage,
    Ideogram4DenoisingStage,
    Ideogram4TextEncodingStage,
    make_step_intervals,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    WeightsUpdater,
    _load_weights_into_module,
    _update_with_module_loader,
)
from sglang.multimodal_gen.runtime.server_args import set_global_server_args


def _reference_qwen3_mrope(position_ids, head_dim, rope_theta, mrope_section):
    batch_size = position_ids.shape[0]
    pos = position_ids.permute(2, 0, 1).to(dtype=torch.float32)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    inv_freq = inv_freq[None, None, :, None].expand(3, batch_size, -1, 1)
    freqs = inv_freq @ pos.unsqueeze(2)
    freqs = freqs.transpose(2, 3)
    freqs_t = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        length = mrope_section[axis] * 3
        idx = torch.arange(offset, length, 3, device=freqs_t.device)
        freqs_t[..., idx] = freqs[axis][..., idx]
    emb = torch.cat((freqs_t, freqs_t), dim=-1)
    return emb.cos(), emb.sin()


class DummyTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return messages[0]["content"][0]["text"]

    def __call__(self, text, return_tensors, add_special_tokens):
        values = [int(x) for x in text.split()]
        return {"input_ids": torch.tensor([values], dtype=torch.long)}


class FakeIdeogramTransformer(torch.nn.Module):
    def project_llm_features(self, llm_features, indicator):
        return llm_features

    def forward(self, *, x, **kwargs):
        return torch.zeros_like(x)


class FakeIdeogramVAE(torch.nn.Module):
    def decode(self, z):
        return z[:, :3]


class FakeIdeogramPipeline:
    def __init__(self, transformer, unconditional_transformer):
        self.modules = {
            "transformer": transformer,
            "unconditional_transformer": unconditional_transformer,
        }


class FakeBnbQuantState:
    def __init__(
        self,
        absmax,
        shape=None,
        code=None,
        blocksize=None,
        quant_type=None,
        dtype=None,
        offset=None,
        state2=None,
    ):
        self.absmax = absmax
        self.shape = shape
        self.code = code
        self.blocksize = blocksize
        self.quant_type = quant_type
        self.dtype = dtype
        self.offset = offset
        self.state2 = state2
        self.nested = state2 is not None


def _fake_server_args(cfg=None):
    return SimpleNamespace(
        pipeline_config=cfg or Ideogram4PipelineConfig(),
        comfyui_mode=False,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
        attention_backend="torch_sdpa",
        enable_layerwise_nvtx_marker=False,
        model_loaded={"transformer": True},
        model_paths={},
        disable_autocast=False,
        enable_cfg_parallel=False,
        attention_backend_config=None,
        component_precisions={},
        kv_gather_degree=1,
        sp_split_auto=False,
    )


def _fake_ideogram_pipeline(transformer, unconditional_transformer):
    return FakeIdeogramPipeline(transformer, unconditional_transformer)


class TestIdeogram4(unittest.TestCase):
    def test_loaded_rope_matches_checkpoint_precision_at_image_positions(self):
        position_ids = torch.tensor([[[65536, 65537, 65538]]])
        for config, dtype in (
            (Ideogram4DiTConfig(), torch.bfloat16),
            (Ideogram4DistilledDiTConfig(), torch.float32),
        ):
            cfg = config.arch_config
            cfg.num_layers = 0
            with torch.device("meta"):
                model = Ideogram4Transformer2DModel(config, {})
            model.embed_image_indicator = torch.nn.Embedding(2, 1, dtype=torch.bfloat16)
            reference = Qwen3VLTextRotaryEmbedding(
                cfg.attention_head_dim, cfg.rope_theta, cfg.mrope_section
            )
            original = reference.inv_freq
            reference = reference.to(dtype)
            x = torch.empty((), dtype=torch.bfloat16)
            expected = reference(x, position_ids)
            for device in ("meta", "cpu"):
                with self.subTest(config=type(config).__name__, buffer=device):
                    model.rotary_emb.inv_freq = original.to(device)
                    model.post_load_weights()
                    self.assertEqual(model.rotary_emb.inv_freq.dtype, dtype)
                    self.assertNotIn("inv_freq", model.rotary_emb.state_dict())
                    actual = model.rotary_emb(x, position_ids)
                    for result, target in zip(actual, expected):
                        torch.testing.assert_close(result, target, rtol=0, atol=0)

    def test_ideogram46_checkpoint_resolution_and_precision(self):
        from sglang.multimodal_gen.configs.sample.ideogram import (
            Ideogram46SamplingParams,
        )

        with tempfile.TemporaryDirectory() as directory:
            with open(os.path.join(directory, "model_index.json"), "w") as fp:
                json.dump(
                    {
                        "_class_name": "Ideogram46Pipeline",
                        "_diffusers_version": "0.40.0.dev0",
                    },
                    fp,
                )
            for subfolder in (
                "transformer",
                "vae",
                "tokenizer",
                "text_encoder",
                "scheduler",
            ):
                os.mkdir(os.path.join(directory, subfolder))
            info = get_model_info(directory, backend="sglang")
            self.assertEqual(info.pipeline_cls.__name__, "Ideogram46Pipeline")
            self.assertIs(info.sampling_param_cls, Ideogram46SamplingParams)
            self.assertIs(info.pipeline_config_cls, Ideogram46PipelineConfig)
        for metadata, expected in [
            ({}, (False, False)),
            ({"ideogram_fp8_weight_only": True}, (True, False)),
            (
                {
                    "quantization_config": {
                        "quant_method": "bitsandbytes",
                        "load_in_4bit": True,
                    }
                },
                (False, True),
            ),
        ]:
            encoder = Ideogram46PipelineConfig().text_encoder_configs[0]
            encoder.update_model_arch(metadata)
            encoder.post_diffusers_config_update()
            arch = encoder.arch_config
            self.assertEqual(
                (arch.ideogram_fp8_weight_only, arch.ideogram_bnb_4bit_weight_only),
                expected,
            )
        params = Ideogram46SamplingParams()
        self.assertEqual((params.num_inference_steps, params.guidance_scale), (12, 1.0))
        with self.assertRaises(ValueError):
            Ideogram46SamplingParams(preset="V4_DEFAULT_20")
        with self.assertRaises(ValueError):
            Ideogram4SamplingParams(preset="V4_6_TURBO_12")

    def test_ideogram46_reference_grid_and_resolution(self):
        from PIL import Image

        cfg = Ideogram46PipelineConfig()
        image = Image.new("RGB", (1000, 750))
        self.assertEqual(cfg.reference_size(image), (992, 736))
        cfg.validate_canvas(4096, 4096)
        cfg.validate_canvas(6144, 1024)
        for size in [(4096, 4112), (256, 1552), (257, 256)]:
            with self.assertRaises(ValueError):
                cfg.validate_canvas(*size)

    def test_ideogram46_compact_conditioning_preserves_reference_order(self):
        from sglang.multimodal_gen.runtime.models.dits.ideogram import (
            Ideogram46Transformer2DModel,
        )

        model = Ideogram46Transformer2DModel.__new__(Ideogram46Transformer2DModel)
        torch.nn.Module.__init__(model)
        model.embed_image_indicator = torch.nn.Embedding(2, 2)
        model.llm_cond_proj = model.llm_cond_norm = model.ref_latent_proj = (
            torch.nn.Identity()
        )
        tokens = torch.tensor([[[11.0, 12.0], [21.0, 22.0]]])
        refs = torch.tensor([[[31.0, 32.0], [41.0, 42.0]]])
        indicator = torch.tensor([[0, 3, 5, 5, 2, 2]])
        cond = model.project_conditioning(tokens, indicator, refs)
        torch.testing.assert_close(cond[:, 1], tokens[:, 1])
        torch.testing.assert_close(cond[:, 2:4], refs)
        self.assertEqual(torch.count_nonzero(cond[:, [0, 4, 5]]).item(), 0)
        flipped = model.project_conditioning(tokens, indicator, refs.flip(1))
        torch.testing.assert_close(flipped[:, 2:4], refs.flip(1))

    def test_ideogram46_pixel_rounding_and_snapback(self):
        from PIL import Image

        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ideogram import (
            Ideogram46DecodingStage,
        )

        decoded = torch.linspace(-1.5, 1.5, 1000).to(torch.bfloat16)
        pixels = (Ideogram46DecodingStage._normalize_pixels(decoded) * 255).round()
        torch.testing.assert_close(
            pixels, ((decoded.float().clamp(-1, 1) + 1) * 127.5).round()
        )
        reference = Image.new("RGB", (256, 256), (30, 60, 80))
        minor = Image.new("RGB", reference.size, (32, 62, 78))
        restored = Ideogram46DecodingStage._snapback(minor, reference)
        self.assertEqual(restored.tobytes(), reference.tobytes())

    def test_lossless_norm_postprocess_preserves_cpu_reference(self):
        norm = Ideogram4RMSNorm(16, eps=1e-5)
        x = torch.randn(1, 7, 16)
        update = torch.randn_like(x)
        scale = torch.randn(1, 1, 16)
        gate = torch.randn_like(scale)

        self.assertTrue(
            torch.equal(_norm_scale(x, scale, norm, False), norm(x) * (1 + scale))
        )
        self.assertTrue(
            torch.equal(
                _gate_residual(update, gate, x, norm, False),
                x + torch.tanh(gate) * norm(update),
            )
        )
        self.assertEqual(set(norm.state_dict()), {"weight"})

    def test_ideogram_dit_supports_layerwise_offload(self):
        self.assertTrue(
            issubclass(Ideogram4Transformer2DModel, LayerwiseOffloadableModuleMixin)
        )
        self.assertEqual(Ideogram4Transformer2DModel.layer_names, ["layers"])

    def test_registry_resolves_model_index_class_name(self):
        get_model_info.cache_clear()
        _get_config_info.cache_clear()
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(f"{tmpdir}/model_index.json", "w", encoding="utf-8") as f:
                json.dump(
                    {"_class_name": "Ideogram4Pipeline", "_diffusers_version": "0.0.0"},
                    f,
                )
            for subdir in (
                "scheduler",
                "text_encoder",
                "tokenizer",
                "transformer",
                "unconditional_transformer",
                "vae",
            ):
                os.mkdir(f"{tmpdir}/{subdir}")
            info = get_model_info(tmpdir, backend="sglang")
        self.assertEqual(info.pipeline_cls.__name__, "Ideogram4Pipeline")
        self.assertIs(info.pipeline_config_cls, Ideogram4PipelineConfig)
        self.assertIs(info.sampling_param_cls, Ideogram4SamplingParams)

    def test_registry_resolves_comfy_nvfp4_repo_to_native_pipeline(self):
        get_model_info.cache_clear()
        _get_config_info.cache_clear()

        info = get_model_info("Comfy-Org/Ideogram-4", backend="sglang")

        self.assertEqual(info.pipeline_cls.__name__, "Ideogram4Nvfp4Pipeline")
        self.assertIs(info.pipeline_config_cls, Ideogram4PipelineConfig)
        self.assertIs(info.sampling_param_cls, Ideogram4SamplingParams)

    def test_registry_resolves_fal_distilled_repos_to_native_pipelines(self):
        get_model_info.cache_clear()
        _get_config_info.cache_clear()

        fast = get_model_info("fal/ideogram-v4-fast", backend="sglang")
        instant = get_model_info("fal/ideogram-v4-instant", backend="sglang")

        self.assertEqual(fast.pipeline_cls.__name__, "Ideogram4FastPipeline")
        self.assertIs(fast.pipeline_config_cls, Ideogram4DistilledPipelineConfig)
        self.assertIs(fast.sampling_param_cls, Ideogram4FastSamplingParams)
        self.assertEqual(instant.pipeline_cls.__name__, "Ideogram4InstantPipeline")
        self.assertIs(instant.pipeline_config_cls, Ideogram4DistilledPipelineConfig)
        self.assertIs(instant.sampling_param_cls, Ideogram4InstantSamplingParams)

    def test_fal_distilled_pipeline_resolves_component_only_repo(self):
        pipeline = object.__new__(Ideogram4FastPipeline)
        pipeline.model_path = "fal/ideogram-v4-fast"
        pipeline._distilled_transformer_path = None
        server_args = SimpleNamespace(component_paths={})

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines.ideogram.snapshot_download",
                return_value="/cache/fast",
            ) as download,
            patch(
                "sglang.multimodal_gen.runtime.pipelines.ideogram._resolve_ideogram4_distilled_components_path",
                return_value="/cache/components",
            ),
        ):
            transformer = pipeline._resolve_component_path(
                server_args, "transformer", "transformer"
            )
            vae = pipeline._resolve_component_path(server_args, "vae", "vae")

        self.assertEqual(transformer, "/cache/fast/transformer")
        self.assertEqual(vae, "/cache/components/vae")
        self.assertNotIn("unconditional_transformer", pipeline._required_config_modules)
        download.assert_called_once_with(
            repo_id="fal/ideogram-v4-fast",
            allow_patterns=["transformer/*"],
            ignore_patterns=["*.onnx", "*.msgpack"],
            max_workers=8,
        )

    def test_fal_distilled_pipeline_downloads_pinned_shared_components(self):
        _resolve_ideogram4_distilled_components_path.cache_clear()
        try:
            with patch(
                "sglang.multimodal_gen.runtime.pipelines.ideogram.snapshot_download",
                return_value="/cache/components",
            ) as download:
                path = _resolve_ideogram4_distilled_components_path()
        finally:
            _resolve_ideogram4_distilled_components_path.cache_clear()

        self.assertEqual(path, "/cache/components")
        download.assert_called_once_with(
            repo_id="ideogram-ai/ideogram-4-nf4-diffusers",
            revision="1874bc70267ba2c823a7239e1d70dd308c8d64dc",
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "vae/*",
            ],
            ignore_patterns=["*.onnx", "*.msgpack"],
            max_workers=8,
        )

    def test_registry_resolves_official_nf4_repo_to_native_pipeline(self):
        get_model_info.cache_clear()
        _get_config_info.cache_clear()

        with patch(
            "sglang.multimodal_gen.registry.maybe_download_model_index",
            return_value={
                "_class_name": "Ideogram4Pipeline",
                "_diffusers_version": "0.0.0",
            },
        ):
            info = get_model_info("ideogram-ai/ideogram-4-nf4", backend="sglang")

        self.assertEqual(info.pipeline_cls.__name__, "Ideogram4Pipeline")
        self.assertIs(info.pipeline_config_cls, Ideogram4PipelineConfig)
        self.assertIs(info.sampling_param_cls, Ideogram4SamplingParams)

    def test_rowwise_fp8_dequant_uses_output_channel_scale(self):
        weight = torch.tensor(
            [[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]], dtype=FP8_WEIGHT_DTYPE
        )
        scale = torch.tensor([0.5, 2.0], dtype=torch.float32)
        actual = dequantize_rowwise_fp8_weight(weight, scale, torch.float32)
        expected = weight.to(torch.float32) * scale[:, None]
        torch.testing.assert_close(actual, expected)

    def test_shared_qwen3_mrope_matches_ideogram_reference_layout(self):
        position_ids = torch.tensor(
            [
                [[0, 0, 0], [1, 1, 1], [65536, 65536, 65536]],
                [[0, 0, 0], [0, 2, 3], [65536, 65537, 65538]],
            ],
            dtype=torch.long,
        )
        head_dim = 8
        rope_theta = 5_000_000.0
        mrope_section = (2, 1, 1)
        rotary_emb = Qwen3VLTextRotaryEmbedding(
            head_dim=head_dim,
            rope_theta=rope_theta,
            mrope_section=mrope_section,
        )

        cos, sin = rotary_emb(torch.empty((), dtype=torch.float32), position_ids)
        ref_cos, ref_sin = _reference_qwen3_mrope(
            position_ids, head_dim, rope_theta, mrope_section
        )

        torch.testing.assert_close(cos.float(), ref_cos)
        torch.testing.assert_close(sin.float(), ref_sin)

    def test_usp_attention_key_mask_matches_segment_mask_for_valid_tokens(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            torch.manual_seed(0)
            batch_size, seq_len, num_heads, head_dim = 2, 5, 2, 8
            q = torch.randn(batch_size, seq_len, num_heads, head_dim)
            k = torch.randn(batch_size, seq_len, num_heads, head_dim)
            v = torch.randn(batch_size, seq_len, num_heads, head_dim)
            segment_ids = torch.tensor(
                [[-1, -1, 1, 1, 1], [-1, 1, 1, 1, 1]], dtype=torch.long
            )
            position_ids = torch.stack(
                [
                    torch.arange(seq_len).expand(batch_size, -1),
                    torch.arange(seq_len).expand(batch_size, -1) + 1,
                    torch.arange(seq_len).expand(batch_size, -1) + 2,
                ],
                dim=-1,
            )
            rotary_emb = Qwen3VLTextRotaryEmbedding(
                head_dim=head_dim, mrope_section=(2, 1, 1)
            )
            cos, sin = rotary_emb(q, position_ids)
            q, k = qwen3_apply_rotary_pos_emb(q, k, cos.unsqueeze(2), sin.unsqueeze(2))

            full_mask = (
                segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)
            ).unsqueeze(1)
            expected = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=full_mask,
            ).transpose(1, 2)

            with (
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                    return_value=1,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_sequence_parallel_world_size",
                    return_value=1,
                ),
            ):
                attn = USPAttention(
                    num_heads=num_heads,
                    head_size=head_dim,
                    supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
                )
                with set_forward_context(current_timestep=0, attn_metadata=None):
                    actual = attn(q, k, v, attn_mask=segment_ids > 0)

            valid = segment_ids > 0
            torch.testing.assert_close(actual[valid], expected[valid])
        finally:
            set_global_server_args(prev_args)

    def test_ideogram_preset_guidance_order(self):
        turbo = IDEOGRAM4_PRESETS["V4_TURBO_12"]
        default = IDEOGRAM4_PRESETS["V4_DEFAULT_20"]
        self.assertEqual(turbo["num_steps"], 12)
        self.assertEqual(default["num_steps"], 20)
        self.assertEqual(turbo["guidance_schedule"][0], 3.0)
        self.assertEqual(turbo["guidance_schedule"][-1], 7.0)
        self.assertEqual(tuple(make_step_intervals(2).tolist()), (0.0, 0.5, 1.0))

    def test_ideogram_sampling_params_sync_steps_with_preset(self):
        params = Ideogram4SamplingParams(preset="V4_TURBO_12")
        self.assertEqual(params.num_inference_steps, 12)
        self.assertEqual(params.guidance_scale, 7.0)
        same_steps = Ideogram4SamplingParams(
            preset="V4_TURBO_12", num_inference_steps=12
        )
        self.assertEqual(same_steps.num_inference_steps, 12)
        with self.assertRaisesRegex(ValueError, "derives num_inference_steps"):
            Ideogram4SamplingParams(preset="V4_TURBO_12", num_inference_steps=20)
        same_guidance = Ideogram4SamplingParams(
            preset="V4_TURBO_12", guidance_scale=7.0
        )
        self.assertEqual(same_guidance.guidance_scale, 7.0)
        with self.assertRaisesRegex(ValueError, "guidance_scale cannot be set"):
            Ideogram4SamplingParams(preset="V4_TURBO_12", guidance_scale=6.0)
        with self.assertRaisesRegex(ValueError, "Unknown Ideogram 4 preset"):
            Ideogram4SamplingParams(preset="V4_FAST")

    def test_turbotime_and_distilled_presets_coexist(self):
        for steps in (2, 4, 8):
            preset = f"V4_TURBOTIME_LORA_{steps}"
            with self.subTest(preset=preset):
                params = Ideogram4SamplingParams(preset=preset)
                self.assertEqual(params.num_inference_steps, steps)
                self.assertEqual(params.guidance_scale, 1.0)
                self.assertTrue(IDEOGRAM4_PRESETS[preset]["skip_unconditional"])
                self.assertTrue(IDEOGRAM4_PRESETS[preset]["requires_lora"])
        self.assertEqual(Ideogram4FastSamplingParams().preset, "V4_FAST_20")
        self.assertEqual(Ideogram4InstantSamplingParams().preset, "V4_INSTANT_8")

    def test_ideogram_distilled_sampling_defaults(self):
        fast = Ideogram4FastSamplingParams()
        instant = Ideogram4InstantSamplingParams()

        self.assertEqual(fast.preset, "V4_FAST_20")
        self.assertEqual(fast.num_inference_steps, 20)
        self.assertEqual(fast.guidance_scale, 1.0)
        self.assertEqual(instant.preset, "V4_INSTANT_8")
        self.assertEqual(instant.num_inference_steps, 8)
        self.assertEqual(instant.guidance_scale, 1.0)

    def test_ideogram_sampling_params_merge_recomputes_preset_fields(self):
        target = Ideogram4SamplingParams()
        user = Ideogram4SamplingParams(
            preset="V4_TURBO_12",
            height=256,
            width=256,
        )

        target._merge_with_user_params(
            user, explicit_fields={"preset", "height", "width"}
        )

        self.assertEqual(target.preset, "V4_TURBO_12")
        self.assertEqual(target.num_inference_steps, 12)
        self.assertEqual(target.guidance_scale, 7.0)
        self.assertEqual(target.height, 256)
        self.assertEqual(target.width, 256)

    def test_unconditional_transformer_uses_denoiser_loader_path(self):
        self.assertIn("unconditional_transformer", TransformerLoader.component_names)
        self.assertEqual(
            get_module_role("unconditional_transformer"), RoleType.DENOISER
        )

        server_args = SimpleNamespace(
            transformer_weights_path="/unused/override.safetensors",
            nunchaku_config={"enabled": True},
            component_weights_paths={},
            component_quantizations={},
            component_quantization_ignored_layers={},
        )
        component_args = _server_args_for_transformer_component(
            server_args, "unconditional_transformer"
        )
        self.assertIsNot(component_args, server_args)
        self.assertIsNone(component_args.transformer_weights_path)
        self.assertIsNone(component_args.nunchaku_config)

    def test_transformer_component_uses_per_component_weights_override(self):
        server_args = SimpleNamespace(
            transformer_weights_path=(
                "/ckpt/diffusion_models/ideogram4_nvfp4_mixed.safetensors"
            ),
            nunchaku_config={"enabled": True},
            component_weights_paths={
                "unconditional_transformer": (
                    "/ckpt/diffusion_models/"
                    "ideogram4_unconditional_nvfp4_mixed.safetensors"
                )
            },
            component_quantizations={"unconditional_transformer": "fp8"},
            component_quantization_ignored_layers={
                "unconditional_transformer": ["lm_head"]
            },
        )

        component_args = _server_args_for_transformer_component(
            server_args,
            "unconditional_transformer",
        )

        self.assertIsNot(component_args, server_args)
        self.assertEqual(
            component_args.transformer_weights_path,
            "/ckpt/diffusion_models/ideogram4_unconditional_nvfp4_mixed.safetensors",
        )
        self.assertIsNone(component_args.nunchaku_config)
        self.assertEqual(component_args.quantization, "fp8")
        self.assertEqual(component_args.quantization_ignored_layers, ["lm_head"])

    def test_ideogram_nvfp4_unconditional_transformer_path_uses_sibling_file(self):
        self.assertEqual(
            _resolve_ideogram4_unconditional_transformer_weights_path(
                "/ckpt/diffusion_models/ideogram4_nvfp4_mixed.safetensors"
            ),
            "/ckpt/diffusion_models/ideogram4_unconditional_nvfp4_mixed.safetensors",
        )
        self.assertIsNone(
            _resolve_ideogram4_unconditional_transformer_weights_path(
                "/ckpt/custom_transformer.safetensors"
            )
        )

    def test_ideogram_denoiser_does_not_request_dtype_cast(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(_fake_server_args())
            transformer = FakeIdeogramTransformer()
            unconditional_transformer = FakeIdeogramTransformer()
            stage = Ideogram4DenoisingStage(
                transformer=transformer,
                unconditional_transformer=unconditional_transformer,
                pipeline=_fake_ideogram_pipeline(
                    transformer, unconditional_transformer
                ),
            )
            uses = stage.component_uses(_fake_server_args(), "stage")
        finally:
            set_global_server_args(prev_args)
        self.assertEqual(
            [use.component_name for use in uses],
            [
                "transformer",
                "unconditional_transformer",
            ],
        )
        self.assertTrue(all(use.target_dtype is None for use in uses))

    def test_ideogram_distilled_denoiser_uses_one_transformer(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(_fake_server_args())
            transformer = FakeIdeogramTransformer()
            stage = Ideogram4DenoisingStage(
                transformer=transformer,
                unconditional_transformer=None,
                pipeline=_fake_ideogram_pipeline(transformer, None),
            )
            uses = stage.component_uses(_fake_server_args(), "stage")
        finally:
            set_global_server_args(prev_args)

        self.assertEqual([use.component_name for use in uses], ["transformer"])
        self.assertIsNone(stage._dual_transformer_execution_mode())

    def test_ideogram_stages_inherit_common_stage_bases(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(_fake_server_args())
            text_stage = Ideogram4TextEncodingStage(
                text_encoder=None, tokenizer=DummyTokenizer()
            )
            denoising_stage = Ideogram4DenoisingStage(
                transformer=FakeIdeogramTransformer(),
                unconditional_transformer=FakeIdeogramTransformer(),
            )
        finally:
            set_global_server_args(prev_args)
        self.assertIsInstance(text_stage, TextEncodingStage)
        self.assertIsInstance(denoising_stage, DenoisingStage)

    def test_ideogram_text_encoding_dedup_fingerprint_and_extra_copy(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        cfg = Ideogram4PipelineConfig()
        args = _fake_server_args(cfg)
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(args)
            stage = Ideogram4TextEncodingStage(
                text_encoder=None, tokenizer=DummyTokenizer()
            )
        finally:
            set_global_server_args(prev_args)
        base = Req(
            sampling_params=Ideogram4SamplingParams(
                prompt="11 12",
                height=256,
                width=256,
                num_outputs_per_prompt=1,
            )
        )
        same = Req(
            sampling_params=Ideogram4SamplingParams(
                prompt="11 12",
                height=256,
                width=256,
                num_outputs_per_prompt=1,
            )
        )
        different_height = Req(
            sampling_params=Ideogram4SamplingParams(
                prompt="11 12",
                height=512,
                width=256,
                num_outputs_per_prompt=1,
            )
        )
        different_width = Req(
            sampling_params=Ideogram4SamplingParams(
                prompt="11 12",
                height=256,
                width=512,
                num_outputs_per_prompt=1,
            )
        )
        different_outputs = Req(
            sampling_params=Ideogram4SamplingParams(
                prompt="11 12",
                height=256,
                width=256,
                num_outputs_per_prompt=2,
            )
        )

        base_fingerprint = stage.build_dedup_fingerprint(base, args)
        self.assertEqual(base_fingerprint, stage.build_dedup_fingerprint(same, args))
        self.assertNotEqual(
            base_fingerprint, stage.build_dedup_fingerprint(different_height, args)
        )
        self.assertNotEqual(
            base_fingerprint, stage.build_dedup_fingerprint(different_width, args)
        )
        self.assertNotEqual(
            base_fingerprint, stage.build_dedup_fingerprint(different_outputs, args)
        )

        base.prompt_embeds = [torch.tensor([1.0])]
        base.prompt_embeds_mask = [torch.tensor([True])]
        base.extra["ideogram4"] = {
            "position_ids": torch.tensor([[1]]),
            "metadata": {"grid_h": 16},
        }
        stage.copy_deduplicated_outputs(base, same)

        self.assertIs(same.prompt_embeds[0], base.prompt_embeds[0])
        self.assertIs(same.prompt_embeds_mask[0], base.prompt_embeds_mask[0])
        self.assertIsNot(same.prompt_embeds, base.prompt_embeds)
        self.assertIn("ideogram4", same.extra)
        self.assertTrue(
            torch.equal(
                same.extra["ideogram4"]["position_ids"],
                base.extra["ideogram4"]["position_ids"],
            )
        )
        self.assertIsNot(
            same.extra["ideogram4"]["position_ids"],
            base.extra["ideogram4"]["position_ids"],
        )

    def test_ideogram_text_encoding_verifies_custom_outputs(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        args = _fake_server_args()
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(args)
            stage = Ideogram4TextEncodingStage(
                text_encoder=None, tokenizer=DummyTokenizer()
            )
        finally:
            set_global_server_args(prev_args)

        batch = Req(
            sampling_params=Ideogram4SamplingParams(
                prompt="11 12",
                height=256,
                width=256,
                num_outputs_per_prompt=1,
            )
        )
        self.assertTrue(stage.verify_input(batch, args).is_valid())

        batch.do_classifier_free_guidance = True
        batch.negative_prompt = []
        batch.negative_prompt_embeds = []
        batch.prompt_embeds = [torch.zeros(1, 4, 8)]
        batch.prompt_embeds_mask = [torch.ones(1, 4, dtype=torch.bool)]
        batch.extra["ideogram4"] = {"position_ids": torch.zeros(1, 4, 3)}

        self.assertTrue(stage.verify_output(batch, args).is_valid())

    def test_ideogram_denoising_component_names_from_pipeline_modules(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        transformer = FakeIdeogramTransformer()
        unconditional_transformer = FakeIdeogramTransformer()
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(_fake_server_args())
            stage = Ideogram4DenoisingStage(
                transformer=transformer,
                unconditional_transformer=unconditional_transformer,
                pipeline=_fake_ideogram_pipeline(
                    transformer, unconditional_transformer
                ),
            )
            uses = stage.component_uses(_fake_server_args(), "stage")
        finally:
            set_global_server_args(prev_args)

        self.assertEqual(
            [use.component_name for use in uses],
            ["transformer", "unconditional_transformer"],
        )

    def test_ideogram_attention_backend_is_declared_by_runtime_model(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        config = Ideogram4DiTConfig()
        self.assertEqual(
            Ideogram4Transformer2DModel._supported_attention_backends,
            {
                AttentionBackendEnum.FA,
                AttentionBackendEnum.TORCH_SDPA,
                AttentionBackendEnum.AMX_ATTN,
            },
        )
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(_fake_server_args())
            with patch(
                "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                return_value=1,
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(config, {})
        finally:
            set_global_server_args(prev_args)

        self.assertEqual(
            model.supported_attention_backends,
            Ideogram4Transformer2DModel._supported_attention_backends,
        )
        self.assertEqual(
            model.layers[0].attention.attn.backend,
            AttentionBackendEnum.TORCH_SDPA,
        )

    def test_ideogram_dit_meta_state_dict_matches_checkpoint_shapes(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            with patch(
                "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                return_value=1,
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(Ideogram4DiTConfig(), {})
        finally:
            set_global_server_args(prev_args)
        state = model.state_dict()
        self.assertEqual(len(state), 669)
        self.assertEqual(tuple(state["input_proj.weight"].shape), (4608, 128))
        self.assertEqual(tuple(state["input_proj.weight_scale"].shape), (4608,))
        self.assertEqual(
            tuple(state["layers.0.attention.qkv.weight"].shape), (13824, 4608)
        )
        self.assertEqual(state["layers.0.attention.qkv.weight"].dtype, FP8_WEIGHT_DTYPE)

    def test_distilled_ideogram_dit_uses_unquantized_linears(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            with patch(
                "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                return_value=1,
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(
                        Ideogram4DistilledDiTConfig(), {}
                    )
        finally:
            set_global_server_args(prev_args)

        self.assertIsInstance(model.input_proj.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(
            model.layers[0].attention.qkv.quant_method, UnquantizedLinearMethod
        )
        state = model.state_dict()
        self.assertEqual(tuple(state["input_proj.weight"].shape), (4608, 128))
        self.assertNotIn("input_proj.weight_scale", state)
        self.assertNotIn("layers.0.attention.qkv.weight_scale", state)

    def test_distilled_ideogram_maps_diffusers_attention_weights(self):
        mapping = get_param_names_mapping(
            Ideogram4DistilledDiTConfig().arch_config.param_names_mapping
        )
        weights = [
            ("layers.0.attention.to_q.weight", torch.full((2, 2), 1.0)),
            ("layers.0.attention.to_k.weight", torch.full((2, 2), 2.0)),
            ("layers.0.attention.to_v.weight", torch.full((2, 2), 3.0)),
            ("layers.0.attention.to_out.0.weight", torch.full((2, 2), 4.0)),
        ]

        mapped, _ = hf_to_custom_state_dict(iter(weights), mapping)

        torch.testing.assert_close(
            mapped["layers.0.attention.qkv.weight"],
            torch.cat([weight for _, weight in weights[:3]], dim=0),
        )
        torch.testing.assert_close(mapped["layers.0.attention.o.weight"], weights[3][1])

    def test_distilled_ideogram_dit_uses_tp_unquantized_linears(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        fake_tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            with (
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.ideogram.model_parallel_is_initialized",
                    return_value=True,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.ideogram.get_tp_world_size",
                    return_value=2,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
                    return_value=fake_tp_group,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                    return_value=1,
                ),
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(
                        Ideogram4DistilledDiTConfig(), {}
                    )
        finally:
            set_global_server_args(prev_args)

        self.assertIsInstance(model.input_proj, Ideogram4ColumnParallelLinear)
        self.assertIsInstance(
            model.layers[0].attention.qkv, Ideogram4MergedColumnParallelLinear
        )
        self.assertIsInstance(model.layers[0].attention.o, Ideogram4RowParallelLinear)
        self.assertIsInstance(model.input_proj.quant_method, UnquantizedLinearMethod)
        self.assertEqual(tuple(model.input_proj.weight.shape), (2304, 128))
        self.assertEqual(
            tuple(model.layers[0].attention.qkv.weight.shape), (6912, 4608)
        )
        self.assertEqual(tuple(model.layers[0].attention.o.weight.shape), (4608, 2304))

    def test_ideogram_dit_uses_tp_fp8_linears_when_tp_is_initialized(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        fake_tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            with (
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.ideogram.model_parallel_is_initialized",
                    return_value=True,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.ideogram.get_tp_world_size",
                    return_value=2,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
                    return_value=fake_tp_group,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8.get_tp_group",
                    return_value=fake_tp_group,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                    return_value=1,
                ),
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(Ideogram4DiTConfig(), {})
        finally:
            set_global_server_args(prev_args)

        self.assertIsInstance(model.input_proj, WeightOnlyFP8ColumnParallelLinear)
        self.assertEqual(tuple(model.input_proj.weight.shape), (2304, 128))
        self.assertEqual(
            tuple(model.layers[0].attention.qkv.weight.shape), (6912, 4608)
        )

    def test_ideogram_dit_nvfp4_quant_config_uses_native_fp4_linears(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=[
                "input_proj",
                "llm_cond_proj",
                "t_embedding.*",
                "adaln_proj",
                "layers.*.adaln_modulation",
                "final_layer.*",
            ],
        )
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            with (
                patch(
                    "sglang.multimodal_gen.runtime.layers.quantization.modelopt.config.current_platform.get_device_capability",
                    return_value=DeviceCapability(10, 0),
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                    return_value=1,
                ),
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(
                        Ideogram4DiTConfig(),
                        {},
                        quant_config=quant_config,
                    )
        finally:
            set_global_server_args(prev_args)

        self.assertEqual(model.layers[0].attention.qkv.prefix, "layers.0.attention.qkv")
        self.assertIsInstance(
            model.layers[0].attention.qkv.quant_method,
            ModelOptFp4LinearMethod,
        )
        self.assertIsInstance(model.input_proj.quant_method, UnquantizedLinearMethod)

        state = model.state_dict()
        self.assertEqual(
            tuple(state["layers.0.attention.qkv.weight"].shape),
            (13824, 2304),
        )
        self.assertEqual(state["layers.0.attention.qkv.weight"].dtype, torch.uint8)
        self.assertEqual(
            tuple(state["layers.0.attention.qkv.weight_scale"].shape),
            (13824, 288),
        )
        self.assertEqual(
            state["layers.0.attention.qkv.weight_scale"].dtype,
            FP8_WEIGHT_DTYPE,
        )
        self.assertEqual(
            tuple(state["layers.0.attention.qkv.weight_scale_2"].shape),
            (1,),
        )
        self.assertEqual(
            tuple(state["layers.0.attention.qkv.input_scale"].shape),
            (1,),
        )

    def test_ideogram_dit_tp_nvfp4_uses_megatron_parallel_quant_linears(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        fake_tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
        )
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(
                SimpleNamespace(
                    attention_backend="torch_sdpa",
                    comfyui_mode=False,
                    kv_gather_degree=1,
                    sp_split_auto=False,
                )
            )
            with (
                patch(
                    "sglang.multimodal_gen.runtime.layers.quantization.modelopt.config.current_platform.get_device_capability",
                    return_value=DeviceCapability(10, 0),
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.ideogram.model_parallel_is_initialized",
                    return_value=True,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.ideogram.get_tp_world_size",
                    return_value=2,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
                    return_value=fake_tp_group,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
                    return_value=1,
                ),
            ):
                with torch.device("meta"):
                    model = Ideogram4Transformer2DModel(
                        Ideogram4DiTConfig(),
                        {},
                        quant_config=quant_config,
                    )
        finally:
            set_global_server_args(prev_args)

        self.assertFalse(model.layers[0].attention.qkv.gather_output)
        self.assertEqual(
            tuple(model.layers[0].attention.qkv.weight.shape), (6912, 2304)
        )
        self.assertIsInstance(
            model.layers[0].attention.qkv.quant_method,
            ModelOptFp4LinearMethod,
        )
        self.assertIsInstance(model.layers[0].attention.o, Ideogram4RowParallelLinear)
        self.assertTrue(model.layers[0].attention.o.input_is_parallel)
        self.assertFalse(model.layers[0].feed_forward.w1.gather_output)
        self.assertFalse(model.layers[0].feed_forward.w3.gather_output)
        self.assertIsInstance(
            model.layers[0].feed_forward.w2, Ideogram4RowParallelLinear
        )
        self.assertTrue(model.layers[0].feed_forward.w2.input_is_parallel)

    def test_bitsandbytes_tp_quant_state_uses_local_output_shard(self):
        param = torch.nn.Parameter(
            torch.empty(8, 1, dtype=torch.uint8), requires_grad=False
        )
        param.bnb_full_shape = (4, 8)
        param.bnb_local_shape = (2, 8)
        param.bnb_output_shard_start = 2
        param.bnb_input_shard_start = 0
        quant_state = FakeBnbQuantState(
            absmax=torch.arange(8, dtype=torch.float32),
            shape=torch.Size((4, 8)),
            code=torch.ones(16, dtype=torch.float32),
            blocksize=4,
            quant_type="nf4",
            dtype=torch.bfloat16,
        )

        sharded = _maybe_shard_bitsandbytes_4bit_quant_state(param, quant_state)

        self.assertEqual(sharded.shape, torch.Size((2, 8)))
        torch.testing.assert_close(sharded.absmax, torch.tensor([4.0, 5.0, 6.0, 7.0]))

    def test_assign_load_preserves_bitsandbytes_tp_attrs(self):
        class TinyModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.empty(8, 1, dtype=torch.uint8), requires_grad=False
                )
                self.weight.bnb_full_shape = (4, 8)
                self.weight.bnb_local_shape = (2, 8)
                self.weight.bnb_output_shard_start = 2
                self.weight.bnb_input_shard_start = 0

        model = TinyModule()
        load_model_from_full_model_state_dict(
            model,
            iter([("weight", torch.ones(8, 1, dtype=torch.uint8))]),
            torch.device("cpu"),
            param_dtype=None,
            strict=True,
            param_names_mapping=lambda name: (name, None, None),
        )

        self.assertEqual(model.weight.bnb_full_shape, (4, 8))
        self.assertEqual(model.weight.bnb_local_shape, (2, 8))
        self.assertEqual(model.weight.bnb_output_shard_start, 2)
        self.assertEqual(model.weight.bnb_input_shard_start, 0)

    def test_missing_weight_only_fp8_scale_is_fatal(self):
        with torch.device("meta"):
            model = WeightOnlyFP8Linear(3, 2, bias=False)
        weights = iter(
            [
                (
                    "weight",
                    torch.tensor(
                        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                        dtype=FP8_WEIGHT_DTYPE,
                    ),
                )
            ]
        )
        with self.assertRaisesRegex(ValueError, "Required checkpoint parameter"):
            load_model_from_full_model_state_dict(
                model,
                weights,
                torch.device("cpu"),
                param_dtype=None,
                strict=False,
                param_names_mapping=lambda name: (name, None, None),
            )

    def test_weight_only_fp8_load_accepts_explicit_scale(self):
        with torch.device("meta"):
            model = WeightOnlyFP8Linear(3, 2, bias=False)
        weights = iter(
            [
                (
                    "weight",
                    torch.tensor(
                        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                        dtype=FP8_WEIGHT_DTYPE,
                    ),
                ),
                ("weight_scale", torch.tensor([0.5, 2.0], dtype=torch.float32)),
            ]
        )
        load_model_from_full_model_state_dict(
            model,
            weights,
            torch.device("cpu"),
            param_dtype=None,
            strict=False,
            param_names_mapping=lambda name: (name, None, None),
        )
        self.assertEqual(model.weight.dtype, FP8_WEIGHT_DTYPE)
        self.assertEqual(model.weight_scale.dtype, torch.float32)

    def test_weight_only_fp8_w8a8_gemm_defaults_to_off(self):
        with patch.dict(os.environ, {W8A8_FP8_GEMM_ENV: "0"}):
            model = WeightOnlyFP8Linear(3, 2, bias=False)

        self.assertFalse(model.enable_fused_w8a8)

    def test_weight_only_fp8_w8a8_gemm_env_opt_in(self):
        with patch.dict(os.environ, {W8A8_FP8_GEMM_ENV: "1"}):
            model = WeightOnlyFP8Linear(3, 2, bias=False)

        self.assertTrue(model.enable_fused_w8a8)

    def test_weight_only_fp8_w8a8_gemm_explicit_flag_overrides_env(self):
        with patch.dict(os.environ, {W8A8_FP8_GEMM_ENV: "1"}):
            model = WeightOnlyFP8Linear(3, 2, bias=False, enable_fused_w8a8=False)

        self.assertFalse(model.enable_fused_w8a8)

    def test_ideogram_text_encoder_post_config_hook_preserves_local_arch(self):
        config = Ideogram4TextEncoderConfig()
        config.arch_config.architectures = ["RemoteQwen3VLTextModel"]
        config.arch_config.ideogram_fp8_weight_only = False
        config.post_diffusers_config_update()
        self.assertEqual(
            config.arch_config.architectures, ["IdeogramQwen3VLTextEncoder"]
        )
        self.assertTrue(config.arch_config.ideogram_fp8_weight_only)
        self.assertFalse(config.arch_config.ideogram_bnb_4bit_weight_only)
        self.assertFalse(config.arch_config.requires_gpu_resident_text_encoder)

    def test_ideogram_text_encoder_post_config_hook_uses_bnb_for_nf4(self):
        config = Ideogram4TextEncoderConfig()
        config.update_model_arch(
            {
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                }
            }
        )

        self.assertEqual(
            config.arch_config.architectures, ["IdeogramQwen3VLTextEncoder"]
        )
        self.assertTrue(config.arch_config.ideogram_bnb_4bit_weight_only)
        self.assertFalse(config.arch_config.ideogram_fp8_weight_only)
        self.assertTrue(config.arch_config.requires_gpu_resident_text_encoder)

    def test_ideogram_nf4_text_encoder_is_replicated_under_tp(self):
        config = Ideogram4TextEncoderConfig()
        config.update_model_arch(
            {
                "quantization_config": {
                    "quant_method": "bitsandbytes",
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                }
            }
        )
        config.arch_config.text_config = Qwen3VLTextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            pad_token_id=0,
        )

        with (
            patch(
                "sglang.multimodal_gen.runtime.models.encoders.ideogram.BitsAndBytesConfig.from_config",
                return_value=object(),
            ),
            patch(
                "sglang.multimodal_gen.runtime.models.encoders.ideogram.Qwen3VLTextModel"
            ) as text_model,
        ):
            text_model.return_value = torch.nn.Identity()
            IdeogramQwen3VLTextEncoder(config)

        self.assertTrue(text_model.call_args.kwargs["replicate_projections"])

    def test_denoise_and_decode_shape_check(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        cfg = Ideogram4PipelineConfig()
        args = _fake_server_args(cfg)
        device = get_local_torch_device()
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(args)
            transformer = FakeIdeogramTransformer()
            unconditional_transformer = FakeIdeogramTransformer()
            denoise_stage = Ideogram4DenoisingStage(
                transformer=transformer,
                unconditional_transformer=unconditional_transformer,
                pipeline=_fake_ideogram_pipeline(
                    transformer, unconditional_transformer
                ),
            )
            decode_stage = Ideogram4DecodingStage(vae=FakeIdeogramVAE())
            batch = Req(
                sampling_params=Ideogram4SamplingParams(
                    prompt="11 12",
                    height=256,
                    width=256,
                    preset="V4_TURBO_12",
                    suppress_logs=True,
                )
            )
            batch.latents = torch.zeros(1, 1, 128, device=device)
            batch.raw_latent_shape = batch.latents.shape
            batch.prompt_embeds = [torch.zeros(1, 2, 8, device=device)]
            batch.extra["ideogram4"] = {
                "max_text_tokens": 1,
                "num_image_tokens": 1,
                "position_ids": torch.zeros(1, 2, 3, dtype=torch.long, device=device),
                "segment_ids": torch.ones(1, 2, dtype=torch.long, device=device),
                "indicator": torch.tensor(
                    [[LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR]],
                    dtype=torch.long,
                    device=device,
                ),
                "grid_h": 1,
                "grid_w": 1,
            }
            denoised = denoise_stage.forward(batch, args)
            self.assertEqual(tuple(denoised.latents.shape), (1, 1, 128))
            decoded = decode_stage.forward(denoised, args)
        finally:
            set_global_server_args(prev_args)

        self.assertEqual(tuple(decoded.output.shape), (1, 3, 2, 2))

    def test_ideogram_bcg_padded_positive_output_is_cropped(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        cfg = Ideogram4PipelineConfig()
        args = _fake_server_args(cfg)
        device = get_local_torch_device()
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(args)
            transformer = FakeIdeogramTransformer()
            unconditional_transformer = FakeIdeogramTransformer()
            stage = Ideogram4DenoisingStage(
                transformer=transformer,
                unconditional_transformer=unconditional_transformer,
                pipeline=_fake_ideogram_pipeline(
                    transformer, unconditional_transformer
                ),
            )
            batch = Req(
                sampling_params=Ideogram4SamplingParams(
                    prompt="11 12",
                    height=256,
                    width=512,
                    preset="V4_TURBO_12",
                    suppress_logs=True,
                )
            )
            batch.prompt_embeds = [torch.zeros(1, 3, 8, device=device)]
            batch.extra["ideogram4"] = {
                "max_text_tokens": 1,
                "num_image_tokens": 2,
                "position_ids": torch.zeros(1, 3, 3, dtype=torch.long, device=device),
                "segment_ids": torch.ones(1, 3, dtype=torch.long, device=device),
                "indicator": torch.tensor(
                    [
                        [
                            LLM_TOKEN_INDICATOR,
                            OUTPUT_IMAGE_INDICATOR,
                            OUTPUT_IMAGE_INDICATOR,
                        ]
                    ],
                    dtype=torch.long,
                    device=device,
                ),
            }
            ctx = DenoisingContext(
                scheduler=None,
                extra_step_kwargs={},
                target_dtype=torch.float32,
                autocast_enabled=False,
                timesteps=torch.tensor([0], device=device),
                num_inference_steps=1,
                num_warmup_steps=0,
                image_kwargs={},
                pos_cond_kwargs={},
                neg_cond_kwargs={},
                latents=torch.zeros(1, 2, 128, device=device),
                boundary_timestep=None,
                z=None,
                reserved_frames_mask=None,
                seq_len=None,
                guidance=torch.ones(1, device=device),
                is_warmup=False,
                extra={
                    "ideogram4_schedule_values": torch.tensor(
                        [1.0, 0.0], device=device
                    ),
                    "ideogram4_schedule_deltas": torch.tensor([1.0], device=device),
                    "ideogram4_guidance_schedule": torch.tensor([1.0], device=device),
                    "ideogram4_text_z_padding": torch.zeros(1, 1, 128, device=device),
                    "ideogram4_attn_mask": torch.ones(
                        1, 3, dtype=torch.bool, device=device
                    ),
                    "ideogram4_attn_mask_meta": None,
                    "ideogram4_neg_position_ids": torch.zeros(
                        1, 2, 3, dtype=torch.long, device=device
                    ),
                    "ideogram4_neg_segment_ids": torch.ones(
                        1, 2, dtype=torch.long, device=device
                    ),
                    "ideogram4_neg_indicator": torch.full(
                        (1, 2),
                        OUTPUT_IMAGE_INDICATOR,
                        dtype=torch.long,
                        device=device,
                    ),
                    "ideogram4_neg_attn_mask": torch.ones(
                        1, 2, dtype=torch.bool, device=device
                    ),
                    "ideogram4_neg_attn_mask_meta": None,
                    "ideogram4_neg_llm_features": torch.zeros(1, 2, 8, device=device),
                    "ideogram4_llm_cond": {},
                },
            )
            step = DenoisingStepState(
                step_index=0,
                t_host=torch.tensor(0),
                t_device=torch.tensor(0, device=device),
                t_int=0,
                current_model=transformer,
                current_guidance_scale=None,
                attn_metadata=None,
            )

            def fake_run(current_model, call_kwargs, *_):
                if current_model is transformer:
                    out = torch.zeros(1, 5, 128, device=device)
                    out[:, 1:3] = 4.0
                    out[:, 3:] = 99.0
                    return out
                return torch.ones(1, 2, 128, device=device)

            with patch.object(stage, "_run_ideogram_transformer", side_effect=fake_run):
                stage._run_denoising_step(ctx, step, batch, args)
            for skip_unconditional, unconditional in (
                (True, unconditional_transformer),
                (False, None),
            ):
                with self.subTest(skip_unconditional=skip_unconditional):
                    ctx.latents.zero_()
                    ctx.extra["ideogram4_skip_unconditional"] = skip_unconditional
                    stage.unconditional_transformer = unconditional
                    with patch.object(
                        stage, "_run_ideogram_transformer", side_effect=fake_run
                    ) as run:
                        stage._run_denoising_step(ctx, step, batch, args)
                    self.assertEqual(run.call_count, 1)
                    self.assertIs(run.call_args.args[0], transformer)
        finally:
            set_global_server_args(prev_args)

        self.assertEqual(tuple(ctx.latents.shape), (1, 2, 128))
        self.assertTrue(
            torch.allclose(ctx.latents, torch.full((1, 2, 128), 4.0, device=device))
        )

    def test_text_input_builder_matches_official_layout(self):
        prev_args = None
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            cfg = Ideogram4PipelineConfig()
            args = SimpleNamespace(pipeline_config=cfg, comfyui_mode=False)
            set_global_server_args(args)
            stage = Ideogram4TextEncodingStage(
                text_encoder=None, tokenizer=DummyTokenizer()
            )
            inputs = stage._build_inputs(["11 12 13", "21"], 256, 256, args)
        finally:
            set_global_server_args(prev_args)

        self.assertEqual(inputs["grid_h"], 16)
        self.assertEqual(inputs["grid_w"], 16)
        self.assertEqual(inputs["num_image_tokens"], 256)
        self.assertEqual(inputs["max_text_tokens"], 3)
        self.assertEqual(inputs["token_ids"][0, :3].tolist(), [11, 12, 13])
        self.assertEqual(inputs["token_ids"][1, :2].tolist(), [0, 0])
        self.assertTrue(
            torch.all(inputs["indicator"][0, :3] == LLM_TOKEN_INDICATOR).item()
        )
        self.assertTrue(
            torch.all(inputs["indicator"][0, 3:] == OUTPUT_IMAGE_INDICATOR).item()
        )
        self.assertEqual(inputs["position_ids"][0, 3, 0].item(), IMAGE_POSITION_OFFSET)

    def test_text_input_builder_rejects_unsupported_resolution(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module

        prev_args = server_args_module._global_server_args
        try:
            cfg = Ideogram4PipelineConfig()
            args = SimpleNamespace(pipeline_config=cfg, comfyui_mode=False)
            set_global_server_args(args)
            stage = Ideogram4TextEncodingStage(
                text_encoder=None, tokenizer=DummyTokenizer()
            )
            with self.assertRaisesRegex(ValueError, "between 256 and 2048"):
                stage._build_inputs(["11"], 128, 256, args)
        finally:
            set_global_server_args(prev_args)


class TestIdeogram4RequestSizeAlignment(unittest.TestCase):
    @staticmethod
    def _server_args():
        return SimpleNamespace(
            model_path="ideogram-ai/ideogram-4-fp8",
            model_id=None,
            backend="sglang",
            performance_mode="manual",
            pipeline_class_name=None,
            pipeline_config=Ideogram4PipelineConfig(),
            output_path=None,
            comfyui_mode=False,
            enable_cfg_parallel=False,
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            enable_trace=False,
            attention_backend_config={},
            num_gpus=1,
            warmup_steps=1,
            warmup_num_frames=None,
        )

    def test_http_size_aligns_to_the_patch_grid(self):
        import sglang.multimodal_gen.runtime.server_args as server_args_module
        from sglang.multimodal_gen.configs.sample.sampling_params import (
            SamplingParams,
        )
        from sglang.multimodal_gen.configs.task_type import DataType
        from sglang.multimodal_gen.runtime.entrypoints.openai import (
            utils as openai_utils,
        )

        cases = [
            ({"size": "1920x1080"}, (1920, 1072)),
            ({"size": "854x480"}, (848, 480)),
            ({"size": "1000x1000"}, (992, 992)),
            ({"width": 1080, "height": 1920}, (1072, 1920)),
            ({"size": "1280x720"}, (1280, 720)),
            ({"size": "1024x1024"}, (1024, 1024)),
        ]
        args = self._server_args()
        prev_args = server_args_module._global_server_args
        try:
            set_global_server_args(args)
            stage = Ideogram4TextEncodingStage(
                text_encoder=None, tokenizer=DummyTokenizer()
            )
            for fields, expected in cases:
                with self.subTest(fields=fields):
                    with (
                        patch.object(
                            openai_utils, "get_global_server_args", return_value=args
                        ),
                        patch.object(
                            SamplingParams,
                            "from_pretrained",
                            return_value=Ideogram4SamplingParams(),
                        ),
                    ):
                        sampling = openai_utils.build_sampling_params(
                            "size",
                            prompt="11",
                            request_data_type=DataType.IMAGE,
                            num_frames=1,
                            **fields,
                        )
                    self.assertEqual((sampling.width, sampling.height), expected)
                    stage._build_inputs(["11"], sampling.height, sampling.width, args)
        finally:
            set_global_server_args(prev_args)

    def test_warmup_resolution_aligns_to_the_patch_grid(self):
        from sglang.multimodal_gen.runtime.warmup.request_builder import (
            build_warmup_reqs,
        )

        with patch(
            "sglang.multimodal_gen.runtime.warmup.request_builder.get_model_sampling_defaults",
            return_value=Ideogram4SamplingParams(),
        ):
            reqs = build_warmup_reqs(
                self._server_args(),
                warmup_resolutions=["1920x1080"],
                warmup_input_path=None,
                server_based_warmup=True,
            )
        self.assertEqual([(r.width, r.height) for r in reqs], [(1920, 1072)])


def _write_ideogram_shard(tmp_path, tensors, name="model.safetensors"):
    path = tmp_path / name
    save_file(tensors, str(path))
    return str(path)


@pytest.mark.parametrize(
    "prefix", ["input_proj", "language_model.layers.0.self_attn.q_proj"]
)
@pytest.mark.parametrize(
    "sharded,scale_dtype", [(False, torch.float32), (True, torch.bfloat16)]
)
def test_ideogram_checkpoint_fp8_with_scales(tmp_path, prefix, sharded, scale_dtype):
    """A weight and its row scales can be stored in different shards."""
    weights = {
        f"{prefix}.weight": torch.zeros(4, 8).to(FP8_WEIGHT_DTYPE),
        "norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    scales = {f"{prefix}.weight_scale": torch.ones(4, dtype=scale_dtype)}
    if sharded:
        paths = [
            _write_ideogram_shard(tmp_path, weights, "weights.safetensors"),
            _write_ideogram_shard(tmp_path, scales, "scales.safetensors"),
        ]
    else:
        paths = [_write_ideogram_shard(tmp_path, weights | scales)]
    assert inspect_ideogram_safetensors(paths) == "fp8"


def test_ideogram_checkpoint_bf16(tmp_path):
    path = _write_ideogram_shard(
        tmp_path,
        {
            "input_proj.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
            "input_proj.bias": torch.zeros(4, dtype=torch.bfloat16),
        },
    )
    assert inspect_ideogram_safetensors([path]) == "bf16"


def test_ideogram_checkpoint_missing_scale(tmp_path):
    path = _write_ideogram_shard(
        tmp_path, {"input_proj.weight": torch.zeros(4, 8).to(FP8_WEIGHT_DTYPE)}
    )
    with pytest.raises(ValueError, match="input_proj.weight.*missing scale"):
        inspect_ideogram_safetensors([path])


@pytest.mark.parametrize("layout", ["bf16", "mixed", "orphan"])
def test_ideogram_checkpoint_rejects_scale_without_fp8_weight(tmp_path, layout):
    """A scale needs its own FP8 weight even if another projection is FP8."""
    tensors = {"input_proj.weight_scale": torch.ones(4, dtype=torch.bfloat16)}
    if layout != "orphan":
        tensors["input_proj.weight"] = torch.zeros(4, 8, dtype=torch.bfloat16)
    if layout != "bf16":
        tensors["output_proj.weight"] = torch.zeros(4, 8).to(FP8_WEIGHT_DTYPE)
        tensors["output_proj.weight_scale"] = torch.ones(4)

    path = _write_ideogram_shard(tmp_path, tensors)
    with pytest.raises(ValueError, match=r"input_proj\.weight_scale.*FP8 weight"):
        inspect_ideogram_safetensors([path])


@pytest.mark.parametrize("shape", [(1,), (4, 1), (8,)])
def test_ideogram_checkpoint_invalid_scale_shape(tmp_path, shape):
    path = _write_ideogram_shard(
        tmp_path,
        {
            "input_proj.weight": torch.zeros(4, 8).to(FP8_WEIGHT_DTYPE),
            "input_proj.weight_scale": torch.ones(shape),
        },
    )
    with pytest.raises(ValueError, match="Invalid row-wise scale.*input_proj.weight"):
        inspect_ideogram_safetensors([path])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e5m2])
def test_ideogram_checkpoint_unsupported_layout(tmp_path, dtype):
    path = _write_ideogram_shard(
        tmp_path, {"input_proj.weight": torch.zeros(4, 8).to(dtype)}
    )
    with pytest.raises(ValueError, match="Ideogram"):
        inspect_ideogram_safetensors([path])


def test_ideogram_checkpoint_rejects_empty_input():
    with pytest.raises(ValueError, match="No tensors"):
        inspect_ideogram_safetensors([])


def test_ideogram_checkpoint_duplicate_tensor(tmp_path):
    path = _write_ideogram_shard(tmp_path, {"input_proj.weight": torch.zeros(4, 8)})
    with pytest.raises(ValueError, match="Duplicate.*input_proj.weight"):
        inspect_ideogram_safetensors([path, path])


def test_ideogram_checkpoint_only_reads_headers(tmp_path, monkeypatch):
    path = _write_ideogram_shard(
        tmp_path, {"input_proj.weight": torch.zeros(4, 8, dtype=torch.bfloat16)}
    )

    @contextmanager
    def open_headers(*args, **kwargs):
        with safe_open(*args, **kwargs) as checkpoint:
            yield SimpleNamespace(keys=checkpoint.keys, get_slice=checkpoint.get_slice)

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.loader.checkpoints.ideogram.safe_open",
        open_headers,
    )
    assert inspect_ideogram_safetensors([path]) == "bf16"


def _tiny_ideogram_dit():
    config = Ideogram4DistilledDiTConfig()
    for key, value in dict(
        adaln_dim=16,
        attention_head_dim=16,
        in_channels=8,
        intermediate_size=32,
        llm_features_dim=24,
        mrope_section=(4, 2, 2),
        num_attention_heads=2,
        num_layers=2,
    ).items():
        setattr(config.arch_config, key, value)
    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
        return_value=1,
    ):
        model = Ideogram4Transformer2DModel(config, {})
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(0.2 * torch.randn(param.shape, generator=generator))
    model.post_load_weights()
    return model.to(torch.bfloat16)


def test_llm_conditioning_is_projected_once_per_branch(request):
    """The masked LLM projection (a K=53248 GEMM at full size) is request-constant:
    the stage projects it on a branch's first step and reuses it bitwise."""
    request.getfixturevalue("single_process_model_parallel")
    set_global_server_args(_fake_server_args())
    model = _tiny_ideogram_dit()
    generator = torch.Generator().manual_seed(1)
    indicator = torch.tensor([[LLM_TOKEN_INDICATOR] * 3 + [OUTPUT_IMAGE_INDICATOR] * 4])
    inputs = dict(
        llm_features=torch.randn(1, 7, 24, generator=generator),
        position_ids=torch.arange(7).view(1, 7, 1).expand(1, 7, 3),
        segment_ids=torch.ones(1, 7, dtype=torch.long),
        indicator=indicator,
    )
    steps = [
        (torch.randn(1, 7, 8, generator=generator), torch.tensor([value]))
        for value in (0.9, 0.5, 0.1)
    ]
    stage = object.__new__(Ideogram4DenoisingStage)
    stage._maybe_get_bcg_runner = lambda current_model: None
    cache = {}
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        expected = [model(x=x, t=t, **inputs) for x, t in steps]
        with patch.object(
            model, "project_llm_features", wraps=model.project_llm_features
        ) as project:
            actual = [
                stage._run_ideogram_transformer(
                    model, dict(inputs, x=x, t=t), cache, "positive"
                )
                for x, t in steps
            ]
    assert project.call_count == 1
    for out, reference in zip(actual, expected):
        torch.testing.assert_close(out, reference, atol=0, rtol=0)

    # BCG replays pad the raw features with the sequence, so they pass through
    stage._maybe_get_bcg_runner = lambda current_model: object()
    stage._bcg_run = Mock(return_value=expected[0])
    call_kwargs = dict(inputs, x=steps[0][0], t=steps[0][1])
    stage._run_ideogram_transformer(model, call_kwargs, {}, "positive")
    assert stage._bcg_run.call_args.args[1] is call_kwargs


def test_decode_reuses_uploaded_latent_constants():
    stage = Ideogram4DecodingStage(vae=FakeIdeogramVAE())
    stage.use_declared_component = lambda **kwargs: nullcontext(stage.vae)
    args = _fake_server_args()
    latents = torch.randn(1, 4, 128, generator=torch.Generator().manual_seed(0))
    stats = []
    for _ in range(2):
        batch = Req(sampling_params=Ideogram4SamplingParams(prompt="x"))
        batch.latents = latents
        batch.extra["ideogram4"] = {"grid_h": 2, "grid_w": 2}
        output = stage.forward(batch, args).output
        stats.append(stage.latent_stats[(latents.dtype, get_local_torch_device())])
    scale, shift = (torch.tensor(v) for v in (LATENT_SCALE, LATENT_SHIFT))
    z = (latents * scale + shift).view(1, 2, 2, 2, 2, 32)
    z = z.permute(0, 5, 1, 3, 2, 4).reshape(1, 32, 4, 4)[:, :3]
    expected = (z.to(torch.bfloat16) / 2 + 0.5).clamp(0, 1)
    torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
    # the second request scales with the first request's device tensors
    assert stats[0] is stats[1]


if __name__ == "__main__":
    unittest.main()


@pytest.mark.usefixtures("srt_runtime")
def test_ideogram_text_encoder_runs_weight_only_fp8_projections():
    """srt's fused projections hold one weight-only FP8 layer per checkpoint
    projection; the output projections leave the reduction to srt's layer
    boundary."""
    config = Ideogram4TextEncoderConfig()
    config.post_diffusers_config_update()
    config.arch_config.text_config = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    import sglang.multimodal_gen.runtime.server_args as server_args_module

    prev_args = server_args_module._global_server_args
    try:
        set_global_server_args(
            SimpleNamespace(
                attention_backend="torch_sdpa",
                comfyui_mode=False,
                kv_gather_degree=1,
                sp_split_auto=False,
            )
        )
        with patch.dict(os.environ, {W8A8_FP8_GEMM_ENV: "1"}), torch.device("meta"):
            encoder = IdeogramQwen3VLTextEncoder(config)
    finally:
        set_global_server_args(prev_args)

    layer = encoder.language_model.layers[0]
    for fused, names in (
        (layer.self_attn.qkv_proj, ("q_proj", "k_proj", "v_proj")),
        (layer.mlp.gate_up_proj, ("gate_proj", "up_proj")),
    ):
        for name in names:
            projection = getattr(fused, name)
            assert isinstance(projection, WeightOnlyFP8ColumnParallelLinear)
            assert not projection.enable_fused_w8a8
            assert not projection.gather_output
    for fused, name in (
        (layer.self_attn.o_proj, "o_proj"),
        (layer.mlp.down_proj, "down_proj"),
    ):
        projection = getattr(fused, name)
        assert isinstance(projection, WeightOnlyFP8RowParallelLinear)
        assert projection.input_is_parallel
        assert not projection.reduce_results


def _tp2_rank1_fp8_layer(*, include_o_proj: bool = True, compute_dtype=None):
    tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = torch.nn.Module()
    layer.self_attn.qkv_proj.q_proj = WeightOnlyFP8ColumnParallelLinear(
        8,
        16,
        bias=False,
        compute_dtype=compute_dtype,
        gather_output=False,
        tp_group=tp_group,
        enable_fused_w8a8=False,
    )
    if include_o_proj:
        layer.self_attn.o_proj = torch.nn.Module()
        layer.self_attn.o_proj.o_proj = WeightOnlyFP8RowParallelLinear(
            16,
            8,
            bias=False,
            compute_dtype=compute_dtype,
            input_is_parallel=True,
            reduce_results=False,
            tp_group=tp_group,
            enable_fused_w8a8=False,
        )
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = torch.nn.Module()
    layer.mlp.gate_up_proj.weight = torch.nn.Parameter(
        torch.zeros(16, 8), requires_grad=False
    )
    return layer


def _tp2_rank1_ideogram_fp8_encoder(*, offloaded: bool = False, compute_dtype=None):
    encoder = IdeogramQwen3VLTextEncoder.__new__(IdeogramQwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder._uses_bitsandbytes_4bit = False
    encoder._uses_weight_only_fp8 = True
    encoder.language_model = torch.nn.Module()
    encoder.language_model.layers = torch.nn.ModuleList(
        [_tp2_rank1_fp8_layer(compute_dtype=compute_dtype)]
    )
    if not offloaded:
        return encoder, None

    # layerwise offload keeps the rank-local tensors on CPU behind (1,) placeholders
    cpu_weights = {
        name: torch.zeros_like(param.data) for name, param in encoder.named_parameters()
    }
    for param in encoder.parameters():
        param.data = torch.empty((1,), dtype=param.dtype)

    def update_cpu_weights(weights):
        updated = set()
        for name, tensor in weights.items():
            if name in cpu_weights:
                assert cpu_weights[name].shape == tensor.shape
                assert cpu_weights[name].dtype == tensor.dtype
                cpu_weights[name].copy_(tensor)
                updated.add(name)
        return updated

    encoder.layerwise_offload_managers = [
        SimpleNamespace(
            enabled=True,
            get_cpu_weight=cpu_weights.get,
            cpu_weight_is_writable=lambda name: True,
            update_cpu_weights=update_cpu_weights,
        )
    ]
    return encoder, cpu_weights


def _simulate_fp8_promotion(linear, dtype=torch.bfloat16):
    """Mirror _maybe_promote_fp8_weight on CPU: replace weight with a plain
    compute-dtype Parameter (dropping loader attrs) and mark decided."""
    dequant = dequantize_rowwise_fp8_weight(linear.weight, linear.weight_scale, dtype)
    linear.weight = torch.nn.Parameter(dequant, requires_grad=False)
    linear._fp8_dequant_decided = True


def _fp8_test_tensors(seed: int, *, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    rank1_q_w = (torch.randn(8, 8, generator=gen) * 0.5).to(FP8_WEIGHT_DTYPE).to(device)
    rank1_q_s = (
        torch.tensor([0.25, 0.5, 1.5, 2.5, 4.0, 0.125, 3.0, 0.75], dtype=torch.float32)
        * (1.0 + 0.1 * seed)
    ).to(device)
    rank1_o_w = (torch.randn(8, 8, generator=gen) * 0.5).to(FP8_WEIGHT_DTYPE).to(device)
    rank1_o_s = (
        torch.tensor(
            [2.0, 0.375, 1.25, 3.5, 0.5, 2.25, 0.75, 1.75], dtype=torch.float32
        )
        * (1.0 + 0.1 * seed)
    ).to(device)
    return rank1_q_w, rank1_q_s, rank1_o_w, rank1_o_s


def _assert_same_bytes(got, want, name):
    """NaN-safe identity check for a parameter that must not have moved.

    Uninitialized FP8 parameters hold NaN bit patterns, and `torch.equal`
    reports NaN != NaN even when not a single byte changed.
    """
    assert got.dtype == want.dtype and got.shape == want.shape, name
    assert torch.equal(
        got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)
    ), name


def test_ideogram_fp8_tp2_rank_local_and_full_width_updates():
    encoder, cpu_weights = _tp2_rank1_ideogram_fp8_encoder(offloaded=True)
    params = dict(encoder.named_parameters())
    q_scale_param = "language_model.layers.0.self_attn.qkv_proj.q_proj.weight_scale"
    q_weight_param = "language_model.layers.0.self_attn.qkv_proj.q_proj.weight"
    o_weight_param = "language_model.layers.0.self_attn.o_proj.o_proj.weight"

    assert (
        encoder.checkpoint_parameter_name(
            "language_model.layers.0.self_attn.q_proj.weight_scale", params
        )
        == q_scale_param
    )
    assert (
        encoder.checkpoint_parameter_name(
            "language_model.layers.0.self_attn.o_proj.weight", params
        )
        == o_weight_param
    )
    # fused shards and ignored checkpoint keys must stay on the loader path
    assert (
        encoder.checkpoint_parameter_name(
            "language_model.layers.0.mlp.gate_proj.weight", params
        )
        is None
    )
    assert (
        encoder.checkpoint_parameter_name("visual.patch_embed.proj.weight", params)
        is None
    )
    assert (
        encoder.checkpoint_parameter_name("language_model.rotary_emb.inv_freq", params)
        is None
    )

    # rank 1 receives its own rank-local shard under checkpoint names: no second narrow
    rank1_scale = torch.arange(1, 9, dtype=torch.float32)
    rank1_q_weight = (
        torch.arange(64, dtype=torch.float32).reshape(8, 8).to(FP8_WEIGHT_DTYPE)
    )
    rank1_o_weight = (
        torch.arange(64, 128, dtype=torch.float32).reshape(8, 8).to(FP8_WEIGHT_DTYPE)
    )
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight_scale", rank1_scale),
                ("language_model.layers.0.self_attn.q_proj.weight", rank1_q_weight),
                ("language_model.layers.0.self_attn.o_proj.weight", rank1_o_weight),
            ]
        ),
    )
    assert torch.equal(cpu_weights[q_scale_param], rank1_scale)
    assert torch.equal(cpu_weights[q_weight_param], rank1_q_weight)
    assert torch.equal(cpu_weights[o_weight_param], rank1_o_weight)

    # full-width checkpoint tensors still shard through the FP8 weight_loader
    full_scale = torch.arange(101, 117, dtype=torch.float32)
    full_q_weight = (
        torch.arange(128, dtype=torch.float32).reshape(16, 8).to(FP8_WEIGHT_DTYPE)
    )
    full_o_weight = (
        torch.arange(128, dtype=torch.float32).reshape(8, 16).to(FP8_WEIGHT_DTYPE)
    )
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight_scale", full_scale),
                ("language_model.layers.0.self_attn.q_proj.weight", full_q_weight),
                ("language_model.layers.0.self_attn.o_proj.weight", full_o_weight),
            ]
        ),
    )
    assert torch.equal(cpu_weights[q_scale_param], full_scale[8:])
    assert torch.equal(cpu_weights[q_weight_param], full_q_weight[8:])
    assert torch.equal(cpu_weights[o_weight_param], full_o_weight[:, 8:])


def test_qwen3vl_split_projection_tp2_rank_local_update_and_tied_head_guard():
    text_model = Qwen3VLTextModel.__new__(Qwen3VLTextModel)
    torch.nn.Module.__init__(text_model)
    layer = _tp2_rank1_fp8_layer(include_o_proj=False)
    text_model.layers = torch.nn.ModuleList([layer])
    text_model.embed_tokens = torch.nn.Module()
    text_model.embed_tokens.weight = torch.nn.Parameter(
        torch.zeros(4, 8), requires_grad=False
    )

    text_params = dict(text_model.named_parameters())
    assert (
        text_model.checkpoint_parameter_name(
            "layers.0.self_attn.q_proj.weight_scale", text_params
        )
        == "layers.0.self_attn.qkv_proj.q_proj.weight_scale"
    )
    assert (
        text_model.checkpoint_parameter_name(
            "layers.0.mlp.gate_proj.weight", text_params
        )
        is None
    )

    rank1_weight = (
        torch.arange(64, dtype=torch.float32).reshape(8, 8).to(FP8_WEIGHT_DTYPE)
    )
    rank1_scale = torch.arange(1, 9, dtype=torch.float32)
    _load_weights_into_module(
        text_model,
        iter(
            [
                ("layers.0.self_attn.q_proj.weight", rank1_weight),
                ("layers.0.self_attn.q_proj.weight_scale", rank1_scale),
            ]
        ),
    )
    assert torch.equal(layer.self_attn.qkv_proj.q_proj.weight, rank1_weight)
    assert torch.equal(layer.self_attn.qkv_proj.q_proj.weight_scale, rank1_scale)

    # wrapped in Qwen3VLForConditionalGeneration with a tied lm_head copy
    vlm = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
    torch.nn.Module.__init__(vlm)
    vlm._lm_head_from_embedding = True
    vlm.model = torch.nn.Module()
    vlm.model.language_model = text_model
    vlm.lm_head = torch.nn.Linear(8, 4, bias=False)
    vlm.lm_head.weight.data.zero_()

    next_weight = (
        torch.arange(64, 128, dtype=torch.float32).reshape(8, 8).to(FP8_WEIGHT_DTYPE)
    )
    next_scale = torch.arange(11, 19, dtype=torch.float32)
    new_embed = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    _load_weights_into_module(
        vlm,
        iter(
            [
                ("model.language_model.layers.0.self_attn.q_proj.weight", next_weight),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight_scale",
                    next_scale,
                ),
                ("model.language_model.embed_tokens.weight", new_embed),
            ]
        ),
    )
    assert torch.equal(layer.self_attn.qkv_proj.q_proj.weight, next_weight)
    assert torch.equal(layer.self_attn.qkv_proj.q_proj.weight_scale, next_scale)
    # updates_need_full_tensor keeps the tied lm_head synced through load_weights
    assert torch.equal(text_model.embed_tokens.weight, new_embed)
    assert torch.equal(vlm.lm_head.weight, new_embed)


def _ideogram_4bit_encoder_with_sentinel():
    encoder = IdeogramQwen3VLTextEncoder.__new__(IdeogramQwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder._uses_bitsandbytes_4bit = True
    encoder._uses_weight_only_fp8 = False

    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = torch.nn.Module()
    layer.self_attn.qkv_proj.q_proj = torch.nn.Module()
    initial_bytes = torch.tensor([[11], [22], [33], [44]], dtype=torch.uint8)
    quant_state = object()
    param = torch.nn.Parameter(initial_bytes.clone(), requires_grad=False)
    param.use_bitsandbytes_4bit = True
    param.bnb_quant_state = quant_state
    layer.self_attn.qkv_proj.q_proj.weight = param

    encoder.language_model = torch.nn.Module()
    encoder.language_model.layers = torch.nn.ModuleList([layer])
    return encoder, param, initial_bytes, quant_state


def test_ideogram_4bit_rejects_tensor_and_disk_weight_updates_before_mutation(tmp_path):
    encoder, param, initial_bytes, quant_state = _ideogram_4bit_encoder_with_sentinel()
    transformer = torch.nn.Module()
    transformer.register_parameter(
        "probe", torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    )
    original_dir = tmp_path / "orig"
    original_dir.mkdir()
    pipeline = SimpleNamespace(
        modules={"transformer": transformer, "text_encoder": encoder},
        model_path=str(original_dir),
    )
    updater = WeightsUpdater(pipeline)

    exact_name = "language_model.layers.0.self_attn.qkv_proj.q_proj.weight"
    checkpoint_name = "language_model.layers.0.self_attn.q_proj.weight"
    replacement = torch.full_like(initial_bytes, 99)

    # tensor update with exact parameter name and matching local shape must not take write_local
    ok, message = updater.update_weights_from_tensor(
        [(exact_name, replacement)],
        target_modules=["text_encoder"],
    )
    assert not ok
    assert "bitsandbytes 4-bit Ideogram" in message
    assert torch.equal(param.data, initial_bytes)
    assert param.bnb_quant_state is quant_state

    # multi-module tensor update with checkpoint alias must reject before touching transformer
    ok, message = updater.update_weights_from_tensor(
        {
            "transformer": [("probe", torch.ones(2))],
            "text_encoder": [(checkpoint_name, replacement)],
        },
        target_modules=["transformer", "text_encoder"],
    )
    assert not ok
    assert "bitsandbytes 4-bit Ideogram" in message
    assert torch.equal(transformer.probe.data, torch.zeros(2))
    assert torch.equal(param.data, initial_bytes)
    assert param.bnb_quant_state is quant_state

    # direct helper calls also reject before choosing local copy vs loader
    with pytest.raises(NotImplementedError, match="bitsandbytes 4-bit Ideogram"):
        _load_weights_into_module(encoder, iter([(exact_name, replacement)]))
    with pytest.raises(NotImplementedError, match="bitsandbytes 4-bit Ideogram"):
        _update_with_module_loader(encoder, iter([(exact_name, replacement)]))
    assert torch.equal(param.data, initial_bytes)
    assert param.bnb_quant_state is quant_state

    # disk update rejects upfront before writing earlier modules or starting rollback
    new_checkpoint = tmp_path / "new"
    (new_checkpoint / "transformer").mkdir(parents=True)
    (new_checkpoint / "text_encoder").mkdir(parents=True)
    save_file(
        {"probe": torch.ones(2)}, new_checkpoint / "transformer" / "model.safetensors"
    )
    save_file(
        {exact_name: replacement},
        new_checkpoint / "text_encoder" / "model.safetensors",
    )
    with patch.object(
        updater, "_rollback", side_effect=AssertionError("rollback should not run")
    ):
        ok, message = updater.update_weights_from_disk(str(new_checkpoint))
    assert not ok
    assert "bitsandbytes 4-bit Ideogram" in message
    assert torch.equal(transformer.probe.data, torch.zeros(2))
    assert torch.equal(param.data, initial_bytes)
    assert param.bnb_quant_state is quant_state
    assert pipeline.model_path == str(original_dir)

    # targeting only the transformer still succeeds when text_encoder is 4-bit
    ok, _ = updater.update_weights_from_disk(
        str(new_checkpoint), target_modules=["transformer"]
    )
    assert ok
    assert torch.equal(transformer.probe.data, torch.ones(2))
    assert torch.equal(param.data, initial_bytes)
    assert param.bnb_quant_state is quant_state


def _verify_promoted_fp8_updates(device: str, *, real_cuda_promotion: bool):
    encoder, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    encoder = encoder.to(device)
    layer = encoder.language_model.layers[0]
    q_proj = layer.self_attn.qkv_proj.q_proj
    o_proj = layer.self_attn.o_proj.o_proj

    init_qw, init_qs, init_ow, init_os = _fp8_test_tensors(1, device=device)
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight", init_qw),
                ("language_model.layers.0.self_attn.q_proj.weight_scale", init_qs),
                ("language_model.layers.0.self_attn.o_proj.weight", init_ow),
                ("language_model.layers.0.self_attn.o_proj.weight_scale", init_os),
            ]
        ),
    )

    x = torch.randn(3, 8, generator=torch.Generator().manual_seed(9)).to(
        dtype=torch.bfloat16, device=device
    )
    if real_cuda_promotion:
        with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}):
            with torch.no_grad():
                init_q_out = q_proj(x)
                init_o_out = o_proj(x)
    else:
        _simulate_fp8_promotion(q_proj)
        _simulate_fp8_promotion(o_proj)
        with torch.no_grad():
            init_q_out = q_proj(x)
            init_o_out = o_proj(x)
    assert q_proj.weight.dtype == torch.bfloat16
    assert o_proj.weight.dtype == torch.bfloat16
    assert q_proj._fp8_dequant_decided and o_proj._fp8_dequant_decided
    orig_q_param, orig_q_ptr = q_proj.weight, q_proj.weight.data_ptr()
    orig_o_param, orig_o_ptr = o_proj.weight, o_proj.weight.data_ptr()

    # capture a CUDA graph before updating so replay proves captured storage stays live
    cuda_graph = None
    graph_in = None
    graph_q_out = None
    graph_o_out = None
    if real_cuda_promotion:
        graph_in = x.clone()
        # warmup on a side stream before capture
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), torch.no_grad():
            q_proj(graph_in)
            o_proj(graph_in)
        torch.cuda.current_stream().wait_stream(stream)
        cuda_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cuda_graph), torch.no_grad():
            graph_q_out = q_proj(graph_in)
            graph_o_out = o_proj(graph_in)
        cuda_graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_q_out, init_q_out)
        assert torch.equal(graph_o_out, init_o_out)

    # scale-only update on a promoted projection must fail atomically before any write
    new_qw, new_qs, new_ow, new_os = _fp8_test_tensors(2, device=device)
    before_q = q_proj.weight.data.clone()
    before_o = o_proj.weight.data.clone()
    with pytest.raises(ValueError, match="without .*weight"):
        _load_weights_into_module(
            encoder,
            iter(
                [
                    ("language_model.layers.0.self_attn.q_proj.weight_scale", new_qs),
                    ("language_model.layers.0.self_attn.o_proj.weight", new_ow),
                    ("language_model.layers.0.self_attn.o_proj.weight_scale", new_os),
                ]
            ),
        )
    assert q_proj.weight is orig_q_param and q_proj.weight.data_ptr() == orig_q_ptr
    assert o_proj.weight is orig_o_param and o_proj.weight.data_ptr() == orig_o_ptr
    assert torch.equal(q_proj.weight, before_q) and torch.equal(o_proj.weight, before_o)
    with torch.no_grad():
        assert torch.equal(q_proj(x), init_q_out)
        assert torch.equal(o_proj(x), init_o_out)

    # rank-local checkpoint-alias update (weight before scale AND scale before weight)
    # rebuilds in place with unchanged Parameter identity and data_ptr
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight", new_qw),
                ("language_model.layers.0.self_attn.q_proj.weight_scale", new_qs),
                ("language_model.layers.0.self_attn.o_proj.weight_scale", new_os),
                ("language_model.layers.0.self_attn.o_proj.weight", new_ow),
            ]
        ),
    )
    assert q_proj.weight is orig_q_param and q_proj.weight.data_ptr() == orig_q_ptr
    assert o_proj.weight is orig_o_param and o_proj.weight.data_ptr() == orig_o_ptr
    assert (
        q_proj.weight.dtype == torch.bfloat16 and o_proj.weight.dtype == torch.bfloat16
    )
    assert not q_proj.weight.is_inference() and not o_proj.weight.is_inference()

    fresh, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    fresh = fresh.to(device)
    _load_weights_into_module(
        fresh,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight", new_qw),
                ("language_model.layers.0.self_attn.q_proj.weight_scale", new_qs),
                ("language_model.layers.0.self_attn.o_proj.weight", new_ow),
                ("language_model.layers.0.self_attn.o_proj.weight_scale", new_os),
            ]
        ),
    )
    fresh_layer = fresh.language_model.layers[0]
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}):
        with torch.no_grad():
            got_q = q_proj(x)
            got_o = o_proj(x)
            want_q = fresh_layer.self_attn.qkv_proj.q_proj(x)
            want_o = fresh_layer.self_attn.o_proj.o_proj(x)
    assert torch.equal(got_q, want_q)
    assert torch.equal(got_o, want_o)
    assert not torch.equal(got_q, F.linear(x, new_qw.to(torch.bfloat16)))
    if cuda_graph is not None:
        cuda_graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_q_out, want_q)
        assert torch.equal(graph_o_out, want_o)

    # weight-only update reuses existing weight_scale and rebuilds in place
    weight_only_qw, _, _, _ = _fp8_test_tensors(5, device=device)
    _load_weights_into_module(
        encoder,
        iter([("language_model.layers.0.self_attn.q_proj.weight", weight_only_qw)]),
    )
    assert q_proj.weight is orig_q_param and q_proj.weight.data_ptr() == orig_q_ptr
    expected_weight_only = F.linear(
        x, dequantize_rowwise_fp8_weight(weight_only_qw, new_qs, torch.bfloat16)
    )
    with torch.no_grad():
        assert torch.equal(q_proj(x), expected_weight_only)

    # full-width checkpoint-alias update slices rank 1 and rebuilds in place
    pad_qw, pad_qs, pad_ow, _ = _fp8_test_tensors(3, device=device)
    full_r1_qw, full_r1_qs, full_r1_ow, full_r1_os = _fp8_test_tensors(4, device=device)
    full_qw = torch.cat([pad_qw, full_r1_qw], dim=0)
    full_qs = torch.cat([pad_qs, full_r1_qs], dim=0)
    full_ow = torch.cat([pad_ow, full_r1_ow], dim=1)
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight", full_qw),
                ("language_model.layers.0.self_attn.q_proj.weight_scale", full_qs),
                ("language_model.layers.0.self_attn.o_proj.weight", full_ow),
                ("language_model.layers.0.self_attn.o_proj.weight_scale", full_r1_os),
            ]
        ),
    )
    assert q_proj.weight is orig_q_param and q_proj.weight.data_ptr() == orig_q_ptr
    assert o_proj.weight is orig_o_param and o_proj.weight.data_ptr() == orig_o_ptr

    fresh_full, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    fresh_full = fresh_full.to(device)
    _load_weights_into_module(
        fresh_full,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight", full_r1_qw),
                ("language_model.layers.0.self_attn.q_proj.weight_scale", full_r1_qs),
                ("language_model.layers.0.self_attn.o_proj.weight", full_r1_ow),
                ("language_model.layers.0.self_attn.o_proj.weight_scale", full_r1_os),
            ]
        ),
    )
    fresh_full_layer = fresh_full.language_model.layers[0]
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}):
        with torch.no_grad():
            got_q = q_proj(x)
            got_o = o_proj(x)
            want_q = fresh_full_layer.self_attn.qkv_proj.q_proj(x)
            want_o = fresh_full_layer.self_attn.o_proj.o_proj(x)
    assert torch.equal(got_q, want_q) and not torch.equal(got_q, init_q_out)
    assert torch.equal(got_o, want_o) and not torch.equal(got_o, init_o_out)
    if cuda_graph is not None:
        cuda_graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_q_out, want_q)
        assert torch.equal(graph_o_out, want_o)


class _OffloadableFP8DiTStub(torch.nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = ["layers"]


def _tp2_fp8_dit_stub(*, tp_rank: int, num_layers: int = 1):
    tp_group = SimpleNamespace(world_size=2, rank_in_group=tp_rank)
    dit = _OffloadableFP8DiTStub()
    dit.input_proj = WeightOnlyFP8Linear(
        8, 8, bias=False, compute_dtype=torch.bfloat16, enable_fused_w8a8=False
    )
    layers = torch.nn.ModuleList()
    for _ in range(num_layers):
        block = torch.nn.Module()
        block.attention = torch.nn.Module()
        block.attention.qkv = WeightOnlyFP8MergedColumnParallelLinear(
            8,
            [8, 8, 8],
            bias=False,
            compute_dtype=torch.bfloat16,
            gather_output=False,
            tp_group=tp_group,
            enable_fused_w8a8=False,
        )
        block.attention.o = WeightOnlyFP8RowParallelLinear(
            16,
            8,
            bias=False,
            compute_dtype=torch.bfloat16,
            input_is_parallel=True,
            reduce_results=False,
            tp_group=tp_group,
            enable_fused_w8a8=False,
        )
        layers.append(block)
    dit.layers = layers
    return dit


def _dit_fp8_weights(seed: int, *, num_layers: int = 1, full_width: bool = False):
    gen = torch.Generator().manual_seed(seed)
    weights = {
        "input_proj.weight": (torch.randn(8, 8, generator=gen) * 0.5).to(
            FP8_WEIGHT_DTYPE
        ),
        "input_proj.weight_scale": torch.rand(8, generator=gen, dtype=torch.float32)
        + 0.25,
    }
    qkv_out = 24 if full_width else 12
    o_in = 16 if full_width else 8
    for idx in range(num_layers):
        weights[f"layers.{idx}.attention.qkv.weight"] = (
            torch.randn(qkv_out, 8, generator=gen) * 0.5
        ).to(FP8_WEIGHT_DTYPE)
        weights[f"layers.{idx}.attention.qkv.weight_scale"] = (
            torch.rand(qkv_out, generator=gen, dtype=torch.float32) + 0.25
        )
        weights[f"layers.{idx}.attention.o.weight"] = (
            torch.randn(8, o_in, generator=gen) * 0.5
        ).to(FP8_WEIGHT_DTYPE)
        weights[f"layers.{idx}.attention.o.weight_scale"] = (
            torch.rand(8, generator=gen, dtype=torch.float32) + 0.25
        )
    return weights


def test_ideogram_fp8_promoted_weight_live_updates_and_scale_only_rejection():
    _verify_promoted_fp8_updates("cpu", real_cuda_promotion=False)


@pytest.mark.parametrize("promoted", [False, True])
def test_ideogram_dit_tp2_fp8_rank_local_and_full_width_updates(promoted):
    dit = _tp2_fp8_dit_stub(tp_rank=1, num_layers=1)
    init = _dit_fp8_weights(1, full_width=False)
    _load_weights_into_module(dit, iter(init.items()))
    if promoted:
        _simulate_fp8_promotion(dit.input_proj)
        _simulate_fp8_promotion(dit.layers[0].attention.qkv)
        _simulate_fp8_promotion(dit.layers[0].attention.o)

    saved_ptrs = {
        name: (param, param.data_ptr()) for name, param in dit.named_parameters()
    }
    x = torch.randn(
        3, 8, generator=torch.Generator().manual_seed(7), dtype=torch.bfloat16
    )

    # rank-local payloads (e.g. TP=2 attention.o [8, 8] and merged qkv [12, 8]) must not double-narrow
    local_new = _dit_fp8_weights(2, full_width=False)
    _load_weights_into_module(dit, iter(local_new.items()))
    for name, param in dit.named_parameters():
        assert param is saved_ptrs[name][0]
        assert param.data_ptr() == saved_ptrs[name][1]

    fresh_local = _tp2_fp8_dit_stub(tp_rank=1, num_layers=1)
    _load_weights_into_module(fresh_local, iter(local_new.items()))
    with torch.no_grad():
        assert torch.equal(dit.input_proj(x), fresh_local.input_proj(x))
        assert torch.equal(
            dit.layers[0].attention.qkv(x), fresh_local.layers[0].attention.qkv(x)
        )
        assert torch.equal(
            dit.layers[0].attention.o(x), fresh_local.layers[0].attention.o(x)
        )

    # full-width payloads slice rank 1 (including per-block merged QKV slicing) in place
    full_new = _dit_fp8_weights(3, full_width=True)
    _load_weights_into_module(dit, iter(full_new.items()))
    for name, param in dit.named_parameters():
        assert param is saved_ptrs[name][0]
        assert param.data_ptr() == saved_ptrs[name][1]

    fresh_full = _tp2_fp8_dit_stub(tp_rank=1, num_layers=1)
    _load_weights_into_module(fresh_full, iter(full_new.items()))
    with torch.no_grad():
        assert torch.equal(dit.input_proj(x), fresh_full.input_proj(x))
        assert torch.equal(
            dit.layers[0].attention.qkv(x), fresh_full.layers[0].attention.qkv(x)
        )
        assert torch.equal(
            dit.layers[0].attention.o(x), fresh_full.layers[0].attention.o(x)
        )

    # invalid shape on attention.o must reject before mutating any live weight
    before = {name: param.data.clone() for name, param in dit.named_parameters()}
    bad_batch = dict(local_new)
    bad_batch["layers.0.attention.o.weight"] = torch.zeros(8, 5, dtype=FP8_WEIGHT_DTYPE)
    with pytest.raises(ValueError, match="Incompatible shape"):
        _load_weights_into_module(dit, iter(bad_batch.items()))
    for name, param in dit.named_parameters():
        assert param is saved_ptrs[name][0]
        assert param.data_ptr() == saved_ptrs[name][1]
        _assert_same_bytes(param.data, before[name], name)


def test_ideogram_fp8_dit_disk_and_tensor_in_place_updates(tmp_path):
    """Multi-block promoted DiT preserves every Parameter & data_ptr across
    both disk and tensor updates without bulk Parameter replacement."""
    dit = _tp2_fp8_dit_stub(tp_rank=1, num_layers=4)
    _load_weights_into_module(
        dit, iter(_dit_fp8_weights(10, num_layers=4, full_width=True).items())
    )
    _simulate_fp8_promotion(dit.input_proj)
    for block in dit.layers:
        _simulate_fp8_promotion(block.attention.qkv)
        _simulate_fp8_promotion(block.attention.o)

    saved_ptrs = {
        name: (param, param.data_ptr()) for name, param in dit.named_parameters()
    }
    orig_dir = tmp_path / "orig"
    orig_dir.mkdir()
    pipeline = SimpleNamespace(modules={"transformer": dit}, model_path=str(orig_dir))
    updater = WeightsUpdater(pipeline)

    # disk update with full-width checkpoint tensors
    disk_weights = _dit_fp8_weights(11, num_layers=4, full_width=True)
    disk_dir = tmp_path / "disk_v2"
    (disk_dir / "transformer").mkdir(parents=True)
    save_file(disk_weights, disk_dir / "transformer" / "model.safetensors")
    ok, msg = updater.update_weights_from_disk(str(disk_dir))
    assert ok, msg
    for name, param in dit.named_parameters():
        assert param is saved_ptrs[name][0]
        assert param.data_ptr() == saved_ptrs[name][1]

    x = torch.randn(
        3, 8, generator=torch.Generator().manual_seed(12), dtype=torch.bfloat16
    )
    fresh_disk = _tp2_fp8_dit_stub(tp_rank=1, num_layers=4)
    _load_weights_into_module(fresh_disk, iter(disk_weights.items()))
    with torch.no_grad():
        assert torch.equal(dit.input_proj(x), fresh_disk.input_proj(x))
        for got_block, want_block in zip(dit.layers, fresh_disk.layers):
            assert torch.equal(got_block.attention.qkv(x), want_block.attention.qkv(x))
            assert torch.equal(got_block.attention.o(x), want_block.attention.o(x))

    # tensor update with rank-local shards
    tensor_weights = _dit_fp8_weights(12, num_layers=4, full_width=False)
    ok, msg = updater.update_weights_from_tensor(
        list(tensor_weights.items()), target_modules=["transformer"]
    )
    assert ok, msg
    for name, param in dit.named_parameters():
        assert param is saved_ptrs[name][0]
        assert param.data_ptr() == saved_ptrs[name][1]

    fresh_tensor = _tp2_fp8_dit_stub(tp_rank=1, num_layers=4)
    _load_weights_into_module(fresh_tensor, iter(tensor_weights.items()))
    with torch.no_grad():
        assert torch.equal(dit.input_proj(x), fresh_tensor.input_proj(x))
        for got_block, want_block in zip(dit.layers, fresh_tensor.layers):
            assert torch.equal(got_block.attention.qkv(x), want_block.attention.qkv(x))
            assert torch.equal(got_block.attention.o(x), want_block.attention.o(x))


def test_fp8_scale_only_rejection_is_consistent_across_unpromoted_and_promoted_ranks():
    """Rank 0 unpromoted (low VRAM) and rank 1 promoted must both reject a
    scale-only batch consistently before mutating other weights."""
    # encoder path (weight_updates_use_load_weights=True)
    enc_rank0, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    enc_rank1, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    init_qw, init_qs, init_ow, init_os = _fp8_test_tensors(1, device="cpu")
    init_enc = [
        ("language_model.layers.0.self_attn.q_proj.weight", init_qw),
        ("language_model.layers.0.self_attn.q_proj.weight_scale", init_qs),
        ("language_model.layers.0.self_attn.o_proj.weight", init_ow),
        ("language_model.layers.0.self_attn.o_proj.weight_scale", init_os),
    ]
    _load_weights_into_module(enc_rank0, iter(init_enc))
    _load_weights_into_module(enc_rank1, iter(init_enc))
    _simulate_fp8_promotion(
        enc_rank1.language_model.layers[0].self_attn.qkv_proj.q_proj
    )

    _, new_qs, new_ow, new_os = _fp8_test_tensors(2, device="cpu")
    scale_only_enc = [
        ("language_model.layers.0.self_attn.q_proj.weight_scale", new_qs),
        ("language_model.layers.0.self_attn.o_proj.weight", new_ow),
        ("language_model.layers.0.self_attn.o_proj.weight_scale", new_os),
    ]
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}):
        for rank_mod in (enc_rank0, enc_rank1):
            before = {n: p.data.clone() for n, p in rank_mod.named_parameters()}
            with pytest.raises(ValueError, match="without .*weight"):
                _load_weights_into_module(rank_mod, iter(scale_only_enc))
            for n, p in rank_mod.named_parameters():
                _assert_same_bytes(p.data, before[n], n)

    # generic DiT path (weight_updates_use_load_weights=False)
    dit_rank0 = _tp2_fp8_dit_stub(tp_rank=0, num_layers=1)
    dit_rank1 = _tp2_fp8_dit_stub(tp_rank=1, num_layers=1)
    init_dit = _dit_fp8_weights(1, full_width=False)
    _load_weights_into_module(dit_rank0, iter(init_dit.items()))
    _load_weights_into_module(dit_rank1, iter(init_dit.items()))
    _simulate_fp8_promotion(dit_rank1.layers[0].attention.o)

    next_dit = _dit_fp8_weights(2, full_width=False)
    scale_only_dit = [
        (
            "layers.0.attention.o.weight_scale",
            next_dit["layers.0.attention.o.weight_scale"],
        ),
        ("layers.0.attention.qkv.weight", next_dit["layers.0.attention.qkv.weight"]),
        (
            "layers.0.attention.qkv.weight_scale",
            next_dit["layers.0.attention.qkv.weight_scale"],
        ),
    ]
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "1"}):
        for rank_mod in (dit_rank0, dit_rank1):
            before = {n: p.data.clone() for n, p in rank_mod.named_parameters()}
            with pytest.raises(ValueError, match="without .*weight"):
                _load_weights_into_module(rank_mod, iter(scale_only_dit))
            for n, p in rank_mod.named_parameters():
                _assert_same_bytes(p.data, before[n], n)

    # with the dequant cache explicitly disabled, unpromoted ranks accept scale-only uniformly
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE": "0"}):
        _load_weights_into_module(enc_rank0, iter(scale_only_enc))
        _load_weights_into_module(dit_rank0, iter(scale_only_dit))
    assert torch.equal(
        enc_rank0.language_model.layers[0].self_attn.qkv_proj.q_proj.weight_scale,
        new_qs,
    )
    assert torch.equal(
        dit_rank0.layers[0].attention.o.weight_scale,
        next_dit["layers.0.attention.o.weight_scale"],
    )


def test_offloaded_fp8_skips_promotion_and_syncs_promoted_live_weights():
    # streamed parameters marked by LayerwiseOffloadManager must opt out of promotion
    linear = WeightOnlyFP8Linear(
        8, 8, bias=False, compute_dtype=torch.bfloat16, enable_fused_w8a8=False
    )
    linear.weight._sglang_layerwise_offloaded = True
    _maybe_promote_fp8_weight(linear, x_dtype=torch.bfloat16)
    assert linear.weight.dtype == FP8_WEIGHT_DTYPE
    assert linear._fp8_dequant_decided

    # defense-in-depth: if an offloaded FP8 weight is already promoted on the live
    # module, a full-width update keeps both CPU buffers and live promoted storage in sync
    dit = _tp2_fp8_dit_stub(tp_rank=1, num_layers=1)
    init = _dit_fp8_weights(1, full_width=False)
    _load_weights_into_module(dit, iter(init.items()))
    o_proj = dit.layers[0].attention.o
    cpu_weights = {
        "layers.0.attention.o.weight": init["layers.0.attention.o.weight"].clone(),
        "layers.0.attention.o.weight_scale": init[
            "layers.0.attention.o.weight_scale"
        ].clone(),
    }
    _simulate_fp8_promotion(o_proj)
    orig_o_param, orig_o_ptr = o_proj.weight, o_proj.weight.data_ptr()

    def update_cpu_weights(weights):
        updated = set()
        for name, tensor in weights.items():
            if name in cpu_weights:
                assert cpu_weights[name].shape == tensor.shape
                assert cpu_weights[name].dtype == tensor.dtype
                cpu_weights[name].copy_(tensor)
                updated.add(name)
        return updated

    dit.layerwise_offload_managers = [
        SimpleNamespace(
            enabled=True,
            get_cpu_weight=cpu_weights.get,
            update_cpu_weights=update_cpu_weights,
        )
    ]
    full_new = _dit_fp8_weights(6, full_width=True)
    _load_weights_into_module(
        dit,
        iter(
            [
                (
                    "layers.0.attention.o.weight",
                    full_new["layers.0.attention.o.weight"],
                ),
                (
                    "layers.0.attention.o.weight_scale",
                    full_new["layers.0.attention.o.weight_scale"],
                ),
            ]
        ),
    )
    assert o_proj.weight is orig_o_param and o_proj.weight.data_ptr() == orig_o_ptr
    assert torch.equal(
        cpu_weights["layers.0.attention.o.weight"],
        full_new["layers.0.attention.o.weight"][:, 8:],
    )
    assert torch.equal(
        cpu_weights["layers.0.attention.o.weight_scale"],
        full_new["layers.0.attention.o.weight_scale"],
    )
    x = torch.randn(
        3, 8, generator=torch.Generator().manual_seed(14), dtype=torch.bfloat16
    )
    fresh = _tp2_fp8_dit_stub(tp_rank=1, num_layers=1)
    _load_weights_into_module(fresh, iter(full_new.items()))
    with torch.no_grad():
        assert torch.equal(o_proj(x), fresh.layers[0].attention.o(x))


@pytest.mark.parametrize("promoted", [False, True])
def test_ideogram_encoder_full_width_internal_names_update_weight_and_scale(promoted):
    """Full-width updates using internal parameter keys (qkv_proj.q_proj.*) must
    resolve both weight and scale rather than duplicating qkv_proj and keeping old scales."""
    encoder, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    q_proj = encoder.language_model.layers[0].self_attn.qkv_proj.q_proj
    init_qw, init_qs, _, _ = _fp8_test_tensors(1, device="cpu")
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.q_proj.weight", init_qw),
                ("language_model.layers.0.self_attn.q_proj.weight_scale", init_qs),
            ]
        ),
    )
    if promoted:
        _simulate_fp8_promotion(q_proj)
    orig_param, orig_ptr = q_proj.weight, q_proj.weight.data_ptr()

    pad_qw, pad_qs, _, _ = _fp8_test_tensors(3, device="cpu")
    new_r1_qw, new_r1_qs, _, _ = _fp8_test_tensors(7, device="cpu")
    full_qw = torch.cat([pad_qw, new_r1_qw], dim=0)
    full_qs = torch.cat([pad_qs, new_r1_qs], dim=0)
    _load_weights_into_module(
        encoder,
        iter(
            [
                ("language_model.layers.0.self_attn.qkv_proj.q_proj.weight", full_qw),
                (
                    "language_model.layers.0.self_attn.qkv_proj.q_proj.weight_scale",
                    full_qs,
                ),
            ]
        ),
    )
    assert q_proj.weight is orig_param and q_proj.weight.data_ptr() == orig_ptr
    assert torch.equal(q_proj.weight_scale, new_r1_qs)
    x = torch.randn(
        3, 8, generator=torch.Generator().manual_seed(15), dtype=torch.bfloat16
    )
    expected = F.linear(
        x, dequantize_rowwise_fp8_weight(new_r1_qw, new_r1_qs, torch.bfloat16)
    )
    with torch.no_grad():
        assert torch.equal(q_proj(x), expected)


def test_offloaded_dit_validates_slices_bias_and_streams_single_shards():
    """Offloaded TP=2 FP8 DiT validates and slices partitioned bias upfront and
    streams converted shards one parameter at a time into update_cpu_weights."""
    tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    dit = _tp2_fp8_dit_stub(tp_rank=1, num_layers=2)
    for block in dit.layers:
        block.adaln_modulation = WeightOnlyFP8ColumnParallelLinear(
            8,
            16,
            bias=True,
            compute_dtype=torch.bfloat16,
            gather_output=False,
            tp_group=tp_group,
            enable_fused_w8a8=False,
        )
    cpu_weights = {
        name: torch.zeros_like(param.data)
        for name, param in dit.named_parameters()
        if name.startswith("layers.")
    }
    for name, param in dit.named_parameters():
        if name in cpu_weights:
            param.data = torch.empty((1,), dtype=param.dtype)

    batch_sizes: list[int] = []

    def update_cpu_weights(weights):
        batch_sizes.append(len(weights))
        updated = set()
        for name, tensor in weights.items():
            if name in cpu_weights:
                assert cpu_weights[name].shape == tensor.shape
                assert cpu_weights[name].dtype == tensor.dtype
                cpu_weights[name].copy_(tensor)
                updated.add(name)
        return updated

    dit.layerwise_offload_managers = [
        SimpleNamespace(
            enabled=True,
            get_cpu_weight=cpu_weights.get,
            update_cpu_weights=update_cpu_weights,
        )
    ]

    full = _dit_fp8_weights(8, num_layers=2, full_width=True)
    gen = torch.Generator().manual_seed(18)
    for idx in range(2):
        full[f"layers.{idx}.adaln_modulation.weight"] = (
            torch.randn(16, 8, generator=gen) * 0.5
        ).to(FP8_WEIGHT_DTYPE)
        full[f"layers.{idx}.adaln_modulation.weight_scale"] = (
            torch.rand(16, generator=gen, dtype=torch.float32) + 0.25
        )
        full[f"layers.{idx}.adaln_modulation.bias"] = torch.randn(
            16, generator=gen, dtype=torch.bfloat16
        )

    # bad full-width bias shape must reject before any manager write happens
    bad = dict(full)
    bad["layers.0.adaln_modulation.bias"] = torch.zeros(10, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Incompatible shape"):
        _load_weights_into_module(dit, iter(bad.items()))
    assert batch_sizes == []
    assert all(torch.equal(v, torch.zeros_like(v)) for v in cpu_weights.values())

    # valid full-width update slices weights, scales, and biases, streaming one at a time
    _load_weights_into_module(dit, iter(full.items()))
    assert batch_sizes and all(size == 1 for size in batch_sizes)
    assert len(batch_sizes) == len(cpu_weights)
    for idx in range(2):
        assert torch.equal(
            cpu_weights[f"layers.{idx}.adaln_modulation.weight"],
            full[f"layers.{idx}.adaln_modulation.weight"][8:],
        )
        assert torch.equal(
            cpu_weights[f"layers.{idx}.adaln_modulation.weight_scale"],
            full[f"layers.{idx}.adaln_modulation.weight_scale"][8:],
        )
        assert torch.equal(
            cpu_weights[f"layers.{idx}.adaln_modulation.bias"],
            full[f"layers.{idx}.adaln_modulation.bias"][8:],
        )


def test_encoder_full_width_non_float_weight_rejected_identically_across_ranks():
    """Full-width non-floating FP8 weight must reject on both unpromoted (rank 0)
    and promoted (rank 1) encoder ranks before any mutation."""
    enc_rank0, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    enc_rank1, _ = _tp2_rank1_ideogram_fp8_encoder(
        offloaded=False, compute_dtype=torch.bfloat16
    )
    init_qw, init_qs, _, _ = _fp8_test_tensors(1, device="cpu")
    init = [
        ("language_model.layers.0.self_attn.q_proj.weight", init_qw),
        ("language_model.layers.0.self_attn.q_proj.weight_scale", init_qs),
    ]
    _load_weights_into_module(enc_rank0, iter(init))
    _load_weights_into_module(enc_rank1, iter(init))
    _simulate_fp8_promotion(
        enc_rank1.language_model.layers[0].self_attn.qkv_proj.q_proj
    )

    full_int8 = torch.ones(16, 8, dtype=torch.int8)
    full_scale = torch.ones(16, dtype=torch.float32)
    for rank_mod in (enc_rank0, enc_rank1):
        before = {n: p.data.clone() for n, p in rank_mod.named_parameters()}
        with pytest.raises(ValueError, match="Cannot update .*int8"):
            _load_weights_into_module(
                rank_mod,
                iter(
                    [
                        ("language_model.layers.0.self_attn.q_proj.weight", full_int8),
                        (
                            "language_model.layers.0.self_attn.q_proj.weight_scale",
                            full_scale,
                        ),
                    ]
                ),
            )
        for n, p in rank_mod.named_parameters():
            _assert_same_bytes(p.data, before[n], n)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_ideogram_fp8_cuda_promoted_live_update_matches_fresh_load():
    _verify_promoted_fp8_updates("cuda", real_cuda_promotion=True)
