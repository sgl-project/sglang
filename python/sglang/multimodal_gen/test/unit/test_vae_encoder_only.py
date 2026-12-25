# SPDX-License-Identifier: Apache-2.0
"""Unit tests for --vae-load-mode encoder_only, PartialLoadVAEMixin, and H3 VAE partial loading."""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.models.vaes.base import VAEConfig
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import (
    MiniMaxH3AudioVAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.post_training.rollout_api import (
    _engine_error,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentCheckpointUnsupportedError,
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader import (
    VAELoader,
    _hold_decoder_weights_in_decode_dtype,
)
from sglang.multimodal_gen.runtime.loader.skipped_component import (
    SKIP_VAE_DECODER_LOAD_UNSUPPORTED_REQUEST_ERROR,
    SkippedVAEStub,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.gpu_worker import (
    _skip_load_or_decode_error,
)
from sglang.multimodal_gen.runtime.models.vaes.common import PartialLoadVAEMixin
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
    MiniMaxH3AudioVAE,
    MiniMaxH3ImageVAE,
    MiniMaxH3VideoVAE,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_cuda_opt import (
    maybe_optimize_minimax_h3_vae,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args.server_args import (
    Backend,
    ServerArgs,
    VAELoadMode,
)


def _make_server_args(**overrides) -> ServerArgs:
    args = object.__new__(ServerArgs)
    defaults = (
        dict.fromkeys(
            (
                "skip_dit_load",
                "allow_request_lora_paths",
                "disagg_mode",
                "enable_torch_compile",
                "enable_breakable_cuda_graph",
                "comfyui_mode",
            ),
            False,
        )
        | dict.fromkeys(
            (
                "lora_path",
                "lora_paths",
                "lora_target_modules",
                "stage_deployment",
                "warmup_mode",
                "warmup_num_frames",
                "warmup_resolutions",
                "bcg_extra_warmup_sampling_params",
            ),
            None,
        )
        | {
            "vae_load_mode": VAELoadMode.ENCODER_ONLY.value,
            "backend": Backend.SGLANG,
            "disagg_role": RoleType.MONOLITHIC,
            "pipeline_config": types.SimpleNamespace(light_decoder_path=None),
        }
    )
    for key, value in (defaults | overrides).items():
        setattr(args, key, value)
    return args


def _load_filtered(partial: nn.Module, full_state: dict[str, torch.Tensor]) -> None:
    key_filter = partial.checkpoint_key_filter
    assert key_filter is not None
    filtered = {k: v for k, v in full_state.items() if key_filter(k)}
    missing, unexpected = partial.load_state_dict(filtered, strict=True)
    assert not missing and not unexpected


def test_encoder_only_server_args_and_admission():
    args = _make_server_args()
    args._adjust_warmup()
    assert args.warmup_mode == "off"

    with pytest.raises(ValueError, match="--light-decoder-path"):
        _make_server_args(
            pipeline_config=types.SimpleNamespace(light_decoder_path="/tmp/light"),
        )._validate_light_decoder()

    class _DecStage(PipelineStage):
        skip_decode_supported = True

        def __init__(self):
            self.server_args = None

        def forward(self, batch, server_args):
            return batch

    rollout_no_decode = Req(
        sampling_params=SamplingParams(
            prompt="ref", rollout=True, rollout_return_generated_output=False
        )
    )
    serving_req = Req(sampling_params=SamplingParams(prompt="serve", rollout=False))
    assert _skip_load_or_decode_error([_DecStage()], [rollout_no_decode], args) is None
    err = _skip_load_or_decode_error([_DecStage()], [serving_req], args)
    assert err == SKIP_VAE_DECODER_LOAD_UNSUPPORTED_REQUEST_ERROR
    assert _engine_error(err).status_code == 400


def test_vae_loader_and_pipeline_encoder_only_gates(tmp_path: Path):
    class _UnsupportedVAE(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.encoder = nn.Linear(2, 2)
            self.decoder = nn.Linear(2, 2)

    seen_flags: list[tuple[bool, bool]] = []

    class _NoEncoderVAE(PartialLoadVAEMixin, nn.Module):
        def __init__(self, config):
            super().__init__()
            seen_flags.append((config.load_encoder, config.load_decoder))
            self.register_module("encoder", None)
            self.register_module("decoder", None)

    comp_dir = tmp_path / "vae"
    comp_dir.mkdir()
    (comp_dir / "config.json").write_text(json.dumps({"_class_name": "TestVAE"}))

    vae_config = VAEConfig(load_encoder=False)
    server_args = types.SimpleNamespace(
        skip_dit_load=False,
        vae_load_mode=VAELoadMode.ENCODER_ONLY.value,
        **{
            k: {}
            for k in (
                "model_paths",
                "component_precisions",
                "component_weights_paths",
                "component_quantizations",
                "component_paths",
                "component_direct_gpu_weight_loading",
            )
        },
        revision=None,
        trust_remote_code=False,
        enable_vae_conv3d_winograd=False,
        performance_mode="auto",
        num_gpus=1,
        disable_autocast=True,
        pipeline_config=types.SimpleNamespace(
            vae_config=vae_config,
            vae_precision="fp32",
            native_only_components=(),
            select_vae_weight_files=lambda **kw: kw["safetensors_list"],
        ),
        should_direct_gpu_weight_load_component=lambda _: False,
        should_start_component_on_cpu=lambda _: True,
        should_use_fsdp_for_component=lambda _: False,
        resolve_component_attention_backend=lambda _: (None, None),
        resolve_component_backend_by_role=lambda *_: None,
        requested_component_attention_backend=lambda _: None,
    )
    loader = VAELoader()
    for resolve_kwargs, match in (
        (
            {"return_value": (_UnsupportedVAE, "UnsupportedVAE")},
            "not supported for VAE class _UnsupportedVAE",
        ),
        (
            {"side_effect": ValueError("Unsupported model architecture")},
            "not supported for native library fallback",
        ),
        (
            {"return_value": (_NoEncoderVAE, "NoEncoderVAE")},
            "must keep its encoder, omit its decoder",
        ),
    ):
        with (
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders."
                "component_loader.current_platform.get_available_gpu_memory",
                return_value=10.0,
            ),
            patch.object(
                loader,
                "load_native",
                side_effect=AssertionError("encoder_only must never fall back"),
            ),
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader."
                "ModelRegistry.resolve_model_cls",
                **resolve_kwargs,
            ),
            patch(
                "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader."
                "_list_safetensors_files",
                return_value=[str(comp_dir / "weights.safetensors")],
            ),
            pytest.raises(ComponentCheckpointUnsupportedError, match=match),
        ):
            loader.load(str(comp_dir), server_args, "vae", "diffusers")
    assert seen_flags == [(True, False)]

    class _CustomVAELoader(ComponentLoader):
        def load_customized(self, component_model_path, server_args, component_name):
            raise AssertionError("custom loader must fail before load_customized")

    enc_only_args = types.SimpleNamespace(
        skip_dit_load=False, vae_load_mode=VAELoadMode.ENCODER_ONLY.value
    )
    with pytest.raises(
        ComponentCheckpointUnsupportedError,
        match="_CustomVAELoader does not support --vae-load-mode encoder_only",
    ):
        _CustomVAELoader().load("/unused", enc_only_args, "audio_vae", "diffusers")

    class _DummyPipeline(ComposedPipelineBase):
        def create_pipeline_stages(self, server_args):
            del server_args

    pipe = object.__new__(_DummyPipeline)
    pipe._extra_config_module_map = {}
    pipe.server_args = enc_only_args

    full_vae = _UnsupportedVAE(None)
    wrapped_vae = nn.Module()
    wrapped_vae.model = full_vae
    for bad_vae in (full_vae, wrapped_vae, nn.Linear(2, 2)):
        pipe.modules = {"vae": bad_vae}
        with pytest.raises(
            ComponentCheckpointUnsupportedError,
            match="--vae-load-mode encoder_only is not supported",
        ):
            pipe._validate_skip_load_modules()

    class _ValidEncOnlyVAE(PartialLoadVAEMixin, nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 2)
            self.register_module("decoder", None)

    pipe.modules = {"vae": _ValidEncOnlyVAE(), "audio_vae": SkippedVAEStub("audio_vae")}
    pipe._validate_skip_load_modules()


def test_minimax_h3_vae_partial_loading_matches_full_bitwise():
    torch.manual_seed(0)
    full_audio = MiniMaxH3AudioVAE(
        MiniMaxH3AudioVAEConfig(load_encoder=True, load_decoder=True)
    ).eval()
    enc_audio = MiniMaxH3AudioVAE(
        MiniMaxH3AudioVAEConfig(load_encoder=True, load_decoder=False)
    ).eval()
    dec_audio = MiniMaxH3AudioVAE(
        MiniMaxH3AudioVAEConfig(load_encoder=False, load_decoder=True)
    ).eval()

    assert full_audio.checkpoint_key_filter is None
    assert enc_audio.decoder is None and enc_audio.dec_in_proj is None
    assert all(
        getattr(dec_audio, attr) is None
        for attr in ("encoder", "mean_proj", "logs_proj", "pre_block")
    )
    for partial in (enc_audio, dec_audio):
        _load_filtered(partial, full_audio.state_dict())

    audio, a_latent = torch.randn(1, 1, 1600), torch.randn(1, 32, 2)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        encode_audio = lambda m: m.mean_proj(  # noqa: E731
            m.pre_block(m.encoder(audio).transpose(1, 2)).transpose(1, 2)
        )
        assert torch.equal(encode_audio(full_audio), encode_audio(enc_audio))
        assert torch.equal(full_audio.decode(a_latent), dec_audio.decode(a_latent))
    with pytest.raises(RuntimeError, match="load_decoder=False"):
        enc_audio.decode(a_latent)

    full_video = MiniMaxH3VideoVAE(
        MiniMaxH3VideoVAEConfig(load_encoder=True, load_decoder=True)
    ).eval()
    enc_video = MiniMaxH3VideoVAE(
        MiniMaxH3VideoVAEConfig(load_encoder=True, load_decoder=False)
    ).eval()
    dec_video = MiniMaxH3VideoVAE(
        MiniMaxH3VideoVAEConfig(load_encoder=False, load_decoder=True)
    ).eval()

    assert full_video.checkpoint_key_filter is None
    assert enc_video.decoder is None and enc_video.post_quant_conv is None
    assert dec_video.encoder is None and dec_video.quant_conv is None
    assert enc_video.prepare_decoder_autocast_weights(torch.bfloat16) == 0
    assert maybe_optimize_minimax_h3_vae(enc_video) is enc_video
    _hold_decoder_weights_in_decode_dtype(enc_video, _make_server_args(), "video_vae")
    for partial in (enc_video, dec_video):
        _load_filtered(partial, full_video.state_dict())

    video, v_latent = torch.randn(1, 3, 1, 32, 32), torch.randn(1, 24, 1, 2, 2)
    with torch.no_grad():
        assert torch.equal(full_video.encode(video), enc_video.encode(video))
        assert torch.equal(full_video.decode(v_latent), dec_video.decode(v_latent))
    with pytest.raises(RuntimeError, match="load_decoder=False"):
        enc_video.decode(v_latent)
    with pytest.raises(RuntimeError, match="load_encoder=False"):
        dec_video.encode(video)

    img_cfg = MiniMaxH3VideoVAEConfig(load_encoder=True, load_decoder=False)
    img_cfg.arch_config.vit_decoder_2d = True
    img_enc = MiniMaxH3ImageVAE(img_cfg).eval()
    assert (
        img_enc.decoder is None
        and img_enc.prepare_decoder_autocast_weights(torch.bfloat16) == 0
    )
    with pytest.raises(RuntimeError, match="load_decoder=False"):
        img_enc.decode_image_raw(v_latent)
