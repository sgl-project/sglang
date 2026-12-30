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
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.vaes.base import VAEConfig
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import (
    MiniMaxH3AudioVAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    VIDEO_VIT_DECODER_KWARGS,
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.wanvae import (
    WanVAEArchConfig,
    WanVAEConfig,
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
    is_encoder_only_vae,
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
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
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


def test_vae_loader_encoder_only_gates(tmp_path: Path):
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


@pytest.mark.parametrize("direct_gpu", [False, True])
def test_vae_loader_minimax_h3_encoder_only_round_trip(
    tmp_path: Path, direct_gpu: bool
):
    """VAELoader loads a tiny MiniMaxH3VideoVAE under encoder_only on both the
    non-streamed and streamed (direct-GPU) paths, forcing load_encoder/load_decoder
    and filtering decoder weights out of the safetensors checkpoint."""

    class _TinyMiniMaxH3VideoVAE(MiniMaxH3VideoVAE):
        def __init__(self, config: MiniMaxH3VideoVAEConfig) -> None:
            AutoencoderKLLegacy.__init__(
                self,
                in_channels=3,
                out_ch=3,
                ch=32,
                embed_dim=4,
                z_channels=4,
                use_3d_conv=True,
                num_res_blocks=1,
                ch_mult=[1],
                space_down=[1],
                space_up=[1],
                time_down=[1],
                causal_decoder=False,
                use_vit_decoder=True,
                vit_decoder_kwargs={
                    **VIDEO_VIT_DECODER_KWARGS,
                    "num_layers": 1,
                    "heads": 1,
                    "dim_head": 32,
                },
                load_encoder=config.load_encoder,
                load_decoder=config.load_decoder,
            )
            self.sglang_config = config

    torch.manual_seed(0)
    full_vae = _TinyMiniMaxH3VideoVAE(
        MiniMaxH3VideoVAEConfig(load_encoder=True, load_decoder=True)
    ).eval()
    assert any(k.startswith("decoder.") for k in full_vae.state_dict())

    comp_dir = tmp_path / "video_vae"
    comp_dir.mkdir()
    (comp_dir / "config.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3VideoVAE"})
    )
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in full_vae.state_dict().items()},
        str(comp_dir / "diffusion_pytorch_model.safetensors"),
    )

    # Start with inverted flags to verify VAELoader forces encoder-only mode.
    vae_config = MiniMaxH3VideoVAEConfig(load_encoder=False, load_decoder=True)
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
        should_direct_gpu_weight_load_component=lambda _: direct_gpu,
        should_start_component_on_cpu=lambda _: True,
        should_use_fsdp_for_component=lambda _: False,
        resolve_component_attention_backend=lambda _: (None, None),
        resolve_component_backend_by_role=lambda *_: None,
        requested_component_attention_backend=lambda _: None,
    )

    loader = VAELoader()
    with (
        patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders."
            "component_loader.current_platform.get_available_gpu_memory",
            return_value=10.0,
        ),
        patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader."
            "current_platform.optimize_vae",
            side_effect=lambda m: m,
        ),
        patch(
            "sglang.multimodal_gen.runtime.loader.component_loaders.vae_loader."
            "ModelRegistry.resolve_model_cls",
            return_value=(_TinyMiniMaxH3VideoVAE, "MiniMaxH3VideoVAE"),
        ),
    ):
        loaded, _ = loader.load(str(comp_dir), server_args, "video_vae", "diffusers")

    loaded = loaded.eval()
    assert vae_config.load_encoder is True and vae_config.load_decoder is False
    assert is_encoder_only_vae(loaded)
    assert loaded.decoder is None and loaded.post_quant_conv is None
    video = torch.randn(1, 3, 1, 8, 8)
    with torch.no_grad():
        assert torch.equal(full_vae.encode(video), loaded.encode(video))
    with pytest.raises(RuntimeError, match="load_decoder=False"):
        loaded.decode(torch.randn(1, 4, 1, 8, 8))


def test_autoencoder_kl_wan_accepted_as_encoder_only_vae():
    """Pin that AutoencoderKLWan passes the encoder_only contract alongside H3 VAEs."""
    arch = WanVAEArchConfig(
        base_dim=8, dim_mult=(1,), num_res_blocks=1, temperal_downsample=()
    )
    wan_enc = AutoencoderKLWan(
        WanVAEConfig(arch_config=arch, load_encoder=True, load_decoder=False)
    )
    assert is_encoder_only_vae(wan_enc)
    assert getattr(wan_enc, "decoder", None) is None
    assert wan_enc.checkpoint_key_filter("encoder.conv_in.weight")
    assert not wan_enc.checkpoint_key_filter("decoder.conv_out.weight")

    wan_full = AutoencoderKLWan(
        WanVAEConfig(arch_config=arch, load_encoder=True, load_decoder=True)
    )
    assert not is_encoder_only_vae(wan_full)


def test_magi2_base_encoder_only_vaes_and_ear_partial_load(tmp_path: Path):
    """MAGI-2 Base encoder_only skips Turbo VAE and drops Ear decoder."""
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import (
        Magi2BaseTurboLoader,
        Magi2BaseWanLoader,
        Magi2EarLoader,
        _ear_state,
    )
    from sglang.multimodal_gen.runtime.loader.skipped_component import (
        SkipLoadUnsupportedRequestError,
        SkippedVAEStub,
    )
    from sglang.multimodal_gen.runtime.models.vaes.magi2_ear import Magi2EarVAE

    filtered = _ear_state(
        {
            "encoder.layers.0.weight": torch.zeros(2),
            "decoder.layers.0.weight": torch.zeros(2),
            "transformers.0.pre_norm.weight": torch.zeros(2),
            "rotary_pos_emb.inv_freq": torch.zeros(16),
        },
        {"mean": torch.zeros(64), "std": torch.ones(64)},
        load_decoder=False,
    )
    assert set(filtered) == {"mean", "std", "encoder.0.weight"}

    full_ear = Magi2EarVAE(load_decoder=True).eval()
    for param in full_ear.parameters():
        nn.init.normal_(param, std=0.02)
    full_ear.mean.zero_()
    full_ear.std.fill_(1.0)
    full_ear.inv_freq.fill_(0.1)

    enc_ear = Magi2EarVAE(load_decoder=False).eval()
    assert enc_ear.decoder is None and enc_ear.layers is None
    assert enc_ear.inv_freq is None
    enc_state = {
        k: v
        for k, v in full_ear.state_dict().items()
        if k in ("mean", "std") or k.startswith("encoder.")
    }
    enc_ear.load_state_dict(enc_state, strict=True)
    full_params = sum(p.numel() for p in full_ear.parameters())
    enc_params = sum(p.numel() for p in enc_ear.parameters())
    assert 0 < enc_params < full_params

    waveform = torch.randn(2, 2048)
    with torch.no_grad():
        assert torch.equal(full_ear.encode(waveform), enc_ear.encode(waveform))
    with pytest.raises(
        SkipLoadUnsupportedRequestError, match="encoder_only"
    ):
        enc_ear.decode(torch.randn(2, 64))

    ear_loader = Magi2EarLoader()
    meta_enc = ear_loader._extract_broadcast_meta(enc_ear)
    meta_full = ear_loader._extract_broadcast_meta(full_ear)
    assert meta_enc == (0, 0) and meta_full == (1, 0)
    rebuilt = ear_loader._build_empty_from_meta(*meta_enc, torch.device("cpu"))
    assert rebuilt.decoder is None and rebuilt.layers is None

    assert Magi2BaseWanLoader.supports_encoder_only_vae_load is True
    assert Magi2EarLoader.supports_encoder_only_vae_load is True
    assert Magi2BaseTurboLoader.supports_encoder_only_vae_load is True
    turbo_args = types.SimpleNamespace(
        skip_dit_load=True,
        vae_load_mode=VAELoadMode.ENCODER_ONLY.value,
        pipeline_config=Magi2BasePipelineConfig(),
        model_paths={},
    )
    turbo_stub, turbo_mem = Magi2BaseTurboLoader().load(
        str(tmp_path / "turbo_vae"), turbo_args, "turbo_vae", "diffusers"
    )
    assert isinstance(turbo_stub, SkippedVAEStub) and turbo_mem == 0.0
