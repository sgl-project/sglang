# SPDX-License-Identifier: Apache-2.0
"""Light decoders: checkpoint loading, configuration and per-request
selection in the decoding stage."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.multimodal_gen.runtime.models.vaes import light_decoder as ld
from sglang.multimodal_gen.runtime.models.vaes.tiny_autoencoder import (
    TinyImageDecoder,
    TinyVideoDecoder,
)


@pytest.mark.parametrize("prefix", ["", "decoder.", "taesd_decoder."])
def test_checkpoint_prefixes_and_strict_keys(tmp_path, prefix):
    from safetensors.torch import save_file

    net = TinyImageDecoder(4)
    state = {prefix + k: v for k, v in net.decoder.state_dict().items()}
    state["encoder.ignored"] = torch.ones(1)
    state["vae_scale"] = torch.tensor(0.18215)
    path = tmp_path / "tiny.safetensors"
    save_file(state, path)
    restored = ld.load_light_decoder(
        str(path), "taesd", dtype=torch.float32, device=torch.device("cpu")
    )
    for key, value in net.decoder.state_dict().items():
        assert torch.equal(value, restored.net.decoder.state_dict()[key])
    state.pop(prefix + "1.weight")
    save_file(state, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        ld.load_light_decoder(
            str(path), "taesd", dtype=torch.float32, device=torch.device("cpu")
        )


def test_vae_space_checkpoint_and_unexpected_weights(tmp_path):
    torch.manual_seed(0)
    net = TinyVideoDecoder(16).eval()
    path = tmp_path / "lighttaew2_1.pth"
    torch.save({"decoder." + k: v for k, v in net.decoder.state_dict().items()}, path)
    load = ld.load_light_decoder
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="latents_mean"):
        load(str(path), "lighttaew2_1", dtype=torch.float32, device=cpu)
    mean, std = torch.randn(16).tolist(), (torch.rand(16) + 0.5).tolist()
    decoder = load(
        str(path),
        "lighttaew2_1",
        dtype=torch.float32,
        device=cpu,
        latents_mean=mean,
        latents_std=std,
    )
    assert decoder.arch == "lighttaew2_1" and decoder.is_video
    z = torch.randn(1, 16, 2, 2, 2)
    raw = z * torch.tensor(std).view(1, -1, 1, 1, 1) + torch.tensor(mean).view(
        1, -1, 1, 1, 1
    )
    with torch.inference_mode():
        torch.testing.assert_close(decoder.decode(z), net.decode(raw))
    torch.save({"decoder.bogus.weight": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="Unexpected light decoder"):
        ld.load_light_decoder(
            str(path), "taew2_1", dtype=torch.float32, device=torch.device("cpu")
        )


def test_taew22_streaming_matches_one_shot(light_stage):
    from sglang.multimodal_gen.runtime.realtime.session import RealtimeSession

    stage, _, args = light_stage
    decoder = ld.LightDecoder("taew2_2", TinyVideoDecoder(48).eval())
    latents = torch.randn(1, 48, 7, 2, 3)
    session = RealtimeSession()

    def stream(z, session):
        batch = _batch("light", z)
        batch.session = session
        return stage._decode_light(batch, args, decoder)[0]

    first = stream(latents[:, :, :4], session)
    other = stream(latents[:, :, :4], RealtimeSession())
    second = stream(latents[:, :, 4:], session)
    assert first.shape[2] == 13 and second.shape[2] == 12
    torch.testing.assert_close(first, other)
    torch.testing.assert_close(torch.cat([first, second], 2), decoder.decode(latents))


def test_light_decoder_rejects_mismatched_channels():
    decoder = ld.LightDecoder("taeh3", TinyVideoDecoder(24))
    with pytest.raises(ValueError, match="24-channel"):
        decoder.decode(torch.zeros(1, 16, 2, 2, 2))


def _pipeline_config(**overrides):
    config = SimpleNamespace(
        light_decoder_path=None,
        light_decoder_arch=None,
        default_vae_decoder="full",
        vae_config=SimpleNamespace(arch_config=SimpleNamespace()),
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"light_decoder_path": "w.pth"}, "no default light decoder"),
        ({"light_decoder_path": "w.pth", "light_decoder_arch": "nope"}, "Unknown"),
        ({"default_vae_decoder": "light"}, "needs --light-decoder-path"),
        ({"default_vae_decoder": "tiny"}, "default_vae_decoder must be"),
        (
            {"light_decoder_path": "w.pth", "light_decoder_arch": "taeltx2"},
            "LTX-2.3/2.5",
        ),
    ],
)
def test_invalid_configuration(overrides, match):
    with pytest.raises(ValueError, match=match):
        ld.validate_light_decoder_config(_pipeline_config(**overrides))


def test_valid_configuration():
    ld.validate_light_decoder_config(_pipeline_config())
    ld.validate_light_decoder_config(
        _pipeline_config(
            light_decoder_path="w.pth",
            light_decoder_arch="lighttaew2_1",
            default_vae_decoder="light",
        )
    )


def test_model_defaults():
    from sglang.multimodal_gen.configs.pipeline_configs.flux import (
        Flux2PipelineConfig,
        FluxPipelineConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.ltx_2 import (
        LTX2PipelineConfig,
        LTX23PipelineConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
        MiniMaxH3PipelineConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        Wan2_2_T2V_A14B_Config,
        Wan2_2_TI2V_5B_Config,
        WanI2V480PConfig,
        WanT2V480PConfig,
    )

    expected = {
        WanT2V480PConfig: "taew2_1",
        WanI2V480PConfig: "taew2_1",
        Wan2_2_T2V_A14B_Config: "taew2_1",
        Wan2_2_TI2V_5B_Config: "taew2_2",
        MiniMaxH3PipelineConfig: "taeh3",
        FluxPipelineConfig: "taef1",
        Flux2PipelineConfig: "taef2",
        LTX2PipelineConfig: "taeltx2",
        LTX23PipelineConfig: None,
    }
    for cls, arch in expected.items():
        assert ld.light_decoder_arch(cls()) == arch, cls.__name__


def test_cli_flags():
    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser

    parser = FlexibleArgumentParser()
    PipelineConfig.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--light-decoder-path",
            "lightx2v/Autoencoders/lighttaew2_1.safetensors",
            "--light-decoder-arch",
            "lighttaew2_1",
            "--default-vae-decoder",
            "light",
        ]
    )
    assert parsed.light_decoder_path.endswith("lighttaew2_1.safetensors")
    assert parsed.light_decoder_arch == "lighttaew2_1"
    assert parsed.default_vae_decoder == "light"
    defaults = parser.parse_args([])
    # None leaves the model's own default in place
    assert defaults.light_decoder_arch is None and defaults.default_vae_decoder is None


def test_sampling_params_vae_decoder():
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

    with pytest.raises(ValueError, match="vae_decoder"):
        SamplingParams(vae_decoder="tiny")._validate()
    params = SamplingParams()
    params._adjust_vae_decoder(_pipeline_config())
    assert params.vae_decoder == "full"
    params = SamplingParams()
    params._adjust_vae_decoder(
        _pipeline_config(light_decoder_path="w.pth", default_vae_decoder="light")
    )
    assert params.vae_decoder == "light"
    with pytest.raises(ValueError, match="--light-decoder-path"):
        SamplingParams(vae_decoder="light")._adjust_vae_decoder(_pipeline_config())


class _ExplodingVAE(nn.Module):
    use_parallel_decode = False

    def decode(self, *args, **kwargs):
        raise AssertionError("the full VAE must not run for a light request")


class _Capture(nn.Module):
    latent_channels = 1

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def decode(self, latents, chunk_frames=None):
        self.input = latents.clone()
        return latents.expand(-1, 3, -1, -1, -1).clamp(0, 1)


@pytest.fixture
def light_stage():
    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
        DecodingStage,
    )

    light = ld.LightDecoder("taew2_1", _Capture())
    light.is_video = False  # skip the channel check of the stand-in network
    ld.register_light_decoder("vae", light)
    config = PipelineConfig(light_decoder_path="unused.pth")
    args = SimpleNamespace(
        pipeline_config=config, model_loaded={"vae": True}, component_precisions={}
    )
    stage = DecodingStage(_ExplodingVAE())
    yield stage, light, args
    ld.register_light_decoder("vae", None)


def _batch(vae_decoder, latents):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(vae_decoder=vae_decoder, quality="lossless"),
        latents=latents,
        return_trajectory_decoded=False,
    )


def test_stage_light_request_skips_the_vae(light_stage):
    stage, light, args = light_stage
    assert not stage.component_uses(args)[0].start_at_stage_entry
    z = torch.full((1, 1, 2, 1, 1), 0.25)
    frames, paths, trajectory = stage._decode_light(_batch("light", z), args, light)
    assert torch.equal(light.net.input, z)
    assert frames.shape == (1, 3, 2, 1, 1) and paths is None and trajectory is None
    assert stage._requested_light_decoder(_batch("light", z), args) is light


def test_stage_full_request_ignores_loaded_light_decoder(light_stage):
    stage, _, args = light_stage
    assert stage._requested_light_decoder(_batch("full", None), args) is None
    args.pipeline_config.default_vae_decoder = "light"
    assert stage._requested_light_decoder(_batch(None, None), args) is not None


def test_stage_without_light_decoder_rejects_light_request():
    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
        DecodingStage,
    )

    args = SimpleNamespace(pipeline_config=PipelineConfig())
    stage = DecodingStage(_ExplodingVAE())
    with pytest.raises(ValueError, match="--light-decoder-path"):
        stage._requested_light_decoder(_batch("light", None), args)


def test_custom_decode_stages_opt_out():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
        DecodingStage,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
        MiniMaxH3DecodingStage,
    )

    class CustomDecode(DecodingStage):
        def decode(self, latents, server_args, **kwargs):
            return latents

    assert DecodingStage(_ExplodingVAE()).supports_light_decoder
    assert not CustomDecode(_ExplodingVAE()).supports_light_decoder
    assert MiniMaxH3DecodingStage(video_vae=None, audio_vae=None).supports_light_decoder
