# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from fastapi import HTTPException
from starlette.datastructures import FormData
from torch.nn import functional as F

from sglang.multimodal_gen.configs.pipeline_configs.abot_world_iris import (
    IrisPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.abot_world_iris import IrisSamplingParams
from sglang.multimodal_gen.registry import get_model_info
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import (
    _build_video_sampling_params,
    _multipart_video_extras,
)
from sglang.multimodal_gen.runtime.models.dits.abot_world_iris import (
    REF_TOKENS,
    IrisActionAdapter,
    IrisLayerCache,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_self_forcing_flow_match import (
    SelfForcingFlowMatchScheduler,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    WanResample,
    forward_context,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.abot_world_iris import (
    IrisDenoisingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args


@pytest.fixture
def iris_model_path(tmp_path):
    # The published model has no diffusers model_index.json.
    path = tmp_path / "ABot-World-0-5-5B-Iris"
    path.mkdir()
    return str(path)


def test_native_iris_registry(iris_model_path):
    info = get_model_info(iris_model_path)
    assert info.pipeline_cls.pipeline_name == "ABotWorldIrisPipeline"
    assert info.pipeline_config_cls is IrisPipelineConfig
    assert info.sampling_param_cls is IrisSamplingParams


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"tp_size": 2}, "--tp-size"),
        ({"sp_degree": 2}, "--sp-degree"),
        ({"enable_cfg_parallel": True}, "does not support CFG parallelism"),
        ({"cfg_parallel_degree": 2}, "does not support CFG parallelism"),
    ],
)
def test_iris_rejects_parallelism_before_worker_startup(
    cuda_platform, iris_model_path, kwargs, error
):
    with pytest.raises(ValueError, match=error):
        ServerArgs.from_kwargs(model_path=iris_model_path, num_gpus=2, **kwargs)


@pytest.mark.parametrize(
    "flag", ["return_trajectory_latents", "return_trajectory_decoded"]
)
def test_iris_rejects_unsupported_trajectory_outputs(flag):
    with pytest.raises(ValueError, match=flag):
        IrisSamplingParams(**{flag: True})


def test_iris_multipart_action_sequence():
    """The OpenAI SDK sends a repeated bracketed field with an uploaded image."""
    form = FormData(
        [("action_sequence[]", "W"), ("action_sequence[]", "D"), ("unknown[]", "X")]
    )
    extras = _multipart_video_extras(
        form, extra_body=None, extra_params=None, sampling_params_cls=IrisSamplingParams
    )
    assert extras == {"action_sequence": ["W", "D"]}


def test_iris_video_request_duration(cuda_platform, iris_model_path):
    """The generic four-second default must not override the action count."""
    set_global_server_args(ServerArgs.from_kwargs(model_path=iris_model_path))

    def build(**kwargs):
        request = VideoGenerationsRequest(
            prompt="A hiker",
            input_reference="first.png",
            action_sequence=["W", "D"],
            **kwargs,
        )
        return _build_video_sampling_params("iris", request)

    params = build()
    assert (params.num_frames, params.fps) == (25, 12)
    assert build(fps=24).fps == 24
    assert build(seconds=2).num_frames == 25
    with pytest.raises(HTTPException, match="Expected 25 frames"):
        build(seconds=1)
    with pytest.raises(HTTPException, match="Expected 25 frames"):
        build(num_frames=13)


def test_iris_multi_output_denoising(cuda_platform, iris_model_path):
    """Both prefill and denoising need one set of conditioning per output."""
    server_args = ServerArgs.from_kwargs(model_path=iris_model_path)
    set_global_server_args(server_args)
    request = VideoGenerationsRequest(
        prompt="A hiker", input_reference="first.png", n=2, num_frames=13
    )
    batch = Req(
        sampling_params=_build_video_sampling_params("iris", request),
        prompt_embeds=[torch.ones(1, 3, 4)],
        image_latent=torch.ones(1, 2, 1, 2, 2),
        generator=[torch.Generator().manual_seed(seed) for seed in (42, 43)],
    )

    class Transformer:
        blocks = []

        def act_control_adapter(self, keys, height, width):
            return None

        def __call__(self, latent, timestep, context, action, cache, *, commit=False):
            assert latent.shape[0] == timestep.shape[0] == context.shape[0] == 2
            return torch.zeros_like(latent)

    scheduler = SelfForcingFlowMatchScheduler(num_inference_steps=1000)
    stage = IrisDenoisingStage(Transformer(), scheduler)
    result = stage(batch, server_args)
    assert "IrisDenoisingStage" in result.metrics.denoising_stages
    assert result.latents.shape == (2, 2, 4, 2, 2)
    torch.testing.assert_close(result.latents[0, :, 0], result.latents[1, :, 0])
    assert not torch.equal(result.latents[0, :, 1:], result.latents[1, :, 1:])


def test_iris_flow_shift_is_request_local(cuda_platform, iris_model_path):
    """A shift override must match a dedicated scheduler and leave the next request alone."""
    server_args = ServerArgs.from_kwargs(model_path=iris_model_path)
    set_global_server_args(server_args)
    timesteps = []

    class Transformer:
        blocks = []

        def act_control_adapter(self, keys, height, width):
            return None

        def __call__(self, latent, timestep, context, action, cache, *, commit=False):
            if not commit:
                timesteps.append(timestep.item())
            return torch.ones_like(latent)

    def make_stage(shift):
        scheduler = SelfForcingFlowMatchScheduler(
            num_inference_steps=1000, shift=shift, sigma_min=0.0, extra_one_step=True
        )
        return IrisDenoisingStage(Transformer(), scheduler)

    def sample(stage, flow_shift=None):
        timesteps.clear()
        batch = Req(
            sampling_params=IrisSamplingParams(flow_shift=flow_shift),
            prompt_embeds=[torch.ones(1, 3, 4)],
            image_latent=torch.ones(1, 2, 1, 2, 2),
            generator=[torch.Generator().manual_seed(42)],
        )
        return stage(batch, server_args).latents

    stage = make_stage(5.0)
    shifted = sample(stage, flow_shift=3.0)
    assert timesteps == pytest.approx([1000, 900, 750, 500])
    torch.testing.assert_close(shifted, sample(make_stage(3.0)))
    torch.testing.assert_close(sample(stage), sample(make_stage(5.0)))


@pytest.mark.parametrize("shift", [0, -1, float("nan"), float("inf")])
def test_iris_rejects_invalid_flow_shift(shift):
    with pytest.raises(ValueError, match="flow_shift"):
        IrisSamplingParams(flow_shift=shift)


def test_held_action_matches_pixel_unshuffle():
    adapter = IrisActionAdapter(3)
    with torch.no_grad():
        # W and L are separated by six keys in the checkpoint's channel order.
        keys = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        pixels = keys.repeat_interleave(4).view(1, 32, 1, 1).expand(1, 32, 64, 96)
        reference = adapter.residual_blocks(adapter.conv(F.pixel_unshuffle(pixels, 16)))
        torch.testing.assert_close(adapter("WL", 4, 6).squeeze(2), reference)


def test_iris_temporal_upsampling_caches_the_initial_frame():
    up = WanResample(2, "upsample3d", upsample_out_dim=2)
    up.resample = torch.nn.Identity()
    x = torch.randn(1, 2, 2, 3, 4)
    with forward_context(feat_cache_arg=[None], feat_idx_arg=0):
        torch.testing.assert_close(up(x[:, :, :1]), x[:, :, :1])

    up.upsample_first_frame = True
    cache = [None]
    chunks = []
    for t in range(2):
        with forward_context(feat_cache_arg=cache, feat_idx_arg=0):
            chunks.append(up(x[:, :, t : t + 1]))
    # Interleave both temporal outputs from the convolution, dropping only
    # the leading sample. The second chunk must see the first chunk's input.
    even, odd = up.time_conv(x).chunk(2, dim=1)
    expected = torch.stack((even, odd), dim=3).flatten(2, 3)[:, :, 1:]
    torch.testing.assert_close(torch.cat(chunks, dim=2), expected)


def test_cache_eviction_keeps_reference_slots_and_only_commits_clean_blocks():
    cache = IrisLayerCache()
    refs = torch.full((1, REF_TOKENS, 1), -1.0)

    def frames(values):
        return torch.tensor(values, dtype=torch.float32).view(1, -1, 1)

    initial = torch.cat((refs, frames([0, 1, 2, 3])), dim=1)
    cache.visible_kv(initial, -initial, REF_TOKENS + 4, commit=True)
    for commit, values in ((False, [41, 51, 61]), (True, [4, 5, 6])):
        new = frames(values)
        k, v = cache.visible_kv(new, -new, REF_TOKENS + 6, commit)
        torch.testing.assert_close(k[:, :REF_TOKENS], refs)
        torch.testing.assert_close(k[:, REF_TOKENS:], frames([1, 2, 3, *values]))
        torch.testing.assert_close(v, -k)
        torch.testing.assert_close(cache.keys, k if commit else initial)


@pytest.mark.parametrize("actions", [[], "W", ["left"], [1]])
def test_rejects_invalid_actions(actions):
    params = IrisSamplingParams(action_sequence=actions)
    with pytest.raises(ValueError, match="action_sequence|WASD"):
        params._adjust_visual_fields(None, None)
