# SPDX-License-Identifier: Apache-2.0
import asyncio

import pytest
import torch
from fastapi import HTTPException
from starlette.datastructures import FormData
from torch.nn import functional as F
from transformers import BatchEncoding

from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
from sglang.multimodal_gen.configs.pipeline_configs.abot_world_iris import (
    IrisPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.abot_world_iris import IrisSamplingParams
from sglang.multimodal_gen.registry import get_model_info
from sglang.multimodal_gen.runtime.cache.conditioning import (
    ConditioningCache,
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
    GenerateSession,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    get_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_api import (
    _build_video_sampling_params,
    _multipart_video_extras,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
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
    IrisTextEncodingStage,
)
from sglang.multimodal_gen.runtime.realtime.session import RealtimeSession
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args
from sglang.multimodal_gen.runtime.warmup.server import (
    build_client_warmup_reqs,
    should_run_synthetic_server_warmup,
)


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


@pytest.mark.parametrize(
    "kwargs", [{"warmup_mode": "server"}, {"enable_torch_compile": True}]
)
def test_iris_server_warmup(cuda_platform, iris_model_path, kwargs):
    """Registering realtime controls must still allow offline startup warmup."""
    args = ServerArgs.from_kwargs(model_path=iris_model_path, **kwargs)
    assert should_run_synthetic_server_warmup(args)
    reqs = build_client_warmup_reqs(args, warmup_input_path="first.png")
    assert reqs
    for req in reqs:
        assert req.session is None
        assert req.image_path == ["first.png"]


@pytest.fixture
def iris_realtime_session(cuda_platform, iris_model_path, tmp_path):
    args = ServerArgs.from_kwargs(
        model_path=iris_model_path, input_save_path=str(tmp_path)
    )
    args.pipeline_config.light_decoder_path = "taew2_2.pth"
    set_global_server_args(args)
    adapter = get_realtime_model_adapter(args)
    session = GenerateSession()
    session.set_adapter(adapter)
    return args, adapter, session


def test_iris_realtime_controls(iris_realtime_session):
    """Every chunk must retain the flow shift from the init request."""
    args, adapter, session = iris_realtime_session
    request = RealtimeVideoGenerationsRequest(
        type="init", prompt="day", num_frames=81, flow_shift=3.0
    )
    with pytest.raises(ValueError, match="first_frame"):
        asyncio.run(adapter.on_init(session, request))
    request.first_frame = b"image"
    request.condition_inputs = {"camera_actions": [["w", "j"], ["D"]]}
    asyncio.run(adapter.on_init(session, request))
    session.set_request(request)

    def sample():
        batch = adapter.prepare_next_request(session, args, session.new_chunk())
        session.generate_chunk_completed()
        assert batch.sampling_params.vae_decoder == "light"
        assert batch.flow_shift == 3.0
        return (
            batch.prompt,
            batch.sampling_params.action_sequence,
            batch.realtime_event_id,
        )

    def send(kind, payload, event_id):
        adapter.ingest_event(
            session,
            RealtimeEvent(type="event", kind=kind, payload=payload, event_id=event_id),
        )

    assert sample() == ("day", ["WJ"], None)
    assert sample() == ("day", ["D"], None)
    assert sample() == ("day", [""], None)
    send("camera_actions", {"mode": "state", "transitions": [{"actions": ["i"]}]}, 1)
    assert sample() == ("day", ["I"], 1)
    send("prompt", "night", 2)
    assert sample() == ("night", ["I"], 2)
    assert sample() == ("night", ["I"], 2)
    send("camera_actions", {"mode": "state", "transitions": [{"actions": []}]}, 3)
    assert sample() == ("night", [""], 3)
    with pytest.raises(ValueError, match="WASD/IJKL"):
        send("camera_actions", [["x"]], 4)
    send(
        "composite_input",
        {
            "input_types": ["prompt", "camera_actions"],
            "prompt": "snow",
            "camera_actions": [["s", "L"]],
        },
        5,
    )
    assert sample() == ("snow", ["SL"], 5)


def test_iris_realtime_script_limit(iris_realtime_session):
    """Oversized scripts must not drop the first block or replace active controls."""
    _, adapter, session = iris_realtime_session
    script = [["W"]] + [[]] * 510 + [["D"]]
    oversized = script + [["S"]]
    request = RealtimeVideoGenerationsRequest(
        type="init",
        prompt="day",
        first_frame=b"image",
        condition_inputs={"camera_actions": oversized},
    )
    with pytest.raises(ValueError, match="camera_actions.*512"):
        asyncio.run(adapter.on_init(session, request))
    state = session.adapter_state
    assert state.sample_camera_actions(1) is None

    request.condition_inputs["camera_actions"] = script
    asyncio.run(adapter.on_init(session, request))
    session.set_request(request)
    composite = {
        "input_types": ["prompt", "camera_actions"],
        "prompt": "night",
        "camera_actions": oversized,
    }
    for kind, payload in (
        ("camera_actions", oversized),
        ("composite_input", composite),
    ):
        event = RealtimeEvent(type="event", kind=kind, payload=payload)
        with pytest.raises(ValueError, match="camera_actions.*512"):
            adapter.ingest_event(session, event)
    assert not state.has_prompt()
    assert state.sample_camera_actions(512) == script


@pytest.mark.parametrize("disable_cache", [False, True])
def test_iris_realtime_text(cuda_platform, iris_model_path, monkeypatch, disable_cache):
    """The empty local prompt contributes its own EOS even for short global prompts."""
    args = ServerArgs.from_kwargs(
        model_path=iris_model_path, disable_conditioning_cache=disable_cache
    )
    set_global_server_args(args)
    for module in ("text_encoding", "model_specific_stages.abot_world_iris"):
        monkeypatch.setattr(
            f"sglang.multimodal_gen.runtime.pipelines_core.stages.{module}.get_local_torch_device",
            lambda: torch.device("cpu"),
        )

    def tokenize(texts, max_length, **kwargs):
        ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        for row, text in zip(ids, texts, strict=True):
            n = min(len(text), max_length - 1)
            row[:n] = 2
            row[n] = 1  # EOS
        return BatchEncoding({"input_ids": ids, "attention_mask": ids.ne(0).long()})

    class Encoder(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            # Mark the EOS with the segment length when encoding a live request.
            batch = get_forward_context().forward_batch
            if batch is not None and batch.session is not None:
                input_ids = input_ids.masked_fill(input_ids == 1, input_ids.shape[1])
            return BaseEncoderOutput(
                last_hidden_state=input_ids.unsqueeze(-1).float(),
                attention_mask=attention_mask,
            )

    stage = IrisTextEncodingStage([Encoder().eval()], [tokenize])
    session = RealtimeSession()

    def encode(prompt, session, max_length=None):
        batch = Req(
            sampling_params=IrisSamplingParams(prompt=prompt),
            session=session,
            max_sequence_length=max_length,
        )
        return stage.forward(batch, args)

    cache = ConditioningCache(65536)
    with cache.scope(enabled=not disable_cache), cache.group_scope():
        short = encode("day", session)
        # Identical tokenizer inputs must not share different QKV projections.
        offline = encode("day", None, max_length=384)
        assert offline.prompt_embeds[0][0, 3, 0] == 1
    assert short.prompt_embeds[0].shape == (1, 512, 1)
    assert short.prompt_embeds[0][0, 3, 0] == 384
    assert short.prompt_embeds[0][0, 384, 0] == 128
    assert short.prompt_seq_lens == [[5]]
    for mask in (short.prompt_attention_mask[0], short.prompt_embeds_mask[0]):
        assert mask[0].nonzero().flatten().tolist() == [0, 1, 2, 3, 384]
    if not disable_cache:
        assert encode("day", session).prompt_embeds[0] is short.prompt_embeds[0]

    long = "x" * 400
    live = encode(long, session).prompt_embeds[0][0, :, 0]
    assert live[382:386].tolist() == [2, 384, 128, 0]
    offline = encode(long, None).prompt_embeds[0][0, :, 0]
    assert offline[384] == 2
    assert offline[400] == 1


def test_iris_realtime_denoising(cuda_platform, iris_model_path):
    """A prompt or weight change refreshes text projections without replaying video."""
    args = ServerArgs.from_kwargs(model_path=iris_model_path)
    set_global_server_args(args)
    commits = []

    class Transformer:
        blocks = [None]
        text_scale = 1.0

        def act_control_adapter(self, keys, height, width):
            return keys

        def __call__(self, latent, timestep, context, action, cache, *, commit=False):
            layer = cache[0]
            projected = context * self.text_scale
            if layer.text_kv is None:
                layer.text_kv = projected
            assert torch.equal(layer.text_kv, projected)
            if commit:
                commits.append((latent.shape[2], action, layer.keys is None))
                layer.keys = latent
            return torch.ones_like(latent) * context.mean()

    stage = IrisDenoisingStage(
        Transformer(), SelfForcingFlowMatchScheduler(num_inference_steps=1000)
    )
    generator = torch.Generator().manual_seed(42)

    def generate(actions, session=None, index=0, prompt="day"):
        batch = Req(
            sampling_params=IrisSamplingParams(action_sequence=actions, prompt=prompt),
            prompt_embeds=[torch.full((1, 3, 4), 1.0 if prompt == "day" else 2.0)],
            image_latent=torch.ones(1, 2, 1, 2, 2),
            generator=[generator],
            session=session,
            block_idx=index,
        )
        return stage(batch, args).latents

    expected = generate(["W", "D"])
    commits.clear()
    generator.manual_seed(42)
    session = RealtimeSession()
    first = generate(["W"], session)
    second = generate(["D"], session, 1)
    torch.testing.assert_close(torch.cat([first, second], 2), expected)
    generate(["L"], session, 2, "night")
    invalidate_conditioning_caches()
    stage.transformer.text_scale = 2.0
    generate(["A"], session, 3, "night")
    assert commits == [
        (1, "W", True),
        (3, "W", False),
        (3, "D", False),
        (3, "L", False),
        (3, "A", False),
    ]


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
