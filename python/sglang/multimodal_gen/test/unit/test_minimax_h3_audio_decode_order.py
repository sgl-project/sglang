# SPDX-License-Identifier: Apache-2.0
"""Where the MiniMax-H3 decoding stage decodes and shares the audio (CPU)."""

from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    decoding,
)


@pytest.fixture
def decoder_setup(monkeypatch):
    frames = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 2, 2)
    events = []

    def decode_video(latents, **kwargs):
        events.append("video")
        if "on_frames" in kwargs:
            kwargs["on_frames"](frames)
        return frames.clone()

    video_vae = SimpleNamespace(
        training=False,
        decode_base=decode_video,
        processor=SimpleNamespace(revert_tensor=lambda x, **kwargs: x),
    )
    stage = decoding.MiniMaxH3DecodingStage.__new__(decoding.MiniMaxH3DecodingStage)
    stage.component_name = "video_vae"
    stage.video_vae = video_vae
    stage.audio_vae = SimpleNamespace(sample_rate=32000)
    monkeypatch.setattr(
        stage, "use_declared_component", lambda **kwargs: nullcontext(video_vae)
    )
    monkeypatch.setattr(
        stage,
        "_get_vae_decode_fn",
        lambda _module, _args, **kwargs: kwargs["decode_fn"],
    )
    monkeypatch.setattr(
        decoding, "resolve_decode_precision", lambda *args: torch.float32
    )
    monkeypatch.setattr(decoding, "autocast_enabled_for_device", lambda *args: False)
    monkeypatch.setattr(
        decoding, "autocast_context", lambda *args, **kwargs: nullcontext()
    )
    monkeypatch.setattr(decoding, "use_vae_fast_path", lambda *args: nullcontext())
    monkeypatch.setattr(stage, "_audio_tile_plan", Mock(return_value=(None, 0, 1)))
    args = SimpleNamespace(
        disable_autocast=True,
        pipeline_config=SimpleNamespace(
            light_decoder_path=None,
            vae_config=SimpleNamespace(
                arch_config=SimpleNamespace(
                    latents_mean=[0, 0, 0], latents_std=[1, 1, 1]
                )
            ),
            trim_audio_to_video=False,
            post_decoding=lambda x, _args: x,
            default_vae_decoder="full",
        ),
    )
    batch = SimpleNamespace(
        latents=torch.zeros_like(frames),
        audio_latents=torch.randn(2, 3, 4),
        extra={},
        sampling_params=SimpleNamespace(quality="lossless"),
        trajectory_timesteps=None,
        trajectory_latents=None,
        rollout_trajectory_data=None,
        metrics=None,
    )
    return stage, batch, args, frames, events


def test_audio_decoded_first_is_shared_after_the_video(monkeypatch, decoder_setup):
    stage, batch, args, frames, events = decoder_setup
    waveform = torch.randn(2, 1, 16)
    payload = {"waveform": waveform, "sample_rate": 32000}
    monkeypatch.setattr(stage, "_overlaps_audio_decode", lambda _args: False)
    monkeypatch.setattr(
        stage,
        "_decode_owner_audio",
        lambda *args: events.append("audio") or (payload, None),
    )
    monkeypatch.setattr(
        stage,
        "_share_audio",
        lambda *args: events.append("share") or (waveform, 32000),
    )
    monkeypatch.setattr(
        decoding, "streamed_video_output_path", lambda *args, **kwargs: None
    )
    output = stage.forward(batch, args)
    assert events == ["audio", "video", "share"]
    stage._audio_tile_plan.assert_called_once_with(False)
    assert torch.equal(output.output, frames)
    assert torch.equal(output.audio, waveform.permute(1, 0, 2))
    assert output.audio_sample_rate == 32000


@pytest.mark.parametrize("trim_audio", [False, True])
def test_overlapped_audio_feeds_the_encoder_and_is_shared_before_it_closes(
    monkeypatch, decoder_setup, trim_audio
):
    stage, batch, args, frames, events = decoder_setup
    batch.num_frames, batch.fps = 1, 10
    args.pipeline_config.trim_audio_to_video = trim_audio
    waveform = torch.randn(2, 1, 3216)
    output_waveform = waveform.permute(1, 0, 2)
    if trim_audio:
        output_waveform = output_waveform[..., :3200]
    payload = {"waveform": waveform, "sample_rate": 32000}
    job = Future()

    def start_decode(_latent, _args, finish):
        decoded = finish(waveform, payload["sample_rate"])
        job.set_result((payload, decoded, decoded[0]))
        return job

    start = Mock(side_effect=start_decode)
    monkeypatch.setattr(stage, "_overlaps_audio_decode", lambda _args: True)
    monkeypatch.setattr(stage, "_start_owner_audio", start)
    monkeypatch.setattr(
        stage,
        "_join_owner_audio",
        lambda started: events.append("join") or (payload, started.result()[1], None),
    )
    monkeypatch.setattr(
        stage,
        "_share_audio",
        lambda *args: events.append("share") or (waveform, 32000),
    )
    monkeypatch.setattr(
        decoding, "streamed_video_output_path", lambda *args, **kwargs: "a.mp4"
    )

    class Stream:
        def __init__(
            self, path, request, finish_frames, audio, sample_rate, *, use_nvenc
        ):
            # the encoder resolves the audio on its own thread
            assert use_nvenc == decoding.diffusion_envs.SGLANG_USE_NVENC
            assert callable(audio) and sample_rate == 32000
            assert torch.equal(audio(), output_waveform[0])

        def __call__(self, part):
            pass

        def finish(self):
            events.append("finish")
            return ["a.mp4"]

        def abort(self):
            pytest.fail("unexpected stream abort")

    monkeypatch.setattr(decoding, "EncodeWhileDecoding", Stream)
    output = stage.forward(batch, args)
    start.assert_called_once()
    stage._audio_tile_plan.assert_called_once_with(True)
    assert events == ["video", "join", "share", "finish"]
    assert output.output_file_paths == ["a.mp4"]
    assert torch.equal(output.audio, output_waveform)
    assert output.audio_sample_rate == 32000


def test_npu_audio_overlap_and_side_stream(monkeypatch):
    args = SimpleNamespace(
        residency_mode=lambda name: decoding.RESIDENT,
    )
    monkeypatch.setattr(decoding.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(decoding.current_platform, "is_npu", lambda: True)
    monkeypatch.setattr(decoding, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(decoding, "get_decode_parallel_world_size", lambda: 8)
    assert decoding.MiniMaxH3DecodingStage._overlaps_audio_decode(args) is True
    monkeypatch.setattr(
        decoding, "get_replica_group", lambda: SimpleNamespace(ranks=[0, 1, 2, 3, 4, 5, 6, 7], rank_in_group=0)
    )
    monkeypatch.setattr(
        decoding,
        "get_decode_parallel_group_coordinator",
        lambda: SimpleNamespace(ranks=[0, 1, 2, 3, 4, 5, 6, 7]),
    )
    assert decoding.MiniMaxH3DecodingStage._audio_tile_plan(True) == (
        0,
        decoding._NPU_OVERLAP_AUDIO_TILES,
        0,
    )

    monkeypatch.setattr(decoding, "get_decode_parallel_world_size", lambda: 1)
    assert decoding.MiniMaxH3DecodingStage._overlaps_audio_decode(args) is False
    monkeypatch.setattr(decoding, "get_decode_parallel_world_size", lambda: 8)

    # Verify _start_owner_audio / _join_owner_audio use torch.npu and handle
    # Stream(priority=-1) fallback cleanly.
    stream_events = []

    class FakeStream:
        def __init__(self, priority=None):
            if priority is not None:
                raise TypeError("priority unsupported")
            stream_events.append("created")

        def wait_stream(self, other):
            stream_events.append(("wait", other))

    current_stream = SimpleNamespace(
        wait_stream=lambda other: stream_events.append(("main_wait", other))
    )
    fake_npu = SimpleNamespace(
        Stream=FakeStream,
        current_stream=lambda: current_stream,
        current_device=lambda: 0,
        device=lambda dev: nullcontext(),
        stream=lambda s: nullcontext(),
    )
    monkeypatch.setattr(decoding, "_device_stream_module", lambda: fake_npu)
    monkeypatch.setattr(
        decoding, "get_replica_group", lambda: SimpleNamespace(rank_in_group=0)
    )

    waveform = torch.randn(2, 1, 16)
    audio_vae = SimpleNamespace(training=False, sample_rate=32000)
    stage = decoding.MiniMaxH3DecodingStage.__new__(decoding.MiniMaxH3DecodingStage)
    stage.audio_vae = audio_vae
    stage._audio_thread = None
    stage._audio_stream = None
    monkeypatch.setattr(
        stage, "use_declared_component", lambda **kwargs: nullcontext(audio_vae)
    )
    monkeypatch.setattr(
        stage,
        "_run_audio_vae",
        lambda vae, latent, sargs: {"waveform": waveform, "sample_rate": 32000},
    )

    audio_latent = torch.randn(2, 3, 4)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    job = stage._start_owner_audio(
        audio_latent,
        args,
        lambda w, sr: w.permute(1, 0, 2).contiguous(),
    )
    assert job is not None
    payload, out_wave, exc = stage._join_owner_audio(job)
    assert exc is None
    assert payload["sample_rate"] == 32000
    assert torch.equal(out_wave, waveform.permute(1, 0, 2))
    assert "created" in stream_events
    assert any(isinstance(e, tuple) and e[0] == "main_wait" for e in stream_events)
    if stage._audio_thread is not None:
        stage._audio_thread.shutdown(wait=True)


def test_run_audio_vae_uses_npu_autocast_device_type(monkeypatch):
    seen_autocast = []

    def fake_autocast(*, device_type, dtype, enabled):
        seen_autocast.append((device_type, dtype, enabled))
        return nullcontext()

    monkeypatch.setattr(torch, "autocast", fake_autocast)
    monkeypatch.setattr(decoding, "resolve_precision", lambda *a, **k: torch.bfloat16)
    monkeypatch.setattr(decoding, "autocast_enabled_for_device", lambda *a, **k: True)
    monkeypatch.setattr(
        decoding, "_reverse_normalize_latents", lambda x, **k: x
    )

    class FakeNpuAudioLatent:
        device = SimpleNamespace(type="npu")

    stage = decoding.MiniMaxH3DecodingStage.__new__(decoding.MiniMaxH3DecodingStage)
    stage._compiled_audio_vae_decode = None
    monkeypatch.setattr(
        stage,
        "_get_vae_decode_fn",
        lambda _m, _a, **k: k["decode_fn"],
    )
    audio_vae = SimpleNamespace(
        sample_rate=32000,
        decode=lambda x: torch.zeros(2, 1, 16),
    )
    args = SimpleNamespace(
        disable_autocast=False,
        pipeline_config=SimpleNamespace(
            audio_vae_config=SimpleNamespace(
                arch_config=SimpleNamespace(latents_mean=[0.0], latents_std=[1.0])
            )
        ),
    )
    payload = stage._run_audio_vae(audio_vae, FakeNpuAudioLatent(), args)
    assert payload["sample_rate"] == 32000
    assert seen_autocast == [("npu", torch.bfloat16, True)]
