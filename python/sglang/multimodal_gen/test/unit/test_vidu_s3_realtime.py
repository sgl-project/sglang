# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 Avatar realtime contracts: adapter events, audio chunks, admission."""

import asyncio
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.vidu_s3_realtime_adapter import (
    ViduS3RealtimeAdapter,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
    GenerateSession,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    get_realtime_model_adapter,
    has_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.realtime import (
    VIDU_REALTIME_CHUNK_BYTES,
    VIDU_REALTIME_PCM_CONDITION,
    audio_condition,
    pcm_waveform,
    silent_head,
)

CHUNK = VIDU_REALTIME_CHUNK_BYTES


def _session():
    session = GenerateSession()
    session.set_adapter(ViduS3RealtimeAdapter())
    session.set_request(RealtimeVideoGenerationsRequest(type="init", prompt="talk"))
    session.adapter_state.caption = "talk"
    return session


def _event(session, kind, payload=None):
    return session.adapter.ingest_event(
        session, RealtimeEvent(type="event", kind=kind, payload=payload)
    )


def test_adapter_events_become_half_second_chunks():
    server_args = SimpleNamespace(
        pipeline_config=ViduS3PipelineConfig(task_type=ModelTaskType.S2V)
    )
    assert has_realtime_model_adapter(server_args)
    assert get_realtime_model_adapter(server_args).max_inflight_chunks == 2
    editing = SimpleNamespace(
        pipeline_config=ViduS3PipelineConfig(task_type=ModelTaskType.V2V)
    )
    assert not has_realtime_model_adapter(editing)
    with pytest.raises(ValueError, match="not supported"):
        get_realtime_model_adapter(editing)

    session = _session()
    state = session.adapter_state
    _event(session, "audio", {"pcm": b"\x01\x00" * ((CHUNK + 1000) // 2)})
    assert len(state.chunks) == 1 and len(state.buffer) == 1000
    for bad, match in ((b"\x00" * 3, "whole int16"), (1, "audio payload")):
        with pytest.raises(ValueError, match=match):
            _event(session, "audio", {"pcm": bad})

    _event(session, "prompt", {"caption": "wave"})
    _event(session, "end")
    # End pads the partial chunk to 0.5 s.
    assert [len(pcm) for pcm, _ in state.chunks] == [CHUNK, CHUNK]
    inputs = session.adapter.sample_chunk_inputs(
        session, None, session.new_pipelined_chunk(), 13
    )
    assert inputs.prompt == "wave"
    assert len(inputs.condition_inputs[VIDU_REALTIME_PCM_CONDITION]) == CHUNK
    with pytest.raises(ValueError, match="after end"):
        _event(session, "audio", {"pcm": b"\x00\x00"})


def test_end_after_the_last_chunk_stops_the_pipelined_producer():
    session = _session()
    _event(session, "audio", {"pcm": b"\x00" * CHUNK})
    first = session.new_pipelined_chunk()
    session.adapter.sample_chunk_inputs(session, None, first, 13)
    assert session.request.max_chunks is None
    assert session.submitted_chunk_cnt == 1 and session.generate_chunk_cnt == 0
    _event(session, "end")
    asyncio.run(session.adapter.wait_for_next_chunk(session))
    assert session.request.max_chunks == 1
    assert session.submitted_max_chunks() and not session.reached_max_chunks()
    session.dispose()
    assert session.submitted_chunk_cnt == 0


def test_audio_condition_follows_the_live_engine_context():
    pcm = (np.sin(np.arange(12000) / 10) * 8000).astype("<i2").tobytes()
    wave = pcm_waveform(pcm)
    assert wave.shape == (1, 2, 24000) and torch.equal(wave[:, 0], wave[:, 1])

    lengths = {"dac": [], "speech": []}

    class Dac:
        downsampling_ratio = 960

        def encode(self, wave):
            lengths["dac"].append(wave.shape[-1])
            return torch.zeros(1, 64, wave.shape[-1] // 960)

    def speech(wave):
        lengths["speech"].append(wave.shape[-1])
        return torch.zeros(1, wave.shape[-1] // 960, 768)

    head = audio_condition(Dac(), speech, silent_head(), None)
    assert [t.shape[-1] for t in head] == [8, 8]
    audio_ref, speech_cond = audio_condition(Dac(), speech, wave, silent_head())
    assert audio_ref.shape == (1, 64, 25) and speech_cond.shape == (1, 768, 25)
    # DAC sees five tokens of left context; Wav2Vec sees the previous chunk.
    assert lengths["dac"][-1] == 24000 + 5 * 960
    assert lengths["speech"][-1] == 24000 + silent_head().shape[-1]


def test_pcm_chunks_satisfy_the_avatar_audio_admission():
    config = ViduS3PipelineConfig(task_type=ModelTaskType.S2V)
    live = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V,
        image_path="portrait.png",
        num_frames=25,
        condition_inputs={VIDU_REALTIME_PCM_CONDITION: b"\x00" * 4},
    )
    live._validate_with_pipeline_config(config)
    offline = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V, image_path="portrait.png", num_frames=25
    )
    with pytest.raises(ValueError, match="audio_path"):
        offline._validate_with_pipeline_config(config)


@pytest.mark.parametrize("component", ["backbone", "refiner"])
def test_realtime_restores_request_quality_before_running_chunk(component, monkeypatch):
    from sglang.kernels.ops.diffusion.sites.vidu_s3_fused_site import VIDU_S3_FUSED_OPS
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
        denoising,
    )

    model = torch.nn.Module()
    VIDU_S3_FUSED_OPS.mark(model)
    stage = (
        denoising.ViduS3BackboneStage(model, avatar=True)
        if component == "backbone"
        else denoising.ViduS3RefineDecodeStage(model, None, avatar=True)
    )
    monkeypatch.setattr(
        stage, "_forward_realtime", lambda *_: VIDU_S3_FUSED_OPS.is_enabled(model)
    )
    # Each new chunk must respect its request even after an offline or live
    # request on the same worker mounted a different set of fusions.
    for quality, expected in (("lossless", True), ("exact", False), ("high", True)):
        batch = SimpleNamespace(session=object(), quality=quality)
        assert stage.forward(batch, None) is expected


def test_worker_rollout_is_rank_local_and_independent_of_offline_forward():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.realtime import (
        ViduS3WorkerState,
        bind_vidu_worker_state,
        realtime_model_view,
    )
    from sglang.multimodal_gen.runtime.realtime.session import RealtimeSession

    model = torch.nn.Linear(2, 2)
    model.history = ()
    worker = RealtimeSession()
    with bind_vidu_worker_state(worker):
        view = realtime_model_view(model)
        assert view.weight is model.weight
        view.history = ("first chunk",)

    # The offline request uses the same weights and resets its own history.
    model.history = ("offline",)
    model.history = ()
    broadcast = pickle.loads(pickle.dumps(worker))
    with bind_vidu_worker_state(broadcast):
        assert realtime_model_view(model).history == ()
    with bind_vidu_worker_state(worker):
        assert realtime_model_view(model) is view
        assert view.history == ("first chunk",)
    owned = worker.get_state(ViduS3WorkerState)
    worker.dispose()
    assert not owned.views
