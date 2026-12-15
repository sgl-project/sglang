# SPDX-License-Identifier: Apache-2.0
"""What the H3 SFT target stage hands its VAEs."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    sft_encoding,
)

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="decodes a clip with ffmpeg"
)

NUM_FRAMES, WIDTH, HEIGHT = 8, 64, 32


@pytest.fixture(scope="module")
def clip_path(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("sft") / "clip.mp4")
    source = f"testsrc2=size={WIDTH}x{HEIGHT}:rate=24,format=yuv420p"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source]
    command += ["-frames:v", str(NUM_FRAMES), "-c:v", "libx264", path]
    subprocess.run(command, check=True)
    return path


def _decode(path: str, start_frame: int, num_frames: int) -> np.ndarray:
    return sft_encoding._decode_frame_window(
        path,
        start_frame=start_frame,
        num_frames=num_frames,
        width=WIDTH,
        height=HEIGHT,
    )


def test_frame_window_is_frame_exact(clip_path):
    """A window is the same frames a full decode has at those indices; a
    time-based seek or a rate filter would shift or duplicate them."""
    full = _decode(clip_path, 0, NUM_FRAMES)
    assert full.shape == (NUM_FRAMES, HEIGHT, WIDTH, 3)
    assert not np.array_equal(full[3], full[4])
    assert np.array_equal(_decode(clip_path, 3, 2), full[3:5])


def test_frame_window_past_the_clip_is_rejected(clip_path):
    with pytest.raises(ValueError, match="rgb24 frames"):
        _decode(clip_path, 0, NUM_FRAMES + 1)


def _target_stage(monkeypatch, encoded_frames: list, audio_calls: list):
    def encode_video(video_vae, frames, arch_config):
        encoded_frames.append(frames)
        return torch.zeros(4, 96), 1, 2, 2

    def encode_audio(audio_vae, path, arch_config, **kwargs):
        audio_calls.append((path, kwargs))
        return {"rows": torch.zeros(4, 32), "ref_audio_t": 2, "duration_seconds": 0.1}

    monkeypatch.setattr(
        sft_encoding, "minimax_h3_encode_reference_video_rows", encode_video
    )
    monkeypatch.setattr(
        sft_encoding, "minimax_h3_encode_reference_audio_rows", encode_audio
    )
    return sft_encoding.MiniMaxH3SftTargetEncodingStage(None, None, None, None)


def _clip_request(path: str, **overrides) -> dict:
    request = {"path": path, "start_frame": 0, "num_frames": NUM_FRAMES}
    return request | {"frame_stride": 1, "width": WIDTH, "height": HEIGHT} | overrides


def test_target_stage_strides_frames_and_skips_a_silent_clips_audio(
    monkeypatch, clip_path
):
    """A stride keeps every n-th decoded frame, and a request without "audio"
    must not reach the audio VAE: a silent file has no stream to decode."""
    encoded_frames, audio_calls = [], []
    stage = _target_stage(monkeypatch, encoded_frames, audio_calls)
    key = sft_encoding.MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY
    batch = SimpleNamespace(extra={key: _clip_request(clip_path, frame_stride=3)})
    stage.forward(batch, None)
    assert np.array_equal(encoded_frames[0], _decode(clip_path, 0, NUM_FRAMES)[::3])
    assert audio_calls == []
    target = batch.extra[sft_encoding.MINIMAX_H3_SFT_TARGET_EXTRA_KEY]
    assert "target_audio_payload" not in target
    assert (target["target_latent_t"], target["target_latent_h"]) == (1, 2)

    audio = {"material_chain": "audio", "start_time_seconds": 0.0}
    batch = SimpleNamespace(extra={key: _clip_request(clip_path, audio=audio)})
    stage.forward(batch, None)
    assert audio_calls == [(clip_path, audio)]
    target = batch.extra[sft_encoding.MINIMAX_H3_SFT_TARGET_EXTRA_KEY]
    assert target["target_audio_payload"]["ref_audio_t"] == 2
