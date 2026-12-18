# SPDX-License-Identifier: Apache-2.0
"""What the H3 SFT target stage hands its VAEs, and which clips it refuses."""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    presentation,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY,
    MINIMAX_H3_SFT_TARGET_EXTRA_KEY,
    MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    sft_encoding,
)

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="decodes a clip with ffmpeg"
)

NUM_FRAMES, WIDTH, HEIGHT = 8, 64, 32


def _encode_clip(path: str, *, size: str, filters: str = "", output: tuple = ()) -> str:
    source = f"testsrc2=size={size}:rate=24,format=yuv420p{filters}"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source]
    command += ["-frames:v", str(NUM_FRAMES), "-c:v", "libx264", *output, path]
    subprocess.run(command, check=True)
    return path


@pytest.fixture(scope="module")
def clip_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("sft")


@pytest.fixture(scope="module")
def variable_rate_clip(clip_dir) -> str:
    # three frame slots are empty after frame 2, which a constant-rate
    # conversion fills with copies of it
    return _encode_clip(
        str(clip_dir / "variable_rate.mp4"),
        size=f"{WIDTH}x{HEIGHT}",
        filters=",setpts='(N+3*gte(N\\,3))/24/TB'",
        output=("-fps_mode", "vfr"),
    )


def _decode(path: str, num_frames: int) -> np.ndarray:
    return sft_encoding._decode_leading_frames(
        path, num_frames=num_frames, width=WIDTH, height=HEIGHT
    )


def _stored_frames(path: str) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def test_leading_frames_are_the_stored_frames_of_a_variable_rate_clip(
    variable_rate_clip,
):
    """Each stored frame comes back once, in order: resampling to a constant
    rate would duplicate or drop frames of this clip."""
    stored = _stored_frames(variable_rate_clip)
    assert len(stored) == NUM_FRAMES
    assert np.array_equal(_decode(variable_rate_clip, NUM_FRAMES), stored)
    assert np.array_equal(_decode(variable_rate_clip, 5), stored[:5])


def test_more_frames_than_the_clip_holds_is_rejected(variable_rate_clip):
    with pytest.raises(ValueError, match="rgb24 frames"):
        _decode(variable_rate_clip, NUM_FRAMES + 1)


@pytest.mark.parametrize(
    "name,size,filters,output,message",
    [
        # same pixel count as the request, so the decoded byte count matches
        ("portrait", f"{HEIGHT}x{WIDTH}", "", (), "not the requested"),
        ("anamorphic", f"{WIDTH}x{HEIGHT}", ",setsar=2", (), "non-square pixels"),
    ],
)
def test_clip_that_would_reshape_into_wrong_pixels_is_rejected(
    clip_dir, name, size, filters, output, message
):
    path = _encode_clip(
        str(clip_dir / f"{name}.mp4"), size=size, filters=filters, output=output
    )
    with pytest.raises(ValueError, match=message):
        _decode(path, NUM_FRAMES)


def test_rotated_clip_is_rejected(clip_dir, variable_rate_clip):
    path = str(clip_dir / "rotated.mp4")
    command = ["ffmpeg", "-v", "error", "-display_rotation", "90"]
    command += ["-i", variable_rate_clip, "-c", "copy", path]
    subprocess.run(command, check=True)
    with pytest.raises(ValueError, match="display rotation"):
        _decode(path, NUM_FRAMES)


class _ResidentUse:
    def __init__(self, module):
        self.module = module

    def __enter__(self):
        return self.module

    def __exit__(self, *exc):
        return False


def test_target_stage_encodes_audio_only_for_a_clip_with_a_soundtrack(
    monkeypatch, variable_rate_clip
):
    """A request without "audio" must not reach the audio VAE: a silent file
    has no stream to decode."""
    audio_calls = []
    encoded_frames = []
    rows = torch.zeros(6, 96)

    def encode_audio(audio_vae, path, arch_config, **kwargs):
        audio_calls.append((path, kwargs))
        return {"rows": torch.zeros(4, 32), "ref_audio_t": 2, "duration_seconds": 0.1}

    def encode_video(video_vae, frames, arch_config):
        encoded_frames.append(frames)
        return rows, 3, 2, 4

    monkeypatch.setattr(
        sft_encoding, "minimax_h3_encode_reference_video_rows", encode_video
    )
    monkeypatch.setattr(
        sft_encoding, "minimax_h3_encode_reference_audio_rows", encode_audio
    )
    stage = sft_encoding.MiniMaxH3SftTargetEncodingStage(None, None, None, None)
    monkeypatch.setattr(
        stage,
        "use_declared_component",
        lambda component_name, module: _ResidentUse(module),
    )
    clip = {"path": variable_rate_clip, "num_frames": NUM_FRAMES}
    clip |= {"width": WIDTH, "height": HEIGHT}

    batch = SimpleNamespace(extra={MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY: clip})
    stage.forward(batch, None)
    assert audio_calls == []
    # the VAE gets the clip's own frames, and its rows and grid come back by name
    assert np.array_equal(encoded_frames[0], _decode(variable_rate_clip, NUM_FRAMES))
    target = batch.extra[MINIMAX_H3_SFT_TARGET_EXTRA_KEY]
    assert target.keys() == {
        "target_visual_rows",
        "target_latent_t",
        "target_latent_h",
        "target_latent_w",
    }
    assert target["target_visual_rows"] is rows
    grid = [target[f"target_latent_{side}"] for side in ("t", "h", "w")]
    assert grid == [3, 2, 4]

    audio = {"start_time_seconds": 0.5, "max_duration_seconds": 0.25}
    audio |= {"source_sample_rate": 48000}
    batch = SimpleNamespace(
        extra={MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY: clip | {"audio": audio}}
    )
    stage.forward(batch, None)
    assert audio_calls == [(variable_rate_clip, audio | {"material_chain": "audio"})]
    target = batch.extra[MINIMAX_H3_SFT_TARGET_EXTRA_KEY]
    assert target["target_audio_payload"]["ref_audio_t"] == 2


class _TextEncoder(torch.nn.Module):
    def encode_ids(self, ids, **kwargs):
        # each row carries its token id, so the payload shows what was encoded
        return ids[:, None].expand(-1, 5120).to(torch.bfloat16)


def test_text_stage_encodes_the_prompt_alone_as_a_t2va_request_does(monkeypatch):
    """The text pool serves every sample the same way: whatever else the request
    carries, it gets the serving stage's text-only payload for its prompt."""
    prompts = []

    def text_only_ids(tokenizer, prompt):
        prompts.append(prompt)
        return torch.tensor([11, 12, 13])

    monkeypatch.setattr(presentation, "minimax_h3_text_only_ids", text_only_ids)
    stage = sft_encoding.MiniMaxH3SftTextEncodingStage(
        _TextEncoder(), object(), object()
    )
    monkeypatch.setattr(stage, "_begin_text_encoder_use", lambda encoder_index: None)
    clip = {"path": "clip.mp4", "num_frames": NUM_FRAMES}
    batch = SimpleNamespace(
        prompt="a dog barks", extra={MINIMAX_H3_SFT_TARGET_CLIP_EXTRA_KEY: clip}
    )

    stage.forward(batch, SimpleNamespace(pipeline_config=None))

    assert prompts == ["a dog barks"]
    positive = batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY]["positive"]
    assert positive["text_len"] == 3
    assert positive["hidden_states"][:, 0].tolist() == [11.0, 12.0, 13.0]
    assert positive["text_token_tags"].tolist() == [1, 1, 1]
    assert batch.prompt_embeds[0] is positive["hidden_states"]
