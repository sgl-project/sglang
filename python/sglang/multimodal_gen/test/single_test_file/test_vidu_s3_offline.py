# SPDX-License-Identifier: Apache-2.0
"""Four-GPU offline smoke; ASSETS and MODEL_PATH may point to local snapshots."""

import json
import os
import subprocess
import sys
from itertools import chain
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import (
    resolve_ffmpeg_exe,
)
from sglang.utils import is_in_ci


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    if torch.cuda.device_count() < 4:
        if is_in_ci():
            pytest.fail("Vidu S3 CI requires four CUDA GPUs")
        pytest.skip("requires four CUDA GPUs")
    if os.environ.get("ASSETS"):
        return Path(os.environ["ASSETS"])

    # The CI runner needs no external media checkout. Both inputs cover 2 seconds.
    path = tmp_path_factory.mktemp("vidu-media")
    subprocess.run(
        [
            resolve_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x192:rate=24:duration=2",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.2*sin(2*PI*(220*t+110*t*t))|0.2*sin(2*PI*(660*t-80*t*t)):s=48000:d=2",
            "-map",
            "0:v",
            str(path / "editing_example_source.mp4"),
            "-map",
            "0:v",
            "-frames:v",
            "1",
            str(path / "editing_example_ref_img.png"),
            "-map",
            "0:v",
            "-vf",
            "scale=90:160",
            "-frames:v",
            "1",
            str(path / "avatar_example_image.png"),
            "-map",
            "1:a",
            str(path / "avatar_example_audio.wav"),
        ],
        check=True,
    )
    (path / "editing_example_prompt.txt").write_text(
        "Change the colors of the moving shapes."
    )
    (path / "avatar_example_prompt.json").write_text(
        '[[0, 2, "The subject speaks and moves."]]'
    )
    return path


def read_audio_prefix(path, samples):
    """Decode only the prefix used by the request, including the resampler tail."""
    blocks = []
    count = 0
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
        for frame in chain(container.decode(audio=0), [None]):
            for block in resampler.resample(frame):
                blocks.append(block.to_ndarray())
                count += block.samples
            if count >= samples:
                break
    assert count >= samples, (
        f"{path} contains {count} decoded samples, expected {samples}"
    )
    return np.concatenate(blocks, axis=1)[:, :samples]


def assert_avatar_audio(output, drive, frames):
    # The first frame is the portrait, with one frame of leading silence.
    samples_per_frame = 48000 // 24
    expected = read_audio_prefix(drive, (frames - 1) * samples_per_frame)
    expected = np.pad(expected, ((0, 0), (samples_per_frame, 0)))
    actual = read_audio_prefix(output, expected.shape[1])
    for source, decoded in zip(expected, actual, strict=True):
        assert decoded.std() > 0, "silent Avatar soundtrack"
        assert np.corrcoef(source, decoded)[0, 1] > 0.95, (
            "Avatar soundtrack differs from driving audio"
        )


@pytest.mark.parametrize(
    "variant", ["editing-mini", "editing-pro", "avatar-mini", "avatar-pro"]
)
def test_offline_video(tmp_path, variant, assets):
    avatar = variant.startswith("avatar-")
    frames = 49 if avatar else 48
    prompt = assets / (
        "avatar_example_prompt.json" if avatar else "editing_example_prompt.txt"
    )
    inputs = (
        [
            "--image-path",
            assets / "avatar_example_image.png",
            "--audio-path",
            assets / "avatar_example_audio.wav",
            "--reference-timeline",
            json.dumps(
                [
                    {"start": 0, "images": [str(assets / "avatar_example_image.png")]},
                    {"start": 1, "images": []},
                ]
            ),
        ]
        if avatar
        else [
            "--video-path",
            assets / "editing_example_source.mp4",
            "--image-path",
            assets / "editing_example_ref_img.png",
        ]
    )
    output = tmp_path / f"{variant}.mp4"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sglang.cli.main",
            "generate",
            "--model-path",
            os.environ.get("MODEL_PATH", "GensPI/Vidu-S3"),
            "--revision",
            "21b5036cd7c5d8834fab0d92f737c15ac1de0ccd",
            "--model-variant",
            variant,
            "--num-gpus",
            "4",
            "--dit-cpu-offload",
            "true",
            "--attention-backend",
            "torch_sdpa",
            "--prompt",
            prompt.read_text(),
            *inputs,
            "--seed",
            "42",
            "--num-frames",
            str(frames),
            "--output-file-path",
            output,
        ],
        check=True,
    )
    with av.open(str(output)) as container:
        video = container.streams.video[0]
        assert (video.width, video.height) == ((768, 1376) if avatar else (832, 1248))
        assert video.average_rate == 24
        assert len(container.streams.audio) == int(avatar)
        if avatar:
            audio = container.streams.audio[0]
            assert (audio.rate, audio.channels) == (48000, 2)
            assert float(audio.duration * audio.time_base) == pytest.approx(
                frames / 24, abs=1024 / audio.rate
            )
        first = None
        max_motion = 0.0
        count = 0
        for frame in container.decode(video):
            count += 1
            if avatar and count == 1:
                continue  # The supplied portrait is not a generated frame.
            # Exclude the watermark. A frozen picture can have high spatial contrast.
            thumbnail = (
                frame.reformat(width=64, height=64, format="gray")
                .to_ndarray()[4:-12, 4:-4]
                .astype(np.float32)
            )
            if first is None or avatar:
                assert thumbnail.std() > 1, "flat generated frame"
            if first is None:
                first = thumbnail
            else:
                max_motion = max(max_motion, np.abs(thumbnail - first).mean())
        assert count == frames
        assert max_motion > 1, "static video"
    if avatar:
        assert_avatar_audio(output, assets / "avatar_example_audio.wav", frames)
