# SPDX-License-Identifier: Apache-2.0
import io
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints import diffusion_generator
from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3 import (
    media,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.audio import (
    _read_avatar_waveform,
)
from sglang.multimodal_gen.runtime.postprocess.ffmpeg_video_encoder import (
    resolve_ffmpeg_exe,
)
from sglang.multimodal_gen.test.unit.test_multiple_task_types import (
    http_client as http_client,
)


@pytest.mark.parametrize(
    "http_client,avatar",
    [
        ((ViduS3PipelineConfig, ViduS3SamplingParams), False),
        (
            (
                partial(ViduS3PipelineConfig, task_type=ModelTaskType.S2V),
                ViduS3SamplingParams,
            ),
            True,
        ),
    ],
    indirect=["http_client"],
)
def test_cli_and_http_admit_the_same_request(
    http_client, avatar, monkeypatch, tmp_path, rotated_clip
):
    client, queued, _ = http_client
    args = video_api.get_global_server_args()
    args.prompt_file_path = None
    monkeypatch.setattr(
        SamplingParams,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: ViduS3SamplingParams()),
    )
    common = {"prompt": "hello", "seed": 42, "width": 128, "height": 128}
    if avatar:
        audio = tmp_path / "drive.wav"
        sf.write(audio, np.zeros(48000 * 2), 48000)
        common["audio_path"] = str(audio)
        portrait = str(tmp_path / "portrait.png")
        Image.new("RGB", (16, 16)).save(portrait)
        ref = tmp_path / "object.png"
        Image.new("RGB", (32, 48)).save(ref)
        timeline = tmp_path / "references.json"
        timeline.write_text(
            json.dumps(
                [{"start": 0.1, "images": [ref.name]}, {"start": 1, "images": []}]
            )
        )
        offline = {
            **common,
            "image_path": portrait,
            "reference_timeline": str(timeline),
        }
        online = {
            **common,
            "input_reference": portrait,
            "seconds": 2,
            "reference_timeline": [
                {"start": 0.1, "images": [str(ref)]},
                {"start": 1, "images": []},
            ],
        }
    else:
        refs = [str(tmp_path / name) for name in ("first.png", "second.png")]
        for ref in refs:
            Image.new("RGB", (16, 16)).save(ref)
        common["video_path"] = rotated_clip
        offline = {**common, "image_path": refs}
        online = {**common, "reference_images": refs}
    response = client.post("/v1/videos", json=online)
    assert response.status_code == 200, response.text
    http_req = queued.pop()

    class Admitted(Exception):
        pass

    def intercept(req, **kwargs):
        queued.append(req)
        raise Admitted

    generator = object.__new__(diffusion_generator.DiffGenerator)
    generator.server_args = args
    monkeypatch.setattr(diffusion_generator, "expand_request_outputs", intercept)
    with pytest.raises(Admitted):
        generator.generate(sampling_params_kwargs=offline)
    cli_req = queued.pop()
    for name in (
        "prompt",
        "seed",
        "task_type",
        "fps",
        "num_frames",
        "image_path",
        "reference_images",
        "video_path",
        "audio_path",
        "num_inference_steps",
    ):
        assert getattr(cli_req, name) == getattr(http_req, name), name
    assert (
        cli_req.extra["vidu_caption_segments"]
        == http_req.extra["vidu_caption_segments"]
    )

    if avatar:
        assert (
            cli_req.extra["avatar_reference_changes"]
            == http_req.extra["avatar_reference_changes"]
        )
        assert [paths for _, paths in http_req.extra["avatar_reference_changes"]] == [
            (str(ref),),
            (),
        ]
        # A client supplies data, not a JSON file to read from the HTTP server.
        response = client.post(
            "/v1/videos", json={**online, "reference_timeline": str(timeline)}
        )
        assert response.status_code == 400

    invalid = (
        {"num_frames": 73}
        if avatar
        else {"prompt": json.dumps([[0, 1, "one"], [1, 2, "two"]])}
    )
    reason = "shorter" if avatar else "static prompt"
    response = client.post("/v1/videos", json={**online, **invalid})
    assert response.status_code == 400
    assert reason in response.json()["detail"]
    with pytest.raises(ValueError, match=reason):
        generator.generate(sampling_params_kwargs={**offline, **invalid})
    if not avatar:
        response = client.post("/v1/videos", json=common)
        assert response.status_code == 200, response.text
        assert queued.pop().reference_images == []
        with pytest.raises(Admitted):
            generator.generate(sampling_params_kwargs=common)
        assert queued.pop().reference_images == []
        # The HTTP duration and CLI frame limit both exceed this six-frame clip.
        response = client.post("/v1/videos", json={**online, "seconds": 1})
        assert response.status_code == 400
        assert "6 frames at 24 fps" in response.json()["detail"]
        with pytest.raises(ValueError, match="6 frames at 24 fps"):
            generator.generate(sampling_params_kwargs={**offline, "num_frames": 24})
    corrupt = tmp_path / "truncated.jpg"
    Image.new("RGB", (128, 128)).save(corrupt)
    corrupt.write_bytes(corrupt.read_bytes()[:-64])
    if avatar:
        missing = str(tmp_path / "missing.png")
        bad_media = [
            ({"image_path": missing}, {"input_reference": missing}, "Avatar portrait"),
            (
                {"image_path": str(corrupt)},
                {"input_reference": str(corrupt)},
                "Avatar portrait",
            ),
        ]
    else:
        missing = str(tmp_path / "missing.mp4")
        invalid_video = tmp_path / "invalid.mp4"
        invalid_video.write_text("not a video")
        bad_refs = [refs[0], str(corrupt)]
        bad_media = [
            ({"video_path": missing}, {"video_path": missing}, "Editing source video"),
            (
                {"video_path": str(invalid_video)},
                {"video_path": str(invalid_video)},
                "Editing source video",
            ),
            (
                {"image_path": bad_refs},
                {"reference_images": bad_refs},
                "Editing reference image 2",
            ),
        ]
    for cli_fields, http_fields, reason in bad_media:
        response = client.post("/v1/videos", json={**online, **http_fields})
        assert response.status_code == 400
        assert reason in response.json()["detail"]
        with pytest.raises(ValueError, match=reason):
            generator.generate(sampling_params_kwargs={**offline, **cli_fields})
    assert not queued


@pytest.mark.parametrize(
    "http_client",
    [
        (
            partial(ViduS3PipelineConfig, task_type=ModelTaskType.S2V),
            ViduS3SamplingParams,
        )
    ],
    indirect=True,
)
def test_avatar_multipart_saves_portrait_and_soundtrack(
    http_client, monkeypatch, tmp_path
):
    client, queued, _ = http_client
    video_api.get_global_server_args().input_save_path = str(tmp_path)
    monkeypatch.setattr(
        SamplingParams,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: ViduS3SamplingParams()),
    )
    portrait = io.BytesIO()
    Image.new("RGB", (16, 16)).save(portrait, format="PNG")
    audio = io.BytesIO()
    sf.write(audio, np.zeros(2 * 16000), 16000, format="WAV", subtype="FLOAT")
    files = {
        "input_reference": ("input.bin", portrait.getvalue(), "image/png"),
        "audio_reference": ("input.bin", audio.getvalue(), "audio/wav"),
    }
    data = {"prompt": "speak", "size": "128x128"}
    response = client.post("/v1/videos", data=data, files=files)
    assert response.status_code == 200, response.text
    req = queued.pop()
    assert Path(req.image_path).read_bytes() == portrait.getvalue()
    assert req.num_frames == 49
    assert Path(req.audio_path).read_bytes() == audio.getvalue()
    for duration in (
        {"seconds": "1"},
        {"extra_body": json.dumps({"seconds": 1})},
        {"seconds": "4", "num_frames": "25"},
    ):
        response = client.post("/v1/videos", data={**data, **duration}, files=files)
        assert response.status_code == 200, response.text
        assert queued.pop().num_frames == 25
    response = client.post(
        "/v1/videos", data={**data, "audio_path": req.audio_path}, files=files
    )
    assert response.status_code == 400
    assert "only one of audio_reference and audio_path" in response.json()["detail"]
    assert not queued


@pytest.mark.parametrize(
    "http_client", [(ViduS3PipelineConfig, ViduS3SamplingParams)], indirect=True
)
def test_editing_multipart_preserves_reference_order(
    http_client, monkeypatch, tmp_path, rotated_clip
):
    client, queued, _ = http_client
    video_api.get_global_server_args().input_save_path = str(tmp_path)
    monkeypatch.setattr(
        SamplingParams,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: ViduS3SamplingParams()),
    )
    refs = []
    for color in ("red", "blue"):
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(buf, format="PNG")
        refs.append(buf.getvalue())
    files = [
        ("reference_image_files", ("image.png", data, "image/png")) for data in refs
    ]
    data = {
        "prompt": "edit",
        "size": "128x128",
        "video_path": rotated_clip,
    }
    response = client.post("/v1/videos", data=data, files=files)
    assert response.status_code == 200, response.text
    req = queued.pop()
    assert [Path(path).read_bytes() for path in req.reference_images] == refs
    assert "num_frames" not in req.extra["explicit_fields"]
    response = client.post("/v1/videos", data={**data, "seconds": "4"}, files=files)
    assert response.status_code == 400
    assert "6 frames at 24 fps" in response.json()["detail"]
    response = client.post(
        "/v1/videos",
        data=data,
        files=[*files, ("input_reference", ("extra.png", refs[0], "image/png"))],
    )
    assert response.status_code == 400
    assert "only image references" in response.json()["detail"]
    assert not queued


@pytest.mark.parametrize(
    "rate,channels,extra",
    [
        (48000, 2, 317),
        (44100, 1, 0),
        (8000, 3, 0),
        (96000, 2, 0),
        (22050, 2, 11),
        (44100, 2, 1),
        (47999, 2, 1),
    ],
)
def test_avatar_audio_prefix_matches_full_interpolation(
    tmp_path, rate, channels, extra, monkeypatch
):
    frames = 3 * rate + extra
    rng = np.random.default_rng(42)
    samples = rng.uniform(-1, 1, (frames, channels)).astype(np.float32)
    path = tmp_path / "source.wav"
    sf.write(path, samples, rate, subtype="FLOAT")
    expected = torch.from_numpy(samples.T.copy())[None]
    if rate != 48000:
        expected = F.interpolate(
            expected,
            size=round(frames * 48000 / rate),
            mode="linear",
            align_corners=False,
        )
    expected = expected[:, :2].expand(-1, 2, -1)
    read_frames = []
    read = sf.SoundFile.read

    def counted(file, *args, **kwargs):
        result = read(file, *args, **kwargs)
        read_frames.append(len(result))
        return result

    monkeypatch.setattr(sf.SoundFile, "read", counted)
    for length in (24000, 48000, expected.shape[-1]):
        assert torch.equal(_read_avatar_waveform(path, length), expected[..., :length])
    if rate != 47999:
        assert read_frames[0] < frames // 2
    with pytest.raises(ValueError, match="shorter"):
        _read_avatar_waveform(path, expected.shape[-1] + 1)


@pytest.mark.parametrize(
    ("rate", "frames", "video_frames", "accepted"),
    [
        (48000, 47999, 25, False),
        (96000, 95998, 25, False),
        (96000, 95999, 25, True),
        (96000, 143999, 37, True),
        (192000, 191997, 25, False),
        (192000, 191998, 25, True),
    ],
)
def test_avatar_admission_uses_resampled_audio_length(
    tmp_path, rate, frames, video_frames, accepted
):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.audio import (
        _read_avatar_waveform,
    )

    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(portrait)
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(frames), rate)
    sampling = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V,
        image_path=str(portrait),
        audio_path=str(audio),
        num_frames=video_frames,
    )
    request = SimpleNamespace(extra={}, prompt="A person looks ahead.")
    required = (video_frames - 1) * 2000
    if accepted:
        sampling.prepare_video_request_for_queue(request)
        assert _read_avatar_waveform(audio, required).shape == (1, 2, required)
    else:
        with pytest.raises(ValueError, match="shorter"):
            sampling.prepare_video_request_for_queue(request)
        with pytest.raises(ValueError, match="shorter"):
            _read_avatar_waveform(audio, required)


@pytest.mark.parametrize("start", [0.5000005, 0.4999995])
def test_avatar_queued_canvas_and_timeline(tmp_path, start):
    """The backbone switches prompts at 0.5 s using exact half-open intervals."""
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(portrait)
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(8000), 8000)
    sampling = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V,
        image_path=str(portrait),
        audio_path=str(audio),
        num_frames=25,
    )
    request = SimpleNamespace(
        extra={}, prompt=json.dumps([[0.0000005, 0.5, "one"], [start, 1, "two"]])
    )
    sampling.prepare_video_request_for_queue(request)
    assert (sampling.width, sampling.height) == (1024, 1024)
    intervals = request.extra["vidu_caption_segments"]
    assert [(s.start, s.end, s.prompt) for s in intervals] == [
        (0, 0.5, "one"),
        (0.5, 1, "two"),
    ]
    request.prompt = json.dumps([[0, 0.5, "one"], [0.501, 1, "two"]])
    with pytest.raises(ValueError, match="without gaps"):
        sampling.prepare_video_request_for_queue(request)


@pytest.mark.parametrize(
    ("end", "start", "accepted"),
    [
        (0.125, 0.375, True),  # Both edges fall between sampled times.
        (0.25, 0.5, True),  # The next prompt owns the sample at its start.
        (0.5, 0.75, False),  # The previous prompt excludes its end.
        (0.25, 1.25, False),  # The gap spans two samples.
        (1.75, 2.5, True),  # The last sampled time of a 2 s clip is 1.5 s.
        (1.5, 2.5, False),
    ],
)
def test_avatar_prompt_gap_at_sample_time(end, start, accepted):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.timeline import (
        parse_prompt_timeline,
    )

    prompt = [[0, end, "A"], [start, 3, "B"]]
    if accepted:
        segments = parse_prompt_timeline(prompt, duration=2)
        assert segments[0].end == end
        assert [s.start for s in segments] == ([0, start] if start < 2 else [0])
    else:
        with pytest.raises(ValueError, match="without gaps"):
            parse_prompt_timeline(prompt, duration=2)


@pytest.mark.parametrize(
    "seconds,explicit,frames",
    [(2.7, False, 61), (1.0, False, 25), (2.7, True, 25), (0.9, False, None)],
)
def test_avatar_length_defaults_to_driving_audio(tmp_path, seconds, explicit, frames):
    """Without an explicit length, Avatar renders the audio in half-second steps."""
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(portrait)
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(round(8000 * seconds)), 8000)
    sampling = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V,
        image_path=str(portrait),
        audio_path=str(audio),
        num_frames=25,
    )
    request = SimpleNamespace(
        extra={"explicit_fields": ["num_frames"]} if explicit else {}, prompt="talk"
    )
    if frames is None:
        with pytest.raises(ValueError, match="shorter than one second"):
            sampling.prepare_video_request_for_queue(request)
        return
    sampling.prepare_video_request_for_queue(request)
    assert sampling.num_frames == frames


def test_editing_reference_matches_reference_preprocessing(tmp_path):
    """Transparent pixels become white and the canvas floors the 512x512 area."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3.media import (
        _editing_size,
        _reference_image,
    )

    path = tmp_path / "subject.png"
    Image.new("RGBA", (300, 200), (255, 0, 0, 0)).save(path)
    pixels = _reference_image(path)
    width, height = _editing_size(300, 200)
    assert (width, height) == (624, 416)
    assert pixels.shape == (1, 3, 1, height, width)
    assert torch.equal(pixels, torch.ones_like(pixels))


@pytest.fixture(scope="module")
def rotated_clip(tmp_path_factory):
    # Three 12-fps frames become six at the model's 24 fps.
    tmp_path = tmp_path_factory.mktemp("vidu-clips")
    source = tmp_path / "landscape.mp4"
    rotated = tmp_path / "portrait.mp4"
    ffmpeg = [resolve_ffmpeg_exe(), "-v", "error"]
    subprocess.run(
        [
            *ffmpeg,
            "-f",
            "lavfi",
            "-i",
            "color=s=64x32:r=12",
            "-frames:v",
            "3",
            str(source),
        ],
        check=True,
    )
    subprocess.run(
        [
            *ffmpeg,
            "-i",
            str(source),
            "-c",
            "copy",
            "-metadata:s:v:0",
            "rotate=90",
            str(rotated),
        ],
        check=True,
    )
    return str(rotated)


@pytest.mark.parametrize("limit", [None, 3, 6, 9])
@pytest.mark.parametrize("reference", [False, True])
def test_editing_rotated_clip_admission(rotated_clip, limit, reference):
    """Editing follows display rotation and counts available frames after resampling."""
    params = ViduS3SamplingParams(task_type=ModelTaskType.V2V, video_path=rotated_clip)
    params._reference_preprocessing = reference
    decode = media._reference_video if reference else media._video
    req = SimpleNamespace(prompt="edit", extra={})
    if limit is not None:
        params.num_frames = limit
        req.extra["explicit_fields"] = ["num_frames"]
    if limit == 9:
        params.width = params.height = 128
        with pytest.raises(ValueError, match="6 frames at 24 fps"):
            params.prepare_video_request_for_queue(req)
        with pytest.raises(ValueError, match="6 frames at 24 fps"):
            decode(rotated_clip, (32, 64), limit)
    else:
        params.prepare_video_request_for_queue(req)
        # Editing floors the 512x512-area canvas to multiples of 16 (352x720 low-res).
        assert (params.width, params.height) == (
            (704, 1440) if reference else (736, 1440)
        )
        pixels, frames = decode(rotated_clip, (32, 64), limit)
        assert frames == (limit or 6)
        assert pixels.shape == (1, 3, 9, 64, 32)


@pytest.mark.parametrize("frames", [1, 9, 12, 13])
def test_editing_video_rgb_bytes_and_tail(monkeypatch, frames):
    rgb = np.arange(frames * 8 * 16 * 3, dtype=np.uint8).reshape(frames, 8, 16, 3)

    def read_blocks(*args, block_bytes):
        assert block_bytes % (8 * 16 * 3) == 0
        return (rgb[start : start + 3].tobytes() for start in range(0, frames, 3))

    monkeypatch.setattr(media, "_read_video", read_blocks)
    actual, valid = media._video("clip.mp4", (16, 8), frames)
    expected = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None]
    assert actual.dtype == torch.uint8
    padded = 9 if frames <= 9 else 13
    assert valid == frames
    assert actual.shape == (1, 3, padded, 8, 16)
    assert actual.stride() == (
        expected.stride() if padded == frames else actual.contiguous().stride()
    )
    assert torch.equal(actual[:, :, :frames], expected)
    assert torch.equal(
        actual[:, :, frames:],
        expected[:, :, -1:].expand(-1, -1, padded - frames, -1, -1),
    )


@pytest.mark.parametrize("frames", [1, 9, 12, 13])
def test_editing_video_normalization_and_tail(monkeypatch, frames):
    # Same-size bilinear resampling is the identity, so the normalized source
    # comes back exactly; the reference resizes in float, not in RGB bytes.
    rgb = np.arange(frames * 8 * 16 * 3, dtype=np.uint8).reshape(frames, 8, 16, 3)

    def batches(*args, block_bytes):
        data = rgb.tobytes()
        for start in range(0, len(data), block_bytes):
            yield data[start : start + block_bytes]

    monkeypatch.setattr(media, "_read_video", batches)
    monkeypatch.setattr(
        media, "_editing_source_metadata", lambda *args, **kwargs: (16, 8, frames)
    )
    actual, valid = media._reference_video("clip.mp4", (16, 8), frames)
    assert torch.equal(
        media._reference_video("clip.mp4", (16, 8), frames, source_size=(16, 8))[0],
        actual,
    )
    expected = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
    assert actual.dtype == torch.float32
    padded = 9 if frames <= 9 else 13
    assert valid == frames
    assert actual.shape == (1, 3, padded, 8, 16)
    assert torch.equal(actual[:, :, :frames], expected)
    assert torch.equal(
        actual[:, :, frames:],
        expected[:, :, -1:].expand(-1, -1, padded - frames, -1, -1),
    )


@pytest.mark.parametrize("reference", [False, True])
def test_editing_incomplete_rgb_frame(monkeypatch, reference):
    def truncated_blocks(*args, **kwargs):
        yield bytes(16 * 8 * 3)
        yield b"x"

    monkeypatch.setattr(media, "_read_video", truncated_blocks)
    with pytest.raises(ValueError, match="Incomplete RGB frame"):
        if reference:
            media._reference_video("clip.mp4", (16, 8), None, source_size=(16, 8))
        else:
            media._video("clip.mp4", (16, 8), None)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux pipe sizing")
@pytest.mark.parametrize("decode", [media._video, media._reference_video])
def test_editing_pipe_capacity_fallback(monkeypatch, rotated_clip, decode):
    import fcntl

    original = fcntl.fcntl
    calls = []

    def limited_pipe(fd, op, *args):
        if op == fcntl.F_SETPIPE_SZ:
            calls.append(args)
            raise PermissionError("pipe capacity is capped")
        return original(fd, op, *args)

    expected, _ = decode(rotated_clip, (32, 64), None)
    monkeypatch.setattr(fcntl, "fcntl", limited_pipe)
    pixels, frames = decode(rotated_clip, (32, 64), None)
    assert len(calls) == 1
    assert frames == 6
    assert torch.equal(pixels, expected)


def test_editing_failed_decoder(tmp_path):
    source = tmp_path / "unreadable.mp4"
    source.write_bytes(b"invalid container")
    with pytest.raises(subprocess.CalledProcessError):
        media._video(source, (16, 8), None)
    with pytest.raises(ValueError, match="Cannot read Editing source video"):
        media.probe_source(source, avatar=False, frame_limit=None)


@pytest.mark.parametrize("flag", ["enable_frame_interpolation", "enable_upscaling"])
@pytest.mark.parametrize("task", [ModelTaskType.V2V, ModelTaskType.S2V])
def test_reject_postprocessing_before_inference(task, flag):
    """A request that would change the final canvas or frame rate must fail early."""
    params = ViduS3SamplingParams(
        task_type=task,
        image_path="portrait.png" if task == ModelTaskType.S2V else None,
        audio_path="audio.wav" if task == ModelTaskType.S2V else None,
        reference_images=["ref.png"] if task == ModelTaskType.V2V else [],
        video_path="source.mp4" if task == ModelTaskType.V2V else None,
        **{flag: True},
    )
    with pytest.raises(ValueError, match="--" + flag.replace("_", "-")):
        params._validate_with_pipeline_config(ViduS3PipelineConfig(task_type=task))


@pytest.mark.parametrize(
    "audio_seconds,offset,valid",
    [
        ("1.041667", "0", True),
        ("0.1", "0", False),
        ("1.3", "0", False),
        ("0.8", "0.24", False),
    ],
)
def test_avatar_mux_checks_audio_duration(tmp_path, audio_seconds, offset, valid):
    """A short or overlong stereo AAC track must not pass as a complete Avatar clip."""
    path = tmp_path / "avatar.mp4"
    subprocess.run(
        [
            resolve_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=64x64:r=24:d=1.04",
            "-itsoffset",
            offset,
            "-f",
            "lavfi",
            "-i",
            f"sine=sample_rate=48000:duration={audio_seconds}",
            "-ac",
            "2",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    params = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V, width=64, height=64, num_frames=25
    )
    req = SimpleNamespace(extra={})
    if valid:
        assert params.validate_video_final_outputs([path], req)["size"] == "64x64"
    else:
        with pytest.raises(ValueError, match="audio duration"):
            params.validate_video_final_outputs([path], req)


@pytest.mark.parametrize("save_output", [False, True])
def test_full_clip_result_uses_sampled_frame_count(rotated_clip, tmp_path, save_output):
    params = ViduS3SamplingParams(
        task_type=ModelTaskType.V2V,
        video_path=rotated_clip,
        prompt="edit",
        width=64,
        height=64,
        save_output=save_output,
    )
    req = Req(sampling_params=params)
    params.prepare_video_request_for_queue(req)
    if save_output:
        output = tmp_path / "output.mp4"
        subprocess.run(
            [
                resolve_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                rotated_clip,
                "-vf",
                "fps=24,scale=64:64",
                str(output),
            ],
            check=True,
        )
        params.validate_video_final_outputs([output], req)

    result = diffusion_generator.DiffGenerator._result_common(req, OutputBatch(), 0)
    assert result["size"] == (64, 64, 6)
