"""Record SGLang's Python CPU path for Muse Spark video and audio as
`tests/fixtures/mm_parity/<model>.json`.

The reference is `MuseSpark1xOmniMultimodalProcessor` on the chat path, with
the preprocess cache off: torchcodec on the CPU decodes the frames and the WAV
and FLAC audio, and FFmpeg mixes a stereo WAV to mono. Run it where torchcodec finds
FFmpeg 6.1 (Ubuntu 24.04's, as the SGLang image ships). The frame pick runs
`torch.linspace` on the CPU, so the fixture records torch's CPU dispatch. The
checkpoint's tokenizer must name `<|soft_audio_start|>` and `<|soft_audio_end|>`.
Rust resolves the spec from the checkpoint directory, so this also writes the
checkpoint files `spec_from_model_dir` reads, cut to the entries it reads, to
`tests/fixtures/mm_parity/<model>/`. It also records an image as
`tests/fixtures/mm_parity/muse-spark.json`, for the image-only spec Rust
resolves from `tests/fixtures/mm_parity/muse-spark/`:

    python tests/scripts/generate_mm_muse_spark_parity.py \
        amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 --revision <sha>

Writes the clips and audio files it needs into `tests/fixtures/mm_parity/videos/`
and `tests/fixtures/mm_parity/audios/`.
"""

import argparse
import asyncio
import io
import json
import platform
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
import soundfile
import torch
import torchcodec
from generate_mm_parity import FIXTURES, PROCESSOR_FILES, corpus_bytes, dump, sha256
from generate_mm_video_parity import CORPUS as VIDEO_CORPUS
from generate_mm_video_parity import VIDEOS, VP9, encode
from huggingface_hub import HfApi, snapshot_download

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.managers.multimodal_processor import import_processors  # noqa: E402
from sglang.srt.multimodal.processors.muse_spark_omni import (  # noqa: E402
    MuseSpark1xOmniMultimodalProcessor,
    _encode,
    _video_frames,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustMmModelDirSpec,
    RustMmProcessor,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.utils.video_decoder import VideoDecoderWrapper  # noqa: E402

AUDIOS = FIXTURES / "audios"
# The template prints today's date unless the caller passes one.
CURRENT_DATE = "2026-12-15"
# The tokens `spec_from_model_dir` reads from tokenizer.json.
MARKERS = (
    "<|patch|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|video|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
    "<|audio|>",
    "<|soft_audio_start|>",
    "<|soft_audio_end|>",
)
# A user turn with one image, rendered without the system turn.
IMAGE_PROMPT = (
    "<|start|>user<|message|><|patch|>Describe this.<|eot|>"
    "<|start|>assistant<|message|>"
)
# The `video_processor` keys `_load_video_processor_config` reads.
VIDEO_KEYS = ("num_frames", "max_video_frame_tokens", "frame_timestamp_format", "fps")

# More cells than `max_video_frame_tokens`, so the checkpoint's bound sets the grid.
CLIPS = {
    "vp9_640x360_4f.webm": lambda: encode("libvpx-vp9", "webm", 360, 640, 4, 2, VP9),
}


def wav(rate, channels, frames, sample_format=1):
    """A WAV of PCM16 (format 1) or float32 (format 3) samples:
    channel c, frame n is ((7919 n + 104729 c) % 65536) - 32768, scaled to [-1, 1)."""
    n = np.arange(frames, dtype=np.int64)[:, None]
    c = np.arange(channels, dtype=np.int64)[None, :]
    pcm = ((n * 7919 + c * 104729) % 65536 - 32768).astype("<i2")
    if sample_format == 3:
        pcm = (pcm.astype(np.float32) / np.float32(32768)).astype("<f4")
    width = pcm.itemsize
    data = pcm.tobytes()
    fmt = struct.pack(
        "<HHIIHH",
        sample_format,
        channels,
        rate,
        rate * channels * width,
        channels * width,
        8 * width,
    )
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def flac(rate, channels, frames):
    """The PCM16 `wav` samples, losslessly in FLAC."""
    pcm, _ = soundfile.read(io.BytesIO(wav(rate, channels, frames)), dtype="int16")
    out = io.BytesIO()
    soundfile.write(out, pcm, rate, format="FLAC", subtype="PCM_16")
    return out.getvalue()


AUDIO_CORPUS = {
    "mono_24k_4801.wav": lambda: wav(24_000, 1, 4801),
    "stereo_24k_4801.wav": lambda: wav(24_000, 2, 4801),
    "mono_16k_3200.wav": lambda: wav(16_000, 1, 3200),
    "three_24k_960.wav": lambda: wav(24_000, 3, 960),
    "float_24k_960.wav": lambda: wav(24_000, 1, 960, sample_format=3),
    "mono_24k_4801.flac": lambda: flac(24_000, 1, 4801),
}

# Inputs Python serves and Rust refuses, as the server does.
KNOWN_GAPS = {
    "mono_16k_3200.wav": (
        "Python resamples to 24 kHz with FFmpeg; Rust's resampler differs numerically"
    ),
    "three_24k_960.wav": "FFmpeg mixes 3 channels by their layout; Rust takes mono or stereo",
}


def media_bytes(directory, corpus, name):
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(corpus[name]())
    return path.read_bytes()


def video_bytes(name):
    return media_bytes(VIDEOS, {**VIDEO_CORPUS, **CLIPS}, name)


def audio_bytes(name):
    return media_bytes(AUDIOS, AUDIO_CORPUS, name)


def cases():
    """(name, placeholders in prompt order, images, videos, audios) per case."""
    for clip in (
        "vp9_64x48_30f.webm",
        "vp8_64x48_30f.webm",
        "vp9_odd_66x50_20f.webm",
        "vp9_bt709_full_64x48_20f.webm",
        "vp9_64x48_300f.webm",
        "vp9_64x48_1f.webm",
        "vp9_640x360_4f.webm",
    ):
        yield clip, ["video"], [], [clip], []
    for audio in AUDIO_CORPUS:
        yield audio, ["audio"], [], [], [audio]
    yield (
        "video, audio and image",
        ["video", "audio", "image"],
        ["rgb_96x80.png"],
        ["vp9_64x48_30f.webm"],
        ["stereo_24k_4801.wav"],
    )
    yield (
        "two videos",
        ["video", "video"],
        [],
        ["vp9_64x48_30f.webm", "vp8_64x48_30f.webm"],
        [],
    )
    yield (
        "two audios",
        ["audio", "audio"],
        [],
        [],
        ["mono_24k_4801.wav", "stereo_24k_4801.wav"],
    )


class PythonPath:
    """SGLang's Muse Spark processor on the CPU, with the preprocess cache off."""

    def __init__(self, model_dir, revision):
        server_args = ServerArgs(
            model_path=str(model_dir),
            model_impl="sglang",
            device="cpu",
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
        )
        publish(server_args, role="tokenizer")
        self.hf_config = get_config(str(model_dir), trust_remote_code=False)
        processor = get_processor(str(model_dir))
        self.processor = MuseSpark1xOmniMultimodalProcessor(
            self.hf_config, server_args, processor, None, skip_mm_pool=True
        )
        assert not self.processor.mm_preprocess_cache.enabled
        assert self.processor.audio_supported, (
            "the tokenizer lacks the audio delimiters"
        )
        self.tokenizer = self.processor._tokenizer
        self.spec = self.rust_spec(model_dir, revision, processor)

    def rust_spec(self, model_dir, revision, processor):
        """What SGLang's Rust MM gate resolves, less the host's own fields."""
        import_processors("sglang.srt.multimodal.processors")
        # Skip __init__: it would load the processor again.
        host = RustMmProcessor.__new__(RustMmProcessor)
        host.model_config = SimpleNamespace(
            hf_config=self.hf_config, model_path=str(model_dir)
        )
        host._processor = processor
        host.server_args = SimpleNamespace(revision=revision)
        spec = host.resolve_spec()
        assert isinstance(spec, RustMmModelDirSpec), spec
        spec = json.loads(spec.rust_json())
        for field in ("feature_shm", "model_path", "revision"):
            del spec[field]
        return {field: value for field, value in spec.items() if value is not None}

    def close(self):
        self.processor.io_executor.shutdown()
        self.processor.cpu_executor.shutdown()
        reset_context()

    def prompt(self, placeholders):
        """A rendered chat turn and its ids, which the Rust server tokenizes."""
        content = [{"type": kind} for kind in placeholders]
        content.append({"type": "text", "text": "Describe."})
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
            current_date=CURRENT_DATE,
        )
        return text, self.tokenizer.encode(text, add_special_tokens=False)

    def run(self, text, images, videos, audios):
        # The Python chat path hands the processor text.
        output = asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images or None,
                audio_data=audios or None,
                input_text=text,
                request_obj=SimpleNamespace(
                    video_data=videos or None,
                    audio_data=audios or None,
                    input_ids=None,
                    rid="parity",
                    mm_content_hashes=None,
                ),
            )
        )
        assert output.mrope_positions is None
        features = [
            item.feature.detach().cpu().contiguous() for item in output.mm_items
        ]
        assert all(not item.model_specific_data for item in output.mm_items)
        return {
            "input_ids_sha256": sha256(np.asarray(output.input_ids, dtype="<i4")),
            "num_input_ids": len(output.input_ids),
            "offsets": [
                [list(span) for span in item.offsets] for item in output.mm_items
            ],
            "feature_dtypes": [
                str(feature.dtype).removeprefix("torch.") for feature in features
            ],
            "feature_shapes": [list(feature.shape) for feature in features],
            "feature_sha256": [sha256(feature.numpy()) for feature in features],
            "model_kwargs": [{} for _ in features],
        }

    def video_stages(self, data):
        """The frames `_video_frames` picks from one clip and their decoded pixels."""
        decoder = RecordingDecoder(data)
        frames, _ = _video_frames(decoder, self.processor.preprocess_config)
        picked = decoder.indices + decoder.indices[-1:] * (
            len(frames) - len(decoder.indices)
        )
        decoded = np.stack([frame.permute(1, 2, 0).numpy() for frame in frames])
        return {
            "total_frames": len(decoder),
            "fps": decoder.avg_fps,
            "indices": picked,
            "decoded_shape": list(decoded.shape),
            "decoded_sha256": sha256(decoded),
        }

    def timestamp_ids(self, stages):
        """The ids of every timestamp the expansions need, from the real tokenizer:
        Rust's test encodes them through a map, as the server does through its tokenizer."""
        config = self.processor.preprocess_config
        texts = {}
        for stage in stages:
            fps = stage["fps"] if stage["fps"] > 0 else 1.0
            for index in stage["indices"][:: config.patch_temporal]:
                text = config.format_timestamp(index / fps)
                texts[text] = _encode(self.tokenizer, text)
        return texts


class RecordingDecoder(VideoDecoderWrapper):
    """The CPU decoder Python loads a clip into, keeping the indices read from it."""

    def __init__(self, data):
        super().__init__(data, device="cpu")
        self.indices = []

    def __getitem__(self, index):
        self.indices.append(index)
        return super().__getitem__(index)


def write_checkpoint(model_dir, out):
    """The files `spec_from_model_dir` reads, cut to the entries it reads."""
    config = json.loads((model_dir / "config.json").read_text())
    video = json.loads((model_dir / "processor_config.json").read_text())[
        "video_processor"
    ]
    added_tokens = json.loads((model_dir / "tokenizer.json").read_text())[
        "added_tokens"
    ]
    keys = ("model_type", "image_token_id", "video_token_id", "audio_token_id")
    vision_keys = ("patch_size", "merge_size", "patch_temporal")
    files = {
        "config.json": {
            **{key: config[key] for key in keys},
            "vision_config": {key: config["vision_config"][key] for key in vision_keys},
            "audio_config": {"patch_sizes": config["audio_config"]["patch_sizes"]},
        },
        "processor_config.json": {
            "video_processor": {key: video[key] for key in VIDEO_KEYS if key in video}
        },
        "tokenizer.json": {
            "added_tokens": [
                {key: token[key] for key in ("id", "content", "special")}
                for token in added_tokens
                if token["content"] in MARKERS
            ]
        },
    }
    out.mkdir(exist_ok=True)
    for name, document in files.items():
        (out / name).write_text(json.dumps(document, indent=2) + "\n")


def record(path, text, images, videos, audios):
    try:
        stages = [path.video_stages(data) for data in videos]
        expected = path.run(text, images, videos, audios)
    except Exception as error:  # noqa: BLE001 -- the rejection is the recorded result
        return {"error": f"{type(error).__name__}: {error}"}
    recorded = {"expected": expected}
    if stages:
        recorded = {
            "video_stages": stages,
            "timestamp_ids": path.timestamp_ids(stages),
            **recorded,
        }
    return recorded


def record_image_only(*, path, model, revision):
    """One image on the image-only spec Rust resolves from `muse-spark/`."""
    image = "rgb_333x251.jpg"
    fixture = {
        "model": model,
        "revision": revision,
        "pillow": PIL.__version__,
        "model_dir": "muse-spark",
        "cases": [
            {
                "name": image,
                "images": [image],
                "spec": path.spec,
                "input_ids": path.tokenizer.encode(
                    IMAGE_PROMPT, add_special_tokens=False
                ),
                "expected": path.run(IMAGE_PROMPT, [corpus_bytes(image)], [], []),
            }
        ],
    }
    out = FIXTURES / "muse-spark.json"
    out.write_text(dump(fixture))
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    model_dir = Path(
        snapshot_download(args.model, revision=revision, allow_patterns=PROCESSOR_FILES)
    )
    name = args.model.split("/")[-1].lower()
    write_checkpoint(model_dir, FIXTURES / name)

    fixture = {
        "model": args.model,
        "revision": revision,
        "pillow": PIL.__version__,
        "reference": {
            "torch": torch.__version__,
            "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "torchcodec": torchcodec.__version__,
            "ffmpeg": torchcodec._core.get_ffmpeg_library_versions()["ffmpeg_version"],
            "machine": platform.machine(),
        },
        # The checkpoint files Rust resolves each case's spec from.
        "model_dir": name,
        "cases": [],
    }
    path = PythonPath(model_dir, revision)
    for case_name, placeholders, images, videos, audios in cases():
        text, input_ids = path.prompt(placeholders)
        case = {
            "name": case_name,
            "images": images,
            "videos": videos,
            "audios": audios,
            "spec": path.spec,
            "input_ids": input_ids,
            **record(
                path,
                text,
                [corpus_bytes(image) for image in images],
                [video_bytes(video) for video in videos],
                [audio_bytes(audio) for audio in audios],
            ),
        }
        gaps = [KNOWN_GAPS[audio] for audio in audios if audio in KNOWN_GAPS]
        if gaps:
            case["known_gap"] = "; ".join(gaps)
        fixture["cases"].append(case)
        print(case_name, "error" if "error" in case else "ok")
    record_image_only(path=path, model=args.model, revision=revision)
    path.close()

    out = FIXTURES / f"{name}.json"
    out.write_text(dump(fixture))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
