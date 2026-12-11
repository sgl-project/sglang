"""Qwen3-VL family videos on the token-space route are sampled and resized as qwen-vl-utils 0.0.14 does.

synthetic mp4 -> preprocess_qwen3_vl_video_sync -> frame indices, size == qwen-vl-utils 0.0.14 (pinned)
                                                 -> pixels == BICUBIC + antialias resize of the decoded frames
synthetic mp4 -> QwenTokenSpaceProcessStrategy.process_video
              == those frames through Qwen3VLVideoProcessor(do_resize=False)

The pinned values come from qwen-vl-utils 0.0.14 fetch_video(image_patch_size=16)
with its torchcodec reader on this video. Configs cover fps and nframes sampling,
the total_pixels and min_pixels bounds, and an explicit resized size.
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLConfig,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from sglang.srt.multimodal.qwen_vl_media_processing import (
    _GPU_VIDEO_CHUNK_BUDGET_BYTES,
    preprocess_qwen3_vl_video_sync,
    qwen3_vl_video_gpu_chunk_frames,
    qwen3_vl_video_gpu_chunks,
    qwen3_vl_video_gpu_resize_frames,
)
from sglang.srt.multimodal.token_space_mm_process.models import qwen_vl
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
)
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

# Qwen3-VL vision: 16-pixel patches, 2x2 spatial merge.
_PATCH_SIZE = 16
_MERGE_SIZE = 2
# (config, qwen-vl-utils 0.0.14 frames_indices, resized (height, width)); 72 frames at 24 fps.
_CASES = [
    ({"fps": 2.0}, [0, 14, 28, 43, 57, 71], (288, 480)),
    ({"nframes": 6}, [0, 14, 28, 43, 57, 71], (288, 480)),
    (
        {
            "fps": 4.0,
            "max_frames": 10,
            "min_pixels": 4 * 32 * 32,
            "total_pixels": 20 * 32 * 32,
        },
        [0, 8, 16, 24, 32, 39, 47, 55, 63, 71],
        (32, 64),
    ),
    ({"fps": 1.0, "min_pixels": 300 * 32 * 32}, [0, 24, 47, 71], (448, 736)),
    (
        {"nframes": 4, "resized_height": 100, "resized_width": 150},
        [0, 24, 47, 71],
        (96, 160),
    ),
]


@pytest.fixture(autouse=True)
def _decode_without_pinned_memory():
    with patch("sglang.srt.utils.video_decoder._is_cpu_engine", return_value=True):
        yield


@pytest.fixture(scope="module")
def video_path(tmp_path_factory):
    # Moving gradients at a size that is no multiple of 32 and not square.
    path = tmp_path_factory.mktemp("video") / "gradient.mp4"
    height, width, num_frames = 130, 210, 72
    rows, cols = np.mgrid[0:height, 0:width]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.height, stream.width, stream.pix_fmt = height, width, "yuv420p"
        for index in range(num_frames):
            frame = np.stack(
                [
                    (rows * 2 + index * 3) % 256,
                    (cols + index * 5) % 256,
                    (rows + cols + index * 7) % 256,
                ],
                axis=-1,
            ).astype(np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, "rgb24")))
        container.mux(stream.encode())
    return str(path)


def _reference_frames(video_path, indices, size):
    decoder = VideoDecoderWrapper(video_path)
    frames = torch.as_tensor(decoder.get_frames_at(indices)).permute(0, 3, 1, 2)
    return resize(
        frames, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True
    ).float()


@pytest.mark.parametrize("config, indices, size", _CASES, ids=str)
def test_frames_match_qwen_vl_utils(video_path, config, indices, size):
    frames, metadata = preprocess_qwen3_vl_video_sync(
        VideoDecoderWrapper(video_path),
        image_factor=_PATCH_SIZE * _MERGE_SIZE,
        video_config=config,
    )

    assert metadata["frames_indices"] == indices
    assert (metadata["fps"], metadata["total_num_frames"]) == (24, 72)
    assert torch.equal(frames, _reference_frames(video_path, indices, size))


def _hf_processor():
    tokens = ["[UNK]", "[PAD]", "<|image_pad|>", "<|video_pad|>"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(
                {token: index for index, token in enumerate(tokens)},
                unk_token="[UNK]",
            )
        ),
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=tokens[2:],
    )
    return Qwen3VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(
            patch_size=_PATCH_SIZE, merge_size=_MERGE_SIZE
        ),
        video_processor=Qwen3VLVideoProcessor(
            patch_size=_PATCH_SIZE, merge_size=_MERGE_SIZE
        ),
    )


@pytest.mark.parametrize("config, indices, size", _CASES, ids=str)
def test_processed_video_takes_the_frames_unresized(video_path, config, indices, size):
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    output = strategy.process_video(
        VideoDecoderWrapper(video_path), hf_processor, {}, **config
    )

    reference = hf_processor.video_processor(
        [_reference_frames(video_path, indices, size)],
        video_metadata=[{"fps": 24, "frames_indices": indices, "total_num_frames": 72}],
        do_sample_frames=False,
        do_resize=False,
        return_metadata=True,
    )
    for key in ("pixel_values_videos", "video_grid_thw"):
        assert torch.equal(output[key], reference[key]), key


def test_item_size_within_the_qwen3_vl_budget_is_accepted(video_path):
    # 640 x 960 is above the Qwen2-VL default cap (768 * 28 * 28) and within Qwen3-VL's (768 * 32 * 32).
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    output = strategy.process_video(
        VideoDecoderWrapper(video_path),
        hf_processor,
        {"nframes": 4, "resized_height": 640, "resized_width": 960},
    )

    assert output["video_grid_thw"].tolist() == [[2, 40, 60]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="chunks only on the GPU")
@pytest.mark.parametrize(
    "frames_on_gpu, device",
    [(False, "cuda"), (True, "cuda"), (True, None)],
    ids=["cpu-decode", "gpu-decode", "gpu-decode-no-device"],
)
@pytest.mark.parametrize(
    "config",
    [{"nframes": 6}, {"nframes": 6, "max_pixels": 20 * 32 * 32}],
    ids=["upscale", "downscale"],
)
def test_video_chunked_to_the_host_matches_one_whole_video_call(
    video_path, frames_on_gpu, device, config
):
    """Chunks of whole temporal patches, each resized, processed and copied into
    its host rows, must give the bytes, grid and metadata of one call over every
    frame, whether the frames were decoded on the CPU or the GPU."""
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    sample = qwen_vl.sample_qwen3_vl_video

    def sample_on_device(*args, **kwargs):
        frames, metadata, size = sample(*args, **kwargs)
        return frames.cuda() if frames_on_gpu else frames, metadata, size

    def process(**kwargs):
        return strategy.process_video(
            VideoDecoderWrapper(video_path),
            hf_processor,
            {},
            device=device,
            **config,
            **kwargs,
        )

    with patch.object(qwen_vl, "sample_qwen3_vl_video", sample_on_device):
        whole = process()
        # 6 frames as three chunks of 2.
        with patch.object(qwen_vl, "qwen3_vl_video_gpu_chunk_frames", return_value=2):
            chunked = process(features_to_host=True)
            chunked_bf16 = process(
                features_to_host=True, pixel_values_dtype=torch.bfloat16
            )

    assert chunked["pixel_values_videos"].device.type == "cpu"
    assert whole.keys() == chunked.keys()
    for key, value in whole.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(chunked[key], value.cpu()), key
        else:
            assert chunked[key] == value, key
    assert torch.equal(
        chunked_bf16["pixel_values_videos"],
        whole["pixel_values_videos"].to(torch.bfloat16).cpu(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="chunks only on the GPU")
def test_chunked_video_takes_a_fraction_of_the_whole_calls_gpu_memory():
    """Chunks exist to bound the GPU working set: one call over every frame of a
    long video ran the server out of memory, so a chunked call's peak above the
    decoded frames must stay a small part of the whole call's."""
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    frames = torch.randint(0, 256, (16, 3, 480, 640), dtype=torch.uint8, device="cuda")
    metadata = {
        "fps": 2.0,
        "frames_indices": list(range(16)),
        "total_num_frames": 16,
        "video_backend": "torchcodec",
    }

    def peak_above_frames(chunk_frames):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with (
            patch.object(
                qwen_vl,
                "sample_qwen3_vl_video",
                return_value=(frames, metadata, (480, 640)),
            ),
            patch.object(
                qwen_vl, "qwen3_vl_video_gpu_chunk_frames", return_value=chunk_frames
            ),
        ):
            output = strategy.process_video(
                VideoDecoderWrapper.__new__(VideoDecoderWrapper),
                hf_processor,
                {},
                device="cuda",
                features_to_host=True,
            )
        torch.cuda.synchronize()
        del output
        return torch.cuda.max_memory_allocated() - base

    whole, chunked = peak_above_frames(16), peak_above_frames(2)
    assert chunked < whole / 4, (chunked, whole)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="chunks only on the GPU")
def test_chunk_host_copy_waits_for_its_chunk_while_the_next_one_runs():
    """A chunk's host copy runs on a side stream while the GPU works on the next
    chunk; it must wait for its own chunk's values, or its rows read unfinished
    ones. The stub writes each chunk's values only after a GPU sleep."""

    class _SlowVideoProcessor:
        temporal_patch_size = 2

        def __call__(self, videos, video_metadata=None, **kwargs):
            frames = videos[0]
            grid_t = len(frames) // 2
            values = torch.empty((grid_t * 4, 8), device=frames.device)
            torch.cuda._sleep(20_000_000)
            values.copy_(frames.reshape(grid_t * 4, -1)[:, :8])
            return {
                "pixel_values_videos": values,
                "video_grid_thw": torch.tensor([[grid_t, 2, 2]]),
            }

    torch.manual_seed(0)
    frames = torch.randint(0, 256, (6, 3, 4, 4), dtype=torch.uint8, device="cuda")
    with patch.object(
        qwen_vl,
        "resize_qwen3_vl_video_frames",
        side_effect=lambda frames, size, **kwargs: frames,
    ):
        output = qwen_vl._process_video_to_host_in_chunks(
            _SlowVideoProcessor(),
            frames=frames,
            size=(4, 4),
            metadata={},
            processor_kwargs={"device": "cuda"},
            chunk_frames=2,
            resize_frames=None,
            pixel_values_dtype=None,
            retry_on_cpu=False,
        )

    expected = torch.cat(
        [chunk.reshape(4, -1)[:, :8].float() for chunk in frames.split(2)]
    )
    assert torch.equal(output["pixel_values_videos"], expected.cpu())
    assert output["video_grid_thw"].tolist() == [[3, 2, 2]]


@pytest.mark.parametrize(
    "source_size, target_size",
    [((720, 720), (704, 704)), ((2160, 3840), (2176, 3840)), ((64, 64), (64, 64))],
    ids=str,
)
def test_gpu_chunks_hold_whole_temporal_patches(source_size, target_size):
    """The video processor pads each call's last temporal patch with its last
    frame, so a chunk boundary inside a patch would change the pixels."""
    for num_frames in (2, 4, 24, 26, 260, 768):
        chunk_frames = qwen3_vl_video_gpu_chunk_frames(
            num_frames=num_frames,
            source_size=source_size,
            target_size=target_size,
            temporal_patch_size=2,
        )
        assert 2 <= chunk_frames <= num_frames
        assert chunk_frames == num_frames or chunk_frames % 2 == 0


@pytest.mark.parametrize(
    "source_size, chunk_frames, resize_frames",
    [((4320, 7680), 2, 1), ((2160, 3840), 4, 4)],
    ids=["8K", "4K"],
)
def test_a_temporal_patch_over_the_budget_resizes_a_frame_at_a_time(
    source_size, chunk_frames, resize_frames
):
    """A call takes at least one temporal patch, and the two frames of an 8K
    patch exceed the budget in one resize; one 8K frame fits it."""
    sizes = dict(source_size=source_size, target_size=(720, 1280))
    assert (
        qwen3_vl_video_gpu_chunk_frames(num_frames=64, temporal_patch_size=2, **sizes)
        == chunk_frames
    )
    assert qwen3_vl_video_gpu_resize_frames(**sizes) == resize_frames


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the budget is GPU memory")
def test_a_chunked_8k_video_stays_within_the_budget_and_matches_one_call():
    """One 8K temporal patch exceeds the budget when its two frames resize
    together, so a chunked 8K video must resize a frame at a time; frames resize
    independently, so its rows must still equal one call over every frame."""
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    torch.manual_seed(0)
    frames = torch.randint(0, 256, (4, 3, 4320, 7680), dtype=torch.uint8, device="cuda")
    metadata = {
        "fps": 2.0,
        "frames_indices": list(range(4)),
        "total_num_frames": 4,
        "video_backend": "torchcodec",
    }

    def process(features_to_host):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with patch.object(
            qwen_vl,
            "sample_qwen3_vl_video",
            return_value=(frames, metadata, (704, 1280)),
        ):
            output = strategy.process_video(
                VideoDecoderWrapper.__new__(VideoDecoderWrapper),
                hf_processor,
                {},
                device="cuda",
                features_to_host=features_to_host,
            )
        torch.cuda.synchronize()
        return output["pixel_values_videos"], torch.cuda.max_memory_allocated() - base

    chunked, chunked_peak = process(features_to_host=True)
    whole, _ = process(features_to_host=False)
    assert chunked.device.type == "cpu"
    assert torch.equal(chunked, whole.cpu())
    assert chunked_peak <= _GPU_VIDEO_CHUNK_BUDGET_BYTES, chunked_peak


@pytest.mark.skipif(not torch.cuda.is_available(), reason="frames on the GPU")
def test_whole_video_out_of_gpu_memory_without_a_device_kwarg_retries_on_the_cpu(
    video_path,
):
    """Frames decoded on the GPU are processed there with no `device` kwarg; an
    OOM there must fall back to the CPU like one on an explicit GPU device."""
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    sample = qwen_vl.sample_qwen3_vl_video
    devices = []

    class _OutOfMemoryOnTheGpu:
        def __getattr__(self, name):
            return getattr(hf_processor.video_processor, name)

        def __call__(self, videos, **kwargs):
            devices.append(kwargs.get("device"))
            if kwargs.get("device") != "cpu":
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return hf_processor.video_processor(videos, **kwargs)

    def sample_on_gpu(*args, **kwargs):
        frames, metadata, size = sample(*args, **kwargs)
        return frames.cuda(), metadata, size

    with (
        patch.object(qwen_vl, "sample_qwen3_vl_video", sample_on_gpu),
        patch("sglang.srt.multimodal.serving_preprocessing.platforms"),
    ):
        output = strategy.process_video(
            VideoDecoderWrapper(video_path),
            SimpleNamespace(video_processor=_OutOfMemoryOnTheGpu()),
            {},
            nframes=6,
        )

    assert devices == [None, "cpu"]
    assert output["pixel_values_videos"].device.type == "cpu"


def test_gpu_chunks_split_a_video_into_near_equal_calls():
    """The fewest calls within the per-call frames, starting on temporal patches,
    with patch counts that differ by at most one: one fixed chunk size left small
    tail calls, e.g. 762 frames at 40 a call gave 19 x 40 + 2."""
    for max_chunk_frames in (2, 4, 14, 22, 36, 40):
        for num_frames in range(1, 800):
            chunks = qwen3_vl_video_gpu_chunks(
                num_frames=num_frames,
                max_chunk_frames=max_chunk_frames,
                temporal_patch_size=2,
            )
            sizes = [end - start for start, end in chunks]
            assert chunks[0][0] == 0 and chunks[-1][1] == num_frames
            assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
            assert all(start % 2 == 0 for start, _ in chunks)
            assert len(chunks) == -(-num_frames // max_chunk_frames)
            assert max(sizes) <= max_chunk_frames
            assert max(sizes) - min(sizes) <= 2, (num_frames, sizes)


@pytest.mark.parametrize("failing_chunk", [0, 1, 2])
def test_chunk_out_of_gpu_memory_moves_the_rest_of_the_video_to_the_cpu(
    video_path, failing_chunk
):
    """Once a chunk runs out of GPU memory, it and every later chunk run on the
    CPU, into the same host rows as the chunks done before it."""
    hf_processor = _hf_processor()
    strategy = QwenTokenSpaceProcessStrategy(Qwen3VLConfig(), hf_processor)
    process_chunk = qwen_vl._process_video_chunk
    devices = []

    def out_of_memory_once(video_processor, *, processor_kwargs, **kwargs):
        devices.append(processor_kwargs["device"])
        assert kwargs["frames"].device.type == "cpu"
        assert kwargs["resize_frames"] is None
        if len(devices) == failing_chunk + 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        # The GPU attempts run on the CPU too, so the test needs no GPU.
        return process_chunk(
            video_processor,
            processor_kwargs={**processor_kwargs, "device": "cpu"},
            **kwargs,
        )

    # 6 frames as three chunks of 2; the CPU-decoded frames are processed on "cuda".
    with (
        patch.object(qwen_vl, "qwen3_vl_video_gpu_chunk_frames", return_value=2),
        patch.object(qwen_vl, "_process_video_chunk", out_of_memory_once),
        patch("sglang.srt.multimodal.serving_preprocessing.platforms"),
    ):
        output = strategy.process_video(
            VideoDecoderWrapper(video_path),
            hf_processor,
            {},
            nframes=6,
            device="cuda",
            features_to_host=True,
        )
    reference = strategy.process_video(
        VideoDecoderWrapper(video_path), hf_processor, {}, nframes=6
    )

    assert devices == ["cuda"] * (failing_chunk + 1) + ["cpu"] * (3 - failing_chunk)
    for key in ("pixel_values_videos", "video_grid_thw"):
        assert torch.equal(output[key], reference[key]), key


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
