import logging
import math
import os
import time

import numpy as np
import torch
import torchvision
from torchvision.transforms import InterpolationMode

from sglang.srt.environ import envs
from sglang.srt.multimodal.serving_preprocessing import (
    is_cuda_out_of_memory,
)
from sglang.srt.multimodal.serving_preprocessing import (
    retry_on_cpu_after_gpu_oom as retry_preprocess_on_cpu,
)
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

logger = logging.getLogger(__name__)

# 32 of 400 720p frames take 1 GiB to resize where all of them take 6 GiB
_RESIZE_RETRY_CHUNK_FRAMES = 32

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = envs.SGLANG_IMAGE_MAX_PIXELS.get()
MAX_RATIO = 200
VIDEO_TOTAL_PIXELS = int(
    float(os.environ.get("VIDEO_MAX_PIXELS", 128000 * 28 * 28 * 0.9))
)

VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
FRAME_FACTOR = 2
FPS = 2.0
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768

QWEN_VIDEO_PREPROCESS_CONFIG_KEYS = frozenset(
    {
        "fps",
        "nframes",
        "min_frames",
        "max_frames",
        "min_pixels",
        "max_pixels",
        "total_pixels",
        "resized_height",
        "resized_width",
    }
)


def is_qwen4_vl_processor(processor) -> bool:
    return type(processor).__name__ == "Qwen4VLProcessor"


def normalize_qwen_chat_messages(processor, messages, template_kwargs):
    # Native Qwen4 renders results in tool call order. Jinja templates set their own order.
    if (
        not is_qwen4_vl_processor(processor)
        or processor.tokenizer.chat_template is not None
    ):
        return None
    try:
        normalize = processor.normalize_messages
    except AttributeError:
        return None
    if not callable(normalize):
        return None
    return normalize(
        messages, preserve_thinking=template_kwargs.get("preserve_thinking", True)
    )


def _get_processor_video_config(video_config, video_metadata):
    if video_metadata and all(metadata is not None for metadata in video_metadata):
        return {
            key: value
            for key, value in video_config.items()
            if key not in QWEN_VIDEO_PREPROCESS_CONFIG_KEYS
        }
    return None


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """
    Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor


def smart_nframes(
    ele: dict,
    total_frames: int,
    video_fps: int | float,
) -> int:
    """calculate the number of frames for video used for model inputs.

    Args:
        ele (dict): a dict contains the configuration of video.
            support either `fps` or `nframes`:
                - nframes: the number of frames to extract for model inputs.
                - fps: the fps to extract frames for model inputs.
                    - min_frames: the minimum number of frames of the video, only used when fps is provided.
                    - max_frames: the maximum number of frames of the video, only used when fps is provided.
        total_frames (int): the original total number of frames of the video.
        video_fps (int | float): the original fps of the video.

    Raises:
        ValueError: nframes should in interval [FRAME_FACTOR, total_frames].

    Returns:
        int: the number of frames for video used for model inputs.
    """
    assert not ("fps" in ele and "nframes" in ele), (
        "Only accept either `fps` or `nframes`"
    )
    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
    else:
        fps = ele.get("fps", FPS)
        min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
        max_frames = floor_by_factor(
            ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR
        )
        nframes = total_frames / video_fps * fps
        if nframes > total_frames:
            logger.warning(
                f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]"
            )
        nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
        nframes = floor_by_factor(nframes, FRAME_FACTOR)
    if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
        raise ValueError(
            f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}."
        )
    return nframes


def _decode_frames(vr, indices, retry_on_cpu_after_gpu_oom):
    """Decode frames, retrying on CPU after a CUDA memory failure when enabled.

    Only a CUDA OOM in either spelling or a creation failure on the decode
    stack — torchcodec reports those as plain RuntimeErrors with a bare
    result code — retries, and only when the decoder was configured for
    CUDA. Any other failure (corrupted video, decord) re-raises: a CPU
    decode would hit the same error after the wasted cleanup.
    """
    try:
        return vr.get_frames_as_tensor(indices)
    except RuntimeError as e:
        if (
            not retry_on_cpu_after_gpu_oom
            or not vr.decodes_on_cuda
            or not (is_cuda_out_of_memory(e) or "Failed to create" in str(e))
        ):
            raise
        logger.warning(
            "CUDA video decoding failed, falling back to CPU. error=%s, frames=%d",
            e,
            len(indices),
        )
        # The traceback pins the failed worker's decoder and the successful
        # chunks' CUDA tensors in a cycle refcounting cannot break; drop it
        # so the retry's empty_cache() can reclaim them.
        e.__traceback__ = None
        failure = e
    # Outside the except block: the exception's traceback is released,
    # so the failed attempt's GPU tensors can be freed.
    try:
        torch.cuda.empty_cache()
    except RuntimeError as cache_error:
        # A sticky CUDA failure makes empty_cache raise its own error; raise
        # the decode failure it was cleaning up after instead.
        raise failure from cache_error
    with vr.on_cpu() as cpu_decoder:
        return cpu_decoder.get_frames_as_tensor(indices)


def _resize_frames(video, size, retry_on_cpu_after_gpu_oom, **resize_kwargs):
    """Resize frames, retrying a chunk of frames at a time after a GPU OOM.

    Frames resize independently, so the chunked retry returns the same frames
    with a fraction of the workspace. If it runs out of memory too, the resize
    retries on CPU when enabled.
    """

    def resize(frames):
        return torchvision.transforms.functional.resize(frames, size, **resize_kwargs)

    def run():
        try:
            return resize(video)
        except RuntimeError as error:
            if not is_cuda_out_of_memory(error):
                raise
        # outside the except block, so the failed attempt's workspace is freed first
        logger.info(
            "Video resize %s -> %s ran out of GPU memory on %s; retrying %d frames at a time",
            tuple(video.shape),
            size,
            video.device,
            _RESIZE_RETRY_CHUNK_FRAMES,
        )
        return torch.cat(
            [resize(frames) for frames in video.split(_RESIZE_RETRY_CHUNK_FRAMES)]
        )

    def run_on_cpu():
        return torchvision.transforms.functional.resize(
            video.cpu(), size, **resize_kwargs
        )

    # retry_on_cpu_after_gpu_oom the function is imported under a different
    # name: this parameter shadows it otherwise.
    return retry_preprocess_on_cpu(
        run,
        run_on_cpu,
        device=str(video.device) if retry_on_cpu_after_gpu_oom else None,
        what=f"Video resize {tuple(video.shape)} -> {size}",
    )


def preprocess_video_sync(
    vr,
    image_factor: int = IMAGE_FACTOR,
    video_config: dict = {},
    retry_on_cpu_after_gpu_oom: bool = False,
) -> tuple[torch.Tensor, dict | None]:
    # preprocessed video
    is_video_obj = isinstance(vr, VideoDecoderWrapper)
    if not is_video_obj:
        return vr, None
    entry_time = time.perf_counter()

    total_frames, video_fps = len(vr), vr.avg_fps

    nframes = smart_nframes(
        video_config, total_frames=total_frames, video_fps=video_fps
    )
    idx = np.linspace(0, total_frames - 1, num=nframes, dtype=np.int64)
    idx = np.unique(idx)

    video = _decode_frames(vr, idx.tolist(), retry_on_cpu_after_gpu_oom)

    video = video.permute(0, 3, 1, 2)  # NHWC -> TCHW

    nframes, _, height, width = video.shape
    min_pixels = video_config.get("min_pixels", VIDEO_MIN_PIXELS)
    total_pixels = video_config.get("total_pixels", VIDEO_TOTAL_PIXELS)
    max_pixels = max(
        min(
            video_config.get("max_pixels", VIDEO_MAX_PIXELS),
            total_pixels / nframes * FRAME_FACTOR,
        ),
        int(min_pixels * 1.05),
    )

    get_batch_time = time.perf_counter()

    max_pixels_supposed = video_config.get("max_pixels", max_pixels)

    if max_pixels_supposed > max_pixels:
        logger.warning(
            f"The given max_pixels[{max_pixels_supposed}] exceeds limit[{max_pixels}]."
        )
    max_pixels = min(max_pixels_supposed, max_pixels)
    if "resized_height" in video_config and "resized_width" in video_config:
        resized_height, resized_width = smart_resize(
            video_config["resized_height"],
            video_config["resized_width"],
            factor=image_factor,
        )
    else:
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=image_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    smart_resize_time = time.perf_counter()
    video = _resize_frames(
        video,
        [resized_height, resized_width],
        retry_on_cpu_after_gpu_oom,
        interpolation=InterpolationMode.BILINEAR,
    )
    video_metadata = {
        "fps": video_fps,
        "duration": total_frames / video_fps,
        "total_num_frames": total_frames,
        "frames_indices": idx,
        "video_backend": "torchvision",
    }
    torchvision_resize_time = time.perf_counter()
    logger.debug(
        f"[preprocess_video Perf], "
        f"get_batch_time: {(get_batch_time - entry_time) * 1000:.2f} ms, "
        f"smart_resize_time: {(smart_resize_time - get_batch_time) * 1000:.2f} ms, "
        f"torchvision_resize_time: {(torchvision_resize_time - smart_resize_time) * 1000:.2f} ms, "
        f"total_time: {(torchvision_resize_time - entry_time) * 1000:.2f} ms"
    )
    return video, video_metadata


# qwen-vl-utils 0.0.14 token budgets for the Qwen3-VL video processor family.
_QWEN3_VL_VIDEO_MIN_TOKENS = 128
_QWEN3_VL_VIDEO_MAX_TOKENS = 768
_QWEN3_VL_MODEL_SEQ_LEN = 128000
# Bounds for an explicit resized_height/width: its smart_resize defaults, named IMAGE_* there.
_QWEN3_VL_RESIZED_MIN_TOKENS = 4
_QWEN3_VL_RESIZED_MAX_TOKENS = 16384


def qwen3_vl_video_pixel_limits(image_factor: int) -> dict[str, float]:
    """The default max_pixels and total_pixels of qwen-vl-utils 0.0.14 for this factor."""
    factor_area = image_factor * image_factor
    total_pixels = _QWEN3_VL_MODEL_SEQ_LEN * factor_area * 0.9
    # VIDEO_MAX_PIXELS still caps the budget, as on the legacy route.
    if "VIDEO_MAX_PIXELS" in os.environ:
        total_pixels = min(total_pixels, VIDEO_TOTAL_PIXELS)
    return {
        "min_pixels": _QWEN3_VL_VIDEO_MIN_TOKENS * factor_area,
        "max_pixels": _QWEN3_VL_VIDEO_MAX_TOKENS * factor_area,
        "total_pixels": total_pixels,
    }


# Adapted from qwen-vl-utils 0.0.14 vision_process.fetch_video (Apache-2.0),
# decoding with the given VideoDecoderWrapper.
def preprocess_qwen3_vl_video_sync(
    vr: VideoDecoderWrapper,
    image_factor: int,
    video_config: dict,
    retry_on_cpu_after_gpu_oom: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Sampled, resized TCHW float frames and their metadata for the Qwen3-VL family.

    These models take frames that qwen-vl-utils already sampled and resized;
    ``image_factor`` is the patch size times the spatial merge size.
    """
    total_frames, video_fps = len(vr), vr.avg_fps
    nframes = smart_nframes(
        video_config, total_frames=total_frames, video_fps=video_fps
    )
    indices = torch.linspace(0, total_frames - 1, nframes).round().long().tolist()

    video = _decode_frames(vr, indices, retry_on_cpu_after_gpu_oom).permute(0, 3, 1, 2)

    nframes, _, height, width = video.shape
    factor_area = image_factor * image_factor
    limits = qwen3_vl_video_pixel_limits(image_factor)
    min_pixels = video_config.get("min_pixels", limits["min_pixels"])
    total_pixels = video_config.get("total_pixels", limits["total_pixels"])
    max_pixels = max(
        min(limits["max_pixels"], total_pixels / nframes * FRAME_FACTOR),
        int(min_pixels * 1.05),
    )
    max_pixels = min(video_config.get("max_pixels", max_pixels), max_pixels)
    if "resized_height" in video_config and "resized_width" in video_config:
        resized_height, resized_width = smart_resize(
            video_config["resized_height"],
            video_config["resized_width"],
            factor=image_factor,
            min_pixels=_QWEN3_VL_RESIZED_MIN_TOKENS * factor_area,
            max_pixels=_QWEN3_VL_RESIZED_MAX_TOKENS * factor_area,
        )
    else:
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=image_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    video = _resize_frames(
        video,
        [resized_height, resized_width],
        retry_on_cpu_after_gpu_oom,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    video = retry_preprocess_on_cpu(
        lambda: video.float(),
        lambda: video.cpu().float(),
        device=str(video.device) if retry_on_cpu_after_gpu_oom else None,
        what=f"Video float cast {tuple(video.shape)}",
    )
    video_metadata = {
        "fps": video_fps,
        "frames_indices": indices,
        "total_num_frames": total_frames,
        "video_backend": "torchcodec",
    }
    return video, video_metadata
