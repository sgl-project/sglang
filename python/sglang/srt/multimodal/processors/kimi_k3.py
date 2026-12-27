"""Kimi K3 multimodal processor.

GPU image preprocessing dedicated to K3: unlike the K2.5 wrapper it keeps
the alpha channel through the bicubic resize and then composites RGBA
images onto the checkpoint-configured background
(``transparent_bg_config`` with ``transparent_bg_fill_stage ==
"after_resize"`` in preprocessor_config.json), instead of dropping alpha
at load time.
"""

import asyncio
import functools
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from sglang.srt import platforms
from sglang.srt.entrypoints.openai.serving_kimi_k3 import KIMI_K3_VIDEO_SLOT
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.kimi_k3 import (
    KimiK3ForConditionalGeneration,
    KimiK31ForConditionalGeneration,
)
from sglang.srt.multimodal import kimi_float_image_preprocess
from sglang.srt.multimodal.cache import resolve_multimodal_item_hash, snapshot_media
from sglang.srt.multimodal.kimi_k3_image_processing import (
    DEFERRED_PREPROCESSING_KEY,
    KimiK3DeferredPreprocessing,
    composite_transparent_bg,
    k3_source_hwc,
    to_chw_uint8,
    to_pil_image,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_artifacts.kimi_k3 import (
    KimiK3ImagePreprocessArtifact,
    KimiK3PreprocessConfig,
    KimiK3ResizeConfig,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.kimi_common import (
    KimiGridMMDataMixin,
    KimiLoadedImage,
    kimi_image_identity,
    unwrap_kimi_images,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    KimiGPUProcessorWrapper,
    _get_image_dimensions,
    _gpu_preprocess_images,
    _grid_thw_from_resize_config,
    navit_resize_config,
    normalization_lut,
)
from sglang.srt.multimodal.serving_preprocessing import (
    is_cuda_out_of_memory,
    retry_on_cpu_after_gpu_oom,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.srt.utils import is_cuda, is_hip
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

logger = logging.getLogger(__name__)

# Pillow releases the GIL while resizing; one worker per frame of a temporal chunk.
_FRAME_RESIZE_POOL = ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="sglang-k3-frame-resize"
)
# One thread: a CPU redo after an inline GPU OOM keeps the one-worker limit and
# leaves the IO pool to decoding.
_CPU_REDO_POOL = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="sglang-k3-cpu-redo"
)
_LUT_CHANNELS = torch.arange(3).view(1, 3, 1, 1)
_LUT_GATHER_ROWS_PER_CHUNK = 1024


def _encode_k3_special_tokens(tokenizer, text: str) -> list[int]:
    """Encode K3 control tokens without allowing them to be BPE-split."""
    try:
        return list(tokenizer.encode(text, allowed_special="all"))
    except TypeError:
        # Keep the helper usable with lightweight tokenizer stubs in CPU tests.
        return list(tokenizer.encode(text))


def _expand_k3_image_prompt_token_ids(
    input_ids: Union[List[int], torch.Tensor],
    image_token_id: int,
    image_token_counts: List[int],
    image_sizes: List[tuple[int, int]],
    tokenizer,
) -> torch.Tensor:
    """Expand K3 image placeholders into the checkpoint's media contract.

    K3 requires each image feature span to be enclosed by its original uploaded
    dimensions.  The chat template deliberately emits one ``media_pad`` per
    image; after decode, insert the surrounding control tokens and expand that
    one placeholder to the NaViT feature count.
    """
    if len(image_token_counts) != len(image_sizes):
        raise ValueError("Expected one original size for each K3 image.")

    if isinstance(input_ids, torch.Tensor):
        input_ids = input_ids.detach().flatten().cpu().numpy()
    input_ids = np.asarray(input_ids, dtype=np.int64)

    placeholder_count = np.count_nonzero(input_ids == image_token_id)
    if placeholder_count != len(image_token_counts):
        raise ValueError(
            f"Expected {len(image_token_counts)} image placeholder token(s), "
            f"found {placeholder_count}."
        )

    output = []
    image_index = 0
    for token_id in input_ids:
        if token_id != image_token_id:
            output.append(int(token_id))
            continue

        width, height = image_sizes[image_index]
        output.extend(
            _encode_k3_special_tokens(
                tokenizer,
                f"<|media_begin|>image {width}x{height}<|media_content|>",
            )
        )
        output.extend([image_token_id] * image_token_counts[image_index])
        output.extend(_encode_k3_special_tokens(tokenizer, "<|media_end|>"))
        image_index += 1

    return torch.tensor(output, dtype=torch.long).unsqueeze(0)


def _expand_k3_image_prompt_text(
    input_text: str,
    image_token: str,
    image_token_counts: List[int],
    image_sizes: List[tuple[int, int]],
) -> str:
    """Render the K3 media framing for the CPU HF-processor fallback."""
    parts = input_text.split(image_token)
    if len(parts) - 1 != len(image_token_counts):
        raise ValueError(
            f"Expected {len(image_token_counts)} image placeholder(s), "
            f"found {len(parts) - 1}."
        )

    output = [parts[0]]
    for image_token_count, (width, height), suffix in zip(
        image_token_counts, image_sizes, parts[1:]
    ):
        output.extend(
            (
                f"<|media_begin|>image {width}x{height}<|media_content|>",
                image_token * image_token_count,
                "<|media_end|>",
                suffix,
            )
        )
    return "".join(output)


def _format_k3_timestamp(frame_index: int, fps: float) -> str:
    ms = round(frame_index * 1_000_000 / fps) // 1000
    hours, minutes, secs = ms // 3600000, ms // 60000 % 60, ms // 1000 % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms % 1000:03d}"


def _plan_k3_video(
    num_frames: int,
    fps: Optional[float],
    width: int,
    height: int,
    media_proc_cfg: dict,
    config: KimiK3PreprocessConfig,
) -> tuple[list[int], dict]:
    if media_proc_cfg["timestamp_mode"] != "hh:mm:ss.fff":
        raise ValueError(
            f"Unsupported timestamp_mode: {media_proc_cfg['timestamp_mode']}"
        )
    if num_frames <= 0 or fps is None or not fps > 0:
        raise ValueError(f"Invalid video: {num_frames} frames at {fps} fps")
    resize_config = navit_resize_config(
        width,
        height,
        config.patch_size,
        config.merge_kernel_size,
        media_proc_cfg["in_patch_limit_each_frame"],
        config.patch_limit_on_one_side,
        config.fixed_output_tokens,
    )
    frame_patches = math.ceil(resize_config["new_width"] / config.patch_size) * (
        math.ceil(resize_config["new_height"] / config.patch_size)
    )
    # A video over in_patch_limit_video keeps the frame size and samples fewer frames.
    max_frames = media_proc_cfg["in_patch_limit_video"] // frame_patches
    if media_proc_cfg["max_num_frames_each_video"] is not None:
        max_frames = min(max_frames, media_proc_cfg["max_num_frames_each_video"])
    sample_fps = min(media_proc_cfg["sample_fps"], fps)
    count = min(max(round(num_frames * sample_fps / fps), 1), max(max_frames, 1))
    indices = np.linspace(0, num_frames - 1, count).round().astype(int).tolist()
    return indices, resize_config


def _k3_video_prompt_ids(
    tokenizer,
    size: tuple[int, int],
    timestamps: list[str],
    chunk_tokens: int,
    pad_id: int,
) -> list[int]:
    width, height = size
    output = _encode_k3_special_tokens(
        tokenizer, f"<|media_begin|>video {width}x{height}<|media_content|>"
    )
    for timestamp in timestamps:
        output += _encode_k3_special_tokens(tokenizer, timestamp)
        output += [pad_id] * chunk_tokens
    return output + _encode_k3_special_tokens(tokenizer, "<|media_end|>")


def _resize_frame_into(
    canvas: np.ndarray, frame: np.ndarray, size: tuple[int, int]
) -> None:
    resized = Image.fromarray(frame).resize(size, Image.Resampling.BICUBIC)
    canvas[: size[1], : size[0]] = np.asarray(resized)


def _host_preprocess_frames(
    frames: np.ndarray, resize_config: dict, *, lut: torch.Tensor, patch_size: int
) -> torch.Tensor:
    """Preprocess NHWC uint8 RGB frames as the checkpoint does images, on the host."""
    count = len(frames)
    height, width = resize_config["new_height"], resize_config["new_width"]
    canvas_height = height + resize_config["pad_height"]
    canvas_width = width + resize_config["pad_width"]
    padded = torch.empty((count, canvas_height, canvas_width, 3), dtype=torch.uint8)
    canvas = padded.numpy()
    if frames.shape[1:3] == (height, width):
        canvas[:, :height, :width] = frames
    else:
        resize = functools.partial(_resize_frame_into, size=(width, height))
        list(_FRAME_RESIZE_POOL.map(resize, canvas, frames))
    # The central image has been written on every path. Only the padding needs zeroing.
    if resize_config["pad_height"]:
        canvas[:, height:, :, :] = 0
    if resize_config["pad_width"]:
        canvas[:, :height, width:, :] = 0
    patches = (
        padded.view(
            count,
            canvas_height // patch_size,
            patch_size,
            canvas_width // patch_size,
            patch_size,
            3,
        )
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, 3, patch_size, patch_size)
    )
    # Normalize after patchifying so the gather writes the output layout directly.
    if patches.shape[0] <= _LUT_GATHER_ROWS_PER_CHUNK:
        return lut[_LUT_CHANNELS, patches.long()]
    # Bound the temporary int64 indices without changing the LUT gather or output dtype.
    output = torch.empty(patches.shape, dtype=lut.dtype, device=lut.device)
    for start in range(0, patches.shape[0], _LUT_GATHER_ROWS_PER_CHUNK):
        end = min(start + _LUT_GATHER_ROWS_PER_CHUNK, patches.shape[0])
        output[start:end] = lut[_LUT_CHANNELS, patches[start:end].long()]
    return output


def _preprocess_k3_video(
    video: VideoDecoderWrapper,
    media_proc_cfg: dict,
    config: KimiK3PreprocessConfig,
    pixel_values_dtype: Optional[torch.dtype],
) -> tuple[tuple[int, int], list[str], int, list]:
    height, width = video.frame_shape
    indices, resize_config = _plan_k3_video(
        len(video), video.avg_fps, width, height, media_proc_cfg, config
    )
    lut = normalization_lut(config.image_mean, config.image_std)
    if pixel_values_dtype is not None:
        # Each gathered value is cast alike, so the gather writes the transport dtype.
        lut = lut.to(pixel_values_dtype)
    _, grid_h, grid_w = _grid_thw_from_resize_config(resize_config, config.patch_size)
    chunk_size = media_proc_cfg["temporal_merge_kernel_size"]
    timestamps, chunks = [], []
    for start in range(0, len(indices), chunk_size):
        chunk = indices[start : start + chunk_size]
        frames = np.asarray(video.get_frames_at(chunk))
        pixel_values = _host_preprocess_frames(
            frames, resize_config, lut=lut, patch_size=config.patch_size
        )
        timestamps.append(_format_k3_timestamp(chunk[0], video.avg_fps))
        chunks.append((pixel_values, (len(chunk), grid_h, grid_w)))
    return (width, height), timestamps, resize_config["num_tokens"], chunks


def _splice_k3_media(
    input_ids: List[int],
    *,
    image_token_id: int,
    video_slot_token_id: int,
    images: list[tuple[list[int], list]],
    videos: list[tuple[list[int], list]],
) -> tuple[List[int], list]:
    image_count = input_ids.count(image_token_id)
    video_count = input_ids.count(video_slot_token_id)
    if image_count != len(images) or video_count != len(videos):
        raise ValueError(
            "Media placeholders must map one-to-one to media data: expected "
            f"{len(images)} image(s) and {len(videos)} video(s), found "
            f"{image_count} and {video_count}"
        )
    image_iter, video_iter = iter(images), iter(videos)
    output, items = [], []
    for token_id in input_ids:
        if token_id == image_token_id:
            span_ids, span_items = next(image_iter)
        elif token_id == video_slot_token_id:
            span_ids, span_items = next(video_iter)
        else:
            output.append(token_id)
            continue
        output += span_ids
        items += span_items
    return output, items


class KimiK3GPUProcessorWrapper(KimiGPUProcessorWrapper):
    def __init__(self, hf_processor, image_token, image_token_id, config, device=None):
        self.preprocess_config = config
        super().__init__(
            hf_processor,
            image_token=image_token,
            image_token_id=image_token_id,
            patch_size=config.patch_size,
            merge_kernel_size=config.merge_kernel_size,
            in_patch_limit=config.in_patch_limit,
            patch_limit_on_one_side=config.patch_limit_on_one_side,
            fixed_output_tokens=config.fixed_output_tokens,
            image_mean=config.image_mean,
            image_std=config.image_std,
            device=device,
        )
        self._transparent_bg_config = config.transparent_bg_config

    def preprocess_fingerprint_payload(self):
        if is_hip():
            # The float path's patches differ from the exact path's.
            return {"config": self.preprocess_config, "image_preprocessing": "float"}
        return self.preprocess_config

    def _prepare_input_ids(
        self, input_text, resize_configs, original_input_ids, image_sizes
    ):
        image_token_counts = [config["num_tokens"] for config in resize_configs]
        if original_input_ids is None:
            original_input_ids = _encode_k3_special_tokens(
                self._hf_processor.tokenizer, input_text
            )
        return _expand_k3_image_prompt_token_ids(
            original_input_ids,
            self._image_token_id,
            image_token_counts,
            image_sizes,
            self._hf_processor.tokenizer,
        )

    def __call__(self, text=None, images=None, **kwargs):
        images = images or kwargs.pop("images", None)
        original_input_ids = kwargs.pop("sglang_original_input_ids", None)
        # device="cpu" is the base processor's retry after a GPU OOM.
        if images and (is_cuda() or is_hip()) and kwargs.get("device") != "cpu":
            return self._gpu_call(text, images, original_input_ids)
        return self._cpu_call(text, images, original_input_ids, **kwargs)

    def _gpu_call(self, text, images, original_input_ids=None):
        input_text = text[0] if isinstance(text, list) else text

        resize_configs = []
        image_sizes = []
        for image in images:
            w, h = _get_image_dimensions(image)
            image_sizes.append((w, h))
            resize_configs.append(
                navit_resize_config(
                    w,
                    h,
                    self._patch_size,
                    self._merge_kernel_size,
                    self._in_patch_limit,
                    self._patch_limit_on_one_side,
                    self._fixed_output_tokens,
                )
            )

        input_ids = self._prepare_input_ids(
            input_text, resize_configs, original_input_ids, image_sizes
        )

        pixel_values, grid_thws = self._gpu_preprocess(images, resize_configs)

        return {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": grid_thws,
        }

    def _gpu_preprocess(self, images, resize_configs):
        if not is_cuda():
            return kimi_float_image_preprocess.preprocess_k3_images(
                images,
                resize_configs,
                image_mean=self._image_mean,
                image_std=self._image_std,
                patch_size=self._patch_size,
                transparent_bg_config=self._transparent_bg_config,
                device=self._device,
            )
        return _gpu_preprocess_images(
            images,
            resize_configs,
            image_mean=self._image_mean,
            image_std=self._image_std,
            patch_size=self._patch_size,
            to_hwc=k3_source_hwc,
            composite=functools.partial(
                composite_transparent_bg, bg_config=self._transparent_bg_config
            ),
        )

    def _cpu_call(self, text, images, original_input_ids=None, **kwargs):
        """HF fallback with the same K3 media framing as the GPU path."""
        input_text = text[0] if isinstance(text, list) else text
        if not images:
            return self._hf_processor(text=[input_text], **kwargs)

        out, image_token_counts, image_sizes = self._run_checkpoint_processor(
            input_text, images, **kwargs
        )
        out["input_ids"] = self._prepare_input_ids(
            input_text,
            [{"num_tokens": count} for count in image_token_counts],
            original_input_ids,
            image_sizes,
        )
        return out

    def _run_checkpoint_processor(self, input_text, images, **kwargs):
        # A GPU-decoded image reaches here when a GPU OOM is retried on CPU.
        images = [
            to_pil_image(image) if isinstance(image, torch.Tensor) else image
            for image in images
        ]
        image_sizes = [_get_image_dimensions(image) for image in images]
        image_token_counts = [
            self._hf_processor.media_processor.media_tokens_calculator(
                {"type": "image", "image": image}
            )
            for image in images
        ]
        expanded_text = _expand_k3_image_prompt_text(
            input_text,
            self._image_token,
            image_token_counts,
            image_sizes,
        )
        kwargs["medias"] = [{"type": "image", "image": image} for image in images]
        out = self._hf_processor(text=[expanded_text], **kwargs)
        grid_thws = out.pop("grid_thws", None)
        if grid_thws is not None:
            out["image_grid_thw"] = grid_thws
        return out, image_token_counts, image_sizes

    def _checkpoint_preprocess(self, images):
        # The checkpoint processor's own image step, without the tokenizer, so
        # an off-loop redo shares nothing stateful with the event loop.
        medias = [{"type": "image", "image": to_pil_image(image)} for image in images]
        out = self._hf_processor.media_processor.preprocess(medias, return_tensors="pt")
        return out["pixel_values"], out["grid_thws"]

    def prepare_deferred(self, text, images, original_input_ids=None):
        input_text = text[0] if isinstance(text, list) else text
        image_sizes = [_get_image_dimensions(image) for image in images]
        resize_configs = [
            navit_resize_config(
                width,
                height,
                self._patch_size,
                self._merge_kernel_size,
                self._in_patch_limit,
                self._patch_limit_on_one_side,
                self._fixed_output_tokens,
            )
            for width, height in image_sizes
        ]
        input_ids = self._prepare_input_ids(
            input_text, resize_configs, original_input_ids, image_sizes
        )
        # This path only ever defers GPU preprocessing: the caller gates on
        # `_should_defer_gpu_preprocessing` and stages CHW uint8 features.
        deferred_preprocessing = functools.partial(
            KimiK3DeferredPreprocessing,
            backend="gpu",
            image_mean=list(self._image_mean),
            image_std=list(self._image_std),
            transparent_bg_config=self._transparent_bg_config,
        )
        return input_ids, resize_configs, deferred_preprocessing

    def prepare_image_features(self, images, *, allow_gpu=True, retry_on_cpu=True):
        """Prepare prompt-independent, per-image features in one processor call."""
        if not images:
            return [], [], [], []
        image_sizes = [_get_image_dimensions(image) for image in images]
        resize_configs = [
            navit_resize_config(
                width,
                height,
                self._patch_size,
                self._merge_kernel_size,
                self._in_patch_limit,
                self._patch_limit_on_one_side,
                self._fixed_output_tokens,
            )
            for width, height in image_sizes
        ]

        if images and allow_gpu and (is_cuda() or is_hip()):
            pixel_values, grid_thws = retry_on_cpu_after_gpu_oom(
                lambda: self._gpu_preprocess(images, resize_configs),
                lambda: self._checkpoint_preprocess(images),
                # Inline callers let the OOM through and redo off the event loop.
                device="cuda" if retry_on_cpu else None,
                what=f"Kimi-K3 preprocessing of {len(images)} image(s)",
            )
        else:
            pixel_values, grid_thws = self._checkpoint_preprocess(images)

        grids = [tuple(int(value) for value in grid) for grid in grid_thws.tolist()]
        patch_counts = [math.prod(grid) for grid in grids]
        if sum(patch_counts) != pixel_values.shape[0]:
            raise RuntimeError(
                "Kimi-K3 processor feature length does not match image grids: "
                f"{pixel_values.shape[0]} != {sum(patch_counts)}"
            )
        return (
            list(pixel_values.split(patch_counts)),
            image_sizes,
            resize_configs,
            grids,
        )


class KimiK3ImageProcessor(
    KimiGridMMDataMixin,
    MediaArtifactCacheMixin,
    SGLangBaseProcessor,
):
    models = [KimiK3ForConditionalGeneration, KimiK31ForConditionalGeneration]
    pixel_values_in_model_dtype = True
    causal_media_prefix_models = (KimiK3ForConditionalGeneration,)
    artifact_modality = Modality.IMAGE
    # Preserve alpha for checkpoint-configured compositing after resize.
    artifact_discard_alpha_channel = False
    # K3 accuracy is sensitive to the chroma upsampling used for common 4:2:0
    # JPEG inputs. This mode uses interpolated nvJPEG upsampling when the K3
    # image dependency is installed and otherwise falls back to PIL.
    gpu_image_decode = "nvjpeg_fancy"
    # nvImageCodec decoding ignores EXIF orientation; the PIL path must match.
    apply_exif_orientation = False
    prefer_tokenized_input = True
    precompute_hash_before_cpu_transfer = True
    auto_mm_processor_worker_num = 2
    auto_mm_io_worker_num = 16
    auto_mm_preprocess_cache_size_mb = 256
    supports_mm_processor_concurrency = True
    preserve_processor_input_ids = True
    uses_wide_image_identity = True
    video_preprocessing_device = "cpu"

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        mm_tokens = MultimodalSpecialTokens(
            image_token="<|media_pad|>",
            image_token_id=hf_config.media_placeholder_token_id,
            image_token_regex=re.compile(r"(?:<\|media_pad\|>)+"),
        ).build(_processor)

        preprocess_config = KimiK3PreprocessConfig.from_media_processor(
            _processor.media_processor
        )

        processor = KimiK3GPUProcessorWrapper(
            _processor,
            image_token=mm_tokens.image_token,
            image_token_id=mm_tokens.image_token_id,
            config=preprocess_config,
            device=torch.device("cuda", server_args.base_gpu_id),
        )
        super().__init__(hf_config, server_args, processor, *args, **kwargs)
        self.mm_tokens = mm_tokens
        (self.video_slot_token_id,) = _encode_k3_special_tokens(
            _processor.tokenizer, KIMI_K3_VIDEO_SLOT
        )
        self.media_proc_cfg = _processor.media_processor.media_proc_cfg

    def _should_defer_gpu_preprocessing(self, images) -> bool:
        """
        when raw_bytes <= processed_bytes, preprocess first would introduce larger payload, so deferring gpu preprocessing would benefit
        """
        images = unwrap_kimi_images(images or [])
        if (
            not images
            or self._feature_transport.mm_feature_transport != "cpu"
            or not is_cuda()
            or not all(
                isinstance(image, Image.Image)
                or (isinstance(image, torch.Tensor) and image.dtype == torch.uint8)
                for image in images
            )
        ):
            return False

        raw_bytes = 0
        processed_bytes = 0
        config = self._processor.preprocess_config
        patch_size = config.patch_size
        for image in images:
            width, height = _get_image_dimensions(image)
            resize_config = navit_resize_config(
                width,
                height,
                patch_size,
                config.merge_kernel_size,
                config.in_patch_limit,
                config.patch_limit_on_one_side,
                config.fixed_output_tokens,
            )
            if isinstance(image, torch.Tensor):
                channels = (
                    3 if image.dim() == 2 or image.shape[0] == 1 else image.shape[0]
                )
            else:
                channels = (
                    4
                    if image.mode != "RGB"
                    and ("A" in image.getbands() or "transparency" in image.info)
                    else 3
                )
            raw_bytes += channels * width * height
            padded_width = resize_config["new_width"] + resize_config["pad_width"]
            padded_height = resize_config["new_height"] + resize_config["pad_height"]
            processed_bytes += 3 * padded_width * padded_height * torch.float32.itemsize

        return raw_bytes <= processed_bytes

    def _build_deferred_output(self, base_output):
        images = unwrap_kimi_images(base_output.images)
        (
            input_ids,
            resize_configs,
            deferred_preprocessing,
        ) = self._processor.prepare_deferred(
            base_output.input_text,
            images,
            base_output.input_ids,
        )
        offsets = self.get_mm_items_offset(
            input_ids.flatten(), self.mm_tokens.image_token_id
        )
        if len(offsets) != len(base_output.images):
            raise RuntimeError("Expected one Kimi-K3 image span for each image")

        items = []
        for image, resize_config, offset in zip(images, resize_configs, offsets):
            grid_thw = _grid_thw_from_resize_config(
                resize_config, self._processor.preprocess_config.patch_size
            )
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=to_chw_uint8(image, resize_config),
                offsets=[offset],
                model_specific_data={
                    "image_grid_thw": torch.tensor([grid_thw], dtype=torch.int64),
                    DEFERRED_PREPROCESSING_KEY: deferred_preprocessing(
                        resize_config=resize_config
                    ),
                },
            )
            items.append(item)

        self.assign_kimi_image_identities(items, base_output.images)
        self._precompute_hashes_before_cpu_transfer(items)
        return MultimodalProcessorOutput(
            input_ids=input_ids.flatten().tolist(),
            mm_items=items,
            im_token_id=self.mm_tokens.image_token_id,
        )

    def _make_artifact(
        self,
        *,
        content_digest: str,
        artifact_key: str,
        original_size: tuple[int, int],
        resize_config: dict,
        grid_thw: tuple[int, int, int],
        feature: torch.Tensor,
        deferred: Optional[KimiK3DeferredPreprocessing] = None,
    ) -> KimiK3ImagePreprocessArtifact:
        """Freeze one image's prompt-independent preprocessing result."""
        # Check before the cast/hash OOM handlers or transport move GPU
        # patches to the host without changing the resize algorithm.
        checkpoint_retry = (
            is_hip() and deferred is None and feature.device.type == "cpu"
        )
        cast = None
        # Use the same feature-hash contract as MultimodalDataItem.
        try:
            cast = self._cast_pixel_values(feature)
            feature_hash = resolve_multimodal_item_hash(
                feature=cast, namespace=artifact_key
            )
        except RuntimeError as error:
            if feature.device.type != "cuda" or not is_cuda_out_of_memory(error):
                raise
            # The cast and the typed BLAKE3 identity match on the CPU. Keep the
            # resized pixels and redo only the step whose GPU allocation failed.
            host_feature = self._cast_pixel_values(
                (feature if cast is None else cast).cpu()
            )
            feature_hash = resolve_multimodal_item_hash(
                feature=host_feature, namespace=artifact_key
            )
            if cast is None or not self.keep_mm_features_on_device:
                cast = host_feature
        feature = cast
        if not self.keep_mm_features_on_device and feature.device.type != "cpu":
            feature = copy_to_host(feature)
        return KimiK3ImagePreprocessArtifact(
            content_digest=content_digest,
            artifact_key=artifact_key,
            feature_hash=feature_hash,
            original_size=original_size,
            resize_config=KimiK3ResizeConfig.from_dict(resize_config),
            grid_thw=grid_thw,
            feature=feature,
            deferred=deferred,
            checkpoint_retry=checkpoint_retry,
        )

    def prepare_artifact_batch(
        self,
        entries: list[MediaArtifactInput],
        *,
        processor=None,
    ) -> list[KimiK3ImagePreprocessArtifact]:
        """Preprocess raw cache misses into reusable per-image cache items.

        Each entry is a confirmed cache miss. It is either processed now or
        stored with the metadata needed for deferred GPU preprocessing.
        """
        processor = processor or self._processor
        artifacts, eager = self._stage_deferred_artifacts(entries)
        with self._on_base_gpu() if eager else nullcontext():
            features = processor.prepare_image_features(
                [entries[index].media for index in eager]
            )
        return self._complete_artifacts(artifacts, entries, eager, features)

    def _stage_deferred_artifacts(self, entries):
        """Build the deferred artifacts; return them with the eager entries' indices."""
        artifacts: list[Optional[KimiK3ImagePreprocessArtifact]] = [None] * len(entries)
        eager = []
        config = self._processor.preprocess_config
        for index, entry in enumerate(entries):
            image = entry.media
            if not self._should_defer_gpu_preprocessing([image]):
                eager.append(index)
                continue

            width, height = _get_image_dimensions(image)
            resize_config = navit_resize_config(
                width,
                height,
                config.patch_size,
                config.merge_kernel_size,
                config.in_patch_limit,
                config.patch_limit_on_one_side,
                config.fixed_output_tokens,
            )
            grid_thw = _grid_thw_from_resize_config(resize_config, config.patch_size)
            feature = copy_to_host(to_chw_uint8(image, resize_config)).contiguous()
            artifacts[index] = self._make_artifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                original_size=(width, height),
                resize_config=resize_config,
                grid_thw=grid_thw,
                feature=feature,
                deferred=KimiK3DeferredPreprocessing(
                    backend="gpu",
                    image_mean=list(config.image_mean),
                    image_std=list(config.image_std),
                    transparent_bg_config=config.transparent_bg_config,
                    resize_config=resize_config,
                ),
            )
        return artifacts, eager

    def _complete_artifacts(self, artifacts, entries, eager, features):
        """Fill the eager entries' artifacts in; return all in processor-input order."""
        for index, feature, size, resize_config, grid in zip(eager, *features):
            entry = entries[index]
            artifacts[index] = self._make_artifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                original_size=size,
                resize_config=resize_config,
                grid_thw=grid,
                feature=feature,
            )
        if any(artifact is None for artifact in artifacts):
            raise RuntimeError("Kimi-K3 artifact batch did not produce every image")
        return artifacts

    def compose_request(
        self,
        input_text,
        artifacts: list[KimiK3ImagePreprocessArtifact],
    ) -> MultimodalProcessorOutput:
        """Compose the current request from its prompt and ordered artifacts.

        ``prepare_media_artifacts`` has already returned one artifact for each
        processor input, either from the preprocess cache or from fresh
        preprocessing. This method expands the current prompt's image tokens
        and converts each artifact into its request-specific
        ``MultimodalDataItem`` with offsets, grid metadata, feature, and feature
        hash. It does not read raw media or access the preprocess cache.
        """
        # 1. rebuild prompt-specific tokens and offsets
        original_ids = (
            input_text
            if isinstance(input_text, (list, torch.Tensor))
            else _encode_k3_special_tokens(self._tokenizer, input_text)
        )
        input_ids = _expand_k3_image_prompt_token_ids(
            original_ids,
            self.mm_tokens.image_token_id,
            [artifact.resize_config.num_tokens for artifact in artifacts],
            [artifact.original_size for artifact in artifacts],
            self._tokenizer,
        ).flatten()
        offsets = self.get_mm_items_offset(input_ids, self.mm_tokens.image_token_id)
        if len(offsets) != len(artifacts):
            raise RuntimeError("Expected one Kimi-K3 image span for each image")

        # 2. build request-owned items from prompt-independent artifacts
        items = []
        for artifact, offset in zip(artifacts, offsets):
            model_specific_data = {
                "image_grid_thw": torch.tensor([artifact.grid_thw], dtype=torch.int64)
            }
            if artifact.deferred is not None:
                model_specific_data[DEFERRED_PREPROCESSING_KEY] = artifact.deferred
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=artifact.feature,
                offsets=[offset],
                model_specific_data=model_specific_data,
            )
            if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
                item.set_hash(artifact.feature_hash)
            else:
                item.set_identity(
                    kimi_image_identity(
                        artifact.artifact_key,
                        artifact.grid_thw,
                        checkpoint_retry=artifact.checkpoint_retry,
                    )
                )
            if self.keep_mm_features_on_device and item.feature is not None:
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
            items.append(item)

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.mm_tokens.image_token_id,
        )

    async def _process_mm_data_uncached(
        self, image_data, input_text, request_obj, **kwargs
    ):
        """Compatibility path for precomputed inputs and lightweight test stubs."""
        expected_image_count = len(image_data or [])
        placeholder_count = self.count_image_placeholders(
            input_text, self.mm_tokens.image_token_id
        )
        if placeholder_count is not None:
            base_output = await self.fast_load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                discard_alpha_channel=False,
                input_ids=input_text,
            )
        else:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                discard_alpha_channel=False,
            )
        if len(base_output.images) != expected_image_count:
            raise ValueError(
                "Kimi image placeholders must map one-to-one to image data: "
                f"expected {expected_image_count}, loaded {len(base_output.images)}"
            )
        if self._should_defer_gpu_preprocessing(base_output.images):
            return self._build_deferred_output(base_output)
        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(
            base_output,
            self.mm_tokens,
            sglang_original_input_ids=base_output.input_ids,
        )
        if self.keep_mm_features_on_device:
            for item in mm_items:
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
        )

    def kimi_content_config_digest(self, media) -> str:
        self._kimi_config_fingerprint()
        digest = (
            media.content_digest
            if isinstance(media, KimiLoadedImage)
            else snapshot_media(media).content_digest
        )
        return self._artifact_key(
            digest, media.image if isinstance(media, KimiLoadedImage) else media
        )

    async def _process_video_request(self, image_data, input_text, request_obj):
        if request_obj.mm_content_hashes:
            raise ValueError("Video requests do not support mm_content_hashes")
        if any(self._is_preprocessed_input(image) for image in image_data or []):
            raise ValueError("Video requests do not support preprocessed images")
        input_ids = (
            _encode_k3_special_tokens(self._tokenizer, input_text)
            if isinstance(input_text, str)
            else torch.as_tensor(input_text).flatten().tolist()
        )

        base_output = await self.fast_load_mm_data(
            prompt="",  # the prompt is spliced below from input_ids
            image_data=image_data,
            video_data=request_obj.video_data,
            multimodal_tokens=self.mm_tokens,
            discard_alpha_channel=False,
        )
        if not all(
            isinstance(video, VideoDecoderWrapper) for video in base_output.videos
        ):
            # Decoded frames and preprocessed videos carry no frame rate.
            raise ValueError("Video input must be a URL, file path or encoded bytes")
        # Videos need no processor clone, so they decode on the IO pool and do
        # not hold the processor workers that image requests wait on.
        loop = asyncio.get_running_loop()
        video_futures = [
            loop.run_in_executor(
                self.io_executor,
                _preprocess_k3_video,
                video,
                self.media_proc_cfg,
                self._processor.preprocess_config,
                self._pixel_values_dtype,
            )
            for video in base_output.videos
        ]
        try:
            if not base_output.images:
                image_features = ([], [], [], [])
            elif self.mm_processor_executor is None:
                image_features = await self._preprocess_inline(base_output.images)
            else:
                image_features = await self.mm_processor_executor.run(
                    self._prepare_image_features, base_output.images
                )
            videos = await asyncio.gather(*video_futures)
        except BaseException:
            # A failed or cancelled request must not keep decoding its videos.
            for future in video_futures:
                future.cancel()
            raise

        pad_id = self.mm_tokens.image_token_id
        images = [
            (
                _expand_k3_image_prompt_token_ids(
                    [pad_id],
                    pad_id,
                    [resize_config["num_tokens"]],
                    [size],
                    self._tokenizer,
                )
                .flatten()
                .tolist(),
                [(feature, grid)],
            )
            for feature, size, resize_config, grid in zip(*image_features)
        ]
        videos = [
            (
                _k3_video_prompt_ids(
                    self._tokenizer, size, timestamps, chunk_tokens, pad_id
                ),
                chunks,
            )
            for size, timestamps, chunk_tokens, chunks in videos
        ]
        input_ids, features = _splice_k3_media(
            input_ids,
            image_token_id=pad_id,
            video_slot_token_id=self.video_slot_token_id,
            images=images,
            videos=videos,
        )
        offsets = self.get_mm_items_offset(torch.tensor(input_ids), pad_id)
        if len(offsets) != len(features):
            raise RuntimeError("Expected one Kimi-K3 media span per image or chunk")
        items = []
        for (feature, grid_thw), offset in zip(features, offsets):
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=feature,
                offsets=[offset],
                model_specific_data={
                    "image_grid_thw": torch.tensor([grid_thw], dtype=torch.int64)
                },
            )
            if feature.is_cuda and self.keep_mm_features_on_device:
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
            items.append(item)
        # Host-side video chunks are hashed on the hash pool, not the event loop.
        await self.hash_executor.set_pad_values(items)
        self._precompute_hashes_before_cpu_transfer(items)
        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=pad_id,
        )

    def _prepare_image_features(
        self, images, *, processor=None, allow_gpu=True, retry_on_cpu=True, cast=True
    ):
        processor = processor or self._processor
        with self._on_base_gpu() if allow_gpu and images else nullcontext():
            features, *rest = processor.prepare_image_features(
                unwrap_kimi_images(images),
                allow_gpu=allow_gpu,
                retry_on_cpu=retry_on_cpu,
            )
        if cast:
            features = [self._cast_pixel_values(feature) for feature in features]
        return features, *rest

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        if self.mm_processor_executor is not None:
            return await super()._run_preprocess_and_build_artifact_batch(entries)
        artifacts, eager = self._stage_deferred_artifacts(entries)
        # Each artifact casts its feature and moves it to the host before the next
        # one is cast, so the GPU never holds every cast copy at once.
        features = await self._preprocess_inline(
            [entries[index].media for index in eager], cast=False
        )
        return self._complete_artifacts(artifacts, entries, eager, features)

    async def _preprocess_inline(self, images, *, cast=True):
        try:
            return self._prepare_image_features(images, retry_on_cpu=False, cast=cast)
        except RuntimeError as error:
            if not is_cuda_out_of_memory(error):
                raise
        # Outside the except block, whose traceback pins the failed attempt's tensors.
        logger.warning("Kimi-K3 preprocessing ran out of GPU memory; retrying on CPU")
        platforms.current_platform.empty_cache()
        # The CPU redo takes seconds; on the event loop it would stall every stream.
        return await asyncio.get_running_loop().run_in_executor(
            _CPU_REDO_POOL,
            functools.partial(
                self._prepare_image_features, images, allow_gpu=False, cast=cast
            ),
        )

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes, Dict]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        if kwargs.get("audio_data"):
            raise ValueError("Kimi-K3 supports image and video input only")
        self.reject_caller_image_identity(image_data, request_obj)
        if request_obj.video_data:
            return await self._process_video_request(
                image_data, input_text, request_obj
            )

        expected_image_count = len(image_data or [])
        placeholder_count = self.count_image_placeholders(
            input_text, self.mm_tokens.image_token_id
        )
        if placeholder_count is not None:
            if placeholder_count != expected_image_count:
                raise ValueError(
                    "Kimi image placeholders must map one-to-one to image data: "
                    f"expected {expected_image_count}, found {placeholder_count} token(s)"
                )
        if (
            any(self._is_preprocessed_input(item) for item in image_data)
            or not self.mm_preprocess_cache.enabled
        ):
            # 1. keep preprocessed inputs and cache-off requests on the legacy path
            return await self._process_mm_data_uncached(
                image_data, input_text, request_obj, **kwargs
            )

        # 2. resolve per-image artifacts before composing the current prompt
        artifacts = await self.prepare_media_artifacts(
            image_data,
            content_hashes=request_obj.mm_content_hashes,
        )
        return self.compose_request(input_text, artifacts)

    def get_mm_data(self, prompt, embeddings, **kwargs):
        img_grid_thw = kwargs.get("img_grid_thw", None)
        output = self._build_kimi_mm_data_from_grids(
            prompt=prompt,
            embeddings=embeddings,
            image_token_id=self.mm_tokens.image_token_id,
            img_grid_thw=img_grid_thw,
        )
        image_sizes = kwargs.get("original_image_sizes")
        if image_sizes is None:
            return output

        counts = [self._num_image_tokens_from_grid(grid) for grid in img_grid_thw]
        if len(image_sizes) != len(counts):
            raise ValueError(
                "Expected one original image size for each K3 encoder grid."
            )
        output.input_ids = (
            _expand_k3_image_prompt_token_ids(
                prompt,
                self.mm_tokens.image_token_id,
                counts,
                [tuple(size) for size in image_sizes],
                self._tokenizer,
            )
            .flatten()
            .tolist()
        )

        search_start = 0
        for item, count in zip(output.mm_items, counts):
            start = output.input_ids.index(self.mm_tokens.image_token_id, search_start)
            item.offsets = [(start, start + count - 1)]
            search_start = start + count
        return output
