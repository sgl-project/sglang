import asyncio
import json
import math
from concurrent.futures import Future
from copy import deepcopy
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import ProcessorMixin

from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.glm4v import Glm4vForConditionalGeneration
from sglang.srt.models.glm4v_moe import Glm4vMoeForConditionalGeneration
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.media_artifacts.base import (
    ImagePreprocessArtifact,
    MediaArtifactInput,
    build_image_artifact,
)
from sglang.srt.multimodal.media_budget import cpu_only_media_tasks, worker_result
from sglang.srt.multimodal.media_io import GLM_MEDIA_CONFIG_KEYS
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.utils import is_cuda, print_warning_once
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

try:
    from sglang.srt.models.glm_ocr import GlmOcrForConditionalGeneration
except ImportError:
    GlmOcrForConditionalGeneration = None

try:
    from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
except ImportError:
    Glm5NextForConditionalGeneration = None

_is_cuda = is_cuda()

GLM_VIDEO_DEFAULT_FPS = 2.0
GLM_VIDEO_DEFAULT_MAX_FRAMES = 2048
GLM_VIDEO_PATCH_SIZE = 14
GLM_VIDEO_MERGE_SIZE = 2
GLM_VIDEO_PATCH_EXPAND_FACTOR = 4
GLM_VIDEO_FRAME_PIXELS_PER_TOKEN = (GLM_VIDEO_PATCH_SIZE * GLM_VIDEO_MERGE_SIZE) ** 2


def _glm_video_metadata(total_num_frames, fps, duration, frames_indices):
    return {
        "total_num_frames": int(total_num_frames),
        "fps": float(fps),
        "duration": float(duration),
        "video_backend": "sglang",
        "frames_indices": list(frames_indices),
    }


def _glm_item_config(item):
    config = dict(getattr(item, "preprocess_kwargs", None) or {})
    if isinstance(item, dict):
        config.update(item.get("preprocess_kwargs") or {})
        config.update(
            {
                key: item[key]
                for key in GLM_MEDIA_CONFIG_KEYS
                if item.get(key) is not None
            }
        )
    return {
        key: config[key] for key in GLM_MEDIA_CONFIG_KEYS if config.get(key) is not None
    }


def split_glm_video_items(mm_data):
    if mm_data is None:
        return None, []
    items = mm_data if isinstance(mm_data, (list, tuple)) else [mm_data]
    urls, configs = [], []
    for item in items:
        if isinstance(item, dict) and "format" not in item and "url" in item:
            urls.append(item["url"])
        elif hasattr(item, "url") and hasattr(item, "preprocess_kwargs"):
            urls.append(item.url)
        else:
            urls.append(item)
        configs.append(_glm_item_config(item))
    return urls, configs


def glm_budget_kwargs(processor, user_max_image_tokens=None, count=1, split=False):
    if processor is None:
        return None
    default_max = getattr(processor, "max_image_tokens", None)
    if not default_max:
        return None

    if user_max_image_tokens is not None:
        budget = int(user_max_image_tokens)
    elif split:
        budget = int(default_max)
    else:
        return None

    count = max(int(count or 1), 1)
    effective = max(1, budget // count if split and count > 1 else budget)
    if effective == default_max and user_max_image_tokens is None:
        return None
    return {"max_image_tokens": effective}


def glm_max_image_tokens_from_configs(configs):
    values = [
        int(config["max_image_tokens"])
        for config in configs or []
        if isinstance(config, dict) and config.get("max_image_tokens") is not None
    ]
    return min(values) if values else None


def glm_processor_video_config(processor):
    if processor is None:
        return {}
    config = {
        key: value
        for key in GLM_MEDIA_CONFIG_KEYS
        if (value := getattr(processor, key, None)) is not None
    }
    if (max_duration := getattr(processor, "max_duration", None) or 0) > 0:
        config["_max_duration"] = max_duration
    budget = _glm_processor_resize_budget(processor)
    if budget is not None:
        config["_presize_budget"] = budget
    return config


def _glm_processor_resize_budget(processor):
    """Use token limits because Glm5NextVideoProcessor.size.longest_edge is only a sentinel."""
    max_image_tokens = getattr(processor, "max_image_tokens", None)
    if not max_image_tokens:
        return None
    patch_size = getattr(processor, "patch_size", None) or GLM_VIDEO_PATCH_SIZE
    merge_size = getattr(processor, "merge_size", None) or GLM_VIDEO_MERGE_SIZE
    expand_factor = getattr(processor, "patch_expand_factor", None) or 1
    temporal_factor = getattr(processor, "temporal_patch_size", None) or 2
    pixels_per_token = int(temporal_factor * (patch_size * merge_size) ** 2)
    return {
        "factor": int(patch_size * merge_size * expand_factor),
        "temporal_factor": int(temporal_factor),
        "pixels_per_token": pixels_per_token,
        "min_pixels": int(getattr(processor, "min_image_tokens", None) or 0)
        * pixels_per_token,
        "max_pixels": int(max_image_tokens) * pixels_per_token,
        "resize_mode": getattr(processor, "resize_mode", None) or "resize",
    }


def _glm_effective_presize_budget(video_config, effective_max_image_tokens):
    budget = video_config.get("_presize_budget") if video_config else None
    if not budget or effective_max_image_tokens is None:
        return video_config
    config = dict(video_config)
    config["_presize_budget"] = {
        **budget,
        "max_pixels": int(effective_max_image_tokens) * budget["pixels_per_token"],
    }
    return config


def _glm_video_budget_ceiling(defaults, key):
    if defaults.get(key) is not None:
        return defaults[key]
    if key == "fps":
        return GLM_VIDEO_DEFAULT_FPS
    if key == "max_frames":
        # HF samplers without max_frames (GLM-4.1V/4.6V) stop at max_duration * fps.
        if max_duration := defaults.get("_max_duration"):
            return int(max_duration * defaults.get("fps", GLM_VIDEO_DEFAULT_FPS))
        return GLM_VIDEO_DEFAULT_MAX_FRAMES
    return None


def _clamp_glm_video_request_config(defaults, request):
    """Let request knobs lower the deployment budget, never raise it.

    Omitted keys stay unset so an injected max_frames does not bypass the HF sampler.
    """
    merged = {**defaults, **request}
    if defaults.get("max_tokens_per_frame") is not None:
        merged["_server_max_tokens_per_frame"] = True
    for key in GLM_MEDIA_CONFIG_KEYS:
        if key not in request:
            continue
        number = float if key == "fps" else int
        try:
            value = number(request[key])
            valid = value > 0 and (number is int or math.isfinite(value))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"GLM video {key} must be a positive finite number")
        ceiling = _glm_video_budget_ceiling(defaults, key)
        if ceiling is not None and value > number(ceiling):
            print_warning_once(
                f"GLM video request {key} is clamped to the deployment limit "
                f"{ceiling}; raise it with --mm-process-config."
            )
            value = number(ceiling)
        merged[key] = value
    return merged


def _glm_video_config_for_decode(video_config, frame_count):
    """Drop a request per-frame cap whose total pixels exceed the shared presize budget.

    ``frame_count`` is the full clip, not a DP shard. A server-configured cap stays.
    """
    config = dict(video_config or {})
    cap = config.get("max_tokens_per_frame")
    budget = config.get("_presize_budget")
    if cap is None or not budget or config.get("_server_max_tokens_per_frame"):
        return config
    # Per-frame resize counts 28x28 px per token; presize max_pixels spans all frames.
    frame_pixels = int(cap) * GLM_VIDEO_FRAME_PIXELS_PER_TOKEN
    if frame_pixels * int(frame_count) > budget["max_pixels"]:
        config.pop("max_tokens_per_frame", None)
    return config


def _merge_glm_video_configs(default_config, item_configs):
    defaults = dict(default_config or {})
    return [
        _clamp_glm_video_request_config(defaults, dict(config or {}))
        for config in item_configs
    ]


def _hf_sample_frame_indices(
    video_processor, total_frames, fps, duration, video_config
):
    """Sample indices with the model's own HF processor so behavior tracks the pinned transformers."""
    if video_config.get("max_frames") is not None:
        return None
    sample_frames = getattr(video_processor, "sample_frames", None)
    if sample_frames is None:
        return None
    try:
        from transformers.video_utils import VideoMetadata
    except ImportError:
        return None
    metadata = VideoMetadata(
        total_num_frames=int(total_frames),
        fps=float(fps),
        duration=float(duration),
    )
    indices = sample_frames(metadata, fps=video_config.get("fps"))
    return [int(index) for index in indices]


def glm_sample_frame_indices(
    total_frames,
    fps,
    duration,
    *,
    target_fps=None,
    max_frame_count=None,
):
    """Fallback sampler for processors without sample_frames or when max_frames is requested."""
    if total_frames <= 0:
        return []
    target_fps = GLM_VIDEO_DEFAULT_FPS if target_fps is None else float(target_fps)
    max_frame_count = (
        GLM_VIDEO_DEFAULT_MAX_FRAMES
        if max_frame_count is None
        else int(max_frame_count)
    )
    if target_fps <= 0 or max_frame_count <= 0:
        return []

    max_frame_idx = total_frames - 1
    if not duration:
        duration = round(max_frame_idx / fps) + 1 if fps else 0
    extract_t = min(int(duration * target_fps), int(max_frame_count))
    extract_t = max(1, extract_t)

    if fps:
        duration_per_frame = 1 / fps
        timestamps = [index * duration_per_frame for index in range(total_frames)]
        max_second = int(duration)
        indices = []
        current_second = 0.0
        interval = 1 / target_fps
        for frame_index, timestamp in enumerate(timestamps):
            if timestamp >= current_second:
                current_second += interval
                indices.append(frame_index)
                if current_second >= max_second:
                    break
    else:
        indices = []

    if len(indices) < extract_t:
        start = indices[0] if indices else 0
        end = indices[-1] if indices else max(total_frames - 1, 0)
        indices = np.linspace(start, end, extract_t, dtype=int).tolist()
    elif len(indices) > extract_t:
        indices = np.linspace(0, total_frames - 1, extract_t, dtype=int).tolist()

    seen = set()
    unique_indices = []
    for index in indices:
        index = int(index)
        if index not in seen:
            seen.add(index)
            unique_indices.append(index)
    if len(unique_indices) & 1:
        unique_indices.append(unique_indices[-1])
    return unique_indices


def _resize_frames_to_max_tokens(frames, max_tokens_per_frame):
    import torchvision.transforms.functional as TF

    if not isinstance(frames, torch.Tensor):
        frames = torch.from_numpy(np.asarray(frames))
    nchw = frames.permute(0, 3, 1, 2)
    _, _, height, width = nchw.shape
    pixels_per_token = GLM_VIDEO_FRAME_PIXELS_PER_TOKEN
    factor = GLM_VIDEO_PATCH_SIZE * GLM_VIDEO_MERGE_SIZE * GLM_VIDEO_PATCH_EXPAND_FACTOR
    max_pixels = max(
        int(max_tokens_per_frame) * pixels_per_token,
        factor * factor,
    )
    resized_height = max(factor, round(height / factor) * factor)
    resized_width = max(factor, round(width / factor) * factor)
    if resized_height * resized_width > max_pixels:
        scale = math.sqrt((height * width) / max_pixels)
        resized_height = max(factor, math.floor(height / scale / factor) * factor)
        resized_width = max(factor, math.floor(width / scale / factor) * factor)
    if (resized_height, resized_width) != (height, width):
        nchw = TF.resize(
            nchw,
            [resized_height, resized_width],
            interpolation=TF.InterpolationMode.BICUBIC,
            antialias=True,
        )
    return nchw.permute(0, 2, 3, 1).contiguous()


def preprocess_video_frames_sync(frame_list: List[dict]):
    total_num_frames = len(frame_list)
    if total_num_frames == 0:
        raise ValueError("GLM video frame list must not be empty")
    duration = 0.0
    if frame_list[0].get("detail") is not None:
        details = json.loads(frame_list[0]["detail"])
        duration = float(details.get("video_duration", 0))
    if duration == 0:
        base_ts = float(frame_list[0].get("timestamp", 0) or 0)
        duration = float(frame_list[-1].get("timestamp", base_ts) or base_ts) - base_ts
    images = [frame["frame_image"] for frame in frame_list]
    if isinstance(images[0], torch.Tensor):
        images = torch.stack(images).permute(0, 2, 3, 1).contiguous()
    else:
        images = [np.asarray(image) for image in images]
    fps = total_num_frames / duration if duration else 0
    return images, _glm_video_metadata(
        total_num_frames, fps, duration, range(total_num_frames)
    )


GLM_VIDEO_PRE_RESIZE_CHUNK = 64


def _vendor_smart_resize_canvas(
    num_frames, height, width, *, temporal_factor, factor, min_pixels, max_pixels
):
    """Replica of the vendor Glm5Next smart_resize (align-ceil + budget search)."""

    def align(value):
        return math.ceil(value / factor) * factor

    def fit_within_budget(aligned_frames):
        low, high = 1, height
        best_height, best_width = factor, factor
        while low <= high:
            content_height = (low + high) // 2
            content_width = max(1, math.floor(width * content_height / height))
            candidate_height = align(content_height)
            candidate_width = align(content_width)
            if aligned_frames * candidate_height * candidate_width <= max_pixels:
                best_height, best_width = candidate_height, candidate_width
                low = content_height + 1
            else:
                high = content_height - 1
        return best_height, best_width

    aligned_frames = max(
        temporal_factor, round(num_frames / temporal_factor) * temporal_factor
    )
    canvas_height, canvas_width = align(height), align(width)
    if aligned_frames * canvas_height * canvas_width > max_pixels:
        canvas_height, canvas_width = fit_within_budget(aligned_frames)
    elif aligned_frames * canvas_height * canvas_width < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        canvas_height = align(max(1, math.ceil(height * scale)))
        canvas_width = align(max(1, math.ceil(width * scale)))
        if aligned_frames * canvas_height * canvas_width > max_pixels:
            canvas_height, canvas_width = fit_within_budget(aligned_frames)
    return canvas_height, canvas_width


def _pre_resize_frames_for_processor(
    frames,
    *,
    factor,
    temporal_factor,
    pixels_per_token,
    min_pixels,
    max_pixels,
    resize_mode,
):
    """Pre-resize in chunks to avoid HF's native-resolution float32 intermediate while preserving its output grid."""
    import torchvision.transforms.functional as TF

    if not isinstance(frames, torch.Tensor):
        frames = torch.from_numpy(np.asarray(frames))
    nchw = frames.permute(0, 3, 1, 2)
    num_frames, _, height, width = nchw.shape
    canvas_height, canvas_width = _vendor_smart_resize_canvas(
        num_frames,
        height,
        width,
        temporal_factor=temporal_factor,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    if resize_mode == "resize":
        content_height, content_width = canvas_height, canvas_width
    else:
        scale = min(canvas_height / height, canvas_width / width)
        if num_frames * height * width >= min_pixels:
            scale = min(1.0, scale)
        content_height = max(1, min(canvas_height, math.floor(height * scale)))
        content_width = max(1, min(canvas_width, math.floor(width * scale)))
    if (content_height, content_width) != (height, width):
        nchw = torch.cat(
            [
                TF.resize(
                    chunk,
                    [content_height, content_width],
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True,
                )
                for chunk in nchw.split(GLM_VIDEO_PRE_RESIZE_CHUNK)
            ]
        )
    if (content_height, content_width) != (canvas_height, canvas_width):
        nchw = torch.nn.functional.pad(
            nchw, (0, canvas_width - content_width, 0, canvas_height - content_height)
        )
    return nchw.permute(0, 2, 3, 1).contiguous()


def glm_decode_frames_at(vr, indices, video_config=None, budget_frame_count=None):
    """Decode ``indices`` and resize under the shared token budget."""
    indices = list(indices)
    if not indices:
        return None
    if budget_frame_count is None:
        budget_frame_count = len(indices)
    video_config = _glm_video_config_for_decode(video_config, budget_frame_count)
    if hasattr(vr, "get_frames_as_tensor"):
        frames = vr.get_frames_as_tensor(indices)
    else:
        frames = vr.get_frames_at(indices)
    max_tokens_per_frame = video_config.get("max_tokens_per_frame")
    if max_tokens_per_frame is not None:
        frames = _resize_frames_to_max_tokens(frames, max_tokens_per_frame)
    elif budget := video_config.get("_presize_budget"):
        frames = _pre_resize_frames_for_processor(frames, **budget)
    return frames


def glm_sample_and_decode_sync(vr, video_config=None, video_processor=None):
    video_config = video_config or {}
    fps = vr.avg_fps
    if not fps or fps <= 0:
        raise ValueError(f"Cannot determine video fps (avg_fps={fps!r})")
    duration = len(vr) / fps
    indices = _hf_sample_frame_indices(
        video_processor, len(vr), fps, duration, video_config
    )
    if indices is None:
        indices = glm_sample_frame_indices(
            len(vr),
            fps,
            duration,
            target_fps=video_config.get("fps"),
            max_frame_count=video_config.get("max_frames"),
        )
    if not indices:
        raise ValueError("Video frame sampling produced no frames")
    frames = glm_decode_frames_at(vr, indices, video_config)
    return frames, _glm_video_metadata(len(vr), fps, duration, indices)


def _passthrough_video_metadata(video, video_config):
    num_frames = video.shape[0] if hasattr(video, "shape") else len(video)
    fps = float(video_config.get("fps") or GLM_VIDEO_DEFAULT_FPS)
    return _glm_video_metadata(num_frames, fps, num_frames / fps, range(num_frames))


def _glm4v_uses_mrope(hf_config) -> bool:
    """Match ``ModelConfig.model_is_mrope`` so processor and runner stay aligned."""
    text_config = getattr(hf_config, "text_config", None) or hf_config
    rope_cfg = getattr(text_config, "rope_parameters", None) or getattr(
        text_config, "rope_scaling", None
    )
    return isinstance(rope_cfg, dict) and "mrope_section" in rope_cfg


class Glm4vImageProcessor(SGLangBaseProcessor):
    uses_preprocess_cache = True
    pixel_values_in_model_dtype = True
    smart_rgb_conversion = True
    generates_input_ids_from_raw_prompt = True
    video_preprocessing_device = "cpu"
    models = [
        m
        for m in [
            Glm4vForConditionalGeneration,
            Glm4vMoeForConditionalGeneration,
            Glm5NextForConditionalGeneration,
            GlmOcrForConditionalGeneration,
        ]
        if m is not None
    ]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        if (
            _is_cuda
            and not self.disable_fast_image_processor
            and isinstance(_processor, ProcessorMixin)
        ):
            self._processor = with_exact_gpu_image_preprocess(_processor)
            self._refresh_processor_fingerprint()
        # Image prompts are encoded in io threads, on a copy:
        # other threads change `_tokenizer`'s padding between their own calls.
        self._image_prompt_tokenizer = deepcopy(self._tokenizer)

        # GLM-V specific tokens
        self.IMAGE_TOKEN = "<|image|>"
        self.VIDEO_TOKEN = "<|video|>"

        # Token IDs
        self.IM_TOKEN_ID = hf_config.image_token_id
        self.VIDEO_TOKEN_ID = hf_config.video_token_id
        self.IMAGE_START_TOKEN_ID = hf_config.image_start_token_id
        self.IMAGE_END_TOKEN_ID = hf_config.image_end_token_id
        self.VIDEO_START_TOKEN_ID = hf_config.video_start_token_id
        self.VIDEO_END_TOKEN_ID = hf_config.video_end_token_id
        self.IM_START_TOKEN_ID = self.IMAGE_START_TOKEN_ID
        self.IM_END_TOKEN_ID = self.IMAGE_END_TOKEN_ID

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.IMAGE_TOKEN,
            image_token_id=self.IM_TOKEN_ID,
            video_token=self.VIDEO_TOKEN,
            # Note: For GLM4v videos, it uses the video token before tokenization but uses image token after tokenization
            video_token_id=self.IM_TOKEN_ID,
        ).build(_processor)

    def get_mm_item_offsets(
        self,
        input_ids: torch.Tensor,
        mm_tokens: MultimodalSpecialTokens,
        modality: Modality,
    ) -> List[Tuple[int, int]]:
        """Disambiguate image and video spans sharing ``IM_TOKEN_ID``."""
        if (
            modality not in (Modality.IMAGE, Modality.VIDEO)
            or mm_tokens.image_token_id != mm_tokens.video_token_id
        ):
            return super().get_mm_item_offsets(input_ids, mm_tokens, modality)

        all_offsets = self.get_mm_items_offset(input_ids, self.IM_TOKEN_ID)
        video_ranges = self.get_mm_items_offset_by_pair(
            input_ids,
            self.VIDEO_START_TOKEN_ID,
            self.VIDEO_END_TOKEN_ID,
        )

        def is_video_offset(offset: Tuple[int, int]) -> bool:
            start, end = offset
            return any(
                video_start <= start and end <= video_end
                for video_start, video_end in video_ranges
            )

        if modality == Modality.VIDEO:
            return [offset for offset in all_offsets if is_video_offset(offset)]
        return [offset for offset in all_offsets if not is_video_offset(offset)]

    def _encode_image_prompt(self, input_text: str) -> list[int]:
        return self._image_prompt_tokenizer.encode(
            input_text,
            add_special_tokens=not self._prompt_starts_with_added_bos(
                tokenizer=self._image_prompt_tokenizer, input_text=input_text
            ),
        )

    def _call_processor(self, processor, input_text, processor_device, kwargs) -> dict:
        kwargs = dict(kwargs)
        prompt_ids_future: Optional[Future] = kwargs.pop("prompt_ids_future", None)
        if prompt_ids_future is None or "images" not in kwargs or "videos" in kwargs:
            return super()._call_processor(
                processor, input_text, processor_device, kwargs
            )
        image_kwargs = dict(kwargs.get("images_kwargs", {}))
        if "device" in kwargs:
            image_kwargs["device"] = kwargs["device"]
        with self._temporary_fast_processor_cuda_pool(processor_device):
            result = processor.image_processor(
                images=kwargs["images"], return_tensors="pt", **image_kwargs
            )
            self._move_processor_output_to_cpu(result)
        # HF tokenizes the text with the image token repeated once per merged patch;
        # it is a special token, so repeating it in the prompt's ids gives equal ids.
        merge_length = processor.image_processor.merge_size**2
        counts = (result["image_grid_thw"].prod(-1) // merge_length).tolist()
        try:
            input_ids = self._expand_input_ids(
                original_ids=prompt_ids_future.result(),
                counts=counts,
                placeholder_token_id=self.mm_tokens.image_token_id,
            )
        except ValueError:
            return super()._call_processor(
                processor, input_text, processor_device, kwargs
            )
        result["input_ids"] = torch.tensor([input_ids], dtype=torch.long)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        return result

    def compute_mrope_positions(self, input_ids, mm_items):
        if not _glm4v_uses_mrope(self.hf_config):
            return None, None

        image_grid_thw = None
        video_grid_thw = None
        for item in mm_items:
            if "image_grid_thw" in item.model_specific_data:
                image_grid_thw = item.model_specific_data["image_grid_thw"]
            if "video_grid_thw" in item.model_specific_data:
                video_grid_thw = item.model_specific_data["video_grid_thw"]

        import torch

        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids_tensor)
        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index_glm4v(
            input_ids=input_ids_tensor,
            hf_config=self.hf_config,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        return mrope_positions.squeeze(1), mrope_position_delta

    def prepare_artifact_batch(
        self,
        entries: List[MediaArtifactInput],
        *,
        processor=None,
    ) -> List[ImagePreprocessArtifact]:
        """Preprocess GLM-4V/4.6V/5.3-Flash/OCR image misses into cacheable artifacts."""
        if not entries:
            return []
        processor, _ = self._resolve_processor(processor)
        images = [entry.media for entry in entries]
        image_kwargs = dict(self.image_config or {})
        processor_device = self._processor_call_device(processor, has_videos=False)

        def run_images(device: Optional[str]):
            run_kwargs = (
                {**image_kwargs, "device": device}
                if device is not None
                else image_kwargs
            )
            result = processor.image_processor(
                images=images, return_tensors="pt", **run_kwargs
            )
            self._move_processor_output_to_cpu(result)
            return result

        result, retried_on_cpu = self._run_with_gpu_oom_cpu_fallback(
            run_images,
            processor_device=processor_device,
            num_images=len(images),
        )
        pixel_values = self._cast_pixel_values(result["pixel_values"])
        image_grid_thw = torch.as_tensor(result["image_grid_thw"], dtype=torch.long)
        if image_grid_thw.ndim != 2 or image_grid_thw.shape != (len(entries), 3):
            raise ValueError(
                "GLM-4V image processor returned an invalid image_grid_thw shape: "
                f"{tuple(image_grid_thw.shape)}"
            )
        feature_lengths = image_grid_thw.prod(dim=1).tolist()
        if sum(feature_lengths) != pixel_values.shape[0]:
            raise ValueError(
                "GLM-4V image processor feature count does not match image grids: "
                f"{pixel_values.shape[0]} != {sum(feature_lengths)}"
            )
        merge_length = processor.image_processor.merge_size**2
        max_cache_bytes = self.mm_preprocess_cache.max_size_bytes
        return [
            build_image_artifact(
                entry,
                [(part, {"image_grid_thw": grid.unsqueeze(0)}, 1)],
                max_cache_size_bytes=max_cache_bytes,
                num_image_tokens=int(grid.prod().item()) // merge_length,
                cacheable=not retried_on_cpu,
            )
            for entry, part, grid in zip(
                entries, pixel_values.split(feature_lengths), image_grid_thw
            )
        ]

    def _prompt_matches_cached_image_request(
        self, input_text: Union[str, list], num_images: int
    ) -> bool:
        if isinstance(input_text, str):
            return (
                self.VIDEO_TOKEN not in input_text
                and input_text.count(self.IMAGE_TOKEN) == num_images
            )
        return (
            self.VIDEO_TOKEN_ID not in input_text
            and self.VIDEO_START_TOKEN_ID not in input_text
            and input_text.count(self.IM_TOKEN_ID) == num_images
        )

    async def _process_cached_images(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
    ) -> Optional[MultimodalProcessorOutput]:
        """Serve image-only GLM requests from the preprocess cache with parallel prompt tokenization."""
        self.validate_mm_data(image_data=image_data)
        prompt_ids_future: Optional[Future] = None
        if isinstance(input_text, str):
            with cpu_only_media_tasks():
                prompt_ids_future = self.io_executor.submit(
                    self._encode_image_prompt, input_text
                )
        try:
            content_hashes = self._resolve_request_content_hashes(
                image_data,
                request_obj.mm_content_hashes
                if isinstance(request_obj, GenerateReqInput)
                else None,
            )
            artifacts = await self.prepare_media_artifacts(
                image_data,
                content_hashes=content_hashes,
                modality=Modality.IMAGE,
            )
        except BaseException:
            if prompt_ids_future is not None:
                prompt_ids_future.cancel()
            raise

        prompt_ids = (
            await worker_result(prompt_ids_future)
            if prompt_ids_future is not None
            else list(input_text)
        )
        placeholder_id = self.mm_tokens.image_token_id
        counts = [artifact.num_image_tokens for artifact in artifacts]
        if (
            placeholder_id is None
            or any(count is None for count in counts)
            or self.VIDEO_TOKEN_ID in prompt_ids
            or self.VIDEO_START_TOKEN_ID in prompt_ids
            or prompt_ids.count(placeholder_id) != len(counts)
        ):
            return None

        expanded_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        count_iter = iter(counts)
        for token_id in prompt_ids:
            if token_id != placeholder_id:
                expanded_ids.append(token_id)
                continue
            num_tokens = next(count_iter)
            start = len(expanded_ids)
            expanded_ids.extend([placeholder_id] * num_tokens)
            offsets.append((start, len(expanded_ids) - 1))

        mm_items = self._finalize_cached_image_items(artifacts, offsets)

        if _glm4v_uses_mrope(self.hf_config):
            input_ids_tensor = torch.tensor(expanded_ids, dtype=torch.long)
            image_grid_thw = torch.cat(
                [
                    artifact.items[0].model_specific_data["image_grid_thw"]
                    for artifact in artifacts
                ],
                dim=0,
            )
            mrope_positions, mrope_position_delta = (
                MRotaryEmbedding.get_rope_index_glm4v(
                    input_ids=input_ids_tensor.unsqueeze(0),
                    hf_config=self.hf_config,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=None,
                    attention_mask=torch.ones((1, len(expanded_ids)), dtype=torch.long),
                )
            )
            mrope_positions = mrope_positions.squeeze(1)
        else:
            mrope_positions = None
            mrope_position_delta = None

        return MultimodalProcessorOutput(
            input_ids=expanded_ids,
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        # Bare base64 video must use SGLang's decoder because HF treats it as a path-like string.
        video_urls, video_configs = split_glm_video_items(request_obj.video_data)
        if (
            image_data
            and not video_urls
            and self.mm_preprocess_cache is not None
            and self.mm_preprocess_cache.enabled
            and isinstance(input_text, (str, list))
            and self._prompt_matches_cached_image_request(input_text, len(image_data))
            and not any(
                item is None or self._is_preprocessed_input(item) for item in image_data
            )
        ):
            cached_output = await self._process_cached_images(
                image_data, input_text, request_obj
            )
            if cached_output is not None:
                return cached_output
        video_processor = getattr(self._processor, "video_processor", None)
        default_video_config = glm_processor_video_config(video_processor)
        default_video_config.update(self.video_config)
        video_configs = _merge_glm_video_configs(default_video_config, video_configs)

        # A multi-turn prompt takes tens of milliseconds to tokenize;
        # do it in a thread while the images are loaded and preprocessed.
        prompt_ids_future = None
        if (
            image_data
            and not video_urls
            and isinstance(input_text, str)
            and not any(self._is_preprocessed_input(item) for item in image_data)
        ):
            with cpu_only_media_tasks():
                prompt_ids_future = self.io_executor.submit(
                    self._encode_image_prompt, input_text
                )
        try:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                video_data=video_urls,
                multimodal_tokens=self.mm_tokens,
            )
            num_images = sum(item is not None for item in image_data or [])
            if num_images and not base_output.images:
                raise ValueError(
                    f"Received {num_images} image(s), but the prompt has no "
                    f"{self.IMAGE_TOKEN} placeholder. Check the chat template or "
                    "input token IDs."
                )
        except BaseException:
            # A failed or cancelled request must not keep its tokenization queued.
            if prompt_ids_future is not None:
                prompt_ids_future.cancel()
            raise

        video_metadata = None
        videos_kwargs = None
        if base_output.videos and not isinstance(base_output.videos[0], dict):
            videos_kwargs = glm_budget_kwargs(
                video_processor,
                user_max_image_tokens=glm_max_image_tokens_from_configs(video_configs),
                count=len(base_output.videos),
                split=True,
            )
            effective_max_image_tokens = (videos_kwargs or {}).get("max_image_tokens")
            loop = asyncio.get_running_loop()
            decode_tasks = []
            for index, video in enumerate(base_output.videos):
                video_config = _glm_effective_presize_budget(
                    video_configs[index] if index < len(video_configs) else {},
                    effective_max_image_tokens,
                )
                if isinstance(video, VideoDecoderWrapper):
                    decode_tasks.append(
                        loop.run_in_executor(
                            self.io_executor,
                            glm_sample_and_decode_sync,
                            video,
                            video_config,
                            video_processor,
                        )
                    )
                elif isinstance(video, list) and (
                    not video or isinstance(video[0], dict)
                ):
                    decode_tasks.append(
                        loop.run_in_executor(
                            self.io_executor, preprocess_video_frames_sync, video
                        )
                    )
                else:
                    decode_tasks.append(
                        asyncio.sleep(
                            0,
                            result=(
                                video,
                                _passthrough_video_metadata(video, video_config),
                            ),
                        )
                    )

            try:
                videos_processed = await asyncio.gather(*decode_tasks)
            finally:
                for video in base_output.videos:
                    close = getattr(video, "close", None)
                    if callable(close):
                        close()
            base_output.videos, metadata = map(list, zip(*videos_processed))
            if metadata and all(item is not None for item in metadata):
                video_metadata = metadata

        combine_kwargs = {}
        if video_metadata is not None:
            # Skip HF resampling because these frames already carry their original indices.
            combine_kwargs["video_metadata"] = video_metadata
            combine_kwargs["do_sample_frames"] = False
            processor_video_config = {
                key: value
                for key, value in self.video_config.items()
                if key not in {"fps", "max_frames", "max_tokens_per_frame"}
            }
            if videos_kwargs is not None:
                processor_video_config.update(videos_kwargs)
            combine_kwargs["processor_video_config"] = processor_video_config
        if prompt_ids_future is not None:
            combine_kwargs["prompt_ids_future"] = prompt_ids_future

        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens, **combine_kwargs
        )

        input_ids = input_ids.flatten()
        if _glm4v_uses_mrope(self.hf_config):
            mrope_positions, mrope_position_delta = (
                MRotaryEmbedding.get_rope_index_glm4v(
                    input_ids=input_ids.unsqueeze(0),
                    hf_config=self.hf_config,
                    image_grid_thw=getattr(ret, "image_grid_thw", None),
                    video_grid_thw=getattr(ret, "video_grid_thw", None),
                    attention_mask=getattr(ret, "attention_mask", None),
                )
            )
            mrope_positions = mrope_positions.squeeze(1)
        else:
            mrope_positions = None
            mrope_position_delta = None

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )
