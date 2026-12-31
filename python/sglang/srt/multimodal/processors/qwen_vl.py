import asyncio
import logging
import re
import threading
import time
from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, List, Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import (
    BaseImageProcessor,
    ProcessorMixin,
    Qwen2VLVideoProcessor,
    Qwen3VLVideoProcessor,
)

from sglang.srt.environ import envs
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers.io_struct import EmbeddingReqInput
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.cosmos3 import Cosmos3ForConditionalGeneration
from sglang.srt.models.interns2_mobius import (
    InternS2MobiusForConditionalGeneration,
)
from sglang.srt.models.interns2preview import InternS2PreviewForConditionalGeneration
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from sglang.srt.models.qwen2_vl import Qwen2VLForConditionalGeneration
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.multimodal.cache.identity import (
    derive_artifact_feature_hash,
    next_uncached_identity,
    resolve_multimodal_item_hashes,
    should_skip_mm_content_hash,
    should_use_batch_only_media_identity,
)
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    ExactGpuImageProcessorBase,
    ExactGpuQwen2VLImageProcessor,
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.fixed_resolution_plan import (
    IMAGE_MROPE_TEMPLATE_CACHE,
)
from sglang.srt.multimodal.media_artifacts.base import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_budget import cpu_only_media_tasks, worker_result
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import get_image_mrope_positions
from sglang.srt.multimodal.multimodal_processor_mixin import _close_video_decoder
from sglang.srt.multimodal.packed_pixels import (
    PACKED_PIXEL_PATCHES_KEY,
    build_channel_lut_from_processor,
    pack_affine_pixel_patches,
)
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.executor import run_media_batch
from sglang.srt.multimodal.qwen_vl_media_processing import (
    MAX_PIXELS,
    MIN_PIXELS,
    VIDEO_TOTAL_PIXELS,
    DeferredVideoRetry,
    _get_processor_video_config,
    is_qwen4_vl_processor,
    normalize_qwen_chat_messages,
    preprocess_video_sync,
    qwen_video_frame_timestamps,
)
from sglang.srt.multimodal.qwen_vl_media_processing import (
    smart_nframes as smart_nframes,
)
from sglang.srt.multimodal.qwen_vl_media_processing import smart_resize as smart_resize
from sglang.srt.multimodal.serving_preprocessing import (
    is_cuda_out_of_memory,
    retry_on_cpu_after_gpu_oom,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.srt.runtime_context import get_mm, get_parallel, get_resources
from sglang.srt.utils import cpu_has_amx_support, is_cpu, is_cuda
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

logger = logging.getLogger(__name__)

RESIZE_RESAMPLE = getattr(Image, envs.SGLANG_RESIZE_RESAMPLE.get(), None)
if envs.SGLANG_RESIZE_RESAMPLE.is_set() and RESIZE_RESAMPLE is None:
    logger.warning(
        f"Invalid RESIZE_RESAMPLE value: '{envs.SGLANG_RESIZE_RESAMPLE.get()}'. "
        f"Ignoring and using default."
    )


@dataclass(frozen=True)
class QwenVLImagePreprocessArtifact:
    """Prompt-independent Qwen-VL processor output for one image or video."""

    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Optional[torch.Tensor]
    model_specific_data: dict[str, Any]
    # Host copy of a CUDA feature, made by the preprocessing worker for a
    # retained input; the request itself keeps the CUDA feature.
    cache_feature: Optional[torch.Tensor] = None
    # Per-temporal-patch frame timestamps for Qwen3-VL family video expansion.
    video_timestamps: Optional[tuple[float, ...]] = None
    # true when a GPU OOM retried this image on CPU; never retain in cache
    cpu_oom_fallback: bool = False

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> Optional["QwenVLImagePreprocessArtifact"]:
        """Keep CPU processor outputs; never retain a CUDA tensor, OOM fallback, or oversized skip."""
        if self.cpu_oom_fallback:
            return None
        if self.feature is None or self.feature.device.type == "cpu":
            return self
        if self.cache_feature is None:
            return None
        return replace(self, feature=self.cache_feature, cache_feature=None)

    def cache_size_items(self) -> tuple:
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.feature,
            self.model_specific_data,
            self.video_timestamps,
        )


_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_cuda = is_cuda()
if _is_cpu and _is_cpu_amx_available:
    try:
        import transformers

        from sglang.srt.layers.amx_utils import fast_preprocess_cpu

        transformers.models.qwen2_vl.image_processing_qwen2_vl_fast.Qwen2VLImageProcessorFast._preprocess = fast_preprocess_cpu
    except Exception as e:
        logger.warning(
            f"Failed to hack Qwen2VLImageProcessorFast with AMX optimization: {e}"
        )


# Peak GPU memory of the HF image processor is a small multiple of its output
# (it holds resized, normalized and patchified copies, then torch.cat's them).
# Bound each processor call by an estimated byte budget so a request with many
# or very large images cannot spike GPU memory.
_PREPROCESS_SOURCE_BYTES_PER_PIXEL = 18
_PREPROCESS_TARGET_BYTES_PER_PIXEL = 24
_PREPROCESS_GPU_BUDGET_BYTES = 512 * 1024 * 1024


def _media_size(media) -> Optional[tuple[int, int]]:
    """Return (height, width) of a decoded image, or None if unknown."""
    size = getattr(media, "size", None)
    if isinstance(media, Image.Image):
        return size[1], size[0]
    shape = getattr(media, "shape", None)
    if shape is not None and len(shape) >= 2:
        if len(shape) == 3 and shape[0] in (1, 3, 4) and shape[-1] not in (1, 3, 4):
            return int(shape[1]), int(shape[2])  # CHW
        return int(shape[0]), int(shape[1])  # HWC / HW
    return None


def _estimate_preprocess_bytes(
    media, *, factor: int, min_pixels: int, max_pixels: int
) -> int:
    """Conservative estimate of peak GPU bytes to preprocess one image."""
    hw = _media_size(media)
    if hw is None:
        return _PREPROCESS_GPU_BUDGET_BYTES  # unknown size: isolate it
    height, width = hw
    try:
        h_bar, w_bar = smart_resize(
            height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        target_pixels = h_bar * w_bar
    except ValueError:
        target_pixels = min(height * width, max_pixels)
    return (
        height * width * _PREPROCESS_SOURCE_BYTES_PER_PIXEL
        + target_pixels * _PREPROCESS_TARGET_BYTES_PER_PIXEL
    )


def _keep(tensor: torch.Tensor) -> torch.Tensor:
    return tensor


def _each_to_cpu(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    return [copy_to_host(tensor) for tensor in tensors]


def _chunk_by_byte_budget(
    costs: list[int], budget: int
) -> list[tuple[list[int], bool]]:
    """Greedily pack consecutive indices into groups whose cost sums to <= budget.

    Returns ``(indices, oversized)`` groups in input order. An image whose own
    cost exceeds the budget forms a single-image oversized group, which the
    caller runs on CPU.
    """
    groups: list[tuple[list[int], bool]] = []
    current: list[int] = []
    current_cost = 0
    for idx, cost in enumerate(costs):
        if cost > budget:
            if current:
                groups.append((current, False))
                current, current_cost = [], 0
            groups.append(([idx], True))
            continue
        if current and current_cost + cost > budget:
            groups.append((current, False))
            current, current_cost = [], 0
        current.append(idx)
        current_cost += cost
    if current:
        groups.append((current, False))
    return groups


# process video, qwen-specific


async def preprocess_video(
    videos, io_executor, *, video_config, retry_on_cpu_after_gpu_oom: bool = False
):
    """Offload encoder-server videos using its I/O pool and bounded CPU workers."""
    resources = get_resources()
    cpu_executor = resources.cpu_video_executor
    admission = (
        resources.cpu_video_admission_executor
        if io_executor is not None and io_executor._max_workers == 1
        else None
    )

    def select_executor(video):
        if isinstance(video, VideoDecoderWrapper) and not video.decodes_on_cuda:
            return cpu_executor
        return io_executor

    def select_admission_executor(video):
        if admission is not None and select_executor(video) is cpu_executor:
            return admission

    preprocess = partial(
        preprocess_video_sync,
        video_config=video_config,
        retry_on_cpu_after_gpu_oom=retry_on_cpu_after_gpu_oom,
        defer_cpu_retry=True,
    )
    results = await run_media_batch(
        io_executor,
        preprocess,
        ((video,) for video in videos),
        select_executor=select_executor,
        select_admission_executor=select_admission_executor,
    )

    # Queue only failed decodes. Waiting on the CPU pool from an I/O worker
    # would tie up that worker and hide the queued retry from cancellation.
    failed = [
        i for i, result in enumerate(results) if isinstance(result, DeferredVideoRetry)
    ]
    if not failed:
        return results

    retries = await run_media_batch(
        cpu_executor,
        preprocess,
        ((results[i],) for i in failed),
        select_admission_executor=lambda _: admission,
    )
    for i, result in zip(failed, retries):
        results[i] = result
    return results


def preprocess_videos_sync(
    videos, video_config: dict, retry_on_cpu_after_gpu_oom: bool
):
    return [
        preprocess_video_sync(
            video,
            video_config=video_config,
            retry_on_cpu_after_gpu_oom=retry_on_cpu_after_gpu_oom,
        )
        for video in videos
    ]


@dataclass(frozen=True)
class _PackedImagePlan:
    direct_uint8: bool
    lut_fp32: torch.Tensor
    lut_target: torch.Tensor
    spec: dict[str, Any]
    patch_elems: int
    temporal_patch_size: int


def _direct_uint8_qwen2_vl_classes() -> tuple[type, ...]:
    """Exact HF Qwen2-VL image processor classes safe for direct uint8 patchify."""
    classes: list[type] = [ExactGpuQwen2VLImageProcessor]
    candidates = (
        (
            "transformers.models.qwen2_vl.image_processing_qwen2_vl",
            "Qwen2VLImageProcessor",
        ),
        (
            "transformers.models.qwen2_vl.image_processing_pil_qwen2_vl",
            "Qwen2VLImageProcessorPil",
        ),
        (
            "transformers.models.qwen2_vl.image_processing_qwen2_vl_fast",
            "Qwen2VLImageProcessorFast",
        ),
    )
    for module_name, attr_name in candidates:
        try:
            mod = __import__(module_name, fromlist=[attr_name])
            cls = getattr(mod, attr_name, None)
            if isinstance(cls, type) and cls not in classes:
                classes.append(cls)
        except Exception:
            pass
    return tuple(classes)


_DIRECT_UINT8_QWEN2_VL_CLASSES = _direct_uint8_qwen2_vl_classes()
_DIRECT_UINT8_QWEN_VIDEO_CLASSES = (Qwen2VLVideoProcessor, Qwen3VLVideoProcessor)
_QWEN_TIMESTAMP_VIDEO_MODEL_TYPES = frozenset(
    {
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "intern_s2_preview",
        "interns2_mobius",
        "cosmos3_omni",
    }
)
_QWEN_CACHED_VIDEO_MODEL_TYPES = (_QWEN_TIMESTAMP_VIDEO_MODEL_TYPES - {"qwen4_exp"}) | {
    "qwen2_vl",
    "qwen2_5_vl",
}


def _is_uint8_rgb_media(media: Any) -> bool:
    if isinstance(media, Image.Image):
        return media.mode == "RGB"
    if isinstance(media, torch.Tensor):
        return (
            media.dtype == torch.uint8
            and media.ndim == 3
            and (media.shape[0] == 3 or media.shape[-1] == 3)
        )
    return False


# Compatible with Qwen-VL & Qwen-Omni Series
class QwenVLImageProcessor(MediaArtifactCacheMixin, SGLangBaseProcessor):
    pixel_values_in_model_dtype = True
    supports_packed_image_artifacts = True
    causal_media_prefix_models = (Qwen2_5_VLForConditionalGeneration,)
    # Qwen2.5-VL computes positions in input order. A later video can fence
    # its own suffix without invalidating earlier image and text positions.
    causal_media_prefix_modalities = (Modality.IMAGE, Modality.VIDEO)
    supports_transformers_backend = True
    generates_input_ids_from_raw_prompt = True
    artifact_modality = Modality.IMAGE
    models = [
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        Qwen3VLForConditionalGeneration,
        Qwen3VLMoeForConditionalGeneration,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3_5ForCausalLMMTP,
        InternS2PreviewForConditionalGeneration,
        InternS2MobiusForConditionalGeneration,
        Qwen3OmniMoeForConditionalGeneration,
        Cosmos3ForConditionalGeneration,
        Qwen4ExpForConditionalGeneration,
    ]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        self.model_type = hf_config.model_type
        # image-only requests expand placeholders directly in token-id space instead of
        # re-tokenizing repeated <|image_pad|> substrings through HF AutoProcessor
        self.uses_media_artifacts_without_cache = self.model_type in (
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
        )
        if self.model_type in (
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
            "intern_s2_preview",
            "interns2_mobius",
        ):
            # Two workers overlap CPU preprocessing without over-fragmenting
            # burst arrivals into smaller GPU prefill batches. Higher counts can
            # improve short-output TTFT, but regress long-output throughput on
            # Blackwell when requests reach the scheduler too far apart.
            self.auto_mm_processor_worker_num = 2
            self.auto_mm_io_worker_num = 16
            self.supports_mm_processor_concurrency = True
        if hf_config.model_type == "qwen3_omni_moe":
            hf_config = hf_config.thinker_config

        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        # Image prompts are encoded in io threads, on a copy:
        # other threads change `_tokenizer`'s padding between their own calls.
        self._image_prompt_tokenizer = deepcopy(self._tokenizer)
        if (
            _is_cuda
            and not self.disable_fast_image_processor
            and isinstance(_processor, ProcessorMixin)
        ):
            self._processor = with_exact_gpu_image_preprocess(_processor)
            self.accepts_packed_rgb_arrays = bool(self.gpu_image_decode) and isinstance(
                self._processor.image_processor, ExactGpuImageProcessorBase
            )

        # Qwen4VLProcessor expands the media placeholders of the ids it is given.
        self._hf_processor_takes_input_ids = is_qwen4_vl_processor(_processor)
        self.IM_START_TOKEN_ID = hf_config.vision_start_token_id
        self.IM_END_TOKEN_ID = hf_config.vision_end_token_id
        self.IM_TOKEN_ID = hf_config.image_token_id
        self.VIDEO_TOKEN_ID = hf_config.video_token_id

        self.vision_start_token_id = hf_config.vision_start_token_id
        self.vision_end_token_id = getattr(hf_config, "vision_end_token_id", None)

        self.audio_start_token_id = getattr(hf_config, "audio_start_token_id", None)
        self.audio_token_id = getattr(hf_config, "audio_token_id", None)

        self._spatial_merge_size = self.hf_config.vision_config.spatial_merge_size
        self._tokens_per_second = getattr(
            self.hf_config.vision_config, "tokens_per_second", None
        )

        # Also match the legacy sglang <image> sentinel used by /generate,
        # so the artifact fast path can normalize it before build_input_ids.
        self.mm_tokens = MultimodalSpecialTokens(
            image_token="<|vision_start|><|image_pad|><|vision_end|>",
            image_token_id=hf_config.image_token_id,
            image_token_regex=re.compile(
                r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>|<image>"
            ),
            video_token_id=self.VIDEO_TOKEN_ID,
            audio_token_id=self.audio_token_id,
        ).build(_processor)
        self._init_media_decode_slots()
        # serialize video frame decoding across concurrent processor workers so
        # multi-threaded torchcodec decoders do not oversubscribe CPU/NVDEC
        self._video_decode_lock = threading.Lock()

    def preprocess_fingerprint_payload(self) -> dict[str, Any]:
        payload = super().preprocess_fingerprint_payload()
        payload["video_total_pixels"] = VIDEO_TOTAL_PIXELS
        return payload

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        if not any(entry.modality == Modality.VIDEO for entry in entries):
            return await super()._run_preprocess_and_build_artifact_batch(entries)
        async with self.media_decode_slots:
            if self.mm_processor_executor is not None:
                return await self.mm_processor_executor.run(
                    self._prepare_artifacts, entries
                )
            # offload single-worker video decode/preprocess onto the dedicated video pool
            return await self.video_preprocess_executor.run_to_completion(
                self._prepare_artifacts, entries
            )

    def normalize_chat_messages(self, messages, template_kwargs):
        return normalize_qwen_chat_messages(self._processor, messages, template_kwargs)

    @property
    def spatial_merge_size(self):
        return self._spatial_merge_size

    def build_input_ids_with_timestamps(
        self, prompt, embeddings, img_grid_thw, video_grid_thw, video_timestamps
    ):
        """
        Build input_ids with timestamps for qwen3_vl models.
        """
        if not isinstance(prompt, list):
            prompt = self._processor.tokenizer.encode(prompt)

        img_token_id = getattr(self, "IM_TOKEN_ID", None)
        video_token_id = getattr(self, "VIDEO_TOKEN_ID", None)
        spatial_merge_size = self.spatial_merge_size
        vision_start_token_id = getattr(self, "vision_start_token_id", None)
        vision_end_token_id = getattr(self, "vision_end_token_id", None)

        input_ids = []
        offsets = []
        modality_list = []
        cur_idx = 0

        vision_start_indices = []
        for i in range(len(prompt) - 1):
            if img_token_id is not None and prompt[i + 1] == img_token_id:
                vision_start_indices.append((i, Modality.IMAGE))
            elif video_token_id is not None and prompt[i + 1] == video_token_id:
                vision_start_indices.append((i, Modality.VIDEO))

        img_idx = 0
        video_idx = 0
        for mm_start_idx, modality in vision_start_indices:
            modality_list.append(modality)
            video_tokens = None
            if modality == Modality.IMAGE:
                mm_token_num = img_grid_thw[img_idx].prod() // (spatial_merge_size**2)
                mm_token_id = img_token_id
                img_idx += 1
            elif modality == Modality.VIDEO:
                curr_timestamps = video_timestamps[video_idx]
                num_frames = video_grid_thw[video_idx][0]
                frame_seqlen = video_grid_thw[video_idx][1:].prod().item() // (
                    spatial_merge_size**2
                )
                video_tokens = []
                _current_offset = len(input_ids) + mm_start_idx + 1 - cur_idx
                # take single frame as one mm_item
                for frame_idx in range(num_frames):
                    if frame_idx > 0:
                        modality_list.append(Modality.VIDEO)
                    curr_time = curr_timestamps[frame_idx]
                    timestamp_text = f"<{curr_time:.1f} seconds>"
                    timestamp_tokens = self._processor.tokenizer.encode(
                        timestamp_text, add_special_tokens=False
                    )
                    video_tokens.extend(timestamp_tokens)
                    _current_offset += len(timestamp_tokens)
                    if vision_start_token_id is not None:
                        video_tokens.append(vision_start_token_id)
                        _current_offset += 1
                    video_tokens.extend([video_token_id] * frame_seqlen)
                    if vision_end_token_id is not None:
                        video_tokens.append(vision_end_token_id)
                    offsets.append(
                        (_current_offset, _current_offset + frame_seqlen - 1)
                    )
                    _current_offset += (
                        frame_seqlen + 1
                        if vision_end_token_id is not None
                        else frame_seqlen
                    )  # for vision_end_token_id
                mm_token_num = len(video_tokens)
                mm_token_id = None
                video_idx += 1
            else:
                logger.warning(
                    f"{modality} modality is not supported for qwen3_vl models with timestamps."
                )
                continue
            assert cur_idx <= mm_start_idx
            input_ids.extend(prompt[cur_idx : mm_start_idx + 1])
            if modality == Modality.VIDEO:
                input_ids.extend(video_tokens)
            else:
                mm_offset_start = len(input_ids)
                input_ids.extend([mm_token_id] * mm_token_num)
                offsets.append((mm_offset_start, len(input_ids) - 1))
            cur_idx = mm_start_idx + 2  # jump to vision_end_id
        else:
            input_ids.extend(prompt[cur_idx:])

        return input_ids, offsets, modality_list

    def compute_mrope_positions(self, input_ids, mm_items):
        image_grid_thw = self._concat_mm_item_grid(
            mm_items, "image_grid_thw", Modality.IMAGE
        )
        video_grid_thw = self._concat_mm_item_grid(
            mm_items, "video_grid_thw", Modality.VIDEO
        )

        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
            spatial_merge_size=self._spatial_merge_size,
            image_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            vision_start_token_id=self.vision_start_token_id,
            model_type=self.model_type,
            tokens_per_second=self._tokens_per_second,
            input_ids=input_ids_tensor,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        )
        return mrope_positions.squeeze(1), mrope_position_delta

    @staticmethod
    def _get_processor_output_value(ret, key):
        if ret is None:
            return None
        return ret.get(key) if hasattr(ret, "get") else getattr(ret, key, None)

    def _get_precomputed_mrope_from_output(self, ret):
        mrope_positions = self._get_processor_output_value(ret, "mrope_positions")
        mrope_position_delta = self._get_processor_output_value(
            ret, "mrope_position_delta"
        )
        if mrope_positions is None or mrope_position_delta is None:
            return None

        mrope_positions = torch.as_tensor(mrope_positions)
        if mrope_positions.ndim == 3:
            if mrope_positions.shape[1] != 1:
                return None
            mrope_positions = mrope_positions.squeeze(1)
        if mrope_positions.ndim != 2 or mrope_positions.shape[0] != 3:
            return None

        mrope_position_delta = torch.as_tensor(mrope_position_delta)
        if mrope_position_delta.ndim <= 1:
            mrope_position_delta = mrope_position_delta.reshape(-1, 1)
        return mrope_positions, mrope_position_delta

    @staticmethod
    def _as_grid_batch(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.unsqueeze(0) if value.ndim == 1 else value
        tensor = torch.as_tensor(value, dtype=torch.long)
        return tensor.unsqueeze(0) if tensor.ndim == 1 else tensor

    def _compute_image_only_mrope_positions_from_offsets(
        self,
        input_len: int,
        mm_items: List[MultimodalDataItem],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """instead of calling get_rope_index, build mrope position from mm_items.offsets and image_grid_thw of each image
        basically a simplified version of get_rope_index for image-only reqs
        """
        if self.model_type not in (
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
            "intern_s2_preview",
            "interns2_mobius",
            "cosmos3_omni",
        ):
            return None

        images = []
        for item in mm_items:
            if not item.is_image() or not item.offsets or len(item.offsets) != 1:
                return None
            grid = self._as_grid_batch(item.model_specific_data.get("image_grid_thw"))
            if grid is None or grid.shape[0] != 1:
                return None
            start, end = item.offsets[0]
            images.append(((start, end + 1), grid[0].tolist()))

        images.sort(key=lambda image: image[0][0])
        return get_image_mrope_positions(
            input_len,
            [span for span, _ in images],
            [grid for _, grid in images],
            self._spatial_merge_size,
            dtype,
            device,
        )

    @classmethod
    def _concat_mm_item_grid(cls, mm_items: list[MultimodalDataItem], key, modality):
        grids = []
        for item in mm_items:
            if not item.is_modality(modality):
                continue
            grid = cls._as_grid_batch(item.model_specific_data.get(key))
            if grid is not None:
                grids.append(grid)
        if not grids:
            return None
        if len(grids) == 1:
            return grids[0]
        return torch.cat(grids, dim=0)

    @classmethod
    def _get_grid_from_output_or_items(
        cls, ret, mm_items, key, modality, input_data=None
    ):
        grid = cls._get_processor_output_value(ret, key)
        if grid is None:
            grid = cls._concat_mm_item_grid(mm_items, key, modality)
        if grid is None and input_data and isinstance(input_data[0], dict):
            grid = input_data[0].get(key)
        return grid

    def get_mm_data(self, prompt, embeddings, **kwargs):
        img_grid_thw = kwargs.get("img_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        audio_feature_lens = kwargs.get("audio_feature_lens", None)
        video_timestamps = kwargs.get("video_timestamps", None)
        second_per_grid_ts = kwargs.get("second_per_grid_ts", None)

        audio_seq_lens = None
        if audio_feature_lens is not None:
            if self.model_type == "qwen3_omni_moe":
                # apply _get_feat_extract_lengths to get seq_lens
                input_lengths_leave = audio_feature_lens % 100
                feat_lengths = (input_lengths_leave - 1) // 2 + 1
                audio_seq_lens = (
                    ((feat_lengths - 1) // 2 + 1 - 1) // 2
                    + 1
                    + (audio_feature_lens // 100) * 13
                )
            elif self.model_type == "qwen2_5_omni":
                audio_seq_lens = (audio_feature_lens - 1) // 2 + 1
                audio_seq_lens = (audio_seq_lens - 2) // 2 + 1

        if (
            self.model_type in _QWEN_TIMESTAMP_VIDEO_MODEL_TYPES
            and video_timestamps is not None
        ):
            input_ids, offsets, modality_list = self.build_input_ids_with_timestamps(
                prompt, embeddings, img_grid_thw, video_grid_thw, video_timestamps
            )
        else:
            input_ids, offsets, modality_list = self.build_input_ids(
                prompt, img_grid_thw, video_grid_thw, audio_seq_lens=audio_seq_lens
            )
        assert all(isinstance(modality, Modality) for modality in modality_list)

        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
            spatial_merge_size=self._spatial_merge_size,
            image_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            vision_start_token_id=self.vision_start_token_id,
            model_type=self.model_type,
            input_ids=torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
            image_grid_thw=img_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            use_audio_in_video=False,
            audio_seqlens=(
                audio_feature_lens if self.model_type == "qwen3_omni_moe" else None
            ),
            audio_token_id=getattr(self.hf_config, "audio_token_id", None),
            audio_start_token_id=self.audio_start_token_id,
            position_id_per_seconds=getattr(
                self.hf_config, "position_id_per_seconds", None
            ),
            tokens_per_second=self._tokens_per_second,
        )
        mrope_positions = mrope_positions.squeeze(1)

        mm_items = []
        consumed_per_modality = {}
        image_index = 0

        for modality, offset in zip(modality_list, offsets):
            num_tokens = offset[1] - offset[0] + 1
            embedding_start = consumed_per_modality.get(modality, 0)
            embedding_slice = embeddings[modality][
                embedding_start : embedding_start + num_tokens
            ]
            consumed_per_modality[modality] = embedding_start + num_tokens
            model_specific_data = {}
            if modality == Modality.IMAGE:
                # equal embedding rows can use different M-RoPE grids
                model_specific_data["image_grid_thw"] = img_grid_thw[
                    image_index : image_index + 1
                ]
                image_index += 1
            mm_items.append(
                MultimodalDataItem(
                    modality=modality,
                    offsets=[offset],
                    precomputed_embeddings=embedding_slice,
                    model_specific_data=model_specific_data,
                )
            )

        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )

    def _run_image_processor(self, processor, entries, image_kwargs, device):
        kwargs = dict(image_kwargs)
        skip_cast = bool(kwargs.pop("_sglang_skip_pixel_cast", False))
        if device is not None:
            kwargs["device"] = device
        else:
            kwargs.pop("device", None)
        images = [
            (
                entry.media.copy()
                if isinstance(entry.media, np.ndarray)
                and not entry.media.flags.writeable
                else entry.media
            )
            for entry in entries
        ]
        result = processor.image_processor(
            images=images,
            return_tensors="pt",
            **kwargs,
        )
        raw_features = self._get_processor_output_value(result, "pixel_values")
        features = raw_features if skip_cast else self._cast_pixel_values(raw_features)
        image_grid_thw = self._get_processor_output_value(result, "image_grid_thw")
        return features, image_grid_thw

    def _preprocess_cost_params(self, processor, image_kwargs):
        ip = processor.image_processor
        patch = getattr(ip, "patch_size", 14)
        merge = getattr(ip, "merge_size", self._spatial_merge_size)
        size = getattr(ip, "size", None)

        def size_field(name):
            if size is None:
                return None
            if isinstance(size, dict):
                return size.get(name)
            return getattr(size, name, None)  # transformers SizeDict

        min_pixels = (
            image_kwargs.get("min_pixels")
            or getattr(ip, "min_pixels", None)
            or size_field("shortest_edge")
        )
        max_pixels = (
            image_kwargs.get("max_pixels")
            or getattr(ip, "max_pixels", None)
            or size_field("longest_edge")
        )
        return (
            int(patch) * int(merge),
            int(min_pixels or MIN_PIXELS),
            int(max_pixels or MAX_PIXELS),
        )

    def _run_image_processor_chunked(
        self, processor, entries, image_kwargs, processor_device
    ):
        """Run the HF image processor under a bounded GPU memory budget.

        Images are split into byte-capped chunks. Outputs stay on GPU wherever a
        one-chunk request's would, up to the feature transport pool's size; a chunk
        past it moves to CPU, each image on its own. Single images over budget, and
        chunks that hit a GPU OOM, are retried on CPU. Returns one feature per image.
        """
        on_gpu = processor_device is not None and str(processor_device) != "cpu"
        if not on_gpu:
            with self._temporary_fast_processor_cuda_pool(processor_device):
                features, grid = self._run_image_processor(
                    processor, entries, image_kwargs, processor_device
                )
            split_features, split_grid = self._split_per_image(
                features, grid, len(entries), self._maybe_offload_features
            )
            return split_features, split_grid, [("cpu", False)] * len(entries)

        # direct fixed-resolution fast path: reuses cached geometry/batch plans,
        # skips redundant smart_resize cost checks, writes model dtype directly
        # via CUDA LUT when eligible, and batches consecutive same-shape cameras
        ip = processor.image_processor
        if isinstance(ip, ExactGpuImageProcessorBase):
            skip_cast = bool(image_kwargs.get("_sglang_skip_pixel_cast", False))
            direct_kwargs = (
                {
                    k: v
                    for k, v in image_kwargs.items()
                    if k != "_sglang_skip_pixel_cast"
                }
                if skip_cast
                else image_kwargs
            )
            direct_dtype = None if skip_cast else self._pixel_values_dtype
            raw_images = [entry.media for entry in entries]

            def _run_direct_gpu():
                with self._temporary_fast_processor_cuda_pool(processor_device):
                    fast = ip.try_fast_preprocess_batch(
                        raw_images,
                        image_kwargs=direct_kwargs,
                        device=processor_device,
                        output_dtype=direct_dtype,
                        max_gpu_bytes=_PREPROCESS_GPU_BUDGET_BYTES,
                    )
                    if fast is None:
                        return None
                    features, grid, batch_plan = fast
                    if not skip_cast:
                        features = self._cast_pixel_values(features)
                    offload = self._maybe_offload_features
                    split_features = [
                        offload(part) for part in features.split(batch_plan.row_counts)
                    ]
                    del features
                    return split_features, grid, [("gpu", False)] * len(entries)

            def _retry_direct_on_cpu():
                features, grid = self._run_image_processor_on_cpu(
                    processor, entries, image_kwargs
                )
                split_features, split_grid = self._split_per_image(
                    features, grid, len(entries), _keep
                )
                return split_features, split_grid, [("cpu", True)] * len(entries)

            direct_result = retry_on_cpu_after_gpu_oom(
                _run_direct_gpu,
                _retry_direct_on_cpu,
                device=processor_device,
                what="Qwen-VL image preprocessing",
            )
            if direct_result is not None:
                return direct_result

        factor, min_pixels, max_pixels = self._preprocess_cost_params(
            processor, image_kwargs
        )
        costs = [
            _estimate_preprocess_bytes(
                e.media, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
            )
            for e in entries
        ]
        groups = _chunk_by_byte_budget(costs, _PREPROCESS_GPU_BUDGET_BYTES)

        if len(groups) == 1 and not groups[0][1]:
            try:
                with self._temporary_fast_processor_cuda_pool(processor_device):
                    features, grid = self._run_image_processor(
                        processor, entries, image_kwargs, processor_device
                    )
                    split_features, split_grid = self._split_per_image(
                        features, grid, len(entries), self._maybe_offload_features
                    )
                    del features
                return split_features, split_grid, [("gpu", False)] * len(entries)
            except RuntimeError as e:
                if not is_cuda_out_of_memory(e):
                    raise
                logger.warning("Qwen-VL image preprocessing OOM; retrying on CPU")
            # Outside the except block, once the failed attempt's tensors are freed.
            torch.cuda.empty_cache()
            features, grid = self._run_image_processor_on_cpu(
                processor, entries, image_kwargs
            )
            split_features, split_grid = self._split_per_image(
                features, grid, len(entries), _keep
            )
            return split_features, split_grid, [("cpu", True)] * len(entries)

        feature_parts, grid_parts, statuses = [], [], []
        offload_chunk = self._chunk_output_offload()
        for indices, oversized in groups:
            chunk = [entries[i] for i in indices]
            done = False
            oom_retried = False
            if not oversized:
                try:
                    with self._temporary_fast_processor_cuda_pool(processor_device):
                        f, g = self._run_image_processor(
                            processor, chunk, image_kwargs, processor_device
                        )
                        f, g = self._split_per_image(f, g, len(chunk), _keep)
                        f = offload_chunk(f)
                    done = True
                except RuntimeError as e:
                    if not is_cuda_out_of_memory(e):
                        raise
                    logger.warning(
                        "Qwen-VL image preprocessing OOM on a chunk; retrying on CPU"
                    )
                    oom_retried = True
                if not done:
                    torch.cuda.empty_cache()
            if not done:
                f, g = self._run_image_processor_on_cpu(processor, chunk, image_kwargs)
                f, g = self._split_per_image(f, g, len(chunk), _keep)
                statuses.extend([("cpu", oom_retried)] * len(chunk))
            else:
                statuses.extend([("gpu", False)] * len(chunk))
            feature_parts.extend(f)
            grid_parts.append(g)
        return feature_parts, torch.cat(grid_parts, dim=0), statuses

    @staticmethod
    def _split_per_image(features, image_grid_thw, num_images, offload):
        """Split one processor output into a feature per image, offloading each.

        A CPU copy of the whole batch would leave every image a view of one
        storage, which the preprocess cache would charge, and keep, per image.
        """
        if not isinstance(features, torch.Tensor):
            raise TypeError("Qwen-VL image processor must return pixel_values")
        image_grid_thw = torch.as_tensor(image_grid_thw, dtype=torch.long)
        if image_grid_thw.ndim != 2 or image_grid_thw.shape != (num_images, 3):
            raise ValueError(
                "Qwen-VL image processor returned an invalid image_grid_thw shape: "
                f"{tuple(image_grid_thw.shape)}"
            )
        feature_lengths = image_grid_thw.prod(dim=1).tolist()
        if sum(feature_lengths) != features.shape[0]:
            raise ValueError(
                "Qwen-VL image processor feature count does not match image grids: "
                f"{features.shape[0]} != {sum(feature_lengths)}"
            )
        return [
            offload(part.contiguous()) for part in features.split(feature_lengths)
        ], image_grid_thw

    def _chunk_output_offload(self):
        if (
            not self.keep_mm_features_on_device
            or self.precompute_hash_before_cpu_transfer
        ):
            return _each_to_cpu
        # Features past the transport pool's size reach the scheduler by value anyway;
        # holding them on GPU would only add to the request's peak.
        remaining = self._feature_transport.device_feature_budget_bytes()

        def keep_chunks_within_pool(features: list[torch.Tensor]) -> list[torch.Tensor]:
            nonlocal remaining
            # A chunk's features are views of one output; keeping any holds it all.
            chunk_bytes = sum(feature.nbytes for feature in features)
            if chunk_bytes > remaining:
                return _each_to_cpu(features)
            remaining -= chunk_bytes
            return features

        return keep_chunks_within_pool

    def _run_image_processor_on_cpu(self, processor, entries, image_kwargs):
        features, grid = self._run_image_processor(
            processor, entries, image_kwargs, "cpu"
        )
        return features, grid

    def _maybe_offload_features(self, features):
        if (
            isinstance(features, torch.Tensor)
            and not self.keep_mm_features_on_device
            and not self.precompute_hash_before_cpu_transfer
        ):
            return copy_to_host(features)
        return features

    def _resolve_packed_image_plan(
        self, processor, entries, image_kwargs, *, is_video: bool = False
    ):
        """Return lossless uint8 packing parameters for single-frame images, or None."""
        if not (
            self.mm_preprocess_cache.enabled and self.supports_packed_image_artifacts
        ):
            return None
        ip = (
            processor.video_processor
            if is_video
            else getattr(processor, "image_processor", None)
        )
        if ip is None:
            return None
        patch_size = image_kwargs.get("patch_size", getattr(ip, "patch_size", None))
        temporal_patch_size = image_kwargs.get(
            "temporal_patch_size", getattr(ip, "temporal_patch_size", None)
        )
        if (
            isinstance(patch_size, bool)
            or not isinstance(patch_size, int)
            or patch_size <= 0
            or isinstance(temporal_patch_size, bool)
            or not isinstance(temporal_patch_size, int)
            or temporal_patch_size <= 0
        ):
            return None
        do_rescale = bool(
            image_kwargs.get("do_rescale", getattr(ip, "do_rescale", True))
        )
        rescale_factor = image_kwargs.get(
            "rescale_factor", getattr(ip, "rescale_factor", 1 / 255)
        )
        do_normalize = bool(
            image_kwargs.get("do_normalize", getattr(ip, "do_normalize", True))
        )
        image_mean = image_kwargs.get("image_mean", getattr(ip, "image_mean", None))
        image_std = image_kwargs.get("image_std", getattr(ip, "image_std", None))
        if do_normalize and (image_mean is None or image_std is None):
            return None
        # video patches lay out (C, T_patch, P, P), so temporal_repeat=1 packs every frame byte
        temporal_repeat = 1 if is_video else temporal_patch_size
        if temporal_repeat == 1 and not do_rescale and not do_normalize:
            return None

        patch_elems = (temporal_patch_size if is_video else 1) * patch_size * patch_size
        try:
            lut_fp32, lut_target, spec = build_channel_lut_from_processor(
                ip,
                do_rescale=do_rescale,
                rescale_factor=rescale_factor,
                do_normalize=do_normalize,
                image_mean=image_mean,
                image_std=image_std,
                channels=3,
                temporal_repeat=temporal_repeat,
                patch_elems=patch_elems,
                target_dtype=self._pixel_values_dtype,
            )
        except Exception:
            logger.debug(
                "Skipping lossless uint8 image packing; could not build LUT",
                exc_info=True,
            )
            return None

        if is_video:
            direct_uint8 = type(ip) in _DIRECT_UINT8_QWEN_VIDEO_CLASSES and all(
                isinstance(f, torch.Tensor)
                and f.dtype == torch.uint8
                and f.ndim == 4
                and f.shape[1] == 3
                for f in entries
            )
        else:
            preprocess_fn = getattr(type(ip), "_preprocess", None)
            direct_uint8 = (
                type(ip) in _DIRECT_UINT8_QWEN2_VL_CLASSES
                and getattr(preprocess_fn, "__name__", None) != "fast_preprocess_cpu"
                and all(_is_uint8_rgb_media(entry.media) for entry in entries)
            )
        return _PackedImagePlan(
            direct_uint8=direct_uint8,
            lut_fp32=lut_fp32,
            lut_target=lut_target,
            spec=spec,
            patch_elems=patch_elems,
            temporal_patch_size=temporal_patch_size,
        )

    @staticmethod
    def _coerce_direct_uint8_features(
        features: list[torch.Tensor],
        grid_thw: torch.Tensor,
        *,
        expected_width: int,
        require_single_frame: bool = True,
    ) -> Optional[list[torch.Tensor]]:
        coerced: list[torch.Tensor] = []
        for feature, grid in zip(features, grid_thw):
            if (
                not isinstance(feature, torch.Tensor)
                or feature.ndim != 2
                or feature.shape[1] != expected_width
                or (require_single_frame and int(grid[0]) != 1)
            ):
                return None
            if feature.dtype == torch.uint8:
                coerced.append(feature)
            elif feature.dtype.is_floating_point and bool(
                ((feature >= 0) & (feature <= 255) & (feature == feature.trunc())).all()
            ):
                coerced.append(feature.to(torch.uint8))
            else:
                return None
        return coerced

    def _run_video_processor(
        self, processor, frames, vp_kwargs: dict[str, Any], device: Optional[str]
    ):
        def _call(dev):
            kw = {**vp_kwargs, "device": dev} if dev is not None else vp_kwargs
            with self._temporary_fast_processor_cuda_pool(dev):
                return processor.video_processor(videos=[frames], **kw)

        return retry_on_cpu_after_gpu_oom(
            lambda: _call(device),
            lambda: _call("cpu"),
            device=device if self.retry_on_cpu_after_gpu_oom and device else None,
            what="Qwen-VL video preprocessing",
        )

    def _prepare_video_artifact_batch(
        self, entries: list[MediaArtifactInput], processor
    ) -> list[QwenVLImagePreprocessArtifact]:
        """preprocess video cache misses one clip at a time to bound peak memory"""
        device = self._processor_call_device(processor, has_videos=True)
        use_ts = self.model_type in _QWEN_TIMESTAMP_VIDEO_MODEL_TYPES
        max_cache_bytes = self.max_artifact_cache_bytes(Modality.VIDEO)
        cfg = self.video_config
        vp = processor.video_processor
        built = []

        for entry in entries:
            # 1. decode and resize one clip, releasing the decoder immediately
            try:
                with self._video_decode_lock:
                    frames, raw_meta = preprocess_video_sync(
                        entry.media,
                        video_config=cfg,
                        retry_on_cpu_after_gpu_oom=self.retry_on_cpu_after_gpu_oom,
                    )
            finally:
                _close_video_decoder(entry.media)

            proc_cfg = _get_processor_video_config(cfg, [raw_meta])
            vp_kw = dict(proc_cfg if proc_cfg is not None else cfg)
            if use_ts and raw_meta is not None:
                vp_kw.update(video_metadata=[raw_meta], do_sample_frames=False)
            vp_kw.update(return_tensors="pt", return_metadata=True)

            # 2. patchify directly in uint8 when lossless, else fall back to verified packing
            plan = self._resolve_packed_image_plan(
                processor, [frames], vp_kw, is_video=True
            )
            feature, spec = None, None
            if plan is not None and plan.direct_uint8:
                res = self._run_video_processor(
                    processor,
                    frames,
                    {**vp_kw, "do_rescale": False, "do_normalize": False},
                    device,
                )
                grid_thw = torch.as_tensor(res["video_grid_thw"], dtype=torch.long)
                coerced = self._coerce_direct_uint8_features(
                    [res["pixel_values_videos"]],
                    grid_thw,
                    expected_width=3 * plan.patch_elems,
                    require_single_frame=False,
                )
                if coerced is not None:
                    feature, spec = coerced[0], plan.spec
            if feature is None:
                res = self._run_video_processor(processor, frames, vp_kw, device)
                grid_thw = torch.as_tensor(res["video_grid_thw"], dtype=torch.long)
                raw_feat = self._cast_pixel_values(res["pixel_values_videos"])
                packed = (
                    pack_affine_pixel_patches(
                        raw_feat,
                        lut_target=plan.lut_target,
                        lut_fp32=plan.lut_fp32,
                        channels=3,
                        temporal_repeat=1,
                        patch_elems=plan.patch_elems,
                    )
                    if plan is not None
                    else None
                )
                feature, spec = (
                    (packed, plan.spec) if packed is not None else (raw_feat, None)
                )
            del frames

            # 3. collect model metadata and offload to host when using CPU transport
            feature = self._maybe_offload_features(feature.contiguous())
            vp_meta = res["video_metadata"][0]
            spg = (
                torch.tensor(
                    [vp.temporal_patch_size / (vp_meta.sampled_fps or 2.0)],
                    dtype=torch.float32,
                )
                if self.model_type == "qwen2_5_vl"
                else None
            )
            ts = (
                tuple(
                    qwen_video_frame_timestamps(
                        frame_indices=vp_meta.frames_indices,
                        fps=24 if vp_meta.fps is None else vp_meta.fps,
                        temporal_patch_size=vp.temporal_patch_size,
                    )
                )
                if use_ts
                else None
            )
            model_data: dict[str, Any] = {"video_grid_thw": grid_thw[0].unsqueeze(0)}
            if spg is not None:
                model_data["second_per_grid_ts"] = spg
            if spec is not None:
                model_data[PACKED_PIXEL_PATCHES_KEY] = spec
            built.append((feature, grid_thw[0], ts, spg, model_data))

        hashes = resolve_multimodal_item_hashes(
            [
                {"feature": (f, g, ts, spg), "namespace": e.artifact_key}
                for e, (f, g, ts, spg, _) in zip(entries, built)
            ],
            preprocess_cache_enabled=self.mm_preprocess_cache.enabled,
        )
        return [
            QwenVLImagePreprocessArtifact(
                content_digest=e.content_digest,
                artifact_key=e.artifact_key,
                feature_hash=h,
                feature=f,
                model_specific_data=mdata,
                cache_feature=(
                    copy_to_host(f)
                    if e.retain
                    and f.device.type == "cuda"
                    and f.nbytes <= max_cache_bytes
                    else None
                ),
                video_timestamps=ts,
            )
            for e, (f, _, ts, _, mdata), h in zip(entries, built, hashes)
        ]

    def _preprocess_image_features(
        self,
        processor,
        entries: list[MediaArtifactInput],
        image_kwargs: dict[str, Any],
        processor_device: Optional[str],
    ) -> tuple[
        list[torch.Tensor],
        torch.Tensor,
        list[Optional[dict[str, Any]]],
        list[tuple[str, bool]],
    ]:
        """Run image preprocessing and losslessly pack single-frame uint8 patches when enabled."""
        plan = self._resolve_packed_image_plan(processor, entries, image_kwargs)
        if plan is not None and plan.direct_uint8:
            direct_kwargs = {
                **image_kwargs,
                "do_rescale": False,
                "do_normalize": False,
                "temporal_patch_size": 1,
                "_sglang_skip_pixel_cast": True,
            }
            raw_features, raw_grid, raw_statuses = self._run_image_processor_chunked(
                processor, entries, direct_kwargs, processor_device
            )
            coerced = self._coerce_direct_uint8_features(
                raw_features, raw_grid, expected_width=3 * plan.patch_elems
            )
            if coerced is not None:
                return coerced, raw_grid, [plan.spec] * len(entries), raw_statuses

        features, image_grid_thw, statuses = self._run_image_processor_chunked(
            processor, entries, image_kwargs, processor_device
        )
        if plan is None:
            return features, image_grid_thw, [None] * len(entries), statuses

        packed_features: list[torch.Tensor] = []
        packed_specs: list[Optional[dict[str, Any]]] = []
        for feature, grid in zip(features, image_grid_thw):
            packed = (
                pack_affine_pixel_patches(
                    feature,
                    lut_target=plan.lut_target,
                    lut_fp32=plan.lut_fp32,
                    channels=3,
                    temporal_repeat=plan.temporal_patch_size,
                    patch_elems=plan.patch_elems,
                )
                if int(grid[0]) == 1
                else None
            )
            if packed is not None:
                packed_features.append(packed)
                packed_specs.append(plan.spec)
            else:
                packed_features.append(feature)
                packed_specs.append(None)
        return packed_features, image_grid_thw, packed_specs, statuses

    def _derive_content_bound_feature_hash(
        self,
        entry: MediaArtifactInput,
        feature: torch.Tensor,
        grid: torch.Tensor,
        packed_spec: Optional[dict[str, Any]],
        exec_device: str,
        oom_retried: bool,
    ) -> int:
        decode_backend = self._decoded_media_backend(entry.media)
        variant = (
            f"{decode_backend}:{exec_device}:oom_retry"
            if oom_retried
            else f"{decode_backend}:{exec_device}"
        )
        return derive_artifact_feature_hash(
            entry.artifact_key,
            modality=entry.modality.name.lower(),
            metadata=(
                tuple(int(v) for v in grid.tolist()),
                str(feature.dtype),
                tuple(feature.shape),
                packed_spec is not None,
            ),
            variant=variant,
        )

    def _resolve_artifact_feature_hashes(
        self,
        entries: list[MediaArtifactInput],
        features: list[torch.Tensor],
        image_grid_thw: torch.Tensor,
        packed_specs: list[Optional[dict[str, Any]]],
        exec_statuses: list[tuple[str, bool]],
        *,
        preprocess_cache_enabled: bool,
    ) -> list[int]:
        use_batch_only = should_use_batch_only_media_identity(
            preprocess_cache_enabled=preprocess_cache_enabled
        )
        skip_hash = not use_batch_only and should_skip_mm_content_hash(
            preprocess_cache_enabled=preprocess_cache_enabled
        )
        feature_hashes = [0] * len(entries)
        tensor_indices: list[int] = []
        tensor_specs = []
        for idx, (
            entry,
            feature,
            grid,
            packed_spec,
            (exec_device, oom_retried),
        ) in enumerate(
            zip(entries, features, image_grid_thw, packed_specs, exec_statuses)
        ):
            if use_batch_only and entry.uncached_identity is not None:
                feature_hashes[idx] = int.from_bytes(entry.uncached_identity, "big")
            elif not use_batch_only and entry.artifact_key_binds_content:
                feature_hashes[idx] = self._derive_content_bound_feature_hash(
                    entry, feature, grid, packed_spec, exec_device, oom_retried
                )
            elif skip_hash:
                feature_hashes[idx] = int.from_bytes(next_uncached_identity(), "big")
            else:
                tensor_indices.append(idx)
                tensor_specs.append(
                    {"feature": (feature, grid), "namespace": entry.artifact_key}
                )
        if tensor_specs:
            computed = resolve_multimodal_item_hashes(
                tensor_specs,
                preprocess_cache_enabled=(
                    False if use_batch_only else preprocess_cache_enabled
                ),
                force_compute=use_batch_only,
            )
            for idx, digest_int in zip(tensor_indices, computed):
                feature_hashes[idx] = digest_int
        return feature_hashes

    def prepare_artifact_batch(
        self,
        entries: list[MediaArtifactInput],
        *,
        processor=None,
    ) -> list[QwenVLImagePreprocessArtifact]:
        """Preprocess image or video cache misses without retaining prompt-specific state."""
        if not entries:
            return []

        processor, _ = self._resolve_processor(processor)
        if entries[0].modality == Modality.VIDEO:
            return self._prepare_video_artifact_batch(entries, processor)
        image_kwargs = dict(self.image_config or {})
        processor_device = None
        if (
            isinstance(processor.image_processor, BaseImageProcessor)
            and not self.disable_fast_image_processor
        ):
            processor_device = self._fast_image_processor_device(processor)
            if processor_device is not None:
                image_kwargs["device"] = processor_device

        (
            features,
            image_grid_thw,
            packed_specs,
            exec_statuses,
        ) = self._preprocess_image_features(
            processor, entries, image_kwargs, processor_device
        )

        feature_hashes = self._resolve_artifact_feature_hashes(
            entries,
            features,
            image_grid_thw,
            packed_specs,
            exec_statuses,
            preprocess_cache_enabled=self.mm_preprocess_cache.enabled,
        )

        artifacts = [
            QwenVLImagePreprocessArtifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                feature_hash=feature_hash,
                feature=feature,
                model_specific_data=(
                    {
                        "image_grid_thw": grid.unsqueeze(0),
                        PACKED_PIXEL_PATCHES_KEY: packed_spec,
                    }
                    if packed_spec is not None
                    else {"image_grid_thw": grid.unsqueeze(0)}
                ),
                cache_feature=(
                    copy_to_host(feature)
                    if entry.retain
                    and not oom_retried
                    and feature.device.type == "cuda"
                    else None
                ),
                cpu_oom_fallback=oom_retried,
            )
            for (
                entry,
                feature,
                grid,
                feature_hash,
                packed_spec,
                (_, oom_retried),
            ) in zip(
                entries,
                features,
                image_grid_thw,
                feature_hashes,
                packed_specs,
                exec_statuses,
            )
        ]
        return artifacts

    def _collect_artifact_grids(
        self,
        artifacts: Sequence[QwenVLImagePreprocessArtifact],
        key: str,
        name: str,
    ) -> tuple[Optional[torch.Tensor], tuple[tuple[int, int, int], ...]]:
        if not artifacts:
            return None, ()
        grids = []
        for a in artifacts:
            grid = self._as_grid_batch(a.model_specific_data.get(key))
            if grid is None or grid.shape[0] != 1:
                raise ValueError(
                    f"Each Qwen-VL {name} artifact requires one {name} grid"
                )
            grids.append(grid)
        cat = torch.cat(grids, dim=0)
        return cat, tuple(tuple(int(v) for v in row.tolist()) for row in cat)

    def compose_media_artifacts(
        self,
        prompt_ids: list[int],
        image_artifacts: Sequence[QwenVLImagePreprocessArtifact],
        video_artifacts: Sequence[QwenVLImagePreprocessArtifact] = (),
    ) -> Optional[MultimodalProcessorOutput]:
        """Compose prompt tokens and request-owned items from cached images and videos.

        Returns None when the prompt cannot be aligned with the prepared
        artifacts; the caller falls back to _process_mm_data_uncached.
        """
        image_grid_thw, img_grid_key = self._collect_artifact_grids(
            image_artifacts, "image_grid_thw", "image"
        )
        video_grid_thw, vid_grid_key = self._collect_artifact_grids(
            video_artifacts, "video_grid_thw", "video"
        )
        spg_parts = [
            torch.as_tensor(a.model_specific_data["second_per_grid_ts"])
            for a in video_artifacts
            if "second_per_grid_ts" in a.model_specific_data
        ]
        second_per_grid_ts = torch.cat(spg_parts, dim=0) if spg_parts else None

        try:
            if not video_artifacts:
                input_ids_list, image_offsets, mrope_positions, mrope_position_delta = (
                    self._build_image_prompt_template(prompt_ids, img_grid_key)
                )
                video_offsets: list[list[tuple[int, int]]] = []
            else:
                input_ids_list, image_offsets, video_offsets = (
                    self._expand_media_prompt_ids(
                        prompt_ids,
                        img_grid_key,
                        vid_grid_key,
                        tuple(a.video_timestamps for a in video_artifacts),
                    )
                )
                mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
                    spatial_merge_size=self._spatial_merge_size,
                    image_token_id=self.mm_tokens.image_token_id,
                    video_token_id=self.mm_tokens.video_token_id,
                    vision_start_token_id=self.vision_start_token_id,
                    model_type=self.model_type,
                    tokens_per_second=self._tokens_per_second,
                    input_ids=torch.tensor(input_ids_list, dtype=torch.long).unsqueeze(
                        0
                    ),
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                )
                if mrope_positions.ndim == 3:
                    mrope_positions = mrope_positions.squeeze(1)
        except ValueError as exc:
            if "prompt placeholders" not in str(exc):
                raise
            logger.debug(
                "Qwen-VL fast path skipped after normalization (%s); "
                "falling back to full preprocessing",
                exc,
            )
            return None

        cache_enabled = self.mm_preprocess_cache.enabled
        prebind_uncached = (
            not cache_enabled
            and self.processor_fingerprint is not None
            and should_skip_mm_content_hash(preprocess_cache_enabled=False)
        )
        fingerprint = self.processor_fingerprint
        mm_items = []
        for modality, artifacts_list, offsets_list in (
            (Modality.IMAGE, image_artifacts, [[o] for o in image_offsets]),
            (Modality.VIDEO, video_artifacts, video_offsets),
        ):
            for artifact, offsets in zip(artifacts_list, offsets_list):
                item = MultimodalDataItem(
                    modality=modality,
                    feature=artifact.feature,
                    offsets=offsets,
                    model_specific_data=(
                        deepcopy(artifact.model_specific_data)
                        if cache_enabled
                        else dict(artifact.model_specific_data)
                    ),
                )
                raw_identity = (
                    next_uncached_identity()
                    if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
                    else artifact.feature_hash.to_bytes(32, "big")
                )
                if prebind_uncached and modality == Modality.IMAGE:
                    item.processor_fingerprint = fingerprint
                    item.set_identity(raw_identity)
                elif fingerprint is not None:
                    # assign raw identity then bind via MultimodalDataItem's canonical
                    # helper before padding so pad values and padded_input_ids run once
                    item.identity = raw_identity
                    item.bind_processor_fingerprint(fingerprint)
                else:
                    item.set_identity(raw_identity)
                mm_items.append(item)

        padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
            input_ids_list, mm_items
        )
        feature_transport = self.__dict__.get("_feature_transport")
        if feature_transport is not None and feature_transport.use_cuda_ipc:
            with self._inline_base_gpu_context():
                mm_items = self._prepare_mm_items_for_transport(mm_items)
        else:
            mm_items = self._prepare_mm_items_for_transport(mm_items)
        self._mark_cuda_ipc_features_for_deferred_reconstruction(mm_items)
        return MultimodalProcessorOutput(
            input_ids=input_ids_list,
            padded_input_ids=padded_input_ids,
            mm_items=mm_items,
            im_start_id=self.vision_start_token_id,
            im_end_id=self.vision_end_token_id,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
            causal_media_prefix=self.model_type == "qwen2_5_vl",
        )

    def finalize_cache_identities(self, output: MultimodalProcessorOutput) -> None:
        # Only positions derived by this processor can attest to a reusable prefix.
        derived_positions = output.causal_media_prefix
        super().finalize_cache_identities(output)
        output.causal_media_prefix &= derived_positions

    def _normalize_prompt_for_fast_path(
        self,
        input_text,
        expected_image_count: int,
        expected_video_count: int = 0,
    ):
        # Non-string input (list of ints) is already in the pre-tokenized shape
        # build_input_ids expects; only string prompts need placeholder rewriting.
        if not isinstance(input_text, str):
            return input_text
        native = self.mm_tokens.image_token
        normalized, count = self.mm_tokens.image_token_regex.subn(native, input_text)
        if count != expected_image_count:
            logger.debug(
                "Qwen-VL fast path skipped: %d image placeholder(s) in prompt "
                "vs %d prepared artifact(s); falling back to full preprocessing",
                count,
                expected_image_count,
            )
            return None
        if expected_video_count:
            video_regex = self.mm_tokens.video_token_regex
            video_count = (
                len(video_regex.findall(normalized)) if video_regex is not None else 0
            )
            if video_count != expected_video_count:
                logger.debug(
                    "Qwen-VL fast path skipped: %d video placeholder(s) vs %d artifact(s)",
                    video_count,
                    expected_video_count,
                )
                return None
        return normalized

    def _tokenize_image_prompt(
        self,
        input_text,
        *,
        image_count: int,
        video_count: int = 0,
        add_special_tokens: Optional[bool],
    ) -> Optional[list[int]]:
        if (
            isinstance(input_text, list)
            and not envs.SGLANG_MM_AVOID_RETOKENIZE.get()
            and not self.mm_preprocess_cache.enabled
            and self.model_type not in ("qwen3_vl", "qwen3_vl_moe")
        ):
            # preserve legacy decode+retokenize drift for newly migrated uncached
            # models without bypassing artifact preparation or mm_content_hashes
            input_text = self._image_prompt_tokenizer.decode(input_text)
        normalized_text = self._normalize_prompt_for_fast_path(
            input_text,
            expected_image_count=image_count,
            expected_video_count=video_count,
        )
        if not isinstance(normalized_text, str):
            return normalized_text
        if add_special_tokens is None:
            if self._prompt_starts_with_added_bos(
                self._image_prompt_tokenizer, normalized_text
            ):
                return self._image_prompt_tokenizer.encode(
                    normalized_text, add_special_tokens=False
                )
            return self._image_prompt_tokenizer.encode(normalized_text)
        return self._image_prompt_tokenizer.encode(
            normalized_text, add_special_tokens=add_special_tokens
        )

    def _expand_media_prompt_ids(
        self,
        prompt_ids: list[int],
        image_grids: tuple[tuple[int, int, int], ...],
        video_grids: tuple[tuple[int, int, int], ...],
        video_timestamps: tuple[Optional[tuple[float, ...]], ...],
    ) -> tuple[list[int], list[tuple[int, int]], list[list[tuple[int, int]]]]:
        """expand image and video placeholders directly in token-id space"""
        img_id, vid_id, aud_id = (
            self.IM_TOKEN_ID,
            self.VIDEO_TOKEN_ID,
            self.audio_token_id,
        )
        vs_id, ve_id = self.vision_start_token_id, self.vision_end_token_id
        merge_len = self._spatial_merge_size**2
        input_ids: list[int] = []
        image_offsets: list[tuple[int, int]] = []
        video_offsets: list[list[tuple[int, int]]] = []
        img_idx = vid_idx = cur = 0
        mismatch = "Qwen-VL media artifacts do not match prompt placeholders"

        for pos, token_id in enumerate(prompt_ids):
            if token_id != img_id and token_id != vid_id:
                if aud_id is not None and token_id == aud_id:
                    raise ValueError(mismatch)
                continue
            if vs_id is not None and (pos == 0 or prompt_ids[pos - 1] != vs_id):
                raise ValueError(mismatch)
            input_ids.extend(prompt_ids[cur:pos])
            if token_id == img_id:
                if img_idx >= len(image_grids):
                    raise ValueError(mismatch)
                t, h, w = image_grids[img_idx]
                start = len(input_ids)
                input_ids.extend([img_id] * ((t * h * w) // merge_len))
                image_offsets.append((start, len(input_ids) - 1))
                img_idx += 1
            else:
                if vid_idx >= len(video_grids):
                    raise ValueError(mismatch)
                t, h, w = video_grids[vid_idx]
                timestamps = video_timestamps[vid_idx]
                if timestamps is None:
                    start = len(input_ids)
                    input_ids.extend([vid_id] * ((t * h * w) // merge_len))
                    video_offsets.append([(start, len(input_ids) - 1)])
                else:
                    frame_len = (h * w) // merge_len
                    frame_offsets: list[tuple[int, int]] = []
                    for curr_time in timestamps:
                        input_ids.extend(
                            self._image_prompt_tokenizer.encode(
                                f"<{curr_time:.1f} seconds>", add_special_tokens=False
                            )
                        )
                        if vs_id is not None:
                            input_ids.append(vs_id)
                        frame_start = len(input_ids)
                        input_ids.extend([vid_id] * frame_len)
                        frame_offsets.append((frame_start, len(input_ids) - 1))
                        if ve_id is not None:
                            input_ids.append(ve_id)
                    video_offsets.append(frame_offsets)
                vid_idx += 1
            cur = pos + 1

        if img_idx != len(image_grids) or vid_idx != len(video_grids):
            raise ValueError(mismatch)
        input_ids.extend(prompt_ids[cur:])
        return input_ids, image_offsets, video_offsets

    def _expand_image_prompt_ids(
        self, prompt_ids: list[int], grid_key: tuple
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Expand single image placeholders directly in token-id space."""
        input_ids, image_offsets, _ = self._expand_media_prompt_ids(
            prompt_ids, grid_key, (), ()
        )
        return input_ids, image_offsets

    def _build_image_prompt_template(self, prompt_ids: list[int], grid_key: tuple):
        input_ids_list, offsets = self._expand_image_prompt_ids(prompt_ids, grid_key)
        # Single-frame image-only M-RoPE positions depend purely on (seq_len, offsets, grid_key).
        if self.model_type in (
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen4_exp",
            "intern_s2_preview",
            "interns2_mobius",
            "cosmos3_omni",
        ) and all(row[0] == 1 for row in grid_key):
            mrope_result = IMAGE_MROPE_TEMPLATE_CACHE.get_or_build(
                input_len=len(input_ids_list),
                offsets=tuple(offsets),
                grid_key=grid_key,
                spatial_merge_size=self._spatial_merge_size,
            )
            if mrope_result is not None:
                mrope_positions, mrope_position_delta = mrope_result
                return input_ids_list, offsets, mrope_positions, mrope_position_delta

        image_grid_thw = torch.tensor(grid_key, dtype=torch.long)

        template_items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=None,
                offsets=[offset],
                model_specific_data={"image_grid_thw": grid.unsqueeze(0)},
            )
            for grid, offset in zip(image_grid_thw, offsets)
        ]
        mrope_result = self._compute_image_only_mrope_positions_from_offsets(
            input_len=len(input_ids_list),
            mm_items=template_items,
            dtype=torch.long,
            device=torch.device("cpu"),
        )
        if mrope_result is None:
            mrope_result = self.compute_mrope_positions(input_ids_list, template_items)
        mrope_positions, mrope_position_delta = mrope_result
        if mrope_positions is not None and mrope_positions.ndim == 3:
            mrope_positions = mrope_positions.squeeze(1)
        return input_ids_list, offsets, mrope_positions, mrope_position_delta

    async def _preprocess_videos(self, videos):
        """Sample and resize a request's videos in one job, so none waits holding frames."""
        return await self.video_preprocess_executor.run_to_completion(
            partial(
                preprocess_videos_sync,
                videos,
                self.video_config,
                self.retry_on_cpu_after_gpu_oom,
            ),
        )

    async def _process_mm_data_uncached(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        entry_time = time.perf_counter()
        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=request_obj.video_data,
            audio_data=request_obj.audio_data,
            multimodal_tokens=self.mm_tokens,
        )
        load_time = time.perf_counter()
        rid = getattr(request_obj, "rid", "anonymous_rid")

        video_metadata = None
        # a precomputed video is already a processor output; the rest still decode
        decodes_videos = any(
            not isinstance(video, dict) for video in base_output.videos or ()
        )
        async with (
            self._hold_decode_slot(base_output) if decodes_videos else nullcontext()
        ):
            if decodes_videos:
                videos_processed = await self._preprocess_videos(base_output.videos)
                base_output.videos, video_metadata = map(list, zip(*videos_processed))
                del videos_processed

            preprocess_time = time.perf_counter()

            processor_kwargs = {}
            add_special_tokens = (
                request_obj.embedding_add_special_tokens
                if isinstance(request_obj, EmbeddingReqInput)
                else None
            )
            if add_special_tokens is not None:
                processor_kwargs["add_special_tokens"] = add_special_tokens
            processor_video_config = _get_processor_video_config(
                self.video_config, video_metadata
            )
            if processor_video_config is not None:
                processor_kwargs["processor_video_config"] = processor_video_config

            # NOTE: for qwen3-vl, video_meta need to be passed in, since do_sample_frames is already done in preprocess_video
            if self.hf_config.model_type in _QWEN_TIMESTAMP_VIDEO_MODEL_TYPES:
                processor_kwargs.update(
                    video_metadata=video_metadata,
                    do_sample_frames=False,
                )

            if self._hf_processor_takes_input_ids and isinstance(
                base_output.input_ids, list
            ):
                # Re-encoding the decoded prompt would turn control-token text in the
                # messages into control ids; the processor prefers ids over the text.
                processor_kwargs["input_ids"] = base_output.input_ids

            mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
                base_output, self.mm_tokens, **processor_kwargs
            )

        self._mark_cuda_ipc_features_for_deferred_reconstruction(mm_items)

        audio_feature_lengths = None

        if self.model_type == "qwen3_omni_moe":
            audio_item = next((mm for mm in mm_items if mm.is_audio()), None)
            if audio_item:
                audio_feature_lengths = torch.sum(
                    audio_item.feature_attention_mask, dim=1
                )

        second_per_grid_ts = self._get_processor_output_value(ret, "second_per_grid_ts")
        if second_per_grid_ts is None:
            second_per_grid_ts = self._get_processor_output_value(
                ret, "video_second_per_grid"
            )

        process_time = time.perf_counter()

        input_ids = input_ids.flatten()
        base_input_ids = getattr(base_output, "input_ids", None)
        if (
            isinstance(base_input_ids, list)
            and len(base_input_ids) == input_ids.numel()
        ):
            # reuse preprocess input if it already carries list of input_ids
            input_ids_list = base_input_ids
        else:
            input_ids_list = input_ids.tolist()

        # look for if padded_input_ids already exists before computing
        padded_input_ids = self._get_processor_output_value(ret, "padded_input_ids")
        if padded_input_ids is None:
            padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
                input_ids_list, mm_items
            )
        elif isinstance(padded_input_ids, torch.Tensor):
            # reuse existing padded_input_ids
            padded_input_ids = padded_input_ids.flatten().tolist()
        else:
            padded_input_ids = list(padded_input_ids)

        image_grid_thw = self._get_grid_from_output_or_items(
            ret, mm_items, "image_grid_thw", Modality.IMAGE, image_data
        )
        video_grid_thw = self._get_grid_from_output_or_items(
            ret,
            mm_items,
            "video_grid_thw",
            Modality.VIDEO,
            request_obj.video_data,
        )

        mrope_result = self._get_precomputed_mrope_from_output(ret)
        has_causal_media_positions = (
            self.model_type == "qwen2_5_vl"
            and mrope_result is None
            and not request_obj.audio_data
            and not any(
                self._is_preprocessed_input(item) for item in (image_data or ())
            )
            and not any(
                self._is_preprocessed_input(item)
                for item in (request_obj.video_data or ())
            )
        )
        if mrope_result is None:
            if (
                video_grid_thw is None
                and second_per_grid_ts is None
                and audio_feature_lengths is None
            ):
                mrope_result = self._compute_image_only_mrope_positions_from_offsets(
                    input_len=input_ids.numel(),
                    mm_items=mm_items,
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
        if mrope_result is None:
            mrope_result = MRotaryEmbedding.get_rope_index(
                spatial_merge_size=self._spatial_merge_size,
                image_token_id=self.mm_tokens.image_token_id,
                video_token_id=self.mm_tokens.video_token_id,
                vision_start_token_id=self.vision_start_token_id,
                model_type=self.model_type,
                tokens_per_second=self._tokens_per_second,
                # use the expanded token ids
                input_ids=input_ids.unsqueeze(0),
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                use_audio_in_video=False,
                audio_seqlens=audio_feature_lengths,
                audio_token_id=getattr(self.hf_config, "audio_token_id", None),
                audio_start_token_id=self.audio_start_token_id,
                position_id_per_seconds=getattr(
                    self.hf_config, "position_id_per_seconds", None
                ),
            )

        mrope_positions, mrope_position_delta = mrope_result
        if mrope_positions.ndim == 3:
            mrope_positions = mrope_positions.squeeze(1)
        get_rope_index_time = time.perf_counter()
        logger.debug(
            f"[QwenVLProcessor Perf] {rid=}, "
            f"load_time: {(load_time - entry_time) * 1000:.2f} ms, "
            f"preprocess_time: {(preprocess_time - load_time) * 1000:.2f} ms, "
            f"process_time: {(process_time - preprocess_time) * 1000:.2f} ms, "
            f"get_rope_index_time: {(get_rope_index_time - process_time) * 1000:.2f} ms, "
            f"total_time: {(get_rope_index_time - entry_time) * 1000:.2f} ms"
        )

        return MultimodalProcessorOutput(
            input_ids=input_ids_list,
            padded_input_ids=padded_input_ids,
            mm_items=mm_items,
            im_start_id=self.vision_start_token_id,
            im_end_id=self.vision_end_token_id,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
            causal_media_prefix=has_causal_media_positions,
        )

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        video_data = request_obj.video_data
        has_images = bool(image_data)
        has_videos = bool(video_data)
        cache_enabled = self.mm_preprocess_cache.enabled
        use_video_artifacts = (
            has_videos
            and cache_enabled
            and not self._hf_processor_takes_input_ids
            and self.model_type in _QWEN_CACHED_VIDEO_MODEL_TYPES
            and not any(self._is_preprocessed_input(item) for item in video_data)
        )
        if (
            not (has_images or has_videos)
            or request_obj.audio_data
            or (has_videos and not use_video_artifacts)
            or (
                has_images
                and any(self._is_preprocessed_input(item) for item in image_data)
            )
            or (not cache_enabled and not self.uses_media_artifacts_without_cache)
        ):
            return await self._process_mm_data_uncached(
                image_data, input_text, request_obj, *args, **kwargs
            )

        prepare_artifacts = (
            self.prepare_media_artifacts
            if cache_enabled
            else self.prepare_media_artifacts_without_cache
        )
        # Pre-tokenized list[int] image-only prompts that do not need legacy
        # decode+retokenize skip thread-pool submission and context-copy overhead.
        needs_legacy_retokenize = (
            isinstance(input_text, list)
            and not envs.SGLANG_MM_AVOID_RETOKENIZE.get()
            and not cache_enabled
            and self.model_type not in ("qwen3_vl", "qwen3_vl_moe")
        )
        if (
            isinstance(input_text, list)
            and not has_videos
            and not needs_legacy_retokenize
        ):
            image_artifacts = await prepare_artifacts(
                image_data,
                content_hashes=getattr(request_obj, "mm_content_hashes", None),
            )
            composed = self.compose_media_artifacts(input_text, image_artifacts)
            if composed is not None:
                return composed
            return await self._process_mm_data_uncached(
                image_data, input_text, request_obj, *args, **kwargs
            )

        # A multi-turn prompt takes tens of milliseconds to tokenize;
        # do it in a thread while media is loaded and preprocessed.
        with cpu_only_media_tasks():
            prompt_ids_future = self.io_executor.submit(
                self._tokenize_image_prompt,
                input_text,
                image_count=len(image_data) if has_images else 0,
                video_count=len(video_data) if has_videos else 0,
                add_special_tokens=(
                    request_obj.embedding_add_special_tokens
                    if isinstance(request_obj, EmbeddingReqInput)
                    else None
                ),
            )
        try:
            if not has_videos:
                image_artifacts = await prepare_artifacts(
                    image_data,
                    content_hashes=getattr(request_obj, "mm_content_hashes", None),
                )
                video_artifacts = []
            elif not has_images:
                image_artifacts = []
                video_artifacts = await self.prepare_media_artifacts(
                    video_data, modality=Modality.VIDEO
                )
            else:
                img_task = asyncio.create_task(
                    prepare_artifacts(
                        image_data,
                        content_hashes=getattr(request_obj, "mm_content_hashes", None),
                    )
                )
                vid_task = asyncio.create_task(
                    self.prepare_media_artifacts(video_data, modality=Modality.VIDEO)
                )
                try:
                    image_artifacts, video_artifacts = await asyncio.gather(
                        img_task, vid_task
                    )
                except BaseException:
                    for task in (img_task, vid_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(img_task, vid_task, return_exceptions=True)
                    raise
        except BaseException:
            # A failed or cancelled request must not keep its tokenization queued.
            prompt_ids_future.cancel()
            raise
        # avoid unconditional event-loop suspension when prompt tokenization already finished
        prompt_ids = await worker_result(prompt_ids_future)
        if prompt_ids is not None:
            composed = self.compose_media_artifacts(
                prompt_ids, image_artifacts, video_artifacts
            )
            if composed is not None:
                return composed
        return await self._process_mm_data_uncached(
            image_data, input_text, request_obj, *args, **kwargs
        )

    def _mark_cuda_ipc_features_for_deferred_reconstruction(self, mm_items):
        supports_deferred_reconstruction = get_mm().mm_enable_dp_encoder or (
            get_parallel().tp_size == 1
            and self.model_type in ("qwen3_vl", "qwen3_vl_moe")
        )
        if not (
            self.keep_mm_features_on_device
            and supports_deferred_reconstruction
            and self.model_type
            in ("qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe")
        ):
            return
        for item in mm_items:
            if item.is_image() or item.is_video():
                item.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
                    True
                )
