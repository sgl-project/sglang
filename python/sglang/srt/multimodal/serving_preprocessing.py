"""Where serving runs media preprocessing, and how many tokens an image takes."""

import copy
import weakref
from collections.abc import Mapping, MutableMapping
from typing import List, Optional, Tuple

import torch
from transformers import BaseImageProcessor
from transformers.image_processing_utils import get_size_dict
from transformers.image_utils import SizeDict

from sglang.srt import platforms
from sglang.srt.utils import is_cpu, is_npu, is_xpu

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_xpu = is_xpu()


def preprocessing_competes_with_the_scheduler(
    processor,
    *,
    disable_fast_image_processor: bool,
    rl_on_policy_target: Optional[str],
) -> bool:
    """Whether image preprocessing contends with the serving accelerator.

    The fast image processor runs inside the tokenizer process but may run on
    the same accelerator as the scheduler. A second preprocessing worker there
    adds device contention rather than CPU preprocessing parallelism.
    """
    if _is_cpu or rl_on_policy_target is not None:
        return False
    if disable_fast_image_processor:
        return False
    image_processor = getattr(processor, "image_processor", None)
    if not isinstance(image_processor, BaseImageProcessor):
        return False
    if _is_xpu or _is_npu:
        return True
    platform = platforms.current_platform
    return platform.is_cuda_alike()


def resolve_auto_mm_processor_worker_num(
    *, competes_with_the_scheduler: bool, declared: Optional[int]
) -> int:
    """The worker count to use when the user did not ask for one.

    Two workers overlap preprocessing that runs on the CPU, where the second
    thread is real parallelism: measured on Qwen2.5-VL with full-page images
    at 32-way concurrency, 4.46 -> 6.08 req/s on H200 and 7.07 -> 8.76 on
    GB300.

    The GPU path is capped at one worker even when a model declares more.
    A declaration records what its author measured on one platform and one
    image shape; contending for the device the scheduler is serving from is a
    property of the path itself, and it does not go away because a subclass
    asked for concurrency. Qwen-VL declares two and is the model that
    measures 9.30 -> 4.02 req/s on GB300 full-page images, so honouring the
    declaration here would exempt exactly the case that regresses.
    `--mm-processor-worker-num` still overrides this.
    """
    if competes_with_the_scheduler:
        return 1
    return 2 if declared is None else declared


def fast_image_processor_device(
    processor, *, base_gpu_id: int, rl_on_policy_target: Optional[str]
) -> Optional[str]:
    """The device for the fast image processor, or None to leave it unset."""
    if _is_cpu or rl_on_policy_target is not None:
        return "cpu"
    if _is_xpu:
        return "xpu"
    if _is_npu:
        if processor.__class__.__name__ == "Glm4vProcessor":
            # GLM-4V patch extraction exceeds the NPU tensor dimension limit.
            return "cpu"
        return "npu"
    platform = platforms.current_platform
    if not platform.is_cuda_alike():
        return None
    return f"{platform.device_type}:{base_gpu_id}"


def apply_npu_image_preprocess_patches(processor) -> None:
    """Patch the processor for the Ascend dims limit before it runs on NPU."""
    if processor.__class__.__name__ == "MiniMaxVLProcessor":
        # MiniMax's image/video processors create 10-dim tensors during
        # patch extraction, exceeding the Ascend 8-dim limit; patch them
        # (same pattern as qwen-vl / GLM-4.6V).
        from sglang.srt.hardware_backend.npu.modules.minimax_m3_processor import (
            npu_apply_minimax_m3_image_preprocess_patch,
            npu_apply_minimax_m3_video_preprocess_patch,
        )

        npu_apply_minimax_m3_image_preprocess_patch(processor.image_processor)
        if (
            hasattr(processor, "video_processor")
            and processor.video_processor is not None
        ):
            npu_apply_minimax_m3_video_preprocess_patch(processor.video_processor)
    elif processor.__class__.__name__ == "Glm5NextProcessor":
        from sglang.srt.hardware_backend.npu.modules.glm5_next_processor import (
            npu_apply_glm5_next_preprocess_patch,
        )

        npu_apply_glm5_next_preprocess_patch(processor)
    elif processor.__class__.__name__ not in {"Glm4vProcessor", "Glm46VProcessor"}:
        # For qwen-vl, the processor hits a reshape issue from the Ascend
        # dims restriction.
        from sglang.srt.hardware_backend.npu.modules.qwen_vl_processor import (
            npu_apply_qwen_image_preprocess_patch,
        )

        npu_apply_qwen_image_preprocess_patch()
    elif processor.__class__.__name__ == "Glm46VProcessor":
        from sglang.srt.hardware_backend.npu.modules.glm46v_processor import (
            npu_apply_glm46v_image_preprocess_patch,
        )

        npu_apply_glm46v_image_preprocess_patch()


def normalize_spatial_merge_size(value) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def get_vision_spatial_merge_size(hf_config) -> Optional[int]:
    vision_config = getattr(hf_config, "vision_config", None)
    if vision_config is None:
        thinker_config = getattr(hf_config, "thinker_config", None)
        vision_config = getattr(thinker_config, "vision_config", None)
    return normalize_spatial_merge_size(
        getattr(vision_config, "spatial_merge_size", None)
    )


_MISSING = object()
_IMAGE_TOKEN_SENTINEL = "\x00sglang_image_token\x00"
_PATCHIFY_IP_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_STANDARD_GRID_TOKEN_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def validate_image_merge_size(
    processor,
    image_config: Optional[dict],
    spatial_merge_size: Optional[int],
    *,
    require_saved_merge_size: bool = True,
) -> Optional[int]:
    """Ensure saved and configured image merge_size match model spatial_merge_size."""
    model_merge_size = normalize_spatial_merge_size(spatial_merge_size)
    if model_merge_size is None:
        return None
    has_configured = bool(image_config and "merge_size" in image_config)
    if has_configured:
        configured_merge_size = image_config["merge_size"]
        if normalize_spatial_merge_size(configured_merge_size) != model_merge_size:
            raise ValueError(
                f"mm_process_config['image']['merge_size'] ({configured_merge_size!r}) "
                f"must match model spatial_merge_size ({model_merge_size})"
            )
    if require_saved_merge_size or not has_configured:
        image_processor = getattr(processor, "image_processor", None)
        saved_merge_size = getattr(image_processor, "merge_size", _MISSING)
        if (
            saved_merge_size is not _MISSING
            and normalize_spatial_merge_size(saved_merge_size) != model_merge_size
        ):
            raise ValueError(
                f"image_processor.merge_size ({saved_merge_size!r}) must match "
                f"model spatial_merge_size ({model_merge_size})"
            )
    return model_merge_size


def _normalize_local_size(image_processor, raw_size, existing_size, token_kwargs):
    size_copy = None
    if raw_size is not None:
        if isinstance(raw_size, (dict, SizeDict)):
            if isinstance(existing_size, MutableMapping):
                size_copy = copy.copy(existing_size)
                for key, value in raw_size.items():
                    size_copy[key] = value
            else:
                size_copy = copy.copy(raw_size)
            if "shortest_edge" not in raw_size and "min_pixels" in raw_size:
                size_copy["shortest_edge"] = raw_size["min_pixels"]
            if "longest_edge" not in raw_size and "max_pixels" in raw_size:
                size_copy["longest_edge"] = raw_size["max_pixels"]
        else:
            default_to_square = getattr(image_processor, "default_to_square", True)
            size_dict = get_size_dict(raw_size, default_to_square=default_to_square)
            size_copy = (
                SizeDict(**size_dict)
                if isinstance(existing_size, SizeDict)
                else size_dict
            )
    elif isinstance(existing_size, MutableMapping):
        if "min_pixels" in token_kwargs or "max_pixels" in token_kwargs:
            size_copy = copy.copy(existing_size)
    if size_copy is not None:
        if "min_pixels" in token_kwargs:
            size_copy["shortest_edge"] = token_kwargs["min_pixels"]
        if "max_pixels" in token_kwargs:
            size_copy["longest_edge"] = token_kwargs["max_pixels"]
    return size_copy


def _apply_local_image_config(processor, token_kwargs: dict):
    image_processor = getattr(processor, "image_processor", None)
    if not isinstance(image_processor, BaseImageProcessor):
        return None
    local_processor = copy.copy(processor)
    local_image_processor = copy.copy(image_processor)
    existing_size = getattr(local_image_processor, "size", None)
    size_copy = _normalize_local_size(
        local_image_processor,
        token_kwargs.get("size"),
        existing_size,
        token_kwargs,
    )
    if size_copy is not None:
        local_image_processor.size = size_copy
    for key, value in token_kwargs.items():
        if key == "size" and size_copy is not None:
            continue
        setattr(local_image_processor, key, value)
    has_custom_get_patches = "get_number_of_image_patches" in image_processor.__dict__
    orig_get_patches = (
        image_processor.__dict__["get_number_of_image_patches"]
        if has_custom_get_patches
        else getattr(type(image_processor), "get_number_of_image_patches", None)
    )
    if callable(orig_get_patches):
        patch_overrides = dict(token_kwargs)
        if size_copy is not None and "size" in patch_overrides:
            patch_overrides["size"] = size_copy
        local_ip_ref = weakref.ref(local_image_processor)

        def _get_patches_with_overrides(height, width, images_kwargs=None):
            merged = dict(images_kwargs) if images_kwargs else {}
            merged.update(patch_overrides)
            if has_custom_get_patches:
                return orig_get_patches(height, width, merged)
            return orig_get_patches(local_ip_ref(), height, width, merged)

        local_image_processor.get_number_of_image_patches = _get_patches_with_overrides
    local_processor.image_processor = local_image_processor
    return local_processor


def _call_num_multimodal_tokens(processor, image_sizes, token_kwargs):
    if not token_kwargs:
        return processor._get_num_multimodal_tokens(image_sizes=image_sizes)
    local_processor = _apply_local_image_config(processor, token_kwargs)
    if local_processor is not None:
        try:
            return local_processor._get_num_multimodal_tokens(image_sizes=image_sizes)
        finally:
            local_processor.image_processor.__dict__.pop(
                "get_number_of_image_patches", None
            )
    return processor._get_num_multimodal_tokens(image_sizes=image_sizes, **token_kwargs)


def _count_image_tokens_from_inputs(
    processor,
    image_inputs,
    num_images: int,
    spatial_merge_size: Optional[int],
) -> Optional[List[int]]:
    replace_fn = getattr(processor, "replace_image_token", None)
    if not callable(replace_fn) or not isinstance(image_inputs, Mapping):
        return None
    if num_images == 0:
        return []
    image_processor = getattr(processor, "image_processor", None)
    local_processor = copy.copy(processor)
    local_processor.image_token = _IMAGE_TOKEN_SENTINEL
    if spatial_merge_size is not None and hasattr(image_processor, "merge_size"):
        local_image_processor = copy.copy(image_processor)
        local_image_processor.merge_size = spatial_merge_size
        local_processor.image_processor = local_image_processor
    counts: List[int] = []
    for idx in range(num_images):
        try:
            rendered = local_processor.replace_image_token(image_inputs, idx)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return None
        if not isinstance(rendered, str):
            return None
        count = rendered.count(_IMAGE_TOKEN_SENTINEL)
        if rendered != _IMAGE_TOKEN_SENTINEL * count:
            return None
        counts.append(count)
    return counts


def _is_patchify_image_processor(image_processor) -> bool:
    if image_processor is None:
        return False
    ip_cls = type(image_processor)
    try:
        cached = _PATCHIFY_IP_CACHE.get(ip_cls)
    except TypeError:
        cached = None
    if cached is None:
        cached = issubclass(ip_cls, BaseImageProcessor) and callable(
            getattr(ip_cls, "patchify", None)
        )
        try:
            _PATCHIFY_IP_CACHE[ip_cls] = cached
        except TypeError:
            pass
    if cached:
        return True
    if "patchify" in image_processor.__dict__:
        return issubclass(ip_cls, BaseImageProcessor) and callable(
            image_processor.__dict__["patchify"]
        )
    return False


def _uses_standard_grid_token_formula(
    processor, image_processor, merge_size: int
) -> bool:
    if "replace_image_token" in processor.__dict__:
        return False
    subkey = (type(image_processor), merge_size)
    try:
        cached = _STANDARD_GRID_TOKEN_CACHE.get(processor)
    except TypeError:
        cached = None
    if cached is not None and cached[0] == subkey:
        return cached[1]
    probe_grid = torch.tensor(
        [
            [1, 2 * merge_size, 2 * merge_size],
            [1, 2 * merge_size, 4 * merge_size],
            [1, 4 * merge_size, 2 * merge_size],
        ],
        dtype=torch.long,
    )
    result = _count_image_tokens_from_inputs(
        processor, {"image_grid_thw": probe_grid}, 3, merge_size
    ) == [4, 8, 8]
    try:
        _STANDARD_GRID_TOKEN_CACHE[processor] = (subkey, result)
    except TypeError:
        pass
    return result


def _resolve_no_resize_header_counts(
    processor,
    image_processor,
    image_sizes: List[Tuple[int, int]],
    image_config: Optional[dict],
    spatial_merge_size: Optional[int],
) -> Optional[List[int]]:
    if _is_patchify_image_processor(image_processor):
        patch_size = image_config.get("patch_size") if image_config else None
        if patch_size is None:
            patch_size = getattr(image_processor, "patch_size", None)
        if (
            type(patch_size) is int
            or (isinstance(patch_size, int) and not isinstance(patch_size, bool))
        ) and patch_size > 0:
            merge_size = spatial_merge_size or 1
            factor = patch_size * merge_size
            for height, width in image_sizes:
                if (
                    height <= 0
                    or width <= 0
                    or height % factor != 0
                    or width % factor != 0
                ):
                    raise ValueError(
                        f"Image size (height={height}, width={width}) with do_resize "
                        f"disabled must be positive multiples of {factor} "
                        f"(patch_size={patch_size}, merge_size={merge_size})"
                    )
            if _uses_standard_grid_token_formula(
                processor, image_processor, merge_size
            ):
                return [
                    (height // factor) * (width // factor)
                    for height, width in image_sizes
                ]
            grids = [
                [1, height // patch_size, width // patch_size]
                for height, width in image_sizes
            ]
            return _count_image_tokens_from_inputs(
                processor,
                {
                    "image_sizes": list(image_sizes),
                    "image_grid_thw": torch.tensor(grids, dtype=torch.long),
                },
                len(image_sizes),
                spatial_merge_size,
            )
    if not isinstance(image_processor, BaseImageProcessor):
        return None
    return _count_image_tokens_from_inputs(
        processor,
        {"image_sizes": list(image_sizes)},
        len(image_sizes),
        spatial_merge_size,
    )


def uses_default_hf_image_token_counts(processor, image_config: Optional[dict]) -> bool:
    if image_config:
        return False
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return True
    saved_do_resize = getattr(image_processor, "do_resize", _MISSING)
    return saved_do_resize is not False and saved_do_resize is not None


def resolve_hf_image_token_counts(
    processor,
    images: List,
    image_config: Optional[dict] = None,
    spatial_merge_size: Optional[int] = None,
    *,
    require_saved_merge_size: bool = True,
    processed_inputs=None,
) -> List[int]:
    """Per-image token counts from the HF processor's own helper."""
    assert images is not None
    image_sizes = [
        (
            tuple(image.shape[-2:])
            if isinstance(image, torch.Tensor)
            else (image.height, image.width)
        )
        for image in images
    ]
    image_processor = getattr(processor, "image_processor", None)
    if spatial_merge_size is None:
        if image_processor is not None:
            saved_merge_size = getattr(image_processor, "merge_size", None)
            spatial_merge_size = (
                saved_merge_size
                if type(saved_merge_size) is int and saved_merge_size > 0
                else normalize_spatial_merge_size(saved_merge_size)
            )
    elif type(spatial_merge_size) is not int or spatial_merge_size <= 0:
        spatial_merge_size = normalize_spatial_merge_size(spatial_merge_size)
    if spatial_merge_size is not None:
        if image_config and "merge_size" in image_config:
            spatial_merge_size = validate_image_merge_size(
                processor,
                image_config,
                spatial_merge_size,
                require_saved_merge_size=require_saved_merge_size,
            )
        elif image_processor is not None:
            saved_merge_size = getattr(image_processor, "merge_size", _MISSING)
            if saved_merge_size is not _MISSING and (
                type(saved_merge_size) is not int
                or saved_merge_size != spatial_merge_size
            ):
                spatial_merge_size = validate_image_merge_size(
                    processor,
                    image_config,
                    spatial_merge_size,
                    require_saved_merge_size=require_saved_merge_size,
                )
    if image_config and "do_resize" in image_config:
        effective_do_resize = image_config["do_resize"]
    elif image_processor is not None:
        effective_do_resize = getattr(image_processor, "do_resize", _MISSING)
    else:
        effective_do_resize = _MISSING
    if effective_do_resize is False or effective_do_resize is None:
        no_resize_counts = (
            _count_image_tokens_from_inputs(
                processor, processed_inputs, len(images), spatial_merge_size
            )
            if processed_inputs is not None
            else None
        )
        if no_resize_counts is None:
            no_resize_counts = _resolve_no_resize_header_counts(
                processor,
                image_processor,
                image_sizes,
                image_config,
                spatial_merge_size,
            )
        if no_resize_counts is not None:
            return no_resize_counts
    if not image_config:
        mm_tokens = processor._get_num_multimodal_tokens(image_sizes=image_sizes)
    else:
        mm_tokens = _call_num_multimodal_tokens(
            processor, image_sizes, dict(image_config)
        )
    return [int(count) for count in mm_tokens.num_image_tokens]
