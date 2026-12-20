"""Where serving runs media preprocessing, and how many tokens an image takes."""

import copy
import logging
import traceback
import weakref
from collections.abc import Mapping, MutableMapping
from typing import Callable, List, Optional, Tuple, TypeVar

import torch
from transformers import BaseImageProcessor

from sglang.srt import platforms
from sglang.srt.utils import is_cpu, is_npu, is_xpu

logger = logging.getLogger(__name__)
T = TypeVar("T")

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_xpu = is_xpu()


def _preprocessing_forced_onto_cpu(
    *, rl_on_policy_target: Optional[str], mm_preprocessing_device: str
) -> bool:
    return (
        _is_cpu or rl_on_policy_target is not None or mm_preprocessing_device == "cpu"
    )


def is_cuda_out_of_memory(exc: BaseException) -> bool:
    """Whether `exc` is a GPU out-of-memory error.

    Matches the caching allocator's OutOfMemoryError and a RuntimeError (such
    as torch.AcceleratorError) raised by a CUDA call that ran out of memory.
    """
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def retry_on_cpu_after_gpu_oom(
    run: Callable[[], T],
    run_on_cpu: Callable[[], T],
    *,
    device: Optional[str],
    what: str,
) -> T:
    """Return `run()`, or `run_on_cpu()` if `run` runs out of memory on `device`.

    None or a CPU `device` just runs `run`.
    """
    if device is None or torch.device(device).type == "cpu":
        return run()
    try:
        return run()
    except RuntimeError as error:
        if not is_cuda_out_of_memory(error):
            raise
        # Its frames may also sit in a reference cycle, as a decode thread's
        # future holds its own traceback; only their locals hold the tensors.
        traceback.clear_frames(error.__traceback__)
    # Retried outside the except block: its traceback keeps the failed
    # attempt's GPU tensors alive, which empty_cache could not release.
    logger.warning("%s ran out of GPU memory on %s; retrying on CPU", what, device)
    platforms.current_platform.empty_cache()
    return run_on_cpu()


def preprocessing_competes_with_the_scheduler(
    processor,
    *,
    disable_fast_image_processor: bool,
    rl_on_policy_target: Optional[str],
    mm_preprocessing_device: str,
) -> bool:
    """Whether image preprocessing contends with the serving accelerator.

    The fast image processor runs inside the tokenizer process but may run on
    the same accelerator as the scheduler. A second preprocessing worker there
    adds device contention rather than CPU preprocessing parallelism.
    """
    if _preprocessing_forced_onto_cpu(
        rl_on_policy_target=rl_on_policy_target,
        mm_preprocessing_device=mm_preprocessing_device,
    ):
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
    processor,
    *,
    base_gpu_id: int,
    rl_on_policy_target: Optional[str],
    mm_preprocessing_device: str,
) -> Optional[str]:
    """The device for the fast image processor, or None to leave it unset."""
    if _preprocessing_forced_onto_cpu(
        rl_on_policy_target=rl_on_policy_target,
        mm_preprocessing_device=mm_preprocessing_device,
    ):
        return "cpu"
    if mm_preprocessing_device == "cuda":
        return f"cuda:{base_gpu_id}"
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
_IMAGE_TOKEN_SENTINEL = "\x00"


class _GridRow:
    __slots__ = ("_t", "_h", "_w")

    def __init__(self, t: int, h: int, w: int):
        self._t = t
        self._h = h
        self._w = w

    def prod(self) -> int:
        return self._t * self._h * self._w

    def __iter__(self):
        yield self._t
        yield self._h
        yield self._w

    def __getitem__(self, idx):
        return (self._t, self._h, self._w)[idx]

    def __len__(self) -> int:
        return 3

    def tolist(self) -> List[int]:
        return [self._t, self._h, self._w]


class _TokenCountProxy:
    __slots__ = ("_processor", "image_token", "image_processor")

    def __init__(self, processor, image_token: str, image_processor):
        self._processor = processor
        self.image_token = image_token
        self.image_processor = image_processor

    def __getattr__(self, name: str):
        processor = self._processor
        if name in processor.__dict__:
            return processor.__dict__[name]
        cls = type(processor)
        for base in cls.__mro__:
            if name in base.__dict__:
                attr = base.__dict__[name]
                for desc_base in type(attr).__mro__:
                    if "__get__" in desc_base.__dict__:
                        return desc_base.__dict__["__get__"](attr, self, cls)
                return attr
        raise AttributeError(f"{cls.__name__!r} object has no attribute {name!r}")


def validate_image_merge_size(
    processor,
    image_config: Optional[dict],
    spatial_merge_size: Optional[int],
    *,
    require_saved_merge_size: bool = True,
    check_saved_merge_size: bool = True,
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
    if check_saved_merge_size and (require_saved_merge_size or not has_configured):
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
    from transformers.image_processing_utils import get_size_dict
    from transformers.image_utils import SizeDict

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
            default_to_square = image_processor.default_to_square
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
        return local_processor._get_num_multimodal_tokens(image_sizes=image_sizes)
    return processor._get_num_multimodal_tokens(image_sizes=image_sizes, **token_kwargs)


def _count_image_tokens_from_inputs(
    processor,
    image_inputs,
    num_images: int,
    spatial_merge_size: Optional[int],
    image_processor=_MISSING,
    saved_merge_size=_MISSING,
) -> Optional[List[int]]:
    if type(image_inputs) is not dict and not isinstance(image_inputs, Mapping):
        return None
    if num_images == 0:
        if not callable(getattr(processor, "replace_image_token", None)):
            return None
        return []
    try:
        proc_dict = vars(processor)
    except TypeError:
        proc_dict = None
    if image_processor is _MISSING:
        image_processor = getattr(processor, "image_processor", None)
    local_image_processor = image_processor
    if spatial_merge_size is not None:
        if saved_merge_size is _MISSING:
            saved_merge_size = getattr(image_processor, "merge_size", _MISSING)
        if saved_merge_size is not _MISSING and saved_merge_size != spatial_merge_size:
            local_image_processor = copy.copy(image_processor)
            local_image_processor.merge_size = spatial_merge_size
    if proc_dict is not None and "replace_image_token" not in proc_dict:
        call_replace = getattr(type(processor), "replace_image_token", None)
        if not callable(call_replace):
            return None
        target = _TokenCountProxy(
            processor, _IMAGE_TOKEN_SENTINEL, local_image_processor
        )
        call_with_self = True
    else:
        if not callable(getattr(processor, "replace_image_token", None)):
            return None
        target = copy.copy(processor)
        target.image_token = _IMAGE_TOKEN_SENTINEL
        if local_image_processor is not image_processor:
            target.image_processor = local_image_processor
        call_replace = target.replace_image_token
        call_with_self = False
    has_soft_tokens = "num_soft_tokens_per_image" in image_inputs
    boi = getattr(processor, "boi_token", None) if has_soft_tokens else None
    eoi = getattr(processor, "eoi_token", None) if has_soft_tokens else None
    counts: List[int] = []
    for idx in range(num_images):
        try:
            rendered = (
                call_replace(target, image_inputs, idx)
                if call_with_self
                else call_replace(image_inputs, idx)
            )
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return None
        if type(rendered) is not str:
            return None
        count = rendered.count(_IMAGE_TOKEN_SENTINEL)
        if len(rendered) != count:
            if not (
                has_soft_tokens
                and type(boi) is str
                and type(eoi) is str
                and _IMAGE_TOKEN_SENTINEL not in boi
                and _IMAGE_TOKEN_SENTINEL not in eoi
                and rendered == f"{boi}{_IMAGE_TOKEN_SENTINEL * count}{eoi}"
            ):
                return None
        counts.append(count)
    return counts


def _resolve_no_resize_header_counts(
    processor,
    image_processor,
    image_sizes: List[Tuple[int, int]],
    image_config: Optional[dict],
    spatial_merge_size: Optional[int],
    saved_merge_size=_MISSING,
) -> Optional[List[int]]:
    if not isinstance(image_processor, BaseImageProcessor):
        return None
    if callable(getattr(type(image_processor), "patchify", None)) or (
        "patchify" in image_processor.__dict__
        and callable(image_processor.__dict__["patchify"])
    ):
        patch_size = image_config.get("patch_size") if image_config else None
        if patch_size is None:
            patch_size = getattr(image_processor, "patch_size", None)
        if (
            type(patch_size) is int
            or (isinstance(patch_size, int) and not isinstance(patch_size, bool))
        ) and patch_size > 0:
            merge_size = spatial_merge_size or 1
            factor = patch_size * merge_size
            grids = []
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
                grids.append(_GridRow(1, height // patch_size, width // patch_size))
            return _count_image_tokens_from_inputs(
                processor,
                {
                    "image_sizes": image_sizes,
                    "image_grid_thw": grids,
                },
                len(image_sizes),
                spatial_merge_size,
                image_processor,
                saved_merge_size,
            )
    pooling_kernel_size = (
        image_config.get("pooling_kernel_size") if image_config else None
    )
    if pooling_kernel_size is None:
        pooling_kernel_size = getattr(image_processor, "pooling_kernel_size", None)
    if (
        type(pooling_kernel_size) is int
        or (
            isinstance(pooling_kernel_size, int)
            and not isinstance(pooling_kernel_size, bool)
        )
    ) and pooling_kernel_size > 0:
        patch_size = image_config.get("patch_size") if image_config else None
        if patch_size is None:
            patch_size = getattr(image_processor, "patch_size", None)
        if (
            type(patch_size) is int
            or (isinstance(patch_size, int) and not isinstance(patch_size, bool))
        ) and patch_size > 0:
            for height, width in image_sizes:
                if (
                    height <= 0
                    or width <= 0
                    or height % patch_size != 0
                    or width % patch_size != 0
                ):
                    raise ValueError(
                        f"Image size (height={height}, width={width}) with do_resize "
                        f"disabled must be positive multiples of {patch_size} "
                        f"(patch_size={patch_size})"
                    )
            pool_area = pooling_kernel_size * pooling_kernel_size
            soft_tokens = [
                ((height // patch_size) * (width // patch_size)) // pool_area
                for height, width in image_sizes
            ]
            return _count_image_tokens_from_inputs(
                processor,
                {
                    "image_sizes": image_sizes,
                    "num_soft_tokens_per_image": soft_tokens,
                },
                len(image_sizes),
                spatial_merge_size,
                image_processor,
                saved_merge_size,
            )
    return _count_image_tokens_from_inputs(
        processor,
        {"image_sizes": image_sizes},
        len(image_sizes),
        spatial_merge_size,
        image_processor,
        saved_merge_size,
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
    if not image_config and spatial_merge_size is None:
        try:
            saved_do_resize = processor.image_processor.do_resize
        except AttributeError:
            saved_do_resize = True
        if saved_do_resize is not False and saved_do_resize is not None:
            mm_tokens = processor._get_num_multimodal_tokens(image_sizes=image_sizes)
            return [int(count) for count in mm_tokens.num_image_tokens]
    image_processor = getattr(processor, "image_processor", None)
    if image_config and "do_resize" in image_config:
        effective_do_resize = image_config["do_resize"]
    elif image_processor is not None:
        effective_do_resize = getattr(image_processor, "do_resize", _MISSING)
    else:
        effective_do_resize = _MISSING
    saved_merge_size = (
        getattr(image_processor, "merge_size", _MISSING)
        if image_processor is not None
        else _MISSING
    )
    if spatial_merge_size is None:
        if saved_merge_size is not _MISSING:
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
        elif saved_merge_size is not _MISSING and (
            type(saved_merge_size) is not int or saved_merge_size != spatial_merge_size
        ):
            spatial_merge_size = validate_image_merge_size(
                processor,
                image_config,
                spatial_merge_size,
                require_saved_merge_size=require_saved_merge_size,
            )
    if effective_do_resize is False or effective_do_resize is None:
        no_resize_counts = (
            _count_image_tokens_from_inputs(
                processor,
                processed_inputs,
                len(images),
                spatial_merge_size,
                image_processor,
                saved_merge_size,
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
                saved_merge_size,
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
