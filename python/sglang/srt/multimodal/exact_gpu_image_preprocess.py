"""Bit-exact GPU resize, normalization and patchify for Qwen2-VL-layout HF image processors.

HF's torchvision backend resizes CUDA images in float32, which differs from its
own CPU uint8 path by up to tens of levels on high-frequency content and needs
several float copies of every image. On CUDA, these processors compute the CPU
result instead with ``mm.resize_rgb``: torchvision's integer resampling, HF's
normalization through a lookup table built by HF itself, written straight into
the patch layout. Geometry and kwargs resolution stay HF's.
Combinations the kernel cannot reproduce keep HF's own CUDA path, as they did
without this wrapper.

The covered HF classes share Qwen2-VL's patch layout and differ in geometry:
Qwen2-VL (Qwen2-VL through Qwen3.6), GLM-4.1V/4.5V, GLM-4.6V, and GLM-5-Next,
which also zero-pads the resized image to its aligned canvas.
"""

import copy
import ctypes
import logging
import math
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from typing import Callable, Optional

import msgspec
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2.functional import InterpolationMode
from torchvision.transforms.v2.functional._geometry import (
    _do_native_uint8_resize_on_cpu,
)
from transformers.image_processing_utils import BatchFeature
from transformers.image_utils import (
    ChannelDimension,
    PILImageResampling,
    SizeDict,
    pil_torch_interpolation_mapping,
)
from transformers.models.glm4v import image_processing_glm4v as glm4v
from transformers.models.glm5_next import image_processing_glm5_next as glm5_next
from transformers.models.glm46v import image_processing_glm46v as glm46v
from transformers.models.qwen2_vl import image_processing_qwen2_vl as qwen2_vl
from transformers.utils import TensorType

from sglang.kernels import get_kernel
from sglang.srt.multimodal.fixed_resolution_plan import (
    RESOLUTION_GEOMETRY_PLAN_CACHE,
    BatchResizePlan,
)
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

_FILTERS = {
    InterpolationMode.BICUBIC: "bicubic",
    InterpolationMode.BILINEAR: "bilinear",
}
_MAX_INDEX = 2**31 - 1
_FAST_PREPROCESS_KWARG_KEYS = frozenset(
    {"return_tensors", "device", "do_rescale", "do_normalize", "temporal_patch_size"}
)
_PT_TENSOR_TYPES = (None, "pt", TensorType.PYTORCH)
_EXPLICIT_CHW_DATA_FORMATS = (ChannelDimension.FIRST, "channels_first")
_EXPLICIT_HWC_DATA_FORMATS = (ChannelDimension.LAST, "channels_last")
_CHW_DATA_FORMATS = (None, *_EXPLICIT_CHW_DATA_FORMATS)
_HWC_DATA_FORMATS = (None, *_EXPLICIT_HWC_DATA_FORMATS)
_LUT_CACHE_MAX_SIZE = 64
_LUT_CACHE: dict[tuple, Optional[torch.Tensor]] = {}
# Bounded per-device GPU LUT cache (<= 64 * 3 KiB = 192 KiB total VRAM across all configs).
_DEVICE_LUT_CACHE_MAX_SIZE = 64
_DEVICE_LUT_CACHE_LOCK = threading.Lock()
_DEVICE_LUT_CACHE: OrderedDict[tuple, torch.Tensor] = OrderedDict()
# Dedicated small per-device MemPools keep cached LUTs out of temporary fast-processor pools.
_DEVICE_LUT_MEM_POOLS: dict[int, torch.cuda.MemPool] = {}
_DIRECT_OUTPUT_DTYPES = (torch.bfloat16, torch.float16)
# Double-buffered thread-local pinned H2D staging for host RGB images (2 x 8 MiB = 16 MiB cap).
_HOST_H2D_STAGING_SLOT_BYTES = 8 << 20
_HOST_H2D_PIN_RETRY_DELAY_S = 30.0


class _HostImageH2DStaging(threading.local):
    """Per-thread double-buffered pinned staging for host RGB image uploads.

    Synchronizes each slot's recorded CUDA event before refilling it so an
    in-flight async H2D copy can never be overwritten.
    """

    def __init__(self) -> None:
        self.slots: Optional[list[torch.Tensor]] = None
        self.events: list[Optional[torch.cuda.Event]] = [None, None]
        self.next_slot: int = 0
        self.retry_at: float = 0.0


_host_h2d_staging = _HostImageH2DStaging()


def _acquire_host_h2d_slot(total_bytes: int) -> Optional[tuple[torch.Tensor, int]]:
    if total_bytes <= 0 or total_bytes > _HOST_H2D_STAGING_SLOT_BYTES:
        return None
    if _host_h2d_staging.slots is None:
        if (
            time.monotonic() < _host_h2d_staging.retry_at
            or not is_pin_memory_available()
        ):
            return None
        try:
            with torch.inference_mode(False):
                _host_h2d_staging.slots = [
                    torch.empty(
                        _HOST_H2D_STAGING_SLOT_BYTES,
                        dtype=torch.uint8,
                        pin_memory=True,
                    )
                    for _ in range(2)
                ]
        except RuntimeError:
            _host_h2d_staging.retry_at = time.monotonic() + _HOST_H2D_PIN_RETRY_DELAY_S
            return None
    slot = _host_h2d_staging.next_slot
    _host_h2d_staging.next_slot = 1 - slot
    event = _host_h2d_staging.events[slot]
    if event is not None:
        event.synchronize()
    return _host_h2d_staging.slots[slot], slot


# On x86 without AVX2, or with ATEN_CPU_CAPABILITY=default, torchvision resizes
# uint8 bilinear through float32 on the CPU, which the kernel does not reproduce.
_NATIVE_UINT8_BILINEAR = _do_native_uint8_resize_on_cpu(InterpolationMode.BILINEAR)


class _Canvas(msgspec.Struct, frozen=True):
    """The resized content size and the zero padding below and right of it."""

    height: int
    width: int
    pad_bottom: int = 0
    pad_right: int = 0


@lru_cache(maxsize=None)
def _warn_inexact_fallback(reason: str) -> None:
    logger.warning(
        "Image preprocessing keeps HF's CUDA path, which may differ from its "
        "CPU output: %s",
        reason,
    )


def _filter_for(resample) -> Optional[str]:
    if isinstance(resample, (PILImageResampling, int)):
        resample = pil_torch_interpolation_mapping.get(resample)
    return _FILTERS.get(resample)


def _inexact_config_reason(kwargs: dict, *, reads_size: bool) -> Optional[str]:
    filter_name = _filter_for(kwargs.get("resample"))
    if filter_name is None:
        return f"resample={kwargs.get('resample')!r} has no exact GPU kernel"
    if filter_name == "bilinear" and not _NATIVE_UINT8_BILINEAR:
        return "torchvision resizes uint8 bilinear in float32 on this CPU"
    if not kwargs.get("do_resize"):
        return "do_resize=False"
    size = kwargs.get("size")
    if reads_size and (size is None or not size.shortest_edge or not size.longest_edge):
        return "size lacks shortest_edge/longest_edge"
    return None


def _inexact_reason(
    images: list[torch.Tensor], kwargs: dict, *, reads_size: bool
) -> Optional[str]:
    config_reason = _inexact_config_reason(kwargs, reads_size=reads_size)
    if config_reason is not None:
        return config_reason
    first_device = images[0].device
    for image in images:
        if image.device != first_device:
            return "images span several devices"
        if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3:
            return "an input is not a uint8 RGB image"
        if image.numel() > _MAX_INDEX:
            return "image exceeds int32 indexing"
    return None


def _hashable_channel_param(value):
    return tuple(value) if isinstance(value, list) else value


def _normalization_table_key(image_processor, kwargs: dict) -> tuple:
    return (
        type(image_processor),
        kwargs["do_rescale"],
        kwargs["rescale_factor"],
        kwargs["do_normalize"],
        _hashable_channel_param(kwargs["image_mean"]),
        _hashable_channel_param(kwargs["image_std"]),
    )


def _normalization_table(image_processor, kwargs: dict) -> Optional[torch.Tensor]:
    """HF's own rescale/normalize applied to every uint8 value, per channel."""
    key = _normalization_table_key(image_processor, kwargs)
    if key in _LUT_CACHE:
        return _LUT_CACHE[key]

    pixels = torch.arange(256, dtype=torch.uint8).expand(1, 3, 1, 256).contiguous()
    table = image_processor.rescale_and_normalize(
        pixels,
        kwargs["do_rescale"],
        kwargs["rescale_factor"],
        kwargs["do_normalize"],
        kwargs["image_mean"],
        kwargs["image_std"],
    )
    lut = (
        None if table.dtype == torch.uint8 else table.to(torch.float32).reshape(3, 256)
    )
    if len(_LUT_CACHE) >= _LUT_CACHE_MAX_SIZE:
        _LUT_CACHE.clear()
    _LUT_CACHE[key] = lut
    return lut


def _device_normalization_table(
    lut: Optional[torch.Tensor],
    *,
    lut_key: tuple,
    device: torch.device,
    output_dtype: Optional[torch.dtype],
) -> Optional[torch.Tensor]:
    """Return a cached [3, 256] CUDA LUT in target dtype so resize_rgb skips CPU packing."""
    if lut is None:
        return None
    target_dtype = (
        output_dtype if output_dtype in _DIRECT_OUTPUT_DTYPES else torch.float32
    )
    # Keep CPU mock tests (fake CUDA tensors without a real CUDA device) on CPU LUTs.
    if device.type != "cuda" or not torch.cuda.is_available():
        return lut if target_dtype == torch.float32 else lut.to(target_dtype)

    device_index = (
        torch.cuda.current_device() if device.index is None else int(device.index)
    )
    resolved_device = torch.device("cuda", device_index)
    cache_key = (lut_key, device_index, target_dtype)
    with _DEVICE_LUT_CACHE_LOCK:
        cached = _DEVICE_LUT_CACHE.get(cache_key)
        if cached is not None:
            _DEVICE_LUT_CACHE.move_to_end(cache_key)
            return cached
        pool = _DEVICE_LUT_MEM_POOLS.get(device_index)
        if pool is None:
            with torch.cuda.device(resolved_device):
                pool = _DEVICE_LUT_MEM_POOLS[device_index] = torch.cuda.MemPool()

    with (
        torch.inference_mode(False),
        torch.cuda.device(resolved_device),
        torch.cuda.use_mem_pool(pool, device=resolved_device),
    ):
        device_lut = lut.to(device=resolved_device, dtype=target_dtype).contiguous()

    with _DEVICE_LUT_CACHE_LOCK:
        existing = _DEVICE_LUT_CACHE.get(cache_key)
        if existing is not None:
            _DEVICE_LUT_CACHE.move_to_end(cache_key)
            return existing
        while len(_DEVICE_LUT_CACHE) >= _DEVICE_LUT_CACHE_MAX_SIZE:
            _DEVICE_LUT_CACHE.popitem(last=False)
        _DEVICE_LUT_CACHE[cache_key] = device_lut
    return device_lut


def _size_signature(size):
    if isinstance(size, SizeDict):
        return ("SizeDict", size.shortest_edge, size.longest_edge)
    if isinstance(size, dict):
        return ("dict", tuple(sorted(size.items())))
    return size


def _instance_kwarg_default(image_processor, name: str):
    if name in image_processor.__dict__:
        return image_processor.__dict__[name]
    for cls in type(image_processor).__mro__:
        if name in cls.__dict__:
            return cls.__dict__[name]
    return None


def _resolve_device(device) -> torch.device:
    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _common_config_signature(image_processor) -> tuple:
    return (
        image_processor.do_resize,
        image_processor.resample,
        image_processor.do_rescale,
        image_processor.rescale_factor,
        image_processor.do_normalize,
        _hashable_channel_param(image_processor.image_mean),
        _hashable_channel_param(image_processor.image_std),
        image_processor.do_pad,
        image_processor.do_center_crop,
        image_processor.patch_size,
        image_processor.merge_size,
        image_processor.temporal_patch_size,
        image_processor.input_data_format,
        image_processor.data_format,
    )


def _cached_fast_preprocess_state(
    image_processor, *, config_signature: tuple
) -> tuple[dict, Optional[torch.Tensor], tuple]:
    """Resolve and validate default HF kwargs once per processor config signature."""
    cached = image_processor._exact_fast_cache
    if cached is not None and cached[0] == config_signature:
        return cached[1], cached[2], cached[3]

    defaults = {
        name: _instance_kwarg_default(image_processor, name)
        for name in image_processor._valid_kwargs_names
    }
    resolved = image_processor._standardize_kwargs(**defaults)
    image_processor._validate_preprocess_kwargs(**resolved)
    lut = _normalization_table(image_processor, resolved)
    lut_key = _normalization_table_key(image_processor, resolved)
    image_processor._exact_fast_cache = (config_signature, resolved, lut, lut_key)
    return resolved, lut, lut_key


def _classify_fast_images(
    images: list,
    *,
    target_device: torch.device,
    input_data_format,
) -> Optional[tuple[list[tuple[str, object]], tuple[tuple[int, int], ...]]]:
    """Validate RGB uint8 inputs (CUDA/CPU tensors, PIL RGB, NumPy HWC/CHW) before any H2D copy."""
    cuda_available = torch.cuda.is_available()
    specs: list[tuple[str, object]] = []
    shapes: list[tuple[int, int]] = []
    for image in images:
        if isinstance(image, torch.Tensor):
            if (
                image.dtype != torch.uint8
                or image.ndim != 3
                or image.numel() == 0
                or image.numel() > _MAX_INDEX
            ):
                return None
            if image.is_cuda:
                if image.device != target_device:
                    return None
                if image.shape[0] == 3 and input_data_format in _CHW_DATA_FORMATS:
                    specs.append(("cuda_chw", image))
                    shapes.append((int(image.shape[1]), int(image.shape[2])))
                elif (
                    image.shape[2] == 3
                    and image.shape[0] != 3
                    and input_data_format in _HWC_DATA_FORMATS
                ):
                    specs.append(("cuda_hwc", image))
                    shapes.append((int(image.shape[0]), int(image.shape[1])))
                else:
                    return None
            else:
                if not cuda_available:
                    return None
                if (
                    image.shape[0] == 3
                    and (
                        image.shape[2] != 3
                        or input_data_format in _EXPLICIT_CHW_DATA_FORMATS
                    )
                    and input_data_format in _CHW_DATA_FORMATS
                ):
                    specs.append(("cpu_chw", image))
                    shapes.append((int(image.shape[1]), int(image.shape[2])))
                elif (
                    image.shape[2] == 3
                    and (
                        image.shape[0] != 3
                        or input_data_format in _EXPLICIT_HWC_DATA_FORMATS
                    )
                    and input_data_format in _HWC_DATA_FORMATS
                ):
                    specs.append(("cpu_hwc", image))
                    shapes.append((int(image.shape[0]), int(image.shape[1])))
                else:
                    return None
        elif isinstance(image, Image.Image):
            if not cuda_available or image.mode != "RGB":
                return None
            width, height = image.size
            if width <= 0 or height <= 0 or width * height * 3 > _MAX_INDEX:
                return None
            specs.append(("pil_rgb", image))
            shapes.append((height, width))
        elif isinstance(image, np.ndarray):
            if (
                not cuda_available
                or image.dtype != np.uint8
                or image.ndim != 3
                or image.size == 0
                or image.size > _MAX_INDEX
            ):
                return None
            # Match HF's infer_channel_dimension_format when shape[0] == shape[2] == 3.
            if (
                image.shape[2] == 3
                and (
                    image.shape[0] != 3
                    or input_data_format in _EXPLICIT_HWC_DATA_FORMATS
                )
                and input_data_format in _HWC_DATA_FORMATS
            ):
                specs.append(("np_hwc", image))
                shapes.append((int(image.shape[0]), int(image.shape[1])))
            elif (
                image.shape[0] == 3
                and (
                    image.shape[2] != 3
                    or input_data_format in _EXPLICIT_CHW_DATA_FORMATS
                )
                and input_data_format in _CHW_DATA_FORMATS
            ):
                specs.append(("np_chw", image))
                shapes.append((int(image.shape[1]), int(image.shape[2])))
            else:
                return None
        else:
            return None
    return specs, tuple(shapes)


def _materialize_cuda_hwc(
    specs: list[tuple[str, object]], target_device: torch.device
) -> list[torch.Tensor]:
    """Convert validated RGB uint8 inputs into CUDA HWC [H, W, 3] tensors without CHW roundtrips."""
    # Pack contiguous host RGB HWC inputs into one double-buffered pinned DMA when
    # they fit the fixed 8 MiB staging slot (avoids multiple pageable H2D stalls
    # and extra read-only numpy copies).
    host_hwc_indices: list[int] = []
    host_hwc_bytes = 0
    for idx, (kind, image) in enumerate(specs):
        if kind == "pil_rgb":
            host_hwc_indices.append(idx)
            host_hwc_bytes += image.width * image.height * 3
        elif kind == "np_hwc" and image.flags.c_contiguous:
            host_hwc_indices.append(idx)
            host_hwc_bytes += image.nbytes

    staged_gpu: dict[int, torch.Tensor] = {}
    if host_hwc_indices:
        acquired = _acquire_host_h2d_slot(host_hwc_bytes)
        if acquired is not None:
            staging, slot = acquired
            base_ptr = staging.data_ptr()
            offset = 0
            spans: list[tuple[int, int, int, int, int]] = []
            for idx in host_hwc_indices:
                kind, image = specs[idx]
                if kind == "pil_rgb":
                    raw = image.tobytes()
                    nbytes = len(raw)
                    ctypes.memmove(base_ptr + offset, raw, nbytes)
                    spans.append((idx, offset, nbytes, image.height, image.width))
                else:
                    nbytes = image.nbytes
                    ctypes.memmove(base_ptr + offset, image.ctypes.data, nbytes)
                    spans.append((idx, offset, nbytes, image.shape[0], image.shape[1]))
                offset += nbytes
            with torch.cuda.device(target_device):
                gpu_blob = staging[:offset].to(target_device, non_blocking=True)
                _host_h2d_staging.events[slot] = torch.cuda.current_stream(
                    target_device
                ).record_event()
            for idx, start, nbytes, height, width in spans:
                staged_gpu[idx] = gpu_blob[start : start + nbytes].view(
                    height, width, 3
                )

    hwc_images: list[torch.Tensor] = []
    for idx, (kind, image) in enumerate(specs):
        if idx in staged_gpu:
            hwc_images.append(staged_gpu[idx])
        elif kind == "cuda_chw":
            hwc_images.append(image.permute(1, 2, 0))
        elif kind == "cuda_hwc":
            hwc_images.append(image)
        elif kind == "pil_rgb":
            arr = np.array(image, dtype=np.uint8, copy=True)
            hwc_images.append(
                torch.from_numpy(arr).to(target_device, non_blocking=True)
            )
        elif kind == "np_hwc":
            arr = (
                image
                if image.flags.c_contiguous and image.flags.writeable
                else np.array(image, dtype=np.uint8, copy=True)
            )
            hwc_images.append(
                torch.from_numpy(arr).to(target_device, non_blocking=True)
            )
        elif kind == "np_chw":
            arr = (
                image
                if image.flags.c_contiguous and image.flags.writeable
                else np.array(image, dtype=np.uint8, copy=True)
            )
            hwc_images.append(
                torch.from_numpy(arr)
                .to(target_device, non_blocking=True)
                .permute(1, 2, 0)
            )
        elif kind == "cpu_hwc":
            hwc_images.append(image.contiguous().to(target_device, non_blocking=True))
        else:  # cpu_chw
            hwc_images.append(
                image.contiguous().to(target_device, non_blocking=True).permute(1, 2, 0)
            )
    return hwc_images


def _geometry_config_key(image_processor, resolved: dict, *, family: str) -> tuple:
    if family == "qwen2_vl":
        return (
            family,
            resolved["patch_size"],
            resolved["merge_size"],
            resolved["size"].shortest_edge,
            resolved["size"].longest_edge,
        )
    if family == "glm5_next":
        return (
            family,
            resolved["patch_size"],
            resolved["merge_size"],
            resolved["temporal_patch_size"],
            resolved["patch_expand_factor"],
            resolved["min_image_tokens"],
            resolved["max_image_tokens"],
        )
    return (
        family,
        resolved["patch_size"],
        resolved["merge_size"],
        resolved["temporal_patch_size"],
        resolved["size"].shortest_edge,
        resolved["size"].longest_edge,
    )


def _resize_hwc_on_gpu_with_plan(
    hwc_images: list[torch.Tensor],
    *,
    batch_plan: BatchResizePlan,
    kwargs: dict,
    lut: Optional[torch.Tensor],
    lut_key: tuple,
    output_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute mm.resize_rgb using a cached BatchResizePlan, batching same-shape runs."""
    patch_size = kwargs["patch_size"]
    temporal_patch_size = kwargs["temporal_patch_size"]
    patches = (patch_size, kwargs["merge_size"], temporal_patch_size)
    filter_name = _filter_for(kwargs["resample"])
    target_device = hwc_images[0].device
    device_lut = _device_normalization_table(
        lut,
        lut_key=lut_key,
        device=target_device,
        output_dtype=output_dtype,
    )
    if device_lut is None:
        out_dtype = torch.uint8
    else:
        out_dtype = device_lut.dtype
    pixel_values = torch.empty(
        (batch_plan.total_patches, 3 * temporal_patch_size * patch_size**2),
        dtype=out_dtype,
        device=target_device,
    )
    resize_rgb = get_kernel("mm.resize_rgb")
    for run in batch_plan.runs:
        plan = run.plan
        run_len = run.end_index - run.start_index
        pad = (plan.pad_bottom, plan.pad_right)
        if run_len == 1:
            resize_rgb(
                hwc_images[run.start_index],
                plan.content_height,
                plan.content_width,
                filter=filter_name,
                reference="torchvision",
                pad=pad,
                lut=device_lut,
                patches=patches,
                out=pixel_values[run.row_start : run.row_end],
            )
        elif run_len * plan.source_height * plan.source_width * 3 <= _MAX_INDEX:
            batched = torch.stack(hwc_images[run.start_index : run.end_index], dim=0)
            resize_rgb(
                batched,
                plan.content_height,
                plan.content_width,
                filter=filter_name,
                reference="torchvision",
                pad=pad,
                lut=device_lut,
                patches=patches,
                out=pixel_values[run.row_start : run.row_end],
            )
        else:
            row_start = run.row_start
            for idx in range(run.start_index, run.end_index):
                row_end = row_start + plan.num_patches
                resize_rgb(
                    hwc_images[idx],
                    plan.content_height,
                    plan.content_width,
                    filter=filter_name,
                    reference="torchvision",
                    pad=pad,
                    lut=device_lut,
                    patches=patches,
                    out=pixel_values[row_start:row_end],
                )
                row_start = row_end

    image_grid_thw = torch.tensor(batch_plan.grid_thw_rows, dtype=torch.long)
    return pixel_values, image_grid_thw


def _try_fast_gpu_image_preprocess(
    image_processor,
    images,
    args: tuple,
    kwargs: dict,
    *,
    config_signature: tuple,
    family: str,
    canvas_of: Callable[[int, int, dict], _Canvas],
    reads_size: bool,
    output_dtype: Optional[torch.dtype] = None,
    max_gpu_bytes: Optional[int] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor, BatchResizePlan, dict]]:
    """Bypass HF kwargs/image-preparation overhead for standard RGB uint8 inputs on CUDA."""
    req_return_tensors = kwargs.get("return_tensors")
    if req_return_tensors is None:
        req_return_tensors = image_processor.return_tensors
    if (
        args
        or not isinstance(images, list)
        or not images
        or not (kwargs.keys() <= _FAST_PREPROCESS_KWARG_KEYS)
        or req_return_tensors not in _PT_TENSOR_TYPES
    ):
        return None

    req_device = kwargs.get("device")
    if req_device is None:
        req_device = image_processor.device
    if req_device is not None:
        target_device = _resolve_device(req_device)
        if target_device.type != "cuda":
            return None
    else:
        first = images[0]
        if not isinstance(first, torch.Tensor) or not first.is_cuda:
            return None
        target_device = first.device

    classified = _classify_fast_images(
        images,
        target_device=target_device,
        input_data_format=image_processor.input_data_format,
    )
    if classified is None:
        return None
    specs, shapes = classified

    resolved, lut, lut_key = _cached_fast_preprocess_state(
        image_processor,
        config_signature=config_signature,
    )
    req_do_rescale = kwargs.get("do_rescale", resolved["do_rescale"])
    req_do_normalize = kwargs.get("do_normalize", resolved["do_normalize"])
    req_temporal = kwargs.get("temporal_patch_size", resolved["temporal_patch_size"])
    if (
        req_do_rescale != resolved["do_rescale"]
        or req_do_normalize != resolved["do_normalize"]
        or req_temporal != resolved["temporal_patch_size"]
    ):
        if (
            isinstance(req_temporal, bool)
            or not isinstance(req_temporal, int)
            or req_temporal <= 0
        ):
            return None
        if (
            req_do_rescale != resolved["do_rescale"]
            or req_do_normalize != resolved["do_normalize"]
        ):
            if req_do_rescale or req_do_normalize:
                return None
            lut = None
        resolved = {
            **resolved,
            "do_rescale": req_do_rescale,
            "do_normalize": req_do_normalize,
            "temporal_patch_size": req_temporal,
        }
    if _inexact_config_reason(resolved, reads_size=reads_size) is not None:
        return None

    geo_key = _geometry_config_key(image_processor, resolved, family=family)
    batch_plan = RESOLUTION_GEOMETRY_PLAN_CACHE.get_or_build_batch_plan(
        shapes,
        geo_key,
        lambda h, w: _canvas_tuple(canvas_of(h, w, resolved)),
        patch_size=resolved["patch_size"],
        merge_size=resolved["merge_size"],
    )
    if (
        max_gpu_bytes is not None
        and batch_plan.total_estimated_gpu_bytes > max_gpu_bytes
    ):
        return None

    hwc_images = _materialize_cuda_hwc(specs, target_device)
    pixel_values, image_grid_thw = _resize_hwc_on_gpu_with_plan(
        hwc_images,
        batch_plan=batch_plan,
        kwargs=resolved,
        lut=lut,
        lut_key=lut_key,
        output_dtype=output_dtype,
    )
    return pixel_values, image_grid_thw, batch_plan, resolved


def _canvas_tuple(canvas: _Canvas) -> tuple[int, int, int, int]:
    return (canvas.height, canvas.width, canvas.pad_bottom, canvas.pad_right)


def _qwen2_vl_canvas(height: int, width: int, kwargs: dict) -> _Canvas:
    height, width = qwen2_vl.smart_resize(
        height,
        width,
        factor=kwargs["patch_size"] * kwargs["merge_size"],
        min_pixels=kwargs["size"].shortest_edge,
        max_pixels=kwargs["size"].longest_edge,
    )
    return _Canvas(height=height, width=width)


def _glm4v_canvas(smart_resize) -> Callable[[int, int, dict], _Canvas]:
    """GLM-4.1V and GLM-4.6V budget one temporal patch; each module has its own copy."""

    def canvas(height: int, width: int, kwargs: dict) -> _Canvas:
        height, width = smart_resize(
            num_frames=kwargs["temporal_patch_size"],
            height=height,
            width=width,
            temporal_factor=kwargs["temporal_patch_size"],
            factor=kwargs["patch_size"] * kwargs["merge_size"],
            min_pixels=kwargs["size"].shortest_edge,
            max_pixels=kwargs["size"].longest_edge,
        )
        return _Canvas(height=height, width=width)

    return canvas


_GLM4V_CANVAS = _glm4v_canvas(glm4v.smart_resize)
_GLM46V_CANVAS = _glm4v_canvas(glm46v.smart_resize)


def _glm5_next_canvas(height: int, width: int, kwargs: dict) -> _Canvas:
    # Glm5NextImageProcessor.resize: fit the content in the aligned canvas, pad the rest.
    temporal = kwargs["temporal_patch_size"]
    factor = kwargs["patch_size"] * kwargs["merge_size"] * kwargs["patch_expand_factor"]
    min_tokens = kwargs["min_image_tokens"]
    canvas_height, canvas_width = glm5_next.smart_resize(
        num_frames=temporal,
        height=height,
        width=width,
        temporal_factor=temporal,
        factor=factor,
        min_pixels=min_tokens,
        max_pixels=kwargs["max_image_tokens"],
    )
    scale = min(canvas_height / height, canvas_width / width)
    if temporal * height * width >= temporal * factor**2 * min_tokens:
        scale = min(1.0, scale)
    content_height = max(1, min(canvas_height, math.floor(height * scale)))
    content_width = max(1, min(canvas_width, math.floor(width * scale)))
    return _Canvas(
        height=content_height,
        width=content_width,
        pad_bottom=canvas_height - content_height,
        pad_right=canvas_width - content_width,
    )


def _resize_on_gpu(
    image_processor,
    images: list[torch.Tensor],
    kwargs: dict,
    canvas_of: Callable[[int, int, dict], _Canvas],
    *,
    family: str,
    lut: Optional[torch.Tensor] = None,
    lut_computed: bool = False,
) -> BatchFeature:
    if not lut_computed:
        lut = _normalization_table(image_processor, kwargs)
    lut_key = _normalization_table_key(image_processor, kwargs)
    shapes = tuple((int(image.shape[-2]), int(image.shape[-1])) for image in images)
    geo_key = _geometry_config_key(image_processor, kwargs, family=family)
    batch_plan = RESOLUTION_GEOMETRY_PLAN_CACHE.get_or_build_batch_plan(
        shapes,
        geo_key,
        lambda h, w: _canvas_tuple(canvas_of(h, w, kwargs)),
        patch_size=kwargs["patch_size"],
        merge_size=kwargs["merge_size"],
    )
    hwc_images = [image.permute(1, 2, 0) for image in images]
    pixel_values, image_grid_thw = _resize_hwc_on_gpu_with_plan(
        hwc_images,
        batch_plan=batch_plan,
        kwargs=kwargs,
        lut=lut,
        lut_key=lut_key,
    )
    return_tensors = kwargs.get("return_tensors")
    return BatchFeature(
        data={
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        },
        # pixel_values and image_grid_thw are already torch.Tensors; skip HF conversion pass
        tensor_type=None if return_tensors in _PT_TENSOR_TYPES else return_tensors,
    )


def _preprocess(
    image_processor,
    images: list[torch.Tensor],
    args: tuple,
    kwargs: dict,
    *,
    hf_preprocess,
    canvas_of: Callable[[int, int, dict], _Canvas],
    family: str,
    reads_size: bool,
) -> BatchFeature:
    if args or not images or any(not image.is_cuda for image in images):
        return hf_preprocess(images, *args, **kwargs)
    reason = _inexact_reason(images, kwargs, reads_size=reads_size)
    if reason is not None:
        _warn_inexact_fallback(reason)
        return hf_preprocess(images, **kwargs)
    return _resize_on_gpu(image_processor, images, kwargs, canvas_of, family=family)


class ExactGpuImageProcessorBase:
    """Shared fast-path contract implemented by all exact GPU HF image processor wrappers."""

    _exact_fast_cache: Optional[tuple] = None
    _exact_family: str = ""
    _exact_reads_size: bool = True

    def _exact_config_signature(self) -> tuple:
        raise NotImplementedError

    def _exact_canvas_of(self) -> Callable[[int, int, dict], _Canvas]:
        raise NotImplementedError

    def try_fast_preprocess_batch(
        self,
        images: list,
        *,
        image_kwargs: dict,
        device: Optional[str],
        output_dtype: Optional[torch.dtype] = None,
        max_gpu_bytes: Optional[int] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, BatchResizePlan]]:
        """Run the fixed-resolution direct GPU fast path, returning None on fallback."""
        kwargs = dict(image_kwargs)
        if device is not None:
            kwargs["device"] = device
        else:
            kwargs.pop("device", None)
        kwargs["return_tensors"] = "pt"
        result = _try_fast_gpu_image_preprocess(
            self,
            images,
            (),
            kwargs,
            config_signature=self._exact_config_signature(),
            family=self._exact_family,
            canvas_of=self._exact_canvas_of(),
            reads_size=self._exact_reads_size,
            output_dtype=output_dtype,
            max_gpu_bytes=max_gpu_bytes,
        )
        if result is None:
            return None
        pixel_values, image_grid_thw, batch_plan, _ = result
        return pixel_values, image_grid_thw, batch_plan

    def _run_fast_batch_feature(
        self, images, args: tuple, kwargs: dict
    ) -> Optional[BatchFeature]:
        result = _try_fast_gpu_image_preprocess(
            self,
            images,
            args,
            kwargs,
            config_signature=self._exact_config_signature(),
            family=self._exact_family,
            canvas_of=self._exact_canvas_of(),
            reads_size=self._exact_reads_size,
        )
        if result is None:
            return None
        pixel_values, image_grid_thw, _, resolved = result
        return_tensors = kwargs.get("return_tensors", resolved.get("return_tensors"))
        return BatchFeature(
            data={
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
            },
            tensor_type=None if return_tensors in _PT_TENSOR_TYPES else return_tensors,
        )


class ExactGpuQwen2VLImageProcessor(
    ExactGpuImageProcessorBase, qwen2_vl.Qwen2VLImageProcessor
):
    """Qwen2VLImageProcessor whose CUDA results equal its CPU results."""

    _exact_family = "qwen2_vl"
    _exact_reads_size = True

    def _exact_config_signature(self) -> tuple:
        return (
            _common_config_signature(self),
            _size_signature(self.size),
            self.__dict__.get("min_pixels"),
            self.__dict__.get("max_pixels"),
        )

    def _exact_canvas_of(self) -> Callable[[int, int, dict], _Canvas]:
        return _qwen2_vl_canvas

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = self._run_fast_batch_feature(images, args, kwargs)
        if fast is not None:
            return fast
        return super().preprocess(images, *args, **kwargs)

    def _preprocess(self, images: list[torch.Tensor], *args, **kwargs) -> BatchFeature:
        return _preprocess(
            self,
            images,
            args,
            kwargs,
            hf_preprocess=super()._preprocess,
            canvas_of=_qwen2_vl_canvas,
            family=self._exact_family,
            reads_size=True,
        )


class ExactGpuGlm4vImageProcessor(
    ExactGpuImageProcessorBase, glm4v.Glm4vImageProcessor
):
    """Glm4vImageProcessor whose CUDA results equal its CPU results."""

    _exact_family = "glm4v"
    _exact_reads_size = True

    def _exact_config_signature(self) -> tuple:
        return (
            _common_config_signature(self),
            _size_signature(self.size),
        )

    def _exact_canvas_of(self) -> Callable[[int, int, dict], _Canvas]:
        return _GLM4V_CANVAS

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = self._run_fast_batch_feature(images, args, kwargs)
        if fast is not None:
            return fast
        return super().preprocess(images, *args, **kwargs)

    def _preprocess(self, images: list[torch.Tensor], *args, **kwargs) -> BatchFeature:
        return _preprocess(
            self,
            images,
            args,
            kwargs,
            hf_preprocess=super()._preprocess,
            canvas_of=_GLM4V_CANVAS,
            family=self._exact_family,
            reads_size=True,
        )


class ExactGpuGlm46VImageProcessor(
    ExactGpuImageProcessorBase, glm46v.Glm46VImageProcessor
):
    """Glm46VImageProcessor whose CUDA results equal its CPU results."""

    _exact_family = "glm46v"
    _exact_reads_size = True

    def _exact_config_signature(self) -> tuple:
        return (
            _common_config_signature(self),
            _size_signature(self.size),
        )

    def _exact_canvas_of(self) -> Callable[[int, int, dict], _Canvas]:
        return _GLM46V_CANVAS

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = self._run_fast_batch_feature(images, args, kwargs)
        if fast is not None:
            return fast
        return super().preprocess(images, *args, **kwargs)

    def _preprocess(self, images: list[torch.Tensor], *args, **kwargs) -> BatchFeature:
        return _preprocess(
            self,
            images,
            args,
            kwargs,
            hf_preprocess=super()._preprocess,
            canvas_of=_GLM46V_CANVAS,
            family=self._exact_family,
            reads_size=True,
        )


class ExactGpuGlm5NextImageProcessor(
    ExactGpuImageProcessorBase, glm5_next.Glm5NextImageProcessor
):
    """Glm5NextImageProcessor whose CUDA results equal its CPU results."""

    _exact_family = "glm5_next"
    _exact_reads_size = False

    def _exact_config_signature(self) -> tuple:
        return (
            _common_config_signature(self),
            self.patch_expand_factor,
            self.min_image_tokens,
            self.max_image_tokens,
        )

    def _exact_canvas_of(self) -> Callable[[int, int, dict], _Canvas]:
        return _glm5_next_canvas

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = self._run_fast_batch_feature(images, args, kwargs)
        if fast is not None:
            return fast
        return super().preprocess(images, *args, **kwargs)

    def _preprocess(self, images: list[torch.Tensor], *args, **kwargs) -> BatchFeature:
        # Glm5Next ignores ``size``; min/max_image_tokens bound the canvas.
        return _preprocess(
            self,
            images,
            args,
            kwargs,
            hf_preprocess=super()._preprocess,
            canvas_of=_glm5_next_canvas,
            family=self._exact_family,
            reads_size=False,
        )


_EXACT_CLASSES = {
    qwen2_vl.Qwen2VLImageProcessor: ExactGpuQwen2VLImageProcessor,
    glm4v.Glm4vImageProcessor: ExactGpuGlm4vImageProcessor,
    glm46v.Glm46VImageProcessor: ExactGpuGlm46VImageProcessor,
    glm5_next.Glm5NextImageProcessor: ExactGpuGlm5NextImageProcessor,
}


def with_exact_gpu_image_preprocess(processor):
    """A shallow copy of an HF processor whose image processor runs the exact CUDA path.

    Only the exact HF classes qualify: a subclass, or remote code under
    ``transformers_modules``, may change resize or patchify. The shared
    processor keeps its class, which other consumers match by name.
    """
    exact_class = _EXACT_CLASSES.get(type(processor.image_processor))
    if exact_class is None:
        return processor
    image_processor = copy.copy(processor.image_processor)
    image_processor.__class__ = exact_class
    processor = copy.copy(processor)
    processor.image_processor = image_processor
    return processor
