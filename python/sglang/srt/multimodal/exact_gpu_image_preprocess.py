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
which also zero-pads the resized image to its aligned canvas. PaddleOCR-VL
keeps its patches in row-major (NaViT) order as ``[N, C, patch, patch]``.
"""

import copy
import logging
import math
from functools import lru_cache
from typing import Callable, Optional

import msgspec
import torch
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
from transformers.models.paddleocr_vl import (
    image_processing_paddleocr_vl as paddleocr_vl,
)
from transformers.models.qwen2_vl import image_processing_qwen2_vl as qwen2_vl
from transformers.utils import TensorType

from sglang.kernels import get_kernel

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
_CHW_DATA_FORMATS = (None, ChannelDimension.FIRST, "channels_first")
_LUT_CACHE_MAX_SIZE = 64
_LUT_CACHE: dict[tuple, Optional[torch.Tensor]] = {}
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


def _inexact_reason(
    images: list[torch.Tensor], kwargs: dict, *, reads_size: bool
) -> Optional[str]:
    filter = _filter_for(kwargs.get("resample"))
    if filter is None:
        return f"resample={kwargs.get('resample')!r} has no exact GPU kernel"
    if filter == "bilinear" and not _NATIVE_UINT8_BILINEAR:
        return "torchvision resizes uint8 bilinear in float32 on this CPU"
    if not kwargs.get("do_resize"):
        return "do_resize=False"
    size = kwargs.get("size")
    if reads_size and (size is None or not size.shortest_edge or not size.longest_edge):
        return "size lacks shortest_edge/longest_edge"
    if len({image.device for image in images}) != 1:
        return "images span several devices"
    for image in images:
        if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3:
            return "an input is not a uint8 RGB image"
        if image.numel() > _MAX_INDEX:
            return "image exceeds int32 indexing"
    return None


def _hashable_channel_param(value):
    return tuple(value) if isinstance(value, list) else value


def _normalization_table(image_processor, kwargs: dict) -> Optional[torch.Tensor]:
    """HF's own rescale/normalize applied to every uint8 value, per channel."""
    key = (
        type(image_processor),
        kwargs["do_rescale"],
        kwargs["rescale_factor"],
        kwargs["do_normalize"],
        _hashable_channel_param(kwargs["image_mean"]),
        _hashable_channel_param(kwargs["image_std"]),
    )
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
) -> Optional[tuple[dict, Optional[torch.Tensor]]]:
    """Resolve and validate default HF kwargs once per processor config signature."""
    cached = image_processor._exact_fast_cache
    if cached is not None and cached[0] == config_signature:
        return cached[1], cached[2]

    defaults = {
        name: _instance_kwarg_default(image_processor, name)
        for name in image_processor._valid_kwargs_names
    }
    resolved = image_processor._standardize_kwargs(**defaults)
    image_processor._validate_preprocess_kwargs(**resolved)
    lut = _normalization_table(image_processor, resolved)
    image_processor._exact_fast_cache = (config_signature, resolved, lut)
    return resolved, lut


def _try_fast_cuda_tensor_preprocess(
    image_processor,
    images,
    args: tuple,
    kwargs: dict,
    *,
    config_signature: tuple,
    canvas_of: Callable[[int, int, dict], _Canvas],
    reads_size: bool,
    navit: bool = False,
) -> Optional[BatchFeature]:
    """Bypass HF kwargs/image-preparation overhead for already-decoded CUDA RGB uint8 lists."""
    req_return_tensors = kwargs.get("return_tensors")
    if req_return_tensors is None:
        req_return_tensors = image_processor.return_tensors
    if (
        args
        or not isinstance(images, list)
        or not images
        or not (kwargs.keys() <= _FAST_PREPROCESS_KWARG_KEYS)
        or req_return_tensors not in _PT_TENSOR_TYPES
        or image_processor.input_data_format not in _CHW_DATA_FORMATS
    ):
        return None

    first = images[0]
    if not isinstance(first, torch.Tensor) or not first.is_cuda:
        return None
    target_device = first.device
    req_device = kwargs.get("device")
    if req_device is None:
        req_device = image_processor.device
    if req_device is not None and _resolve_device(req_device) != target_device:
        return None
    for image in images:
        if (
            not isinstance(image, torch.Tensor)
            or image.device != target_device
            or image.dtype != torch.uint8
            or image.ndim != 3
            or image.shape[0] != 3
            or image.numel() == 0
            or image.numel() > _MAX_INDEX
        ):
            return None

    resolved, lut = _cached_fast_preprocess_state(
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
    if _inexact_reason(images, resolved, reads_size=reads_size) is not None:
        return None
    return _resize_on_gpu(
        image_processor,
        images,
        resolved,
        canvas_of,
        navit=navit,
        lut=lut,
        lut_computed=True,
    )


def _qwen2_vl_canvas(height: int, width: int, kwargs: dict) -> _Canvas:
    height, width = qwen2_vl.smart_resize(
        height,
        width,
        factor=kwargs["patch_size"] * kwargs["merge_size"],
        min_pixels=kwargs["size"].shortest_edge,
        max_pixels=kwargs["size"].longest_edge,
    )
    return _Canvas(height=height, width=width)


def _paddleocr_vl_canvas(height: int, width: int, kwargs: dict) -> _Canvas:
    height, width = paddleocr_vl.smart_resize(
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
    navit: bool = False,
    lut: Optional[torch.Tensor] = None,
    lut_computed: bool = False,
) -> BatchFeature:
    patch_size = kwargs["patch_size"]
    # NaViT order is Qwen2-VL's layout without the merge-window grouping.
    merge_size = 1 if navit else kwargs["merge_size"]
    patches = (patch_size, merge_size, kwargs["temporal_patch_size"])
    if not lut_computed:
        lut = _normalization_table(image_processor, kwargs)
    canvases = [canvas_of(*image.shape[-2:], kwargs) for image in images]
    sizes = [
        (canvas.height + canvas.pad_bottom, canvas.width + canvas.pad_right)
        for canvas in canvases
    ]
    rows = [height * width // patch_size**2 for height, width in sizes]
    pixel_values = torch.empty(
        (sum(rows), 3 * patches[2] * patch_size**2),
        dtype=torch.uint8 if lut is None else torch.float32,
        device=images[0].device,
    )
    resize_rgb = get_kernel("mm.resize_rgb")
    start = 0
    for image, canvas, count in zip(images, canvases, rows):
        resize_rgb(
            image.permute(1, 2, 0),
            canvas.height,
            canvas.width,
            filter=_filter_for(kwargs["resample"]),
            reference="torchvision",
            pad=(canvas.pad_bottom, canvas.pad_right),
            lut=lut,
            patches=patches,
            out=pixel_values[start : start + count],
        )
        start += count
    if navit:
        pixel_values = pixel_values.view(-1, 3 * patches[2], patch_size, patch_size)
    grid = [[1, height // patch_size, width // patch_size] for height, width in sizes]
    return_tensors = kwargs.get("return_tensors")
    return BatchFeature(
        data={
            "pixel_values": pixel_values,
            "image_grid_thw": torch.tensor(grid, dtype=torch.long),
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
    reads_size: bool,
    navit: bool = False,
) -> BatchFeature:
    if args or not images or any(not image.is_cuda for image in images):
        return hf_preprocess(images, *args, **kwargs)
    reason = _inexact_reason(images, kwargs, reads_size=reads_size)
    if reason is not None:
        _warn_inexact_fallback(reason)
        return hf_preprocess(images, **kwargs)
    return _resize_on_gpu(image_processor, images, kwargs, canvas_of, navit=navit)


class ExactGpuQwen2VLImageProcessor(qwen2_vl.Qwen2VLImageProcessor):
    """Qwen2VLImageProcessor whose CUDA results equal its CPU results."""

    _exact_fast_cache: Optional[tuple] = None

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = _try_fast_cuda_tensor_preprocess(
            self,
            images,
            args,
            kwargs,
            config_signature=(
                _common_config_signature(self),
                _size_signature(self.size),
                self.__dict__.get("min_pixels"),
                self.__dict__.get("max_pixels"),
            ),
            canvas_of=_qwen2_vl_canvas,
            reads_size=True,
        )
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
            reads_size=True,
        )


class ExactGpuGlm4vImageProcessor(glm4v.Glm4vImageProcessor):
    """Glm4vImageProcessor whose CUDA results equal its CPU results."""

    _exact_fast_cache: Optional[tuple] = None

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = _try_fast_cuda_tensor_preprocess(
            self,
            images,
            args,
            kwargs,
            config_signature=(
                _common_config_signature(self),
                _size_signature(self.size),
            ),
            canvas_of=_GLM4V_CANVAS,
            reads_size=True,
        )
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
            reads_size=True,
        )


class ExactGpuGlm46VImageProcessor(glm46v.Glm46VImageProcessor):
    """Glm46VImageProcessor whose CUDA results equal its CPU results."""

    _exact_fast_cache: Optional[tuple] = None

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = _try_fast_cuda_tensor_preprocess(
            self,
            images,
            args,
            kwargs,
            config_signature=(
                _common_config_signature(self),
                _size_signature(self.size),
            ),
            canvas_of=_GLM46V_CANVAS,
            reads_size=True,
        )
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
            reads_size=True,
        )


class ExactGpuGlm5NextImageProcessor(glm5_next.Glm5NextImageProcessor):
    """Glm5NextImageProcessor whose CUDA results equal its CPU results."""

    _exact_fast_cache: Optional[tuple] = None

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = _try_fast_cuda_tensor_preprocess(
            self,
            images,
            args,
            kwargs,
            config_signature=(
                _common_config_signature(self),
                self.patch_expand_factor,
                self.min_image_tokens,
                self.max_image_tokens,
            ),
            canvas_of=_glm5_next_canvas,
            reads_size=False,
        )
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
            reads_size=False,
        )


class ExactGpuPaddleOCRVLImageProcessor(paddleocr_vl.PaddleOCRVLImageProcessor):
    """PaddleOCRVLImageProcessor whose CUDA results equal its CPU results."""

    _exact_fast_cache: Optional[tuple] = None

    def preprocess(self, images, *args, **kwargs) -> BatchFeature:
        fast = _try_fast_cuda_tensor_preprocess(
            self,
            images,
            args,
            kwargs,
            config_signature=(
                _common_config_signature(self),
                _size_signature(self.size),
            ),
            canvas_of=_paddleocr_vl_canvas,
            reads_size=True,
            navit=True,
        )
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
            canvas_of=_paddleocr_vl_canvas,
            reads_size=True,
            navit=True,
        )


_EXACT_CLASSES = {
    qwen2_vl.Qwen2VLImageProcessor: ExactGpuQwen2VLImageProcessor,
    glm4v.Glm4vImageProcessor: ExactGpuGlm4vImageProcessor,
    glm46v.Glm46VImageProcessor: ExactGpuGlm46VImageProcessor,
    glm5_next.Glm5NextImageProcessor: ExactGpuGlm5NextImageProcessor,
    paddleocr_vl.PaddleOCRVLImageProcessor: ExactGpuPaddleOCRVLImageProcessor,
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
