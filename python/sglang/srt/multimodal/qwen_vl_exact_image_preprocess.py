"""Bit-exact GPU resize, normalization and patchify for Qwen2-VL image processors.

HF's torchvision backend resizes CUDA images in float32, which differs from its
own CPU uint8 path by up to tens of levels on high-frequency content and needs
several float copies of every image. On CUDA, this processor computes the CPU
result instead with ``mm.resize_rgb``: torchvision's integer resampling, HF's
normalization through a lookup table built by HF itself, written straight into
the patch layout. Geometry (``smart_resize``) and kwargs resolution stay HF's.
Combinations the kernel cannot reproduce run HF's CPU path.
"""

import copy
import logging
from functools import lru_cache
from typing import Optional

import torch
from torchvision.transforms.v2.functional import InterpolationMode
from torchvision.transforms.v2.functional._geometry import (
    _do_native_uint8_resize_on_cpu,
)
from transformers.image_processing_utils import BatchFeature
from transformers.image_utils import PILImageResampling, pil_torch_interpolation_mapping
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
    smart_resize,
)

from sglang.kernels import get_kernel

logger = logging.getLogger(__name__)

_FILTERS = {
    InterpolationMode.BICUBIC: "bicubic",
    InterpolationMode.BILINEAR: "bilinear",
}
_MAX_INDEX = 2**31 - 1
# On x86 without AVX2, or with ATEN_CPU_CAPABILITY=default, torchvision resizes
# uint8 bilinear through float32 on the CPU, which the kernel does not reproduce.
_NATIVE_UINT8_BILINEAR = _do_native_uint8_resize_on_cpu(InterpolationMode.BILINEAR)


@lru_cache(maxsize=None)
def _warn_cpu_fallback(reason: str) -> None:
    logger.warning("Qwen-VL image preprocessing runs on CPU: %s", reason)


def _filter_for(resample) -> Optional[str]:
    if isinstance(resample, (PILImageResampling, int)):
        resample = pil_torch_interpolation_mapping.get(resample)
    return _FILTERS.get(resample)


def _cpu_fallback_reason(images: list[torch.Tensor], kwargs: dict) -> Optional[str]:
    filter = _filter_for(kwargs.get("resample"))
    if filter is None:
        return f"resample={kwargs.get('resample')!r} has no exact GPU kernel"
    if filter == "bilinear" and not _NATIVE_UINT8_BILINEAR:
        return "torchvision resizes uint8 bilinear in float32 on this CPU"
    if not kwargs.get("do_resize"):
        return "do_resize=False"
    size = kwargs.get("size")
    if size is None or not size.shortest_edge or not size.longest_edge:
        return "size lacks shortest_edge/longest_edge"
    if len({image.device for image in images}) != 1:
        return "images span several devices"
    for image in images:
        if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3:
            return "an input is not a uint8 RGB image"
        if image.numel() > _MAX_INDEX:
            return "image exceeds int32 indexing"
    return None


def _normalization_table(image_processor, kwargs: dict) -> Optional[torch.Tensor]:
    """HF's own rescale/normalize applied to every uint8 value, per channel."""
    pixels = torch.arange(256, dtype=torch.uint8).expand(1, 3, 1, 256).contiguous()
    table = image_processor.rescale_and_normalize(
        pixels,
        kwargs["do_rescale"],
        kwargs["rescale_factor"],
        kwargs["do_normalize"],
        kwargs["image_mean"],
        kwargs["image_std"],
    )
    if table.dtype == torch.uint8:
        return None
    return table.to(torch.float32).reshape(3, 256)


class ExactGpuQwen2VLImageProcessor(Qwen2VLImageProcessor):
    """Qwen2VLImageProcessor whose CUDA results equal its CPU results."""

    def _preprocess(self, images: list[torch.Tensor], *args, **kwargs) -> BatchFeature:
        if args or not images or any(not image.is_cuda for image in images):
            return super()._preprocess(images, *args, **kwargs)
        reason = _cpu_fallback_reason(images, kwargs)
        if reason is not None:
            _warn_cpu_fallback(reason)
            return super()._preprocess([image.cpu() for image in images], **kwargs)
        return self._resize_on_gpu(images, **kwargs)

    def _resize_on_gpu(
        self,
        images: list[torch.Tensor],
        *,
        size,
        resample,
        patch_size: int,
        temporal_patch_size: int,
        merge_size: int,
        return_tensors=None,
        **kwargs,
    ) -> BatchFeature:
        lut = _normalization_table(self, kwargs)
        targets = [
            smart_resize(
                *image.shape[-2:],
                factor=patch_size * merge_size,
                min_pixels=size.shortest_edge,
                max_pixels=size.longest_edge,
            )
            for image in images
        ]
        rows = [height * width // patch_size**2 for height, width in targets]
        pixel_values = torch.empty(
            (sum(rows), 3 * temporal_patch_size * patch_size**2),
            dtype=torch.uint8 if lut is None else torch.float32,
            device=images[0].device,
        )
        resize_rgb = get_kernel("mm.resize_rgb")
        start = 0
        for image, (height, width), count in zip(images, targets, rows):
            resize_rgb(
                image.permute(1, 2, 0),
                height,
                width,
                filter=_filter_for(resample),
                reference="torchvision",
                lut=lut,
                patches=(patch_size, merge_size, temporal_patch_size),
                out=pixel_values[start : start + count],
            )
            start += count
        grid = [
            [1, height // patch_size, width // patch_size] for height, width in targets
        ]
        return BatchFeature(
            data={
                "pixel_values": pixel_values,
                "image_grid_thw": torch.tensor(grid, dtype=torch.long),
            },
            tensor_type=return_tensors,
        )


def with_exact_gpu_image_preprocess(processor):
    """A shallow copy of an HF processor whose image processor runs the exact CUDA path.

    Only the exact HF class qualifies: a subclass may change resize or patchify.
    The shared processor keeps its class, which other consumers match by name.
    """
    if type(processor.image_processor) is not Qwen2VLImageProcessor:
        return processor
    image_processor = copy.copy(processor.image_processor)
    image_processor.__class__ = ExactGpuQwen2VLImageProcessor
    processor = copy.copy(processor)
    processor.image_processor = image_processor
    return processor
