"""Unified deferred GPU image preprocessing protocol.

Instead of resizing, normalizing, and patchifying images eagerly in the
tokenizer process on GPU 0 (and transporting inflated float/bf16 patch tensors
through ``/dev/shm``), eligible processors stage raw ``uint8`` pixels plus a
compact, msgpack-safe resize specification under ``DEFERRED_IMAGE_PREPROCESS_KEY``.
The owning vision rank materializes the patch tensor on its own GPU only on a
KV/ViT cache miss, right before the vision tower runs, and frees transient
buffers immediately.

Covered model families:
- Qwen2-VL through Qwen3.6-VL and GLM-4.1V/4.5V/4.6V/5-Next/GLM-OCR via
  ``DeferredTorchvisionResizeSpec`` (bit-exact ``mm.resize_rgb``).
- DeepSeek-V4.1 via ``DeferredDeepseekV41ResizeSpec`` (opt-in via
  ``SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1``).
- Kimi-K3 / K3.1 via ``KimiK3DeferredPreprocessing``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Optional, Union

import numpy as np
import torch

from sglang.kernels import get_kernel
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    materialize_image_gpu,
)
from sglang.srt.multimodal.kimi_k3_image_processing import (
    DEFERRED_PREPROCESSING_KEY,
    KimiK3DeferredPreprocessing,
    materialize_kimi_k3_deferred_group,
)
from sglang.srt.multimodal.transport.host_copy import (
    MIN_STAGED_H2D_BYTES,
    copy_to_device,
)
from sglang.srt.utils import is_cuda

# Prefix with ``_sglang_`` so generic HF model forward adapters (such as
# TransformersMultiModalForCausalLM) never forward this metadata as model kwargs.
DEFERRED_IMAGE_PREPROCESS_KEY = "_sglang_deferred_image_preprocess"

DEFERRED_TORCHVISION_PREPROCESS_VERSION = 1
DEFERRED_DEEPSEEK_V41_PREPROCESS_VERSION = 1

_LUT_CACHE_MAX_SIZE = 64
_CHANNELS = 3


@dataclass(frozen=True)
class DeferredTorchvisionResizeSpec:
    """Parameters to materialize one staged ``uint8`` RGB image via ``mm.resize_rgb``.

    Reproduces ``ExactGpuQwen2VLImageProcessor``, ``ExactGpuGlm4vImageProcessor``,
    ``ExactGpuGlm46VImageProcessor``, and ``ExactGpuGlm5NextImageProcessor``
    bit-for-bit on NVIDIA CUDA.
    """

    height: int
    width: int
    resample_filter: Literal["bicubic", "bilinear"]
    patch_size: int
    merge_size: int
    temporal_patch_size: int
    pad_bottom: int = 0
    pad_right: int = 0
    # Little-endian float32 bytes of shape [1, 256] (1024 B) when all channels
    # share identical LUT bits, [3, 256] (3072 B) otherwise, or None when
    # neither rescale nor normalize applies (mm.resize_rgb outputs uint8).
    lut_bytes: Optional[bytes] = None
    layout: Literal["hwc", "chw"] = "hwc"
    version: int = DEFERRED_TORCHVISION_PREPROCESS_VERSION

    @property
    def canvas_height(self) -> int:
        return self.height + self.pad_bottom

    @property
    def canvas_width(self) -> int:
        return self.width + self.pad_right

    @property
    def grid_thw(self) -> tuple[int, int, int]:
        return (
            1,
            self.canvas_height // self.patch_size,
            self.canvas_width // self.patch_size,
        )

    @property
    def num_patches(self) -> int:
        _, grid_h, grid_w = self.grid_thw
        return grid_h * grid_w

    @property
    def patch_dim(self) -> int:
        return _CHANNELS * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def output_shape(self) -> tuple[int, int]:
        return self.num_patches, self.patch_dim


@dataclass(frozen=True)
class DeferredDeepseekV41ResizeSpec:
    """Parameters to materialize one staged ``uint8`` CHW RGB image for DeepSeek-V4.1."""

    height: int
    width: int
    resize_h: int
    resize_w: int
    top: int
    left: int
    patch_size: int
    version: int = DEFERRED_DEEPSEEK_V41_PREPROCESS_VERSION

    @classmethod
    def from_plan(cls, plan: Mapping[str, Any]) -> DeferredDeepseekV41ResizeSpec:
        return cls(
            height=int(plan["height"]),
            width=int(plan["width"]),
            resize_h=int(plan["resize_h"]),
            resize_w=int(plan["resize_w"]),
            top=int(plan["top"]),
            left=int(plan["left"]),
            patch_size=int(plan["patch_size"]),
        )

    def to_plan(self) -> dict[str, int]:
        return {
            "height": self.height,
            "width": self.width,
            "resize_h": self.resize_h,
            "resize_w": self.resize_w,
            "top": self.top,
            "left": self.left,
            "patch_size": self.patch_size,
        }


DeferredImagePreprocessSpec = Union[
    DeferredTorchvisionResizeSpec,
    DeferredDeepseekV41ResizeSpec,
    KimiK3DeferredPreprocessing,
]

DEFERRED_IMAGE_PREPROCESS_WIRE_TYPES = (
    DeferredTorchvisionResizeSpec,
    DeferredDeepseekV41ResizeSpec,
    KimiK3DeferredPreprocessing,
)


def should_defer_gpu_image_preprocess(
    *,
    raw_bytes: int,
    processed_bytes: int,
    mm_feature_transport: str,
    processor_device: Optional[str] = None,
    use_cuda_kernel: bool = True,
    is_cuda_available: Optional[bool] = None,
) -> bool:
    """Return whether deferring GPU image preprocessing is safe and reduces payload.

    Deferral requires:
    1. CPU feature transport (``mm_feature_transport == "cpu"``): GPU transports
       (``cuda_ipc`` / ``cuda_vmm``) already keep features on GPU.
    2. NVIDIA CUDA execution when ``use_cuda_kernel`` is True, and a CUDA
       ``processor_device`` when provided (strictly respecting
       ``--mm-preprocessing-device cpu`` and RL on-policy CPU forcing).
    3. ``0 < raw_bytes <= processed_bytes``: staged raw ``uint8`` pixels never
       exceed the transported processed payload (including lossless packed
       ``uint8`` patches when packing applies), preventing ``/dev/shm`` or H2D
       regressions.
    """
    if mm_feature_transport != "cpu":
        return False
    if use_cuda_kernel:
        cuda_ok = is_cuda() if is_cuda_available is None else is_cuda_available
        if not cuda_ok:
            return False
    if processor_device is not None and torch.device(processor_device).type != "cuda":
        return False
    return 0 < raw_bytes <= processed_bytes


def get_deferred_image_spec(item: Any) -> Optional[Any]:
    """Return the deferred preprocessing spec attached to ``item``, if any."""
    data = getattr(item, "model_specific_data", None)
    if not isinstance(data, Mapping):
        return None
    spec = data.get(DEFERRED_IMAGE_PREPROCESS_KEY)
    if spec is not None:
        return spec
    spec = data.get(DEFERRED_PREPROCESSING_KEY)
    if spec is not None:
        return spec
    plan = data.get(GPU_PLAN_KEY)
    if isinstance(plan, Mapping):
        return DeferredDeepseekV41ResizeSpec.from_plan(plan)
    return None


def has_deferred_image_preprocess(item: Any) -> bool:
    """Return whether ``item`` carries deferred image preprocessing metadata."""
    return get_deferred_image_spec(item) is not None


def get_deferred_torchvision_spec(
    item: Any,
) -> Optional[DeferredTorchvisionResizeSpec]:
    """Return ``item``'s ``DeferredTorchvisionResizeSpec``, or None."""
    spec = get_deferred_image_spec(item)
    return spec if isinstance(spec, DeferredTorchvisionResizeSpec) else None


def deferred_output_shape(spec: DeferredTorchvisionResizeSpec) -> tuple[int, int]:
    """Return the materialized 2D ``(num_patches, patch_dim)`` shape for ``spec``."""
    return spec.output_shape


def encode_lut_bytes(lut: Optional[torch.Tensor]) -> Optional[bytes]:
    """Encode a float32 ``[3, 256]`` normalization LUT into compact little-endian bytes."""
    if lut is None:
        return None
    if lut.shape != (_CHANNELS, 256) or lut.dtype != torch.float32:
        raise ValueError(
            f"Expected float32 [3, 256] LUT, got shape={tuple(lut.shape)} dtype={lut.dtype}"
        )
    cpu_lut = lut.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if torch.equal(
        cpu_lut[0].view(torch.uint8), cpu_lut[1].view(torch.uint8)
    ) and torch.equal(cpu_lut[0].view(torch.uint8), cpu_lut[2].view(torch.uint8)):
        cpu_lut = cpu_lut[:1]
    return np.ascontiguousarray(cpu_lut.numpy(), dtype="<f4").tobytes()


@lru_cache(maxsize=_LUT_CACHE_MAX_SIZE)
def _decode_lut_cpu(lut_bytes: Optional[bytes]) -> Optional[torch.Tensor]:
    if lut_bytes is None:
        return None
    nbytes = len(lut_bytes)
    if nbytes == 256 * 4:
        row = torch.from_numpy(
            np.frombuffer(lut_bytes, dtype="<f4").copy().astype(np.float32, copy=False)
        ).view(1, 256)
        return row.expand(_CHANNELS, 256).contiguous()
    if nbytes == _CHANNELS * 256 * 4:
        return torch.from_numpy(
            np.frombuffer(lut_bytes, dtype="<f4").copy().astype(np.float32, copy=False)
        ).view(_CHANNELS, 256)
    raise ValueError(f"Invalid deferred LUT byte length: {nbytes}")


def _copy_raw_pixels_to_device(
    raw_pixels: torch.Tensor, device: torch.device
) -> torch.Tensor:
    if raw_pixels.device == device:
        return raw_pixels
    gpu_raw = torch.empty(raw_pixels.shape, dtype=raw_pixels.dtype, device=device)
    if raw_pixels.nbytes < MIN_STAGED_H2D_BYTES:
        gpu_raw.copy_(raw_pixels, non_blocking=True)
    else:
        copy_to_device(dst=gpu_raw, src=raw_pixels)
    return gpu_raw


def _as_hwc_uint8_rgb(
    raw_pixels: torch.Tensor, layout: Literal["hwc", "chw"]
) -> torch.Tensor:
    if not isinstance(raw_pixels, torch.Tensor) or raw_pixels.dtype != torch.uint8:
        raise TypeError(
            f"Deferred image preprocessing expects uint8 torch.Tensor, got {type(raw_pixels)}"
        )
    if raw_pixels.ndim != 3:
        raise ValueError(
            f"Deferred raw image must be 3D, got shape={tuple(raw_pixels.shape)}"
        )
    if layout == "chw":
        if raw_pixels.shape[0] != _CHANNELS:
            raise ValueError(
                f"Expected CHW RGB tensor with 3 channels, got shape={tuple(raw_pixels.shape)}"
            )
        return raw_pixels.permute(1, 2, 0)
    if layout == "hwc":
        if raw_pixels.shape[-1] != _CHANNELS:
            raise ValueError(
                f"Expected HWC RGB tensor with 3 channels, got shape={tuple(raw_pixels.shape)}"
            )
        return raw_pixels
    raise ValueError(f"Unsupported deferred raw image layout: {layout!r}")


def materialize_deferred_torchvision_into(
    raw_pixels: torch.Tensor,
    spec: DeferredTorchvisionResizeSpec,
    *,
    out: torch.Tensor,
) -> None:
    """Materialize one staged ``uint8`` RGB image directly into ``out`` on CUDA.

    Allocates at most one single-image GPU raw buffer (and one single-image
    float32 temporary only when ``out.dtype`` differs from ``mm.resize_rgb``'s
    native output dtype), freeing both before returning.
    """
    expected_shape = spec.output_shape
    if out.ndim != 2 or tuple(out.shape) != expected_shape:
        raise ValueError(
            f"Deferred output buffer shape mismatch: expected {expected_shape}, "
            f"got {tuple(out.shape)}"
        )
    if out.device.type != "cuda":
        raise RuntimeError(
            "Deferred GPU image preprocessing requires a CUDA target device, "
            f"got {out.device}"
        )
    if spec.num_patches == 0:
        return

    gpu_raw = _copy_raw_pixels_to_device(raw_pixels, out.device)
    hwc = _as_hwc_uint8_rgb(gpu_raw, spec.layout)
    lut = _decode_lut_cpu(spec.lut_bytes)
    kernel_dtype = torch.uint8 if lut is None else torch.float32
    patches = (spec.patch_size, spec.merge_size, spec.temporal_patch_size)
    resize_rgb = get_kernel("mm.resize_rgb")

    if out.dtype == kernel_dtype and out.is_contiguous():
        resize_rgb(
            hwc,
            spec.height,
            spec.width,
            filter=spec.resample_filter,
            reference="torchvision",
            pad=(spec.pad_bottom, spec.pad_right),
            lut=lut,
            patches=patches,
            out=out,
        )
    else:
        tmp = torch.empty(expected_shape, dtype=kernel_dtype, device=out.device)
        resize_rgb(
            hwc,
            spec.height,
            spec.width,
            filter=spec.resample_filter,
            reference="torchvision",
            pad=(spec.pad_bottom, spec.pad_right),
            lut=lut,
            patches=patches,
            out=tmp,
        )
        out.copy_(tmp)
        del tmp
    del hwc, gpu_raw


def materialize_deferred_image_feature(
    item: Any,
    *,
    feature: Optional[torch.Tensor] = None,
    device: torch.device,
    dtype: torch.dtype,
    patch_size: Optional[int] = None,
    encoder_image_processor: Any = None,
) -> torch.Tensor:
    """Materialize one deferred ``MultimodalDataItem`` onto ``device`` in ``dtype``."""
    spec = get_deferred_image_spec(item)
    if spec is None:
        raise ValueError("Item does not carry a deferred image preprocessing spec")
    raw_feature = item.feature if feature is None else feature

    if isinstance(spec, DeferredTorchvisionResizeSpec):
        out = torch.empty(spec.output_shape, device=device, dtype=dtype)
        materialize_deferred_torchvision_into(raw_feature, spec, out=out)
        return out

    if isinstance(spec, DeferredDeepseekV41ResizeSpec):
        gpu_raw = _copy_raw_pixels_to_device(
            torch.as_tensor(raw_feature), device=device
        )
        patches = materialize_image_gpu(gpu_raw, spec.to_plan())
        del gpu_raw
        return patches.to(dtype)

    if isinstance(spec, KimiK3DeferredPreprocessing):
        if patch_size is None:
            raise ValueError(
                "patch_size is required to materialize a Kimi-K3 deferred item"
            )
        grid = item.model_specific_data.get("image_grid_thw")
        if grid is None:
            grid = item.model_specific_data["grid_thws"]
        expected_grids = torch.as_tensor(grid, dtype=torch.int64).cpu().reshape(-1, 3)
        pixel_values = materialize_kimi_k3_deferred_group(
            [item],
            [spec],
            expected_grids=expected_grids,
            patch_size=patch_size,
            device=device,
            encoder_image_processor=encoder_image_processor,
        )
        return pixel_values.to(device=device, dtype=dtype)

    raise TypeError(f"Unsupported deferred image preprocessing spec: {type(spec)}")
