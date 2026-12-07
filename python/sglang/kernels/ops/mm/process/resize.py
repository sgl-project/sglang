# SPDX-License-Identifier: Apache-2.0
"""Bit-exact GPU RGB resampling with optional crop, normalization and patch layout."""

import math
import platform
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl
from packaging.version import Version
from PIL import __version__ as pillow_version
from triton.language.extra import libdevice

# Filters supported by each CPU reference for uint8 RGB input.
_REFERENCE_FILTERS = {
    "pillow": ("lanczos", "bicubic", "bilinear"),
    "torchvision": ("bicubic", "bilinear"),
    "torch_float": ("bilinear",),
}
_SUPPORT = {"lanczos": 3.0, "bicubic": 2.0, "bilinear": 1.0}
_PILLOW_PRECISION = 22
_PILLOW_VERTICAL_FIRST = Version(pillow_version) >= Version("12.2")
_MAX_INDEX = 2**31 - 1


def _sinc(value: float) -> float:
    if value == 0.0:
        return 1.0
    angle = value * math.pi
    return math.sin(angle) / angle


def _lanczos(distance: float) -> float:
    if -3.0 <= distance < 3.0:
        return _sinc(distance) * _sinc(distance / 3.0)
    return 0.0


_lanczos_array = np.frompyfunc(_lanczos, 1, 1)


def _filter_weights(distance: np.ndarray, filter: str, reference: str) -> np.ndarray:
    """Evaluate each reference's filter in double, in its own operation order."""
    if filter == "lanczos":
        # Python's libm sin, as Pillow calls it; numpy may vectorize sin differently.
        return _lanczos_array(distance).astype(np.float64)
    x = np.abs(distance)
    if filter == "bilinear":
        return np.where(x < 1.0, 1.0 - x, 0.0)
    a = -0.5
    near = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if reference == "pillow":
        far = (((x - 5.0) * x + 8.0) * x - 4.0) * a
    else:
        far = ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


@lru_cache(maxsize=512)
def _resample_table(source: int, target: int, filter: str, reference: str):
    """Integer taps for one axis: int32 weights [target, taps], bounds, precision.

    Pillow quantizes normalized double weights to 22 fractional bits. Torchvision's
    CPU uint8 path (Pillow-SIMD) picks the largest precision that keeps every
    weight within int16 and quantizes to it. An unchanged axis is the identity.
    """
    if source == target:
        weights = np.full((target, 1), 1 << _PILLOW_PRECISION, dtype=np.int32)
        bounds = np.stack([np.arange(target), np.ones(target, dtype=np.int64)], 1)
        return weights, bounds.astype(np.int32), 1, _PILLOW_PRECISION
    scale = source / target
    filter_scale = max(scale, 1.0)
    support = _SUPPORT[filter] * filter_scale
    taps = math.ceil(support) * 2 + 1
    center = (np.arange(target, dtype=np.float64) + 0.5) * scale
    # C casts truncate toward zero; clamping afterwards matches both references.
    first = np.maximum(np.trunc(center - support + 0.5), 0.0).astype(np.int64)
    end = np.minimum(np.trunc(center + support + 0.5), source).astype(np.int64)
    count = np.clip(end - first, 0, taps)
    positions = first[:, None] + np.arange(taps)[None, :]
    distance = (positions.astype(np.float64) - center[:, None] + 0.5) * (
        1.0 / filter_scale
    )
    used = np.arange(taps)[None, :] < count[:, None]
    weights = np.where(used, _filter_weights(distance, filter, reference), 0.0)
    # Sequential double accumulation, as both C implementations sum.
    total = np.zeros(target, dtype=np.float64)
    for tap in range(taps):
        total = total + weights[:, tap]
    nonzero = total != 0.0
    weights = np.where(
        nonzero[:, None], weights / np.where(nonzero, total, 1.0)[:, None], weights
    )
    if reference == "pillow":
        precision = _PILLOW_PRECISION
    else:
        largest = float(weights.max(initial=0.0))
        precision = 0
        while precision < 22 and int(0.5 + largest * (1 << (precision + 1))) < 1 << 15:
            precision += 1
    scaled = weights * (1 << precision)
    quantized = np.where(scaled < 0.0, scaled - 0.5, scaled + 0.5).astype(np.int64)
    bounds = np.stack([first, count], 1)
    return quantized.astype(np.int32), bounds.astype(np.int32), taps, precision


@lru_cache(maxsize=8)
def _normalization(mean: tuple[float, float, float], std: tuple[float, float, float]):
    # Precompute float32 values to preserve rounding without fused multiply-add
    # or approximate division in the kernel. Each RGB channel has its own table.
    values = np.arange(256, dtype=np.float32)[None, :] / 255.0
    return (values - np.asarray(mean, dtype=np.float32)[:, None]) / np.asarray(
        std, dtype=np.float32
    )[:, None]


def _upload(arrays: list[np.ndarray], device: torch.device) -> list[torch.Tensor]:
    """Copy int32/float32 tables to the device in one pinned transfer.

    Every table starts on a 16-byte boundary: Triton specializes pointer
    arguments on 16-byte alignment, so unaligned views would compile another
    kernel variant for some table sizes. The tables are not cached on the
    device: callers may run inside a temporary CUDA memory pool, and a cached
    tensor would pin its segments.
    """
    starts, end = [], 0
    for array in arrays:
        starts.append(end)
        end += -(-array.size // 4) * 4
    packed = np.zeros(end, dtype=np.int32)
    for array, start in zip(arrays, starts):
        packed[start : start + array.size] = array.ravel().view(np.int32)
    packed = torch.from_numpy(packed).pin_memory().to(device, non_blocking=True)
    views = []
    for array, start in zip(arrays, starts):
        view = packed[start : start + array.size]
        views.append(view.view(torch.float32) if array.dtype == np.float32 else view)
    return views


@triton.jit(
    do_not_specialize=[
        "output_height",
        "output_width",
        "y_offset",
        "x_offset",
        "stride_batch",
        "stride_y",
        "stride_x",
        "stride_channel",
        "dst_stride_batch",
        "taps",
        "precision",
    ]
)
def _resample_pass(
    src,
    dst,
    weights,
    bounds,
    lut,
    output_height,
    output_width,
    y_offset,
    x_offset,
    stride_batch,
    stride_y,
    stride_x,
    stride_channel,
    dst_stride_batch,
    taps,
    precision,
    horizontal: tl.constexpr,
    normalize: tl.constexpr,
    patch: tl.constexpr,
    merge: tl.constexpr,
    temporal: tl.constexpr,
    block: tl.constexpr,
):
    """One separable pass along x or y; offsets select the crop of the source."""
    batch = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < output_height * output_width * 3
    channel = index % 3
    out_x = index // 3 % output_width
    out_y = index // (3 * output_width)
    if horizontal:
        position = out_x + x_offset
        tap_stride = stride_x
        base = (out_y + y_offset) * stride_y
    else:
        position = out_y + y_offset
        tap_stride = stride_y
        base = (out_x + x_offset) * stride_x
    first = tl.load(bounds + position * 2, valid, 0)
    count = tl.load(bounds + position * 2 + 1, valid, 0)
    pixels = src + batch * stride_batch + base + channel * stride_channel
    total = tl.full((block,), 1, tl.int32) << (precision - 1)
    for tap in range(taps):
        weight = tl.load(weights + position * taps + tap, valid, 0)
        value = tl.load(
            pixels + (first + tap) * tap_stride, valid & (tap < count), 0
        ).to(tl.int32)
        total += value * weight
    pixel = tl.minimum(tl.maximum(total >> precision, 0), 255)
    if normalize:
        value = tl.load(lut + channel * 256 + pixel)
    else:
        value = pixel.to(tl.uint8)
    out = dst + batch * dst_stride_batch
    _store_rgb(out, value, index, valid, output_width, patch, merge, temporal)


@triton.jit
def _store_rgb(
    out,
    value,
    index,
    valid,
    output_width,
    patch: tl.constexpr,
    merge: tl.constexpr,
    temporal: tl.constexpr,
):
    if patch == 0:
        tl.store(out + index, value, valid)
    else:
        # Qwen2-VL patchify: rows (block_y, block_x, merge_y, merge_x),
        # columns (channel, temporal, patch_y, patch_x).
        channel = index % 3
        out_x = index // 3 % output_width
        out_y = index // (3 * output_width)
        grid_y = out_y // patch
        grid_x = out_x // patch
        row = (
            (grid_y // merge * (output_width // (patch * merge)) + grid_x // merge)
            * merge
            + grid_y % merge
        ) * merge + grid_x % merge
        column = (channel * temporal * patch + out_y % patch) * patch + out_x % patch
        offset = row * (3 * temporal * patch * patch) + column
        for frame in tl.static_range(temporal):
            tl.store(out + offset + frame * patch * patch, value, valid)


def torch_float_resize_supported() -> bool:
    """Whether the active ATen CPU RGB arithmetic has a matching CUDA implementation."""
    capability = torch.backends.cpu.get_cpu_capability()
    return capability in ("AVX2", "AVX512") or (
        capability == "DEFAULT" and platform.machine().lower() in ("x86_64", "amd64")
    )


@triton.jit
def _cpu_madd(a, b, c, use_fma: tl.constexpr):
    if use_fma:
        return tl.fma(a, b, c)
    # ATen DEFAULT rounds the product before adding, including at half-pixel ties.
    return libdevice.mul_rn(a, b) + c


@triton.jit
def _bilinear_float(
    src,
    dst,
    source_h,
    source_w,
    output_h,
    output_w,
    crop_top,
    crop_left,
    crop_h,
    crop_w,
    pad_top,
    pad_left,
    scale_y,
    scale_x,
    stride_batch,
    stride_y,
    stride_x,
    stride_channel,
    tiles_per_image,
    identity: tl.constexpr,
    use_fma: tl.constexpr,
    round_output_to_uint8_grid: tl.constexpr,
    mean: tl.constexpr,
    std: tl.constexpr,
    patch: tl.constexpr,
    merge: tl.constexpr,
    temporal: tl.constexpr,
    block: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = (tile // tiles_per_image).to(tl.int64)
    index = tile % tiles_per_image * block + tl.arange(0, block)
    valid = index < output_h * output_w * 3
    channel = index % 3
    x = index // 3 % output_w - pad_left
    y = index // (3 * output_w) - pad_top
    inside = valid & (x >= 0) & (x < crop_w) & (y >= 0) & (y < crop_h)
    x += crop_left
    y += crop_top
    pixels = src + batch * stride_batch + channel * stride_channel
    if identity:
        value = tl.load(pixels + y * stride_y + x * stride_x, inside, 0)
        value = tl.div_rn(value.to(tl.float32), 255.0)
    else:
        sy = tl.maximum(0.0, _cpu_madd(y.to(tl.float32) + 0.5, scale_y, -0.5, use_fma))
        sx = tl.maximum(0.0, _cpu_madd(x.to(tl.float32) + 0.5, scale_x, -0.5, use_fma))
        y0 = tl.minimum(sy.to(tl.int32), source_h - 1)
        x0 = tl.minimum(sx.to(tl.int32), source_w - 1)
        y1 = tl.minimum(y0 + 1, source_h - 1)
        x1 = tl.minimum(x0 + 1, source_w - 1)
        dy = tl.minimum(sy - y0, 1.0)
        dx = tl.minimum(sx - x0, 1.0)
        p00 = tl.load(pixels + y0 * stride_y + x0 * stride_x, inside, 0)
        p01 = tl.load(pixels + y0 * stride_y + x1 * stride_x, inside, 0)
        p10 = tl.load(pixels + y1 * stride_y + x0 * stride_x, inside, 0)
        p11 = tl.load(pixels + y1 * stride_y + x1 * stride_x, inside, 0)
        p00 = tl.div_rn(p00.to(tl.float32), 255.0)
        p01 = tl.div_rn(p01.to(tl.float32), 255.0)
        p10 = tl.div_rn(p10.to(tl.float32), 255.0)
        p11 = tl.div_rn(p11.to(tl.float32), 255.0)
        # Match single-threaded ATen RGB accumulation, including half-byte ties.
        value = p01 * ((1.0 - dy) * dx)
        value = _cpu_madd(p00, (1.0 - dy) * (1.0 - dx), value, use_fma)
        value = _cpu_madd(p10, dy * (1.0 - dx), value, use_fma)
        value = _cpu_madd(p11, dy * dx, value, use_fma)
        if round_output_to_uint8_grid:
            value = tl.div_rn(
                libdevice.rint(tl.clamp(value * 255.0, 0.0, 255.0)), 255.0
            )
    if mean is not None:
        offset = tl.where(
            channel == 0, mean[0], tl.where(channel == 1, mean[1], mean[2])
        )
        scale = tl.where(channel == 0, std[0], tl.where(channel == 1, std[1], std[2]))
        value = tl.div_rn(value - offset, scale)
    out = dst + batch * output_h * output_w * 3 * temporal
    _store_rgb(out, value, index, valid, output_w, patch, merge, temporal)


def _check_options(image, height, width, filter, reference, crop, mean, std, lut):
    if reference not in _REFERENCE_FILTERS:
        raise ValueError(
            f"Unknown reference={reference!r}. Choose one of {tuple(_REFERENCE_FILTERS)}."
        )
    if filter not in _REFERENCE_FILTERS[reference]:
        raise ValueError(
            f"{reference} reference supports filters "
            f"{_REFERENCE_FILTERS[reference]}, got {filter!r}"
        )
    if not image.is_cuda or torch.version.hip is not None:
        raise ValueError("RGB resampling requires a CUDA tensor")
    if image.dtype != torch.uint8 or image.ndim not in (3, 4) or image.shape[-1] != 3:
        raise ValueError("RGB input must be uint8 with shape [H, W, 3] or [N, H, W, 3]")
    if height <= 0 or width <= 0 or any(size <= 0 for size in image.shape):
        raise ValueError("RGB input and output dimensions must be positive")
    if crop is None:
        crop = (0, 0, height, width)
    if len(crop) != 4:
        raise ValueError("crop must be (top, left, height, width)")
    top, left, output_h, output_w = crop
    if (
        top < 0
        or left < 0
        or output_h <= 0
        or output_w <= 0
        or top + output_h > height
        or left + output_w > width
    ):
        raise ValueError("crop must be a positive rectangle within the resized image")
    if reference == "torch_float" and lut is not None:
        raise ValueError(
            "reference='torch_float' uses interpolated FP32 values. "
            "Omit lut or pass mean and std for normalization."
        )
    if (mean is None) != (std is None):
        raise ValueError("mean and std must be provided together")
    if mean is not None:
        if lut is not None:
            raise ValueError("pass either mean/std or lut, not both")
        mean, std = tuple(mean), tuple(std)
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("mean and std must each contain three RGB values")
        if any(not math.isfinite(v) for v in mean + std) or any(v <= 0 for v in std):
            raise ValueError("mean/std must be finite and std must be positive")
    if lut is not None and (
        lut.shape != (3, 256)
        or lut.dtype != torch.float32
        or lut.device not in (torch.device("cpu"), image.device)
    ):
        raise ValueError(
            "lut must be a float32 [3, 256] tensor on the CPU or input device"
        )
    return crop, mean, std


def resize_rgb(
    image: torch.Tensor,
    height: int,
    width: int,
    *,
    filter: str,
    reference: str,
    crop: tuple[int, int, int, int] | None = None,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    lut: torch.Tensor | None = None,
    patches: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
    round_output_to_uint8_grid: bool = False,
) -> torch.Tensor:
    """Resize CUDA uint8 HWC/NHWC RGB to ``height x width`` bit-exactly.

    Choose ``reference`` to match the model's CPU preprocessing:

    ===========  ==========================  ===================================  ==============
    Reference    Allowed filters             Reference-specific options           Default output
    ===========  ==========================  ===================================  ==============
    pillow       lanczos, bicubic, bilinear  lut                                  uint8
    torchvision  bicubic, bilinear           lut                                  uint8
    torch_float  bilinear                    padding, round_output_to_uint8_grid  float32
    ===========  ==========================  ===================================  ==============

    ``pillow`` matches Pillow <13 ``Image.resize`` (22-bit weights).
    ``torchvision`` matches torchvision v2 ``functional.resize`` on a CPU uint8
    tensor with ``antialias=True``. Both round to uint8 after each resized axis.
    Optional ``lut`` maps those bytes through a float32 ``[3, 256]`` table on
    the CPU or input device. Choose either ``lut`` or the ``mean``/``std`` pair.

    ``torch_float`` converts bytes to float32 in [0, 1] before interpolation.
    It matches single-threaded x86 PyTorch (DEFAULT, AVX2 or AVX512) with
    ``align_corners=False`` and ``antialias=False``. Setting
    ``round_output_to_uint8_grid=True`` rounds the interpolated output to the
    nearest multiple of 1/255 before normalization. Its dtype stays float32.
    ``padding=(left, right, top, bottom)`` adds zeros after cropping and before
    normalization.

    All references accept ``crop``, ``mean``/``std``, ``patches`` and ``out``.
    ``crop=(top, left, height, width)`` selects a rectangle of the resized image.
    Pass ``mean`` and ``std`` together to normalize [0, 1] pixels per channel.
    Both forms of normalization (mean/std and LUT) return float32.

    By default the output is contiguous ``[..., height, width, 3]``.
    ``patches=(patch_size, merge_size, temporal_patch_size)`` writes the
    Qwen2-VL ``patchify`` layout instead: ``[N * grid_h * grid_w, 3 *
    temporal_patch_size * patch_size**2]``, each pixel repeated over the
    temporal axis; the output size must divide by ``patch_size * merge_size``.
    ``out`` receives the result when given (contiguous, matching shape and
    dtype). Batched inputs share all parameters and may have padded strides.
    The input is borrowed until the kernels finish on the current CUDA stream.
    """
    crop, mean, std = _check_options(
        image, height, width, filter, reference, crop, mean, std, lut
    )
    top, left, crop_h, crop_w = crop
    if len(padding) != 4 or min(padding) < 0:
        raise ValueError(
            "padding must be four nonnegative values (left, right, top, bottom)"
        )
    float_resize = reference == "torch_float"
    if not float_resize and round_output_to_uint8_grid:
        raise ValueError(
            f"reference={reference!r} already rounds to uint8 after each resized axis. "
            "Omit round_output_to_uint8_grid or set it to False."
        )
    if not float_resize and any(padding):
        raise ValueError(
            f"Nonzero padding requires reference='torch_float'. For reference={reference!r}, "
            "omit padding or set it to (0, 0, 0, 0)."
        )
    if float_resize and not torch_float_resize_supported():
        raise ValueError(
            "torch_float requires ATen's x86 DEFAULT, AVX2, or AVX512 CPU reference"
        )
    pad_left, pad_right, pad_top, pad_bottom = padding
    output_h = crop_h + pad_top + pad_bottom
    output_w = crop_w + pad_left + pad_right
    normalize = mean is not None or lut is not None
    if mean is not None and not float_resize:
        lut = _normalization(mean, std)
    elif lut is not None and lut.device.type == "cpu":
        lut = lut.contiguous().numpy()
    patch, merge, temporal = patches or (0, 1, 1)
    if patches is not None and (
        min(patches) <= 0 or output_h % (patch * merge) or output_w % (patch * merge)
    ):
        raise ValueError("patches needs an output size divisible by patch * merge")

    batch_size = image.shape[0] if image.ndim == 4 else 1
    per_image = output_h * output_w * 3 * temporal
    if patches is None:
        shape = (*image.shape[:-3], output_h, output_w, 3)
    else:
        rows = output_h * output_w // (patch * patch)
        shape = (batch_size * rows, 3 * temporal * patch * patch)
    dtype = torch.float32 if normalize or float_resize else torch.uint8
    if out is None:
        out = torch.empty(shape, dtype=dtype, device=image.device)
    elif (
        tuple(out.shape) != shape
        or out.dtype != dtype
        or out.device != image.device
        or not out.is_contiguous()
    ):
        raise ValueError(f"out must be a contiguous {dtype} tensor of shape {shape}")

    source_h, source_w = image.shape[-3:-1]
    source_span = sum(
        (size - 1) * abs(stride)
        for size, stride in zip(image.shape[-3:], image.stride()[-3:])
    )
    if max(source_span, per_image) > _MAX_INDEX:
        raise ValueError("RGB resampling indexes each image with int32 offsets")
    strides = (image.stride(0) if image.ndim == 4 else 0, *image.stride()[-3:])
    if float_resize:
        tiles = triton.cdiv(output_h * output_w * 3, 256)
        with torch.cuda.device(image.device):
            _bilinear_float[(tiles * batch_size,)](
                image,
                out,
                source_h,
                source_w,
                output_h,
                output_w,
                top,
                left,
                crop_h,
                crop_w,
                pad_top,
                pad_left,
                source_h / height,
                source_w / width,
                *strides,
                tiles,
                (source_h, source_w) == (height, width),
                torch.backends.cpu.get_cpu_capability() != "DEFAULT",
                round_output_to_uint8_grid,
                mean,
                std,
                patch,
                merge,
                temporal,
                256,
                enable_fp_fusion=False,
            )
        return out
    # Pillow 12.2 changed the pass order for tall images during downsampling
    order = (
        ("y", "x")
        if reference == "pillow"
        and _PILLOW_VERTICAL_FIRST
        and source_h > 100 * source_w
        and height < source_h
        else ("x", "y")
    )
    target = {"x": width, "y": height}
    source_size = {"x": source_w, "y": source_h}
    passes = [axis for axis in order if source_size[axis] != target[axis]] or ["y"]
    offset = {"x": left, "y": top}
    extent = {"x": output_w, "y": output_h}

    tables = [
        _resample_table(source_size[axis], target[axis], filter, reference)
        for axis in passes
    ]
    uploads = [array for table in tables for array in table[:2]]
    if isinstance(lut, np.ndarray):
        uploads.append(lut)
    device_arrays = _upload(uploads, image.device)
    if isinstance(lut, np.ndarray):
        lut = device_arrays[-1]
    elif lut is not None:
        lut = lut.contiguous()

    src = image
    for step, axis in enumerate(passes):
        other = "y" if axis == "x" else "x"
        pending = other in passes[step + 1 :]
        # An axis resampled later is read whole; one resampled earlier is
        # already cropped; an unchanged axis is cropped while reading.
        other_offset = 0 if pending or other in passes[:step] else offset[other]
        other_extent = source_size[other] if pending else extent[other]
        rows, cols = (
            (other_extent, extent["x"]) if axis == "x" else (extent["y"], other_extent)
        )
        last = step == len(passes) - 1
        if last:
            dst = out
        else:
            if rows * cols * 3 > _MAX_INDEX:
                raise ValueError("RGB resampling indexes each image with int32 offsets")
            dst = torch.empty(
                (batch_size, rows, cols, 3), dtype=torch.uint8, device=image.device
            )
        _, _, taps, precision = tables[step]
        weights, bounds = device_arrays[2 * step : 2 * step + 2]
        # Triton launches on the current device, which need not be the input's.
        with torch.cuda.device(image.device):
            _resample_pass[(triton.cdiv(rows * cols * 3, 256), batch_size)](
                src,
                dst,
                weights,
                bounds,
                lut if last else None,
                rows,
                cols,
                offset["y"] if axis == "y" else other_offset,
                offset["x"] if axis == "x" else other_offset,
                *strides,
                per_image if last else rows * cols * 3,
                taps,
                precision,
                axis == "x",
                normalize and last,
                patch if last else 0,
                merge,
                temporal if last else 1,
                256,
            )
        src = dst
        strides = (rows * cols * 3, cols * 3, 3, 1)
    return out
