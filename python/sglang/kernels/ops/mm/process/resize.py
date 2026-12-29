# SPDX-License-Identifier: Apache-2.0
"""Bit-exact GPU RGB resampling with optional crop, normalization and patch layout."""

import math
import threading
from collections import OrderedDict, deque
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl
from packaging.version import Version
from PIL import __version__ as pillow_version

# Filters each reference implements on uint8 RGB with antialiasing.
_REFERENCE_FILTERS = {
    "pillow": ("lanczos", "bicubic", "bilinear"),
    "torchvision": ("bicubic", "bilinear"),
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


def _pack(arrays: list[np.ndarray]) -> tuple[torch.Tensor, list[int]]:
    """Pinned int32 copy of int32/float32 tables, and where each starts."""
    starts, end = [], 0
    for array in arrays:
        starts.append(end)
        end += array.size
    pieces = [array.reshape(-1).view(np.int32) for array in arrays]
    return torch.from_numpy(np.concatenate(pieces)).pin_memory(), starts


_pools: dict[int, torch.cuda.MemPool] = {}
_pools_lock = threading.Lock()


class _TableRing:
    """Recent calls' tables in one device buffer, overwritten oldest first.

    Each thread keeps a ring per device and stream and is its only writer, so
    every kernel reading a slot is enqueued on that stream before the copy
    that overwrites it. The buffer comes from a memory pool of its own:
    callers may run inside a temporary pool, whose segment it would hold. It
    is a normal tensor even when the first call runs in inference mode, so
    later calls outside it can still write.
    """

    # At most 1 MiB, so rings share the allocator's 2 MiB small segments.
    size = 1 << 20
    entries = 512

    def __init__(self, device: torch.device):
        with _pools_lock:
            pool = _pools.get(device.index)
            if pool is None:
                with torch.cuda.device(device):
                    pool = _pools[device.index] = torch.cuda.MemPool()
        with (
            torch.inference_mode(False),
            torch.cuda.use_mem_pool(pool, device=device),
        ):
            self.buffer = torch.empty(self.size // 4, dtype=torch.int32, device=device)
            self.floats = self.buffer.view(torch.float32)
        self.head = 0
        self.tables: dict[tuple, list[int]] = {}
        # (key, start) in write order: slots of the previous lap, at or after
        # head, come before the slots of this lap.
        self.slots: deque = deque()

    def get(
        self, key: tuple, arrays: list[np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        starts = self.tables.get(key)
        if starts is not None:
            return self.buffer, self.floats, starts
        host, starts = _pack(arrays)
        count = host.numel()
        # Tables over a quarter of the ring are uploaded for this call only.
        if count > self.buffer.numel() // 4:
            packed = host.to(self.buffer.device, non_blocking=True)
            return packed, packed.view(torch.float32), starts
        if self.head + count > self.buffer.numel():
            self._forget_before(self.buffer.numel())
            self.head = 0
        end = self.head + count
        self._forget_before(end)
        self.buffer[self.head : end].copy_(host, non_blocking=True)
        starts = self.tables[key] = [self.head + start for start in starts]
        self.slots.append((key, self.head))
        self.head = end
        if len(self.slots) > self.entries:
            del self.tables[self.slots.popleft()[0]]
        return self.buffer, self.floats, starts

    def _forget_before(self, end: int) -> None:
        """Forget the slots of the previous lap that start in [head, end)."""
        while self.slots and self.head <= self.slots[0][1] < end:
            del self.tables[self.slots.popleft()[0]]


class _Rings(threading.local):
    def __init__(self):
        self.rings: OrderedDict = OrderedDict()


_rings = _Rings()


def _device_tables(
    key: tuple, arrays: list[np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """``arrays`` on the device: an int32 buffer, its float32 view, and offsets.

    The copy is reused while ``key`` stays in the calling thread's ring.
    """
    rings = _rings.rings
    ring_key = (device.index, torch._C._cuda_getCurrentRawStream(device.index))
    ring = rings.get(ring_key)
    if ring is None:
        ring = rings[ring_key] = _TableRing(device)
        if len(rings) > 4:
            rings.popitem(last=False)
    elif len(rings) > 1:
        rings.move_to_end(ring_key)
    return ring.get(key, arrays)


# Table offsets change with every image size; specializing them would compile
# new kernel variants while serving.
@triton.jit(
    do_not_specialize=[
        "weights_at",
        "bounds_at",
        "lut_at",
        "output_height",
        "output_width",
        "canvas_height",
        "canvas_width",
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
    tables,
    lut,
    weights_at,
    bounds_at,
    lut_at,
    output_height,
    output_width,
    canvas_height,
    canvas_width,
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
    channels: tl.constexpr,
    premultiply: tl.constexpr,
    unpremultiply: tl.constexpr,
    normalize: tl.constexpr,
    patch: tl.constexpr,
    merge: tl.constexpr,
    temporal: tl.constexpr,
    block: tl.constexpr,
):
    """One separable pass along x or y; offsets select the crop of the source.

    The pass writes a canvas_height x canvas_width canvas whose pixels beyond
    the output_height x output_width image are zero. For RGBA, premultiply
    applies Pillow's RGBA to RGBa conversion while loading and unpremultiply
    its RGBa to RGBA conversion before storing.
    """
    batch = tl.program_id(1).to(tl.int64)
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < canvas_height * canvas_width * channels
    channel = index % channels
    out_x = index // channels % canvas_width
    out_y = index // (channels * canvas_width)
    inside = valid & (out_y < output_height) & (out_x < output_width)
    if horizontal:
        position = out_x + x_offset
        tap_stride = stride_x
        base = (out_y + y_offset) * stride_y
    else:
        position = out_y + y_offset
        tap_stride = stride_y
        base = (out_x + x_offset) * stride_x
    weights = tables + weights_at
    bounds = tables + bounds_at
    first = tl.load(bounds + position * 2, inside, 0)
    count = tl.load(bounds + position * 2 + 1, inside, 0)
    pixels = src + batch * stride_batch + base + channel * stride_channel
    alphas = src + batch * stride_batch + base + 3 * stride_channel
    color = channel < 3
    total = tl.full((block,), 1, tl.int32) << (precision - 1)
    alpha_total = total
    for tap in range(taps):
        weight = tl.load(weights + position * taps + tap, inside, 0)
        used = inside & (tap < count)
        value = tl.load(pixels + (first + tap) * tap_stride, used, 0).to(tl.int32)
        if premultiply or unpremultiply:
            alpha = tl.load(alphas + (first + tap) * tap_stride, used, 0).to(tl.int32)
        if premultiply:
            # Pillow's MULDIV255: (t + (t >> 8)) >> 8 with t = value * alpha + 128.
            scaled = value * alpha + 128
            value = tl.where(color, ((scaled >> 8) + scaled) >> 8, value)
        total += value * weight
        if unpremultiply:
            alpha_total += alpha * weight
    pixel = tl.minimum(tl.maximum(total >> precision, 0), 255)
    if unpremultiply:
        # Each color lane resamples alpha itself, as the alpha lane does.
        alpha = tl.minimum(tl.maximum(alpha_total >> precision, 0), 255)
        restored = tl.minimum(255 * pixel // tl.maximum(alpha, 1), 255)
        keep = (alpha == 0) | (alpha == 255) | (channel == 3)
        pixel = tl.where(keep, pixel, restored)
    pixel = tl.where(inside, pixel, 0)
    if normalize:
        value = tl.load(lut + lut_at + channel * 256 + pixel)
    else:
        value = pixel.to(tl.uint8)
    out = dst + batch * dst_stride_batch
    if patch == 0:
        tl.store(out + index, value, valid)
    else:
        # Qwen2-VL patchify: rows (block_y, block_x, merge_y, merge_x),
        # columns (channel, temporal, patch_y, patch_x).
        grid_y = out_y // patch
        grid_x = out_x // patch
        row = (
            (grid_y // merge * (canvas_width // (patch * merge)) + grid_x // merge)
            * merge
            + grid_y % merge
        ) * merge + grid_x % merge
        column = (channel * temporal * patch + out_y % patch) * patch + out_x % patch
        offset = row * (3 * temporal * patch * patch) + column
        for frame in tl.static_range(temporal):
            tl.store(out + offset + frame * patch * patch, value, valid)


_SUPPORTED_DEVICE_LUT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _check_options(
    image, height, width, filter, reference, crop, mean, std, lut, patches, pad
):
    if reference not in _REFERENCE_FILTERS:
        raise ValueError(f"reference must be one of {tuple(_REFERENCE_FILTERS)}")
    if filter not in _REFERENCE_FILTERS[reference]:
        raise ValueError(
            f"{reference} reference supports filters "
            f"{_REFERENCE_FILTERS[reference]}, got {filter!r}"
        )
    if not image.is_cuda or torch.version.hip is not None:
        raise ValueError("RGB resampling requires a CUDA tensor")
    if (
        image.dtype != torch.uint8
        or image.ndim not in (3, 4)
        or image.shape[-1] not in (3, 4)
    ):
        raise ValueError(
            "input must be uint8 RGB or RGBA with shape [H, W, C] or [N, H, W, C]"
        )
    if image.shape[-1] == 4 and (
        reference != "pillow"
        or mean is not None
        or lut is not None
        or patches is not None
        or pad is not None
    ):
        raise ValueError(
            "RGBA input supports only the pillow reference without "
            "normalization, patches or padding"
        )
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
    if pad is None:
        pad = (0, 0)
    if len(pad) != 2 or min(pad) < 0:
        raise ValueError("pad must be non-negative (bottom, right)")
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
    if lut is not None:
        valid_cpu_lut = lut.device == torch.device("cpu") and lut.dtype == torch.float32
        valid_device_lut = (
            lut.device == image.device and lut.dtype in _SUPPORTED_DEVICE_LUT_DTYPES
        )
        if lut.shape != (3, 256) or not (valid_cpu_lut or valid_device_lut):
            raise ValueError(
                "lut must be a [3, 256] float32 CPU tensor or a float32/bfloat16/float16 "
                "tensor on the input device"
            )
    return crop, pad, mean, std


def resize_rgb(
    image: torch.Tensor,
    height: int,
    width: int,
    *,
    filter: str,
    reference: str,
    crop: tuple[int, int, int, int] | None = None,
    pad: tuple[int, int] | None = None,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    lut: torch.Tensor | None = None,
    patches: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resize CUDA uint8 HWC/NHWC RGB or RGBA to ``height x width`` bit-exactly.

    ``reference`` names the CPU implementation the output equals bit for bit;
    callers choose it, the kernel never substitutes one for another:

    - ``"pillow"``: the installed Pillow ``Image.resize`` with ``filter`` in lanczos,
      bicubic or bilinear (22-bit integer weights). Pillow <13 is supported.
      RGBA input follows ``Image.resize`` on mode RGBA: it resamples
      alpha-premultiplied values and returns RGBA, and returns the input
      unchanged when the size does not change.
    - ``"torchvision"``: ``torchvision.transforms.v2.functional.resize`` on a
      CPU uint8 tensor with ``antialias=True`` (int16 weights), for bicubic or
      bilinear. Torchvision's CUDA path resizes in float32 and differs.

    Both resample each changed axis in a separable integer pass, in the
    reference's order, rounding to uint8 between passes, so results do not
    depend on accumulation order.

    Optional ``crop=(top, left, height, width)`` selects an in-bounds rectangle
    of the resized image, and ``pad=(bottom, right)`` appends zero pixels below
    and to the right of it. ``mean`` and ``std`` fuse ``(pixel / 255 - mean) /
    std``; ``lut`` instead maps each (channel, pixel) through a float32
    ``[3, 256]`` table (on the CPU or the input device), for normalization
    formulas that round differently. Either returns float32.

    By default the output is contiguous ``[..., height, width, C]``.
    ``patches=(patch_size, merge_size, temporal_patch_size)`` writes the
    Qwen2-VL ``patchify`` layout instead: ``[N * grid_h * grid_w, 3 *
    temporal_patch_size * patch_size**2]``, each pixel repeated over the
    temporal axis; the padded size must divide by ``patch_size * merge_size``.
    With ``merge_size`` and ``temporal_patch_size`` 1 this is the NaViT layout
    ``[N * grid_h * grid_w, 3, patch_size, patch_size]``. Normalization,
    patches and padding take RGB input. ``out`` receives the result when
    given (contiguous, matching shape and dtype). Batched inputs share all
    parameters and may have padded strides. The input is borrowed until the
    kernels finish on the current CUDA stream.
    """
    crop, pad, mean, std = _check_options(
        image, height, width, filter, reference, crop, mean, std, lut, patches, pad
    )
    top, left, output_h, output_w = crop
    canvas_h, canvas_w = output_h + pad[0], output_w + pad[1]
    channels = image.shape[-1]
    normalize = mean is not None or lut is not None
    if mean is not None:
        lut = _normalization(mean, std)
    elif lut is not None and lut.device.type == "cpu":
        lut = lut.contiguous().numpy()
    patch, merge, temporal = patches or (0, 1, 1)
    if patches is not None and (
        min(patches) <= 0 or canvas_h % (patch * merge) or canvas_w % (patch * merge)
    ):
        raise ValueError("patches needs a padded size divisible by patch * merge")

    batch_size = image.shape[0] if image.ndim == 4 else 1
    per_image = canvas_h * canvas_w * channels * temporal
    if patches is None:
        shape = (*image.shape[:-3], canvas_h, canvas_w, channels)
    else:
        rows = canvas_h * canvas_w // (patch * patch)
        shape = (batch_size * rows, 3 * temporal * patch * patch)
    if normalize:
        dtype = lut.dtype if isinstance(lut, torch.Tensor) else torch.float32
    else:
        dtype = torch.uint8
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
    passes = [axis for axis in order if source_size[axis] != target[axis]]
    if not passes and channels == 4:
        # Image.resize returns a copy, skipping the premultiplied round trip.
        out.copy_(image[..., top : top + output_h, left : left + output_w, :])
        return out
    passes = passes or ["y"]
    offset = {"x": left, "y": top}
    extent = {"x": output_w, "y": output_h}

    tables = [
        _resample_table(source_size[axis], target[axis], filter, reference)
        for axis in passes
    ]
    uploads = [array for table in tables for array in table[:2]]
    lut_key = None
    if mean is not None:
        lut_key = (mean, std)
    elif isinstance(lut, np.ndarray):
        lut_key = lut.tobytes()
    if isinstance(lut, np.ndarray):
        uploads.append(lut)
    sizes = tuple((source_size[axis], target[axis]) for axis in passes)
    table_buffer, float_buffer, starts = _device_tables(
        (filter, reference, sizes, lut_key), uploads, image.device
    )
    lut_at = 0
    if isinstance(lut, np.ndarray):
        lut, lut_at = float_buffer, starts[-1]
    elif lut is not None:
        lut = lut.contiguous()

    src = image
    strides = (image.stride(0) if image.ndim == 4 else 0, *image.stride()[-3:])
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
            canvas_rows, canvas_cols = canvas_h, canvas_w
        else:
            if rows * cols * channels > _MAX_INDEX:
                raise ValueError("RGB resampling indexes each image with int32 offsets")
            dst = torch.empty(
                (batch_size, rows, cols, channels),
                dtype=torch.uint8,
                device=image.device,
            )
            canvas_rows, canvas_cols = rows, cols
        _, _, taps, precision = tables[step]
        # Triton launches on the current device, which need not be the input's.
        with torch.cuda.device(image.device):
            _resample_pass[
                (triton.cdiv(canvas_rows * canvas_cols * channels, 256), batch_size)
            ](
                src,
                dst,
                table_buffer,
                lut if last else None,
                starts[2 * step],
                starts[2 * step + 1],
                lut_at,
                rows,
                cols,
                canvas_rows,
                canvas_cols,
                offset["y"] if axis == "y" else other_offset,
                offset["x"] if axis == "x" else other_offset,
                *strides,
                per_image if last else rows * cols * channels,
                taps,
                precision,
                axis == "x",
                channels,
                channels == 4 and step == 0,
                channels == 4 and last,
                normalize and last,
                patch if last else 0,
                merge,
                temporal if last else 1,
                256,
            )
        src = dst
        strides = (rows * cols * channels, cols * channels, channels, 1)
    return out
