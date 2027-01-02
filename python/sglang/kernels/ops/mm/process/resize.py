# SPDX-License-Identifier: Apache-2.0
"""GPU RGB resampling with optional crop, normalization and patch layout."""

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
from triton.language.extra import libdevice

# Filters supported by each CPU reference for uint8 RGB input.
_REFERENCE_FILTERS = {
    "pillow": ("lanczos", "bicubic", "bilinear"),
    "torchvision": ("bicubic", "bilinear"),
    "torch_interpolate": ("bilinear",),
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
    _store_rgb(out, value, index, valid, canvas_width, patch, merge, temporal)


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


@triton.jit
def _cpu_madd(a, b, c, use_fma: tl.constexpr):
    if use_fma:
        return tl.fma(a, b, c)
    # Round the product before adding so half-byte ties match the CPU reference.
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


def _check_options(
    image, height, width, filter, reference, crop, mean, std, lut, patches, pad
):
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
    if reference == "torch_interpolate" and lut is not None:
        raise ValueError(
            "reference='torch_interpolate' uses interpolated FP32 values. "
            "Omit lut or pass mean and std for normalization."
        )
    if pad is None:
        pad = (0, 0)
    if len(pad) == 2:
        bottom, right = pad
        pad = (0, right, 0, bottom)
    elif reference != "torch_interpolate" or len(pad) != 4:
        raise ValueError(
            f"reference={reference!r} accepts pad=(bottom, right). "
            "Only reference='torch_interpolate' also accepts (left, right, top, bottom)."
        )
    if min(pad) < 0:
        raise ValueError("pad values must be non-negative")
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
    return crop, pad, mean, std


def resize_rgb(
    image: torch.Tensor,
    height: int,
    width: int,
    *,
    filter: str,
    reference: str,
    crop: tuple[int, int, int, int] | None = None,
    pad: tuple[int, int] | tuple[int, int, int, int] | None = None,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    lut: torch.Tensor | None = None,
    patches: tuple[int, int, int] | None = None,
    out: torch.Tensor | None = None,
    round_output_to_uint8_grid: bool = False,
) -> torch.Tensor:
    """Resize CUDA uint8 HWC/NHWC RGB or RGBA to ``height x width``.

    Choose ``reference`` to match the model's CPU preprocessing:

    =================  ==========================  ===================================  ==============
    Reference          Allowed filters             Reference-specific options           Default output
    =================  ==========================  ===================================  ==============
    pillow             lanczos, bicubic, bilinear  lut                                  uint8
    torchvision        bicubic, bilinear           lut                                  uint8
    torch_interpolate  bilinear                    round_output_to_uint8_grid           float32
    =================  ==========================  ===================================  ==============

    ``pillow`` matches Pillow <13 ``Image.resize`` (22-bit weights).
    On RGBA input it resizes premultiplied colors, or copies the pixels when
    the size stays the same. RGBA accepts only the Pillow reference with
    no normalization, patches or padding.
    ``torchvision`` matches torchvision v2 ``functional.resize`` on a CPU uint8
    tensor with ``antialias=True``. Both round to uint8 after each resized axis.
    Optional ``lut`` maps those bytes through a float32 ``[3, 256]`` table on
    the CPU or input device. Choose either ``lut`` or the ``mean``/``std`` pair.

    ``torch_interpolate`` converts bytes to float32 in [0, 1] before interpolation.
    With ``align_corners=False`` and ``antialias=False``, the GPU output matches
    the single-threaded PyTorch CPU result bit for bit. Setting
    ``round_output_to_uint8_grid=True`` rounds the interpolated output to the
    nearest multiple of 1/255 before normalization. Its dtype stays float32.
    This reference also accepts four-sided ``pad=(left, right, top, bottom)``.

    All references accept ``crop``, ``mean``/``std``, ``patches`` and ``out``.
    ``crop=(top, left, height, width)`` selects a rectangle of the resized image.
    On RGB input, ``pad=(bottom, right)`` adds zeros to the cropped image
    before normalization with any reference.
    Pass ``mean`` and ``std`` together to normalize [0, 1] pixels per channel.
    Both forms of normalization (mean/std and LUT) return float32.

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
    float_resize = reference == "torch_interpolate"
    if not float_resize and round_output_to_uint8_grid:
        raise ValueError(
            f"reference={reference!r} already rounds to uint8 after each resized axis. "
            "Omit round_output_to_uint8_grid or set it to False."
        )
    top, left, output_h, output_w = crop
    pad_left, pad_right, pad_top, pad_bottom = pad
    canvas_h = output_h + pad_top + pad_bottom
    canvas_w = output_w + pad_left + pad_right
    channels = image.shape[-1]
    normalize = mean is not None or lut is not None
    if mean is not None and not float_resize:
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
        tiles = triton.cdiv(canvas_h * canvas_w * 3, 256)
        with torch.cuda.device(image.device):
            _bilinear_float[(tiles * batch_size,)](
                image,
                out,
                source_h,
                source_w,
                canvas_h,
                canvas_w,
                top,
                left,
                output_h,
                output_w,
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
