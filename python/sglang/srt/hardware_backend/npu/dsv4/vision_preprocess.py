# SPDX-License-Identifier: Apache-2.0
"""RGB decoding, PIL-compatible resizing and patch packing on Ascend."""

import asyncio
import struct
from functools import cache, lru_cache, partial

import numpy as np
import torch
import torch.nn.functional as F

from sglang.srt.multimodal.deepseek_v41_image_processing import (
    _plan_image_resize,
    patchify_image,
    prepare_image,
    to_rgb,
)

IMAGE_PAD_VALUE = 127
_WORD_BYTES = torch.int32.itemsize
_PAD_WORD = int.from_bytes(bytes([IMAGE_PAD_VALUE]) * _WORD_BYTES, "little")
UINT8_MAX = 255
_PIXEL_MIDPOINT = UINT8_MAX / 2

# A twofold downscale bounds both transfer size and bicubic filter support.
_MAX_DOWNSCALE = 2
# Cache a pair of axis filters per resize and stream, not per image.
_RESIZE_FILTER_CACHE_SIZE = 32


class AscendImagePreprocessor:
    """Resolve the decoder and patch format once, before cache fingerprinting."""

    # Limit concurrent RGB decodes and resize buffers for high-resolution inputs.
    batch_size = 4

    def __init__(self, extension, *, device_resize):
        self.uses_artifacts = device_resize or extension is not None
        if extension is None:
            self.decoder_name = None
            self.backend = "npu" if device_resize else "pil_uint8"
            # The device path can decline a resize. Its CPU fallback must
            # produce normalized patches because only pil_uint8 marks raw bytes.
            self.cpu_patchify = patchify_image if device_resize else patchify_pil_bytes
            return

        self.backend = "npu" if device_resize else "rust"
        common = getattr(extension, "common", None)
        self.decode_png = getattr(common, "image_decode_rgb", None)
        self.decoder_name = (
            "torchvision_jpeg_rust_png"
            if self.decode_png is not None
            else "torchvision"
        )
        self.cpu_patchify = partial(
            patchify_rust_bytes, resize_patchify=extension.dsv41.resize_patchify
        )

    def decode_snapshot(self, data):
        if self.decoder_name is not None and isinstance(data, bytes):
            return decode_rgb(data, decode_png=self.decode_png)
        return None

    @classmethod
    async def prepare_batch(cls, entries, prepare_artifacts):
        """Parallelize independent images while retaining the shared cache checks."""
        artifacts = []
        for start in range(0, len(entries), cls.batch_size):
            group = entries[start : start + cls.batch_size]
            # Entries can share a lazy PIL image. Decode those in one worker.
            if len(group) == 1 or len({id(e.media) for e in group}) < len(group):
                artifacts.extend(await asyncio.to_thread(prepare_artifacts, group))
            else:
                jobs = (
                    asyncio.to_thread(prepare_artifacts, [entry]) for entry in group
                )
                for batch in await asyncio.gather(*jobs):
                    artifacts.extend(batch)
        return artifacts

    def patchify(self, image, config):
        if self.backend == "npu":
            prepared = prepare_image_npu(image, config)
            if prepared is not None:
                return prepared
        patches, h, w, lh, lw = self.cpu_patchify(image, config)
        return patches, None, h, w, lh, lw


# A PNG may carry orientation after IDAT. Pillow's getexif() would inflate
# the image before the RGB decoder runs, so skip payloads by chunk length.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_CHUNK = struct.Struct(">I4s")
_PNG_CRC_BYTES = 4
_PNG_ORIENTATION_KEYS = (b"XML:com.adobe.xmp\0", b"Raw profile type exif\0")


def _png_has_orientation_metadata(data: bytes) -> bool:
    pos = len(_PNG_SIGNATURE)
    while pos + _PNG_CHUNK.size <= len(data):
        size, kind = _PNG_CHUNK.unpack_from(data, pos)
        pos += _PNG_CHUNK.size
        if kind == b"eXIf":
            return True
        if kind in (b"iTXt", b"tEXt", b"zTXt") and data.startswith(
            _PNG_ORIENTATION_KEYS, pos, pos + size
        ):
            return True
        pos += size + _PNG_CRC_BYTES
    return False


def decode_rgb(data: bytes, *, decode_png=None):
    """Decode plain RGB snapshots to contiguous HWC bytes."""
    from io import BytesIO

    from PIL import ExifTags, Image

    try:
        # Keep Pillow's size checks. Leave color conversion, transparency,
        # animation and orientation changes to the shared image loader.
        with Image.open(BytesIO(data)) as image:
            if image.mode != "RGB" or "transparency" in image.info:
                return None
            if image.format == "JPEG":
                if image.getexif().get(ExifTags.Base.Orientation, 1) != 1:
                    return None
            elif image.format == "PNG":
                if image.is_animated or _png_has_orientation_metadata(data):
                    return None
                # Rust writes lossless PNG directly in HWC order. Keep JPEG on
                # torchvision because the Rust JPEG decoder can round differently.
                if decode_png is not None:
                    h, w, rgb = decode_png(data)
                    return rgb.reshape(h, w, 3)
            else:
                return None
    except (
        OSError,
        RuntimeError,
        SyntaxError,
        ValueError,
        Image.DecompressionBombError,
    ):
        # The shared loader reports malformed inputs as request errors.
        return None

    try:
        from torchvision.io import decode_image

        encoded = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        pixels = decode_image(encoded)
    except (ImportError, AttributeError, OSError, RuntimeError):
        # torchvision can be installed without its optional image codecs.
        return None
    if pixels.dtype != torch.uint8 or pixels.shape[0] != 3:
        return None
    return pixels.permute(1, 2, 0).contiguous().numpy()


def prepare_image_npu(image, config):
    """Send unnormalized HWC bytes only when the resize has bounded support."""
    if isinstance(image, np.ndarray):
        height, width, _ = image.shape
    else:
        width, height = image.size
    plan, lh, lw = _plan_image_resize(width, height, config)
    if (
        width > _MAX_DOWNSCALE * plan["resize_w"]
        or height > _MAX_DOWNSCALE * plan["resize_h"]
    ):
        return None
    if not isinstance(image, np.ndarray):
        image = np.array(image if image.mode == "RGB" else to_rgb(image))
    p = plan["patch_size"]
    return (
        torch.from_numpy(image),
        plan,
        plan["height"] // p,
        plan["width"] // p,
        lh,
        lw,
    )


# Match PIL's 8-bit resampler in rust/sglang-mm/src/common/resize.rs.
# An int32 accumulator reserves eight pixel bits and two bits for overshoot.
_PIL_PRECISION_BITS = 32 - 8 - 2
_PIL_ROUNDING_BIAS = 1 << (_PIL_PRECISION_BITS - 1)
_BICUBIC_RADIUS = 2
_BICUBIC_A = -0.5


def _bicubic_coefficients(src: int, dst: int):
    """Build per-tap source indices and signed fixed-point filter weights."""
    scale = src / dst
    filter_scale = max(scale, 1.0)
    support = _BICUBIC_RADIUS * filter_scale
    center = (np.arange(dst) + 0.5) * scale
    start = (center - support + 0.5).astype(np.int32).clip(min=0)
    stop = (center + support + 0.5).astype(np.int32).clip(max=src)
    indices = start[:, None] + np.arange((stop - start).max(), dtype=np.int32)
    x = np.abs((indices - center[:, None] + 0.5) * (1 / filter_scale))
    # Keys cubic convolution with Pillow's parameter and evaluation order.
    a = _BICUBIC_A
    weights = np.where(
        x < 1,
        ((a + 2) * x - (a + 3)) * x * x + 1,
        np.where(x < _BICUBIC_RADIUS, (((x - 5) * x + 8) * x - 4) * a, 0.0),
    )
    weights[indices >= stop[:, None]] = 0
    # Normalize in tap order, then round ties away from zero as PIL does.
    weights /= weights.cumsum(axis=1)[:, -1:]
    weights *= 1 << _PIL_PRECISION_BITS
    fixed = (weights + np.copysign(0.5, weights)).astype(np.int32)
    indices = indices.clip(max=src - 1)
    return np.stack((indices.T, fixed.T))


@lru_cache(maxsize=_RESIZE_FILTER_CACHE_SIZE)
def _resize_filters(
    horizontal, vertical, device, _stream_id, *, horizontal_dim=1, packed=False
):
    """Upload both axes together and reuse their views on the producing stream."""
    # Each distinct resize needs one pair of [taps, output size] tables.
    # Skip unchanged axes and share a single pair for identical scales and sizes.
    tables = {}
    for axis in (horizontal, vertical):
        if axis[0] != axis[1] and axis not in tables:
            tables[axis] = _bicubic_coefficients(*axis)

    if not tables:
        return None, None

    flat = np.concatenate(list(tables.values()), axis=None)
    flat = torch.from_numpy(flat).to(device)
    parts = flat.split([table.size for table in tables.values()])
    filters = {
        axis: part.view(table.shape).unbind(0)
        for (axis, table), part in zip(tables.items(), parts)
    }

    if packed:
        return filters.get(horizontal), filters.get(vertical)

    # Build the per-tap views once, with weights broadcast along the right
    # image dimension. Identical axes share storage but use different shapes.
    def taps(axis, dim):
        if axis not in filters:
            return None
        indices, weights = filters[axis]
        shape = [1, 1, 1]
        shape[dim] = axis[1]
        return tuple(zip(indices.unbind(0), weights.view(-1, *shape).unbind(0)))

    return taps(horizontal, horizontal_dim), taps(vertical, 0)


def _round_pixels(acc, arch22):
    acc.add_(_PIL_ROUNDING_BIAS)
    if arch22:
        # Int32 right shift is expensive on 910C. Clear the fractional bits
        # before casting so FP32 cannot round a value up across a pixel boundary.
        scale = 1 << _PIL_PRECISION_BITS
        pixels = acc.bitwise_and_(-scale).float().mul_(1 / scale)
    else:
        pixels = acc >> _PIL_PRECISION_BITS
    return pixels.clamp_(0, UINT8_MAX).to(torch.uint8)


def _resize_axis(pixels, dim, filters, arch22):
    if filters is None:
        return pixels
    # Accumulate one tap at a time instead of expanding the full RGB image
    # by the filter width. Round and saturate before the next pass.
    remaining = iter(filters)
    index, weight = next(remaining)
    acc = pixels.index_select(dim, index) * weight
    for index, weight in remaining:
        acc.addcmul_(pixels.index_select(dim, index), weight)
    return _round_pixels(acc, arch22)


@cache
def _row_filter():
    # Some wheels export the operator but only register it on arch22.
    try:
        from sgl_kernel_npu.operators.multimodal import resample_rows_u8
        from sgl_kernel_npu.operators.utils.registry import (
            UnsupportedGenerationError,
            get_impl,
        )
    except ImportError:
        return None
    try:
        get_impl(resample_rows_u8, "auto")
    except UnsupportedGenerationError:
        return None
    return resample_rows_u8


def _filter_rows(pixels, filters, resample):
    indices, weights = filters
    rows = resample(
        pixels.flatten(1), indices, weights, precision_bits=_PIL_PRECISION_BITS
    )
    return rows.view(-1, *pixels.shape[1:])


def _transpose_rgb(pixels, arch22):
    if not arch22:
        return pixels.transpose(0, 1).contiguous()
    # FP16 represents every byte exactly. Transposing three half channels
    # on arch22 saves more time than the two casts cost on large images.
    return pixels.half().transpose(0, 1).contiguous().byte()


def _resize_image(pixels, height, width, arch22):
    """Apply Pillow's horizontal pass before the vertical pass."""
    from sglang.srt.environ import envs

    device = pixels.device
    stream_id = (
        torch.npu.current_stream(device).npu_stream if device.type == "npu" else None
    )
    # On 910C, each horizontal gather would read groups of just three
    # bytes. Transpose once so every filter tap can copy contiguous rows.
    transpose = arch22 and pixels.shape[1] != width
    resample = None
    if device.type == "npu" and envs.SGLANG_NPU_VIT_FUSION.get():
        resample = _row_filter()
    horizontal, vertical = _resize_filters(
        (pixels.shape[1], width),
        (pixels.shape[0], height),
        device,
        stream_id,
        horizontal_dim=0 if transpose else 1,
        packed=resample is not None,
    )
    if resample is not None:
        if horizontal is not None:
            columns = _filter_rows(_transpose_rgb(pixels, arch22), horizontal, resample)
            pixels = _transpose_rgb(columns, arch22)
        if vertical is not None:
            pixels = _filter_rows(pixels, vertical, resample)
        return pixels

    if transpose:
        x = _resize_axis(pixels.transpose(0, 1).contiguous(), 0, horizontal, arch22)
        x = x.transpose(0, 1).contiguous()
    else:
        x = _resize_axis(pixels, 1, horizontal, arch22)
    return _resize_axis(x, 0, vertical, arch22)


def materialize_image_npu(pixels: torch.Tensor, plan: dict) -> torch.Tensor:
    """Resize only when needed, then pad and pack the image in CHW patch order."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    arch22 = is_npu_arch22()
    height, width = plan["resize_h"], plan["resize_w"]
    if pixels.shape[:2] != (height, width):
        pixels = _resize_image(pixels, height, width, arch22)
    if (height, width) != (plan["height"], plan["width"]):
        pixels = _pad_image(pixels, plan, arch22)
    # Normalization is pointwise. On 910C the HWC-to-CHW transpose is
    # faster on BF16, even though the elements are twice as wide.
    patch_size = plan["patch_size"]
    if arch22:
        return pack_rgb_patches(normalize_patches(pixels), patch_size)
    return normalize_patches(pack_rgb_patches(pixels, patch_size))


def _pad_image(pixels, plan, arch22):
    """Center the resized pixels using the checkpoint's rounded offsets."""
    height, width = plan["height"], plan["width"]
    top, left = plan["top"], plan["left"]
    h, w, channels = pixels.shape
    if arch22:
        # On 910C a byte Fill can take longer than the resize itself.
        # Fill whole words and trim any trailing bytes before the HWC view.
        size = height * width * channels
        words = (size + _WORD_BYTES - 1) // _WORD_BYTES
        storage = pixels.new_full((words,), _PAD_WORD, dtype=torch.int32)
        padded = storage.view(torch.uint8)[:size].view(height, width, channels)
        padded[top : top + h, left : left + w].copy_(pixels)
        return padded
    padding = (0, 0, left, width - w - left, top, height - h - top)
    return F.pad(pixels, padding, value=IMAGE_PAD_VALUE)


def pack_rgb_patches(pixels: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Pack an HWC image in row-major patch order, with CHW within each patch."""
    height, width, channels = pixels.shape
    p = patch_size
    return (
        pixels.reshape(height // p, p, width // p, p, channels)
        .permute(0, 2, 4, 1, 3)
        .reshape(-1, channels, p, p)
    )


def normalize_patches(patches: torch.Tensor) -> torch.Tensor:
    """Map byte pixels to [-1, 1] in FP32 before rounding to BF16."""
    # Center first. Dividing before subtracting one loses enough precision
    # on Ascend to round the gray padding byte (127) to a different BF16 value.
    return patches.float().sub_(_PIXEL_MIDPOINT).div_(_PIXEL_MIDPOINT).bfloat16()


def patchify_rust_bytes(image, config, *, resize_patchify):
    """Pass decoded HWC bytes directly to Rust, including host resize fallbacks."""
    if isinstance(image, np.ndarray):
        pixels = image
        height, width, _ = pixels.shape
        plan, lh, lw = _plan_image_resize(width, height, config)
    else:
        pixels, plan, lh, lw = prepare_image(image, config)

    p = plan["patch_size"]
    height, width = plan["height"], plan["width"]
    bits = resize_patchify(
        pixels,
        (height, width),
        (plan["resize_h"], plan["resize_w"]),
        (plan["top"], plan["left"]),
        p,
    )
    patches = torch.from_numpy(bits).view(torch.bfloat16).view(-1, 3, p, p)
    return patches, height // p, width // p, lh, lw


def patchify_pil_bytes(image, config):
    """Keep CPU-resized patches in bytes until the worker uploads them."""
    from PIL import Image

    rgb = image if image.mode == "RGB" else to_rgb(image)
    plan, lh, lw = _plan_image_resize(*rgb.size, config)
    size = plan["resize_w"], plan["resize_h"]
    resized = rgb.resize(size, resample=Image.Resampling.BICUBIC)
    target = plan["width"], plan["height"]
    if size != target:
        padded = Image.new("RGB", target, (IMAGE_PAD_VALUE,) * 3)
        padded.paste(resized, (plan["left"], plan["top"]))
        resized = padded
    p = plan["patch_size"]
    patches = pack_rgb_patches(torch.from_numpy(np.array(resized)), p)
    return patches, resized.height // p, resized.width // p, lh, lw
