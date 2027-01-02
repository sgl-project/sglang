"""Lossless uint8 packing and device-side unpacking for normalized pixel patches.

Vision-language image processors typically convert uint8 RGB images into
normalized float32/bfloat16 patches (and for temporal patch encoders such as
Qwen-VL, duplicate single-frame images ``temporal_patch_size`` times). Each
normalized pixel value per channel comes from a 256-entry lookup table over
``uint8`` (``0..255``), so storing the single-frame ``uint8`` patches plus the
per-channel LUT is bit-exact lossless while cutting host cache RSS, ``/dev/shm``
transfer bytes, and H2D bandwidth by ``4x`` (BF16/FP16, ``T=2``) to ``8x``
(FP32, ``T=2``).

The wire representation stored on ``MultimodalDataItem.model_specific_data``
under ``PACKED_PIXEL_PATCHES_KEY`` is a msgpack-native plain ``dict`` containing
only immutable primitives (``bytes``, ``str``, ``int``), so it never triggers
pickle fallbacks or shared-memory wrapping and can be reused across VLM
families.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import torch

from sglang.srt.multimodal.deferred_image_preprocess import (
    deferred_output_shape,
    get_deferred_torchvision_spec,
    materialize_deferred_torchvision_into,
)
from sglang.srt.multimodal.mm_utils import (
    materialize_multimodal_features,
    run_dp_sharded_mrope_vision_model,
    run_dp_sharded_vision_model_on_items,
)
from sglang.srt.multimodal.transport.host_copy import (
    MIN_STAGED_H2D_BYTES,
    copy_to_device,
)

PACKED_PIXEL_PATCHES_KEY = "_sglang_packed_pixel_patches"

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}

# Bound transient unpack scratchpad (int32 index tensor <= 16 MiB plus
# single-frame float/bf16 slice <= 8-16 MiB) regardless of image size or batch.
_UNPACK_MAX_CHUNK_ELEMS = 4 * 1024 * 1024
_LUT_CACHE_MAX_SIZE = 64


def has_packed_pixel_patches(item: Any) -> bool:
    """Return whether ``item`` carries uint8-packed pixel patches."""
    data = getattr(item, "model_specific_data", None)
    return isinstance(data, Mapping) and PACKED_PIXEL_PATCHES_KEY in data


def get_packed_pixel_spec(item: Any) -> Optional[Mapping[str, Any]]:
    data = getattr(item, "model_specific_data", None)
    if not isinstance(data, Mapping):
        return None
    spec = data.get(PACKED_PIXEL_PATCHES_KEY)
    return spec if isinstance(spec, Mapping) else None


def _hashable_channel_param(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value)
    if isinstance(value, (int, float)):
        return float(value)
    return value


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(
        a.contiguous().view(torch.uint8),
        b.contiguous().view(torch.uint8),
    )


def _channel_lut_offsets(
    num_lut_channels: int, device: torch.device
) -> Optional[torch.Tensor]:
    if num_lut_channels <= 1:
        return None
    return (
        torch.arange(num_lut_channels, device=device, dtype=torch.int32) * 256
    ).view(1, num_lut_channels, 1)


def _deduplicate_channel_lut(lut: torch.Tensor) -> torch.Tensor:
    """Collapse ``[C, 256]`` to ``[1, 256]`` when all channels share identical bits."""
    if lut.ndim != 2 or lut.shape[1] != 256:
        raise ValueError(f"LUT must have shape [C, 256], got {tuple(lut.shape)}")
    if lut.shape[0] > 1:
        first = lut[0]
        if all(_bitwise_equal(lut[c], first) for c in range(1, lut.shape[0])):
            return first.unsqueeze(0).contiguous()
    return lut.contiguous()


def make_packed_pixel_spec(
    lut: torch.Tensor,
    *,
    channels: int,
    temporal_repeat: int,
    patch_elems: int,
) -> dict[str, Any]:
    """Build a msgpack-native metadata dict for packed ``uint8`` pixel patches."""
    if lut.dtype not in _DTYPE_TO_NAME:
        raise ValueError(f"Unsupported packed pixel LUT dtype: {lut.dtype}")
    if channels <= 0 or temporal_repeat <= 0 or patch_elems <= 0:
        raise ValueError(
            "channels, temporal_repeat, and patch_elems must be positive, got "
            f"({channels}, {temporal_repeat}, {patch_elems})"
        )
    compact_lut = _deduplicate_channel_lut(lut.detach().to("cpu"))
    if compact_lut.shape[0] not in (1, channels):
        raise ValueError(
            f"LUT channel count {compact_lut.shape[0]} does not match channels={channels}"
        )
    lut_bytes = compact_lut.contiguous().view(torch.uint8).numpy().tobytes()
    return {
        "lut": lut_bytes,
        "lut_dtype": _DTYPE_TO_NAME[compact_lut.dtype],
        "channels": int(channels),
        "temporal_repeat": int(temporal_repeat),
        "patch_elems": int(patch_elems),
    }


def _compute_processor_lut_fp32(
    image_processor: Any,
    *,
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: Any,
    image_std: Any,
    channels: int,
) -> torch.Tensor:
    if hasattr(image_processor, "rescale_and_normalize"):
        ramp = (
            torch.arange(256, dtype=torch.uint8)
            .expand(1, channels, 1, 256)
            .contiguous()
        )
        table = image_processor.rescale_and_normalize(
            ramp,
            do_rescale,
            rescale_factor,
            do_normalize,
            image_mean,
            image_std,
        )
        return table.to(torch.float32).reshape(channels, 256).contiguous()

    if hasattr(image_processor, "rescale") and hasattr(image_processor, "normalize"):
        x: np.ndarray = np.broadcast_to(
            np.arange(256, dtype=np.uint8)[None, None, :], (channels, 1, 256)
        ).copy()
        if do_rescale:
            x = image_processor.rescale(
                x,
                scale=rescale_factor,
                input_data_format="channels_first",
                data_format="channels_first",
            )
        if do_normalize:
            x = image_processor.normalize(
                x,
                mean=image_mean,
                std=image_std,
                input_data_format="channels_first",
                data_format="channels_first",
            )
        return torch.from_numpy(
            np.ascontiguousarray(x, dtype=np.float32).reshape(channels, 256)
        )

    ramp_f32 = torch.arange(256, dtype=torch.float32).expand(channels, 256).clone()
    if do_rescale:
        ramp_f32 = ramp_f32 * float(rescale_factor)
    if do_normalize:
        mean_t = torch.as_tensor(image_mean, dtype=torch.float32).reshape(-1, 1)
        std_t = torch.as_tensor(image_std, dtype=torch.float32).reshape(-1, 1)
        ramp_f32 = (ramp_f32 - mean_t) / std_t
    return ramp_f32.contiguous()


@lru_cache(maxsize=_LUT_CACHE_MAX_SIZE)
def _build_channel_lut_cached(
    processor_cls: type,
    do_rescale: bool,
    rescale_factor: Optional[float],
    do_normalize: bool,
    image_mean: Any,
    image_std: Any,
    channels: int,
    temporal_repeat: int,
    patch_elems: int,
    resolved_dtype: torch.dtype,
    sample_processor: Any,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    del processor_cls  # Part of the cache key; sample_processor provides methods.
    lut_fp32 = _compute_processor_lut_fp32(
        sample_processor,
        do_rescale=do_rescale,
        rescale_factor=rescale_factor,
        do_normalize=do_normalize,
        image_mean=image_mean,
        image_std=image_std,
        channels=channels,
    )
    lut_target = (
        lut_fp32
        if resolved_dtype == torch.float32
        else lut_fp32.to(resolved_dtype).contiguous()
    )
    spec = make_packed_pixel_spec(
        lut_target,
        channels=channels,
        temporal_repeat=temporal_repeat,
        patch_elems=patch_elems,
    )
    return lut_fp32, lut_target, spec


def build_channel_lut_from_processor(
    image_processor: Any,
    *,
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: Any,
    image_std: Any,
    channels: int = 3,
    temporal_repeat: int = 1,
    patch_elems: int = 1,
    target_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute the exact 256-entry per-channel LUT emitted by ``image_processor``.

    Returns ``(lut_fp32, lut_target, spec)`` where ``lut_fp32`` has shape
    ``[C, 256]`` in float32, ``lut_target`` is cast to ``target_dtype`` (or
    float32 if ``None``), and ``spec`` is the msgpack-safe metadata dict.
    """
    resolved_dtype = target_dtype if target_dtype is not None else torch.float32
    if resolved_dtype not in _DTYPE_TO_NAME:
        raise ValueError(
            f"Unsupported target dtype for packed pixels: {resolved_dtype}"
        )

    # Key only by immutable config fields plus class identity (not instance identity)
    # so identical configs across workers share one cached LUT.
    return _build_channel_lut_cached(
        type(image_processor),
        bool(do_rescale),
        float(rescale_factor) if rescale_factor is not None else None,
        bool(do_normalize),
        _hashable_channel_param(image_mean),
        _hashable_channel_param(image_std),
        int(channels),
        int(temporal_repeat),
        int(patch_elems),
        resolved_dtype,
        _ProcessorRef(image_processor),
    )


class _ProcessorRef:
    """Wrapper that compares equal by processor class so lru_cache keys stay small."""

    __slots__ = ("processor",)

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __hash__(self) -> int:
        return hash(type(self.processor))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ProcessorRef) and type(self.processor) is type(
            other.processor
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.processor, name)


def _lookup_1frame(
    indices: torch.Tensor,
    lut_flat: torch.Tensor,
    ch_offsets: Optional[torch.Tensor],
) -> torch.Tensor:
    if ch_offsets is None:
        return lut_flat[indices]
    return lut_flat[indices + ch_offsets]


def pack_affine_pixel_patches(
    patches: torch.Tensor,
    *,
    lut_target: torch.Tensor,
    lut_fp32: Optional[torch.Tensor] = None,
    channels: int,
    temporal_repeat: int,
    patch_elems: int,
) -> Optional[torch.Tensor]:
    """Losslessly pack normalized ``[N, C * T * P*P]`` patches into ``uint8``.

    Verifies that all ``temporal_repeat`` slices are bitwise equal and that
    unpacking the packed ``uint8`` patches through ``lut_target`` reproduces
    ``patches`` bit-for-bit. Returns ``None`` if any value cannot round-trip
    exactly so callers transparently keep the unpacked tensor.
    """
    if (
        not isinstance(patches, torch.Tensor)
        or patches.ndim != 2
        or patches.dtype not in _DTYPE_TO_NAME
        or patches.shape[1] != channels * temporal_repeat * patch_elems
    ):
        return None
    if patches.shape[0] == 0:
        return torch.empty(
            (0, channels * patch_elems), dtype=torch.uint8, device=patches.device
        )

    num_tokens = patches.shape[0]
    view = patches.view(num_tokens, channels, temporal_repeat, patch_elems)
    if temporal_repeat > 1:
        first_slice = view[:, :, :1, :].expand_as(view[:, :, 1:, :])
        if not _bitwise_equal(view[:, :, 1:, :], first_slice):
            return None
    frame0 = view[:, :, 0, :].contiguous()

    lut_ref = (lut_fp32 if lut_fp32 is not None else lut_target).to(
        device=patches.device, dtype=torch.float32
    )
    lut_dev = _deduplicate_channel_lut(
        lut_target.to(device=patches.device, dtype=patches.dtype)
    )
    lut_flat = lut_dev.reshape(-1)
    ch_offsets = _channel_lut_offsets(lut_dev.shape[0], patches.device)

    lut0 = lut_ref[:, 0].view(1, -1, 1)
    step = ((lut_ref[:, 255] - lut_ref[:, 0]) / 255.0).view(1, -1, 1)
    if not bool(torch.isfinite(step).all() and (step != 0).all()):
        return None

    indices = ((frame0.float() - lut0) / step).round_().clamp_(0, 255).to(torch.int32)
    reconstructed = _lookup_1frame(indices, lut_flat, ch_offsets)
    if not _bitwise_equal(reconstructed, frame0):
        # Lower-precision dtypes (e.g. BF16 with ImageNet/CLIP std) can place a
        # rounded value closer to an adjacent uint8 endpoint; check +/-1 slots.
        mismatch = reconstructed != frame0
        for delta in (-1, 1):
            if not bool(mismatch.any()):
                break
            candidate = (indices + delta).clamp_(0, 255)
            cand_vals = _lookup_1frame(candidate, lut_flat, ch_offsets)
            fixed = mismatch & (cand_vals == frame0)
            if bool(fixed.any()):
                indices = torch.where(fixed, candidate, indices)
                reconstructed = torch.where(fixed, cand_vals, reconstructed)
                mismatch = mismatch & ~fixed
        if not _bitwise_equal(reconstructed, frame0):
            return None

    return (
        indices.to(torch.uint8).reshape(num_tokens, channels * patch_elems).contiguous()
    )


@lru_cache(maxsize=_LUT_CACHE_MAX_SIZE)
def _get_device_lut(
    lut_bytes: bytes,
    lut_dtype_name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    lut_dtype = _NAME_TO_DTYPE[lut_dtype_name]
    lut_cpu = (
        torch.frombuffer(bytearray(lut_bytes), dtype=torch.uint8)
        .view(lut_dtype)
        .reshape(-1, 256)
    )
    lut_dev = lut_cpu.to(device=device, dtype=dtype).contiguous()
    return lut_dev.reshape(-1), _channel_lut_offsets(lut_dev.shape[0], device)


def unpacked_pixel_shape(
    packed: torch.Tensor, spec: Mapping[str, Any]
) -> tuple[int, int]:
    channels = int(spec["channels"])
    temporal_repeat = int(spec["temporal_repeat"])
    patch_elems = int(spec["patch_elems"])
    expected_in = channels * patch_elems
    if (
        packed.ndim != 2
        or packed.dtype != torch.uint8
        or packed.shape[1] != expected_in
    ):
        raise ValueError(
            "Packed pixel patches must be 2D uint8 with width "
            f"{expected_in}, got shape={tuple(packed.shape)} dtype={packed.dtype}"
        )
    return int(packed.shape[0]), channels * temporal_repeat * patch_elems


def unpack_pixel_patches_into(
    packed: torch.Tensor,
    spec: Mapping[str, Any],
    *,
    out: torch.Tensor,
) -> None:
    """Unpack ``uint8`` patches into a pre-allocated ``[N, C * T * P*P]`` buffer.

    Processes rows in bounded chunks so temporary index and LUT-lookup buffers
    stay small and are freed immediately even for high-resolution images or
    large batches.
    """
    num_tokens, expected_out = unpacked_pixel_shape(packed, spec)
    if out.ndim != 2 or out.shape != (num_tokens, expected_out):
        raise ValueError(
            f"Unpack output buffer shape mismatch: expected {(num_tokens, expected_out)}, "
            f"got {tuple(out.shape)}"
        )
    if num_tokens == 0:
        return

    channels = int(spec["channels"])
    temporal_repeat = int(spec["temporal_repeat"])
    patch_elems = int(spec["patch_elems"])
    lut_flat, ch_offsets = _get_device_lut(
        spec["lut"], spec["lut_dtype"], out.dtype, out.device
    )

    elems_per_row = channels * patch_elems
    rows_per_chunk = max(1, _UNPACK_MAX_CHUNK_ELEMS // elems_per_row)

    for start in range(0, num_tokens, rows_per_chunk):
        end = min(start + rows_per_chunk, num_tokens)
        rows = end - start
        chunk = packed[start:end]
        if chunk.device != out.device:
            chunk_dev = torch.empty(chunk.shape, dtype=torch.uint8, device=out.device)
            chunk_dev.copy_(chunk, non_blocking=True)
            chunk = chunk_dev
        idx = chunk.view(rows, channels, patch_elems).to(torch.int32)
        if ch_offsets is not None:
            idx.add_(ch_offsets)
        unpacked_1f = lut_flat[idx]
        dst = out[start:end].view(rows, channels, temporal_repeat, patch_elems)
        dst.copy_(unpacked_1f.unsqueeze(2))
        del chunk, idx, unpacked_1f


def unpack_pixel_patches(
    packed: torch.Tensor,
    spec: Mapping[str, Any],
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Unpack ``uint8`` pixel patches into a newly allocated tensor."""
    num_tokens, out_width = unpacked_pixel_shape(packed, spec)
    target_device = device if device is not None else packed.device
    target_dtype = dtype if dtype is not None else _NAME_TO_DTYPE[spec["lut_dtype"]]
    out = torch.empty((num_tokens, out_width), device=target_device, dtype=target_dtype)
    unpack_pixel_patches_into(packed, spec, out=out)
    return out


def materialized_pixel_row_count(item: Any, feature: torch.Tensor) -> int:
    """Return the materialized leading patch-row count for plain, packed, or deferred items."""
    deferred_spec = get_deferred_torchvision_spec(item)
    if deferred_spec is not None:
        return deferred_spec.num_patches
    return int(feature.shape[0])


def materialize_pixel_features(
    items: Sequence[Any],
    *,
    features: Optional[Sequence[torch.Tensor]] = None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Materialize a batch of pixel features (deferred, packed, unpacked, or mixed) into one buffer."""
    if not items:
        raise ValueError("items must contain at least one element")
    resolved_features = (
        [item.feature for item in items] if features is None else list(features)
    )
    if len(resolved_features) != len(items):
        raise ValueError(
            f"features length {len(resolved_features)} does not match items length {len(items)}"
        )

    deferred_specs = [get_deferred_torchvision_spec(item) for item in items]
    packed_specs = [get_packed_pixel_spec(item) for item in items]
    if not any(spec is not None for spec in deferred_specs) and not any(
        spec is not None for spec in packed_specs
    ):
        return materialize_multimodal_features(
            resolved_features, device=device, dtype=dtype
        )

    trailing_shape: Optional[tuple[int, ...]] = None
    row_counts: list[int] = []
    total_tokens = 0
    for feature, deferred_spec, packed_spec in zip(
        resolved_features, deferred_specs, packed_specs
    ):
        if not isinstance(feature, torch.Tensor):
            raise TypeError(f"expected torch.Tensor, got {type(feature)}")
        if deferred_spec is not None:
            rows, width = deferred_output_shape(deferred_spec)
            item_trailing: tuple[int, ...] = (width,)
        elif packed_spec is not None:
            rows, width = unpacked_pixel_shape(feature, packed_spec)
            item_trailing = (width,)
        else:
            if feature.ndim == 0:
                raise ValueError(
                    "multimodal feature tensors must have a leading dimension"
                )
            rows = int(feature.shape[0])
            item_trailing = tuple(feature.shape[1:])
        if trailing_shape is None:
            trailing_shape = item_trailing
        elif item_trailing != trailing_shape:
            raise ValueError(
                "multimodal feature tensors must have matching trailing shapes: "
                f"expected {trailing_shape}, got {(rows, *item_trailing)}"
            )
        row_counts.append(rows)
        total_tokens += rows

    output = torch.empty(
        (total_tokens, *trailing_shape),
        device=device,
        dtype=dtype,
    )
    offset = 0
    for feature, deferred_spec, packed_spec, length in zip(
        resolved_features, deferred_specs, packed_specs, row_counts
    ):
        dst = output[offset : offset + length]
        if deferred_spec is not None:
            materialize_deferred_torchvision_into(feature, deferred_spec, out=dst)
        elif packed_spec is not None:
            unpack_pixel_patches_into(feature, packed_spec, out=dst)
        elif feature.nbytes < MIN_STAGED_H2D_BYTES:
            dst.copy_(feature, non_blocking=True)
        else:
            copy_to_device(dst=dst, src=feature)
        offset += length
    return output


def run_dp_sharded_pixel_vision_model(
    items: Sequence[Any],
    vision_model: torch.nn.Module,
    grid_thw: torch.Tensor,
    *,
    rope_type: str = "rope_3d",
) -> torch.Tensor:
    """Run DP-sharded M-RoPE vision encoding for item-per-grid or bundled plain inputs."""
    grid_thw_list = grid_thw.tolist()
    if len(items) == len(grid_thw_list):
        return run_dp_sharded_vision_model_on_items(
            items,
            vision_model,
            grid_thw_list,
            rope_type=rope_type,
            load_local_pixel_values=lambda indices: materialize_pixel_features(
                [items[idx] for idx in indices],
                device=vision_model.device,
                dtype=vision_model.dtype,
            ),
            pixel_values_device=vision_model.device,
            pixel_values_dtype=vision_model.dtype,
        )
    # Encoder-only disaggregation can bundle multiple grids' patches into one
    # plain MultimodalDataItem; preserve patch-offset slicing for bundled inputs.
    pixel_values = materialize_pixel_features(
        items, device=vision_model.device, dtype=vision_model.dtype
    )
    return run_dp_sharded_mrope_vision_model(
        vision_model, pixel_values, grid_thw_list, rope_type=rope_type
    )
