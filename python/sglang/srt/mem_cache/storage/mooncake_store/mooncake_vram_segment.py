from __future__ import annotations

import logging
import os
from typing import Any, List, Sequence, Tuple

import msgspec

logger = logging.getLogger(__name__)

# RealClient::allocateAndMountSegment aligns segments to 16 MiB (0x1000000).
MOONCAKE_SEGMENT_ALIGN_BYTES = 16 * 1024 * 1024
# Fallback chunk size when single-segment mount_segment fails on NICs with small max_mr_size.
FALLBACK_VRAM_MOUNT_CHUNK_BYTES = 16 * (1024**3)
# Default 0 = mount the whole GPU HBM allocation as a single Mooncake segment
# (Mooncake >= 0.3.14 RdmaTransport::registerLocalMemory splits MRs internally),
# automatically falling back to FALLBACK_VRAM_MOUNT_CHUNK_BYTES if single mount fails.
DEFAULT_VRAM_MOUNT_CHUNK_BYTES = 0

_UNSUPPORTED_MOONCAKE_MSG = (
    "Mounting GPU HBM segments requires Mooncake >= 0.3.15 "
    "with native MooncakeDistributedStore.mount_segment(buffer_ptr, size, protocol, location)."
)


class MountedVramSegment(msgspec.Struct, frozen=True):
    """Metadata for one mounted CUDA HBM chunk tracked for deterministic unmount."""

    ptr: int
    size: int
    segment_ids: Tuple[str, ...]


def is_safe_gpu_memcpy_env(raw: str) -> bool:
    """Return True iff raw MC_STORE_MEMCPY value is guaranteed disabled in Mooncake C++.

    Mooncake's C++ TryParseBool only recognizes exact false tokens without surrounding
    whitespace; values such as 'auto' or ' 0 ' fall back to enabled/auto-detect and
    can SIGSEGV on CUDA HBM pointers.
    """
    if raw == "":
        return True
    if raw != raw.strip():
        return False
    return raw.lower() in ("0", "false", "no", "off")


def align_segment_bytes(
    size_bytes: int, align: int = MOONCAKE_SEGMENT_ALIGN_BYTES
) -> int:
    if size_bytes <= 0 or align <= 0:
        return 0
    return (int(size_bytes) // int(align)) * int(align)


def _call_native_mount(
    store: Any,
    ptr: int,
    size: int,
    protocol: str,
    location: str,
) -> Tuple[int, Tuple[str, ...]]:
    mount_fn = getattr(store, "mount_segment", None)
    if mount_fn is None:
        raise RuntimeError(_UNSUPPORTED_MOONCAKE_MSG)
    try:
        res = mount_fn(int(ptr), int(size), protocol, location)
    except TypeError as exc:
        raise RuntimeError(_UNSUPPORTED_MOONCAKE_MSG) from exc
    if not isinstance(res, dict):
        raise RuntimeError(f"Unexpected response from Mooncake mount_segment: {res!r}")
    rc = int(res.get("ret", -1))
    raw_ids = res.get("segment_ids") or ()
    seg_ids = tuple(str(sid) for sid in raw_ids if sid)
    return rc, seg_ids


def mount_cuda_segment_chunks(
    store: Any,
    base_ptr: int,
    total_bytes: int,
    *,
    protocol: str = "rdma",
    location: str = "cuda:0",
    chunk_bytes: int = DEFAULT_VRAM_MOUNT_CHUNK_BYTES,
    fallback_chunk_bytes: int = FALLBACK_VRAM_MOUNT_CHUNK_BYTES,
) -> List[MountedVramSegment]:
    """Mount a contiguous CUDA HBM allocation into Mooncake Store via native pybind11 API.

    When ``chunk_bytes <= 0`` (default) or ``chunk_bytes >= aligned_total``, attempts a
    single whole-segment ``store.mount_segment`` call first and automatically falls back
    to ``fallback_chunk_bytes`` (16 GiB) chunks if that fails.

    Hard safety invariants:
    - Refuses any non-RDMA protocol because Mooncake enables CPU memcpy on TCP segments.
    - Refuses mounting when ``MC_STORE_MEMCPY`` is enabled (would SIGSEGV on CUDA pointers).
    """
    norm_proto = str(protocol or "").strip().lower()
    if norm_proto != "rdma":
        raise ValueError(
            f"Refusing to mount GPU HBM segment on non-RDMA protocol={protocol!r}"
        )
    raw_memcpy = os.environ.get("MC_STORE_MEMCPY", "")
    if not is_safe_gpu_memcpy_env(raw_memcpy):
        raise ValueError(
            f"Refusing to mount GPU HBM segment while MC_STORE_MEMCPY={raw_memcpy!r} "
            "is not explicitly disabled (only '', '0', 'false', 'no', 'off' without "
            "whitespace are safe; CPU memcpy on CUDA HBM pointers would SIGSEGV)."
        )
    if base_ptr <= 0:
        raise ValueError(f"Invalid CUDA buffer pointer: {base_ptr:#x}")

    aligned_total = align_segment_bytes(total_bytes)
    if aligned_total <= 0:
        return []

    aligned_chunk = align_segment_bytes(chunk_bytes) if chunk_bytes > 0 else 0
    if aligned_chunk <= 0 or aligned_chunk >= aligned_total:
        rc, seg_ids = _call_native_mount(
            store, int(base_ptr), aligned_total, norm_proto, location
        )
        if rc == 0:
            return [
                MountedVramSegment(
                    ptr=int(base_ptr), size=aligned_total, segment_ids=seg_ids
                )
            ]
        fb_step = (
            align_segment_bytes(fallback_chunk_bytes) if fallback_chunk_bytes > 0 else 0
        )
        if fb_step <= 0 or aligned_total <= fb_step:
            raise RuntimeError(
                f"Mooncake mount_segment failed at offset=0 size={aligned_total} "
                f"location={location}: rc={rc}"
            )
        logger.warning(
            "Single-segment Mooncake mount_segment failed (size=%d, location=%s, rc=%d); "
            "falling back to %d B chunked mount.",
            aligned_total,
            location,
            rc,
            fb_step,
        )
        step = max(MOONCAKE_SEGMENT_ALIGN_BYTES, fb_step)
    else:
        step = max(MOONCAKE_SEGMENT_ALIGN_BYTES, aligned_chunk)

    mounted: List[MountedVramSegment] = []
    offset = 0
    try:
        while offset < aligned_total:
            sz = min(step, aligned_total - offset)
            ptr = int(base_ptr) + offset
            rc, seg_ids = _call_native_mount(store, ptr, sz, norm_proto, location)
            if rc != 0:
                raise RuntimeError(
                    f"Mooncake mount_segment failed at offset={offset} size={sz} "
                    f"location={location}: rc={rc}"
                )
            mounted.append(MountedVramSegment(ptr=ptr, size=sz, segment_ids=seg_ids))
            offset += sz
    except BaseException:
        if mounted:
            unmount_cuda_segment_chunks(store, mounted)
        raise

    return mounted


def unmount_cuda_segment_chunks(
    store: Any,
    chunks: Sequence[MountedVramSegment],
) -> int:
    """Unmount previously mounted CUDA HBM segments in a single batch call."""
    chunk_list = list(chunks)
    if not chunk_list or store is None:
        return 0

    seg_ids: List[str] = []
    seen: set[str] = set()
    for seg in reversed(chunk_list):
        for sid in reversed(seg.segment_ids):
            if sid and sid not in seen:
                seen.add(sid)
                seg_ids.append(sid)

    if not seg_ids:
        return 0

    unmount_fn = getattr(store, "unmount_segment", None)
    if unmount_fn is None:
        logger.warning(
            "Mooncake store has no unmount_segment(); skipping unmount of %d segment(s).",
            len(seg_ids),
        )
        return -1

    try:
        rc = int(unmount_fn(seg_ids))
        if rc != 0:
            logger.warning(
                "Mooncake unmount_segment returned non-zero rc=%d for %d segment(s).",
                rc,
                len(seg_ids),
            )
        return rc
    except Exception:
        logger.warning(
            "Mooncake unmount_segment raised exception for %d segment(s).",
            len(seg_ids),
            exc_info=True,
        )
        return -1
