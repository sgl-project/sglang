"""Wire formats of returned indexer top-k selections (``meta_info["indexer_topk"]``).

``--indexer-topk-encoding base64_int32`` (default): base64 of contiguous ``int32`` rows
``[num_rows, num_layers, top_k]``.

``--indexer-topk-encoding zstd``: base64 of a 16-byte ``SGIT`` v1 outer header followed
by ``ceil(num_rows / 64)`` self-contained compressed chunks. Each chunk carries an
8-byte ``(rows_in_chunk, reserved, frame_bytes)`` header and one Zstd frame encoding:
  1. Keyframe row ``t = 0`` per layer as strict ascending gap-deltas (byte-shuffled u32).
  2. Rows ``1 <= t < c`` per layer as a ``ceil(top_k / 8)``-byte retention bitmap over
     ``t - 1`` plus byte-shuffled strict ascending gap-deltas of newly added entries.

Because every 64-row chunk is self-contained, downstream trajectory stores can append
turns without re-encoding and slice arbitrary context-parallel token spans via byte-range
reads.
"""

from __future__ import annotations

import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Union

import numpy as np
import pybase64
import zstandard

if TYPE_CHECKING:
    import torch

BASE64_INT32 = "base64_int32"
ZSTD = "zstd"

CHUNK_ROWS = 64
_LEVEL = 1
_ENCODE_THREADS = 8

_MAGIC = b"SGIT"
_VERSION = 1
_HEADER = struct.Struct("<4sBBHHHI")
_CHUNK_HEADER = struct.Struct("<HHI")

_MAX_INDEX_ID = (1 << 30) - 1
_SENTINEL_PREV = np.int64(0x7FFFFFFD)
_SENTINEL_CURR = np.int64(0x7FFFFFFE)

RowInput = Union[np.ndarray, "torch.Tensor"]

# Words of an Elias-Fano row, which unpacks to 512 top-k entries.
_EF_WORDS = 176
_ef_unpack = None
_ef_unpack_lock = threading.Lock()


def load_ef_unpack():
    """The host unpack of Elias-Fano rows, built on first use: the scheduler
    that sends such rows builds it before it serves."""
    global _ef_unpack
    with _ef_unpack_lock:
        if _ef_unpack is None:
            from sglang.kernels.jit.utils import load_jit

            # Without the device kernels: the processes that unpack run none.
            _ef_unpack = load_jit(
                "indexer_ef_host",
                cpp_files=["deepseek_v4/indexer_ef.h"],
                cpp_wrappers=[("unpack", "indexer_ef::unpack")],
            ).unpack
    return _ef_unpack


def unpack_indexer_rows(rows: np.ndarray) -> np.ndarray:
    """Rows as the scheduler sends them, as their top-k: it sends a row it keeps
    Elias-Fano packed as the row's ``uint32`` words, and any other row as it is."""
    if rows.dtype != np.uint32:
        return rows
    if rows.shape[-1] != _EF_WORDS:
        raise ValueError(
            f"packed indexer top-k rows must be {_EF_WORDS} words wide, got {rows.shape}"
        )
    topk = np.empty((*rows.shape[:-1], 512), dtype=np.int32)
    if rows.size:
        import torch

        words = np.ascontiguousarray(rows).view(np.int32)
        load_ef_unpack()(
            torch.from_numpy(words.reshape(-1, _EF_WORDS)),
            torch.from_numpy(topk.reshape(-1, 512)),
        )
    return topk


def _to_int32_array(rows: RowInput) -> np.ndarray:
    if not isinstance(rows, np.ndarray) and hasattr(rows, "detach"):
        arr = rows.detach().cpu().numpy()
    else:
        arr = np.asarray(rows)
    if arr.ndim != 3:
        raise ValueError(
            f"indexer top-k rows must be 3D [num_rows, num_layers, top_k], got {arr.shape}"
        )
    arr = unpack_indexer_rows(arr)
    if arr.dtype != np.int32:
        arr = arr.astype(np.int32, copy=False)
    return np.ascontiguousarray(arr)


def canonicalize_indexer_rows(rows: RowInput) -> np.ndarray:
    """Return ``int32 [N, L, K]`` with valid ``>= 0`` IDs strictly ascending and ``-1`` trailing.

    Raises ``ValueError`` if any entry is ``< -1``, ``>= 2**30``, or if a row repeats a valid ID.
    """
    arr = _to_int32_array(rows)
    if arr.size == 0:
        return arr
    lo, hi = int(arr.min()), int(arr.max())
    if lo < -1 or hi > _MAX_INDEX_ID:
        raise ValueError(
            f"indexer top-k entries {lo}..{hi} outside [-1, {_MAX_INDEX_ID}]"
        )
    u = arr.view(np.uint32)
    if arr.shape[2] > 1:
        ordered = bool(np.all((u[..., 1:] > u[..., :-1]) | (arr[..., 1:] == -1)))
    else:
        ordered = True
    if not ordered:
        arr = np.sort(u, axis=-1).view(np.int32)
    if arr.shape[2] > 1:
        dup = (arr[..., 1:] >= 0) & (arr[..., 1:] == arr[..., :-1])
        if bool(np.any(dup)):
            raise ValueError("indexer top-k row contains duplicate valid indices")
    return arr


def _byte_shuffle_u32(values: np.ndarray) -> bytes:
    if values.size == 0:
        return b""
    return (
        np.ascontiguousarray(values, dtype="<u4")
        .view(np.uint8)
        .reshape(-1, 4)
        .T.tobytes()
    )


def _byte_unshuffle_u32(buf: memoryview, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint32)
    raw = np.frombuffer(buf, dtype=np.uint8, count=count * 4)
    return np.ascontiguousarray(raw.reshape(4, count).T).view("<u4")


def _encode_grouped_strict_deltas(values: np.ndarray, row_ids: np.ndarray) -> bytes:
    if values.size == 0:
        return b""
    first = np.empty(values.shape[0], dtype=bool)
    first[0] = True
    if values.shape[0] > 1:
        first[1:] = row_ids[1:] != row_ids[:-1]
    prev = np.empty_like(values)
    prev[0] = 0
    if values.shape[0] > 1:
        prev[1:] = values[:-1]
    deltas = np.where(first, values, values - prev - 1).astype(np.uint32)
    return _byte_shuffle_u32(deltas)


def _decode_grouped_strict_deltas(deltas: np.ndarray, counts: np.ndarray) -> np.ndarray:
    total = int(deltas.size)
    if total == 0:
        return np.empty(0, dtype=np.int32)
    nonzero_counts = counts[counts > 0].astype(np.int64)
    starts = np.zeros(nonzero_counts.shape[0], dtype=np.int64)
    if nonzero_counts.shape[0] > 1:
        np.cumsum(nonzero_counts[:-1], out=starts[1:])
    group_of = np.repeat(
        np.arange(nonzero_counts.shape[0], dtype=np.int64), nonzero_counts
    )
    local_idx = np.arange(total, dtype=np.int64) - starts[group_of]
    csum = np.cumsum(deltas.astype(np.int64))
    prefix_before = np.zeros(nonzero_counts.shape[0], dtype=np.int64)
    if nonzero_counts.shape[0] > 1:
        prefix_before[1:] = csum[starts[1:] - 1]
    vals = (csum - prefix_before[group_of]) + local_idx
    if int(vals.max()) > _MAX_INDEX_ID:
        raise ValueError("decoded indexer top-k entry overflows valid range")
    return vals.astype(np.int32)


def encode_indexer_chunk(
    chunk: np.ndarray,
    compressor: Optional[zstandard.ZstdCompressor] = None,
    *,
    _canonical: bool = False,
) -> bytes:
    """Encode ``[c, L, K]`` (``1 <= c <= 64``) into ``8B chunk_header + zstd_frame``."""
    arr = chunk if _canonical else canonicalize_indexer_rows(chunk)
    c, num_layers, top_k = arr.shape
    if not 1 <= c <= CHUNK_ROWS:
        raise ValueError(f"chunk row count must be in 1..{CHUNK_ROWS}, got {c}")
    if num_layers <= 0 or top_k <= 0:
        raise ValueError(f"invalid indexer shape ({c}, {num_layers}, {top_k})")

    comp = zstandard.ZstdCompressor(level=_LEVEL) if compressor is None else compressor
    layer_major = np.ascontiguousarray(np.swapaxes(arr, 0, 1))  # [L, c, K]

    # 1. Keyframe t = 0 across all L layers.
    kf = layer_major[:, 0, :]
    kf_valid = kf >= 0
    kf_counts = kf_valid.sum(axis=-1, dtype=np.uint16)
    kf_rows = np.broadcast_to(np.arange(num_layers, dtype=np.int32)[:, None], kf.shape)[
        kf_valid
    ]
    kf_deltas_bytes = _encode_grouped_strict_deltas(kf[kf_valid], kf_rows)
    parts = [kf_counts.astype("<u2", copy=False).tobytes(), kf_deltas_bytes]

    # 2. L1-resident per-row tagged merge over [prev, curr] (2*K uint32s per row, zero searchsorted).
    if c > 1:
        m = num_layers * (c - 1)
        prev = layer_major[:, :-1, :].reshape(m, top_k)
        curr = layer_major[:, 1:, :].reshape(m, top_k)

        row_base = np.arange(m, dtype=np.int64)[:, None] << 32
        prev_key = (
            row_base | np.where(prev >= 0, prev.astype(np.int64), _SENTINEL_PREV)
        ).ravel()
        curr_key = (
            row_base | np.where(curr >= 0, curr.astype(np.int64), _SENTINEL_CURR)
        ).ravel()

        pos_in_curr = np.searchsorted(curr_key, prev_key).clip(0, curr_key.size - 1)
        matched = curr_key[pos_in_curr] == prev_key
        retained_mask = matched.reshape(m, top_k)
        packed_bitmaps = np.packbits(retained_mask, axis=-1, bitorder="little")

        in_prev = np.zeros(curr_key.size, dtype=bool)
        in_prev[pos_in_curr[matched]] = True
        added_mask = (curr >= 0) & (~in_prev.reshape(m, top_k))
        added_counts = added_mask.sum(axis=-1, dtype=np.uint16)
        added_rows = np.broadcast_to(np.arange(m, dtype=np.int32)[:, None], curr.shape)[
            added_mask
        ]
        added_deltas_bytes = _encode_grouped_strict_deltas(curr[added_mask], added_rows)

        parts.append(packed_bitmaps.tobytes())
        parts.append(added_counts.astype("<u2", copy=False).tobytes())
        parts.append(added_deltas_bytes)

    frame = comp.compress(b"".join(parts))
    return _CHUNK_HEADER.pack(c, 0, len(frame)) + frame


def _max_uncompressed_chunk_bytes(
    rows_in_chunk: int, num_layers: int, top_k: int
) -> int:
    bitmap_bytes = (top_k + 7) // 8
    kf_max = num_layers * (2 + 4 * top_k)
    delta_max = num_layers * max(rows_in_chunk - 1, 0) * (bitmap_bytes + 2 + 4 * top_k)
    return kf_max + delta_max


def decode_indexer_chunk_frame(
    frame: Union[bytes, bytearray, memoryview],
    rows_in_chunk: int,
    num_layers: int,
    top_k: int,
    decompressor: Optional[zstandard.ZstdDecompressor] = None,
) -> np.ndarray:
    """Decode one Zstd chunk frame into ``int32 [rows_in_chunk, num_layers, top_k]``."""
    if not 1 <= rows_in_chunk <= CHUNK_ROWS:
        raise ValueError(f"invalid rows_in_chunk={rows_in_chunk}")
    if num_layers <= 0 or top_k <= 0:
        raise ValueError(
            f"invalid indexer shape ({rows_in_chunk}, {num_layers}, {top_k})"
        )

    decomp = zstandard.ZstdDecompressor() if decompressor is None else decompressor
    max_out = _max_uncompressed_chunk_bytes(rows_in_chunk, num_layers, top_k)
    try:
        raw = decomp.decompress(frame, max_output_size=max_out, allow_extra_data=False)
    except zstandard.ZstdError as exc:
        raise ValueError(f"corrupt indexer top-k zstd chunk: {exc}") from exc

    view = memoryview(raw)
    offset = 0

    def take(nbytes: int) -> memoryview:
        nonlocal offset
        if offset + nbytes > len(view):
            raise ValueError("truncated indexer top-k uncompressed chunk")
        out = view[offset : offset + nbytes]
        offset += nbytes
        return out

    layer_major = np.full((num_layers, rows_in_chunk, top_k), -1, dtype=np.int32)

    kf_counts = np.frombuffer(take(2 * num_layers), dtype="<u2")
    if int(kf_counts.max()) > top_k:
        raise ValueError("keyframe valid count exceeds top_k")
    n_kf = int(kf_counts.sum())
    kf_deltas = _byte_unshuffle_u32(take(4 * n_kf), n_kf)
    kf_vals = _decode_grouped_strict_deltas(kf_deltas, kf_counts)
    pos = 0
    for l_idx in range(num_layers):
        cnt = int(kf_counts[l_idx])
        if cnt:
            layer_major[l_idx, 0, :cnt] = kf_vals[pos : pos + cnt]
            pos += cnt

    if rows_in_chunk > 1:
        steps = rows_in_chunk - 1
        m = num_layers * steps
        bitmap_bytes = (top_k + 7) // 8
        packed_bitmaps = np.frombuffer(take(m * bitmap_bytes), dtype=np.uint8).reshape(
            m, bitmap_bytes
        )
        retained_flat = np.unpackbits(
            packed_bitmaps, axis=-1, count=top_k, bitorder="little"
        ).astype(bool)

        added_counts = np.frombuffer(take(2 * m), dtype="<u2")
        if offset + 4 * int(added_counts.sum()) != len(view):
            raise ValueError("mismatched trailing bytes in indexer top-k chunk")
        n_add = int(added_counts.sum())
        added_deltas = _byte_unshuffle_u32(take(4 * n_add), n_add)
        added_vals = _decode_grouped_strict_deltas(added_deltas, added_counts)

        n_ret_flat = retained_flat.sum(axis=-1, dtype=np.int32)
        if bool(np.any(n_ret_flat + added_counts.astype(np.int32) > top_k)):
            raise ValueError("retained + added entries exceed top_k")

        # Scatter all added_vals into the first n_new False slots of ~retained_flat in ONE pass!
        not_retained = ~retained_flat
        added_scatter = np.full((m, top_k), -1, dtype=np.int32)
        if n_add > 0:
            false_rank = np.cumsum(not_retained, axis=-1, dtype=np.int32) - 1
            take_added = not_retained & (
                false_rank < added_counts.astype(np.int32)[:, None]
            )
            added_scatter[take_added] = added_vals

        retained_3d = retained_flat.reshape(num_layers, steps, top_k)
        added_3d = added_scatter.reshape(num_layers, steps, top_k)

        for dt in range(steps):
            prev = layer_major[:, dt, :]
            ret_mask = retained_3d[:, dt, :]
            if bool(np.any(ret_mask & (prev < 0))):
                raise ValueError("retention bitmap selects a padded -1 slot")
            work = np.where(ret_mask, prev, added_3d[:, dt, :])
            layer_major[:, dt + 1, :] = np.sort(work.view(np.uint32), axis=-1).view(
                np.int32
            )
    elif offset != len(view):
        raise ValueError(f"trailing {len(view) - offset} bytes in indexer top-k chunk")

    return np.ascontiguousarray(np.swapaxes(layer_major, 0, 1))


class IndexerTopkEncoder:
    """Encodes per-request ``[num_rows, num_layers, top_k]`` indexer top-k arrays."""

    def __init__(self, encoding: str = BASE64_INT32):
        if encoding not in (BASE64_INT32, ZSTD):
            raise ValueError(f"unsupported indexer top-k encoding {encoding!r}")
        self._zstd = encoding == ZSTD
        # A request's chunks are self-contained, and numpy and zstd release the GIL
        # while encoding one, so they encode in parallel. The pool starts its
        # threads on first use.
        self._pool = ThreadPoolExecutor(
            _ENCODE_THREADS, thread_name_prefix="indexer-topk-encode"
        )
        self._thread_state = threading.local()

    def _encode_chunk(self, chunk: np.ndarray) -> bytes:
        # A ZstdCompressor must not compress on two threads at once.
        compressor = getattr(self._thread_state, "compressor", None)
        if compressor is None:
            compressor = zstandard.ZstdCompressor(level=_LEVEL)
            self._thread_state.compressor = compressor
        return encode_indexer_chunk(chunk, compressor, _canonical=True)

    def encode_bytes(self, rows: RowInput) -> bytes:
        arr = _to_int32_array(rows)
        if not self._zstd:
            return arr.tobytes()
        arr = canonicalize_indexer_rows(arr)
        num_rows, num_layers, top_k = arr.shape
        header = _HEADER.pack(
            _MAGIC, _VERSION, 0, num_layers, top_k, CHUNK_ROWS, num_rows
        )
        if num_rows == 0:
            return header
        chunks = [
            arr[start : start + CHUNK_ROWS] for start in range(0, num_rows, CHUNK_ROWS)
        ]
        if len(chunks) == 1:
            return header + self._encode_chunk(chunks[0])
        # ``map`` yields in chunk order, so the bytes match a serial encode.
        return header + b"".join(self._pool.map(self._encode_chunk, chunks))

    def encode(self, rows: RowInput) -> str:
        return pybase64.b64encode_as_string(self.encode_bytes(rows))

    def encode_per_request(
        self, rows_list: Optional[Sequence[Optional[RowInput]]]
    ) -> Optional[List[Optional[str]]]:
        if rows_list is None:
            return None
        return [self.encode(rows) if rows is not None else None for rows in rows_list]


def is_zstd_indexer_topk(payload: str) -> bool:
    """Whether ``payload`` is a base64-encoded ``SGIT`` compressed stream."""
    if len(payload) < 8:
        return False
    return pybase64.b64decode(payload[:8])[:4] == _MAGIC


def unpack_sgit_chunks(
    data: Union[bytes, bytearray, memoryview],
) -> Tuple[int, int, int, List[Tuple[int, memoryview]]]:
    """Validate an ``SGIT`` byte stream and return ``(num_rows, num_layers, top_k, [(rows, frame), ...])``."""
    view = memoryview(data)
    if len(view) < _HEADER.size:
        raise ValueError(
            f"indexer top-k payload of {len(view)} bytes is shorter than header"
        )
    magic, version, flags, num_layers, top_k, chunk_rows, num_rows = (
        _HEADER.unpack_from(view)
    )
    if magic != _MAGIC or version != _VERSION or flags != 0:
        raise ValueError(
            f"not a v{_VERSION} SGIT indexer top-k payload (magic={magic!r}, version={version}, flags={flags})"
        )
    if chunk_rows != CHUNK_ROWS or num_layers <= 0 or top_k <= 0:
        raise ValueError(
            f"invalid SGIT header layout: num_layers={num_layers}, top_k={top_k}, chunk_rows={chunk_rows}"
        )
    offset = _HEADER.size
    chunks: List[Tuple[int, memoryview]] = []
    counted_rows = 0
    while offset < len(view):
        if offset + _CHUNK_HEADER.size > len(view):
            raise ValueError("truncated SGIT chunk header")
        rows_in_chunk, reserved, frame_bytes = _CHUNK_HEADER.unpack_from(view, offset)
        offset += _CHUNK_HEADER.size
        if reserved != 0 or not 1 <= rows_in_chunk <= chunk_rows or frame_bytes == 0:
            raise ValueError(
                f"invalid SGIT chunk header: rows={rows_in_chunk}, reserved={reserved}, bytes={frame_bytes}"
            )
        if offset + frame_bytes > len(view):
            raise ValueError("truncated SGIT chunk frame")
        chunks.append((rows_in_chunk, view[offset : offset + frame_bytes]))
        offset += frame_bytes
        counted_rows += rows_in_chunk
    if counted_rows != num_rows:
        raise ValueError(
            f"SGIT chunk rows sum to {counted_rows}, header promises {num_rows}"
        )
    return num_rows, num_layers, top_k, chunks


def decode_indexer_topk_bytes(data: Union[bytes, bytearray, memoryview]) -> np.ndarray:
    """Decode raw ``SGIT`` bytes into ``int32 [num_rows, num_layers, top_k]``."""
    num_rows, num_layers, top_k, chunks = unpack_sgit_chunks(data)
    if num_rows == 0:
        return np.empty((0, num_layers, top_k), dtype=np.int32)
    decompressor = zstandard.ZstdDecompressor()
    decoded = [
        decode_indexer_chunk_frame(
            frame, rows_in_chunk, num_layers, top_k, decompressor
        )
        for rows_in_chunk, frame in chunks
    ]
    return np.concatenate(decoded, axis=0)


def decode_indexer_topk(payload: str) -> np.ndarray:
    """Decode base64 ``SGIT`` payload into writable ``int32 [num_rows, num_layers, top_k]``."""
    data = pybase64.b64decode_as_bytearray(payload, validate=True)
    return decode_indexer_topk_bytes(data)
