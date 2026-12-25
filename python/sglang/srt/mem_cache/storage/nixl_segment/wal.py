# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Crash-safe CRC32 binary WAL and atomic snapshot codec for `HiCacheNixlSegment`."""

from __future__ import annotations

import logging
import os
import struct
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .config import _crc32

logger = logging.getLogger(__name__)

# Binary WAL & snapshot format constants
# v1 (legacy, readable on upgrade): no CRC32 trailer
_SNAP_MAGIC_V1 = b"HNXS0001"
_WAL_MAGIC_V1 = b"HNXW0001"
# v2 (default): CRC32 checksum per WAL record & per snapshot file
_SNAP_MAGIC_V2 = b"HNXS0002"
_WAL_MAGIC_V2 = b"HNXW0002"
_SNAP_MAGIC = _SNAP_MAGIC_V2
_WAL_MAGIC = _WAL_MAGIC_V2

_WAL_OP_PUT = 1
_WAL_OP_WRAP = 2
_WAL_OP_MEMFD = 3

# PUT header: <BIIIH  (op=1, seg_id, offset, generation, n_parts) + n_parts*<I + <H key_len + key_bytes [+ <I crc32 in v2]
_WAL_PUT_HDR = struct.Struct("<BIIIH")
# WRAP record: <BII   (op=2, seg_id, new_generation) [+ <I crc32 in v2]
_WAL_WRAP_REC = struct.Struct("<BII")
# MEMFD record (shared DRAM tier): <BIII (op=3, seg_id, writer_pid, writer_fd) [+ <I crc32 in v2]
_WAL_MEMFD_REC = struct.Struct("<BIII")
# Snapshot header: <8sIII  (magic, cur_seg_idx_plus_1, num_segments, num_entries)
_SNAP_HDR = struct.Struct("<8sIII")
# Snapshot segment metadata: <III (seg_id, generation, write_offset)
_SNAP_SEG = struct.Struct("<III")
# Snapshot entry header: <IIIH (seg_id, offset, generation, n_parts) + n_parts*<I + <H key_len + key_bytes
_SNAP_ENT_HDR = struct.Struct("<IIIH")
_CRC_STRUCT = struct.Struct("<I")


def encode_wal_wrap(seg_id: int, new_gen: int, *, checksum: bool = True) -> bytes:
    rec = _WAL_WRAP_REC.pack(_WAL_OP_WRAP, seg_id, new_gen)
    if checksum:
        rec += _CRC_STRUCT.pack(_crc32(rec))
    return rec


def encode_wal_memfd(
    seg_id: int, writer_pid: int, writer_fd: int, *, checksum: bool = True
) -> bytes:
    rec = _WAL_MEMFD_REC.pack(_WAL_OP_MEMFD, seg_id, writer_pid, writer_fd)
    if checksum:
        rec += _CRC_STRUCT.pack(_crc32(rec))
    return rec


def encode_wal_puts(
    entries: Iterable[Tuple[str, int, int, int, Tuple[int, ...]]],
    *,
    checksum: bool = True,
) -> bytes:
    buf = bytearray()
    for k, sid, off, gen, psizes in entries:
        kb = k.encode("utf-8")
        n_parts = len(psizes)
        rec = (
            _WAL_PUT_HDR.pack(_WAL_OP_PUT, sid, off, gen, n_parts)
            + struct.pack(f"<{n_parts}IH", *psizes, len(kb))
            + kb
        )
        buf += rec
        if checksum:
            buf += _CRC_STRUCT.pack(_crc32(rec))
    return bytes(buf)


def parse_wal_magic(data: bytes) -> Optional[Tuple[int, bool]]:
    """Return `(header_len, has_crc)` if `data` starts with a valid WAL magic, else None."""
    if len(data) < len(_WAL_MAGIC_V2):
        return None
    magic = data[: len(_WAL_MAGIC_V2)]
    if magic == _WAL_MAGIC_V2:
        return len(magic), True
    if magic == _WAL_MAGIC_V1:
        return len(magic), False
    return None


def parse_wal_records(
    data: bytes,
    has_crc: bool,
    *,
    on_put: Callable[[str, int, int, int, Tuple[int, ...]], bool],
    on_wrap: Callable[[int, int], bool],
    on_memfd: Optional[Callable[[int, int, int], bool]] = None,
    ring_name: str = "",
    warn_on_crc_mismatch: bool = False,
) -> Tuple[int, int, bool]:
    """Parse binary WAL records from `data` starting at offset 0.

    Callbacks return True to advance past the record, or False to pause parsing
    before this record (e.g. when a follower waits for a segment file to appear).

    Returns `(bytes_consumed, records_applied, truncated_or_corrupt)`.
    """
    mv = memoryview(data)
    pos = 0
    n_data = len(data)
    n_rec = 0
    truncated = False

    while pos < n_data:
        rec_start = pos
        op = data[pos]
        if op == _WAL_OP_PUT:
            if pos + _WAL_PUT_HDR.size > n_data:
                truncated = True
                break
            _, sid, off, gen, n_parts = _WAL_PUT_HDR.unpack_from(data, pos)
            pbytes = 4 * n_parts
            hdr_end = pos + _WAL_PUT_HDR.size + pbytes + 2
            if hdr_end > n_data:
                truncated = True
                break
            psizes = struct.unpack_from(
                f"<{n_parts}I", data, pos + _WAL_PUT_HDR.size
            )
            (klen,) = struct.unpack_from(
                "<H", data, pos + _WAL_PUT_HDR.size + pbytes
            )
            payload_end = hdr_end + klen
            rec_end = payload_end + (_CRC_STRUCT.size if has_crc else 0)
            if rec_end > n_data:
                truncated = True
                break
            if has_crc:
                (expected_crc,) = _CRC_STRUCT.unpack_from(data, payload_end)
                if _crc32(mv[rec_start:payload_end]) != expected_crc:
                    if warn_on_crc_mismatch:
                        logger.warning(
                            "HiCacheNixlSegment[%s]: WAL PUT CRC32 mismatch at byte %d; truncating tail.",
                            ring_name,
                            rec_start,
                        )
                    truncated = True
                    break
            try:
                key = data[hdr_end:payload_end].decode("utf-8")
            except UnicodeDecodeError:
                truncated = True
                break
            if not on_put(key, sid, off, gen, psizes):
                break
            pos = rec_end
            n_rec += 1
        elif op == _WAL_OP_WRAP:
            payload_end = pos + _WAL_WRAP_REC.size
            rec_end = payload_end + (_CRC_STRUCT.size if has_crc else 0)
            if rec_end > n_data:
                truncated = True
                break
            if has_crc:
                (expected_crc,) = _CRC_STRUCT.unpack_from(data, payload_end)
                if _crc32(mv[rec_start:payload_end]) != expected_crc:
                    if warn_on_crc_mismatch:
                        logger.warning(
                            "HiCacheNixlSegment[%s]: WAL WRAP CRC32 mismatch at byte %d; truncating tail.",
                            ring_name,
                            rec_start,
                        )
                    truncated = True
                    break
            _, sid, new_gen = _WAL_WRAP_REC.unpack_from(data, pos)
            if not on_wrap(sid, new_gen):
                break
            pos = rec_end
            n_rec += 1
        elif op == _WAL_OP_MEMFD and on_memfd is not None:
            payload_end = pos + _WAL_MEMFD_REC.size
            rec_end = payload_end + (_CRC_STRUCT.size if has_crc else 0)
            if rec_end > n_data:
                truncated = True
                break
            if has_crc:
                (expected_crc,) = _CRC_STRUCT.unpack_from(data, payload_end)
                if _crc32(mv[rec_start:payload_end]) != expected_crc:
                    truncated = True
                    break
            _, sid, wpid, wfd = _WAL_MEMFD_REC.unpack_from(data, pos)
            if not on_memfd(sid, wpid, wfd):
                break
            pos = rec_end
            n_rec += 1
        else:
            truncated = True
            break

    return pos, n_rec, truncated


def build_snapshot_bytes(
    cur_seg_idx: int,
    seg_meta: List[Tuple[int, int, int]],
    index_items: Iterable[Tuple[str, Tuple[int, int, int, Tuple[int, ...]]]],
    num_entries: int,
    *,
    checksum: bool = True,
) -> bytearray:
    """Serialize a v1/v2 ring snapshot into a contiguous bytearray."""
    magic = _SNAP_MAGIC_V2 if checksum else _SNAP_MAGIC_V1
    buf = bytearray()
    buf += _SNAP_HDR.pack(
        magic,
        max(0, cur_seg_idx + 1),
        len(seg_meta),
        num_entries,
    )
    for seg_id, gen, write_offset in seg_meta:
        buf += _SNAP_SEG.pack(seg_id, gen, write_offset)
    for k, (sid, off, gen, psizes) in index_items:
        kb = k.encode("utf-8")
        n_parts = len(psizes)
        buf += _SNAP_ENT_HDR.pack(sid, off, gen, n_parts)
        buf += struct.pack(f"<{n_parts}IH", *psizes, len(kb))
        buf += kb
    if checksum:
        buf += _CRC_STRUCT.pack(_crc32(buf))
    return buf


def parse_snapshot_file(
    snap_path: str,
    *,
    ring_name: str = "",
) -> Optional[
    Tuple[int, List[Tuple[int, int, int]], Dict[str, Tuple[int, int, int, Tuple[int, ...]]]]
]:
    """Read and validate a v1/v2 snapshot file.

    Returns `(cur_seg_idx, seg_meta_list, raw_index_entries)` or None if missing/invalid.
    """
    if not os.path.exists(snap_path):
        return None
    try:
        with open(snap_path, "rb") as f:
            data = f.read()
    except OSError as e:
        logger.warning("HiCacheNixlSegment[%s]: failed reading snap: %s", ring_name, e)
        return None

    if len(data) < _SNAP_HDR.size:
        return None
    magic, cur_plus_1, n_segs, n_ents = _SNAP_HDR.unpack_from(data, 0)
    if magic == _SNAP_MAGIC_V2:
        if len(data) < _SNAP_HDR.size + _CRC_STRUCT.size:
            logger.warning(
                "HiCacheNixlSegment[%s]: truncated v2 snapshot; ignoring.", ring_name
            )
            return None
        body_end = len(data) - _CRC_STRUCT.size
        (expected_crc,) = _CRC_STRUCT.unpack_from(data, body_end)
        actual_crc = _crc32(memoryview(data)[:body_end])
        if actual_crc != expected_crc:
            logger.warning(
                "HiCacheNixlSegment[%s]: snapshot CRC32 mismatch (0x%08x != 0x%08x); ignoring.",
                ring_name,
                actual_crc,
                expected_crc,
            )
            return None
    elif magic == _SNAP_MAGIC_V1:
        body_end = len(data)
    else:
        return None

    pos = _SNAP_HDR.size
    seg_meta: List[Tuple[int, int, int]] = []
    for _ in range(n_segs):
        if pos + _SNAP_SEG.size > body_end:
            return None
        seg_meta.append(_SNAP_SEG.unpack_from(data, pos))
        pos += _SNAP_SEG.size

    cur_seg_idx = cur_plus_1 - 1
    entries: Dict[str, Tuple[int, int, int, Tuple[int, ...]]] = {}
    for _ in range(n_ents):
        if pos + _SNAP_ENT_HDR.size > body_end:
            break
        sid, off, gen, n_parts = _SNAP_ENT_HDR.unpack_from(data, pos)
        pos += _SNAP_ENT_HDR.size
        pbytes = 4 * n_parts
        if pos + pbytes + 2 > body_end:
            break
        psizes = struct.unpack_from(f"<{n_parts}I", data, pos)
        pos += pbytes
        (klen,) = struct.unpack_from("<H", data, pos)
        pos += 2
        if pos + klen > body_end:
            break
        try:
            key = data[pos : pos + klen].decode("utf-8")
        except UnicodeDecodeError:
            break
        pos += klen
        entries[key] = (sid, off, gen, psizes)

    return cur_seg_idx, seg_meta, entries
