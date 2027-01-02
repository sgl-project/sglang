# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Pre-allocated O_DIRECT NVMe segment ring with O(1) index, refcounting,
FIFO wraparound, and crash-safe WAL/snapshot persistence."""

from __future__ import annotations

import errno
import json
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import msgspec

from .config import DEFAULT_ALIGN_BYTES, _align_up, _sanitize_ring_name
from .wal import (
    _WAL_MAGIC_V1,
    _WAL_MAGIC_V2,
    build_snapshot_bytes,
    encode_wal_header,
    encode_wal_puts,
    encode_wal_wrap,
    parse_snapshot_file,
    parse_wal_header,
    parse_wal_records,
)

logger = logging.getLogger(__name__)

_O_DIRECT = os.O_DIRECT if sys.platform.startswith("linux") else 0


class _RingCapacityShrunkError(RuntimeError):
    """Raised when ENOSPC caps max_segments mid-batch and the batch must re-chunk."""


class _Segment(msgspec.Struct):
    seg_id: int
    path: str
    fd: int
    size: int
    generation: int = 1
    write_offset: int = 0
    read_reg: Any = None
    write_reg: Any = None
    readers: int = 0
    writers: int = 0
    keys: List[str] = msgspec.field(default_factory=list)


class _SegmentRing:
    """Zero-hole, FIFO-wrapped, crash-recoverable ring of pre-registered O_DIRECT
    segment files striped across one or more directories."""

    def __init__(
        self,
        ring_name: str,
        rank_dirs: List[str] | Tuple[str, ...],
        segment_bytes: int,
        max_bytes: int,
        page_bytes: int,
        use_direct_io: bool,
        persist_index: bool,
        clear_on_close: bool,
        read_agent: Any,
        write_agent: Any,
        read_reg_lock: threading.Lock,
        write_reg_lock: threading.Lock,
        *,
        align_bytes: int = DEFAULT_ALIGN_BYTES,
        min_segments: int = 2,
        allow_direct_io_fallback: bool = True,
        wal_buffer_bytes: int = 256 * 1024,
        wal_compact_bytes: int = 64 * 1024 * 1024,
        wal_compact_wraps: int = 64,
        wal_checksum: bool = True,
        wal_fsync: bool = False,
        wait_timeout_s: float = 0.005,
        extra_meta: Optional[Dict[str, Any]] = None,
        publish_wal: bool = False,
        read_only: bool = False,
    ):
        self.ring_name = _sanitize_ring_name(ring_name)
        self.rank_dirs = list(rank_dirs)
        self.meta_dir = self.rank_dirs[0]
        self.align_bytes = align_bytes
        self.segment_bytes = _align_up(segment_bytes, self.align_bytes)
        self.min_segments = max(2, min_segments)
        self.max_segments = max(self.min_segments, max_bytes // self.segment_bytes)
        self.page_bytes = int(page_bytes)
        self.use_direct_io = use_direct_io
        self.allow_direct_io_fallback = allow_direct_io_fallback
        self.persist_index = persist_index
        self.publish_wal = bool(publish_wal)
        self.read_only = bool(read_only)
        self._wal_enabled = (not self.read_only) and (
            self.persist_index or self.publish_wal
        )
        self.clear_on_close = clear_on_close and (not self.read_only)
        self.read_agent = read_agent
        self.write_agent = write_agent
        self._read_reg_lock = read_reg_lock
        self._write_reg_lock = write_reg_lock

        self.wal_buffer_bytes = wal_buffer_bytes
        self.wal_compact_bytes = wal_compact_bytes
        self.wal_compact_wraps = wal_compact_wraps
        self.wal_checksum = wal_checksum
        self.wal_fsync = wal_fsync
        self.wait_timeout_s = wait_timeout_s
        self._extra_meta = dict(extra_meta or {})

        if not self.read_only:
            for d in self.rank_dirs:
                os.makedirs(d, exist_ok=True)

        # Lock order: _reserve_lock -> _lock (never inverted). Serializing slot
        # reservations prevents AB-BA deadlocks across concurrent multi-segment
        # writers while NVMe I/O and read pinning run fully concurrently.
        self._reserve_lock = threading.Lock()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._closed: bool = False
        self._segments: List[_Segment] = []
        self._cur_seg_idx: int = -1
        # key -> (seg_id, byte_offset, generation, part_sizes_tuple)
        self._index: Dict[str, Tuple[int, int, int, Tuple[int, ...]]] = {}
        self._inflight_keys: set[str] = set()

        self._meta_path = os.path.join(self.meta_dir, f"{self.ring_name}_meta.json")
        self._snap_path = os.path.join(self.meta_dir, f"{self.ring_name}_index.snap")
        self._wal_path = os.path.join(self.meta_dir, f"{self.ring_name}_index.wal")
        self._wal_fh: Optional[Any] = None
        self._wal_bytes: int = 0
        self._wraps_since_compact: int = 0
        self._compaction_epoch: int = 0
        self.wal_compactions: int = 0
        self._enospc_capped: bool = False
        # Read-only follower WAL state: holding _wal_fd open prevents kernel
        # inode reuse across unlink/recreate and avoids stat-then-open TOCTOU.
        self._wal_fd: Optional[int] = None
        self._wal_dev: Optional[int] = None
        self._wal_ino: Optional[int] = None
        self._wal_read_pos: int = 0
        self._wal_has_crc: bool = True
        self._retired_segments: List[_Segment] = []

        if self.read_only:
            with self._lock:
                self._sync_from_wal_locked()
        elif self.persist_index:
            self._recover_or_init()
        elif self.publish_wal:
            self._reset_persisted_state()

    def _seg_path(self, seg_id: int) -> str:
        target_dir = self.rank_dirs[seg_id % len(self.rank_dirs)]
        return os.path.join(target_dir, f"{self.ring_name}_seg_{seg_id:05d}.bin")

    def _open_fd(self, path: str) -> int:
        flags = os.O_RDONLY if self.read_only else (os.O_CREAT | os.O_RDWR)
        if self.use_direct_io and _O_DIRECT:
            try:
                return os.open(path, flags | _O_DIRECT, 0o644)
            except OSError as e:
                if self.allow_direct_io_fallback and e.errno in (
                    errno.EINVAL,
                    errno.EOPNOTSUPP,
                    errno.EPERM,
                ):
                    logger.warning(
                        "HiCacheNixlSegment[%s]: O_DIRECT unsupported on %s (%s); "
                        "falling back to buffered I/O.",
                        self.ring_name,
                        path,
                        e,
                    )
                    self.use_direct_io = False
                else:
                    raise
        return os.open(path, flags, 0o644)

    def _open_and_register_segment(
        self, seg_id: int, path: str, allocate: bool
    ) -> _Segment:
        fd = self._open_fd(path)
        r_reg = None
        w_reg = None
        try:
            if allocate and not self.read_only:
                if os.fstat(fd).st_size > self.segment_bytes:
                    os.ftruncate(fd, self.segment_bytes)
                try:
                    os.posix_fallocate(fd, 0, self.segment_bytes)
                except AttributeError:
                    os.ftruncate(fd, self.segment_bytes)
                except OSError as e:
                    if e.errno in (errno.EOPNOTSUPP, errno.ENOSYS):
                        os.ftruncate(fd, self.segment_bytes)
                    else:
                        raise

            with self._read_reg_lock:
                r_reg = self.read_agent.register_memory(
                    [(0, self.segment_bytes, fd, "")], "FILE"
                )
            if not self.read_only:
                with self._write_reg_lock:
                    w_reg = self.write_agent.register_memory(
                        [(0, self.segment_bytes, fd, "")], "FILE"
                    )
        except Exception:
            if r_reg is not None:
                try:
                    with self._read_reg_lock:
                        self.read_agent.deregister_memory(r_reg)
                except Exception:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
            if allocate and not self.read_only:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            raise

        return _Segment(
            seg_id=seg_id,
            path=path,
            fd=fd,
            size=self.segment_bytes,
            generation=1,
            write_offset=0,
            read_reg=r_reg,
            write_reg=w_reg,
        )

    def _create_segment_locked(self) -> _Segment:
        seg_id = len(self._segments)
        path = self._seg_path(seg_id)
        seg = self._open_and_register_segment(seg_id, path, allocate=True)
        self._segments.append(seg)
        return seg

    # ------------------------------------------------------------------
    # Dynamic capacity rebalancing (for model-agnostic pool ratios)
    # ------------------------------------------------------------------
    def set_max_bytes(self, max_bytes: int) -> None:
        with self._lock:
            if self._enospc_capped:
                return
            new_max = max(self.min_segments, max_bytes // self.segment_bytes)
            # Never shrink below already-open segments so existing entries stay valid.
            self.max_segments = max(new_max, len(self._segments))

    # ------------------------------------------------------------------
    # Crash-safe persistence: metadata guard + atomic snapshot + CRC32 WAL
    # ------------------------------------------------------------------
    def _expected_meta(self) -> dict:
        meta = {
            "version": 2,
            "ring_name": self.ring_name,
            "segment_bytes": self.segment_bytes,
            "page_bytes": self.page_bytes,
            "align_bytes": self.align_bytes,
            "rank_dirs": self.rank_dirs,
        }
        meta.update(self._extra_meta)
        return meta

    def _fsync_file(self, fh: Any, *, force: bool = False) -> None:
        if not force and not self.wal_fsync:
            return
        os.fsync(fh.fileno())

    def _fsync_dir(self, dir_path: str) -> None:
        try:
            dfd = os.open(dir_path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dfd)
        except OSError as e:
            logger.warning(
                "HiCacheNixlSegment[%s]: dir fsync failed: %s", self.ring_name, e
            )
        finally:
            try:
                os.close(dfd)
            except OSError:
                pass

    def _write_meta(self) -> None:
        tmp = self._meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._expected_meta(), f, indent=2, sort_keys=True)
            f.flush()
            self._fsync_file(f, force=True)
        os.replace(tmp, self._meta_path)
        self._fsync_dir(self.meta_dir)

    def _open_wal_append(self, truncate: bool = False) -> None:
        if self._wal_fh is not None:
            try:
                self._wal_fh.close()
            except OSError:
                pass
            self._wal_fh = None

        hdr = encode_wal_header(self._compaction_epoch, checksum=self.wal_checksum)
        if truncate or not os.path.exists(self._wal_path):
            # Atomic replace on truncate so read-only followers never see a 0-byte WAL
            # and always detect inode rotation cleanly.
            tmp = self._wal_path + ".new"
            with open(tmp, "wb") as tf:
                tf.write(hdr)
                tf.flush()
                self._fsync_file(tf, force=True)
            os.replace(tmp, self._wal_path)
            self._fsync_dir(self.meta_dir)
            fh = open(self._wal_path, "ab", buffering=0)
            self._wal_fh = fh
            self._wal_bytes = len(hdr)
            self._wraps_since_compact = 0
        else:
            fh = open(self._wal_path, "ab", buffering=0)
            self._wal_fh = fh
            try:
                self._wal_bytes = os.path.getsize(self._wal_path)
            except OSError:
                self._wal_bytes = 0

    def _compact_wal_locked(self, *, count_compaction: bool = False) -> bool:
        if not self._wal_enabled:
            return False
        next_epoch = self._compaction_epoch + 1
        if not self._write_snapshot_locked(next_epoch):
            return False
        self._compaction_epoch = next_epoch
        try:
            self._open_wal_append(truncate=True)
        except OSError as e:
            logger.warning(
                "HiCacheNixlSegment[%s]: WAL rotate after snapshot failed: %s",
                self.ring_name,
                e,
            )
            return False
        if count_compaction:
            self.wal_compactions += 1
        return True

    def _maybe_compact_wal_locked(self) -> None:
        if not self._wal_enabled:
            return
        hit_bytes = (
            self.wal_compact_bytes > 0 and self._wal_bytes >= self.wal_compact_bytes
        )
        hit_wraps = (
            self.wal_compact_wraps > 0
            and self._wraps_since_compact >= self.wal_compact_wraps
        )
        if hit_bytes or hit_wraps:
            self._compact_wal_locked(count_compaction=True)

    def _reset_persisted_state(self) -> None:
        for p in (self._snap_path, self._wal_path):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass
        prefix = f"{self.ring_name}_seg_"
        for d in self.rank_dirs:
            try:
                for entry in os.scandir(d):
                    if entry.name.startswith(prefix) and entry.name.endswith(".bin"):
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            pass
            except OSError:
                pass
        self._compaction_epoch = 0
        self._write_meta()
        self._open_wal_append(truncate=True)

    def _meta_matches(self, saved_meta: dict) -> bool:
        expected = self._expected_meta()
        if saved_meta.get("version") != expected["version"]:
            return False
        for k, v in expected.items():
            if saved_meta.get(k) != v:
                return False
        return True

    def _discover_existing_segments(self) -> None:
        seg_id = 0
        while True:
            path = self._seg_path(seg_id)
            if not os.path.exists(path):
                break
            try:
                st = os.stat(path)
            except OSError:
                break
            if st.st_size != self.segment_bytes:
                logger.warning(
                    "HiCacheNixlSegment[%s]: segment %s size mismatch (%d != %d); truncating recovery.",
                    self.ring_name,
                    path,
                    st.st_size,
                    self.segment_bytes,
                )
                break
            seg = self._open_and_register_segment(seg_id, path, allocate=False)
            self._segments.append(seg)
            seg_id += 1

    def _prune_stale_recovered_entries(self) -> None:
        for seg in self._segments:
            seg.keys.clear()
        stale_keys: List[str] = []
        for k, (sid, off, gen, psizes) in self._index.items():
            if sid >= len(self._segments):
                stale_keys.append(k)
                continue
            seg = self._segments[sid]
            slot_end = off + _align_up(sum(psizes), self.align_bytes)
            if seg.generation != gen or slot_end > seg.size:
                stale_keys.append(k)
                continue
            seg.keys.append(k)
            if slot_end > seg.write_offset:
                seg.write_offset = slot_end
        for k in stale_keys:
            del self._index[k]

    def _recover_or_init(self) -> None:
        t0 = time.perf_counter()
        if not os.path.exists(self._meta_path):
            self._reset_persisted_state()
            return

        try:
            with open(self._meta_path, "r", encoding="utf-8") as f:
                saved_meta = json.load(f)
        except Exception as e:
            logger.warning(
                "HiCacheNixlSegment[%s]: corrupt meta.json (%s); resetting ring.",
                self.ring_name,
                e,
            )
            self._reset_persisted_state()
            return

        if not self._meta_matches(saved_meta):
            logger.warning(
                "HiCacheNixlSegment[%s]: metadata changed (saved=%s vs cur=%s); resetting ring.",
                self.ring_name,
                saved_meta,
                self._expected_meta(),
            )
            self._reset_persisted_state()
            return

        self._discover_existing_segments()
        if not self._segments:
            try:
                if os.path.exists(self._snap_path):
                    os.unlink(self._snap_path)
            except OSError:
                pass
            self._compaction_epoch = 0
            self._open_wal_append(truncate=True)
            return

        if len(self._segments) > self.max_segments:
            self.max_segments = len(self._segments)

        loaded_snap, snap_epoch = self._load_snapshot_locked()
        replayed_wal, wal_epoch = self._replay_wal_locked(expected_epoch=snap_epoch)
        self._compaction_epoch = max(snap_epoch or 0, wal_epoch or 0)
        self._prune_stale_recovered_entries()

        if self._cur_seg_idx < 0 or self._cur_seg_idx >= len(self._segments):
            self._cur_seg_idx = len(self._segments) - 1

        need_compact = (
            replayed_wal < 0
            or (snap_epoch is not None and wal_epoch != snap_epoch)
            or (
                snap_epoch is None
                and (os.path.exists(self._snap_path) or (wal_epoch or 0) > 0)
            )
        )
        if not need_compact and os.path.exists(self._wal_path):
            expected_magic = _WAL_MAGIC_V2 if self.wal_checksum else _WAL_MAGIC_V1
            try:
                with open(self._wal_path, "rb") as f:
                    if f.read(len(expected_magic)) != expected_magic:
                        need_compact = True
            except OSError:
                need_compact = True

        if need_compact:
            self._compact_wal_locked()
        else:
            self._open_wal_append(truncate=False)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "HiCacheNixlSegment[%s]: recovered %d segments, %d keys (snap=%d, wal=%d) in %.1f ms",
            self.ring_name,
            len(self._segments),
            len(self._index),
            loaded_snap,
            max(0, replayed_wal),
            dt_ms,
        )

    def _load_snapshot_locked(self) -> Tuple[int, Optional[int]]:
        parsed = parse_snapshot_file(self._snap_path, ring_name=self.ring_name)
        if parsed is None:
            return 0, None
        epoch, cur_seg_idx, seg_meta, entries = parsed
        for sid, gen, woff in seg_meta:
            if sid < len(self._segments):
                self._segments[sid].generation = gen
                self._segments[sid].write_offset = min(woff, self.segment_bytes)
        self._cur_seg_idx = cur_seg_idx
        loaded = 0
        for key, (sid, off, gen, psizes) in entries.items():
            if sid < len(self._segments) and self._segments[sid].generation == gen:
                self._index[key] = (sid, off, gen, psizes)
                loaded += 1
        return loaded, epoch

    def _replay_wal_locked(
        self, expected_epoch: Optional[int] = None
    ) -> Tuple[int, Optional[int]]:
        if not os.path.exists(self._wal_path):
            return 0, None
        try:
            with open(self._wal_path, "rb") as f:
                data = f.read()
        except OSError:
            return -1, None
        hdr = parse_wal_header(data)
        if hdr is None:
            return -1, None
        hdr_len, has_crc, wal_epoch = hdr
        if expected_epoch is not None and wal_epoch != expected_epoch:
            if wal_epoch > expected_epoch:
                # WAL is from a newer compaction than the snapshot on disk; do
                # not merge WAL N+1 onto stale snapshot N (drops WAL N wraps).
                logger.warning(
                    "HiCacheNixlSegment[%s]: WAL epoch %d > snapshot epoch %d; "
                    "discarding stale snapshot.",
                    self.ring_name,
                    wal_epoch,
                    expected_epoch,
                )
                self._index.clear()
                self._cur_seg_idx = -1
                for seg in self._segments:
                    seg.keys.clear()
                    seg.generation = 1
                    seg.write_offset = 0
            return -1, wal_epoch

        def _on_put(
            key: str, sid: int, off: int, gen: int, psizes: Tuple[int, ...]
        ) -> bool:
            if sid < len(self._segments):
                seg = self._segments[sid]
                if gen >= seg.generation:
                    seg.generation = gen
                    slot_end = off + _align_up(sum(psizes), self.align_bytes)
                    if slot_end <= seg.size:
                        self._index[key] = (sid, off, gen, psizes)
                        if slot_end > seg.write_offset:
                            seg.write_offset = slot_end
                        self._cur_seg_idx = sid
            return True

        def _on_wrap(sid: int, new_gen: int) -> bool:
            if sid < len(self._segments):
                seg = self._segments[sid]
                seg.generation = new_gen
                seg.write_offset = 0
                self._cur_seg_idx = sid
            return True

        _, n_rec, truncated = parse_wal_records(
            data[hdr_len:],
            has_crc,
            on_put=_on_put,
            on_wrap=_on_wrap,
            ring_name=self.ring_name,
            warn_on_crc_mismatch=True,
        )
        return (-1 if truncated else n_rec), wal_epoch

    def _wal_write_wrap_locked(self, seg_id: int, new_gen: int) -> int:
        if not self._wal_enabled or self._wal_fh is None:
            return 0
        rec = encode_wal_wrap(seg_id, new_gen, checksum=self.wal_checksum)
        # Flush prior buffered PUTs first so rollback only truncates this WRAP.
        self._wal_fh.flush()
        pre_size = os.fstat(self._wal_fh.fileno()).st_size
        try:
            self._wal_fh.write(rec)
            self._wal_fh.flush()
            # Always fsync WRAP records so O_DIRECT writes to the reused segment
            # cannot overtake the generation bump on power loss.
            self._fsync_file(self._wal_fh, force=True)
        except OSError:
            try:
                os.ftruncate(self._wal_fh.fileno(), pre_size)
            except OSError:
                pass
            raise
        return len(rec)

    def _wal_append_puts_locked(
        self, entries: List[Tuple[str, int, int, int, Tuple[int, ...]]]
    ) -> None:
        if not self._wal_enabled or self._wal_fh is None or not entries:
            return
        buf = encode_wal_puts(entries, checksum=self.wal_checksum)
        try:
            self._wal_fh.write(buf)
            self._wal_fh.flush()
            self._fsync_file(self._wal_fh)
            self._wal_bytes += len(buf)
            self._maybe_compact_wal_locked()
        except OSError as e:
            logger.warning(
                "HiCacheNixlSegment[%s]: WAL put append failed: %s", self.ring_name, e
            )

    def _write_snapshot_locked(self, epoch: int) -> bool:
        if not self._wal_enabled:
            return False
        tmp = self._snap_path + ".tmp"
        buf = build_snapshot_bytes(
            self._cur_seg_idx,
            [(seg.seg_id, seg.generation, seg.write_offset) for seg in self._segments],
            self._index.items(),
            len(self._index),
            epoch=epoch,
            checksum=self.wal_checksum,
        )
        try:
            with open(tmp, "wb") as f:
                f.write(buf)
                f.flush()
                self._fsync_file(f, force=True)
            os.replace(tmp, self._snap_path)
            self._fsync_dir(self.meta_dir)
            self._write_meta()
            return True
        except OSError as e:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            logger.warning(
                "HiCacheNixlSegment[%s]: snapshot write failed: %s", self.ring_name, e
            )
            return False

    # ------------------------------------------------------------------
    # Read-only follower synchronization (rank-replicated MLA)
    # ------------------------------------------------------------------
    def _close_follower_wal_fd_locked(self) -> None:
        if self._wal_fd is not None:
            try:
                os.close(self._wal_fd)
            except OSError:
                pass
            self._wal_fd = None
        self._wal_dev = None
        self._wal_ino = None
        self._wal_read_pos = 0

    def _ensure_follower_segments_locked(self, max_seg_id: int) -> bool:
        while len(self._segments) <= max_seg_id:
            sid = len(self._segments)
            path = self._seg_path(sid)
            try:
                st = os.stat(path)
            except OSError:
                return False
            if st.st_size < self.segment_bytes:
                return False
            try:
                seg = self._open_and_register_segment(sid, path, allocate=False)
            except Exception:
                return False
            self._segments.append(seg)
        return True

    def _apply_wal_chunk_locked(self, data: bytes, has_crc: bool) -> int:
        def _on_put(
            key: str, sid: int, off: int, gen: int, psizes: Tuple[int, ...]
        ) -> bool:
            if not self._ensure_follower_segments_locked(sid):
                return False
            seg = self._segments[sid]
            if gen >= seg.generation:
                if gen > seg.generation:
                    old_gen = seg.generation
                    for old_k in seg.keys:
                        cur = self._index.get(old_k)
                        if cur is not None and cur[0] == sid and cur[2] == old_gen:
                            del self._index[old_k]
                    seg.keys.clear()
                    seg.generation = gen
                    seg.write_offset = 0
                slot_end = off + _align_up(sum(psizes), self.align_bytes)
                if slot_end <= seg.size:
                    self._index[key] = (sid, off, gen, psizes)
                    seg.keys.append(key)
                    if slot_end > seg.write_offset:
                        seg.write_offset = slot_end
                    self._cur_seg_idx = sid
            return True

        def _on_wrap(sid: int, new_gen: int) -> bool:
            if not self._ensure_follower_segments_locked(sid):
                return False
            seg = self._segments[sid]
            old_gen = seg.generation
            if new_gen > old_gen:
                for old_k in seg.keys:
                    cur = self._index.get(old_k)
                    if cur is not None and cur[0] == sid and cur[2] == old_gen:
                        del self._index[old_k]
                seg.keys.clear()
            seg.generation = new_gen
            seg.write_offset = 0
            self._cur_seg_idx = sid
            return True

        consumed, _, _ = parse_wal_records(
            data,
            has_crc,
            on_put=_on_put,
            on_wrap=_on_wrap,
            ring_name=self.ring_name,
        )
        return consumed

    def _close_segment_locked(self, seg: _Segment, *, unlink: bool = False) -> None:
        try:
            if seg.read_reg is not None:
                with self._read_reg_lock:
                    self.read_agent.deregister_memory(seg.read_reg)
        except Exception:
            pass
        seg.read_reg = None
        try:
            if seg.write_reg is not None:
                with self._write_reg_lock:
                    self.write_agent.deregister_memory(seg.write_reg)
        except Exception:
            pass
        seg.write_reg = None
        if seg.fd >= 0:
            try:
                os.close(seg.fd)
            except OSError:
                pass
            seg.fd = -1
        if unlink:
            try:
                os.unlink(seg.path)
            except OSError:
                pass

    def _retire_or_close_segment_locked(self, seg: _Segment) -> None:
        if seg.readers == 0 and seg.writers == 0:
            self._close_segment_locked(seg, unlink=False)
        else:
            self._retired_segments.append(seg)

    def _drain_retired_segments_locked(self, *, force: bool = False) -> None:
        if not self._retired_segments:
            return
        still_busy: List[_Segment] = []
        for seg in self._retired_segments:
            if force or (seg.readers == 0 and seg.writers == 0):
                self._close_segment_locked(seg, unlink=False)
            else:
                still_busy.append(seg)
        self._retired_segments = still_busy

    @staticmethod
    def _read_all_fd(fd: int, start_offset: int = 0) -> bytes:
        chunks: List[bytes] = []
        off = start_offset
        while True:
            chunk = os.pread(fd, 1024 * 1024, off)
            if not chunk:
                break
            chunks.append(chunk)
            off += len(chunk)
        return b"".join(chunks)

    def _match_snap_and_wal_epoch_locked(
        self,
    ) -> Optional[Tuple[Optional[tuple], int, os.stat_result, bytes, int, bool]]:
        # Retry until snapshot and WAL report the same compaction epoch so a
        # concurrent compaction cannot pair snapshot N with WAL N+1.
        max_attempts = 16
        for attempt in range(max_attempts):
            snap_exists = os.path.exists(self._snap_path)
            parsed_snap = (
                parse_snapshot_file(self._snap_path, ring_name=self.ring_name)
                if snap_exists
                else None
            )

            try:
                wal_fd = os.open(self._wal_path, os.O_RDONLY)
            except OSError:
                return None
            try:
                wal_st = os.fstat(wal_fd)
                wal_data = self._read_all_fd(wal_fd, 0)
            except OSError:
                os.close(wal_fd)
                return None

            hdr = parse_wal_header(wal_data)
            if hdr is None:
                os.close(wal_fd)
                return None
            hdr_len, has_crc, wal_epoch = hdr

            if parsed_snap is not None and parsed_snap[0] == wal_epoch:
                return parsed_snap, wal_fd, wal_st, wal_data, hdr_len, has_crc
            if parsed_snap is None and not snap_exists and wal_epoch == 0:
                return None, wal_fd, wal_st, wal_data, hdr_len, has_crc

            os.close(wal_fd)
            if attempt > 0:
                time.sleep(0.001)

        logger.warning(
            "HiCacheNixlSegment[%s]: follower could not match snapshot and WAL "
            "compaction epoch after %d attempts; deferring reload.",
            self.ring_name,
            max_attempts,
        )
        return None

    def _reconcile_follower_segment_fds_locked(self) -> None:
        # Compare on-disk inodes against held FDs so writer resets/recreations
        # never leave followers reading unlinked files; defer retiring replaced
        # segments until self._segments swaps atomically.
        kept_segments: List[_Segment] = []
        to_retire: List[_Segment] = []
        for idx, seg in enumerate(self._segments):
            try:
                fd_st = os.fstat(seg.fd)
                st = os.stat(seg.path)
            except OSError:
                to_retire.extend(self._segments[idx:])
                break
            if st.st_size < self.segment_bytes:
                to_retire.extend(self._segments[idx:])
                break
            if st.st_ino != fd_st.st_ino or st.st_dev != fd_st.st_dev:
                try:
                    new_seg = self._open_and_register_segment(
                        idx, seg.path, allocate=False
                    )
                except Exception:
                    to_retire.extend(self._segments[idx:])
                    break
                to_retire.append(seg)
                kept_segments.append(new_seg)
            else:
                seg.keys.clear()
                seg.generation = 1
                seg.write_offset = 0
                kept_segments.append(seg)

        self._segments = kept_segments
        for old_seg in to_retire:
            self._retire_or_close_segment_locked(old_seg)

        sid = len(self._segments)
        while True:
            path = self._seg_path(sid)
            try:
                st = os.stat(path)
            except OSError:
                break
            if st.st_size < self.segment_bytes:
                break
            try:
                seg = self._open_and_register_segment(sid, path, allocate=False)
            except Exception:
                break
            self._segments.append(seg)
            sid += 1

    def _reload_follower_from_snap_and_wal_locked(self) -> bool:
        self._drain_retired_segments_locked(force=False)
        matched = self._match_snap_and_wal_epoch_locked()
        if matched is None:
            self._close_follower_wal_fd_locked()
            self._index.clear()
            self._cur_seg_idx = -1
            return False

        parsed_snap, wal_fd, wal_st, wal_data, hdr_len, has_crc = matched
        self._close_follower_wal_fd_locked()
        self._index.clear()
        self._cur_seg_idx = -1
        self._reconcile_follower_segment_fds_locked()

        if parsed_snap is not None:
            _, cur_seg_idx, seg_meta, entries = parsed_snap
            for s_id, gen, woff in seg_meta:
                if s_id < len(self._segments):
                    self._segments[s_id].generation = gen
                    self._segments[s_id].write_offset = min(woff, self.segment_bytes)
            self._cur_seg_idx = cur_seg_idx
            for seg in self._segments:
                seg.keys.clear()
            for k, (s_id, off, gen, psizes) in entries.items():
                if (
                    s_id < len(self._segments)
                    and self._segments[s_id].generation == gen
                ):
                    self._index[k] = (s_id, off, gen, psizes)
                    self._segments[s_id].keys.append(k)

        consumed = self._apply_wal_chunk_locked(wal_data[hdr_len:], has_crc)
        self._wal_fd = wal_fd
        self._wal_dev = wal_st.st_dev
        self._wal_ino = wal_st.st_ino
        self._wal_has_crc = has_crc
        self._wal_read_pos = hdr_len + consumed
        return True

    def _sync_from_wal_locked(self) -> bool:
        if not self.read_only:
            return True
        try:
            st = os.stat(self._wal_path)
        except OSError:
            self._close_follower_wal_fd_locked()
            self._index.clear()
            self._cur_seg_idx = -1
            return False
        if (
            self._wal_fd is not None
            and self._wal_dev == st.st_dev
            and self._wal_ino == st.st_ino
            and st.st_size == self._wal_read_pos
        ):
            return True
        if (
            self._wal_fd is None
            or self._wal_dev != st.st_dev
            or self._wal_ino != st.st_ino
            or st.st_size < self._wal_read_pos
        ):
            return self._reload_follower_from_snap_and_wal_locked()
        try:
            chunk = self._read_all_fd(self._wal_fd, self._wal_read_pos)
        except OSError:
            self._close_follower_wal_fd_locked()
            self._index.clear()
            self._cur_seg_idx = -1
            return False
        if chunk:
            consumed = self._apply_wal_chunk_locked(chunk, self._wal_has_crc)
            self._wal_read_pos += consumed
        return True

    def verify_generations(self, expected: List[Tuple[_Segment, int]]) -> bool:
        if not expected:
            return True
        with self._lock:
            if self._closed:
                return False
            if self.read_only and not self._sync_from_wal_locked():
                return False
            for seg, gen in expected:
                if (
                    seg.seg_id >= len(self._segments)
                    or self._segments[seg.seg_id] is not seg
                    or seg.generation != gen
                ):
                    return False
            return True

    def checkpoint(self) -> None:
        with self._lock:
            if self.read_only or not self._wal_enabled or self._closed:
                return
            self._compact_wal_locked()

    # ------------------------------------------------------------------
    # Ring allocation, lookup, reader/writer pinning, and FIFO wraparound
    # ------------------------------------------------------------------
    def prealloc(self, count: int) -> None:
        if self.read_only:
            return
        with self._lock:
            if self._closed:
                return
            target = min(count, self.max_segments)
            while len(self._segments) < target:
                try:
                    self._create_segment_locked()
                except OSError as e:
                    if e.errno in (errno.ENOSPC, errno.EDQUOT) and self._segments:
                        self.max_segments = len(self._segments)
                        self._enospc_capped = True
                        logger.warning(
                            "HiCacheNixlSegment[%s]: %s while preallocating segment %d; "
                            "capping max_segments=%d.",
                            self.ring_name,
                            errno.errorcode.get(e.errno, e.errno),
                            len(self._segments),
                            self.max_segments,
                        )
                        break
                    raise
            if self._cur_seg_idx < 0 and self._segments:
                self._cur_seg_idx = 0

    def _advance_segment_locked(
        self, pinned_by_self: Optional[set[int]] = None
    ) -> _Segment:
        if self._closed:
            raise RuntimeError(f"SegmentRing {self.ring_name} is closed")
        if self._cur_seg_idx < 0:
            if not self._segments:
                self._create_segment_locked()
            self._cur_seg_idx = 0
            return self._segments[0]

        next_idx = self._cur_seg_idx + 1
        if next_idx < len(self._segments):
            seg = self._segments[next_idx]
            if seg.write_offset == 0 and not seg.keys and seg.writers == 0:
                self._cur_seg_idx = next_idx
                return seg
        if len(self._segments) < self.max_segments:
            try:
                seg = self._create_segment_locked()
                self._cur_seg_idx = seg.seg_id
                return seg
            except OSError as e:
                if e.errno in (errno.ENOSPC, errno.EDQUOT) and self._segments:
                    self.max_segments = len(self._segments)
                    self._enospc_capped = True
                    logger.warning(
                        "HiCacheNixlSegment[%s]: %s while allocating segment %d; "
                        "capping max_segments=%d and wrapping.",
                        self.ring_name,
                        errno.errorcode.get(e.errno, e.errno),
                        len(self._segments),
                        self.max_segments,
                    )
                else:
                    raise

        wrap_idx = next_idx % len(self._segments)
        seg = self._segments[wrap_idx]
        if pinned_by_self and seg.seg_id in pinned_by_self:
            raise _RingCapacityShrunkError(
                f"Ring {self.ring_name} capped at {self.max_segments} segment(s); "
                "retrying batch with reduced chunk size."
            )
        while seg.readers > 0 or seg.writers > 0:
            self._cv.wait(timeout=self.wait_timeout_s)
            if self._closed:
                raise RuntimeError(f"SegmentRing {self.ring_name} is closed")

        old_gen = seg.generation
        new_gen = old_gen + 1
        wrap_bytes = self._wal_write_wrap_locked(seg.seg_id, new_gen)
        for k in seg.keys:
            cur = self._index.get(k)
            if cur is not None and cur[0] == seg.seg_id and cur[2] == old_gen:
                del self._index[k]
        seg.keys.clear()
        seg.generation = new_gen
        seg.write_offset = 0
        self._cur_seg_idx = wrap_idx
        if wrap_bytes > 0:
            self._wal_bytes += wrap_bytes
            self._wraps_since_compact += 1
            self._maybe_compact_wal_locked()
        return seg

    def exists_prefix(self, keys: List[str]) -> int:
        with self._lock:
            if self._closed:
                return 0
            if self.read_only:
                self._sync_from_wal_locked()
            n = 0
            for k in keys:
                entry = self._index.get(k)
                if entry is None:
                    break
                seg_id, _, gen, _ = entry
                if (
                    seg_id >= len(self._segments)
                    or self._segments[seg_id].generation != gen
                ):
                    break
                n += 1
            return n

    def exists_flags(self, keys: List[str]) -> List[bool]:
        with self._lock:
            if self._closed:
                return [False] * len(keys)
            if self.read_only:
                self._sync_from_wal_locked()
            out: List[bool] = []
            for k in keys:
                entry = self._index.get(k)
                if (
                    entry is not None
                    and entry[0] < len(self._segments)
                    and self._segments[entry[0]].generation == entry[2]
                ):
                    out.append(True)
                else:
                    out.append(False)
            return out

    def max_batch_pages(self, page_bytes: int) -> int:
        if self.max_segments <= 1:
            return 1
        slots_per_seg = max(
            1, self.segment_bytes // max(self.align_bytes, page_bytes)
        )
        safe_segs = max(1, self.max_segments - 2) if self.max_segments >= 3 else 1
        return max(1, safe_segs * slots_per_seg)

    def reserve_write_slots(
        self, keys: List[str], page_part_sizes: List[Tuple[int, ...]]
    ) -> Tuple[List[int], List[Tuple[int, str, int, int, int, int, Tuple[int, ...]]]]:
        already_present: List[int] = []
        reservations: List[Tuple[int, str, int, int, int, int, Tuple[int, ...]]] = []
        pinned_by_self: set[int] = set()
        with self._reserve_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError(f"SegmentRing {self.ring_name} is closed")
                if self._cur_seg_idx < 0:
                    self._advance_segment_locked(pinned_by_self)
                seg = self._segments[self._cur_seg_idx]

                try:
                    for idx, (k, psizes) in enumerate(zip(keys, page_part_sizes)):
                        cur = self._index.get(k)
                        if (
                            (
                                cur is not None
                                and self._segments[cur[0]].generation == cur[2]
                            )
                            or k in self._inflight_keys
                        ):
                            already_present.append(idx)
                            continue
                        slot_bytes = _align_up(sum(psizes), self.align_bytes)
                        if slot_bytes > self.segment_bytes:
                            raise ValueError(
                                f"Page slot {slot_bytes} exceeds segment size {self.segment_bytes}"
                            )
                        if seg.write_offset + slot_bytes > seg.size:
                            seg = self._advance_segment_locked(pinned_by_self)
                        off = seg.write_offset
                        seg.write_offset += slot_bytes
                        seg.writers += 1
                        pinned_by_self.add(seg.seg_id)
                        self._inflight_keys.add(k)
                        reservations.append(
                            (idx, k, seg.seg_id, seg.fd, off, seg.generation, psizes)
                        )
                except Exception:
                    for _, k, seg_id, _, _, _, _ in reservations:
                        if seg_id < len(self._segments):
                            self._segments[seg_id].writers -= 1
                        self._inflight_keys.discard(k)
                    self._cv.notify_all()
                    raise
        return already_present, reservations

    def commit_writes(
        self, reservations: List[Tuple[int, str, int, int, int, int, Tuple[int, ...]]]
    ) -> None:
        if not reservations:
            return
        wal_batch: List[Tuple[str, int, int, int, Tuple[int, ...]]] = []
        with self._lock:
            try:
                if self._closed:
                    return
                for _, k, seg_id, _, off, gen, psizes in reservations:
                    if seg_id >= len(self._segments):
                        self._inflight_keys.discard(k)
                        continue
                    seg = self._segments[seg_id]
                    seg.writers -= 1
                    self._inflight_keys.discard(k)
                    if seg.generation == gen:
                        self._index[k] = (seg_id, off, gen, psizes)
                        seg.keys.append(k)
                        wal_batch.append((k, seg_id, off, gen, psizes))
                if wal_batch:
                    self._wal_append_puts_locked(wal_batch)
            finally:
                self._cv.notify_all()

    def abort_writes(
        self, reservations: List[Tuple[int, str, int, int, int, int, Tuple[int, ...]]]
    ) -> None:
        if not reservations:
            return
        with self._lock:
            if not self._closed:
                for _, k, seg_id, _, _, _, _ in reservations:
                    if seg_id < len(self._segments):
                        self._segments[seg_id].writers -= 1
                    self._inflight_keys.discard(k)
            self._cv.notify_all()

    def pin_reads_with_gens(
        self, keys: List[str]
    ) -> Tuple[
        List[Optional[Tuple[int, int, int, Tuple[int, ...]]]],
        List[Tuple[_Segment, int]],
        List[Tuple[_Segment, int]],
    ]:
        locations: List[Optional[Tuple[int, int, int, Tuple[int, ...]]]] = []
        pinned: Dict[int, Tuple[_Segment, int]] = {}
        gens: Dict[int, Tuple[_Segment, int]] = {}
        with self._lock:
            if self._closed:
                return [None] * len(keys), [], []
            if self.read_only:
                self._sync_from_wal_locked()
            for k in keys:
                entry = self._index.get(k)
                if entry is None:
                    locations.append(None)
                    continue
                seg_id, off, gen, psizes = entry
                if seg_id >= len(self._segments):
                    locations.append(None)
                    continue
                seg = self._segments[seg_id]
                if seg.generation != gen:
                    locations.append(None)
                    continue
                seg.readers += 1
                prev = pinned.get(seg_id)
                pinned[seg_id] = (seg, 1 if prev is None else prev[1] + 1)
                gens[seg_id] = (seg, gen)
                locations.append((seg_id, seg.fd, off, psizes))
        return locations, list(pinned.values()), list(gens.values())

    def unpin_reads(self, pinned_counts: List[Tuple[_Segment, int]]) -> None:
        if not pinned_counts:
            return
        with self._lock:
            for seg, cnt in pinned_counts:
                seg.readers = max(0, seg.readers - cnt)
            self._drain_retired_segments_locked(force=False)
            self._cv.notify_all()

    def has_key(self, key: str) -> bool:
        return self.exists_prefix([key]) == 1

    def clear(self) -> None:
        if self.read_only:
            with self._lock:
                self._index.clear()
                for seg in self._segments:
                    seg.keys.clear()
                self._close_follower_wal_fd_locked()
            return
        with self._lock:
            if self._closed:
                return
            while any(s.readers > 0 or s.writers > 0 for s in self._segments):
                self._cv.wait(timeout=self.wait_timeout_s)
                if self._closed:
                    return
            self._index.clear()
            self._inflight_keys.clear()
            for seg in self._segments:
                seg.keys.clear()
                seg.write_offset = 0
                seg.generation += 1
            self._cur_seg_idx = 0 if self._segments else -1
            if self._wal_enabled:
                self._compact_wal_locked()
            self._cv.notify_all()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cv.notify_all()
            if not self.read_only:
                if self.persist_index and not self.clear_on_close:
                    self._compact_wal_locked()
            if self._wal_fh is not None:
                try:
                    self._wal_fh.close()
                except OSError:
                    pass
                self._wal_fh = None
            self._close_follower_wal_fd_locked()

            self._drain_retired_segments_locked(force=True)
            for seg in self._segments:
                self._close_segment_locked(
                    seg, unlink=(self.clear_on_close and not self.read_only)
                )

            if not self.read_only and (
                self.clear_on_close or (self.publish_wal and not self.persist_index)
            ):
                for p in (self._meta_path, self._snap_path, self._wal_path):
                    try:
                        if os.path.exists(p):
                            os.unlink(p)
                    except OSError:
                        pass

            self._segments.clear()
            self._index.clear()
            self._inflight_keys.clear()
