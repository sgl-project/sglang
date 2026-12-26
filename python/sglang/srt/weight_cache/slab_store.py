# SPDX-License-Identifier: Apache-2.0
"""Packed 4 GiB 512B-aligned contiguous slab store transport for weight snapshots.

Instead of writing one file per storage (which produces thousands of small
files on large MoE models), ``SlabStoreTransport`` packs each rank's storages
into content-addressed, 512-byte aligned contiguous binary slabs (up to 4 GiB
each, matching ``vmm_layout.SLOT_ALIGNMENT``):

    <root>/slabs/blake3/<hh>/<hex>   immutable 512B-aligned slab file

Device storages and CPU storages are packed into separate slabs so future
zero-copy VMM preloaders can stream device slabs directly into GPU VRAM
without occupying device memory for CPU-resident buffers.

On ``publish()``, per-storage BLAKE3-256 digests are reused from
``storages_meta`` or computed in one batched GPU ``storage_digests()`` pass,
slabs are content-addressed by a deterministic Merkle BLAKE3-256 digest of
their aligned slot layout and slot digests (enabling pre-write deduplication
with zero CPU hashing of tensor payloads), and device storages stream out via
per-worker CUDA streams and a single caller-allocated pinned staging pool.

On ``fetch()``, the transport validates the manifest, slab files, sizes,
alignment, and slot bounds before allocating any device memory, streams ranges
through ``pinned_range_upload`` (per-thread CUDA streams + double-buffered
pinned ``os.preadv``), and verifies every storage's BLAKE3-256 digest via
``load_diff.format.storage_digests``.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import errno
import logging
import os
import re
import stat
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

import torch

from .load_diff.format import storage_digests
from .pinned_range_upload import _release_pinned, upload_file_ranges
from .schema import SnapshotManifest, StorageMeta
from .transport import WeightTransport
from .vmm_layout import SLOT_ALIGNMENT

if TYPE_CHECKING:
    from .transport import VmmWeightStorage

logger = logging.getLogger(__name__)

SOURCE_KIND = "slab_store"
SOURCE_FORMAT = 1
SLAB_ALIGNMENT = SLOT_ALIGNMENT
DEFAULT_MAX_SLAB_BYTES = 4 << 30  # 4 GiB per slab
_WRITE_CHUNK_BYTES = 32 << 20  # bounded pinned staging per publish worker
_DIGEST_ALGORITHM = "blake3"

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _is_power_of_two(value: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0
        and (value & (value - 1)) == 0
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_digest(raw: bytes) -> str:
    return f"{_DIGEST_ALGORITHM}:{raw.hex()}"


def _parse_digest(digest: Any) -> str:
    algorithm, _, value = str(digest).partition(":")
    if algorithm != _DIGEST_ALGORITHM or not _HEX64.match(value):
        raise ValueError(f"not a {_DIGEST_ALGORITHM} digest: {digest!r}")
    return value


def slab_object_key(digest: str) -> str:
    """Store key for the immutable slab file with content digest ``digest``."""
    hex_digest = _parse_digest(digest)
    return f"slabs/{_DIGEST_ALGORITHM}/{hex_digest[:2]}/{hex_digest}"


def slab_content_digest(
    slab: SlabSpec,
    slot_digests: Mapping[str, str],
    *,
    alignment: int = SLAB_ALIGNMENT,
) -> str:
    """Deterministic BLAKE3-256 content address for a slab's aligned layout and slot bytes."""
    import blake3

    hasher = blake3.blake3(
        f"sglang-slab-v{SOURCE_FORMAT}\n{slab.device_kind}\n{alignment}\n{slab.nbytes}\n".encode()
    )
    for slot in slab.slots:
        hex_digest = _parse_digest(slot_digests[slot.name])
        hasher.update(f"{slot.offset}:{slot.nbytes}:{hex_digest}\n".encode())
    return _format_digest(hasher.digest())


@dataclasses.dataclass(frozen=True)
class SlabSlot:
    """Placement of one storage inside a packed slab."""

    name: str
    slab_index: int
    offset: int
    nbytes: int
    device: str


@dataclasses.dataclass(frozen=True)
class SlabSpec:
    """One contiguous slab file holding one or more 512B-aligned slots."""

    index: int
    device_kind: str  # "device" or "cpu"
    nbytes: int
    slots: Tuple[SlabSlot, ...]


@dataclasses.dataclass(frozen=True)
class SlabPackPlan:
    """Deterministic placement of a rank's storages into aligned slab files."""

    slabs: Tuple[SlabSpec, ...]
    slots: Mapping[str, SlabSlot]
    empty_names: Tuple[str, ...]
    alignment: int = SLAB_ALIGNMENT


def plan_slab_pack(
    storages_meta: Mapping[str, StorageMeta],
    *,
    max_slab_bytes: int = DEFAULT_MAX_SLAB_BYTES,
    alignment: int = SLAB_ALIGNMENT,
) -> SlabPackPlan:
    """Pack ``storages_meta`` into 512B-aligned slabs of up to ``max_slab_bytes``.

    Device storages (``meta.device != "cpu"``) and CPU storages are placed into
    separate slabs in insertion order. Every slot starts at a multiple of
    ``alignment``, and every slab's byte length is rounded up to ``alignment``
    so slabs are ``O_DIRECT``- and VMM-friendly. A single storage larger than
    ``max_slab_bytes`` receives its own slab. Empty (0-byte) storages occupy no
    slab space and are recorded in ``empty_names``.
    """
    if not _is_power_of_two(alignment):
        raise ValueError(f"alignment must be a power of two, got {alignment!r}")
    if not _is_int(max_slab_bytes) or max_slab_bytes < alignment:
        raise ValueError(
            f"max_slab_bytes must be >= {alignment}, got {max_slab_bytes!r}"
        )

    device_items: List[Tuple[str, StorageMeta]] = []
    cpu_items: List[Tuple[str, StorageMeta]] = []
    empty_names: List[str] = []

    for name, meta in storages_meta.items():
        if not _is_int(meta.nbytes) or meta.nbytes < 0:
            raise ValueError(f"storage {name!r}: invalid nbytes {meta.nbytes!r}")
        if meta.nbytes == 0:
            empty_names.append(name)
        elif meta.device == "cpu":
            cpu_items.append((name, meta))
        else:
            device_items.append((name, meta))

    slabs: List[SlabSpec] = []
    slots_by_name: Dict[str, SlabSlot] = {}

    def pack_group(device_kind: str, items: List[Tuple[str, StorageMeta]]) -> None:
        current_slots: List[SlabSlot] = []
        cursor = 0

        def flush() -> None:
            nonlocal current_slots, cursor
            if not current_slots:
                return
            slab_index = len(slabs)
            slab_nbytes = _align_up(cursor, alignment)
            slabs.append(
                SlabSpec(
                    index=slab_index,
                    device_kind=device_kind,
                    nbytes=slab_nbytes,
                    slots=tuple(current_slots),
                )
            )
            for slot in current_slots:
                slots_by_name[slot.name] = slot
            current_slots = []
            cursor = 0

        for name, meta in items:
            aligned_offset = _align_up(cursor, alignment)
            end = _align_up(aligned_offset + meta.nbytes, alignment)
            if current_slots and end > max_slab_bytes:
                flush()
                aligned_offset = 0
                end = _align_up(meta.nbytes, alignment)
            slab_index = len(slabs)
            current_slots.append(
                SlabSlot(
                    name=name,
                    slab_index=slab_index,
                    offset=aligned_offset,
                    nbytes=meta.nbytes,
                    device=meta.device,
                )
            )
            cursor = aligned_offset + meta.nbytes
            if end >= max_slab_bytes:
                flush()
        flush()

    pack_group("device", device_items)
    pack_group("cpu", cpu_items)

    return SlabPackPlan(
        slabs=tuple(slabs),
        slots=slots_by_name,
        empty_names=tuple(empty_names),
        alignment=alignment,
    )


class SlabStore:
    """Content-addressed, symlink-free, durable filesystem store for slabs."""

    def __init__(self, root: str):
        self.root = os.path.realpath(root)

    def path(self, key: str) -> str:
        """Resolve and validate ``key`` under ``self.root`` without symlinks."""
        parts = key.split("/")
        if not key or not all(_PART.match(part) for part in parts):
            raise ValueError(f"not a store key: {key!r}")
        full = os.path.join(self.root, *parts)
        parent = os.path.dirname(full)
        if os.path.exists(parent) and os.path.realpath(parent) != parent:
            raise ValueError(f"store key {key!r} passes through a symbolic link")
        return full

    def size(self, key: str) -> int:
        """Byte size of the regular file at ``key``; rejects symlinks."""
        status = os.lstat(self.path(key))
        if not stat.S_ISREG(status.st_mode):
            raise ValueError(f"store key {key!r} is not a regular file")
        return status.st_size

    def touch(self, key: str) -> None:
        os.utime(self.path(key), follow_symlinks=False)

    def delete(self, key: str) -> None:
        try:
            os.unlink(self.path(key))
        except FileNotFoundError:
            return

    def list_slabs(self) -> List[str]:
        """List all committed slab keys under ``slabs/blake3/``."""
        base = os.path.join(self.root, "slabs", _DIGEST_ALGORITHM)
        if not os.path.isdir(base):
            return []
        keys: List[str] = []
        for bucket in sorted(os.scandir(base), key=lambda e: e.name):
            if not bucket.is_dir(follow_symlinks=False):
                continue
            for entry in sorted(os.scandir(bucket.path), key=lambda e: e.name):
                if ".tmp." in entry.name or not entry.is_file(follow_symlinks=False):
                    continue
                keys.append(f"slabs/{_DIGEST_ALGORITHM}/{bucket.name}/{entry.name}")
        return keys

    def _make_directories(self, directory: str) -> None:
        missing: List[str] = []
        current = directory
        while not os.path.isdir(current):
            missing.append(current)
            current = os.path.dirname(current)
        for level in reversed(missing):
            try:
                os.mkdir(level)
            except FileExistsError:
                continue
            self._sync_directory(os.path.dirname(level))

    @staticmethod
    def _sync_directory(directory: str) -> None:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EROFS):
                raise
        finally:
            os.close(fd)

    @staticmethod
    def _write_all(fh: Any, data: memoryview) -> None:
        written = 0
        total = len(data)
        while written < total:
            n = fh.write(data[written:])
            if not n:
                raise OSError("short write to slab temporary file")
            written += n

    def write_slab(
        self,
        slab: SlabSpec,
        storages: Mapping[str, torch.Tensor],
        *,
        slot_digests: Optional[Mapping[str, str]] = None,
        alignment: int = SLAB_ALIGNMENT,
        chunk_bytes: int = _WRITE_CHUNK_BYTES,
        host_staging: Optional[torch.Tensor] = None,
        cuda_stream: Optional[torch.cuda.Stream] = None,
    ) -> Tuple[str, str, Dict[str, str], bool]:
        """Write ``slab`` into a content-addressed file atomically.

        When ``slot_digests`` is supplied (pre-computed on GPU via
        ``storage_digests`` or carried by ``StorageMeta.digest``), the slab's
        Merkle content address is computed upfront so existing slabs are
        deduplicated without touching disk and new slabs stream out with zero
        CPU hashing. Slot payloads and alignment padding are coalesced into the
        staging buffer so every ``write()`` syscall (except the final slab tail)
        lands on a chunk-aligned file offset. Returns
        ``(key, slab_digest, slot_digests, written_new)``.
        """
        if not _is_int(chunk_bytes) or chunk_bytes <= 0:
            raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes!r}")

        resolved_slot_digests: Dict[str, str]
        if slot_digests is None:
            names = [slot.name for slot in slab.slots]
            found = storage_digests([storages[name] for name in names])
            resolved_slot_digests = {
                name: _format_digest(raw) for name, raw in zip(names, found)
            }
        else:
            resolved_slot_digests = {
                slot.name: slot_digests[slot.name] for slot in slab.slots
            }

        slab_digest = slab_content_digest(
            slab, resolved_slot_digests, alignment=alignment
        )
        key = slab_object_key(slab_digest)
        try:
            existing_size: Optional[int] = self.size(key)
        except FileNotFoundError:
            existing_size = None
        if existing_size == slab.nbytes:
            self.touch(key)
            return key, slab_digest, resolved_slot_digests, False

        staging_dir = os.path.join(self.root, "slabs", _DIGEST_ALGORITHM)
        self._make_directories(staging_dir)
        tmp = os.path.join(staging_dir, f".tmp.{uuid.uuid4().hex}")

        owned_staging: List[torch.Tensor] = []
        buf = host_staging
        buf_view: Optional[memoryview] = None
        cursor = 0
        pending_gpu = False

        def _sync_gpu() -> None:
            nonlocal pending_gpu
            if pending_gpu:
                assert cuda_stream is not None
                cuda_stream.synchronize()
                pending_gpu = False

        try:
            first_cuda_dev = next(
                (
                    storages[slot.name].device
                    for slot in slab.slots
                    if storages[slot.name].device.type == "cuda"
                ),
                None,
            )
            if first_cuda_dev is not None:
                torch.cuda.set_device(first_cuda_dev)

            target_buf_bytes = min(chunk_bytes, max(slab.nbytes, 1))
            if (
                buf is None
                or buf.dtype != torch.uint8
                or buf.ndim != 1
                or not buf.is_contiguous()
                or buf.numel() < target_buf_bytes
            ):
                buf = torch.empty(
                    target_buf_bytes,
                    dtype=torch.uint8,
                    pin_memory=first_cuda_dev is not None,
                )
                owned_staging.append(buf)
            buf_cap = min(chunk_bytes, buf.numel())
            buf_view = memoryview(buf.numpy())
            buf_pos = 0

            with open(tmp, "xb", buffering=0) as fh:

                def _flush_buf() -> None:
                    nonlocal buf_pos
                    if buf_pos == 0:
                        return
                    _sync_gpu()
                    self._write_all(fh, buf_view[:buf_pos])
                    buf_pos = 0

                def _stage_zeros(nbytes: int) -> None:
                    nonlocal buf_pos
                    if nbytes <= 0:
                        return
                    # Sync before CPU zero-fill so no async D2H DMA shares a cache line.
                    _sync_gpu()
                    rem = nbytes
                    while rem > 0:
                        take = min(rem, buf_cap - buf_pos)
                        buf[buf_pos : buf_pos + take].zero_()
                        buf_pos += take
                        rem -= take
                        if buf_pos == buf_cap:
                            _flush_buf()

                for slot in slab.slots:
                    if slot.offset > cursor:
                        _stage_zeros(slot.offset - cursor)
                        cursor = slot.offset
                    tensor = storages[slot.name]
                    pos = 0
                    if tensor.device.type == "cpu":
                        _sync_gpu()
                        raw = memoryview(tensor.numpy())
                        try:
                            while pos < slot.nbytes:
                                rem = slot.nbytes - pos
                                if buf_pos == 0 and rem >= buf_cap:
                                    self._write_all(fh, raw[pos : pos + buf_cap])
                                    pos += buf_cap
                                    continue
                                take = min(rem, buf_cap - buf_pos)
                                buf_view[buf_pos : buf_pos + take] = raw[
                                    pos : pos + take
                                ]
                                buf_pos += take
                                pos += take
                                if buf_pos == buf_cap:
                                    _flush_buf()
                        finally:
                            raw.release()
                    else:
                        if tensor.device.type == "cuda":
                            torch.cuda.set_device(tensor.device)
                        while pos < slot.nbytes:
                            take = min(slot.nbytes - pos, buf_cap - buf_pos)
                            dst = buf[buf_pos : buf_pos + take]
                            src = tensor[pos : pos + take]
                            if cuda_stream is not None and tensor.device.type == "cuda":
                                with torch.cuda.stream(cuda_stream):
                                    dst.copy_(src, non_blocking=True)
                                pending_gpu = True
                            else:
                                dst.copy_(src)
                            buf_pos += take
                            pos += take
                            if buf_pos == buf_cap:
                                _flush_buf()
                    cursor += slot.nbytes

                if slab.nbytes > cursor:
                    _stage_zeros(slab.nbytes - cursor)
                    cursor = slab.nbytes

                _flush_buf()
                fh.flush()
                os.fsync(fh.fileno())

            dest = self.path(key)
            dest_dir = os.path.dirname(dest)
            self._make_directories(dest_dir)

            written_new = False
            try:
                os.link(tmp, dest)
                self._sync_directory(dest_dir)
                written_new = True
            except FileExistsError:
                if os.path.samefile(tmp, dest):
                    self._sync_directory(dest_dir)
                    written_new = True
                else:
                    existing_size = os.lstat(dest).st_size
                    if existing_size == slab.nbytes:
                        self.touch(key)
                    else:
                        logger.warning(
                            "[weight_cache] slab_store: replacing damaged slab %s "
                            "(size %d != expected %d)",
                            key,
                            existing_size,
                            slab.nbytes,
                        )
                        os.replace(tmp, dest)
                        self._sync_directory(dest_dir)
                        written_new = True
            return key, slab_digest, resolved_slot_digests, written_new
        finally:
            try:
                _sync_gpu()
            except Exception:
                pass
            if buf_view is not None:
                buf_view.release()
                buf_view = None
            buf = None
            if owned_staging and any(t.is_pinned() for t in owned_staging):
                _release_pinned(owned_staging)
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass


class SlabStoreTransport(WeightTransport):
    """Packs storages into 4 GiB 512B-aligned slabs and restores via pinned DMA.

    Implements `#50943`'s ``WeightTransport`` contract for high-bandwidth
    local/shared filesystem snapshot stores. Copy-out only
    (``zero_copy=False``, ``owner_shares=False``); owners retain full ownership
    of their live tensors after ``publish()``.
    """

    def __init__(
        self,
        store: SlabStore,
        *,
        max_slab_bytes: int = DEFAULT_MAX_SLAB_BYTES,
        alignment: int = SLAB_ALIGNMENT,
        threads: int = 8,
        publish_threads: int = 4,
    ):
        if not _is_power_of_two(alignment):
            raise ValueError(f"alignment must be a power of two, got {alignment!r}")
        if not _is_int(max_slab_bytes) or max_slab_bytes < alignment:
            raise ValueError(
                f"max_slab_bytes must be >= {alignment}, got {max_slab_bytes!r}"
            )
        self._store = store
        self._max_slab_bytes = max_slab_bytes
        self._alignment = alignment
        self._threads = max(1, threads)
        self._publish_threads = max(1, publish_threads)

    @property
    def zero_copy(self) -> bool:
        return False

    @property
    def owner_shares(self) -> bool:
        return False

    def drain(self) -> bool:
        # Copy-out store transport never shares live owner memory with readers.
        return True

    def close(self) -> None:
        # Slab files are immutable content-addressed objects on disk.
        pass

    # ------------------------------------------------------------------ owner
    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        storages_meta: Dict[str, StorageMeta],
    ) -> Dict[str, Any]:
        import blake3

        if set(storages) != set(storages_meta):
            raise ValueError(
                "storages keys do not match storages_meta keys "
                f"({len(storages)} vs {len(storages_meta)})"
            )
        for name, tensor in storages.items():
            meta = storages_meta[name]
            if tensor.dtype != torch.uint8 or not tensor.is_contiguous():
                raise ValueError(
                    f"storage {name!r}: expected contiguous uint8 tensor, "
                    f"got dtype={tensor.dtype}, contiguous={tensor.is_contiguous()}"
                )
            if tensor.numel() != meta.nbytes:
                raise ValueError(
                    f"storage {name!r}: tensor has {tensor.numel()} bytes, "
                    f"meta says {meta.nbytes}"
                )

        tic = time.perf_counter()
        plan = plan_slab_pack(
            storages_meta,
            max_slab_bytes=self._max_slab_bytes,
            alignment=self._alignment,
        )

        # Ensure pending GPU writes on the caller's stream are visible before
        # hashing or copying from device storages on worker threads.
        cuda_device: Optional[torch.device] = None
        for t in storages.values():
            if t.device.type == "cuda":
                cuda_device = t.device
                break
        if cuda_device is not None:
            torch.cuda.current_stream(cuda_device).synchronize()

        # Reuse per-storage BLAKE3 digests from StorageMeta when available;
        # compute any missing non-empty storages in one batched GPU call.
        empty_digest = _format_digest(blake3.blake3(b"").digest())
        all_digests: Dict[str, str] = {}
        missing_names: List[str] = []
        for name, meta in storages_meta.items():
            if meta.nbytes == 0:
                all_digests[name] = empty_digest
                continue
            existing_digest = getattr(meta, "digest", None)
            if existing_digest is not None:
                _parse_digest(existing_digest)
                all_digests[name] = existing_digest
            else:
                missing_names.append(name)
        if missing_names:
            found = storage_digests([storages[name] for name in missing_names])
            for name, raw in zip(missing_names, found):
                all_digests[name] = _format_digest(raw)

        slab_records: List[Dict[str, Any]] = [{} for _ in plan.slabs]
        slot_records: Dict[str, Dict[str, Any]] = {}
        for name in plan.empty_names:
            slot_records[name] = {
                "slab": -1,
                "offset": 0,
                "nbytes": 0,
                "digest": empty_digest,
            }

        workers = (
            1
            if len(plan.slabs) <= 1 or self._publish_threads == 1
            else min(self._publish_threads, len(plan.slabs))
        )
        # Allocate one contiguous pinned D2H staging pool on the caller thread
        # so publish workers reuse staging buffers without per-slab cudaHostAlloc
        # or cross-thread allocator lock contention.
        has_device_slabs = cuda_device is not None and any(
            s.device_kind == "device" for s in plan.slabs
        )
        staging_pool: List[torch.Tensor] = []
        worker_buffers: List[torch.Tensor] = []
        if has_device_slabs:
            max_dev_slab = max(
                s.nbytes for s in plan.slabs if s.device_kind == "device"
            )
            buf_bytes = min(_WRITE_CHUNK_BYTES, max(max_dev_slab, 1))
            with torch.cuda.device(cuda_device):
                pool = torch.empty(
                    (workers, buf_bytes), dtype=torch.uint8, pin_memory=True
                )
            staging_pool.append(pool)
            worker_buffers = [pool[w] for w in range(workers)]

        local = threading.local()
        slot_lock = threading.Lock()
        next_slot = [0]

        def _worker_cuda_ctx() -> Tuple[
            Optional[torch.Tensor], Optional[torch.cuda.Stream]
        ]:
            if not has_device_slabs:
                return None, None
            ctx = getattr(local, "pub_ctx", None)
            if ctx is None:
                torch.cuda.set_device(cuda_device)
                with slot_lock:
                    wid = next_slot[0]
                    next_slot[0] += 1
                buf = worker_buffers[wid] if wid < len(worker_buffers) else None
                stream = torch.cuda.Stream(device=cuda_device)
                ctx = local.pub_ctx = (buf, stream)
            return ctx

        def _write_one(slab: SlabSpec) -> Tuple[int, str, str, Dict[str, str], bool]:
            buf, stream = (
                _worker_cuda_ctx() if slab.device_kind == "device" else (None, None)
            )
            key, digest, slot_digests, is_new = self._store.write_slab(
                slab,
                storages,
                slot_digests=all_digests,
                alignment=self._alignment,
                host_staging=buf,
                cuda_stream=stream,
            )
            return slab.index, key, digest, slot_digests, is_new

        new_slabs = 0
        try:
            if workers == 1:
                results = [_write_one(slab) for slab in plan.slabs]
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="slab-publish"
                ) as pool:
                    results = list(pool.map(_write_one, plan.slabs))
        finally:
            local = threading.local()
            worker_buffers.clear()
            if staging_pool:
                _release_pinned(staging_pool)

        for slab_index, key, slab_digest, slot_digests, is_new in results:
            slab = plan.slabs[slab_index]
            if is_new:
                new_slabs += 1
            slab_records[slab_index] = {
                "key": key,
                "digest": slab_digest,
                "nbytes": slab.nbytes,
                "device_kind": slab.device_kind,
            }
            for slot in slab.slots:
                slot_records[slot.name] = {
                    "slab": slab.index,
                    "offset": slot.offset,
                    "nbytes": slot.nbytes,
                    "digest": slot_digests[slot.name],
                }

        total_bytes = sum(t.numel() for t in storages.values())
        logger.info(
            "[weight_cache] slab_store: published %d storage(s) (%d bytes) into "
            "%d slab(s) (%d new) in %.2fs",
            len(storages),
            total_bytes,
            len(plan.slabs),
            new_slabs,
            time.perf_counter() - tic,
        )
        return {
            "kind": SOURCE_KIND,
            "format": SOURCE_FORMAT,
            "alignment": self._alignment,
            "slabs": slab_records,
            "slots": slot_records,
        }

    # ----------------------------------------------------------------- reader
    def fetch(
        self,
        *,
        manifest: SnapshotManifest,
        device: torch.device,
        storage: Optional[VmmWeightStorage] = None,
    ) -> Dict[str, torch.Tensor]:
        del (
            storage
        )  # Copy-out transport allocates fresh tensors and never maps VMM fds.
        slabs_info, slots_info, alignment = self._validate_source(manifest)

        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())

        tic = time.perf_counter()
        out: Dict[str, torch.Tensor] = {}
        device_jobs_by_slab: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
        cpu_jobs_by_slab: Dict[int, List[Tuple[int, torch.Tensor]]] = {}

        for name, meta in manifest.storages.items():
            slot = slots_info[name]
            dst_device = torch.device("cpu") if meta.device == "cpu" else target
            tensor = torch.empty(meta.nbytes, dtype=torch.uint8, device=dst_device)
            out[name] = tensor
            if meta.nbytes == 0:
                continue
            slab_idx = slot["slab"]
            if meta.device == "cpu":
                cpu_jobs_by_slab.setdefault(slab_idx, []).append(
                    (slot["offset"], tensor)
                )
            else:
                device_jobs_by_slab.setdefault(slab_idx, []).append(
                    (slot["offset"], tensor)
                )

        max_gap = alignment - 1
        if device_jobs_by_slab:
            jobs = [
                (self._store.path(slabs_info[idx]["key"]), ranges)
                for idx, ranges in sorted(device_jobs_by_slab.items())
            ]
            upload_file_ranges(
                jobs,
                device=target,
                num_threads=self._threads,
                max_gap_bytes=max_gap,
            )
        if cpu_jobs_by_slab:
            jobs = [
                (self._store.path(slabs_info[idx]["key"]), ranges)
                for idx, ranges in sorted(cpu_jobs_by_slab.items())
            ]
            upload_file_ranges(
                jobs,
                device=torch.device("cpu"),
                num_threads=self._threads,
                max_gap_bytes=max_gap,
            )

        self._verify_digests(out, slots_info)
        if target.type == "cuda":
            torch.cuda.synchronize(target)

        total_bytes = sum(t.numel() for t in out.values())
        logger.info(
            "[weight_cache] slab_store: fetched %d storage(s) (%d bytes) from "
            "%d slab(s) in %.2fs",
            len(out),
            total_bytes,
            len(slabs_info),
            time.perf_counter() - tic,
        )
        return out

    def _validate_source(
        self, manifest: SnapshotManifest
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], int]:
        """Validate source metadata and on-disk slab files before allocating."""
        source = manifest.source
        if not isinstance(source, dict):
            raise RuntimeError("slab_store source must be a dict")
        if source.get("kind") != SOURCE_KIND or source.get("format") != SOURCE_FORMAT:
            raise RuntimeError(
                f"unsupported slab_store source: kind={source.get('kind')!r}, "
                f"format={source.get('format')!r}"
            )
        alignment = source.get("alignment")
        if not _is_power_of_two(alignment):
            raise RuntimeError(f"invalid slab alignment: {alignment!r}")
        slabs = source.get("slabs")
        slots = source.get("slots")
        if not isinstance(slabs, list) or not isinstance(slots, dict):
            raise RuntimeError(
                "slab_store source requires list 'slabs' and dict 'slots'"
            )
        if set(slots) != set(manifest.storages):
            raise RuntimeError(
                "slab_store slots do not match manifest storages "
                f"({len(slots)} vs {len(manifest.storages)})"
            )

        # Verify every slab entry and its exact on-disk size before allocating.
        slab_sizes: List[int] = []
        slab_kinds: List[str] = []
        for idx, entry in enumerate(slabs):
            if not isinstance(entry, dict):
                raise RuntimeError(f"slab[{idx}] must be a dict")
            digest = entry.get("digest")
            expected_key = slab_object_key(digest)
            key = entry.get("key")
            if key != expected_key:
                raise RuntimeError(
                    f"slab[{idx}]: key {key!r} does not match digest key {expected_key!r}"
                )
            nbytes = entry.get("nbytes")
            if not _is_int(nbytes) or nbytes <= 0 or nbytes % alignment != 0:
                raise RuntimeError(
                    f"slab[{idx}]: invalid aligned nbytes {nbytes!r} (alignment={alignment})"
                )
            device_kind = entry.get("device_kind")
            if device_kind not in ("device", "cpu"):
                raise RuntimeError(f"slab[{idx}]: invalid device_kind {device_kind!r}")
            disk_size = self._store.size(key)
            if disk_size != nbytes:
                raise RuntimeError(
                    f"slab[{idx}] ({key}): on-disk size {disk_size} != expected {nbytes}"
                )
            slab_sizes.append(nbytes)
            slab_kinds.append(device_kind)

        # Verify every slot's bounds, alignment, device class, and non-overlap.
        intervals_by_slab: Dict[int, List[Tuple[int, int, str]]] = {}
        for name, meta in manifest.storages.items():
            slot = slots[name]
            if not isinstance(slot, dict):
                raise RuntimeError(f"slot {name!r} must be a dict")
            _parse_digest(slot.get("digest"))
            nbytes = slot.get("nbytes")
            offset = slot.get("offset")
            slab_idx = slot.get("slab")
            if not _is_int(nbytes) or nbytes != meta.nbytes:
                raise RuntimeError(
                    f"slot {name!r}: nbytes {nbytes!r} != manifest {meta.nbytes}"
                )
            if meta.nbytes == 0:
                if slab_idx != -1 or offset != 0:
                    raise RuntimeError(
                        f"empty slot {name!r} must have slab=-1, offset=0"
                    )
                continue
            if not _is_int(slab_idx) or not (0 <= slab_idx < len(slabs)):
                raise RuntimeError(
                    f"slot {name!r}: slab index {slab_idx!r} out of range [0, {len(slabs)})"
                )
            if not _is_int(offset) or offset < 0 or offset % alignment != 0:
                raise RuntimeError(
                    f"slot {name!r}: offset {offset!r} is not {alignment}-byte aligned"
                )
            if offset + nbytes > slab_sizes[slab_idx]:
                raise RuntimeError(
                    f"slot {name!r}: range [{offset}, {offset + nbytes}) exceeds "
                    f"slab[{slab_idx}] size {slab_sizes[slab_idx]}"
                )
            expected_kind = "cpu" if meta.device == "cpu" else "device"
            if slab_kinds[slab_idx] != expected_kind:
                raise RuntimeError(
                    f"slot {name!r}: device_kind {expected_kind!r} does not match "
                    f"slab[{slab_idx}] ({slab_kinds[slab_idx]!r})"
                )
            intervals_by_slab.setdefault(slab_idx, []).append(
                (offset, offset + nbytes, name)
            )

        for slab_idx, intervals in intervals_by_slab.items():
            intervals.sort()
            for (s1, e1, n1), (s2, _e2, n2) in zip(intervals, intervals[1:]):
                if s2 < e1:
                    raise RuntimeError(
                        f"slab[{slab_idx}]: overlapping slots {n1!r} ([{s1}, {e1})) "
                        f"and {n2!r} (start {s2})"
                    )

        return slabs, slots, alignment

    @staticmethod
    def _verify_digests(
        tensors: Mapping[str, torch.Tensor],
        slots_info: Mapping[str, Dict[str, Any]],
    ) -> None:
        names = list(tensors)
        if not names:
            return
        found = storage_digests([tensors[name] for name in names])
        mismatched = [
            name
            for name, raw in zip(names, found)
            if slots_info[name]["digest"] != _format_digest(raw)
        ]
        if mismatched:
            raise RuntimeError(
                "slab_store digest mismatch on storage(s): " + ", ".join(mismatched[:5])
            )
