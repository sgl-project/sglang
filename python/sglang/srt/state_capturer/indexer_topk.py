import atexit
import ctypes
import logging
import mmap
import os
import shutil
import tempfile
import time
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional, Sequence

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import (
    ModelConfig,
    get_num_indexer_layers,
    is_deepseek_v4,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import (
    get_exec,
    get_resources,
    get_schedule,
    get_spec,
    is_scheduler_io_rank,
    max_prefill_buffer_tokens,
)
from sglang.srt.state_capturer.base import _GB, BaseHostCache, BaseTopkCapturer
from sglang.srt.state_capturer.indexer_topk_codec import (
    ZSTD,
    decode_indexer_topk,
    is_zstd_indexer_topk,
    load_ef_unpack,
)
from sglang.srt.state_capturer.routed_experts_forcing import forces_indexer_topk
from sglang.srt.state_capturer.routed_experts_store import FileRows

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)

_FALLOC_FL_KEEP_SIZE = 0x01
_FALLOC_FL_PUNCH_HOLE = 0x02
_DEFAULT_NVME_EVICT_BYTES = 2 * _GB
# Rows gathered at a time: 44 MiB of packed rows for eight layers.
_GATHER_ROWS = 8192
_HOLD_LOG_INTERVAL_SECS = 60
_LIBC_FALLOCATE = None


def _get_libc_fallocate():
    global _LIBC_FALLOCATE
    if _LIBC_FALLOCATE is False:
        return None
    if _LIBC_FALLOCATE is not None:
        return _LIBC_FALLOCATE
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.fallocate
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_int
        _LIBC_FALLOCATE = fn
        return fn
    except (AttributeError, OSError):
        _LIBC_FALLOCATE = False
        return None


def _punch_hole_keep_size(fd: int, nbytes: int) -> None:
    if fd < 0 or nbytes <= 0:
        return
    fn = _get_libc_fallocate()
    if fn is None:
        return
    fn(fd, _FALLOC_FL_PUNCH_HOLE | _FALLOC_FL_KEEP_SIZE, 0, nbytes)


class HeldIndexerRows:
    """Rows ``[start, end)`` a request captured before its retracts, as the host
    cache stores them: one file per retract, removed with the request.
    """

    def __init__(self, start: int):
        self.start = start
        self.end = start
        # (first row, file) of each retract's rows.
        self._files: list[tuple[int, str]] = []
        weakref.finalize(self, _remove_files, self._files)

    def extend(self, path: str, num_rows: int) -> None:
        self._files.append((self.end, path))
        self.end += num_rows

    def spans(self, start: int, stop: int) -> Iterator[tuple[str, int, int]]:
        """``(file, offset, count)`` of the rows ``[start, stop)``, in order."""
        ends = [first for first, _ in self._files[1:]] + [self.end]
        for (first, path), end in zip(self._files, ends):
            lo, hi = max(start, first), min(stop, end)
            if lo < hi:
                yield path, lo - first, hi - lo


def _remove_files(files: list[tuple[int, str]]) -> None:
    for _, path in files:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass  # Its directory went first, when the cache was destroyed.


class NvmeMmapHostCache(BaseHostCache):
    """Sparse NVMe file-backed mmap host cache for large indexer top-k pools.

    Unlike BaseHostCache, indexer_topk rows are only indexed on CPU and can span
    hundreds of GiB of virtual KV token slots (e.g. >800 GiB on DeepSeek-V4.1
    hybrid SWA pools). Backing the table with an unpinned sparse file on
    node-local NVMe keeps startup allocation at 0 bytes RSS / 0 disk blocks,
    evicts clean page-cache pages periodically so host RSS stays bounded by a
    few GiB, and punches holes on flush_cache() to release NVMe blocks between
    RL rollout steps.
    """

    def __init__(
        self,
        num_tokens: int,
        num_layers: int,
        topk_size: int,
        name: str,
        dtype: torch.dtype = torch.int32,
        cache_dir: Optional[str] = None,
        evict_interval_bytes: Optional[int] = None,
    ):
        self.num_tokens = num_tokens
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.name = name
        self._destroyed = False
        self._held_dir: Optional[str] = None
        self._num_held_files = 0
        self._num_held_rows = 0
        self._hold_secs = 0.0
        self._hold_logged_at = 0.0
        # Seconds and calls of the other reads and writes of the file.
        self._op_secs = dict.fromkeys(
            ("write_rows", "evict_page_cache", "read_rows", "read_held_rows"), 0.0
        )
        self._op_calls = dict.fromkeys(self._op_secs, 0)
        self._ops_logged_at = time.monotonic()
        self._fd = -1
        self._mm: Optional[mmap.mmap] = None
        self._written_bytes_since_evict = 0
        self._evict_interval_bytes = (
            evict_interval_bytes
            if evict_interval_bytes is not None
            else int(
                os.environ.get(
                    "SGLANG_INDEXER_NVME_EVICT_BYTES", str(_DEFAULT_NVME_EVICT_BYTES)
                )
            )
        )
        root = Path(
            cache_dir
            or os.environ.get(
                "SGLANG_INDEXER_NVME_CACHE_DIR", "/var/tmp/sglang-indexer-cache"
            )
        )
        root.mkdir(parents=True, exist_ok=True)
        self._path = root / f"{name}_{os.getpid()}_{id(self):x}.mmap"

        elem_size = torch.empty((), dtype=dtype).element_size()
        self._nbytes = int(num_tokens) * int(num_layers) * int(topk_size) * elem_size
        if self._nbytes > 0:
            self._fd = os.open(
                str(self._path), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600
            )
            os.ftruncate(self._fd, self._nbytes)
            self._mm = mmap.mmap(
                self._fd,
                self._nbytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            self.buffer: Optional[torch.Tensor] = torch.frombuffer(
                self._mm, dtype=dtype
            ).view(num_tokens, num_layers, topk_size)
        else:
            self.buffer = torch.empty(
                (num_tokens, num_layers, topk_size), dtype=dtype, device="cpu"
            )

        self_ref = weakref.ref(self)
        atexit.register(lambda: (obj := self_ref()) is not None and obj.destroy())
        logger.info(
            "NvmeMmapHostCache[%s] mapped sparse NVMe file %s: shape=(%d, %d, %d), "
            "virtual_size=%.2f GB, initial_disk_bytes=0",
            self.name,
            self._path,
            num_tokens,
            num_layers,
            topk_size,
            self._nbytes / _GB,
        )

    def _count_op(self, op: str, started: float) -> None:
        """Count a call of ``op`` that began at ``started``, and log the counts
        from time to time: these calls run between the engine's forwards."""
        now = time.monotonic()
        self._op_secs[op] += now - started
        self._op_calls[op] += 1
        if now - self._ops_logged_at >= _HOLD_LOG_INTERVAL_SECS:
            self._ops_logged_at = now
            logger.info(
                "NvmeMmapHostCache[%s] has spent %s",
                self.name,
                ", ".join(
                    f"{secs:.1f} s in {self._op_calls[op]} {op}"
                    for op, secs in self._op_secs.items()
                ),
            )

    def write_rows(self, out_cache_loc: torch.Tensor, topk: torch.Tensor) -> None:
        if self.buffer is None or out_cache_loc.numel() == 0:
            return
        started = time.monotonic()
        self.buffer[out_cache_loc] = topk
        self._count_op("write_rows", started)
        self._written_bytes_since_evict += topk.numel() * topk.element_size()
        if (
            self._evict_interval_bytes > 0
            and self._written_bytes_since_evict >= self._evict_interval_bytes
        ):
            self.evict_page_cache()

    def read_rows(self, cache_pool_idx: torch.Tensor) -> torch.Tensor:
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        started = time.monotonic()
        out = self.buffer.index_select(0, cache_pool_idx)
        self._count_op("read_rows", started)
        return out

    def hold_rows(self, cache_pool_idx: torch.Tensor) -> str:
        """Copy the stored rows of ``cache_pool_idx`` to a file of their own, next
        to the cache's, and return it; the caller removes the file."""
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        if self._held_dir is None:
            self._held_dir = tempfile.mkdtemp(
                prefix=f"{self._path.stem}_held_", dir=self._path.parent
            )
        self._num_held_files += 1
        path = os.path.join(self._held_dir, f"{self._num_held_files}.rows")
        started = time.monotonic()
        with open(path, "wb") as f:
            for start in range(0, cache_pool_idx.numel(), _GATHER_ROWS):
                span = cache_pool_idx[start : start + _GATHER_ROWS]
                f.write(self.buffer.index_select(0, span).numpy())
        # The copy runs in the scheduler, once per retracted request and, with
        # routed-experts forcing, once per finished request of a session.
        now = time.monotonic()
        self._num_held_rows += cache_pool_idx.numel()
        self._hold_secs += now - started
        if now - self._hold_logged_at >= _HOLD_LOG_INTERVAL_SECS:
            self._hold_logged_at = now
            logger.info(
                "NvmeMmapHostCache[%s] has held %d rows (%.2f GB) in %d files, "
                "in %.1f s",
                self.name,
                self._num_held_rows,
                self._num_held_rows * (self._nbytes // max(self.num_tokens, 1)) / _GB,
                self._num_held_files,
                self._hold_secs,
            )
        return path

    def read_held_rows(
        self, path: str, offset: int, count: int, out: torch.Tensor
    ) -> None:
        """Read rows ``[offset, offset + count)`` of a ``hold_rows`` file into
        ``out``, as ``read_rows`` returns them."""
        started = time.monotonic()
        row_bytes = self.num_layers * self.topk_size * out.element_size()
        with open(path, "rb") as f:
            f.seek(offset * row_bytes)
            if f.readinto(out[:count].numpy()) != count * row_bytes:
                raise ValueError(f"{path} holds fewer than {offset + count} rows")
        self._count_op("read_held_rows", started)

    def evict_page_cache(self) -> None:
        self._written_bytes_since_evict = 0
        if self._fd < 0 or self._mm is None or self._nbytes <= 0:
            return
        started = time.monotonic()
        os.fdatasync(self._fd)
        self._mm.madvise(mmap.MADV_DONTNEED)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(self._fd, 0, self._nbytes, os.POSIX_FADV_DONTNEED)
        self._count_op("evict_page_cache", started)

    def on_flush_cache(self) -> None:
        self._written_bytes_since_evict = 0
        if self._fd < 0 or self._mm is None or self._nbytes <= 0:
            return
        _punch_hole_keep_size(self._fd, self._nbytes)
        self._mm.madvise(mmap.MADV_DONTNEED)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(self._fd, 0, self._nbytes, os.POSIX_FADV_DONTNEED)

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self.buffer = None
        if self._held_dir is not None:
            shutil.rmtree(self._held_dir, ignore_errors=True)
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass
        if self._fd >= 0 and self._nbytes > 0:
            _punch_hole_keep_size(self._fd, self._nbytes)
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def _load_indexer_ef():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "indexer_ef",
        cuda_files=["deepseek_v4/indexer_ef.cuh"],
        cuda_wrappers=[
            ("pack", "pack_indexer_ef"),
            ("unpack_device", "unpack_indexer_ef"),
        ],
        cpp_files=["deepseek_v4/indexer_ef.h"],
        cpp_wrappers=[("check", "indexer_ef::check")],
    )


class _EliasFanoHostCache(NvmeMmapHostCache):
    """Keep only the D2H payload and mmap packed. The scheduler hands the rows
    out packed: the device unpacks those it forces, and the encoder those a
    request returns, so SGIT still receives sorted int32 rows."""

    # A fixed 512-byte low plane and 192-byte select bitmap, addressed in
    # int32 words to keep the same scatter/gather width as the plain cache.
    WORDS = (512 + 192) // 4

    def __init__(self, num_tokens: int, num_layers: int, codec):
        self._codec = codec
        super().__init__(num_tokens, num_layers, self.WORDS, "indexer_topk_ef")

    def pack_rows(self, rows: torch.Tensor) -> torch.Tensor:
        # Unsigned sort puts negative padding last without reserving a valid
        # int32 key. The kernel undoes the sign flip and normalizes padding.
        keys = (rows ^ torch.iinfo(torch.int32).min).sort(dim=-1).values
        packed = rows.new_empty((*rows.shape[:-1], self.WORDS))
        if rows.numel():
            self._codec.pack(keys.view(-1, 512), packed.view(-1, self.WORDS))
        return packed


class IndexerTopkCapturer(BaseTopkCapturer):
    # The Elias-Fano codec when rows are stored packed.
    _ef = None

    def __init__(
        self,
        num_tokens: int,
        num_indexer_layers: int,
        index_topk: int,
        max_running_requests: int,
        device: str,
        use_ef: bool = False,
    ):
        self.num_indexer_layers = num_indexer_layers
        self.index_topk = index_topk
        self.sort_rows = (
            getattr(get_exec().features, "indexer_topk_encoding", "base64_int32")
            == ZSTD
        )

        draft_tokens = get_spec().speculative_num_draft_tokens or 1
        chunked = get_schedule().chunked_prefill_size or 0
        max_batch_size = max(
            max_prefill_buffer_tokens(),
            chunked,
            max_running_requests * draft_tokens,
        )

        # Every attention-TP rank attends the same top-k, by rank 0's broadcast or by
        # scoring a replicated indexer identically; only the scheduler I/O rank's
        # rows reach the client, so only it keeps device/host capture buffers.
        keeps_rows = is_scheduler_io_rank()
        # Every rank unpacks the forced rows it receives.
        if use_ef and self.sort_rows:
            self._ef = _load_indexer_ef()
        nvme_host_cache = None
        if keeps_rows:
            if self._ef is not None:
                nvme_host_cache = _EliasFanoHostCache(
                    num_tokens, num_indexer_layers, self._ef
                )
                # Built now: the processes that encode this rank's rows load it
                # at their first request.
                load_ef_unpack()
            else:
                nvme_host_cache = NvmeMmapHostCache(
                    num_tokens, num_indexer_layers, index_topk, "indexer_topk"
                )
        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=self.num_indexer_layers,
            topk_size=self.index_topk,
            device=device,
            name="indexer_topk",
            allocate_host_cache=False,
            allocate_device_cache=keeps_rows,
            host_cache=nvme_host_cache,
        )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        if self.device_cache is None:
            return
        super().capture(layer_id, topk_indices)

    def hold(self, slots: torch.Tensor) -> FileRows:
        """The stored rows of ``slots`` in a file of their own, removed with the
        last reference to them."""
        cache = self.host_cache
        return FileRows.of_file(
            cache.hold_rows(slots),
            dtype=cache.buffer.numpy().dtype,
            shape=(slots.numel(), cache.num_layers, cache.topk_size),
        )

    @property
    def stored_topk_size(self) -> int:
        """Columns of a row as the host cache stores it."""
        return self.index_topk if self._ef is None else _EliasFanoHostCache.WORDS

    def read_held(
        self, spans: Sequence[tuple[str, int, int]], *, pin_memory: bool = False
    ) -> torch.Tensor:
        """The rows of the ``(file, first row, rows)`` spans of ``hold`` files, in
        order, as the host cache stores them: ``unpack_held`` takes them on the
        device."""
        num_rows = sum(count for _, _, count in spans)
        rows = torch.empty(
            (num_rows, self.num_indexer_layers, self.stored_topk_size),
            dtype=torch.int32,
            pin_memory=pin_memory,
        )
        filled = 0
        for path, offset, count in spans:
            self.host_cache.read_held_rows(
                path, offset, count, out=rows[filled : filled + count]
            )
            filled += count
        if self._ef is not None and num_rows:
            # The device unpack cannot raise on a missing or corrupt row.
            self._ef.check(rows.view(-1, rows.shape[-1]))
        return rows

    def unpack_held(self, stored: torch.Tensor) -> torch.Tensor:
        """``read_held`` rows on the device as their ``[rows, layers, topk]``
        top-k."""
        if self._ef is None:
            return stored
        topk = stored.new_empty((*stored.shape[:-1], self.index_topk))
        if stored.numel():
            self._ef.unpack_device(
                stored.view(-1, stored.shape[-1]), topk.view(-1, self.index_topk)
            )
        return topk

    def snapshot_on_retract(self, req: "Req", *, req_to_token: torch.Tensor) -> None:
        """Hold the rows a retracted request captured past its held rows, so that it
        returns the rows of the forwards that produced its tokens rather than those
        of the re-prefill, which attends its own top-k.

        Not where forcing holds the rows: that re-prefill attends them, and so
        captures them again. Runs before the request releases its KV slots, which
        index the host cache.
        """
        if not req.return_indexer_topk or not self.has_host_cache:
            return
        if forces_indexer_topk(req):
            return
        if not req.kv.holds_kv or not req.output_ids:
            return
        # Skip the last kept token's row: under overlap scheduling its forward may
        # still be in flight, with its capture not written yet.
        end = min(
            req.kv.kv_committed_len, len(req.origin_input_ids) + len(req.output_ids) - 1
        )
        held = req.held_indexer_topk
        start = req.routed_experts_start_len if held is None else held.end
        if end <= start:
            return
        slots = req_to_token[req.kv.req_pool_idx, start:end].to("cpu", torch.int64)
        if held is None:
            held = req.held_indexer_topk = HeldIndexerRows(start)
        held.extend(self.host_cache.hold_rows(slots), end - start)

    def get_topk(
        self,
        req_pool_idx: int,
        seqlen: int,
        req_to_token_pool: ReqToTokenPool,
        start_len: int = 0,
        held: Optional[HeldIndexerRows] = None,
    ) -> torch.Tensor:
        """Rows ``[start_len, seqlen - 1)``: those of ``held``, which starts at
        ``start_len``, then the live rows past its end.

        As the host cache stores them: ``unpack_indexer_rows`` takes Elias-Fano
        rows where they are encoded.
        """
        split = start_len
        if held is not None:
            split = max(start_len, min(held.end, seqlen - 1))
        live = super().get_topk(req_pool_idx, seqlen, req_to_token_pool, split)
        if split == start_len:
            return self._as_sent(live)
        num_held = split - start_len
        rows = live.new_empty((num_held + live.shape[0], *live.shape[1:]))
        filled = 0
        for path, offset, count in held.spans(start_len, split):
            self.host_cache.read_held_rows(
                path, offset, count, out=rows[filled : filled + count]
            )
            filled += count
        if filled != num_held:
            raise ValueError(f"held rows cover {filled} of {num_held} positions")
        rows[num_held:] = live
        return self._as_sent(rows)

    def _as_sent(self, rows: torch.Tensor) -> torch.Tensor:
        """Elias-Fano words leave as ``uint32``, which tells them from top-k rows."""
        return rows if self._ef is None else rows.view(torch.uint32)

    def _canonicalize_rows(self, slice_gpu: torch.Tensor) -> torch.Tensor:
        if isinstance(self.host_cache, _EliasFanoHostCache):
            return self.host_cache.pack_rows(slice_gpu)
        if not self.sort_rows or slice_gpu.numel() == 0:
            return slice_gpu
        pad = torch.iinfo(torch.int32).max
        masked = slice_gpu.masked_fill(slice_gpu < 0, pad)
        ordered = torch.sort(masked, dim=-1).values
        return ordered.masked_fill_(ordered == pad, -1)


def get_global_indexer_capturer() -> Optional[IndexerTopkCapturer]:
    return get_resources().indexer_capturer


def set_global_indexer_capturer(capturer: Optional[IndexerTopkCapturer]):
    get_resources().indexer_capturer = capturer


def destroy_global_indexer_capturer():
    if (capturer := get_resources().indexer_capturer) is not None:
        capturer.destroy()
    get_resources().indexer_capturer = None


def maybe_capture_indexer_topk(
    layer_id: int, topk_indices: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Capture topk for layer_id if a capturer is set; pass through unchanged."""
    if topk_indices is None:
        return None
    if (cap := get_global_indexer_capturer()) is not None:
        cap.capture(layer_id=layer_id, topk_indices=topk_indices)
    return topk_indices


def extract_indexer_topk_from_meta_info(data):
    indexer_topk_b64 = data["meta_info"].get("indexer_topk", None)
    if indexer_topk_b64 is None:
        return None
    if is_zstd_indexer_topk(indexer_topk_b64):
        return decode_indexer_topk(indexer_topk_b64).reshape(-1)
    return np.frombuffer(
        pybase64.b64decode(indexer_topk_b64.encode("utf-8")), dtype=np.int32
    )


def create_indexer_capturer(
    *,
    model_config: ModelConfig,
    num_tokens: int,
    max_running_requests: int,
    device: str,
) -> Optional[IndexerTopkCapturer]:
    enable = get_exec().features.enable_return_indexer_topk
    if enable and device != "cuda" and device != "npu":
        logger.warning(
            "indexer-topk capture is not wired for %s backend. Disabling capturer.",
            device,
        )
        return None

    hf_text_config = model_config.hf_text_config
    num_indexer_layers = get_num_indexer_layers(hf_text_config)
    index_topk = getattr(hf_text_config, "index_topk", 0)
    # DSV4 captures request-local indices, not physical KV pool addresses.
    # The pool can have many more than 256K slots.
    use_ef = (
        enable
        and device == "cuda"
        and torch.version.cuda is not None
        and is_deepseek_v4(hf_text_config)
        and index_topk == 512
        and 0 < model_config.context_len <= 262144
    )
    return _create_indexer_capturer_raw(
        enable=enable,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        num_tokens=num_tokens,
        max_running_requests=max_running_requests,
        device=device,
        use_ef=use_ef,
    )


def _create_indexer_capturer_raw(
    enable: bool,
    num_indexer_layers: int,
    index_topk: int,
    num_tokens: int,
    max_running_requests: int,
    device: str,
    use_ef: bool = False,
) -> Optional[IndexerTopkCapturer]:
    if not enable:
        return None
    if num_indexer_layers <= 0:
        logger.warning("No indexer layers found, IndexerTopkCapturer disabled")
        return None
    if index_topk <= 0:
        logger.warning(
            "Invalid index_topk=%s, IndexerTopkCapturer disabled", index_topk
        )
        return None
    return IndexerTopkCapturer(
        num_tokens=num_tokens,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        max_running_requests=max_running_requests,
        device=device,
        use_ef=use_ef,
    )
