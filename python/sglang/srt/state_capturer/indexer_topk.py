import atexit
import ctypes
import logging
import mmap
import os
import weakref
from pathlib import Path
from typing import Optional

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import (
    ModelConfig,
    get_num_indexer_layers,
    is_deepseek_v4,
)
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
)

logger = logging.getLogger(__name__)

_FALLOC_FL_KEEP_SIZE = 0x01
_FALLOC_FL_PUNCH_HOLE = 0x02
_DEFAULT_NVME_EVICT_BYTES = 2 * _GB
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

    def write_rows(self, out_cache_loc: torch.Tensor, topk: torch.Tensor) -> None:
        if self.buffer is None or out_cache_loc.numel() == 0:
            return
        self.buffer[out_cache_loc] = topk
        self._written_bytes_since_evict += topk.numel() * topk.element_size()
        if (
            self._evict_interval_bytes > 0
            and self._written_bytes_since_evict >= self._evict_interval_bytes
        ):
            self.evict_page_cache()

    def read_rows(self, cache_pool_idx: torch.Tensor) -> torch.Tensor:
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        out = self.buffer[cache_pool_idx]
        if (
            out.numel() > 0
            and out.untyped_storage().data_ptr()
            == self.buffer.untyped_storage().data_ptr()
        ):
            out = out.clone()
        return out

    def evict_page_cache(self) -> None:
        self._written_bytes_since_evict = 0
        if self._fd < 0 or self._mm is None or self._nbytes <= 0:
            return
        os.fdatasync(self._fd)
        self._mm.madvise(mmap.MADV_DONTNEED)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(self._fd, 0, self._nbytes, os.POSIX_FADV_DONTNEED)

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


class _EliasFanoHostCache(NvmeMmapHostCache):
    """Keep only the D2H payload and mmap packed. SGIT still receives sorted int32 rows."""

    # A fixed 512-byte low plane and 192-byte select bitmap, addressed in
    # int32 words to keep the same scatter/gather width as the plain cache.
    WORDS = (512 + 192) // 4

    def __init__(self, num_tokens: int, num_layers: int):
        from sglang.kernels.jit.utils import load_jit

        self._codec = load_jit(
            "indexer_ef",
            cuda_files=["deepseek_v4/indexer_ef.cuh"],
            cuda_wrappers=[("pack", "pack_indexer_ef")],
            cpp_files=["deepseek_v4/indexer_ef.h"],
            cpp_wrappers=[("unpack", "indexer_ef::unpack")],
        )
        super().__init__(num_tokens, num_layers, self.WORDS, "indexer_topk_ef")

    def pack_rows(self, rows: torch.Tensor) -> torch.Tensor:
        # Unsigned sort puts negative padding last without reserving a valid
        # int32 key. The kernel undoes the sign flip and normalizes padding.
        keys = (rows ^ torch.iinfo(torch.int32).min).sort(dim=-1).values
        packed = rows.new_empty((*rows.shape[:-1], self.WORDS))
        if rows.numel():
            self._codec.pack(keys.view(-1, 512), packed.view(-1, self.WORDS))
        return packed

    def read_rows(self, cache_pool_idx: torch.Tensor) -> torch.Tensor:
        assert self.buffer is not None, "NvmeMmapHostCache has been destroyed"
        # A full 256K response already needs 4 GiB for the int32 result.
        # Gather at most 44 MiB of packed rows at a time for eight layers.
        count = cache_pool_idx.numel()
        rows = self.buffer.new_empty((count, self.num_layers, 512))
        chunk = 8192
        for start in range(0, count, chunk):
            span = slice(start, start + chunk)
            packed = self.buffer.index_select(0, cache_pool_idx[span])
            self._codec.unpack(packed.view(-1, self.WORDS), rows[span].view(-1, 512))
            del packed
        return rows


class IndexerTopkCapturer(BaseTopkCapturer):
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
        nvme_host_cache = None
        if keeps_rows:
            if use_ef and self.sort_rows:
                nvme_host_cache = _EliasFanoHostCache(num_tokens, num_indexer_layers)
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
