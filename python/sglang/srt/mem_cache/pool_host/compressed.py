"""Compressed HiCache host pools (``SGLANG_HICACHE_COMPRESS=kv[,idx]``; format, tables and sizing in
``sglang.srt.mem_cache.hicache_compress``, the shared interface in c4/INTERFACE.md v1).

- ``CompressedMHATokenToKVPoolHost``: the FP8 KV host pool as one fixed-size slot per host page (header + entropy
  coded blocks) plus a pool of spill tails. The radix tree, the host allocator (token slots, page aligned), eviction
  and the HiCache counters are unchanged: a page is still ``page_size`` token slots, only its bytes are fewer.
- ``CompressedQSAIndexerPoolHost``: the FP8 QSA indexer host pool the same way; it rides the KV host indices.
- Write-back: one encoder launch per op writes slots (and tails) straight to pinned host memory
  (``sglang.kernels.ops.kvcache.hicache_compress_encode``). Load-back: the decoder of
  ``sglang.kernels.ops.kvcache.hicache_compress_load`` (C4b).
- Lossless whatever the data: a page that does not fit its slot is stored raw, its first ``payload`` bytes in the slot
  and the rest in a tail reserved when its host page was allocated. ``TailBook`` reserves one KV tail (and one indexer
  tail) per page in ``alloc``; too few free tails make ``alloc`` return None, the stock "host full" path (the tree
  waits for in-flight write-backs and retries, else drops the subtree: a later miss, never a wrong page). When a
  write-back completes (its own event), pages that fit give their tails back; spilled pages keep them until ``free``.
- Not supported (refused at construction): L3 storage pages, layouts other than ``page_first``, io backends other
  than ``kernel``, non-FP8 or non-(13 layers x 512 B) KV, non-2048 B indexer rows.
"""

from __future__ import annotations

import collections
import logging
from typing import Optional, Sequence

import numpy as np
import torch

from sglang.srt.mem_cache import hicache_compress as hc
from sglang.srt.mem_cache.device_pool_info import MHABufferInfo
from sglang.srt.mem_cache.pool_host.base import host_memory_budget_bytes, synchronized
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS, _cuda_host_unregister
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost, _is_cuda
from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost

logger = logging.getLogger(__name__)

_logged: set = set()


def log_once(key: str, fmt: str, *args) -> None:
    if key in _logged:
        return
    _logged.add(key)
    logger.info("HICACHE_COMPRESS %s: " + fmt, key, *args)


class Codec:
    """One pool's code tables on the GPU (immutable): ``enc`` [G * 256] int32 (code | len << 16, the encoder),
    ``lut`` [G][2^LMAX] int16 storage of uint16 ``sym | len << 8`` (the decoder), ``grp`` uint8 channel groups."""

    def __init__(self, lens: np.ndarray, grp: np.ndarray, table_tag: int, device):
        enc, lut = hc.build_codes(lens)
        self.enc = torch.from_numpy(enc.view(np.int32).reshape(-1).copy()).to(device)
        self.lut = torch.from_numpy(lut.view(np.int16).copy()).to(device)
        self.grp = torch.from_numpy(np.ascontiguousarray(grp, dtype=np.uint8)).to(device)
        self.table_tag = table_tag


class TailBook:
    """Spill tails of the compressed host pools, reserved per host page (see the module docstring).

    Per kind (KV, indexer): ``of_page[page]`` = the tail an allocated page owns (-1: none), ``owner[tail]`` its page,
    ``ref[tail]`` = in-flight write-backs that may spill into it, ``inflight[page]`` = in-flight write-backs of the page.
    A tail is free exactly when it has no owner and no in-flight reference; it is pushed back on the transition to that
    state (``release_pages``, or a write-back completing). A page drops its tail when its last in-flight write-back
    completes and its header says the page fit; a spilled page keeps it until ``release_pages``. ``reserve`` is all or
    nothing over the kinds."""

    def __init__(self, page_num: int):
        self.page_num = page_num
        self.kinds: dict[str, dict] = {}
        self.pending: collections.deque = collections.deque()
        self.stats = collections.Counter()

    def add_kind(self, kind: str, n_tail: int, spilled_fn, used_fn=None) -> None:
        self.kinds[kind] = {
            "used": used_fn,
            "free": np.arange(n_tail - 1, -1, -1, dtype=np.int32),  # stack; top at the end
            "top": n_tail,
            "n": n_tail,
            "of_page": np.full(self.page_num, -1, dtype=np.int32),
            "owner": np.full(n_tail, -1, dtype=np.int64),
            "ref": np.zeros(n_tail, dtype=np.int32),
            "inflight": np.zeros(self.page_num, dtype=np.int32),
            "spilled": spilled_fn,
        }

    def clear(self) -> None:
        for kind, k in list(self.kinds.items()):
            self.add_kind(kind, k["n"], k["spilled"], k["used"])
        self.pending.clear()

    def free_tails(self, kind: str) -> int:
        return self.kinds[kind]["top"]

    @staticmethod
    def _push(k: dict, tails: np.ndarray) -> None:
        if tails.size:
            k["free"][k["top"] : k["top"] + tails.size] = tails
            k["top"] += tails.size

    @staticmethod
    def _take(k: dict, pages: np.ndarray) -> None:
        n = pages.size
        k["top"] -= n
        tails = k["free"][k["top"] : k["top"] + n]
        k["of_page"][pages] = tails
        k["owner"][tails] = pages

    def reserve(self, pages: np.ndarray) -> bool:
        n = pages.size
        if any(k["top"] < n for k in self.kinds.values()):
            self.poll()
            if any(k["top"] < n for k in self.kinds.values()):
                self.stats["refused"] += 1
                return False
        for k in self.kinds.values():
            self._take(k, pages)
        self.stats["reserved_pages"] += n
        return True

    def release_pages(self, pages: np.ndarray) -> None:
        for k in self.kinds.values():
            tails = k["of_page"][pages]
            tails = tails[tails >= 0]
            k["of_page"][pages] = -1
            k["owner"][tails] = -1
            # In flight: the write-back may still spill into it; it returns when that write-back completes.
            self._push(k, tails[k["ref"][tails] == 0])

    def tails_for(self, kind: str, pages: np.ndarray) -> np.ndarray:
        k = self.kinds[kind]
        missing = pages[k["of_page"][pages] < 0]
        if missing.size:
            # A page written back without an alloc of this pool (none known); reserve now or fail loudly.
            if k["top"] < missing.size:
                self.poll()
            if k["top"] < missing.size:
                raise RuntimeError(f"HICACHE_COMPRESS: no {kind} spill tails for {missing.size} unreserved pages")
            self._take(k, missing)
        return k["of_page"][pages].copy()

    def on_backup(self, kind: str, pages: np.ndarray, tails: np.ndarray, event) -> None:
        k = self.kinds[kind]
        np.add.at(k["inflight"], pages, 1)
        np.add.at(k["ref"], tails, 1)
        self.pending.append((event, kind, pages, tails))

    def poll(self) -> None:
        while self.pending and self.pending[0][0].query():
            _, kind, pages, tails = self.pending.popleft()
            k = self.kinds[kind]
            np.subtract.at(k["inflight"], pages, 1)
            np.subtract.at(k["ref"], tails, 1)
            # The page's last write-back is done: its header is final. A page that fit lets its tail go.
            settled = pages[(k["inflight"][pages] == 0) & (k["of_page"][pages] >= 0)]
            spilled = k["spilled"](settled) if settled.size else np.zeros(0, dtype=bool)
            dropped = k["of_page"][settled[~spilled]]
            k["of_page"][settled[~spilled]] = -1
            k["owner"][dropped] = -1
            cand = np.unique(np.concatenate([tails, dropped]))
            self._push(k, cand[(k["owner"][cand] == -1) & (k["ref"][cand] == 0)])
            self.stats[f"{kind}_spilled_pages"] += int(spilled.sum())
            self.stats[f"{kind}_pages"] += int(pages.size)
            if k["used"] is not None and (~spilled).any():
                fit = settled[~spilled]
                self.stats[f"{kind}_fit_pages"] += int(fit.size)
                self.stats[f"{kind}_fit_bytes"] += int(k["used"](fit).sum())


class RuntimeTables:
    """``SGLANG_HICACHE_COMPRESS_TABLES=runtime``: the pools start on ``hc.bootstrap_tables()`` (every page stored raw,
    i.e. spilled), the write-backs accumulate per-channel byte histograms of the device rows they back up (GPU), and
    once ``hc.RUNTIME_PAGES`` (2048) KV pages were seen the tables are built (CPU, once) and installed in every pool; pages
    written before keep decoding as raw. No table file and no state carried across servers."""

    MAX_PAGES_PER_OP = 256  # bounds the histogram temporaries (~64 MB per layer buffer)

    def __init__(self, device, with_idx: bool):
        self.device = device
        self.hk = torch.zeros(hc.KV_LAYERS * hc.KV_ROW * 256, dtype=torch.int64, device=device)
        self.hv = torch.zeros_like(self.hk)
        self.hi = torch.zeros(hc.IDX_LAYERS * hc.IDX_D * 256, dtype=torch.int64, device=device) if with_idx else None
        self.kv_pages = self.idx_pages = 0
        self.done = False
        self.pools: list = []
        self.retired: list = []  # codecs in-flight kernels may still read

    def observe_kv(self, k_bufs, v_bufs, dev_tok: torch.Tensor) -> None:
        dev_tok = dev_tok[: self.MAX_PAGES_PER_OP]
        rows = (dev_tok[:, None] + torch.arange(hc.KV_PAGE, device=self.device)).reshape(-1)
        chan = torch.arange(hc.KV_ROW, device=self.device) * 256
        n = hc.KV_ROW * 256
        for layer in range(hc.KV_LAYERS):
            for bufs, h in ((k_bufs, self.hk), (v_bufs, self.hv)):
                x = bufs[layer].view(torch.uint8)[rows].reshape(-1, hc.KV_ROW).long() + chan
                h[layer * n : (layer + 1) * n] += torch.bincount(x.reshape(-1), minlength=n)
        self.kv_pages += int(dev_tok.numel())

    def observe_idx(self, bufs, dev_page: torch.Tensor) -> None:
        dev_page = dev_page[: self.MAX_PAGES_PER_OP]
        n = hc.IDX_D * 256
        chan = torch.arange(hc.IDX_D, device=self.device) * 256
        for layer in range(hc.IDX_LAYERS):
            x = bufs[layer][dev_page].reshape(-1, hc.IDX_D).long() + chan
            self.hi[layer * n : (layer + 1) * n] += torch.bincount(x.reshape(-1), minlength=n)
        self.idx_pages += int(dev_page.numel())

    def ready(self) -> bool:
        return (not self.done and self.kv_pages >= hc.RUNTIME_PAGES
                and (self.hi is None or self.idx_pages >= hc.RUNTIME_PAGES // 2))

    def build(self) -> None:
        import time

        t0 = time.time()
        HK = self.hk.view(-1, 256).cpu().numpy()
        HV = self.hv.view(-1, 256).cpu().numpy()
        HI = self.hi.view(-1, 256).cpu().numpy() if self.hi is not None else None
        tables = hc.tables_from_hist(HK, HV, HI, {"source": "runtime", "kv_pages": self.kv_pages,
                                                  "idx_pages": self.idx_pages})
        for pool in self.pools:
            self.retired.append(pool.codec)
            pool.install_tables(tables)
        self.done = True
        self.hk = self.hv = self.hi = None
        logger.info("HICACHE_COMPRESS runtime tables: table_id %016x from %d KV / %d indexer pages in %.2f s; bits %s",
                    tables.table_id, tables.meta["kv_pages"], tables.meta["idx_pages"], time.time() - t0,
                    {k: v for k, v in tables.meta.items() if k.startswith("bits")})


def _alloc_pinned(nbytes: int, device: str, pin_memory: bool, allocator, transfer_device) -> torch.Tensor:
    alloc_func = ALLOC_MEMORY_FUNCS[transfer_device.type]
    return alloc_func((nbytes,), dtype=torch.uint8, device=device, pin_memory=pin_memory, allocator=allocator)


def _upload(values: np.ndarray, dtype, device) -> torch.Tensor:
    """Small per-op index arrays: a pinned copy enqueued on the current stream (no host wait)."""
    return torch.from_numpy(np.ascontiguousarray(values)).to(dtype).pin_memory().to(device, non_blocking=True)


class CompressedMHATokenToKVPoolHost(MHATokenToKVPoolHost):
    hdr_bytes = hc.HDR_BYTES

    def __init__(
        self,
        buffer_info: MHABufferInfo,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
        draft_buffer_infos: Sequence[MHABufferInfo] = (),
        write_back_staging=None,
        pool_label: str = "kv",
        host_token_capacity: int | None = None,
        tables: Optional[hc.Tables] = None,
        tail_pages: Optional[int] = None,
    ):
        info = buffer_info
        if layout != "page_first":
            raise NotImplementedError(f"{hc.ENV}: the compressed KV host pool needs the page_first layout, got {layout!r}")
        if not (_is_cuda and pin_memory and info.device.type == "cuda"):
            raise NotImplementedError(f"{hc.ENV}: the compressed KV host pool needs CUDA and pinned host memory")
        if info.transfer_buffers is not None or info.scales is not None:
            raise NotImplementedError(f"{hc.ENV}: needs plain FP8 device rows")
        layers = len(info.buffers.k) + len(draft_buffer_infos)
        row = info.head_num * info.head_dim * info.dtype.itemsize
        if (info.dtype.itemsize, row, info.v_head_dim, layers, page_size) != (1, hc.KV_ROW, info.head_dim, hc.KV_LAYERS, hc.KV_PAGE):
            raise NotImplementedError(
                f"{hc.ENV}: tables and kernels are built for FP8 KV of {hc.KV_LAYERS} layers x {hc.KV_ROW} B rows, page "
                f"{hc.KV_PAGE}; got itemsize {info.dtype.itemsize}, row {row} B, {layers} layers, page {page_size}"
            )
        if host_token_capacity is None:
            raise ValueError(f"{hc.ENV}: the compressed KV host pool is sized by its caller (host_token_capacity)")
        self.tables = tables or hc.load_tables()
        self.geom = hc.kv_geometry()
        self.n_tail = tail_pages or hc.TAIL_PAGES
        self.slots = self.tails = None
        self.book = None
        self._ops = 0
        super().__init__(
            buffer_info,
            host_to_device_ratio,
            host_size,
            page_size,
            layout,
            pin_memory,
            device,
            allocator_type,
            device_capacity_tokens=device_capacity_tokens,
            start_layer=start_layer,
            end_layer=end_layer,
            draft_buffer_infos=draft_buffer_infos,
            write_back_staging=None,
            pool_label=pool_label,
            host_token_capacity=host_token_capacity,
        )

    # ------------------------------------------------------------ geometry / buffers
    @property
    def slot_bytes(self) -> int:
        return self.geom.slot

    @property
    def payload_bytes(self) -> int:
        return self.geom.payload

    @property
    def tail_stride(self) -> int:
        return self.geom.tail_stride

    @property
    def raw_page_bytes(self) -> int:
        return self.geom.raw

    def get_size_per_token(self):
        # Host bytes per token slot (the slot only; tails are a fixed pool).
        return self.geom.slot // hc.KV_PAGE

    def _allocate_host_buffer(self) -> None:
        self.token_stride_size = self.head_num * self.head_dim * self.dtype.itemsize
        self.layout_dim = self.token_stride_size * self.layer_num
        slot_bytes = self.page_num * self.geom.slot
        tail_bytes = self.n_tail * self.geom.tail_stride
        requested = slot_bytes + tail_bytes + 2 * hc.BUFFER_PAD
        available = host_memory_budget_bytes(requested)
        if requested > available:
            raise ValueError(
                f"Not enough host memory available. Requesting {requested / 1e9:.2f} GB but only have "
                f"{available / 1e9:.2f} GB free. Please reduce the size of the hierarchical cache."
            )
        self._slots_flat = _alloc_pinned(slot_bytes + hc.BUFFER_PAD, self.device, self.pin_memory, self.allocator, self._transfer_device)
        self._tails_flat = _alloc_pinned(tail_bytes + hc.BUFFER_PAD, self.device, self.pin_memory, self.allocator, self._transfer_device)
        self.slots = self._slots_flat[:slot_bytes].view(self.page_num, self.geom.slot)
        self.tails = self._tails_flat[:tail_bytes].view(self.n_tail, self.geom.tail_stride)
        self._slot_words = self._slots_flat[:slot_bytes].view(torch.int32).view(self.page_num, self.geom.slot // 4).numpy()
        self.kv_buffer = [self._slots_flat, self._tails_flat]  # what destroy() unregisters
        self.fd = getattr(self.allocator, "fd", None)
        self.book = TailBook(self.page_num)
        self.book.add_kind("kv", self.n_tail, self.spilled_pages, self.used_bytes)
        logger.info(
            "Allocating %s compressed hierarchical KV host pool: %d pages (%d tokens), slots %.2f GB (%d B per page = "
            "%.4f of %d raw), %d spill tails %.2f GB; tables %016x; %.2f GB host memory.",
            self.pool_label,
            self.page_num,
            self.size,
            slot_bytes / 1e9,
            self.geom.slot,
            self.geom.slot / self.geom.raw,
            self.geom.raw,
            self.n_tail,
            tail_bytes / 1e9,
            self.tables.table_id,
            requested / 1e9,
        )

    def init_kv_buffer(self):
        raise NotImplementedError("the compressed KV host pool allocates its slots in _allocate_host_buffer")

    def _initialize_transfer_views(self, buffer_info, write_back_staging) -> None:
        self.element_dim = self.head_num * self.head_dim
        self._init_device_row_stride((*self.device_k_buffers, *self.device_v_buffers))
        self.can_use_jit = False
        self.load_block_quota = None
        self.k_data_refs, self.v_data_refs, self.host_kv_data_refs = [], [], []
        self.k_data_ptrs = self.v_data_ptrs = None
        self.staging_page_capacity = self.staging_token_capacity = 0
        self.staging_k_buffer = self.staging_v_buffer = self.staging_buffer = None
        # The controller keeps CPU host indices for this pool (as for the stock staged write-back).
        self.can_use_write_back_jit = True
        dev = self._transfer_device
        self.codec = Codec(self.tables.kv_lens, self.tables.kv_grp, self.tables.table_tag, dev)
        self._k_ptrs = self.device_k_data_ptrs.view(torch.int64) if self.device_k_data_ptrs.dtype == torch.uint64 else self.device_k_data_ptrs
        self._v_ptrs = self.device_v_data_ptrs.view(torch.int64) if self.device_v_data_ptrs.dtype == torch.uint64 else self.device_v_data_ptrs
        self.enc_stats = torch.zeros(4, dtype=torch.int32, device=dev)
        self._enc_ctas = hc.enc_ctas(dev)
        self.runtime = RuntimeTables(dev, with_idx=hc.IDX_ENABLED) if hc.RUNTIME else None
        if self.runtime is not None:
            self.runtime.pools.append(self)
        self._warm_up()

    def install_tables(self, tables: hc.Tables) -> None:
        self.tables = tables
        self.codec = Codec(tables.kv_lens, tables.kv_grp, tables.table_tag, self._transfer_device)

    def used_bytes(self, pages: np.ndarray) -> np.ndarray:
        # off[26] (16 B units, from the slot base) is the low half of header word 13
        return (self._slot_words[pages, 13].view(np.uint32) & 0xFFFF).astype(np.int64) * hc.ALIGN

    def _warm_up(self) -> None:
        """Build the encoder now rather than at the first eviction."""
        from sglang.kernels.ops.kvcache import hicache_compress_encode as E

        empty = torch.zeros(0, dtype=torch.int64, device=self._transfer_device)
        E.encode_kv(k_ptrs=self.device_k_data_ptrs, v_ptrs=self.device_v_data_ptrs, dev_tok=empty, host_page=empty,
                    tail_id=empty.to(torch.int32), enc=self.codec.enc, grp=self.codec.grp.view(-1), stats=self.enc_stats,
                    slots=self.slots, slot_bytes=self.geom.slot, tails=self.tails, tail_stride=self.geom.tail_stride,
                    src_stride=self.device_row_stride_bytes, table_tag=self.codec.table_tag, block_quota=self._enc_ctas)
        from sglang.kernels.ops.kvcache import hicache_compress_load

        hicache_compress_load.prebuild()  # the decoder too: not inside the first load-back
        log_once("kv_pool", "encoder and decoder built; slot %d B, tail %d B x %d, quota %d CTAs, verify %d",
                 self.geom.slot, self.geom.tail_stride, self.n_tail, self._enc_ctas, hc.VERIFY)

    @property
    def k_buffer(self):
        raise NotImplementedError("the compressed KV host pool has no raw K host buffer")

    @property
    def v_buffer(self):
        raise NotImplementedError("the compressed KV host pool has no raw V host buffer")

    def get_hybrid_pool_buffer(self):
        return [self._slots_flat, self._tails_flat]

    def spilled_pages(self, pages: np.ndarray) -> np.ndarray:
        flags = self._slot_words[pages, hc.HDR_FLAGS // 4].view(np.uint32)
        return (flags & hc.FLAG_SPILL) != 0

    # ------------------------------------------------------------ allocation
    @synchronized
    def clear(self):
        super().clear()
        if self.book is not None:
            self.book.clear()

    def _pages_of(self, indices: torch.Tensor) -> np.ndarray:
        idx = indices.cpu() if indices.is_cuda else indices
        if idx.numel() % self.page_size:
            return np.unique(idx.numpy() // self.page_size)
        return (idx[:: self.page_size] // self.page_size).numpy()

    @synchronized
    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        indices = super().alloc(need_size)
        if indices is None:
            return None
        if not self.book.reserve(self._pages_of(indices)):
            super().free(indices)
            return None
        return indices

    @synchronized
    def free(self, indices: torch.Tensor) -> int:
        n = super().free(indices)
        if n:
            self.book.release_pages(self._pages_of(indices))
            self.book.poll()
        return n

    # ------------------------------------------------------------ transfers
    def _check_transfer(self, host_indices, device_indices, io_backend) -> int:
        if io_backend != "kernel":
            raise NotImplementedError(f"{hc.ENV}: io_backend {io_backend!r}; only 'kernel' is supported")
        n = host_indices.numel()
        if n != device_indices.numel() or n % self.page_size:
            raise ValueError(f"{hc.ENV}: page-aligned transfers only ({n} host, {device_indices.numel()} device tokens)")
        return n

    @synchronized
    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
        n = self._check_transfer(host_indices, device_indices, io_backend)
        if n == 0:
            return
        from sglang.kernels.ops.kvcache import hicache_compress_encode as E

        dev = self._transfer_device
        pages = self._pages_of(host_indices)
        tails = self.book.tails_for("kv", pages)
        dev_tok = device_indices[:: self.page_size].to(dev, torch.int64, non_blocking=True).contiguous()
        if self.runtime is not None and not self.runtime.done:
            self.runtime.observe_kv(self.device_k_buffers, self.device_v_buffers, dev_tok)
        E.encode_kv(k_ptrs=self.device_k_data_ptrs, v_ptrs=self.device_v_data_ptrs, dev_tok=dev_tok,
                    host_page=_upload(pages, torch.int64, dev), tail_id=_upload(tails, torch.int32, dev),
                    enc=self.codec.enc, grp=self.codec.grp.view(-1), stats=self.enc_stats, slots=self.slots,
                    slot_bytes=self.geom.slot, tails=self.tails, tail_stride=self.geom.tail_stride,
                    src_stride=self.device_row_stride_bytes, table_tag=self.codec.table_tag, block_quota=self._enc_ctas)
        event = torch.cuda.Event()
        event.record()
        self.book.on_backup("kv", pages, tails, event)
        self._count(pages.size)
        if self.runtime is not None and self.runtime.ready():
            self.runtime.build()
        if hc.VERIFY:
            self._verify(pages, dev_tok)
        self.book.poll()

    def _count(self, pages: int) -> None:
        self._ops += 1
        self.book.stats["kv_ops"] += 1
        if self._ops & (self._ops - 1) == 0:
            s = self.book.stats
            logger.info(
                "HICACHE_COMPRESS backup: %d ops; %d pages done, %d spilled (kv), %d / %d (idx); fill of raw kv %.4f idx "
                "%.4f (pages that fit); tails free kv %d%s; refused allocs %d%s",
                self._ops, s["kv_pages"], s["kv_spilled_pages"], s["idx_spilled_pages"], s["idx_pages"],
                s["kv_fit_bytes"] / max(s["kv_fit_pages"], 1) / self.geom.raw,
                s["idx_fit_bytes"] / max(s["idx_fit_pages"], 1) / hc.idx_geometry().raw,
                self.book.free_tails("kv"),
                f", idx {self.book.free_tails('idx')}" if "idx" in self.book.kinds else "",
                s["refused"],
                f"; verify {s['verify_pages']} pages, {s['verify_bad']} differ" if hc.VERIFY else "",
            )

    def _verify(self, pages: np.ndarray, dev_tok: torch.Tensor) -> None:
        """Debug (SGLANG_HICACHE_COMPRESS_VERIFY=N): decode up to N pages of this op with the numpy reference
        decoder and compare with the device rows (synchronizes)."""
        torch.cuda.current_stream().synchronize()
        bad = 0
        for i in range(min(hc.VERIFY, pages.size)):
            tok = int(dev_tok[i])
            want = np.stack([
                np.stack([self.device_k_buffers[l][tok : tok + 64].view(torch.uint8).cpu().numpy(),
                          self.device_v_buffers[l][tok : tok + 64].view(torch.uint8).cpu().numpy()])
                for l in range(hc.KV_LAYERS)
            ]).reshape(hc.KV_BLOCKS, hc.KV_PAGE, hc.KV_ROW)
            got = hc.ref_decode_kv_page(self.slots[int(pages[i])].numpy(), self.tails.numpy(), self.tables, self.geom)
            bad += int(not np.array_equal(got, want))
        self.book.stats["verify_pages"] += min(hc.VERIFY, pages.size)
        self.book.stats["verify_bad"] += bad
        if bad:
            logger.error("HICACHE_COMPRESS verify: %d of %d pages differ", bad, min(hc.VERIFY, pages.size))

    def load_to_device_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft=False):
        self._check_transfer(host_indices, device_indices, io_backend)
        from sglang.kernels.ops.kvcache.hicache_compress_load import load_kv_layer

        load_kv_layer(self, host_indices, device_indices, layer_id, is_draft=is_draft)

    def destroy(self):
        super().destroy()  # unregisters kv_buffer = [slots, tails]

    # ------------------------------------------------------------ unsupported
    def _storage_unsupported(self):
        return NotImplementedError(f"{hc.ENV}: the compressed host pool has no flat storage (L3) pages")

    def get_data_page(self, index, flat: bool = True):
        raise self._storage_unsupported()

    def get_dummy_flat_data_page(self):
        raise self._storage_unsupported()

    def set_from_flat_data_page(self, index, data_page):
        raise self._storage_unsupported()

    def get_page_buffer_meta(self, indices):
        raise self._storage_unsupported()

    def get_split_heads_page_buffer_meta(self, indices, split_factor):
        raise self._storage_unsupported()

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return False


class CompressedQSAIndexerPoolHost(QSAIndexerPoolHost):
    """The FP8 QSA indexer host pool as compressed slots on the KV host page ids (a sidecar of the KV pool: it is
    never allocated on its own; its tails are reserved by the KV pool's alloc)."""

    hdr_bytes = hc.HDR_BYTES

    def __init__(self, device_pool, anchor_host: CompressedMHATokenToKVPoolHost, *, allocator_type: str = "default",
                 mtp_draft_device_pools=()):
        import threading

        from sglang.srt.mem_cache.pool_host.common import get_allocator_from_storage

        if not isinstance(anchor_host, CompressedMHATokenToKVPoolHost):
            raise NotImplementedError(f"{hc.ENV}=kv,idx needs the compressed KV host pool as the anchor")
        page_size = anchor_host.page_size
        ratio = device_pool.qsa_compress_ratio
        pools = (device_pool, *mtp_draft_device_pools)
        buffers = [b for pool in pools for b in pool.qsa_compressed_k_buffer_pool]
        item_bytes = buffers[0][0].nbytes * (page_size // ratio) if buffers else 0
        if len(buffers) != hc.IDX_LAYERS or item_bytes != hc.IDX_ITEM or page_size % ratio:
            raise NotImplementedError(
                f"{hc.ENV}=kv,idx: tables and kernels are built for {hc.IDX_LAYERS} indexer layers of {hc.IDX_ITEM} B "
                f"page rows (FP8 indexer); got {len(buffers)} layers of {item_bytes} B"
            )
        self.device_pool = device_pool
        self.pool_name = "qsa_indexer"
        self.layer_num = len(buffers)
        self.target_layer_num = len(device_pool.qsa_compressed_k_buffer_pool)
        self.item_bytes = item_bytes
        self.page_aligned_only = True
        self.num_host_pages = anchor_host.page_num
        self.slot_page_size = page_size
        self.page_size = page_size
        self.size = self.num_host_pages * page_size
        self.layout = anchor_host.layout
        self.device = anchor_host.device
        self.pin_memory = anchor_host.pin_memory
        self.allocator = get_allocator_from_storage(allocator_type)
        self.dtype = torch.uint8
        self.start_layer, self.end_layer = 0, self.layer_num
        self.lock = threading.RLock()
        self.device_buffers = [b.view(torch.uint8).reshape(-1, item_bytes) for b in buffers]
        self.gpu_device = self.device_buffers[0].device
        self._transfer_device = self.gpu_device
        self.device_ptrs = torch.tensor([b.data_ptr() for b in self.device_buffers], dtype=torch.uint64, device=self.gpu_device)
        self.data_refs = []
        self.data_ptrs = None
        self.can_use_jit = False
        self.can_use_write_back_jit = True  # CPU host indices, as the KV pool
        self.staging_buffer = None
        self.anchor = anchor_host
        self.tables = anchor_host.tables
        self.geom = hc.idx_geometry()
        self.n_tail = anchor_host.n_tail
        slot_bytes = self.num_host_pages * self.geom.slot
        tail_bytes = self.n_tail * self.geom.tail_stride
        requested = slot_bytes + tail_bytes + 2 * hc.BUFFER_PAD
        available = host_memory_budget_bytes(requested)
        if requested > available:
            raise ValueError(f"Not enough host memory for the compressed indexer host pool: {requested / 1e9:.2f} GB "
                             f"requested, {available / 1e9:.2f} GB free")
        self._slots_flat = _alloc_pinned(slot_bytes + hc.BUFFER_PAD, self.device, self.pin_memory, self.allocator, self.gpu_device)
        self._tails_flat = _alloc_pinned(tail_bytes + hc.BUFFER_PAD, self.device, self.pin_memory, self.allocator, self.gpu_device)
        self.slots = self._slots_flat[:slot_bytes].view(self.num_host_pages, self.geom.slot)
        self.tails = self._tails_flat[:tail_bytes].view(self.n_tail, self.geom.tail_stride)
        self._slot_words = self._slots_flat[:slot_bytes].view(torch.int32).view(self.num_host_pages, self.geom.slot // 4).numpy()
        self.kv_buffer = [self._slots_flat, self._tails_flat]
        self.codec = Codec(self.tables.idx_lens, self.tables.idx_grp, self.tables.table_tag, self.gpu_device)
        self.enc_stats = torch.zeros(4, dtype=torch.int32, device=self.gpu_device)
        self._enc_ctas = hc.enc_ctas(self.gpu_device)
        from sglang.kernels.ops.kvcache import hicache_compress_encode, hicache_compress_load

        hicache_compress_encode._jit_module()  # built at construction, not in the first write-back / load-back
        hicache_compress_load.prebuild()
        self.book = anchor_host.book
        self.book.add_kind("idx", self.n_tail, self.spilled_pages, self.used_bytes)
        self.runtime = anchor_host.runtime
        if self.runtime is not None:
            self.runtime.pools.append(self)
        self.size_per_token = self.get_size_per_token()
        self.clear()
        logger.info(
            "Allocating %.2f GB host memory for the compressed QSA indexer pool: %d pages x %d B slots (%.4f of %d raw), "
            "%d spill tails of %d B.",
            requested / 1e9, self.num_host_pages, self.geom.slot, self.geom.slot / self.geom.raw, self.geom.raw,
            self.n_tail, self.geom.tail_stride,
        )

    slot_bytes = CompressedMHATokenToKVPoolHost.slot_bytes
    payload_bytes = CompressedMHATokenToKVPoolHost.payload_bytes
    tail_stride = CompressedMHATokenToKVPoolHost.tail_stride
    raw_page_bytes = CompressedMHATokenToKVPoolHost.raw_page_bytes
    spilled_pages = CompressedMHATokenToKVPoolHost.spilled_pages

    def get_size_per_token(self):
        return self.geom.slot // self.slot_page_size

    def install_tables(self, tables: hc.Tables) -> None:
        self.tables = tables
        self.codec = Codec(tables.idx_lens, tables.idx_grp, tables.table_tag, self.gpu_device)

    def used_bytes(self, pages: np.ndarray) -> np.ndarray:
        # off[1] (16 B units) is the high half of header word 0
        return (self._slot_words[pages, 0].view(np.uint32) >> 16).astype(np.int64) * hc.ALIGN

    def get_hybrid_pool_buffer(self):
        return [self._slots_flat, self._tails_flat]

    def _pages_of(self, indices: torch.Tensor) -> np.ndarray:
        idx = indices.cpu() if indices.is_cuda else indices
        return (idx[:: self.slot_page_size] // self.slot_page_size).numpy()

    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        if io_backend != "kernel" or host_indices.numel() % self.slot_page_size:
            raise NotImplementedError(f"{hc.ENV}: page-aligned kernel transfers only for the indexer")
        from sglang.kernels.ops.kvcache import hicache_compress_encode as E

        dev = self.gpu_device
        with self.anchor.lock:
            pages = self._pages_of(host_indices)
            tails = self.book.tails_for("idx", pages)
            dev_page = device_indices.reshape(-1, self.slot_page_size)[:, 0].to(dev, torch.int64, non_blocking=True) // self.slot_page_size
            if self.runtime is not None and not self.runtime.done:
                self.runtime.observe_idx(self.device_buffers, dev_page)
            E.encode_idx(layer_ptrs=self.device_ptrs, dev_page=dev_page, host_page=_upload(pages, torch.int64, dev),
                         tail_id=_upload(tails, torch.int32, dev), enc=self.codec.enc, grp=self.codec.grp.view(-1),
                         stats=self.enc_stats, slots=self.slots, slot_bytes=self.geom.slot, tails=self.tails,
                         tail_stride=self.geom.tail_stride, item_bytes=self.item_bytes, table_tag=self.codec.table_tag,
                         block_quota=self._enc_ctas)
            event = torch.cuda.Event()
            event.record()
            self.book.on_backup("idx", pages, tails, event)

    def load_to_device_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft=False):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        from sglang.kernels.ops.kvcache.hicache_compress_load import load_idx_layer

        load_idx_layer(self, host_indices, device_indices, layer_id, is_draft=is_draft)

    def backup_tokens_from_device_all_layer(self, host_indices, device_indices):
        raise NotImplementedError(f"{hc.ENV}: the compressed indexer moves whole pages only")

    def destroy(self):
        if getattr(self, "_destroyed", False):
            return
        self._destroyed = True
        for buf in (self._slots_flat, self._tails_flat):
            if buf is not None and self.pin_memory:
                _cuda_host_unregister(buf)
        self.kv_buffer = None

    def _storage_unsupported(self):
        return NotImplementedError(f"{hc.ENV}: the compressed host pool has no flat storage (L3) pages")

    def get_data_page(self, index, flat=True):
        raise self._storage_unsupported()

    def get_dummy_flat_data_page(self):
        raise self._storage_unsupported()

    def set_from_flat_data_page(self, index, data_page):
        raise self._storage_unsupported()

    def get_page_buffer_meta(self, indices):
        raise self._storage_unsupported()

    def get_contiguous_buf_infos(self):
        raise self._storage_unsupported()

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return False
