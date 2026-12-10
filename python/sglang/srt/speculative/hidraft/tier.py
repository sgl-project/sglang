"""Dynamically page-pooled host store and GPU LRU staging cache for HiDraft.

Short-context requests (length <= spill_threshold) allocate zero host pages,
zero GPU staging slots, and perform zero PCIe writes. Long-context requests
allocate 64-token pages on demand from a fixed host-memory budget and share a
bounded pool of GPU staging groups. A request owns one contiguous logical page
range ``[lo, hi)``, so per-step allocation is O(new pages).

Host pages are reference counted. When a request finishes (``retire``), its
pages stay in the pool keyed by their token prefix; a later request whose radix
prefix hit covers them maps them back and refills its GPU ring (``restore``)
instead of losing the cached prefix's draft KV. Cached pages are evicted LRU
when the pool runs short.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from typing import Optional, Sequence

import torch

from sglang.kernels.ops.speculative.hidraft.attn import PageSelection
from sglang.kernels.ops.speculative.hidraft.pages import (
    PAGE_SIZE,
    PooledPageCache,
    alloc_host_pool,
    fill_ring_from_host,
    pooled_host_copy_from_ring,
    pooled_host_write,
    spill_ring_to_host,
    uva_view,
)
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_MAX_PICKED_PAGES,
    HiDraftConfig,
)

logger = logging.getLogger(__name__)


# Default GPU staging pool: one group per concurrent long-context request.
_MIN_AUTO_STAGE_GROUPS = 32
_MAX_AUTO_STAGE_GROUPS = 64
_AUTO_STAGE_FREE_FRACTION = 0.25


def auto_stage_groups(group_bytes: int, free_bytes: int) -> int:
    """Default number of GPU staging groups when ``stage_memory_mb`` is 0.

    Long requests beyond the pool fall back to the native draft window, which
    costs full-context drafters (DSpark) acceptance under high concurrency. Hold
    up to 64 concurrent long requests, within a quarter of the GPU memory still
    free when the tier is built (the KV pools are already allocated), and never
    fewer than 32 groups (the previous default).
    """
    fit = int(free_bytes * _AUTO_STAGE_FREE_FRACTION) // max(1, int(group_bytes))
    return max(_MIN_AUTO_STAGE_GROUPS, min(_MAX_AUTO_STAGE_GROUPS, fit))


def default_host_pages(
    *,
    cache_tokens: int,
    live_pages: int,
    page_bytes: int,
    ram_bytes: int,
    tp_size: int = 1,
    host_memory_gb: float = 0.0,
    hicache: bool = False,
) -> int:
    """Pinned host pool pages: the live requests' spilled pages plus the draft
    prefix cache, which restores draft KV on radix-cache prefix hits.

    ``host_memory_gb`` > 0 sets the pool size; otherwise it holds the target
    cache's ``cache_tokens`` plus 25%, within a quarter of available host RAM
    per TP rank. Without HiCache, cached prefixes live in the GPU KV pool and
    the pool is capped at the live requests' ``live_pages``. With HiCache, the
    target keeps prefixes in host memory well beyond that; a draft prefix
    cache that evicts them earlier loses the draft KV of reloaded prefixes
    (outputs stay exact, acceptance drops), so that cap does not apply.
    """
    if host_memory_gb > 0:
        pages = int(host_memory_gb * (1 << 30)) // page_bytes
    else:
        want = -(-int(cache_tokens) * 5 // 4 // PAGE_SIZE)
        pages = min(want, ram_bytes // (4 * max(1, tp_size)) // page_bytes)
    pages = max(64, pages)
    return pages if hicache else min(int(live_pages), pages)


class DraftPageTier:
    """Pooled pinned host DRAM page store + shared GPU LRU staging pool."""

    def __init__(
        self,
        *,
        cfg: HiDraftConfig,
        max_reqs: int,
        max_ctx: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        budget: int,
        ring_k: list[torch.Tensor],
        ring_v: list[torch.Tensor],
        rpr: int,
        sink: int,
        min_pos: torch.Tensor,
        target_tokens: int = 0,
        tp_size: int = 1,
        hicache: bool = False,
    ) -> None:
        self.cfg = cfg
        self.R = int(max_reqs)
        self.P_MAX = -(-int(max_ctx) // PAGE_SIZE)
        self.L = int(num_layers)
        self.KVH = int(num_kv_heads)
        self.D = int(head_dim)
        self.dtype = dtype
        self.device = device
        self.budget = int(budget)
        self.ring_k = ring_k
        self.ring_v = ring_v
        self.rpr = int(rpr)
        self.sink = int(sink)
        self.min_pos = min_pos
        # Lazy spill threshold: requests staying below this never touch PCIe or host RAM.
        self.spill_threshold = max(
            PAGE_SIZE, self.budget - int(cfg.spill_margin) * PAGE_SIZE
        )

        elem_bytes = torch.empty((), dtype=dtype).element_size()
        self.page_bytes = self.L * 2 * PAGE_SIZE * self.KVH * self.D * elem_bytes

        # Host pool: explicit GiB, or the target cache (GPU KV pool, or HiCache's
        # host pool) + 25% for the draft prefix cache; see default_host_pages.
        self.host_cap = default_host_pages(
            cache_tokens=int(target_tokens or 8 * self.R * PAGE_SIZE),
            live_pages=self.R * self.P_MAX,
            page_bytes=self.page_bytes,
            ram_bytes=os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
            tp_size=tp_size,
            host_memory_gb=cfg.host_memory_gb,
            hicache=hicache,
        )

        # GPU staging groups from stage_memory_mb, or auto (32-64 groups).
        slots_per_group = int(cfg.stage_slots)
        group_bytes = slots_per_group * self.page_bytes
        if cfg.stage_memory_mb > 0:
            max_groups = max(1, (cfg.stage_memory_mb * (1 << 20)) // group_bytes)
        else:
            max_groups = auto_stage_groups(
                group_bytes, torch.cuda.mem_get_info(device)[0]
            )
        self.num_groups = min(self.R, max(1, max_groups))
        self.slots_per_group = slots_per_group

        t0 = time.time()
        self.host = alloc_host_pool(
            self.host_cap, self.L, self.KVH, self.D, dtype=dtype
        )
        self.host_dev = uva_view(self.host, device)
        self.cache = PooledPageCache.alloc(
            self.num_groups,
            self.L,
            self.KVH,
            self.D,
            slots_per_group=slots_per_group,
            npick=HIDRAFT_MAX_PICKED_PAGES,
            dtype=dtype,
            device=device,
        )

        # Device lookup tables (CUDA-graph safe).
        self.host_page_table = torch.full(
            (self.R, self.P_MAX), -1, dtype=torch.int32, device=device
        )
        self.req_stage_group = torch.full(
            (self.R,), -1, dtype=torch.int32, device=device
        )

        # CPU O(1) free-lists for host pages and GPU stage groups.
        self._free_host: list[int] = list(range(self.host_cap - 1, -1, -1))
        self._free_groups: list[int] = list(range(self.num_groups - 1, -1, -1))
        # Logical pages [lo, hi) of slot r map to physical host pages _req_phys[r].
        self._req_lo: list[int] = [0] * self.R
        self._req_hi: list[int] = [0] * self.R
        self._req_phys: list[list[int]] = [[] for _ in range(self.R)]
        self._req_group: list[int] = [-1] * self.R
        self._warned_saturation = False
        # Host page refcounts: one per slot mapping the page, plus one if cached.
        self._ref: list[int] = [0] * self.host_cap
        # Prefix cache: parent prefix hash -> {page tokens: host page}; a full page's
        # child prefix hash is hash((parent, tokens)). Partial pages (fewer than 64
        # valid rows) are leaves.
        self._children: dict[int, dict[tuple, int]] = {}
        self._cached: OrderedDict[int, tuple[int, tuple]] = OrderedDict()  # LRU
        self._req_min_pos_cpu: list[int] = [0] * self.R
        row_elems = self.KVH * self.D
        rk_flat = [rk.reshape(-1, row_elems) for rk in self.ring_k]
        rv_flat = [rv.reshape(-1, row_elems) for rv in self.ring_v]
        self._ring_k_ptrs = torch.tensor(
            [t.data_ptr() for t in rk_flat], dtype=torch.int64, device=device
        )
        self._ring_v_ptrs = torch.tensor(
            [t.data_ptr() for t in rv_flat], dtype=torch.int64, device=device
        )
        self._ring_k_stride = int(rk_flat[0].stride(0))
        self._ring_v_stride = int(rv_flat[0].stride(0))

        logger.info(
            "HiDraft DraftPageTier: host pool %d pages (%.2f GiB pinned, %.2fs), "
            "GPU stage %d groups x %d slots (%.1f MiB), lazy spill threshold %d tokens.",
            self.host_cap,
            self.host_cap * self.page_bytes / (1 << 30),
            time.time() - t0,
            self.num_groups,
            self.slots_per_group,
            self.num_groups * group_bytes / (1 << 20),
            self.spill_threshold,
        )

    @property
    def active_long_requests(self) -> int:
        return self.num_groups - len(self._free_groups)

    def release_slot(self, r: int) -> None:
        """Drop slot ``r``'s page mappings and GPU stage group."""
        for hp in self._req_phys[r]:
            self._unref(hp)
        if self._req_phys[r]:
            self._req_phys[r] = []
            self.host_page_table[r, self._req_lo[r] : self._req_hi[r]].fill_(-1)
        self._req_lo[r] = self._req_hi[r] = 0
        g = self._req_group[r]
        if g >= 0:
            self._req_group[r] = -1
            self.req_stage_group[r] = -1
            self.cache.reset_group(g)
            self._free_groups.append(g)
        self._req_min_pos_cpu[r] = 0

    def set_min_pos(self, r: int, min_pos: int) -> None:
        self._req_min_pos_cpu[r] = int(min_pos)

    # ---- prefix cache -----------------------------------------------------------

    def restore(self, r: int, tokens: Sequence[int], prefix_len: int) -> int:
        """Map cached draft pages covering ``tokens[:prefix_len]`` into slot ``r``
        and refill its ring. Returns the slot's floor: 0 on success, else
        ``prefix_len`` (the cached prefix has no draft KV)."""
        if prefix_len <= 0:
            return prefix_len
        shared, parent = [], 0
        for start in range(0, prefix_len, PAGE_SIZE):
            need = tuple(tokens[start : min(start + PAGE_SIZE, prefix_len)])
            hp = self._lookup(parent, need)
            if hp is None:
                return prefix_len
            shared.append(hp)
            parent = hash((parent, need))
        for hp in shared:  # Pin before _take can evict.
            self._ref[hp] += 1
        phys = shared
        if prefix_len % PAGE_SIZE:
            # The last page is only partly shared: copy it, the request extends it.
            own = self._take(1)
            if own is None:
                for hp in shared:
                    self._unref(hp)
                return prefix_len
            self.host_dev[own[0]].copy_(self.host_dev[shared[-1]])
            self._ref[own[0]] = 1
            self._unref(shared[-1])
            phys = shared[:-1] + own
        self._req_phys[r] = phys
        self._req_lo[r], self._req_hi[r] = 0, len(phys)
        self.host_page_table[r, : len(phys)].copy_(
            torch.tensor(phys, dtype=torch.int32), non_blocking=True
        )
        fill_ring_from_host(
            self._ring_k_ptrs,
            self._ring_v_ptrs,
            self._ring_k_stride,
            self._ring_v_stride,
            self.host_dev,
            self.host_page_table,
            r,
            0,
            max(0, prefix_len - self.rpr),
            prefix_len,
            rpr=self.rpr,
            sink=self.sink,
        )
        return 0

    def retire(self, r: int, tokens: Sequence[int], valid_len: int) -> None:
        """Keep the draft KV of a finished request's first ``valid_len`` positions
        as cached pages (only when its draft KV starts at position 0)."""
        if self._req_min_pos_cpu[r] != 0 or valid_len <= 0:
            return
        n_pages = -(-valid_len // PAGE_SIZE)
        if not self._req_phys[r]:
            # Short request: its draft KV is only in the GPU ring.
            if valid_len > self.rpr or self._alloc_pages(r, 0, n_pages)[1] == 0:
                return
            self._spill(r, 0, 0, n_pages)
        n_pages = min(n_pages, self._req_hi[r])
        parent = 0
        for j, hp in enumerate(self._req_phys[r][:n_pages]):
            start = j * PAGE_SIZE
            page = tuple(tokens[start : min(start + PAGE_SIZE, valid_len)])
            kids = self._children.setdefault(parent, {})
            if hp not in self._cached and page not in kids:
                kids[page] = hp
                self._cached[hp] = (parent, page)
                self._ref[hp] += 1
            parent = hash((parent, page))

    def _lookup(self, parent: int, need: tuple) -> Optional[int]:
        kids = self._children.get(parent)
        if not kids:
            return None
        hp = kids.get(need)
        if hp is None and len(need) < PAGE_SIZE:
            n = len(need)
            hp = next((h for t, h in kids.items() if t[:n] == need), None)
        if hp is not None:
            self._cached.move_to_end(hp)
        return hp

    def _unref(self, hp: int) -> None:
        self._ref[hp] -= 1
        if self._ref[hp] == 0:
            self._free_host.append(hp)

    def _take(self, n: int) -> Optional[list[int]]:
        """Pop ``n`` free host pages, evicting idle cached pages (LRU) if needed."""
        if n > len(self._free_host):
            for hp in list(self._cached):
                if len(self._free_host) >= n:
                    break
                if self._ref[hp] == 1:  # Only the cache holds it.
                    parent, page = self._cached.pop(hp)
                    kids = self._children[parent]
                    del kids[page]
                    if not kids:
                        del self._children[parent]
                    self._unref(hp)
        if n > len(self._free_host):
            return None
        out = self._free_host[-n:]
        del self._free_host[-n:]
        return out

    # ---- per-step allocation ----------------------------------------------------

    def ensure_pages_for_prefill(
        self,
        slots: list[int],
        prefix_lens: list[int],
        extend_lens: list[int],
    ) -> None:
        """Map host pages for long (or restored) requests before the prefill writes."""
        for r, pref, ext in zip(slots, prefix_lens, extend_lens):
            end_len = int(pref) + int(ext)
            self._grow(r, end_len, -(-end_len // PAGE_SIZE), int(pref))

    def ensure_pages_for_decode(
        self,
        slots: list[int],
        upper_seq_lens: list[int],
    ) -> None:
        """Map host pages for long decode requests; lazily spill short->long transitions."""
        for r, ulen in zip(slots, upper_seq_lens):
            ulen = int(ulen)
            end_page = -(-ulen // PAGE_SIZE) + 1
            if (
                self._req_phys[r]
                and end_page <= self._req_hi[r]
                and (self._req_group[r] >= 0 or not self._is_long(r, ulen))
            ):
                continue  # Steady state: nothing to allocate.
            self._grow(r, ulen, end_page, ulen)

    def _is_long(self, r: int, seq_len: int) -> bool:
        return seq_len - self._req_min_pos_cpu[r] > self.spill_threshold

    def _grow(self, r: int, seq_len: int, end_page: int, written: int) -> None:
        """Cover ``[min_pos, end_page)`` with host pages once ``r`` is long (or
        already tiered); on a short->long transition, spill the ``written``
        positions that so far live only in the GPU ring."""
        long = self._is_long(r, seq_len)
        was_short = not self._req_phys[r]
        if was_short and not long:
            return
        if long:
            self._ensure_stage_group(r)
        min_pos = self._req_min_pos_cpu[r]
        lo, hi = self._alloc_pages(r, min_pos // PAGE_SIZE, min(self.P_MAX, end_page))
        if was_short and hi > lo:
            self._spill(r, min_pos, lo, min(hi, -(-written // PAGE_SIZE)))

    def _spill(self, r: int, min_pos: int, lo: int, hi: int) -> None:
        if hi > lo:
            spill_ring_to_host(
                self.ring_k,
                self.ring_v,
                self.host_dev,
                self.host_page_table,
                r,
                min_pos,
                torch.arange(lo, hi, dtype=torch.int32, device=self.device),
                rpr=self.rpr,
                sink=self.sink,
            )

    def _ensure_stage_group(self, r: int) -> None:
        if self._req_group[r] >= 0:
            return
        if not self._free_groups:
            self._warn_saturated("GPU stage-group pool")
            return
        g = self._free_groups.pop()
        self._req_group[r] = g
        self.cache.reset_group(g)
        self.req_stage_group[r] = g

    def _alloc_pages(self, r: int, start_page: int, end_page: int) -> tuple[int, int]:
        """Grow slot ``r``'s page range to cover ``[start_page, end_page)``.

        Returns the newly mapped logical range (empty when nothing was added).
        On host-pool saturation nothing is mapped; the planner then falls back to
        the native window for this request (lossless, lower acceptance).
        """
        if not self._req_phys[r]:
            self._req_lo[r] = self._req_hi[r] = start_page
        lo = self._req_hi[r]
        if end_page <= lo:
            return lo, lo
        phys = self._take(end_page - lo)
        if phys is None:
            self._warn_saturated("host page pool")
            return lo, lo
        for hp in phys:
            self._ref[hp] = 1
        self._req_phys[r].extend(phys)
        self._req_hi[r] = end_page
        self.host_page_table[r, lo:end_page].copy_(
            torch.tensor(phys, dtype=torch.int32), non_blocking=True
        )
        return lo, end_page

    def _warn_saturated(self, what: str) -> None:
        if not self._warned_saturation:
            self._warned_saturation = True
            logger.warning(
                "HiDraft: %s exhausted; affected long requests fall back to the "
                "native draft window. Raise host_memory_gb / stage_memory_mb.",
                what,
            )

    def write_ctx_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
        slot: torch.Tensor,
    ) -> None:
        """Graph-safe scatter into pooled host pages (no-op for short requests)."""
        pooled_host_write(
            k, v, positions, slot, layer_idx, self.host_dev, self.host_page_table
        )

    def copy_from_ring(
        self,
        locs: torch.Tensor,
        positions: torch.Tensor,
        *,
        commit_lens: Optional[torch.Tensor] = None,
        row_width: int = 0,
    ) -> None:
        """Graph-safe single-launch copy from ring rows into pooled host pages (no-op when hp < 0)."""
        pooled_host_copy_from_ring(
            self._ring_k_ptrs,
            self._ring_v_ptrs,
            self._ring_k_stride,
            self._ring_v_stride,
            locs,
            positions,
            self.host_dev,
            self.host_page_table,
            rpr=self.rpr,
            sink=self.sink,
            commit_lens=commit_lens,
            row_width=row_width,
        )

    def fetch(
        self,
        rpi: torch.Tensor,
        sel: PageSelection,
        *,
        active: Optional[torch.Tensor] = None,
    ) -> None:
        """Graph-safe LRU plan + persistent PCIe gather into the GPU stage."""
        self.cache.plan_and_gather(
            self.host_dev,
            self.host_page_table,
            self.req_stage_group,
            rpi,
            sel.far_n,
            sel.far_tok,
            sel.far_page,
            sel.far_slot,
            active=active,
        )

    def stage_kv_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(stage_k, stage_v)`` views ``[G*S, 64, KVH, D]`` for ``layer_idx``."""
        return self.cache.stage[:, layer_idx, 0], self.cache.stage[:, layer_idx, 1]

    def stats(self) -> dict:
        cs = self.cache.stats.tolist()
        return {
            "host_pages_total": self.host_cap,
            "host_pages_used": self.host_cap - len(self._free_host),
            "host_pages_cached": len(self._cached),
            "stage_groups_total": self.num_groups,
            "stage_groups_used": self.active_long_requests,
            "pages_fetched": cs[0],
            "pages_hit": cs[1],
            "picks_planned": cs[2],
        }
