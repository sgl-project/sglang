"""Dynamically page-pooled host store and GPU LRU staging cache for HiDraft.

Short-context requests (length <= spill_threshold) allocate zero host pages,
zero GPU staging slots, and perform zero PCIe writes. Long-context requests
allocate 64-token pages on demand from a fixed host-memory budget and share a
bounded pool of GPU staging groups. When a request slot is reused (new
req_generation), its host pages and staging group are immediately returned to
their free-lists.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch

from sglang.kernels.ops.speculative.hidraft.pages import (
    PAGE_SIZE,
    PooledPageCache,
    alloc_host_pool,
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

        # Size host page pool from host_memory_gb, capped at R * P_MAX.
        max_host_bytes = int(cfg.host_memory_gb * (1 << 30))
        self.host_cap = min(self.R * self.P_MAX, max(64, max_host_bytes // self.page_bytes))

        # Size GPU staging groups from stage_memory_mb (default: up to min(R, 16) groups).
        slots_per_group = int(cfg.stage_slots)
        group_bytes = slots_per_group * self.page_bytes
        if cfg.stage_memory_mb > 0:
            max_groups = max(1, (cfg.stage_memory_mb * (1 << 20)) // group_bytes)
        else:
            max_groups = min(self.R, 16)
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
        self._req_host_pages: list[dict[int, int]] = [{} for _ in range(self.R)]
        self._req_group: list[int] = [-1] * self.R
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
        """Return all host pages and GPU stage group owned by slot ``r``."""
        owned = self._req_host_pages[r]
        if owned:
            pages = sorted(owned.keys())
            self._free_host.extend(owned.values())
            owned.clear()
            p0, p1 = pages[0], pages[-1] + 1
            self.host_page_table[r, p0:p1].fill_(-1)
        g = self._req_group[r]
        if g >= 0:
            self._req_group[r] = -1
            self.req_stage_group[r] = -1
            self.cache.reset_group(g)
            self._free_groups.append(g)
        self._req_min_pos_cpu[r] = 0

    def set_min_pos(self, r: int, min_pos: int) -> None:
        self._req_min_pos_cpu[r] = int(min_pos)

    def ensure_pages_for_prefill(
        self,
        slots: list[int],
        prefix_lens: list[int],
        extend_lens: list[int],
    ) -> None:
        """Allocate host pages + stage group only for requests crossing spill_threshold."""
        for r, pref, ext in zip(slots, prefix_lens, extend_lens):
            min_pos = self._req_min_pos_cpu[r]
            end_len = int(pref) + int(ext)
            if (end_len - min_pos) <= self.spill_threshold and not self._req_host_pages[r]:
                continue
            self._ensure_stage_group(r)
            start_page = min_pos // PAGE_SIZE
            end_page = min(self.P_MAX, -(-end_len // PAGE_SIZE))
            self._alloc_page_range(r, start_page, end_page)

    def ensure_pages_for_decode(
        self,
        slots: list[int],
        upper_seq_lens: list[int],
    ) -> None:
        """Ensure host pages exist for long decode requests; lazily spill short->long transitions."""
        for r, ulen in zip(slots, upper_seq_lens):
            min_pos = self._req_min_pos_cpu[r]
            if (int(ulen) - min_pos) <= self.spill_threshold and not self._req_host_pages[r]:
                continue
            was_short = not self._req_host_pages[r]
            self._ensure_stage_group(r)
            start_page = min_pos // PAGE_SIZE
            end_page = min(self.P_MAX, -(-int(ulen) // PAGE_SIZE) + 1)
            newly_allocated = self._alloc_page_range(r, start_page, end_page)
            if was_short and newly_allocated:
                # Spill already-materialized pages from the GPU ring into the newly allocated host pages.
                spill_end_page = min(end_page, int(ulen) // PAGE_SIZE)
                to_spill = [p for p in newly_allocated if p < spill_end_page]
                if to_spill:
                    page_ids = torch.tensor(to_spill, dtype=torch.int32, device=self.device)
                    spill_ring_to_host(
                        self.ring_k,
                        self.ring_v,
                        self.host_dev,
                        self.host_page_table,
                        r,
                        min_pos,
                        page_ids,
                        rpr=self.rpr,
                        sink=self.sink,
                    )

    def _ensure_stage_group(self, r: int) -> None:
        if self._req_group[r] >= 0:
            return
        if not self._free_groups:
            return
        g = self._free_groups.pop()
        self._req_group[r] = g
        self.cache.reset_group(g)
        self.req_stage_group[r] = g

    def _alloc_page_range(self, r: int, start_page: int, end_page: int) -> list[int]:
        owned = self._req_host_pages[r]
        missing = [p for p in range(start_page, end_page) if p not in owned]
        if not missing:
            return []
        if len(missing) > len(self._free_host):
            # Host pool saturated: allocate nothing so _plan_pooled gracefully falls back to native window.
            return []
        assigned_pages = []
        assigned_phys = []
        for p in missing:
            hp = self._free_host.pop()
            owned[p] = hp
            assigned_pages.append(p)
            assigned_phys.append(hp)
        p_t = torch.tensor(assigned_pages, dtype=torch.int64, device=self.device)
        hp_t = torch.tensor(assigned_phys, dtype=torch.int32, device=self.device)
        self.host_page_table[r].index_copy_(0, p_t, hp_t)
        return assigned_pages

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
        far_n: torch.Tensor,
        far_tok: torch.Tensor,
        far_page: torch.Tensor,
        far_slot: torch.Tensor,
        *,
        active: Optional[torch.Tensor] = None,
    ) -> None:
        """Graph-safe LRU plan + 24-program persistent PCIe gather into GPU stage."""
        self.cache.plan_and_gather(
            self.host_dev,
            self.host_page_table,
            self.req_stage_group,
            rpi,
            far_n,
            far_tok,
            far_page,
            far_slot,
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
            "stage_groups_total": self.num_groups,
            "stage_groups_used": self.active_long_requests,
            "pages_fetched": cs[0],
            "pages_hit": cs[1],
            "picks_planned": cs[2],
        }
