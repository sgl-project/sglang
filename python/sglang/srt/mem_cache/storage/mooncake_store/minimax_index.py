"""Opt-in sharing of the replicated MiniMax M3.1 NVFP4 index in Mooncake."""

from __future__ import annotations

import hashlib
import logging

import torch

logger = logging.getLogger(__name__)


class IndexPageAudit:
    """Sample packed index rows after the offload event, before page release.

    This diagnostic leaves storage private and adds no per-request collective.
    Compare by logical key, since ranks may allocate different physical rows.
    """

    def __init__(self, entry, tp_rank):
        self.entry = entry
        self.rank = tp_rank
        self.seen = set()

    def record(self, transfer):
        if len(self.seen) >= 32:
            return
        n = len(transfer.keys)
        if n == 0:
            return
        rows = self.entry._rows(transfer.host_indices)
        if len(rows) != n:
            raise ValueError("M3.1 index audit needs one physical row per key")
        slab = self.entry.device_pool.slab
        for pos in sorted({0, n // 2, n - 1}):
            key = hashlib.sha256(str(transfer.keys[pos]).encode()).hexdigest()
            if key in self.seen or len(self.seen) >= 32:
                continue
            # [layers, physical pages, packed bytes including the scales]
            page = slab[:, rows[pos], :].contiguous().cpu().numpy()
            digest = hashlib.sha256(memoryview(page)).hexdigest()
            logger.info(
                "M31_INDEX_AUDIT rank=%d key=%s bytes=%d digest=%s",
                self.rank,
                key,
                page.nbytes,
                digest,
            )
            self.seen.add(key)


def configure_index(mode, entry, storage, *, tp_rank, tp_size, tp_group, plain_tp):
    """Enable the linker's existing one-writer policy for index K only."""
    if mode not in ("audit", "shared"):
        raise ValueError("m31_index_mode must be private, audit or shared")
    pool = getattr(entry, "device_pool", None)
    if not (
        plain_tp
        and tp_size == 4
        and getattr(pool, "is_minimax_m3_nvfp4_index", False)
        and pool.head_num == 1
        and pool.head_dim == 128
        and entry.page_size == 128
        and entry.placement is None
        and entry.objects_per_page == 1
    ):
        raise ValueError("M3.1 index sharing requires unsharded TP4 NVFP4 index pages")
    if mode == "audit":
        return IndexPageAudit(entry, tp_rank)

    # The ordinary four-master recipe uses disjoint namespaces. A shared key
    # there would leave three ranks with permanent misses. Check the *resolved*
    # master, tenant and prefix once at startup, including per-rank overrides.
    cfg = storage.config
    master = cfg.master_address_for_rank(tp_rank)
    local = (
        master,
        cfg.tenant_id,
        storage.config_prefix,
        cfg.standalone_storage,
        pool.layer_num,
        pool.row_bytes,
    )
    peers = [None] * tp_size
    torch.distributed.all_gather_object(peers, local, group=tp_group)
    if not master or cfg.standalone_storage or any(peer != local for peer in peers):
        raise ValueError(
            "M3.1 shared index needs one Mooncake master, namespace and layout "
            "across TP ranks. Use m31_index_mode=private for per-rank masters."
        )
    entry.tp_replicated = True
    return None
