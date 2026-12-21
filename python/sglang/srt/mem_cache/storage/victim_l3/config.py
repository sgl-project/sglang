"""Configuration of the victim_l3 HiCache storage backend.

The backend's settings are the "victim_l3" object of the extra config,
--hicache-storage-backend-extra-config, for example:

    {"victim_l3": {"registry": "/shared/victim-l3", "lenders": 8, "sharers": 24}}
"""

from __future__ import annotations

from typing import Any, Optional

import msgspec


class VictimL3Config(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    # Directory shared by the lenders and the prefill ranks;
    # lenders publish lender-<host>-s<socket>.json there,
    # and each rank claims a claim-NNNN slot.
    registry: str = ""
    # Lender files to wait for at startup, and for how long.
    lenders: int = 1
    wait_s: float = 1200.0
    # Ranks that split every lender's memory;
    # 0 means every rank of this server (dp * tp * pp),
    # so servers that share lenders set it.
    sharers: int = 0
    # RDMA device of each local GPU, indexed by GPU id modulo the list;
    # empty spreads the lenders' devices over gpus_per_node GPUs,
    # and gpus_per_node 0 means the GPUs this process sees.
    rank_devices: tuple[str, ...] = ()
    gpus_per_node: int = 0
    # Address this rank's transfer engine binds;
    # empty uses the route to the first lender.
    local_ip: str = ""
    # RDMA devices the P->D KV transfer uses.
    # When named, the tier stays off if its own device is one of them,
    # unless allow_shared_path is set.
    # Empty skips the check, as a server without PD disaggregation has no P->D transfer.
    pd_devices: tuple[str, ...] = ()
    allow_shared_path: bool = False

    # Pinned staging for writes and reads, and the get copy threads.
    put_staging_mib: int = 256
    get_staging_mib: int = 256
    copy_threads: int = 8
    # One write transfer moves at most chunk_mib;
    # writes are paced to put_mbps_cap MB/s,
    # with up to pace_burst_s of rate sent at once.
    chunk_mib: int = 32
    put_mbps_cap: float = 1000.0
    pace_burst_s: float = 0.25

    # Remote LRU: candidates scanned per eviction,
    # how long a just-read op is kept from eviction,
    # how long a failed read holds its pages,
    # and how often a failed lender is probed again.
    evict_scan: int = 64
    read_keep_s: float = 2.0
    read_fail_hold_s: float = 1.5
    seg_retry_s: float = 60.0

    @classmethod
    def from_extra_config(
        cls, extra_config: Optional[dict[str, Any]]
    ) -> VictimL3Config:
        section = (extra_config or {}).get("victim_l3", {})
        return msgspec.convert(section, cls)
