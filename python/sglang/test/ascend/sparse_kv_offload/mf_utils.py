"""MemFabric host-pool helpers for NPU fused sparse KV device tests."""

from __future__ import annotations

from types import SimpleNamespace

import torch


def single_rank_mf_group():
    """Minimal local group accepted by ``HostKVPool`` on a single NPU."""
    return SimpleNamespace(
        rank_in_group=0,
        world_size=1,
        ranks=[0],
        cpu_group=None,
        device_group=None,
        broadcast_object=lambda obj: obj,
        barrier=lambda: None,
        broadcast=lambda tensor, src=0: tensor,
    )


def cleanup_host_pool(pool) -> None:
    """Release MemFabric allocations and deinitialize the shared scene."""
    if pool is None:
        return
    torch.npu.synchronize()
    offload = getattr(pool, "offload", None)
    if offload is None:
        return
    for raw in list(getattr(pool, "_allocations", [])):
        offload.free(raw.data_ptr())
    pool._allocations = []
    offload.uninitialize()
