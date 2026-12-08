"""Move FP8 KV rows and rank-local indexer state."""

import torch

from .fused_budget import FP8_KV_ROW_BYTES


def move_fp8_kv(pool, target, source):
    """Read all sources for a layer before writing overlapping destinations."""
    if source.numel() == 0:
        return
    host_pool = pool.pd_host_pool
    if host_pool.rank == 0:
        rows = torch.arange(source.numel(), device=pool.device)
        valid = torch.ones_like(rows, dtype=torch.bool)
        scratch = torch.empty(
            (source.numel(), 1, FP8_KV_ROW_BYTES), dtype=torch.int8, device=pool.device
        )
        for host in host_pool.buffers[0]:
            host_pool.copy_rows((host,), (scratch,), source, rows, valid)
            host_pool.copy_rows((scratch,), (host,), rows, target, valid)
    host_pool.publish()
    for layer in range(pool.layer_num):
        for state in pool._get_index_cache_layer_buffers(layer):
            state[target] = state[source]
