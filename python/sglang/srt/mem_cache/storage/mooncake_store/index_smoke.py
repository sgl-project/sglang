"""Diagnostic for the disposable TP4 smoke branch only."""

import hashlib
import logging
import os

import torch

logger = logging.getLogger(__name__)


def audit_prefill(runner, batch, rank):
    if os.getenv("M31_INDEX_SMOKE") != "1" or torch.cuda.is_current_stream_capturing():
        return
    if batch.out_cache_loc is None or batch.out_cache_loc.numel() < 512:
        return
    pool = runner.token_to_kv_pool
    index = getattr(pool, "index_k_pool", None)
    if index is None or not getattr(index, "is_minimax_m3_nvfp4_index", False):
        logger.warning("M31 skipped unexpected pool %s", type(pool).__name__)
        return
    slots = batch.out_cache_loc.flatten().cpu()
    page = index.page_size
    starts = (slots % page == 0).nonzero().flatten().tolist()
    valid = [
        i
        for i in starts
        if slots[i] >= page
        and i + page <= len(slots)
        and torch.equal(slots[i : i + page], slots[i] + torch.arange(page))
    ]
    if not valid:
        return
    positions = sorted({valid[(len(valid) - 1) * n // 15] for n in range(16)})
    rows = [int(slots[i]) // page for i in positions]
    packed = index.slab[:, rows, :].transpose(0, 1).contiguous().cpu().numpy()
    controls = pool.main_pool.slab[:, rows, :].transpose(0, 1).contiguous().cpu().numpy()
    for i, row, main in zip(positions, packed, controls, strict=True):
        key = hashlib.sha256(f"{runner.forward_pass_id}/{i}".encode()).hexdigest()
        logger.info(
            "M31_INDEX_AUDIT rank=%d key=%s bytes=%d digest=%s main=%s tokens=%d",
            rank,
            key,
            row.nbytes,
            hashlib.sha256(memoryview(row)).hexdigest(),
            hashlib.sha256(memoryview(main)).hexdigest(),
            slots.numel(),
        )
