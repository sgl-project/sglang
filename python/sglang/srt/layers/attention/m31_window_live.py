"""Mega-Stack V8 1-launch DSpark sliding-window metadata fill (bs=1..128, gamma=3,7)."""
import logging
import os
import torch
from sglang.srt.layers.attention.m31_window_fill import fill_draft_verify_metadata

logger = logging.getLogger(__name__)
_ENABLE = os.getenv("M31_V8_DRAFT_META", "1") != "0"
_VERIFY = os.getenv("M31_V8_DRAFT_META_CHECK", "0") != "0"


def run(backend, plan, n, lens, info, rows, name, num_tokens_per_req):
    if not _ENABLE:
        return backend._m31_stock_verify_buffers(plan, n, lens, info, rows)
    runner = backend.runner_ids
    table = runner.req_to_token
    if (
        table.ndim != 2
        or table.stride(1) != 1
        or table.dtype not in (torch.int32, torch.int64)
        or table.data_ptr() != backend.req_to_token.data_ptr()
        or any(
            x.ndim != 1
            or not x.is_contiguous()
            or x.numel() != n
            or x.device != table.device
            or x.dtype not in (torch.int32, torch.int64)
            for x in (rows, lens)
        )
    ):
        return backend._m31_stock_verify_buffers(plan, n, lens, info, rows)
    qo = backend.qo_indptr[: n + 1]
    kv = backend.kv_indptr[: n + 1]
    mask = backend.mask_indptr[: n + 1]
    ptr = backend.window_kv_indptr[name][: n + 1]
    offsets = backend.cuda_graph_window_kv_offsets[name][:n]
    ids = backend.cuda_graph_window_kv_indices[name][: n * 4095]
    views = (qo, kv, mask, ptr, offsets, ids)
    if (
        torch.cuda.is_current_stream_capturing()
        or any(
            x.shape != (size,)
            or not x.is_contiguous()
            or x.dtype != t
            or x.device != table.device
            for x, size, t in zip(
                views,
                (n + 1, n + 1, n + 1, n + 1, n, n * 4095),
                (torch.int64, torch.int32, torch.int64, torch.int32, torch.int32, torch.int64),
            )
        )
    ):
        return backend._m31_stock_verify_buffers(plan, n, lens, info, rows)

    seen = getattr(backend, "_m31_v8_meta_seen", None)
    if seen is None:
        seen = backend._m31_v8_meta_seen = set()

    if _VERIFY and n not in seen:
        backend._m31_stock_verify_buffers(plan, n, lens, info, rows)
        ref = tuple(t.clone() for t in views)
        valid = int(ptr[-1].item())
        for t in views[:-1]:
            t.fill_(-117)
        if valid > 0:
            ids[:valid].fill_(-117)
        fill_draft_verify_metadata(
            bs=n,
            seq_lens=lens,
            req_pool_indices=rows,
            req_to_token=table,
            num_tokens_per_req=num_tokens_per_req,
            qo_indptr=qo,
            kv_indptr=kv,
            mask_indptr=mask,
            window_size=4095,
            window_kv_indptr=ptr,
            window_kv_indices=ids,
            window_kv_offsets=offsets,
        )
        if not all(torch.equal(a, b) for a, b in zip(ref, views)):
            raise RuntimeError(f"M31_V8_DRAFT_META mismatch at bs={n} L={num_tokens_per_req}")
        seen.add(n)
        logger.info("M31_V8_DRAFT_META verified exact bs=%d L=%d ids=%d", n, num_tokens_per_req, valid)
        return qo, kv, None, mask

    fill_draft_verify_metadata(
        bs=n,
        seq_lens=lens,
        req_pool_indices=rows,
        req_to_token=table,
        num_tokens_per_req=num_tokens_per_req,
        qo_indptr=qo,
        kv_indptr=kv,
        mask_indptr=mask,
        window_size=4095,
        window_kv_indptr=ptr,
        window_kv_indices=ids,
        window_kv_offsets=offsets,
    )
    if n not in seen:
        seen.add(n)
        if len(seen) == 1:
            logger.info("M31_V8_DRAFT_META active bs=%d L=%d (1-launch window fill)", n, num_tokens_per_req)
    return qo, kv, None, mask
