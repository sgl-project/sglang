# SPDX-License-Identifier: Apache-2.0
"""A MiniMax-M3 decode layer's head norms, RoPE and KV-cache write in one launch.

``SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE=1``: after the fused QKV + index GEMM of a
sparse layer, one kernel norms and rotates Q, K, index-Q and index-K, writes
the FP8 queries, and stores K, V and index-K into the NVFP4 cache, instead of
the grouped norm kernel followed by the attention backend's store kernel. The
cache bytes are those of the two-kernel chain. Decode and target-verify rows
only; the layer is marked as cached so the backend does not store again.

The kernel is built to overlap its neighbours under PDL: it loads everything
that does not depend on the projection (norm weights, RoPE entries, positions,
cache slots) before it waits for the GEMM, and by default
(``SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE_EARLY_RELEASE``) triggers the next launch
at its own start, so an indexer that prepares ahead of its PDL wait can do so
while this kernel runs.

``SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE_COMPARE=1`` also runs the two stock
kernels on eager calls (scratch cache rows) and logs the byte agreement.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# 48 requests (the decode CUDA graph limit of the recipes) x 8 target-verify rows;
# the kernel itself has no row limit.
MAX_ROWS = 384
_declined: set = set()
_compare_calls = 0
_announced = False
_pool = None


def enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE.get()


def _decline(why: str) -> bool:
    if why not in _declined:
        _declined.add(why)
        logger.info("MiniMax-M3 QK norm + RoPE + KV store declined a batch: %s", why)
    return False


def sparse_kv_pool():
    """The NVFP4 MiniMax-M3 pool (main K/V and index-K) of the active attention
    backend, or None. A wrapping backend (hybrid or speculative) holds the
    sparse one as an attribute; the pool object is fixed, so it is kept."""
    global _pool
    if _pool is not None:
        return _pool
    from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
    from sglang.srt.model_executor.forward_context import (
        get_forward_context,
        has_forward_context,
    )

    if not has_forward_context():
        return None
    seen, todo = set(), [get_forward_context().attn_backend]
    while todo:
        b = todo.pop()
        if b is None or id(b) in seen or len(seen) > 64:
            continue
        seen.add(id(b))
        pool = getattr(b, "kv_pool", None)
        if isinstance(pool, MiniMaxM3Nvfp4KVPool):
            _pool = pool
            return pool
        for v in vars(b).values() if hasattr(b, "__dict__") else ():
            if hasattr(v, "init_forward_metadata"):
                todo.append(v)
            elif isinstance(v, (list, tuple)):
                todo.extend(x for x in v if hasattr(x, "init_forward_metadata"))
    return None


def try_run(attn, fused_out, groups, positions, forward_batch, fp8_q, fp8_idx_q):
    """Run the combined kernel for ``attn`` (a ``MiniMaxM3Attention``) on the
    projection rows ``fused_out``. True when it ran: ``fused_out`` and the FP8
    queries are then as the grouped norm kernel leaves them and K, V and
    index-K are in the cache. False (nothing launched) keeps the stock pair.
    Every check reads host state only."""
    mode = forward_batch.forward_mode
    rows = fused_out.shape[0]
    if not (mode.is_decode() or mode.is_target_verify()) or not 0 < rows <= MAX_ROWS:
        return False  # the stock path serves prefill and larger batches
    if not attn.disable_index_value:
        return _decline("index value heads")
    loc = forward_batch.out_cache_loc
    if loc is None or positions is None or positions.shape[0] != rows:
        return _decline("positions or cache locations do not match the rows")
    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc

    pool = sparse_kv_pool()
    if pool is None or not pool.use_nvfp4_fused_quantize_store:
        return _decline("no NVFP4 MiniMax-M3 KV pool with the fused store")
    main, index = pool.main_pool, pool.index_k_pool
    if (main.head_num, main.head_dim) != (attn.num_kv_heads, attn.head_dim):
        return _decline("main cache head geometry")
    write_loc, _, _ = unwrap_write_loc(loc)
    slots = write_loc.reshape(-1)
    if slots.shape[0] != rows:
        return _decline("cache locations do not match the rows")
    if slots.dtype != torch.int64 or positions.dtype not in (torch.int64, torch.int32):
        # A cast here would be the launch right before the kernel, which reads
        # the slots and positions ahead of its PDL wait.
        return _decline("cache slots are not int64 or positions not int32 / int64")
    layer_id = attn.attn.layer_id
    k_payload, v_payload, k_scale, v_scale = main.get_raw_kv_buffers(layer_id)
    ik_payload, ik_scale = index.get_raw_k_buffers(
        pool.index_k_layer_id_mapping[layer_id]
    )
    v_head = attn.num_heads + attn.num_kv_heads
    compare = (
        envs.SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE_COMPARE.get()
        and not torch.cuda.is_current_stream_capturing()
    )
    before = fused_out.clone() if compare else None

    from sglang.kernels.ops.attention.minimax_qknorm_rope_store import (
        minimax_qknorm_rope_nvfp4_store,
    )

    minimax_qknorm_rope_nvfp4_store(
        fused_out,
        groups,
        v_head,
        attn.rotary_emb.cos_sin_cache,
        positions,
        attn.q_norm.variance_epsilon,
        fp8_q=fp8_q,
        fp8_idx_q=fp8_idx_q,
        k_payload=k_payload,
        k_scale=k_scale,
        v_payload=v_payload,
        v_scale=v_scale,
        idx_k_payload=ik_payload,
        idx_k_scale=ik_scale,
        indices=slots,
        global_scale=main.global_scale,
        page_size=main.page_size,
        early_release=envs.SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE_EARLY_RELEASE.get(),
    )
    attn._mark_sparse_kv_cached_by_fusion(forward_batch, layer_id)
    global _announced
    if not _announced:
        _announced = True
        logger.info(
            "MiniMax-M3 QK norm + RoPE + KV store runs in one launch "
            "(first: layer %s, %d rows)",
            layer_id,
            rows,
        )
    if compare:
        _log_compare(
            attn,
            before,
            groups,
            positions,
            fused_out,
            fp8_q,
            fp8_idx_q,
            (k_payload, k_scale, v_payload, v_scale, ik_payload, ik_scale),
            slots,
            main,
        )
    return True


def reference(attn, qkv, groups, positions, global_scale, page_size):
    """The two stock kernels on ``qkv`` (in place), storing row i at slot i of
    scratch pages: (fp8 Q, fp8 index-Q, the six scratch cache buffers)."""
    from sglang.kernels.ops.attention.minimax_qknorm_rope import (
        minimax_qknorm_rope_grouped_fp8,
    )
    from sglang.kernels.ops.kvcache.nvfp4_store_kv_index import nvfp4_store_kv_index

    rows, d, nkv = qkv.shape[0], attn.head_dim, attn.num_kv_heads
    dev = qkv.device
    fp8_q = torch.empty(rows, attn.num_heads, d, dtype=torch.float8_e4m3fn, device=dev)
    fp8_iq = torch.empty(
        rows, attn.num_idx_heads, d, dtype=torch.float8_e4m3fn, device=dev
    )
    minimax_qknorm_rope_grouped_fp8(
        qkv,
        groups,
        attn.rotary_emb.cos_sin_cache,
        positions,
        attn.q_norm.variance_epsilon,
        fp8_a=fp8_q,
        group_a=0,
        fp8_b=fp8_iq,
        group_b=2,
    )

    def u8(*shape):
        return torch.zeros(*shape, dtype=torch.uint8, device=dev)

    pages = -(-rows // page_size)
    bufs = (
        u8(pages, nkv, page_size, d // 2),
        u8(pages, nkv, page_size, d // 16),
        u8(pages, nkv, page_size, d // 2),
        u8(pages, nkv, page_size, d // 16),
        u8(pages, page_size, d // 2),
        u8(pages, page_size, d // 16),
    )
    nq = attn.num_heads
    nvfp4_store_kv_index(
        qkv[:, nq * d : (nq + nkv) * d].reshape(rows, nkv, d),
        qkv[:, (nq + nkv) * d : (nq + 2 * nkv) * d].reshape(rows, nkv, d),
        qkv[:, -d:],
        *bufs,
        torch.arange(rows, device=dev),
        global_scale,
        page_size=page_size,
    )
    return fp8_q, fp8_iq, bufs


def _log_compare(
    attn, before, groups, positions, qkv, fp8_q, fp8_idx_q, caches, slots, main
) -> None:
    global _compare_calls
    _compare_calls += 1
    if _compare_calls > 800 and _compare_calls % 200:
        return
    rows = before.shape[0]
    if torch.unique(slots).numel() != rows:
        # A dummy forward (server start, graph capture) gives several rows one
        # slot: the cache keeps the last writer and cannot be compared by row.
        logger.info(
            "m3_qknorm_store compare layer=%s rows=%d skipped: rows share cache slots",
            attn.attn.layer_id,
            rows,
        )
        return
    ref_q, ref_iq, ref = reference(
        attn, before, groups, positions, main.global_scale, main.page_size
    )
    ps = main.page_size
    page, row = slots // ps, slots % ps
    at = torch.arange(rows, device=slots.device)  # the reference's slots

    def same(a, b):
        return (a.view(torch.uint8) == b.view(torch.uint8)).float().mean().item()

    parts = [
        f"qkv={same(qkv, before):.6f}",
        f"q={same(fp8_q, ref_q):.6f}",
        f"iq={same(fp8_idx_q, ref_iq):.6f}",
    ]
    names = ("K", "K_sf", "V", "V_sf", "iK", "iK_sf")
    for name, got, want in zip(names, caches, ref):
        if got.dim() == 4:  # [rows, kv heads, bytes]
            g, w = got[page, :, row], want[at // ps, :, at % ps]
        else:
            g, w = got[page, row], want[at // ps, at % ps]
        parts.append(f"{name}={same(g, w):.6f}")
    logger.info(
        "m3_qknorm_store compare layer=%s rows=%d bytes same: %s",
        attn.attn.layer_id,
        rows,
        " ".join(parts),
    )
