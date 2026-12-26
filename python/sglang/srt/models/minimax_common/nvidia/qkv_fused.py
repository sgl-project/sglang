# SPDX-License-Identifier: Apache-2.0
"""A MiniMax-M3 decode layer's attention front as one GEMM launch.

``SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE=exact|f32``: when the layer's input norm already
wrote the MXFP8 rows (``SGLANG_MINIMAX_M3_DEP_NORM_MXFP8``), the fused QKV +
index projection runs as a
GEMM whose epilogue norms and rotates the heads, writes the FP8 queries and
stores K, V and index-K into the NVFP4 cache. It replaces the plain GEMM, the
grouped head norm + RoPE kernel and the cache store (or their merge,
``SGLANG_MINIMAX_M3_QKNORM_ROPE_STORE``, which stays the path of the batches
this declines). Decode and target-verify, 1-128 rows.

``exact`` leaves the bytes of that chain: the epilogue first rounds the
projection to BF16, as the plain GEMM stores it. ``f32`` norms and quantizes
the f32 accumulator directly: the same formats and quantizers, inputs that
skip that rounding, so a small share of the stored codes differ by one step.
It is the faster one.

``SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE_COMPARE=1`` also runs the unfused chain
on eager calls (scratch cache rows) and logs the byte agreement.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_declined: set = set()
_compare_calls = 0
_announced = False
_state: dict = {}  # per attention module: what does not change between batches


def fused_mode():
    """None (off), "exact" or "f32"."""
    value = (envs.SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE.get() or "off").strip().lower()
    if value in ("off", "0", "false", ""):
        return None
    if value in ("exact", "f32"):
        return value
    raise ValueError(
        f"SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE={value!r}: expected off, exact or f32"
    )


def enabled() -> bool:
    return fused_mode() is not None


def _decline(why: str):
    if why not in _declined and len(_declined) < 32:
        _declined.add(why)
        logger.info("MiniMax-M3 fused QKV epilogue declined: %s", why)
    return None


def _setup(attn, pool):
    """Checks that depend only on the model and the pool, done once per layer:
    the reason it cannot run, or the constants it runs with."""
    from sglang.kernels.ops.attention import minimax_qkv_fused_epilogue as kernel

    nq, nkv, niq = attn.num_heads, attn.num_kv_heads, attn.num_idx_heads
    proj = attn._fused_qkv_index
    if not (attn._combined_qknorm_ok and attn._fp8_q_epilogue_ok):
        return "the unfused path would not use the grouped norm with FP8 queries"
    if not attn.disable_index_value or attn.head_dim != 128 or attn.idx_head_dim != 128:
        return "index value heads, or a head size other than 128"
    want = ((0, nq), (nq, nkv), (nq + 2 * nkv, niq), (nq + 2 * nkv + niq, 1))
    if tuple(tuple(m) for m in attn._qknorm_group_meta) != want:
        return "projection rows are not [Q | K | V | index-Q | index-K]"
    backend = getattr(proj._qm, "mxfp8_dense_backend", None)
    if backend is None or not backend.is_flashinfer_cutedsl():
        # The byte check of ``exact`` is against that backend's plain GEMM.
        return "the projection's MXFP8 backend is not FlashInfer CuTe DSL"
    heads = nq + 2 * nkv + niq + 1
    if proj.weight.shape[0] != heads * 128 or not proj.weight.is_contiguous():
        return "fused projection weight shape"
    cs = attn.rotary_emb.cos_sin_cache
    if cs.dtype != torch.float32 or cs.shape[1] != 64 or not cs.is_contiguous():
        return "RoPE table is not f32 [positions, 64]"
    if not pool.use_nvfp4_fused_quantize_store:
        return "no NVFP4 MiniMax-M3 KV pool with the fused store"
    main, index = pool.main_pool, pool.index_k_pool
    if (main.head_num, main.head_dim, main.page_size) != (nkv, 128, kernel.PAGE_SIZE):
        return "main cache geometry"
    layer_id = attn.attn.layer_id
    main_bufs = main.get_raw_kv_buffers(layer_id)  # K, V payload, K, V scale
    index_bufs = index.get_raw_k_buffers(pool.index_k_layer_id_mapping[layer_id])
    k_payload, v_payload, k_scale, v_scale = main_bufs
    if not kernel.cache_layout_ok(
        (k_payload, k_scale, v_payload, v_scale), index_bufs, nkv
    ):
        return "cache page layout"
    norms = (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    if any(n.weight.dtype != torch.bfloat16 for n in norms):
        return "head norm weights are not BF16"
    try:
        kernel.precompile(
            nq,
            nkv,
            niq,
            f32=fused_mode() == "f32",
            prefetch=envs.SGLANG_MINIMAX_M3_QKV_FUSED_PREFETCH.get(),
        )
    except Exception as e:  # noqa: BLE001 - any build failure declines
        return f"kernel build failed: {e!r}"
    return dict(
        geometry=dict(nq=nq, nkv=nkv, niq=niq),
        caches=dict(
            k_payload=k_payload,
            k_scale=k_scale,
            v_payload=v_payload,
            v_scale=v_scale,
            idx_k_payload=index_bufs[0],
            idx_k_scale=index_bufs[1],
        ),
        norm_weights=[n.weight.data for n in norms],
        global_scale=main.global_scale,
        layer_id=layer_id,
        main=main,
    )


def try_run(attn, x, positions, forward_batch):
    """Run the fused GEMM for ``attn`` on the MXFP8 rows ``x`` (a
    ``NormMxfp8Output``). Returns (FP8 Q ``[rows, nq, 128]``, FP8 index-Q
    ``[rows, niq, 128]``) with K, V and index-K in the cache, or None (nothing
    launched) for the unfused path. Every check reads host state only."""
    mode = forward_batch.forward_mode
    rows = x.data.shape[0]
    if not (mode.is_decode() or mode.is_target_verify()) or not 0 < rows <= 128:
        return None
    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
    from sglang.srt.models.minimax_common.nvidia.qknorm_store import sparse_kv_pool

    state = _state.get(id(attn))
    if state is None:
        pool = sparse_kv_pool()
        if pool is None:
            return _decline("no NVFP4 MiniMax-M3 KV pool")
        state = _state[id(attn)] = _setup(attn, pool)
        if isinstance(state, str):
            _decline(f"layer {attn.attn.layer_id}: {state}")
    if isinstance(state, str):
        return None
    loc = forward_batch.out_cache_loc
    if loc is None or positions is None or positions.shape[0] != rows:
        return _decline("positions or cache locations do not match the rows")
    slots = unwrap_write_loc(loc)[0].reshape(-1)
    if slots.shape[0] != rows:
        return _decline("cache locations do not match the rows")
    if slots.dtype != torch.int64 or positions.dtype != torch.int64:
        # A cast would be the launch right before the kernel.
        return _decline("cache slots or positions are not int64")

    from sglang.kernels.ops.attention.minimax_qkv_fused_epilogue import (
        minimax_qkv_fused_epilogue,
    )

    proj = attn._fused_qkv_index
    geometry = state["geometry"]
    data = x.data
    fp8_q = data.new_empty((rows, geometry["nq"], 128))
    fp8_idx_q = data.new_empty((rows, geometry["niq"], 128))
    minimax_qkv_fused_epilogue(
        data,
        x.scales,
        proj.weight,
        proj.weight_scale_inv_swizzled,
        state["norm_weights"],
        attn.rotary_emb.cos_sin_cache,
        positions,
        attn.q_norm.variance_epsilon,
        fp8_q=fp8_q,
        fp8_idx_q=fp8_idx_q,
        indices=slots,
        global_scale=state["global_scale"],
        f32=fused_mode() == "f32",
        prefetch=envs.SGLANG_MINIMAX_M3_QKV_FUSED_PREFETCH.get(),
        **geometry,
        **state["caches"],
    )
    attn._mark_sparse_kv_cached_by_fusion(forward_batch, state["layer_id"])
    global _announced
    if not _announced:
        _announced = True
        logger.info(
            "MiniMax-M3 QKV + index GEMM runs with the fused epilogue "
            "(%s, weight prefetch %d; first: layer %s, %d rows)",
            fused_mode(),
            envs.SGLANG_MINIMAX_M3_QKV_FUSED_PREFETCH.get(),
            state["layer_id"],
            rows,
        )
    if (
        envs.SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE_COMPARE.get()
        and not torch.cuda.is_current_stream_capturing()
    ):
        _log_compare(attn, x, positions, fp8_q, fp8_idx_q, slots, state)
    return fp8_q, fp8_idx_q


def _log_compare(attn, x, positions, fp8_q, fp8_idx_q, slots, state) -> None:
    global _compare_calls
    _compare_calls += 1
    if _compare_calls > 800 and _compare_calls % 200:
        return
    rows = slots.shape[0]
    layer_id = state["layer_id"]
    if torch.unique(slots).numel() != rows:
        # A dummy forward gives several rows one slot: the cache keeps the last
        # writer and cannot be compared by row.
        logger.info(
            "m3_qkv_fused compare layer=%s rows=%d skipped: rows share cache slots",
            layer_id,
            rows,
        )
        return
    from sglang.srt.models.minimax_common.nvidia import qknorm_store

    main = state["main"]
    qkv = attn.fused_qkv_index_proj(x.linear_input())
    ref_q, ref_iq, ref = qknorm_store.reference(
        attn, qkv, attn._qknorm_groups(), positions, main.global_scale, main.page_size
    )
    page, row = slots // main.page_size, slots % main.page_size

    def same(a, b):
        return (a.view(torch.uint8) == b.view(torch.uint8)).float().mean().item()

    parts = [f"q={same(fp8_q, ref_q):.6f}", f"iq={same(fp8_idx_q, ref_iq):.6f}"]
    c = state["caches"]
    got_all = (
        c["k_payload"], c["k_scale"], c["v_payload"], c["v_scale"],
        c["idx_k_payload"], c["idx_k_scale"],
    )  # fmt: skip
    for name, got, want in zip(("K", "K_sf", "V", "V_sf", "iK", "iK_sf"), got_all, ref):
        if got.dim() == 4:  # [rows, kv heads, bytes]
            g, w = got[page, :, row], want[0, :, :rows].transpose(0, 1)
        else:
            g, w = got[page, row], want[0, :rows]
        parts.append(f"{name}={same(g, w):.6f}")
    logger.info(
        "m3_qkv_fused compare mode=%s layer=%s rows=%d bytes same: %s",
        fused_mode(),
        layer_id,
        rows,
        " ".join(parts),
    )
