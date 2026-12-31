# SPDX-License-Identifier: Apache-2.0
"""H146 ABS6 serving hook (SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH=1, default off): the target DSA layers' verify absorb chain in one
clustered launch.

Replaces, in forward_mla's absorb-under-indexer branch on alt_stream for a target-verify step with M <= 8 rows:
  q_b GEMM -> w_kc bmm -> E4M3 q copy_ (QFP8_ON_ALT) -> E4M3 KV write (set_mla_kv_buffer)
with h146_abs6_kernels.Abs6 (same stream, same inputs: the normed q and k_nope). Taken only where the stock path is
the raw-FP8 DSA route with no RoPE, BF16 q_b / w_kc, no DCP, no q replication, and the KV write is
MLATokenToKVPool's plain path (E4M3 cast + row scatter at DCP size 1, page rows of 512 bytes, slot 0 skipped).
The per-layer state (A-fragment weight blob, output buffers, compiled kernel) is built at post_load_weights, so the
captured graphs take it. Outputs handed on are the stock branch's: q_nope / q_pe views of a [M, H, 256] bf16 buffer,
k_pe, and q_nope_out_alt E4M3 [M, H, 512]; the KV rows are written (save_kv_cache off).
Numerics: GEMMs fp32 in another order (Q2); bf16 roundings at the served points; E4M3 casts bitwise.
SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH_CONFIG="cph,nst,evf,wkreg,qfirst" (default 4,11,0,0,1). SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH=2: also gated after the indexer
logits completion on its own stream (layers/h146_gate.py).
"""
from __future__ import annotations

import logging
import os

import torch

from sglang.srt.presets.glm53_flash import C1, TP4_C1, TP8_C1, TP16_C1

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH", "0").strip() not in ("", "0")
_DRAFT_EXTEND = C1 and os.environ.get("SGLANG_OPT_DSA_DRAFT_EXTEND_ABSORB_ONE_LAUNCH", "0") == "1"
_CFG = os.environ.get("SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH_CONFIG", "")
MAXM = 8


def _cfg():
    vals = [4, 11, 0, 0, 1]
    if _CFG:
        for i, v in enumerate(_CFG.split(",")[:5]):
            vals[i] = int(v)
    return vals


class _State:
    def __init__(self, attn):
        from sglang.srt.models.deepseek_common import h146_abs6_kernels as K

        cph, nst, evf, wkreg, qfirst = _cfg()
        self.nh = attn.num_local_heads
        self.ab = K.Abs6(attn.q_b_proj.weight.data, attn.w_kc, cph=cph, nst=nst, evf=evf, wkreg=wkreg, qfirst=qfirst)
        dev = attn.w_kc.device
        self.qout = torch.empty(MAXM * self.nh * 512, dtype=torch.uint8, device=dev)
        self.qnope = torch.empty(MAXM, self.nh, 256, dtype=torch.bfloat16, device=dev)


def _draft_heads_ok(attn) -> bool:
    if attn.num_local_heads == 16:
        return TP4_C1
    if os.environ.get("SGLANG_OPT_DSA_WIDE_DRAFT_EXTEND") != "1":
        return False
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    # The first six CTAs own one KV write each. Every remaining block
    # contributes to its local head only, with four blocks per head.
    return (
        ((TP8_C1 and p.attn_tp_size == 8) or (TP16_C1 and p.attn_tp_size == 16))
        and p.tp_size == p.attn_tp_size
        and p.attn_dcp_size == 1
        and attn.num_heads == 64
        and attn.num_local_heads == 64 // p.attn_tp_size
        and _cfg()[0] == 4
    )


def _static_ok(attn, *, draft=False) -> bool:
    try:
        if not getattr(attn, "use_dsa", False) or bool(getattr(attn, "is_nextn", False)) != draft:
            return False
        if draft and (
            not getattr(attn, "dsa_absorb_under_indexer_draft_extend", False)
            or not _draft_heads_ok(attn)
            or attn.alt_stream is None
        ):
            return False
        if not getattr(attn, "dsa_decode_absorb_under_indexer", False):
            return False
        if attn.q_lora_rank != 1536 or attn.kv_lora_rank != 512 or attn.qk_nope_head_dim != 256:
            return False
        if attn.qk_rope_head_dim != 0 or attn.rotary_emb is not None:
            return False
        nh = attn.num_local_heads
        w = attn.q_b_proj.weight
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (nh * 256, 1536) or getattr(attn.q_b_proj, "bias", None) is not None:
            return False
        if attn.w_kc is None or attn.w_kc.dtype != torch.bfloat16 or tuple(attn.w_kc.shape) != (nh, 256, 512):
            return False
        if not attn._decode_absorb_on_alt_stream():
            return False
        return True
    except Exception as e:  # noqa
        logger.warning("H146 ABS6 static check failed: %s", e)
        return False


def prepare_model(model) -> int:
    """post_load_weights hook: build the state of every eligible target DSA layer (outside any graph capture)."""
    if not ENABLED:
        return 0
    n = 0
    layers = getattr(getattr(model, "model", model), "layers", [])
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or getattr(attn, "_h146_state", None) is not None:
            continue
        ok = _static_ok(attn)
        attn._h146_static = ok
        if ok:
            attn._h146_state = _State(attn)
            n += 1
    logger.warning("H146 ABS6: %d target DSA layers prepared (cfg %s)", n, _cfg())
    return n


def prepare_nextn(model) -> None:
    """Pack the draft weights after the loader has materialized w_kc.

    The extend graph has one row per candidate including the bonus token.
    Retain every KV write, including the rejected suffix used for padding.
    Repacking on refit prevents a stale copy of either projection.
    """
    if not (ENABLED and _DRAFT_EXTEND):
        return
    attn = getattr(getattr(model.model, "decoder", None), "self_attn", None)
    if attn is None:
        return
    attn._h146_state = None
    if not _static_ok(attn, draft=True):
        return
    if not attn.w_kc.is_cuda or torch.cuda.get_device_capability(attn.w_kc.device) != (10, 3):
        return
    attn._h146_state = _State(attn)
    if attn.num_local_heads == 16:
        logger.info("H146 ABS6 prepared TP4 draft extend")
    else:
        logger.info("H146 ABS6 prepared draft extend with %d local heads", attn.num_local_heads)


def _kv_target(attn, forward_batch, m):
    """(pool row buffer [N, 1, 512] uint8, out_cache_loc [m]) where the stock write is MLATokenToKVPool's plain
    path: .to(e4m3) + set_mla_kv_buffer_dcp_sharded_triton at DCP size 1; else None."""
    try:
        from sglang.srt.mem_cache import memory_pool as MP
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        T = MP.MLATokenToKVPool
        pool = get_token_to_kv_pool()
        lid = attn.attn_mqa.layer_id
        if type(pool).set_mla_kv_buffer is MP.HybridLinearKVPool.set_mla_kv_buffer:
            kv = pool.layer_router.layer(lid)
            inner, lid2 = kv.view, kv.view_layer_id
        elif isinstance(pool, T):
            inner, lid2 = pool, lid
        else:
            return None
        if not isinstance(inner, T) or getattr(MP, "_is_hip", False):
            return None
        for meth in ("_write_mla_kv_buffer", "set_mla_kv_buffer", "_scatter_mla_rows"):
            if getattr(type(inner), meth) is not getattr(T, meth):
                return None
        if getattr(inner, "dsa_kv_cache_store_fp8", False):
            return None
        if getattr(inner, "write_loc_is_dcp_resolved", False) or getattr(inner, "dcp_replicated", False):
            return None
        if MP.get_parallel().attn_dcp_size != 1:
            return None
        if inner.dtype != torch.float8_e4m3fn or inner.store_dtype != torch.uint8:
            return None
        buf = inner.kv_buffer[lid2 - inner.start_layer]
        if buf.dtype != torch.uint8 or buf.dim() != 3 or buf.shape[1] != 1 or buf.shape[2] != 512:
            return None
        if buf.stride(0) != 512 or buf.stride(2) != 1:
            return None
        if getattr(inner, "requires_physical_write_loc", False) and not forward_batch.out_cache_loc_is_physical:
            return None
        loc = forward_batch.out_cache_loc
        if loc is None or loc.numel() != m or loc.dtype not in (torch.int64, torch.int32) or not loc.is_contiguous():
            return None
        return buf, loc
    except Exception as e:  # noqa
        logger.warning("H146 ABS6 KV target check failed: %s", e)
        return None


def try_run(attn, q, k_nope, latent_cache, forward_batch, alt_stream=None):
    """Called inside the stock alt_stream block (k_nope already [M, 1, 512]). Returns
    (q_nope, q_pe, k_pe, q_nope_out_alt) with the KV rows written, or None (stock path)."""
    st = getattr(attn, "_h146_state", None)
    if st is None:
        return None
    from sglang.srt.model_executor.runner import get_is_capture_mode

    fm = forward_batch.forward_mode
    draft = getattr(attn, "is_nextn", False)
    if draft:
        if not (_DRAFT_EXTEND and fm.is_draft_extend_v2() and q.shape[0] == 6):
            return None
    elif not fm.is_target_verify():
        return None
    if not get_is_capture_mode():
        return None
    if q.dim() != 2 or q.dtype != torch.bfloat16 or q.shape[1] != 1536 or q.stride(1) != 1:
        return None
    m = q.shape[0]
    if not (1 <= m <= MAXM) or (q.data_ptr() % 16) or (q.stride(0) % 8):
        return None
    kn = k_nope.reshape(m, -1) if k_nope.dim() == 3 else k_nope
    if kn.shape != (m, 512) or kn.dtype != torch.bfloat16 or kn.stride(1) != 1 or (kn.data_ptr() % 16) or (kn.stride(0) % 8):
        return None
    tgt = _kv_target(attn, forward_batch, m)
    if tgt is None:
        if not getattr(attn, "_h146_warned", False):
            attn._h146_warned = True
            logger.info("H146 ABS6: layer %s KV target not eligible; stock path", getattr(attn, "layer_id", "?"))
        return None
    buf, loc = tgt
    qnope = st.qnope[:m]
    from sglang.srt.layers import h146_gate as G

    if G.MODE == 2 and alt_stream is not None:
        gs, had = G.take()
        gs.wait_stream(alt_stream)
        with torch.cuda.stream(gs):
            st.ab(q, kn, st.qout, buf, loc, 512, qnope_out=qnope)
        alt_stream.wait_stream(gs)
        if not getattr(attn, "_h146_gate_logged", False):
            attn._h146_gate_logged = True
            logger.info("H146 ABS6 gate on layer %s: logits event %s", getattr(attn, "layer_id", "?"), had)
    else:
        st.ab(q, kn, st.qout, buf, loc, 512, qnope_out=qnope)
    if not getattr(attn, "_h146_logged", False):
        attn._h146_logged = True
        logger.info("H146 ABS6 active on layer %s (M=%d, %d heads) draft=%s", getattr(attn, "layer_id", "?"), m, st.nh, draft)
    q_nope, q_pe, k_pe = attn._split_q_nope_pe(qnope, latent_cache)
    q_out = st.qout[: m * st.nh * 512].view(torch.float8_e4m3fn).view(m, st.nh, 512)
    return q_nope, q_pe, k_pe, q_out
