# SPDX-License-Identifier: Apache-2.0
"""H143 DFRONT serving hook: the MTP draft layer's attention front in draft decode at M = 1 (SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT=1).

Replaces, for the NextN (draft) DSA layer in a captured draft-decode step with one token:
  input_layernorm -> fused q/kv_a GEMV -> q_a_layernorm / kv_a_layernorm -> q_b -> w_kc bmm -> E4M3 q cast and the
  E4M3 KV write (set_mla_kv_buffer)
with two PDL launches (h143_dfront_kernels.FA / FB). Only taken where the stock path would take the H26
absorb-stream branch with QFP8_ON_ALT (raw-FP8 DSA KV, no RoPE, no indexer run, BF16 w_kc, no DCP), the pool row
is a plain 512-byte row (page size 1) and the token count is 1. Everything else runs the stock code.

Mechanics: the decoder layer decides once per forward (decide()). When active, its input_layernorm passes the
input through unchanged (the norm moves into FA), prepare_qkv_latent returns FA's latent, and forward_mla takes
qprep() in place of its q/kv block. The outputs it hands on are the same tensors the stock branch produces:
q_nope_out (E4M3 [1, H, 512]), k_nope (normed bf16 [1, 1, 512]), q_nope (bf16 [1, H, 256]), empty q_pe / k_pe, the
carried top-k, and the KV row written (save_kv_cache off).
Numerics: norms in the served kernel's order (bitwise); GEMVs fp32 in another order (Q2); casts bitwise.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.presets.glm53_flash import C1, log_dispatch_once

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT", "0").strip() not in ("", "0")
_CFG = os.environ.get("SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT_CONFIG", "")  # "ncta_a,g,trig_a,trig_b,poll_ns,clu"


# 1 = replace M1 as well, 2 = only process M2-M4. Keep M1 independent.
_MMA = "0" if C1 else os.environ.get("SGLANG_OPT_NEXTN_DRAFT_FRONT_MMA", "0")


def _cfg():
    vals = [128, 8, 1, 0, 0, 1]
    if _CFG:
        for i, v in enumerate(_CFG.split(",")[:6]):
            vals[i] = int(v)
    return vals


class _State:
    def __init__(self, attn, decoder):
        from sglang.srt.models.deepseek_common import h143_dfront_kernels as K

        nh = attn.num_local_heads
        w_kc = attn.w_kc
        ncta_a, g, ta, tb, pns, clu = _cfg()
        self.df = K.DFront(
            decoder.input_layernorm.weight.data,
            attn.fused_qkv_a_proj_with_mqa.weight.data,
            attn.q_a_layernorm.weight.data,
            attn.kv_a_layernorm.weight.data,
            attn.q_b_proj.weight.data,
            w_kc,
            eps=float(decoder.input_layernorm.variance_epsilon),
            eps_q=float(attn.q_a_layernorm.variance_epsilon),
            eps_kv=float(attn.kv_a_layernorm.variance_epsilon),
            ncta_a=ncta_a, g=g, trig_a_early=ta, trig_b_early=tb, poll_ns=pns, clu=clu,
        )
        dev = w_kc.device
        self.nh = nh
        self.qout = torch.empty(nh * 512, dtype=torch.uint8, device=dev)
        self.qnope = torch.empty(nh * 256, dtype=torch.bfloat16, device=dev)
        self.kvn = torch.empty(512, dtype=torch.bfloat16, device=dev)
        self.lat = None
        self.byp_seen = None


def _static_ok(attn, decoder) -> bool:
    try:
        if not (getattr(attn, "use_dsa", False) and getattr(decoder, "is_nextn", False)):
            return False
        if attn.q_lora_rank != 1536 or attn.kv_lora_rank != 512 or attn.qk_nope_head_dim != 256:
            return False
        if attn.qk_rope_head_dim != 0 or attn.rotary_emb is not None:
            return False
        if not hasattr(attn, "fused_qkv_a_proj_with_mqa") or hasattr(attn, "q_a_proj"):
            return False
        w = attn.fused_qkv_a_proj_with_mqa.weight
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (2048, 4096) or not w.is_contiguous():
            return False
        nh = attn.num_local_heads
        if attn.q_b_proj.weight.dtype != torch.bfloat16 or tuple(attn.q_b_proj.weight.shape) != (nh * 256, 1536):
            return False
        if attn.w_kc is None or attn.w_kc.dtype != torch.bfloat16 or tuple(attn.w_kc.shape) != (nh, 256, 512):
            return False
        if decoder.input_layernorm.weight.dtype != torch.bfloat16:
            return False
        if not attn._decode_absorb_on_alt_stream():
            return False
        return True
    except Exception as e:  # noqa
        logger.warning("H143 DFRONT static check failed: %s", e)
        return False


def _kv_target(attn, forward_batch, rows=1):
    """(pool row buffer [N, 1, 512] uint8, out_cache_loc) where the stock write is MLATokenToKVPool's plain path:
    .to(e4m3) + set_mla_kv_buffer_dcp_sharded_triton at DCP size 1 (row loc, reserved slot 0 skipped); else None."""
    try:
        from sglang.srt.mem_cache import memory_pool as MP
        from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

        T = MP.MLATokenToKVPool
        pool = get_token_to_kv_pool()
        if not isinstance(pool, T) or getattr(MP, "_is_hip", False):
            return None
        for m in ("_write_mla_kv_buffer", "set_mla_kv_buffer", "_scatter_mla_rows"):
            if getattr(type(pool), m) is not getattr(T, m):
                return None
        if getattr(pool, "dsa_kv_cache_store_fp8", False) or getattr(pool, "fp8_cast_on_write", False):
            return None
        if getattr(pool, "write_loc_is_dcp_resolved", False) or getattr(pool, "dcp_replicated", False):
            return None
        if MP.get_parallel().attn_dcp_size != 1:
            return None
        if pool.dtype != torch.float8_e4m3fn or pool.store_dtype != torch.uint8:
            return None
        buf = pool.kv_buffer[attn.attn_mqa.layer_id - pool.start_layer]
        if buf.dtype != torch.uint8 or buf.dim() != 3 or buf.shape[1] != 1 or buf.shape[2] != 512:
            return None
        if buf.stride(0) != 512 or buf.stride(2) != 1:
            return None
        if getattr(pool, "requires_physical_write_loc", False) and not forward_batch.out_cache_loc_is_physical:
            return None
        loc = forward_batch.out_cache_loc
        if loc is None or loc.numel() != rows or loc.dtype not in (torch.int64, torch.int32) or not loc.is_contiguous():
            return None
        return buf, loc
    except Exception as e:  # noqa
        logger.warning("H143 DFRONT KV target check failed: %s", e)
        return None


class _MmaState:
    def __init__(self, attn, decoder):
        from sglang.srt.models.deepseek_common.h143_mma import Front

        self.df = Front(
            decoder.input_layernorm.weight.data,
            attn.fused_qkv_a_proj_with_mqa.weight.data,
            attn.q_a_layernorm.weight.data,
            attn.kv_a_layernorm.weight.data,
            attn.q_b_proj.weight.data,
            attn.w_kc,
            float(decoder.input_layernorm.variance_epsilon),
            float(attn.q_a_layernorm.variance_epsilon),
            float(attn.kv_a_layernorm.variance_epsilon),
            early_b=bool(_cfg()[3]),
        )
        self.nh = 16
        dev = attn.w_kc.device
        self.qout = torch.empty(4, 16, 512, dtype=torch.uint8, device=dev)
        self.qnope = torch.empty(4, 16, 256, dtype=torch.bfloat16, device=dev)
        self.kvn = torch.empty(4, 1, 512, dtype=torch.bfloat16, device=dev)


def _mma_eligible(attn, decoder, x, buf):
    if attn.num_local_heads != 16 or not x.is_cuda or x.data_ptr() % 16 or buf.data_ptr() % 16:
        return False
    if torch.cuda.get_device_capability(x.device) != (10, 3):
        return False
    for norm, width in ((decoder.input_layernorm, 4096), (attn.q_a_layernorm, 1536),
                        (attn.kv_a_layernorm, 512)):
        w = norm.weight
        if (w is None or w.shape != (width,) or w.device != x.device
                or w.dtype != torch.bfloat16 or w.data_ptr() % 16):
            return False
    return True


def decide(decoder, hidden_states, forward_batch, prev_topk_indices) -> bool:
    """Called by the decoder layer before its attention boundary; sets attn._h143_on."""
    attn = decoder.self_attn
    attn._h143_on = False
    attn._h143_byp = False
    attn._h143_mma = False
    if not ENABLED or not getattr(decoder, "is_nextn", False):
        return False
    ok = getattr(attn, "_h143_static", None)
    if ok is None:
        ok = _static_ok(attn, decoder)
        attn._h143_static = ok
        logger.info("H143 DFRONT on layer %s: static eligibility %s", getattr(attn, "layer_id", "?"), ok)
    if not ok:
        return False
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla as F

    fm = forward_batch.forward_mode
    if not fm.is_decode_or_idle() or not get_is_capture_mode():
        return False
    if hidden_states.dim() != 2 or hidden_states.shape[1] != 4096 or hidden_states.dtype != torch.bfloat16:
        return False
    if C1 and hidden_states.shape[0] != 1:
        return False
    if not hidden_states.is_contiguous():
        return False
    if attn.should_run_indexer(prev_topk_indices):
        return False
    if not (F._H26_ABSORB_STREAM and F._DSA_QFP8_ON_ALT and attn.dsa_decode_absorb_under_indexer):
        return False
    try:
        from sglang.srt.layers.attention.dsa_backend import uses_raw_fp8_dsa_kv_layout
        from sglang.srt.runtime_context import get_exec

        if not uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend):
            return False
        if attn.is_dcp_q_replicate_phase(forward_batch):
            return False
    except Exception as e:  # noqa
        logger.warning("H143 DFRONT runtime check failed: %s", e)
        return False
    rows = hidden_states.shape[0]
    use_mma = _MMA == "1" or (_MMA == "2" and rows > 1)
    if rows != 1 and not (use_mma and 2 <= rows <= 4):
        return False
    target = _kv_target(attn, forward_batch, rows)
    if target is None:
        return False
    if use_mma and _mma_eligible(attn, decoder, hidden_states, target[0]):
        if getattr(attn, "_h143_mma_state", None) is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            attn._h143_mma_state = _MmaState(attn, decoder)
            logger.info("H143 MMA draft attention enabled for SM103 TP4, first batch %d", rows)
        _install_norm_bypass(decoder)
        attn._h143_mma = attn._h143_on = True
        return True
    if rows != 1:
        return False
    st = getattr(attn, "_h143_state", None)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            logger.warning("H143 DFRONT: first eligible call is inside graph capture; stock path for this graph")
            return False
        attn._h143_state = st = _State(attn, decoder)
        logger.info("H143 DFRONT active (draft decode M=1, %d heads)", st.nh)
    _install_norm_bypass(decoder)
    attn._h143_on = True
    return True


def _install_norm_bypass(decoder):
    norm = decoder.input_layernorm
    if getattr(norm, "_h143_wrapped", False):
        return
    orig = norm.forward
    attn = decoder.self_attn

    def forward(x, *args, **kwargs):
        if getattr(attn, "_h143_on", False) and not args and not kwargs:
            attn._h143_byp = True  # FA applies this norm (bitwise, the served kernel's order)
            return x
        return orig(x, *args, **kwargs)

    norm.forward = forward
    norm._h143_wrapped = True


def front_a(attn, hidden_states) -> torch.Tensor:
    """prepare_qkv_latent replacement: the raw layer input in, the [1, 2048] latent out (FA)."""
    byp = bool(getattr(attn, "_h143_byp", False))
    if attn._h143_mma:
        return attn._h143_mma_state.df.front_a(hidden_states, byp)
    st = attn._h143_state
    if st.byp_seen is None or st.byp_seen != byp:
        st.byp_seen = byp
        logger.info("H143 DFRONT: input norm %s", "folded into FA" if byp else "stock (FA takes the normed input)")
    st.lat = st.df.front_a(hidden_states.view(-1), donorm=byp)
    return st.lat.view(1, -1)


def qprep(attn, latent, forward_batch, prev_topk_indices):
    """forward_mla's q/kv block replacement (FB). Returns
    (q_nope, q_pe, k_pe, k_nope, q_nope_out_alt, topk_indices, latent_cache)."""
    from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk

    if attn._h143_mma:
        st = attn._h143_mma_state
        m = latent.shape[0]
        buf, loc = _kv_target(attn, forward_batch, m)
        st.df.qprep(st.qout, buf, loc, st.qnope, st.kvn)
        log_dispatch_once("h143_mma", __file__, rows=m)
        q_nope, q_pe = st.qnope[:m].split([256, 0], dim=-1)
        cache = latent[:, 1536:]
        k_pe = cache[:, 512:].unsqueeze(1)
        attn._kv_cache_saved_early = True
        topk = maybe_capture_indexer_topk(attn.layer_id, prev_topk_indices)
        return (q_nope, q_pe, k_pe, st.kvn[:m],
                st.qout[:m].view(torch.float8_e4m3fn), topk, cache)
    st = attn._h143_state
    buf, loc = _kv_target(attn, forward_batch)
    st.df.qprep(st.qout, buf, loc, 512, qnope_out=st.qnope, kvn_out=st.kvn)
    log_dispatch_once("h143_dfront", __file__, rows=1)
    nh = st.nh
    q = st.qnope.view(1, nh, 256)
    q_nope, q_pe = q.split([256, 0], dim=-1)
    latent_cache = latent.view(1, -1)[..., 1536:]
    k_pe = latent_cache[..., 512:].unsqueeze(1)
    k_nope = st.kvn.view(1, 1, 512)
    q_nope_out = st.qout.view(torch.float8_e4m3fn).view(1, nh, 512)
    attn._kv_cache_saved_early = True
    topk_indices = maybe_capture_indexer_topk(attn.layer_id, prev_topk_indices)
    return q_nope, q_pe, k_pe, k_nope, q_nope_out, topk_indices, latent_cache
