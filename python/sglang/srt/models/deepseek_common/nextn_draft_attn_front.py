# SPDX-License-Identifier: Apache-2.0
"""NextN draft layer: the MLA attention front in draft decode at M = 1 (SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT).

Replaces, for the NextN (draft) DSA layer in a captured draft-decode step with one token:
  input_layernorm -> fused q/kv_a GEMV -> q_a_layernorm / kv_a_layernorm -> q_b -> w_kc bmm -> E4M3 q cast and the
  E4M3 KV write (set_mla_kv_buffer)
with two PDL launches (``sglang.kernels.ops.attention.mla_draft_front``). Only taken where the stock path would
run the absorb on its side stream under the indexer with the FP8 q cast there (raw-FP8 DSA KV, no RoPE, no indexer
run, BF16 w_kc, no DCP), the pool row is a plain 512-byte row (page size 1) and the token count is 1. Everything
else runs the stock code.

Mechanics: the decoder layer decides once per forward (decide()). When active, its input_layernorm passes the
input through unchanged (the norm moves into FA), prepare_qkv_latent returns FA's latent, and forward_mla takes
qprep() in place of its q/kv block. The outputs it hands on are the same tensors the stock branch produces:
q_nope_out (E4M3 [1, H, 512]), k_nope (normed bf16 [1, 1, 512]), q_nope (bf16 [1, H, 256]), empty q_pe / k_pe, the
carried top-k, and the KV row written (save_kv_cache off).
Numerics: norms in the stock kernel's order (bitwise); GEMVs fp32 in another order (accumulation order only);
casts bitwise.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT.get()


class _State:
    def __init__(self, attn, decoder):
        from sglang.kernels.ops.attention.mla_draft_front import MlaDraftFront

        nh = attn.num_local_heads
        w_kc = attn.w_kc
        self.df = MlaDraftFront(
            decoder.input_layernorm.weight.data,
            attn.fused_qkv_a_proj_with_mqa.weight.data,
            attn.q_a_layernorm.weight.data,
            attn.kv_a_layernorm.weight.data,
            attn.q_b_proj.weight.data,
            w_kc,
            eps=float(decoder.input_layernorm.variance_epsilon),
            eps_q=float(attn.q_a_layernorm.variance_epsilon),
            eps_kv=float(attn.kv_a_layernorm.variance_epsilon),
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
        if not (
            getattr(attn, "use_dsa", False) and getattr(decoder, "is_nextn", False)
        ):
            return False
        if (
            attn.q_lora_rank != 1536
            or attn.kv_lora_rank != 512
            or attn.qk_nope_head_dim != 256
        ):
            return False
        if attn.qk_rope_head_dim != 0 or attn.rotary_emb is not None:
            return False
        if not hasattr(attn, "fused_qkv_a_proj_with_mqa") or hasattr(attn, "q_a_proj"):
            return False
        w = attn.fused_qkv_a_proj_with_mqa.weight
        if (
            w.dtype != torch.bfloat16
            or tuple(w.shape) != (2048, 4096)
            or not w.is_contiguous()
        ):
            return False
        nh = attn.num_local_heads
        if attn.q_b_proj.weight.dtype != torch.bfloat16 or tuple(
            attn.q_b_proj.weight.shape
        ) != (nh * 256, 1536):
            return False
        if (
            attn.w_kc is None
            or attn.w_kc.dtype != torch.bfloat16
            or tuple(attn.w_kc.shape) != (nh, 256, 512)
        ):
            return False
        if decoder.input_layernorm.weight.dtype != torch.bfloat16:
            return False
        if not attn._decode_absorb_on_alt_stream():
            return False
        return True
    except Exception as e:  # noqa
        logger.warning("NextN draft attention front static check failed: %s", e)
        return False


def _kv_target(attn, forward_batch):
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
        if getattr(pool, "dsa_kv_cache_store_fp8", False) or getattr(
            pool, "fp8_cast_on_write", False
        ):
            return None
        if getattr(pool, "write_loc_is_dcp_resolved", False) or getattr(
            pool, "dcp_replicated", False
        ):
            return None
        if MP.get_parallel().attn_dcp_size != 1:
            return None
        if pool.dtype != torch.float8_e4m3fn or pool.store_dtype != torch.uint8:
            return None
        buf = pool.kv_buffer[attn.attn_mqa.layer_id - pool.start_layer]
        if (
            buf.dtype != torch.uint8
            or buf.dim() != 3
            or buf.shape[1] != 1
            or buf.shape[2] != 512
        ):
            return None
        if buf.stride(0) != 512 or buf.stride(2) != 1:
            return None
        if (
            getattr(pool, "requires_physical_write_loc", False)
            and not forward_batch.out_cache_loc_is_physical
        ):
            return None
        loc = forward_batch.out_cache_loc
        if (
            loc is None
            or loc.numel() != 1
            or loc.dtype not in (torch.int64, torch.int32)
            or not loc.is_contiguous()
        ):
            return None
        return buf, loc
    except Exception as e:  # noqa
        logger.warning("NextN draft attention front KV target check failed: %s", e)
        return None


def decide(decoder, hidden_states, forward_batch, prev_topk_indices) -> bool:
    """Called by the decoder layer before its attention boundary; sets attn._nextn_draft_front_on."""
    attn = decoder.self_attn
    attn._nextn_draft_front_on = False
    attn._nextn_draft_front_norm_folded = False
    if not ENABLED or not getattr(decoder, "is_nextn", False):
        return False
    ok = getattr(attn, "_nextn_draft_front_static", None)
    if ok is None:
        ok = _static_ok(attn, decoder)
        attn._nextn_draft_front_static = ok
        logger.info(
            "NextN draft attention front on layer %s: static eligibility %s",
            getattr(attn, "layer_id", "?"),
            ok,
        )
    if not ok:
        return False
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as F,
    )

    fm = forward_batch.forward_mode
    if not fm.is_decode_or_idle() or not get_is_capture_mode():
        return False
    if (
        hidden_states.dim() != 2
        or hidden_states.shape != (1, 4096)
        or hidden_states.dtype != torch.bfloat16
    ):
        return False
    if not hidden_states.is_contiguous():
        return False
    if attn.should_run_indexer(prev_topk_indices):
        return False
    if not (
        F._DSA_DECODE_ABSORB_SPLIT_STREAMS
        and F._DSA_QFP8_ON_ALT
        and attn.dsa_decode_absorb_under_indexer
    ):
        return False
    try:
        from sglang.srt.layers.attention.dsa_backend import uses_raw_fp8_dsa_kv_layout
        from sglang.srt.runtime_context import get_exec

        if not uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend):
            return False
        if attn.is_dcp_q_replicate_phase(forward_batch):
            return False
    except Exception as e:  # noqa
        logger.warning("NextN draft attention front runtime check failed: %s", e)
        return False
    if _kv_target(attn, forward_batch) is None:
        return False
    st = getattr(attn, "_nextn_draft_front_state", None)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            logger.warning(
                "NextN draft attention front: first eligible call is inside graph capture; stock path for this graph"
            )
            return False
        attn._nextn_draft_front_state = st = _State(attn, decoder)
        logger.info(
            "NextN draft attention front active (draft decode M=1, %d heads)", st.nh
        )
    _install_norm_bypass(decoder)
    attn._nextn_draft_front_on = True
    return True


def _install_norm_bypass(decoder):
    norm = decoder.input_layernorm
    if getattr(norm, "_nextn_draft_front_wrapped", False):
        return
    orig = norm.forward
    attn = decoder.self_attn

    def forward(x, *args, **kwargs):
        if getattr(attn, "_nextn_draft_front_on", False) and not args and not kwargs:
            attn._nextn_draft_front_norm_folded = (
                True  # FA applies this norm (bitwise, the stock kernel's order)
            )
            return x
        return orig(x, *args, **kwargs)

    norm.forward = forward
    norm._nextn_draft_front_wrapped = True


def front_a(attn, hidden_states) -> torch.Tensor:
    """prepare_qkv_latent replacement: the raw layer input in, the [1, 2048] latent out (FA)."""
    st = attn._nextn_draft_front_state
    byp = bool(getattr(attn, "_nextn_draft_front_norm_folded", False))
    if st.byp_seen is None or st.byp_seen != byp:
        st.byp_seen = byp
        logger.info(
            "NextN draft attention front: input norm %s",
            "folded into FA" if byp else "stock (FA takes the normed input)",
        )
    st.lat = st.df.front_a(hidden_states.view(-1), donorm=byp)
    return st.lat.view(1, -1)


def qprep(attn, latent, forward_batch, prev_topk_indices):
    """forward_mla's q/kv block replacement (FB). Returns
    (q_nope, q_pe, k_pe, k_nope, q_nope_out_alt, topk_indices, latent_cache)."""
    from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk

    st = attn._nextn_draft_front_state
    buf, loc = _kv_target(attn, forward_batch)
    st.df.qprep(st.qout, buf, loc, 512, qnope_out=st.qnope, kvn_out=st.kvn)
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
