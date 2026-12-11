"""Runtime coordinator for opt-in SM103 GEMM + Lamport TP4 + MLA layer-boundary fusions.

All optimizations are strictly default-off via `SGLANG_MLA_COMM_FUSION_*` environment variables and
preserve lossless BF16/FP32 activations and pure-BF16 speculative draft layers.

Opt-in environment variables (all default OFF):
  - SGLANG_MLA_COMM_FUSION_CLAMP_ONCE   : Cache `torch.clamp(lengths, max=topk)` once per
                                          forward batch on target verify steps.
  - SGLANG_MLA_COMM_FUSION_OPROJ_PUSH   : Fused SM103 `OprojPushTgvKernel` + NVRTC 3-CTA-cluster
                                          PDL `lamport_rs_add_norm`.
  - SGLANG_MLA_COMM_FUSION_QA_PUSH      : Fused `pdl_add3_rms_norm` + Multicast `QaPush`
                                          (local M/4 rows, N=2624 or N=2784 with fused indexer
                                          `wk+weights_proj`) + POLL-mode `mla_qkv_a_rmsnorm`.
  - SGLANG_MLA_COMM_FUSION_KVSTORE      : Fuse `k_pe` RoPE + unscaled FP8 KV cache scatter into
                                          `mla_qkv_a_rmsnorm`.
  - SGLANG_MLA_COMM_FUSION_UK_QPACK     : Fused SM103 16-head `W_UK` BMM + `q_pe` RoPE +
                                          unscaled FP8 query pack.
  - SGLANG_MLA_COMM_FUSION_SHARED_CAP   : Route shared-expert GEMMs (`M <= 32`) to CTA-capped
                                          CuTeDSL BF16 tactics to reduce SM contention.
  - SGLANG_MLA_COMM_FUSION_SHARED_DEFER : Defer shared-expert residual addition into the
                                          next-layer fused `pdl_add3_rms_norm` when `QA_PUSH` is on.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


MLA_COMM_CLAMP_ONCE = _env_on("SGLANG_MLA_COMM_FUSION_CLAMP_ONCE")
MLA_COMM_OPROJ_PUSH = _env_on("SGLANG_MLA_COMM_FUSION_OPROJ_PUSH")
MLA_COMM_QA_PUSH = _env_on("SGLANG_MLA_COMM_FUSION_QA_PUSH")
MLA_COMM_KVSTORE_FUSE = _env_on("SGLANG_MLA_COMM_FUSION_KVSTORE")
MLA_COMM_UK_QPACK = _env_on("SGLANG_MLA_COMM_FUSION_UK_QPACK")
MLA_COMM_SHARED_CAP = _env_on("SGLANG_MLA_COMM_FUSION_SHARED_CAP")
MLA_COMM_SHARED_DEFER = _env_on("SGLANG_MLA_COMM_FUSION_SHARED_DEFER")

# ---------------------------------------------------------------------------
# Lazy per-group Symmetric-Memory State Singletons
# ---------------------------------------------------------------------------
_RS_STATE = None
_RS_FAILED = False
_AG_STATE = None
_AG_FAILED = False
_DUMMY_FP8: Dict[int, torch.Tensor] = {}
_DUMMY_FP8_K: Dict[int, torch.Tensor] = {}
_DUMMY_FP8_K_ROPE: Dict[int, torch.Tensor] = {}
_DUMMY_AG_OUT: Dict[int, torch.Tensor] = {}
_LOGGED_KEYS: set = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED_KEYS:
        _LOGGED_KEYS.add(key)
        logger.info("[MLA-COMM] " + msg, *args)


def _get_attn_tp():
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    return p.attn_tp_size, p.attn_tp_rank, p.attn_tp_group


def _is_extend() -> bool:
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    return bool(get_is_extend_in_batch())


def get_rs_state(device: torch.device):
    global _RS_STATE, _RS_FAILED
    if _RS_STATE is not None:
        return _RS_STATE
    if _RS_FAILED or not MLA_COMM_OPROJ_PUSH:
        return None
    tp_size, tp_rank, tp_group = _get_attn_tp()
    if tp_size != 4 or tp_group is None:
        _RS_FAILED = True
        return None
    try:
        from sglang.srt.layers.layer_boundary.lamport_rs_norm import LamportRSState
        _RS_STATE = LamportRSState(tp_group.device_group, tp_rank, device)
        if tp_rank == 0:
            _log_once("rs_init", "LamportRSState initialized (TP4 rank0, 3-stage symm_mem RS)")
        return _RS_STATE
    except Exception as e:
        _RS_FAILED = True
        logger.warning("[MLA-COMM] LamportRSState init failed, falling back to standard Lamport TP4: %s", e)
        return None


def get_ag_state(device: torch.device):
    global _AG_STATE, _AG_FAILED
    if _AG_STATE is not None:
        return _AG_STATE
    if _AG_FAILED or not MLA_COMM_QA_PUSH:
        return None
    tp_size, tp_rank, tp_group = _get_attn_tp()
    if tp_size != 4 or tp_group is None:
        _AG_FAILED = True
        return None
    try:
        from sglang.srt.layers.layer_boundary.qa_push import LamportAGState
        _AG_STATE = LamportAGState(tp_group.device_group, tp_rank, device)
        if tp_rank == 0:
            _log_once("ag_init", "LamportAGState initialized (TP4 rank0, NVSwitch multicast_ptr=0x%x)", _AG_STATE.mc_ptr)
        return _AG_STATE
    except Exception as e:
        _AG_FAILED = True
        logger.warning("[MLA-COMM] LamportAGState init failed, falling back to standard Lamport TP4: %s", e)
        return None


def warm_mla_comm_states(device: torch.device) -> None:
    """Eagerly allocate symmetric-memory, NVRTC module & dummy buffers BEFORE CUDA graph capture."""
    if MLA_COMM_OPROJ_PUSH:
        get_rs_state(device)
        from sglang.srt.layers.layer_boundary.lamport_rs_norm import _rs_norm_kernel
        _rs_norm_kernel(device.index)
    if MLA_COMM_QA_PUSH:
        get_ag_state(device)
        _dummy_ag_placeholder(128, 6144, device)
    if MLA_COMM_UK_QPACK or MLA_COMM_KVSTORE_FUSE:
        dummy_fp8(device)
        dummy_fp8_k(128, device)
        dummy_fp8_k_rope(128, device)


def dummy_fp8(device: torch.device) -> torch.Tensor:
    dev = device.index
    t = _DUMMY_FP8.get(dev)
    if t is None:
        t = torch.empty((1,), dtype=torch.float8_e4m3fn, device=device)
        _DUMMY_FP8[dev] = t
    return t


def dummy_fp8_k(rows: int, device: torch.device) -> torch.Tensor:
    dev = device.index
    buf = _DUMMY_FP8_K.get(dev)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, 256), 1, 512), dtype=torch.float8_e4m3fn, device=device)
        _DUMMY_FP8_K[dev] = buf
    return buf[:rows]


def dummy_fp8_k_rope(rows: int, device: torch.device) -> torch.Tensor:
    dev = device.index
    buf = _DUMMY_FP8_K_ROPE.get(dev)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, 256), 1, 64), dtype=torch.float8_e4m3fn, device=device)
        _DUMMY_FP8_K_ROPE[dev] = buf
    return buf[:rows]


def _dummy_ag_placeholder(rows: int, hidden: int, device: torch.device) -> torch.Tensor:
    assert hidden == 6144
    dev = device.index
    buf = _DUMMY_AG_OUT.get(dev)
    if buf is None or buf.shape[0] < rows:
        buf = torch.empty((max(rows, 256), 6144), dtype=torch.bfloat16, device=device)
        _DUMMY_AG_OUT[dev] = buf
    return buf[:rows]


# ---------------------------------------------------------------------------
# 1. OprojPush + NVRTC 3-CTA-Cluster PDL LamportRsNorm Handoff
# ---------------------------------------------------------------------------
_OPROJ_ARMED: bool = False
_OPROJ_PUSHED_TENSOR: Optional[torch.Tensor] = None


def arm_oproj_push(enabled: bool, forward_batch=None) -> None:
    global _OPROJ_ARMED, _OPROJ_PUSHED_TENSOR
    mode_ok = True
    if forward_batch is not None:
        m = forward_batch.forward_mode
        mode_ok = bool(m.is_decode() or m.is_target_verify() or m.is_draft_extend_v2())
    _OPROJ_ARMED = bool(enabled) and mode_ok
    _OPROJ_PUSHED_TENSOR = None


def disarm_oproj_push() -> None:
    """Disarm OprojPush after self_attn returns WITHOUT clearing _OPROJ_PUSHED_TENSOR
    so mlp_boundary.prepare -> try_lamport_rs_add_norm can consume the pushed result."""
    global _OPROJ_ARMED
    _OPROJ_ARMED = False


def try_oproj_push(attn_bmm_output: torch.Tensor, o_proj_module) -> Optional[torch.Tensor]:
    """Called inside _finish_absorb_output right before module.o_proj(attn_bmm_output)."""
    global _OPROJ_ARMED, _OPROJ_PUSHED_TENSOR
    if not _OPROJ_ARMED:
        return None
    _OPROJ_ARMED = False
    if not MLA_COMM_OPROJ_PUSH or _is_extend():
        return None
    if (
        attn_bmm_output.ndim != 2
        or attn_bmm_output.dtype != torch.bfloat16
        or attn_bmm_output.shape[1] != 4096
        or attn_bmm_output.shape[0] <= 0
        or attn_bmm_output.shape[0] > 128
        or (attn_bmm_output.shape[0] % 4) != 0
    ):
        return None
    w = getattr(o_proj_module, "weight", None)
    b = getattr(o_proj_module, "bias", None)
    if w is None or b is not None or w.dtype != torch.bfloat16 or w.shape != (6144, 4096):
        return None
    state = get_rs_state(attn_bmm_output.device)
    if state is None:
        return None
    x_c = attn_bmm_output.contiguous()
    dummy = state.run_oproj_push(x_c, w.T, pdl=True)
    _OPROJ_PUSHED_TENSOR = dummy
    _log_once("oproj_push_active", "OprojPushTgvKernel engaged (M=%d, shape=6144x4096)", x_c.shape[0])
    return dummy


def try_lamport_rs_add_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm,
    scatters_residual: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Called in prepare.py::_attn_tp_reduce_scatter_update_read before standard Lamport TP4 RS."""
    global _OPROJ_PUSHED_TENSOR
    pushed = _OPROJ_PUSHED_TENSOR is not None and hidden_states is _OPROJ_PUSHED_TENSOR
    _OPROJ_PUSHED_TENSOR = None
    if not MLA_COMM_OPROJ_PUSH:
        return None
    if not pushed:
        # Only use fused RS+Norm when OprojPush actually pushed (otherwise standard Lamport TP4 handles plain RS cleanly)
        return None
    state = get_rs_state(hidden_states.device)
    if state is None:
        return None
    m_full = hidden_states.shape[0]
    m_q = m_full // 4
    if scatters_residual and residual.shape[0] == m_full:
        r_slice = residual[state.rank * m_q : (state.rank + 1) * m_q].contiguous()
    else:
        r_slice = residual.contiguous()
    norm_out, res_out = state.run_rs_add_norm(
        hidden_states, r_slice, norm.weight, float(norm.variance_epsilon), pushed=True
    )
    _log_once("lamport_rs_norm_active", "lamport_rs_add_norm engaged (M_full=%d -> M_q=%d)", m_full, m_q)
    return norm_out, res_out


# ---------------------------------------------------------------------------
# 2. Deferred MoE (routed + shared) + QaPush (Multicast) + POLL Norm+KVStore
# ---------------------------------------------------------------------------
_DEFERRED_SHARED: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
_QA_ARMED_CTX: Optional[Tuple[object, object, object]] = None  # (attn, forward_batch, prev_topk_indices)


def maybe_defer_shared_add(routed: torch.Tensor, shared: Optional[torch.Tensor], allow: bool) -> Optional[torch.Tensor]:
    """If allowed, stash (routed, shared) so next layer's pdl_add3_rms_norm fuses the add."""
    global _DEFERRED_SHARED
    if (
        allow
        and MLA_COMM_QA_PUSH
        and shared is not None
        and not _is_extend()
        and routed.dtype == torch.bfloat16
        and shared.dtype == torch.bfloat16
        and routed.shape == shared.shape
        and routed.ndim == 2
        and routed.shape[1] == 6144
        and 0 < routed.shape[0] <= 32
    ):
        _DEFERRED_SHARED = (routed, shared)
        return routed
    return None


def flush_deferred_shared(hidden_states: torch.Tensor) -> torch.Tensor:
    """If a deferred shared_output was NOT consumed by QaPush, materialize routed + shared now."""
    global _DEFERRED_SHARED
    if _DEFERRED_SHARED is None:
        return hidden_states
    routed, shared = _DEFERRED_SHARED
    _DEFERRED_SHARED = None
    if hidden_states is routed:
        return routed + shared
    return hidden_states


def arm_qa_push(attn, forward_batch, prev_topk_indices, capture_gathered) -> None:
    global _QA_ARMED_CTX
    if (
        MLA_COMM_QA_PUSH
        and capture_gathered is None
        and not _is_extend()
        and attn is not None
        and getattr(attn, "q_lora_rank", None) == 2048
        and getattr(attn, "kv_lora_rank", None) == 512
        and getattr(attn, "qk_rope_head_dim", None) == 64
        and not hasattr(attn, "q_a_proj")
        and not hasattr(attn, "prepare_attention_output_gate")
        and getattr(attn, "fused_qkv_a_proj_with_mqa", None) is not None
    ):
        _QA_ARMED_CTX = (attn, forward_batch, prev_topk_indices)
    else:
        _QA_ARMED_CTX = None


def clear_qa_push_arm() -> None:
    global _QA_ARMED_CTX
    _QA_ARMED_CTX = None


def _get_or_build_fused_qkv_a_idx_weight(attn) -> Optional[torch.Tensor]:
    """Return prebuilt [fused_qkv_a (2624) ; wk (128) ; weights_proj (32)] -> (2784, 6144) BF16.

    NEVER allocates/concatenates inside CUDA graph capture (a capture-time torch.cat is only
    recorded in that single graph and leaves uninitialized garbage for every other graph!).
    """
    cached = getattr(attn, "_mla_comm_w_qa_idx_2784", None)
    if cached is not None:
        return cached
    if getattr(attn, "_mla_comm_w_qa_idx_ineligible", False):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    w_qa = getattr(attn.fused_qkv_a_proj_with_mqa, "weight", None)
    idx = getattr(attn, "indexer", None)
    if w_qa is None or idx is None or w_qa.dtype != torch.bfloat16 or w_qa.shape != (2624, 6144):
        attn._mla_comm_w_qa_idx_ineligible = True
        return None
    w_idx = getattr(idx, "_wk_gate_weight", None)
    if w_idx is None and getattr(idx, "use_dsa_indexer_fusion", False):
        wk_wp = getattr(idx, "wk_weights_proj", None)
        if wk_wp is not None and getattr(wk_wp, "bias", None) is None:
            w_idx = getattr(wk_wp, "weight", None)
    if w_idx is None or w_idx.dtype != torch.bfloat16 or w_idx.shape != (160, 6144):
        attn._mla_comm_w_qa_idx_ineligible = True
        return None
    # Verify indexer will take the _fused_q_prepare_and_store -> _fused_k_weights path
    if not (getattr(idx, "use_dsa_indexer_fusion", False) or getattr(idx, "_wk_gate_weight", None) is not None):
        attn._mla_comm_w_qa_idx_ineligible = True
        return None
    merged = torch.cat([w_qa.data, w_idx.data], dim=0).contiguous()
    attn._mla_comm_w_qa_idx_2784 = merged
    _log_once("qa_idx_weight_built", "Prebuilt fused [qkv_a; wk; weights_proj] (2784, 6144) outside CUDA graph capture")
    return merged


def prebuild_qa_idx_weights(attn) -> None:
    """Eagerly build attn._mla_comm_w_qa_idx_2784 outside CUDA graph capture (e.g. during autotune/eager pass)."""
    if not MLA_COMM_QA_PUSH or attn is None:
        return
    if getattr(attn, "_mla_comm_w_qa_idx_2784", None) is not None or getattr(attn, "_mla_comm_w_qa_idx_ineligible", False):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    if getattr(attn, "fused_qkv_a_proj_with_mqa", None) is None or getattr(attn, "indexer", None) is None:
        return
    _get_or_build_fused_qkv_a_idx_weight(attn)


def try_qa_push_at_boundary(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Called from add_norm.py::_lamport_4rank_gathering_read before standard 6144-col Lamport TP4 AG."""
    global _QA_ARMED_CTX, _DEFERRED_SHARED
    ctx = _QA_ARMED_CTX
    _QA_ARMED_CTX = None

    # Always resolve deferred shared_output first!
    shared_opt = None
    if _DEFERRED_SHARED is not None:
        d_routed, d_shared = _DEFERRED_SHARED
        _DEFERRED_SHARED = None
        if hidden_states is d_routed:
            shared_opt = d_shared

    if ctx is None or not MLA_COMM_QA_PUSH or residual is None:
        if shared_opt is not None:
            # Materialize before falling back to standard Lamport TP4
            hidden_states.add_(shared_opt)
        return None

    attn, forward_batch, prev_topk_indices = ctx
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.shape[1] != 6144
        or hidden_states.shape[0] <= 0
        or hidden_states.shape[0] > 32
        or residual.shape != hidden_states.shape
        or residual.dtype != torch.bfloat16
        or getattr(norm, "weight", None) is None
        or norm.weight.dtype != torch.bfloat16
    ):
        if shared_opt is not None:
            hidden_states.add_(shared_opt)
        return None

    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()):
        if shared_opt is not None:
            hidden_states.add_(shared_opt)
        return None

    w_qa_base = getattr(attn.fused_qkv_a_proj_with_mqa, "weight", None)
    if (
        w_qa_base is None
        or getattr(attn.fused_qkv_a_proj_with_mqa, "bias", None) is not None
        or w_qa_base.dtype != torch.bfloat16
        or w_qa_base.shape != (2624, 6144)
    ):
        if shared_opt is not None:
            hidden_states.add_(shared_opt)
        return None

    runs_idx = bool(getattr(attn, "use_dsa", False) and attn.should_run_indexer(prev_topk_indices))
    if runs_idx:
        # Indexer only routes through _fused_q_prepare_and_store -> _fused_k_weights on decode / target_verify
        if not (mode.is_decode_or_idle() or mode.is_target_verify()):
            if shared_opt is not None:
                hidden_states.add_(shared_opt)
            return None
        w_qa = _get_or_build_fused_qkv_a_idx_weight(attn)
        if w_qa is None:
            # Indexer needs [M, 6144] x -> cannot skip 6144-col AG on this layer
            if shared_opt is not None:
                hidden_states.add_(shared_opt)
            return None
        n_cols = 2784
        extract_idx = 160
    else:
        w_qa = w_qa_base
        n_cols = 2624
        extract_idx = 0

    state = get_ag_state(hidden_states.device)
    if state is None:
        if shared_opt is not None:
            hidden_states.add_(shared_opt)
        return None

    from sglang.srt.layers.layer_boundary.qa_push import pdl_add3_rms_norm

    m_q = hidden_states.shape[0]
    rows_total = m_q * 4
    norm_local, res_out = pdl_add3_rms_norm(
        hidden_states, shared_opt, residual, norm.weight, float(norm.variance_epsilon)
    )
    state.run_qa_push(norm_local, w_qa, rows_total=rows_total, pdl=True)
    attn._mla_comm_qa_pushed = (rows_total, n_cols, extract_idx)
    _log_once(
        f"qa_push_{n_cols}_{m_q}",
        "QaPush Multicast engaged (M_q=%d -> M=%d, N=%d, add3=%s)",
        m_q, rows_total, n_cols, shared_opt is not None,
    )
    return _dummy_ag_placeholder(rows_total, 6144, hidden_states.device), res_out


def _get_kv_store_params(attn, forward_batch):
    """Return (kv_buf_2d, loc_1d, reserved_skip_index) if raw-FP8 MLA KV store can be fused."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    backend = getattr(forward_batch, "attn_backend", None) or get_attn_backend()
    if getattr(backend, "kv_layers", None) is None:
        return None
    kv_buf = backend.kv_layers.read(attn.attn_mqa.layer_id).key()
    if kv_buf is None:
        return None
    if kv_buf.dtype == torch.uint8:
        kv_buf = kv_buf.view(torch.float8_e4m3fn)
    if kv_buf.dtype != torch.float8_e4m3fn:
        return None
    if kv_buf.shape[-1] != 576:
        return None
    if not kv_buf.is_contiguous():
        return None
    kv_2d = kv_buf.view(-1, 576)
    write_loc = KVWriteLoc.for_layer(forward_batch, attn.attn_mqa)
    loc = getattr(write_loc, "full_loc", None)
    if loc is None:
        loc = getattr(write_loc, "loc", None)
    if loc is None:
        return None
    # Slot 0 is reserved for CUDA-graph padding in set_mla_kv_buffer_triton
    return kv_2d, loc, 0


def consume_qa_push_norm_kvstore(attn, forward_batch, positions: torch.Tensor):
    """Called at top of forward_absorb_prepare when attn._mla_comm_qa_pushed is set.

    Returns (q_norm, k_nope_or_dummy, latent_cache_or_dummy) matching fused_qkv_a_rmsnorm contract.
    """
    pushed = getattr(attn, "_mla_comm_qa_pushed", None)
    if pushed is None:
        return None
    attn._mla_comm_qa_pushed = None
    rows_total, n_cols, extract_idx = pushed
    state = get_ag_state(positions.device)
    assert state is not None

    can_fuse_kv = (
        MLA_COMM_KVSTORE_FUSE
        and MLA_COMM_UK_QPACK  # UK_QPACK handles q_fp8 directly so BF16 k_nope/k_pe are not needed
        and attn.rotary_emb is not None
        and attn._fuse_rope_for_trtllm_mla(forward_batch)
        and forward_batch.attn_cp_metadata is None
        and getattr(attn, "num_local_heads", 0) == 16
        and getattr(attn, "w_kc", None) is not None
        and attn.w_kc.dtype == torch.bfloat16
    )
    kv_params = _get_kv_store_params(attn, forward_batch) if can_fuse_kv else None
    if kv_params is not None:
        kv_2d, loc, skip_idx = kv_params
        if positions.shape[0] < rows_total or loc.shape[0] < rows_total or kv_2d.shape[0] <= 0:
            kv_params = None

    if kv_params is not None:
        kv_2d, loc, skip_idx = kv_params
        q_norm, _, _, idx_out = state.run_poll_norm_kvstore(
            rows_total,
            n_cols,
            attn.q_a_layernorm.weight,
            float(attn.q_a_layernorm.variance_epsilon),
            attn.kv_a_layernorm.weight,
            float(attn.kv_a_layernorm.variance_epsilon),
            positions=positions,
            cos_sin_cache=attn.rotary_emb.cos_sin_cache,
            is_neox=bool(attn.rotary_emb.is_neox_style),
            kv_buffer=kv_2d,
            loc=loc,
            reserved_skip_index=skip_idx,
            fuse_kv_store=True,
            write_kv_out=False,
            extract_idx_dim=extract_idx,
            use_pdl=True,
        )
        attn._kv_cache_saved_early = True
        if idx_out is not None and getattr(attn, "indexer", None) is not None:
            attn.indexer._mla_comm_precomputed_kw = idx_out
        _log_once("qa_poll_kvstore", "POLL mla_qkv_a_rmsnorm + fused FP8 KV store engaged (M=%d, N=%d)", rows_total, n_cols)
        # Dummy BF16 placeholders for k_nope & latent_cache (never read when UK_QPACK + saved_early!)
        df = dummy_fp8(positions.device)
        return q_norm, df, df
    else:
        q_norm, kv_norm, kpe_raw, idx_out = state.run_poll_norm_kvstore(
            rows_total,
            n_cols,
            attn.q_a_layernorm.weight,
            float(attn.q_a_layernorm.variance_epsilon),
            attn.kv_a_layernorm.weight,
            float(attn.kv_a_layernorm.variance_epsilon),
            fuse_kv_store=False,
            write_kv_out=True,
            extract_idx_dim=extract_idx,
            use_pdl=True,
        )
        if idx_out is not None and getattr(attn, "indexer", None) is not None:
            attn.indexer._mla_comm_precomputed_kw = idx_out
        # Reconstruct latent_cache [M, 576] = [kv_norm_placeholder | kpe_raw]
        latent = torch.empty((rows_total, 576), dtype=torch.bfloat16, device=positions.device)
        latent[:, 512:].copy_(kpe_raw)
        return q_norm, kv_norm, latent


def try_standalone_norm_kvstore(attn, src: torch.Tensor, forward_batch, positions: torch.Tensor):
    """Non-QaPush layers (dense layers 0..2, draft layers): fuse q_a_norm + kv_a_norm + k_pe RoPE + FP8 KV store."""
    if (
        not MLA_COMM_KVSTORE_FUSE
        or not MLA_COMM_UK_QPACK  # Only skip writing BF16 k_nope/k_pe when UK_QPACK handles Q!
        or src.dtype != torch.bfloat16
        or src.ndim != 2
        or src.shape[1] != 2624
        or src.shape[0] <= 0
        or src.shape[0] > 128
        or attn.rotary_emb is None
        or not attn._fuse_rope_for_trtllm_mla(forward_batch)
        or forward_batch.attn_cp_metadata is not None
        or getattr(attn, "num_local_heads", 0) != 16
        or getattr(attn, "w_kc", None) is None
        or attn.w_kc.dtype != torch.bfloat16
    ):
        return None
    kv_params = _get_kv_store_params(attn, forward_batch)
    if kv_params is None:
        return None
    kv_2d, loc, skip_idx = kv_params
    if positions.shape[0] < src.shape[0] or loc.shape[0] < src.shape[0] or kv_2d.shape[0] <= 0:
        return None
    from sglang.srt.layers.layer_boundary.qa_push import run_standalone_norm_kvstore

    q_norm = run_standalone_norm_kvstore(
        src,
        attn.q_a_layernorm.weight,
        float(attn.q_a_layernorm.variance_epsilon),
        attn.kv_a_layernorm.weight,
        float(attn.kv_a_layernorm.variance_epsilon),
        positions=positions,
        cos_sin_cache=attn.rotary_emb.cos_sin_cache,
        is_neox=bool(attn.rotary_emb.is_neox_style),
        kv_buffer=kv_2d,
        loc=loc,
        reserved_skip_index=skip_idx,
        use_pdl=True,
    )
    attn._kv_cache_saved_early = True
    _log_once("standalone_kvstore", "Standalone fused mla_qkv_a_rmsnorm + FP8 KV store engaged (M=%d)", src.shape[0])
    df = dummy_fp8(src.device)
    return q_norm, df, df


# ---------------------------------------------------------------------------
# 3. UkQpackKernel (16-head W_UK BMM + q_pe RoPE + unscaled FP8 pack)
# ---------------------------------------------------------------------------
def try_uk_qpack(
    attn,
    q: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    llama_4_scaling,
) -> Optional[torch.Tensor]:
    """Run UkQpackKernel when KV cache was already saved early by MLA-comm KVStoreFuse!

    Returns q_fp8 [M, 16, 576] float8_e4m3fn or None to fall back.
    """
    if (
        not MLA_COMM_UK_QPACK
        or not getattr(attn, "_kv_cache_saved_early", False)
        or llama_4_scaling is not None
        or attn.rotary_emb is None
        or not attn._fuse_rope_for_trtllm_mla(forward_batch)
        or getattr(attn, "num_local_heads", 0) != 16
        or getattr(attn, "kv_lora_rank", 0) != 512
        or getattr(attn, "qk_nope_head_dim", 0) != 192
        or getattr(attn, "qk_rope_head_dim", 0) != 64
        or getattr(attn, "use_deep_gemm_bmm", False)
        or getattr(attn, "w_kc", None) is None
        or attn.w_kc.dtype != torch.bfloat16
        or q.dtype != torch.bfloat16
        or q.ndim != 3
        or q.shape[0] <= 0
        or q.shape[0] > 128
        or q.shape[1] != 16
        or q.shape[2] != 256
    ):
        return None
    from sglang.srt.layers.layer_boundary.uk_qpack import run_uk_qpack

    q_nope, q_pe = q.split([192, 64], dim=-1)
    q_fp8 = run_uk_qpack(
        attn.w_kc,
        q_nope,
        q_pe,
        positions,
        attn.rotary_emb.cos_sin_cache,
        bool(attn.rotary_emb.is_neox_style),
    )
    _log_once("uk_qpack_active", "UkQpackKernel (16-head W_UK + q_pe RoPE + FP8) engaged (M=%d)", q.shape[0])
    return q_fp8


def try_mla_comm_verify_qprep_on_side(
    attn,
    q: torch.Tensor,
    forward_batch,
) -> Optional[Tuple[torch.cuda.Stream, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run UkQpackKernel on attn._verify_qprep_stream in parallel with target-verify topk
    when KV cache was already stored early by MLA-comm KVStoreFuse."""
    if not MLA_COMM_UK_QPACK or not getattr(attn, "_kv_cache_saved_early", False):
        return None
    side = getattr(attn, "_verify_qprep_stream", None)
    if side is None:
        return None
    cur = torch.cuda.current_stream()
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        q_fp8 = try_uk_qpack(attn, q, forward_batch.positions, forward_batch, None)
    if q_fp8 is None:
        return None
    df = dummy_fp8(q.device)
    _log_once("uk_qpack_side", "UkQpackKernel engaged on verify_qprep side stream (M=%d)", q.shape[0])
    return side, q_fp8, df, df
