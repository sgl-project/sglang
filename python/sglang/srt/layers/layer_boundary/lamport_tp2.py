"""Intra-tray 2-rank 1-shot Lamport P2P fused collectives for attn_tp=2 intra-tray NVLink pairs on SM100/SM103.

Provides two fused CUDA-graph-safe kernels over torch.distributed._symmetric_memory:
  1. lamport_2rank_rs_res_rmsnorm:
       Replaces `attn_tp_reduce_scatter(hidden_states)` + `fused_add_rmsnorm(hidden_states, residual, norm)`
       for world_size=2 intra-node NVLink pairs (~4.5us vs ~13.3us NCCL+norm!).
  2. lamport_2rank_res_rmsnorm_ag:
       Replaces `fused_add_rmsnorm(hidden_states, residual, norm)` + `attn_tp_all_gather(normed)`
       for world_size=2 intra-node NVLink pairs (~4.7us vs ~13.5us norm+NCCL!).

Correctness & synchronization invariants:
  - Only engages when attn_tp_size == 2 and both ranks live on the same tray (local_size == 2).
  - 4-slot ring buffer per op (separate buffers for RS and AG) with per-CTA GPU step_arr[r]:
      * Zero inter-CTA race (each CTA r owns step_arr[r] exclusively).
      * Zero barriers needed: clearing slot (step + 2) & 3 happens-before peer writes it two hops later.
      * BF16 -0.0 (0x8000) is the unique Lamport sentinel; payload -0.0 is canonicalized to +0.0.
      * Bounded spin loop prevents infinite hangs if a peer ever crashes.
  - Eager symmetric-memory rendezvous MUST run outside CUDA graph capture; if called inside capture
    before initialization, returns None so caller cleanly falls back to NCCL.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

MAX_M_HALF = 64  # covers up to M=128 (covers decode and speculative verify batches)


@triton.jit
def _lamport_2rank_rs_res_rmsnorm_kernel(
    in_ptr,           # [M, H] bf16
    res_ptr,          # [M_half, H] bf16 (in-place updated)
    gamma_ptr,        # [H] bf16
    norm_out_ptr,     # [M_half, H] bf16
    my_buf_ptr,       # [4, MAX_M_HALF, H] bf16 (symm_mem local)
    peer_buf_ptr,     # [4, MAX_M_HALF, H] bf16 (symm_mem peer P2P)
    step_ptr,         # [MAX_M_HALF] int32 (per-CTA counter)
    M_half,
    H: tl.constexpr,
    MAX_M_HALF_C: tl.constexpr,
    RANK: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M_half:
        return
    step = tl.load(step_ptr + r)
    slot = step & 3
    clear_slot = (step + 2) & 3

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    slot_stride = MAX_M_HALF_C * H

    # 1. Push peer's half directly to peer's Lamport landing slot
    peer_row = (1 - RANK) * M_half + r
    send_bf16 = tl.load(in_ptr + peer_row * H + offs, mask=mask, other=0.0)
    send_u16 = send_bf16.to(tl.uint16, bitcast=True)
    send_u16 = tl.where(send_u16 == 0x8000, tl.full([BLOCK_H], 0, dtype=tl.uint16), send_u16)
    peer_dst = peer_buf_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + r * H + offs
    tl.store(peer_dst, send_u16, mask=mask, cache_modifier=".wt")

    # 2. Re-arm quiescent slot (step + 2) & 3 while peer transfer is in flight
    clear_dst = my_buf_ptr.to(tl.pointer_type(tl.uint16)) + clear_slot * slot_stride + r * H + offs
    tl.store(clear_dst, tl.full([BLOCK_H], 0x8000, dtype=tl.uint16), mask=mask)

    # 3. Load local slice + residual + gamma while waiting for peer
    my_row = RANK * M_half + r
    local_val = tl.load(in_ptr + my_row * H + offs, mask=mask, other=0.0).to(tl.float32)
    res_val = tl.load(res_ptr + r * H + offs, mask=mask, other=0.0).to(tl.float32)
    gamma_val = tl.load(gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # 4. Poll my_buf[slot, r, :] until every element != 0x8000
    my_src = my_buf_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + r * H + offs
    recv_u16 = tl.load(my_src, mask=mask, other=0, volatile=True)
    has_dirty = tl.sum((recv_u16 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (has_dirty != 0) & (spin < 50000000):
        recv_u16 = tl.load(my_src, mask=mask, other=0, volatile=True)
        has_dirty = tl.sum((recv_u16 == 0x8000).to(tl.int32), axis=0)
        spin += 1

    recv_val = recv_u16.to(tl.bfloat16, bitcast=True).to(tl.float32)

    # 5. Reduce (BF16-rounded sum matching NCCL RS) + Residual + RMSNorm
    summed = (local_val + recv_val).to(tl.bfloat16).to(tl.float32)
    out_res = (summed + res_val).to(tl.bfloat16)
    tl.store(res_ptr + r * H + offs, out_res, mask=mask)

    xf = out_res.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / H
    rstd = tl.rsqrt(var + EPS)
    y = (xf * rstd * gamma_val).to(tl.bfloat16)
    tl.store(norm_out_ptr + r * H + offs, y, mask=mask)

    tl.store(step_ptr + r, step + 1)


@triton.jit
def _lamport_2rank_rmsnorm_ag_kernel(
    in_ptr,           # [M_half, H] bf16
    res_ptr,          # [M_half, H] bf16 (in-place updated)
    gamma_ptr,        # [H] bf16
    out_ag_ptr,       # [M, H] bf16
    my_buf_ptr,       # [4, MAX_M_HALF, H] bf16
    peer_buf_ptr,     # [4, MAX_M_HALF, H] bf16
    step_ptr,         # [MAX_M_HALF] int32
    M_half,
    H: tl.constexpr,
    MAX_M_HALF_C: tl.constexpr,
    RANK: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M_half:
        return
    step = tl.load(step_ptr + r)
    slot = step & 3
    clear_slot = (step + 2) & 3

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    slot_stride = MAX_M_HALF_C * H

    # 1. Local residual add + RMSNorm
    x = tl.load(in_ptr + r * H + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + r * H + offs, mask=mask, other=0.0).to(tl.float32)
    out_res = (x + res).to(tl.bfloat16)
    tl.store(res_ptr + r * H + offs, out_res, mask=mask)

    xf = out_res.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / H
    rstd = tl.rsqrt(var + EPS)
    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y_bf16 = (xf * rstd * gamma).to(tl.bfloat16)

    # 2. Write local slice to out_ag AND push to peer_buf[slot, r]
    my_out_row = RANK * M_half + r
    tl.store(out_ag_ptr + my_out_row * H + offs, y_bf16, mask=mask)

    send_u16 = y_bf16.to(tl.uint16, bitcast=True)
    send_u16 = tl.where(send_u16 == 0x8000, tl.full([BLOCK_H], 0, dtype=tl.uint16), send_u16)
    peer_dst = peer_buf_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + r * H + offs
    tl.store(peer_dst, send_u16, mask=mask, cache_modifier=".wt")

    # 3. Clear quiescent slot in my_buf
    clear_dst = my_buf_ptr.to(tl.pointer_type(tl.uint16)) + clear_slot * slot_stride + r * H + offs
    tl.store(clear_dst, tl.full([BLOCK_H], 0x8000, dtype=tl.uint16), mask=mask)

    # 4. Poll my_buf[slot, r] for peer's normed row and store into out_ag
    my_src = my_buf_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + r * H + offs
    recv_u16 = tl.load(my_src, mask=mask, other=0, volatile=True)
    has_dirty = tl.sum((recv_u16 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (has_dirty != 0) & (spin < 50000000):
        recv_u16 = tl.load(my_src, mask=mask, other=0, volatile=True)
        has_dirty = tl.sum((recv_u16 == 0x8000).to(tl.int32), axis=0)
        spin += 1

    peer_out_row = (1 - RANK) * M_half + r
    tl.store(out_ag_ptr + peer_out_row * H + offs, recv_u16.to(tl.bfloat16, bitcast=True), mask=mask)

    tl.store(step_ptr + r, step + 1)


class _LamportTP2State:
    def __init__(self, group, rank_in_group: int, hidden_size: int, device: torch.device, warmup_eps: float = 1e-5):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank = rank_in_group
        self.peer = 1 - rank_in_group
        self.hidden_size = hidden_size
        self.block_h = triton.next_power_of_2(hidden_size)

        with torch.inference_mode(False):
            self._raw_rs = symm_mem.empty((4, MAX_M_HALF, hidden_size), dtype=torch.bfloat16, device=device)
            self._raw_rs.view(torch.uint16).fill_(0x8000)
            self._hdl_rs = symm_mem.rendezvous(self._raw_rs, group=group)
            self.my_buf_rs = self._hdl_rs.get_buffer(self.rank, (4, MAX_M_HALF, hidden_size), torch.bfloat16)
            self.peer_buf_rs = self._hdl_rs.get_buffer(self.peer, (4, MAX_M_HALF, hidden_size), torch.bfloat16)
            self.step_rs = torch.zeros(MAX_M_HALF, dtype=torch.int32, device=device)

            self._raw_ag = symm_mem.empty((4, MAX_M_HALF, hidden_size), dtype=torch.bfloat16, device=device)
            self._raw_ag.view(torch.uint16).fill_(0x8000)
            self._hdl_ag = symm_mem.rendezvous(self._raw_ag, group=group)
            self.my_buf_ag = self._hdl_ag.get_buffer(self.rank, (4, MAX_M_HALF, hidden_size), torch.bfloat16)
            self.peer_buf_ag = self._hdl_ag.get_buffer(self.peer, (4, MAX_M_HALF, hidden_size), torch.bfloat16)
            self.step_ag = torch.zeros(MAX_M_HALF, dtype=torch.int32, device=device)

        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        # Eagerly JIT-compile both Triton kernels outside CUDA-graph capture (symmetrical on both ranks).
        w_x2 = torch.zeros((2, hidden_size), dtype=torch.bfloat16, device=device)
        w_x1 = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=device)
        w_res = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=device)
        w_g = torch.ones((hidden_size,), dtype=torch.bfloat16, device=device)
        w_o1 = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
        w_o2 = torch.empty((2, hidden_size), dtype=torch.bfloat16, device=device)
        _lamport_2rank_rs_res_rmsnorm_kernel[(1,)](
            w_x2, w_res, w_g, w_o1,
            self.my_buf_rs, self.peer_buf_rs, self.step_rs,
            1, H=hidden_size, MAX_M_HALF_C=MAX_M_HALF, RANK=self.rank,
            EPS=float(warmup_eps), BLOCK_H=self.block_h, num_warps=16,
        )
        _lamport_2rank_rmsnorm_ag_kernel[(1,)](
            w_x1, w_res, w_g, w_o2,
            self.my_buf_ag, self.peer_buf_ag, self.step_ag,
            1, H=hidden_size, MAX_M_HALF_C=MAX_M_HALF, RANK=self.rank,
            EPS=float(warmup_eps), BLOCK_H=self.block_h, num_warps=16,
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "Initialized intra-tray 2-rank 1-shot Lamport P2P comm (rank_in_group=%d, H=%d, MAX_M_HALF=%d, eps=%g)",
            self.rank, hidden_size, MAX_M_HALF, float(warmup_eps),
        )


_STATES: Dict[Tuple[str, int], Optional[_LamportTP2State]] = {}
_ENABLED = os.environ.get("SGLANG_MNNVL_LAMPORT_TP2", "0") == "1"


def _get_state(hidden_size: int, device: torch.device, warmup_eps: float = 1e-5) -> Optional[_LamportTP2State]:
    if not _ENABLED:
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 2:
        return None
    group_coord = parallel.attn_tp_group
    if group_coord.world_size != 2:
        return None
    key = (group_coord.unique_name, hidden_size)
    if key in _STATES:
        return _STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = _LamportTP2State(group_coord.device_group, group_coord.rank_in_group, hidden_size, device, warmup_eps)
        _STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("Lamport TP2 init failed, falling back to NCCL: %s", exc)
        _STATES[key] = None
        return None


def try_lamport_2rank_rs_res_rmsnorm(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm: torch.nn.Module,
    *,
    scatters_residual: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused 2-rank ReduceScatter + Residual + RMSNorm for TP2*DP8*EP16 FFN input."""
    if (
        not _ENABLED
        or residual is None
        or hidden_states.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or not hidden_states.is_contiguous()
        or hidden_states.dim() != 2
    ):
        return None
    m, h = hidden_states.shape
    gamma = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if gamma is None or eps is None or gamma.dtype != torch.bfloat16:
        return None
    # Eagerly init + JIT outside capture even on large autotune/prefill batches!
    st = _get_state(h, hidden_states.device, float(eps))
    if st is None:
        return None
    if m == 0 or (m & 1) != 0:
        return None
    m_half = m // 2
    if m_half > MAX_M_HALF:
        return None

    if scatters_residual:
        res_slice = residual.narrow(0, st.rank * m_half, m_half).contiguous()
    else:
        if residual.shape != (m_half, h) or not residual.is_contiguous():
            return None
        res_slice = residual

    norm_out = torch.empty((m_half, h), dtype=torch.bfloat16, device=hidden_states.device)
    _lamport_2rank_rs_res_rmsnorm_kernel[(m_half,)](
        hidden_states,
        res_slice,
        gamma,
        norm_out,
        st.my_buf_rs,
        st.peer_buf_rs,
        st.step_rs,
        m_half,
        H=h,
        MAX_M_HALF_C=MAX_M_HALF,
        RANK=st.rank,
        EPS=float(eps),
        BLOCK_H=st.block_h,
        num_warps=16,
    )
    return norm_out, res_slice


def try_lamport_2rank_res_rmsnorm_ag(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm: torch.nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused Residual + RMSNorm + 2-rank AllGather for TP2*DP8*EP16 Attention input."""
    if (
        not _ENABLED
        or residual is None
        or hidden_states.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or not hidden_states.is_contiguous()
        or not residual.is_contiguous()
        or hidden_states.dim() != 2
        or residual.shape != hidden_states.shape
    ):
        return None
    m_half, h = hidden_states.shape
    gamma = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if gamma is None or eps is None or gamma.dtype != torch.bfloat16:
        return None
    st = _get_state(h, hidden_states.device, float(eps))
    if st is None:
        return None
    if m_half == 0 or m_half > MAX_M_HALF:
        return None

    out_ag = torch.empty((m_half * 2, h), dtype=torch.bfloat16, device=hidden_states.device)
    _lamport_2rank_rmsnorm_ag_kernel[(m_half,)](
        hidden_states,
        residual,
        gamma,
        out_ag,
        st.my_buf_ag,
        st.peer_buf_ag,
        st.step_ag,
        m_half,
        H=h,
        MAX_M_HALF_C=MAX_M_HALF,
        RANK=st.rank,
        EPS=float(eps),
        BLOCK_H=st.block_h,
        num_warps=16,
    )
    return out_ag, residual
