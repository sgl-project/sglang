"""Intra-tray 4-rank 1-shot Lamport P2P + 32-rank MNNVL collectives for attn_tp=4 hybrid EP topologies on SM100/SM103.

Provides CUDA-graph-safe kernels over torch.distributed._symmetric_memory:
  [SGLANG_MNNVL_LAMPORT_TP4=1 — Base fused 4-rank intra-tray collectives]
  1. lamport_4rank_rs_res_rmsnorm:
       Replaces `attn_tp_reduce_scatter(hidden_states)` + `fused_add_rmsnorm(hidden_states, residual, norm)`
       for world_size=4 intra-tray NVLink groups (81 calls/step).
  2. lamport_4rank_res_rmsnorm_ag:
       Replaces `fused_add_rmsnorm(hidden_states, residual, norm)` + `attn_tp_all_gather(normed)`
       for world_size=4 intra-tray NVLink groups (74 calls/step).

  [SGLANG_MNNVL_LAMPORT_TP4_EXT=1 — Remaining intra-tray 4-rank NCCL calls -> 0]
  3. lamport_4rank_ag:
       Standalone 4-rank 1-shot Lamport AllGather (`[M_q, H] -> [4*M_q, H]`, BF16).
       Replaces 6x draft complete_output AG + 1x target complete_output AG + 3x dense post-MLP AG.
  4. lamport_4rank_rs:
       Standalone 4-rank 1-shot Lamport ReduceScatter (`[4*M_q, H] -> [M_q, H]`, BF16).
       Safe when `output` aliases `input[RANK*M_q : (RANK+1)*M_q]`.
       Replaces 3x dense layer o_proj 4-rank RS.
  5. lamport_4rank_logits_ag:
       Direct interleaved 4-rank 1-shot Lamport Logits AllGather (`[M, V/4] -> [M, V]`, BF16/FP32).
       Eliminates both the target LM head NCCL AG AND the permute(1,0,2).reshape copy.
  6. lamport_4rank_broadcast_3:
       Fused 4-rank 1-shot Lamport P2P broadcast from attn_tp rank 0 for Eagle verify
       (`predict`, `accept_index`, `num_correct_drafts`), replacing 3 NCCL Broadcasts with 1 kernel.

  [SGLANG_MNNVL_DENSE_TP32_PUSH=1 — Cross-tray 32-rank Dense MLP MNNVL collectives]
  7. try_tp32_mnnvl_ag / try_tp32_mnnvl_rs:
       Routes the 3x 32-rank Dense MLP AllGathers and 3x 32-rank Dense MLP ReduceScatters
       over `tp_group`'s MNNVL multicast PushPlane (`nvlink_comm.all_gather_push` and
       `sp_collective.reduce_scatter_res`) when supported and local shard fits in `push_slot_bytes`.

Correctness & synchronization invariants:
  - 4-rank kernels only engage when attn_tp_size == 4 and all 4 ranks share an intra-tray NVLink domain.
  - Cyclic permutation push schedule ((RANK+1)%4, (RANK+2)%4, (RANK+3)%4) eliminates 3-to-1 NVLink
    incast; polling follows exact arrival order ((RANK-1)%4, (RANK-2)%4, (RANK-3)%4).
  - Separate 4-slot sentinel ring buffer per op (`[4, 3, MAX_M_Q, H]`) with per-CTA GPU `step_arr[cta]`:
      * Zero inter-CTA race (each CTA owns its counter exclusively; safe across CUDA graph buckets).
      * Zero barriers needed: clearing quiescent slot `(step + 2) & 3` happens-before any peer can
        reach `step + 2` and write it.
      * Unique sentinel (`0x8000` for BF16 -0.0, `0x80000000` for FP32 -0.0 / INT32_MIN);
        payload sentinel values are canonicalized to `0` before push.
      * Bounded spin loop prevents infinite hangs if a peer ever crashes.
  - Eager symmetric-memory rendezvous MUST run outside CUDA graph capture; if called inside capture
    before initialization, returns None/False so caller cleanly falls back to NCCL.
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

MAX_M_Q = 64        # covers up to M=256 tokens/DP8 rank (bs=36 @ K=6/7, u_D=9!)
MAX_LOGITS_M = 256  # covers up to M=256 target verify tokens
LOGITS_BLOCK_V = 4096
BCAST_MAX_ELEMS = 2048
MAX_TOPK_M_LOCAL = 64  # covers up to M=256 total rows (bs=32 @ next_n=8!)
TOPK_BLOCK_K = 1024    # 2 CTAs per local row for K=2048 (4 KB/CTA, high NVLink parallelism)


def _cyclic_peer_schedule(rank: int):
    """Return cyclic zero-incast send/recv peer indices and bijective slot mappings for world_size=4.

    Send order: s0=(rank+1)%4, s1=(rank+2)%4, s2=(rank+3)%4.
      Sender `rank` lands in receiver `dst`'s slot `dst_slot(rank, dst) = rank if rank < dst else rank - 1`.
    Recv order: r0=(rank+3)%4, r1=(rank+2)%4, r2=(rank+1)%4 (exact order peers push to us!).
      Receiver `rank` reads sender `src` from local slot `src if src < rank else src - 1`.
    """
    send_peers = [(rank + 1) & 3, (rank + 2) & 3, (rank + 3) & 3]
    send_dst_slots = [rank if rank < p else rank - 1 for p in send_peers]
    recv_peers = [(rank + 3) & 3, (rank + 2) & 3, (rank + 1) & 3]
    recv_src_slots = [p if p < rank else p - 1 for p in recv_peers]
    return send_peers, send_dst_slots, recv_peers, recv_src_slots


# ---------------------------------------------------------------------------
# Base fused 4-rank kernels (SGLANG_MNNVL_LAMPORT_TP4=1)
# ---------------------------------------------------------------------------

@triton.jit
def _lamport_4rank_rs_res_rmsnorm_kernel(
    in_ptr,           # [4 * M_q, H] bf16
    res_ptr,          # [M_q, H] bf16 (in-place updated)
    gamma_ptr,        # [H] bf16
    norm_out_ptr,     # [M_q, H] bf16
    my_buf_ptr,       # [4, 3, MAX_M_Q, H] bf16 (symm_mem local)
    peer_buf0_ptr,    # [4, 3, MAX_M_Q, H] bf16 (peer S0 = (RANK+1)&3)
    peer_buf1_ptr,    # [4, 3, MAX_M_Q, H] bf16 (peer S1 = (RANK+2)&3)
    peer_buf2_ptr,    # [4, 3, MAX_M_Q, H] bf16 (peer S2 = (RANK+3)&3)
    step_ptr,         # [MAX_M_Q] int32 (per-CTA counter)
    M_q,
    H: tl.constexpr,
    MAX_M_Q_C: tl.constexpr,
    RANK: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M_q:
        return
    step = tl.load(step_ptr + r)
    slot = step & 3
    clear_slot = (step + 2) & 3

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    peer_stride = MAX_M_Q_C * H
    slot_stride = 3 * peer_stride
    row_off = r * H + offs
    zero_u16 = tl.full([BLOCK_H], 0, dtype=tl.uint16)
    sent_u16 = tl.full([BLOCK_H], 0x8000, dtype=tl.uint16)

    # 1. Push all 3 remote quarters back-to-back in cyclic permutation order (zero 3-to-1 incast!)
    v_s0 = tl.load(in_ptr + (S0 * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.uint16, bitcast=True)
    v_s0 = tl.where(v_s0 == 0x8000, zero_u16, v_s0)
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST0 * peer_stride + row_off,
        v_s0, mask=mask, cache_modifier=".wt",
    )

    v_s1 = tl.load(in_ptr + (S1 * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.uint16, bitcast=True)
    v_s1 = tl.where(v_s1 == 0x8000, zero_u16, v_s1)
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST1 * peer_stride + row_off,
        v_s1, mask=mask, cache_modifier=".wt",
    )

    v_s2 = tl.load(in_ptr + (S2 * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.uint16, bitcast=True)
    v_s2 = tl.where(v_s2 == 0x8000, zero_u16, v_s2)
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST2 * peer_stride + row_off,
        v_s2, mask=mask, cache_modifier=".wt",
    )

    # 2. Re-arm all 3 quiescent peer slots in my_buf[(step+2)&3] while NVLink pushes are in flight
    my_u16 = my_buf_ptr.to(tl.pointer_type(tl.uint16))
    clear_base = my_u16 + clear_slot * slot_stride + row_off
    tl.store(clear_base + 0 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")

    # 3. Load local quarter + residual while waiting for peers
    acc = tl.load(in_ptr + (RANK * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.float32)
    res_val = tl.load(res_ptr + row_off, mask=mask, other=0.0).to(tl.float32)

    # 4. Poll 3 incoming slots in arrival order and accumulate in FP32 (low register footprint!)
    recv_base = my_u16 + slot * slot_stride + row_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    acc = acc + u0.to(tl.bfloat16, bitcast=True).to(tl.float32)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    acc = acc + u1.to(tl.bfloat16, bitcast=True).to(tl.float32)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    acc = acc + u2.to(tl.bfloat16, bitcast=True).to(tl.float32)

    # 5. BF16-rounded RS output + Residual + RMSNorm
    summed = acc.to(tl.bfloat16).to(tl.float32)
    out_res = (summed + res_val).to(tl.bfloat16)
    tl.store(res_ptr + row_off, out_res, mask=mask)

    xf = out_res.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / H
    rstd = tl.rsqrt(var + EPS)
    gamma_val = tl.load(gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (xf * rstd * gamma_val).to(tl.bfloat16)
    tl.store(norm_out_ptr + row_off, y, mask=mask)

    tl.store(step_ptr + r, step + 1)


@triton.jit
def _lamport_4rank_rmsnorm_ag_kernel(
    in_ptr,           # [M_q, H] bf16
    res_ptr,          # [M_q, H] bf16 (in-place updated)
    gamma_ptr,        # [H] bf16
    out_ag_ptr,       # [4 * M_q, H] bf16
    my_buf_ptr,       # [4, 3, MAX_M_Q, H] bf16
    peer_buf0_ptr,    # [4, 3, MAX_M_Q, H] bf16 (peer S0)
    peer_buf1_ptr,    # [4, 3, MAX_M_Q, H] bf16 (peer S1)
    peer_buf2_ptr,    # [4, 3, MAX_M_Q, H] bf16 (peer S2)
    step_ptr,         # [MAX_M_Q] int32
    M_q,
    H: tl.constexpr,
    MAX_M_Q_C: tl.constexpr,
    RANK: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RPEER0: tl.constexpr,
    RPEER1: tl.constexpr,
    RPEER2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M_q:
        return
    step = tl.load(step_ptr + r)
    slot = step & 3
    clear_slot = (step + 2) & 3

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    peer_stride = MAX_M_Q_C * H
    slot_stride = 3 * peer_stride
    row_off = r * H + offs
    zero_u16 = tl.full([BLOCK_H], 0, dtype=tl.uint16)
    sent_u16 = tl.full([BLOCK_H], 0x8000, dtype=tl.uint16)

    # 1. Local residual add + RMSNorm
    x = tl.load(in_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    out_res = (x + res).to(tl.bfloat16)
    tl.store(res_ptr + row_off, out_res, mask=mask)

    xf = out_res.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / H
    rstd = tl.rsqrt(var + EPS)
    gamma = tl.load(gamma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y_bf16 = (xf * rstd * gamma).to(tl.bfloat16)

    # 2. Push normed row to all 3 peers in cyclic zero-incast order FIRST
    send_u16 = y_bf16.to(tl.uint16, bitcast=True)
    send_u16 = tl.where(send_u16 == 0x8000, zero_u16, send_u16)
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST0 * peer_stride + row_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST1 * peer_stride + row_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST2 * peer_stride + row_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )

    # 3. Write local quarter to out_ag AND clear 3 quiescent slots while pushes are in flight
    tl.store(out_ag_ptr + (RANK * M_q + r) * H + offs, y_bf16, mask=mask)
    my_u16 = my_buf_ptr.to(tl.pointer_type(tl.uint16))
    clear_base = my_u16 + clear_slot * slot_stride + row_off
    tl.store(clear_base + 0 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")

    # 4. Poll 3 incoming slots in arrival order and scatter into out_ag
    recv_base = my_u16 + slot * slot_stride + row_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ag_ptr + (RPEER0 * M_q + r) * H + offs, u0.to(tl.bfloat16, bitcast=True), mask=mask)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ag_ptr + (RPEER1 * M_q + r) * H + offs, u1.to(tl.bfloat16, bitcast=True), mask=mask)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ag_ptr + (RPEER2 * M_q + r) * H + offs, u2.to(tl.bfloat16, bitcast=True), mask=mask)

    tl.store(step_ptr + r, step + 1)


# ---------------------------------------------------------------------------
# Extended 4-rank standalone kernels (SGLANG_MNNVL_LAMPORT_TP4_EXT=1)
# ---------------------------------------------------------------------------

@triton.jit
def _lamport_4rank_ag_plain_kernel(
    in_ptr,           # [M_q, H] bf16
    out_ag_ptr,       # [4 * M_q, H] bf16
    my_buf_ptr,       # [4, 3, MAX_M_Q, H] bf16
    peer_buf0_ptr,
    peer_buf1_ptr,
    peer_buf2_ptr,
    step_ptr,         # [MAX_M_Q] int32
    M_q,
    H: tl.constexpr,
    MAX_M_Q_C: tl.constexpr,
    RANK: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RPEER0: tl.constexpr,
    RPEER1: tl.constexpr,
    RPEER2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M_q:
        return
    step = tl.load(step_ptr + r)
    slot = step & 3
    clear_slot = (step + 2) & 3

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    peer_stride = MAX_M_Q_C * H
    slot_stride = 3 * peer_stride
    row_off = r * H + offs
    zero_u16 = tl.full([BLOCK_H], 0, dtype=tl.uint16)
    sent_u16 = tl.full([BLOCK_H], 0x8000, dtype=tl.uint16)

    x_bf16 = tl.load(in_ptr + row_off, mask=mask, other=0.0)
    send_u16 = x_bf16.to(tl.uint16, bitcast=True)
    send_u16 = tl.where(send_u16 == 0x8000, zero_u16, send_u16)
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST0 * peer_stride + row_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST1 * peer_stride + row_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST2 * peer_stride + row_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )

    my_u16 = my_buf_ptr.to(tl.pointer_type(tl.uint16))
    clear_base = my_u16 + clear_slot * slot_stride + row_off
    tl.store(clear_base + 0 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(out_ag_ptr + (RANK * M_q + r) * H + offs, x_bf16, mask=mask)

    recv_base = my_u16 + slot * slot_stride + row_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ag_ptr + (RPEER0 * M_q + r) * H + offs, u0.to(tl.bfloat16, bitcast=True), mask=mask)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ag_ptr + (RPEER1 * M_q + r) * H + offs, u1.to(tl.bfloat16, bitcast=True), mask=mask)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ag_ptr + (RPEER2 * M_q + r) * H + offs, u2.to(tl.bfloat16, bitcast=True), mask=mask)

    tl.store(step_ptr + r, step + 1)


@triton.jit
def _lamport_4rank_rs_plain_kernel(
    in_ptr,           # [4 * M_q, H] bf16
    out_rs_ptr,       # [M_q, H] bf16 (may alias in_ptr[RANK*M_q : (RANK+1)*M_q]!)
    my_buf_ptr,       # [4, 3, MAX_M_Q, H] bf16
    peer_buf0_ptr,
    peer_buf1_ptr,
    peer_buf2_ptr,
    step_ptr,         # [MAX_M_Q] int32
    M_q,
    H: tl.constexpr,
    MAX_M_Q_C: tl.constexpr,
    RANK: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M_q:
        return
    step = tl.load(step_ptr + r)
    slot = step & 3
    clear_slot = (step + 2) & 3

    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    peer_stride = MAX_M_Q_C * H
    slot_stride = 3 * peer_stride
    row_off = r * H + offs
    zero_u16 = tl.full([BLOCK_H], 0, dtype=tl.uint16)
    sent_u16 = tl.full([BLOCK_H], 0x8000, dtype=tl.uint16)

    # 1. Push 3 remote quarters (all disjoint from out_rs_ptr even when in-place!)
    v_s0 = tl.load(in_ptr + (S0 * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.uint16, bitcast=True)
    v_s0 = tl.where(v_s0 == 0x8000, zero_u16, v_s0)
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST0 * peer_stride + row_off,
        v_s0, mask=mask, cache_modifier=".wt",
    )

    v_s1 = tl.load(in_ptr + (S1 * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.uint16, bitcast=True)
    v_s1 = tl.where(v_s1 == 0x8000, zero_u16, v_s1)
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST1 * peer_stride + row_off,
        v_s1, mask=mask, cache_modifier=".wt",
    )

    v_s2 = tl.load(in_ptr + (S2 * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.uint16, bitcast=True)
    v_s2 = tl.where(v_s2 == 0x8000, zero_u16, v_s2)
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST2 * peer_stride + row_off,
        v_s2, mask=mask, cache_modifier=".wt",
    )

    # 2. Clear quiescent slots and load local quarter into registers before any store to out_rs_ptr
    my_u16 = my_buf_ptr.to(tl.pointer_type(tl.uint16))
    clear_base = my_u16 + clear_slot * slot_stride + row_off
    tl.store(clear_base + 0 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")

    acc = tl.load(in_ptr + (RANK * M_q + r) * H + offs, mask=mask, other=0.0).to(tl.float32)

    recv_base = my_u16 + slot * slot_stride + row_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    acc = acc + u0.to(tl.bfloat16, bitcast=True).to(tl.float32)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    acc = acc + u1.to(tl.bfloat16, bitcast=True).to(tl.float32)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    acc = acc + u2.to(tl.bfloat16, bitcast=True).to(tl.float32)

    tl.store(out_rs_ptr + row_off, acc.to(tl.bfloat16), mask=mask)
    tl.store(step_ptr + r, step + 1)


@triton.jit
def _lamport_4rank_logits_ag_bf16_kernel(
    in_ptr,           # [M, V_q] bf16
    out_ptr,          # [M, 4 * V_q] bf16 (directly interleaved! zero transpose!)
    my_buf_ptr,       # [4, 3, MAX_LOGITS_M, V_q] bf16
    peer_buf0_ptr,
    peer_buf1_ptr,
    peer_buf2_ptr,
    step_ptr,         # [MAX_LOGITS_M * NUM_V_TILES] int32
    M,
    V_Q: tl.constexpr,
    NUM_V_TILES: tl.constexpr,
    MAX_M_C: tl.constexpr,
    RANK: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RPEER0: tl.constexpr,
    RPEER1: tl.constexpr,
    RPEER2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    r = tl.program_id(0)
    t = tl.program_id(1)
    if r >= M:
        return
    cta_id = r * NUM_V_TILES + t
    step = tl.load(step_ptr + cta_id)
    slot = step & 3
    clear_slot = (step + 2) & 3

    v_offs = t * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = v_offs < V_Q
    peer_stride = MAX_M_C * V_Q
    slot_stride = 3 * peer_stride
    buf_off = r * V_Q + v_offs
    zero_u16 = tl.full([BLOCK_V], 0, dtype=tl.uint16)
    sent_u16 = tl.full([BLOCK_V], 0x8000, dtype=tl.uint16)

    x_bf16 = tl.load(in_ptr + r * V_Q + v_offs, mask=mask, other=0.0)
    send_u16 = x_bf16.to(tl.uint16, bitcast=True)
    send_u16 = tl.where(send_u16 == 0x8000, zero_u16, send_u16)
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST0 * peer_stride + buf_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST1 * peer_stride + buf_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint16)) + slot * slot_stride + DST2 * peer_stride + buf_off,
        send_u16, mask=mask, cache_modifier=".wt",
    )

    my_u16 = my_buf_ptr.to(tl.pointer_type(tl.uint16))
    clear_base = my_u16 + clear_slot * slot_stride + buf_off
    tl.store(clear_base + 0 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u16, mask=mask, cache_modifier=".wt")

    v_full = 4 * V_Q
    out_row = out_ptr + r * v_full
    tl.store(out_row + RANK * V_Q + v_offs, x_bf16, mask=mask)

    recv_base = my_u16 + slot * slot_stride + buf_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_row + RPEER0 * V_Q + v_offs, u0.to(tl.bfloat16, bitcast=True), mask=mask)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_row + RPEER1 * V_Q + v_offs, u1.to(tl.bfloat16, bitcast=True), mask=mask)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == 0x8000).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_row + RPEER2 * V_Q + v_offs, u2.to(tl.bfloat16, bitcast=True), mask=mask)

    tl.store(step_ptr + cta_id, step + 1)


@triton.jit
def _lamport_4rank_logits_ag_fp32_kernel(
    in_ptr,           # [M, V_q] fp32
    out_ptr,          # [M, 4 * V_q] fp32 (directly interleaved! zero transpose!)
    my_buf_ptr,       # [4, 3, MAX_LOGITS_M, V_q] fp32
    peer_buf0_ptr,
    peer_buf1_ptr,
    peer_buf2_ptr,
    step_ptr,         # [MAX_LOGITS_M * NUM_V_TILES] int32
    M,
    V_Q: tl.constexpr,
    NUM_V_TILES: tl.constexpr,
    MAX_M_C: tl.constexpr,
    RANK: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RPEER0: tl.constexpr,
    RPEER1: tl.constexpr,
    RPEER2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    r = tl.program_id(0)
    t = tl.program_id(1)
    if r >= M:
        return
    cta_id = r * NUM_V_TILES + t
    step = tl.load(step_ptr + cta_id)
    slot = step & 3
    clear_slot = (step + 2) & 3

    v_offs = t * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = v_offs < V_Q
    peer_stride = MAX_M_C * V_Q
    slot_stride = 3 * peer_stride
    buf_off = r * V_Q + v_offs
    SENTINEL: tl.constexpr = 0x80000000
    zero_u32 = tl.full([BLOCK_V], 0, dtype=tl.uint32)
    sent_u32 = tl.full([BLOCK_V], SENTINEL, dtype=tl.uint32)

    x_f32 = tl.load(in_ptr + r * V_Q + v_offs, mask=mask, other=0.0)
    send_u32 = x_f32.to(tl.uint32, bitcast=True)
    send_u32 = tl.where(send_u32 == SENTINEL, zero_u32, send_u32)
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint32)) + slot * slot_stride + DST0 * peer_stride + buf_off,
        send_u32, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint32)) + slot * slot_stride + DST1 * peer_stride + buf_off,
        send_u32, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint32)) + slot * slot_stride + DST2 * peer_stride + buf_off,
        send_u32, mask=mask, cache_modifier=".wt",
    )

    my_u32 = my_buf_ptr.to(tl.pointer_type(tl.uint32))
    clear_base = my_u32 + clear_slot * slot_stride + buf_off
    tl.store(clear_base + 0 * peer_stride, sent_u32, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u32, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u32, mask=mask, cache_modifier=".wt")

    v_full = 4 * V_Q
    out_row = out_ptr + r * v_full
    tl.store(out_row + RANK * V_Q + v_offs, x_f32, mask=mask)

    recv_base = my_u32 + slot * slot_stride + buf_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == SENTINEL).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == SENTINEL).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_row + RPEER0 * V_Q + v_offs, u0.to(tl.float32, bitcast=True), mask=mask)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == SENTINEL).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == SENTINEL).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_row + RPEER1 * V_Q + v_offs, u1.to(tl.float32, bitcast=True), mask=mask)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == SENTINEL).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == SENTINEL).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_row + RPEER2 * V_Q + v_offs, u2.to(tl.float32, bitcast=True), mask=mask)

    tl.store(step_ptr + cta_id, step + 1)


@triton.jit
def _lamport_4rank_bcast3_kernel(
    p0, p1, p2,
    n0, n1, n2,
    my_buf_ptr,       # [4, 3, BCAST_MAX_ELEMS] uint32
    peer_buf0_ptr,    # RANK==0: rank 1; RANK!=0: rank 0!
    peer_buf1_ptr,    # RANK==0: rank 2; RANK!=0: unused
    peer_buf2_ptr,    # RANK==0: rank 3; RANK!=0: unused
    step_ptr,         # [1] int32
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    step = tl.load(step_ptr)
    slot = step & 3
    clear_slot = (step + 2) & 3
    SENTINEL: tl.constexpr = 0x80000000
    slot_stride = 3 * BLOCK

    offs = tl.arange(0, BLOCK)
    total = n0 + n1 + n2

    if RANK == 0:
        m0 = offs < n0
        m1 = (offs >= n0) & (offs < n0 + n1)
        m2 = (offs >= n0 + n1) & (offs < total)
        v0 = tl.load(p0 + offs, mask=m0, other=0).to(tl.int32)
        v1 = tl.load(p1 + (offs - n0), mask=m1, other=0).to(tl.int32)
        v2 = tl.load(p2 + (offs - n0 - n1), mask=m2, other=0).to(tl.int32)
        val_i32 = tl.where(m0, v0, tl.where(m1, v1, v2))
        send_u32 = val_i32.to(tl.uint32, bitcast=True)
        send_u32 = tl.where(send_u32 == SENTINEL, tl.full([BLOCK], 0, dtype=tl.uint32), send_u32)

        # Push payload to slot 0 of ranks 1, 2, 3 in 1 shot
        mask_tot = offs < total
        tl.store(peer_buf0_ptr + slot * slot_stride + offs, send_u32, mask=mask_tot, cache_modifier=".wt")
        tl.store(peer_buf1_ptr + slot * slot_stride + offs, send_u32, mask=mask_tot, cache_modifier=".wt")
        tl.store(peer_buf2_ptr + slot * slot_stride + offs, send_u32, mask=mask_tot, cache_modifier=".wt")

        # Re-arm quiescent 3 ACK words on rank 0
        s_scalar = tl.full([], SENTINEL, dtype=tl.uint32)
        tl.store(my_buf_ptr + clear_slot * slot_stride + 0 * BLOCK, s_scalar, cache_modifier=".wt")
        tl.store(my_buf_ptr + clear_slot * slot_stride + 1 * BLOCK, s_scalar, cache_modifier=".wt")
        tl.store(my_buf_ptr + clear_slot * slot_stride + 2 * BLOCK, s_scalar, cache_modifier=".wt")

        # Poll 1-word ACKs from ranks 1, 2, 3
        a0 = tl.load(my_buf_ptr + slot * slot_stride + 0 * BLOCK, volatile=True)
        a1 = tl.load(my_buf_ptr + slot * slot_stride + 1 * BLOCK, volatile=True)
        a2 = tl.load(my_buf_ptr + slot * slot_stride + 2 * BLOCK, volatile=True)
        spin = 0
        while ((a0 == SENTINEL) | (a1 == SENTINEL) | (a2 == SENTINEL)) & (spin < 50000000):
            a0 = tl.load(my_buf_ptr + slot * slot_stride + 0 * BLOCK, volatile=True)
            a1 = tl.load(my_buf_ptr + slot * slot_stride + 1 * BLOCK, volatile=True)
            a2 = tl.load(my_buf_ptr + slot * slot_stride + 2 * BLOCK, volatile=True)
            spin += 1
    else:
        # Re-arm entire quiescent slot 0 (handles variable total across CUDA graph buckets)
        tl.store(
            my_buf_ptr + clear_slot * slot_stride + offs,
            tl.full([BLOCK], SENTINEL, dtype=tl.uint32),
            cache_modifier=".wt",
        )
        # Poll all `total` elements from rank 0 in slot 0
        mask_tot = offs < total
        recv_u32 = tl.load(my_buf_ptr + slot * slot_stride + offs, mask=mask_tot, other=0, volatile=True)
        has_dirty = tl.sum((recv_u32 == SENTINEL).to(tl.int32), axis=0)
        spin = 0
        while (has_dirty != 0) & (spin < 50000000):
            recv_u32 = tl.load(my_buf_ptr + slot * slot_stride + offs, mask=mask_tot, other=0, volatile=True)
            has_dirty = tl.sum((recv_u32 == SENTINEL).to(tl.int32), axis=0)
            spin += 1

        # Send 1-word ACK to rank 0's slot (RANK - 1)
        ack_slot = RANK - 1
        tl.store(
            peer_buf0_ptr + slot * slot_stride + ack_slot * BLOCK,
            tl.full([], 1, dtype=tl.uint32),
            cache_modifier=".wt",
        )

        # Unpack back to p0, p1, p2
        recv_i32 = recv_u32.to(tl.int32, bitcast=True)
        m0 = offs < n0
        m1 = (offs >= n0) & (offs < n0 + n1)
        m2 = (offs >= n0 + n1) & (offs < total)
        tl.store(p0 + offs, recv_i32.to(p0.dtype.element_ty), mask=m0)
        tl.store(p1 + (offs - n0), recv_i32.to(p1.dtype.element_ty), mask=m1)
        tl.store(p2 + (offs - n0 - n1), recv_i32.to(p2.dtype.element_ty), mask=m2)

    tl.store(step_ptr, step + 1)


# ---------------------------------------------------------------------------
# State managers
# ---------------------------------------------------------------------------

def _alloc_symm_ring_4(
    group,
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    sentinel_u: int,
    device: torch.device,
    rank: int,
    peer_order: Tuple[int, int, int],
):
    import torch.distributed._symmetric_memory as symm_mem

    raw = symm_mem.empty(shape, dtype=dtype, device=device)
    if dtype == torch.bfloat16:
        raw.view(torch.uint16).fill_(sentinel_u)
    elif dtype in (torch.float32, torch.int32, torch.uint32):
        raw.view(torch.int32).fill_(sentinel_u if sentinel_u < 0x80000000 else sentinel_u - 0x100000000)
    else:
        raise ValueError(f"Unsupported sentinel dtype: {dtype}")
    hdl = symm_mem.rendezvous(raw, group=group)
    my_buf = hdl.get_buffer(rank, shape, dtype)
    peer_bufs = tuple(hdl.get_buffer(p, shape, dtype) for p in peer_order)
    return raw, hdl, my_buf, peer_bufs


class _LamportTP4State:
    def __init__(
        self,
        group,
        rank_in_group: int,
        hidden_size: int,
        device: torch.device,
        warmup_eps: float = 1e-5,
        init_ext: bool = False,
    ):
        self.rank = rank_in_group
        self.hidden_size = hidden_size
        self.block_h = triton.next_power_of_2(hidden_size)
        self.ext_ready = False

        send_peers, send_dst_slots, recv_peers, recv_src_slots = _cyclic_peer_schedule(self.rank)
        self.s0, self.s1, self.s2 = send_peers
        self.dst0, self.dst1, self.dst2 = send_dst_slots
        self.rpeer0, self.rpeer1, self.rpeer2 = recv_peers
        self.rslot0, self.rslot1, self.rslot2 = recv_src_slots
        peer_order = tuple(send_peers)

        with torch.inference_mode(False):
            self._raw_rs, self._hdl_rs, self.my_buf_rs, self.peer_bufs_rs = _alloc_symm_ring_4(
                group, (4, 3, MAX_M_Q, hidden_size), torch.bfloat16, 0x8000, device, self.rank, peer_order
            )
            self.step_rs = torch.zeros(MAX_M_Q, dtype=torch.int32, device=device)

            self._raw_ag, self._hdl_ag, self.my_buf_ag, self.peer_bufs_ag = _alloc_symm_ring_4(
                group, (4, 3, MAX_M_Q, hidden_size), torch.bfloat16, 0x8000, device, self.rank, peer_order
            )
            self.step_ag = torch.zeros(MAX_M_Q, dtype=torch.int32, device=device)

            if init_ext:
                self._raw_ag_p, self._hdl_ag_p, self.my_buf_ag_plain, self.peer_bufs_ag_plain = _alloc_symm_ring_4(
                    group, (4, 3, MAX_M_Q, hidden_size), torch.bfloat16, 0x8000, device, self.rank, peer_order
                )
                self.step_ag_plain = torch.zeros(MAX_M_Q, dtype=torch.int32, device=device)

                self._raw_rs_p, self._hdl_rs_p, self.my_buf_rs_plain, self.peer_bufs_rs_plain = _alloc_symm_ring_4(
                    group, (4, 3, MAX_M_Q, hidden_size), torch.bfloat16, 0x8000, device, self.rank, peer_order
                )
                self.step_rs_plain = torch.zeros(MAX_M_Q, dtype=torch.int32, device=device)
                self.ext_ready = True

        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        # Eagerly JIT-compile Triton kernels outside CUDA-graph capture (symmetrical on all 4 ranks).
        w_x4 = torch.zeros((4, hidden_size), dtype=torch.bfloat16, device=device)
        w_x1 = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=device)
        w_res = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=device)
        w_g = torch.ones((hidden_size,), dtype=torch.bfloat16, device=device)
        w_o1 = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
        w_o4 = torch.empty((4, hidden_size), dtype=torch.bfloat16, device=device)
        _lamport_4rank_rs_res_rmsnorm_kernel[(1,)](
            w_x4, w_res, w_g, w_o1,
            self.my_buf_rs, self.peer_bufs_rs[0], self.peer_bufs_rs[1], self.peer_bufs_rs[2],
            self.step_rs, 1,
            H=hidden_size, MAX_M_Q_C=MAX_M_Q, RANK=self.rank,
            S0=self.s0, S1=self.s1, S2=self.s2,
            DST0=self.dst0, DST1=self.dst1, DST2=self.dst2,
            RSLOT0=self.rslot0, RSLOT1=self.rslot1, RSLOT2=self.rslot2,
            EPS=float(warmup_eps), BLOCK_H=self.block_h, num_warps=16,
        )
        _lamport_4rank_rmsnorm_ag_kernel[(1,)](
            w_x1, w_res, w_g, w_o4,
            self.my_buf_ag, self.peer_bufs_ag[0], self.peer_bufs_ag[1], self.peer_bufs_ag[2],
            self.step_ag, 1,
            H=hidden_size, MAX_M_Q_C=MAX_M_Q, RANK=self.rank,
            DST0=self.dst0, DST1=self.dst1, DST2=self.dst2,
            RPEER0=self.rpeer0, RPEER1=self.rpeer1, RPEER2=self.rpeer2,
            RSLOT0=self.rslot0, RSLOT1=self.rslot1, RSLOT2=self.rslot2,
            EPS=float(warmup_eps), BLOCK_H=self.block_h, num_warps=16,
        )
        if init_ext:
            _lamport_4rank_ag_plain_kernel[(1,)](
                w_x1, w_o4,
                self.my_buf_ag_plain,
                self.peer_bufs_ag_plain[0], self.peer_bufs_ag_plain[1], self.peer_bufs_ag_plain[2],
                self.step_ag_plain, 1,
                H=hidden_size, MAX_M_Q_C=MAX_M_Q, RANK=self.rank,
                DST0=self.dst0, DST1=self.dst1, DST2=self.dst2,
                RPEER0=self.rpeer0, RPEER1=self.rpeer1, RPEER2=self.rpeer2,
                RSLOT0=self.rslot0, RSLOT1=self.rslot1, RSLOT2=self.rslot2,
                BLOCK_H=self.block_h, num_warps=16,
            )
            _lamport_4rank_rs_plain_kernel[(1,)](
                w_x4, w_o1,
                self.my_buf_rs_plain,
                self.peer_bufs_rs_plain[0], self.peer_bufs_rs_plain[1], self.peer_bufs_rs_plain[2],
                self.step_rs_plain, 1,
                H=hidden_size, MAX_M_Q_C=MAX_M_Q, RANK=self.rank,
                S0=self.s0, S1=self.s1, S2=self.s2,
                DST0=self.dst0, DST1=self.dst1, DST2=self.dst2,
                RSLOT0=self.rslot0, RSLOT1=self.rslot1, RSLOT2=self.rslot2,
                BLOCK_H=self.block_h, num_warps=16,
            )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "Initialized intra-tray 4-rank 1-shot Lamport P2P comm (rank_in_group=%d, H=%d, MAX_M_Q=%d, eps=%g, ext=%s)",
            self.rank, hidden_size, MAX_M_Q, float(warmup_eps), init_ext,
        )


class _LamportTP4LogitsState:
    def __init__(self, group, rank_in_group: int, v_q: int, dtype: torch.dtype, device: torch.device):
        self.rank = rank_in_group
        self.v_q = v_q
        self.dtype = dtype
        self.num_v_tiles = triton.cdiv(v_q, LOGITS_BLOCK_V)
        sentinel = 0x8000 if dtype == torch.bfloat16 else 0x80000000

        send_peers, send_dst_slots, recv_peers, recv_src_slots = _cyclic_peer_schedule(self.rank)
        self.dst0, self.dst1, self.dst2 = send_dst_slots
        self.rpeer0, self.rpeer1, self.rpeer2 = recv_peers
        self.rslot0, self.rslot1, self.rslot2 = recv_src_slots

        with torch.inference_mode(False):
            self._raw, self._hdl, self.my_buf, self.peer_bufs = _alloc_symm_ring_4(
                group, (4, 3, MAX_LOGITS_M, v_q), dtype, sentinel, device, self.rank, tuple(send_peers)
            )
            self.step = torch.zeros(MAX_LOGITS_M * self.num_v_tiles, dtype=torch.int32, device=device)

        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        w_in = torch.zeros((1, v_q), dtype=dtype, device=device)
        w_out = torch.empty((1, 4 * v_q), dtype=dtype, device=device)
        kernel = _lamport_4rank_logits_ag_bf16_kernel if dtype == torch.bfloat16 else _lamport_4rank_logits_ag_fp32_kernel
        kernel[(1, self.num_v_tiles)](
            w_in, w_out,
            self.my_buf, self.peer_bufs[0], self.peer_bufs[1], self.peer_bufs[2],
            self.step, 1,
            V_Q=v_q, NUM_V_TILES=self.num_v_tiles,
            MAX_M_C=MAX_LOGITS_M, RANK=self.rank,
            DST0=self.dst0, DST1=self.dst1, DST2=self.dst2,
            RPEER0=self.rpeer0, RPEER1=self.rpeer1, RPEER2=self.rpeer2,
            RSLOT0=self.rslot0, RSLOT1=self.rslot1, RSLOT2=self.rslot2,
            BLOCK_V=LOGITS_BLOCK_V, num_warps=8,
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "Initialized intra-tray 4-rank 1-shot Lamport Logits AG (rank=%d, V_q=%d, dtype=%s, tiles=%d, MAX_M=%d)",
            self.rank, v_q, dtype, self.num_v_tiles, MAX_LOGITS_M,
        )


class _LamportTP4BcastState:
    def __init__(self, group, rank_in_group: int, device: torch.device):
        self.rank = rank_in_group
        # For RANK==0: peers are (1, 2, 3). For RANK!=0: peer0 MUST be rank 0!
        peer_order = (1, 2, 3) if self.rank == 0 else tuple(p for p in range(4) if p != self.rank)

        with torch.inference_mode(False):
            self._raw, self._hdl, self.my_buf, self.peer_bufs = _alloc_symm_ring_4(
                group, (4, 3, BCAST_MAX_ELEMS), torch.uint32, 0x80000000, device, self.rank, peer_order
            )
            self.step = torch.zeros(1, dtype=torch.int32, device=device)
            self._dummy_i32 = torch.zeros(1, dtype=torch.int32, device=device)

        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        for d0 in (torch.int32, torch.int64):
            w0 = torch.zeros(1, dtype=d0, device=device)
            w1 = torch.zeros(1, dtype=torch.int32, device=device)
            w2 = torch.zeros(1, dtype=torch.int32, device=device)
            _lamport_4rank_bcast3_kernel[(1,)](
                w0, w1, w2, 1, 1, 1,
                self.my_buf, self.peer_bufs[0], self.peer_bufs[1], self.peer_bufs[2],
                self.step, RANK=self.rank, BLOCK=BCAST_MAX_ELEMS, num_warps=8,
            )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "Initialized intra-tray 4-rank 1-shot Lamport Broadcast (rank=%d, max_elems=%d)",
            self.rank, BCAST_MAX_ELEMS,
        )


_STATES: Dict[Tuple[str, int], Optional[_LamportTP4State]] = {}
_LOGITS_STATES: Dict[Tuple[str, int, torch.dtype], Optional[_LamportTP4LogitsState]] = {}
_BCAST_STATES: Dict[str, Optional[_LamportTP4BcastState]] = {}

_ENABLED = os.environ.get("SGLANG_MNNVL_LAMPORT_TP4", "0") == "1"
_EXT_ENABLED = os.environ.get("SGLANG_MNNVL_LAMPORT_TP4_EXT", "0") == "1"
_DENSE_TP32_ENABLED = os.environ.get("SGLANG_MNNVL_DENSE_TP32_PUSH", "0") == "1"


def _get_state(hidden_size: int, device: torch.device, warmup_eps: float = 1e-5) -> Optional[_LamportTP4State]:
    if not (_ENABLED or _EXT_ENABLED):
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 4:
        return None
    group_coord = parallel.attn_tp_group
    if group_coord.world_size != 4:
        return None
    key = (group_coord.unique_name, hidden_size)
    if key in _STATES:
        return _STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = _LamportTP4State(
            group_coord.device_group,
            group_coord.rank_in_group,
            hidden_size,
            device,
            warmup_eps,
            init_ext=_EXT_ENABLED,
        )
        _STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("Lamport TP4 init failed, falling back to NCCL: %s", exc)
        _STATES[key] = None
        return None


def _get_logits_state(v_q: int, dtype: torch.dtype, device: torch.device) -> Optional[_LamportTP4LogitsState]:
    if not _EXT_ENABLED:
        return None
    if dtype not in (torch.bfloat16, torch.float32):
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 4:
        return None
    group_coord = parallel.attn_tp_group
    if group_coord.world_size != 4:
        return None
    key = (group_coord.unique_name, v_q, dtype)
    if key in _LOGITS_STATES:
        return _LOGITS_STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = _LamportTP4LogitsState(
            group_coord.device_group, group_coord.rank_in_group, v_q, dtype, device
        )
        _LOGITS_STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("Lamport TP4 Logits AG init failed, falling back to NCCL: %s", exc)
        _LOGITS_STATES[key] = None
        return None


def _get_bcast_state(device: torch.device) -> Optional[_LamportTP4BcastState]:
    if not _EXT_ENABLED:
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 4:
        return None
    group_coord = parallel.attn_tp_group
    if group_coord.world_size != 4:
        return None
    key = group_coord.unique_name
    if key in _BCAST_STATES:
        return _BCAST_STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = _LamportTP4BcastState(group_coord.device_group, group_coord.rank_in_group, device)
        _BCAST_STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("Lamport TP4 Broadcast init failed, falling back to NCCL: %s", exc)
        _BCAST_STATES[key] = None
        return None


# ---------------------------------------------------------------------------
# Public 4-rank entrypoints
# ---------------------------------------------------------------------------

def try_lamport_4rank_rs_res_rmsnorm(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm: torch.nn.Module,
    *,
    scatters_residual: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused 4-rank ReduceScatter + Residual + RMSNorm for hybrid attn_tp=4 FFN input."""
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
    st = _get_state(h, hidden_states.device, float(eps))
    if st is None:
        return None
    if m == 0 or (m & 3) != 0:
        return None
    m_q = m // 4
    if m_q > MAX_M_Q:
        return None

    if scatters_residual:
        res_slice = residual.narrow(0, st.rank * m_q, m_q).contiguous()
    else:
        if residual.shape != (m_q, h) or not residual.is_contiguous():
            return None
        res_slice = residual

    norm_out = torch.empty((m_q, h), dtype=torch.bfloat16, device=hidden_states.device)
    _lamport_4rank_rs_res_rmsnorm_kernel[(m_q,)](
        hidden_states, res_slice, gamma, norm_out,
        st.my_buf_rs, st.peer_bufs_rs[0], st.peer_bufs_rs[1], st.peer_bufs_rs[2],
        st.step_rs, m_q,
        H=h, MAX_M_Q_C=MAX_M_Q, RANK=st.rank,
        S0=st.s0, S1=st.s1, S2=st.s2,
        DST0=st.dst0, DST1=st.dst1, DST2=st.dst2,
        RSLOT0=st.rslot0, RSLOT1=st.rslot1, RSLOT2=st.rslot2,
        EPS=float(eps), BLOCK_H=st.block_h, num_warps=16,
    )
    return norm_out, res_slice


def try_lamport_4rank_res_rmsnorm_ag(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm: torch.nn.Module,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused Residual + RMSNorm + 4-rank AllGather for hybrid attn_tp=4 Attention input."""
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
    m_q, h = hidden_states.shape
    gamma = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if gamma is None or eps is None or gamma.dtype != torch.bfloat16:
        return None
    st = _get_state(h, hidden_states.device, float(eps))
    if st is None:
        return None
    if m_q == 0 or m_q > MAX_M_Q:
        return None

    out_ag = torch.empty((m_q * 4, h), dtype=torch.bfloat16, device=hidden_states.device)
    _lamport_4rank_rmsnorm_ag_kernel[(m_q,)](
        hidden_states, residual, gamma, out_ag,
        st.my_buf_ag, st.peer_bufs_ag[0], st.peer_bufs_ag[1], st.peer_bufs_ag[2],
        st.step_ag, m_q,
        H=h, MAX_M_Q_C=MAX_M_Q, RANK=st.rank,
        DST0=st.dst0, DST1=st.dst1, DST2=st.dst2,
        RPEER0=st.rpeer0, RPEER1=st.rpeer1, RPEER2=st.rpeer2,
        RSLOT0=st.rslot0, RSLOT1=st.rslot1, RSLOT2=st.rslot2,
        EPS=float(eps), BLOCK_H=st.block_h, num_warps=16,
    )
    return out_ag, residual


def try_lamport_4rank_ag(output: torch.Tensor, input: torch.Tensor) -> bool:
    """Standalone 4-rank 1-shot Lamport AllGather: input [M_q, H] -> output [4*M_q, H] BF16."""
    if (
        not _EXT_ENABLED
        or input.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not input.is_cuda
        or not output.is_cuda
        or not input.is_contiguous()
        or not output.is_contiguous()
        or input.dim() != 2
        or output.dim() != 2
    ):
        return False
    m_q, h = input.shape
    if output.shape != (m_q * 4, h) or h > 8192:
        return False
    st = _get_state(h, input.device)
    if st is None or not st.ext_ready:
        return False
    if m_q == 0 or m_q > MAX_M_Q:
        return False

    _lamport_4rank_ag_plain_kernel[(m_q,)](
        input, output,
        st.my_buf_ag_plain,
        st.peer_bufs_ag_plain[0], st.peer_bufs_ag_plain[1], st.peer_bufs_ag_plain[2],
        st.step_ag_plain, m_q,
        H=h, MAX_M_Q_C=MAX_M_Q, RANK=st.rank,
        DST0=st.dst0, DST1=st.dst1, DST2=st.dst2,
        RPEER0=st.rpeer0, RPEER1=st.rpeer1, RPEER2=st.rpeer2,
        RSLOT0=st.rslot0, RSLOT1=st.rslot1, RSLOT2=st.rslot2,
        BLOCK_H=st.block_h, num_warps=16,
    )
    return True


def try_lamport_4rank_rs(output: torch.Tensor, input: torch.Tensor) -> bool:
    """Standalone 4-rank 1-shot Lamport ReduceScatter: input [4*M_q, H] -> output [M_q, H] BF16.
    Safe even when `output` aliases `input[RANK*M_q : (RANK+1)*M_q]`."""
    if (
        not _EXT_ENABLED
        or input.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not input.is_cuda
        or not output.is_cuda
        or not input.is_contiguous()
        or not output.is_contiguous()
        or input.dim() != 2
        or output.dim() != 2
    ):
        return False
    m, h = input.shape
    if (m & 3) != 0 or output.shape != (m // 4, h) or h > 8192:
        return False
    st = _get_state(h, input.device)
    if st is None or not st.ext_ready:
        return False
    m_q = m // 4
    if m_q == 0 or m_q > MAX_M_Q:
        return False

    _lamport_4rank_rs_plain_kernel[(m_q,)](
        input, output,
        st.my_buf_rs_plain,
        st.peer_bufs_rs_plain[0], st.peer_bufs_rs_plain[1], st.peer_bufs_rs_plain[2],
        st.step_rs_plain, m_q,
        H=h, MAX_M_Q_C=MAX_M_Q, RANK=st.rank,
        S0=st.s0, S1=st.s1, S2=st.s2,
        DST0=st.dst0, DST1=st.dst1, DST2=st.dst2,
        RSLOT0=st.rslot0, RSLOT1=st.rslot1, RSLOT2=st.rslot2,
        BLOCK_H=st.block_h, num_warps=16,
    )
    return True


def try_lamport_4rank_logits_ag(logits: torch.Tensor) -> Optional[torch.Tensor]:
    """Direct interleaved 4-rank 1-shot Lamport Logits AllGather: [M, V/4] -> [M, V] (no permute!)."""
    if (
        not _EXT_ENABLED
        or not logits.is_cuda
        or not logits.is_contiguous()
        or logits.dim() != 2
        or logits.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    m, v_q = logits.shape
    st = _get_logits_state(v_q, logits.dtype, logits.device)
    if st is None:
        return None
    if m == 0 or m > MAX_LOGITS_M:
        return None

    out = torch.empty((m, 4 * v_q), dtype=logits.dtype, device=logits.device)
    kernel = (
        _lamport_4rank_logits_ag_bf16_kernel
        if logits.dtype == torch.bfloat16
        else _lamport_4rank_logits_ag_fp32_kernel
    )
    kernel[(m, st.num_v_tiles)](
        logits, out,
        st.my_buf, st.peer_bufs[0], st.peer_bufs[1], st.peer_bufs[2],
        st.step, m,
        V_Q=v_q, NUM_V_TILES=st.num_v_tiles,
        MAX_M_C=MAX_LOGITS_M, RANK=st.rank,
        DST0=st.dst0, DST1=st.dst1, DST2=st.dst2,
        RPEER0=st.rpeer0, RPEER1=st.rpeer1, RPEER2=st.rpeer2,
        RSLOT0=st.rslot0, RSLOT1=st.rslot1, RSLOT2=st.rslot2,
        BLOCK_V=LOGITS_BLOCK_V, num_warps=8,
    )
    return out


def try_lamport_4rank_broadcast_3(
    t0: torch.Tensor,
    t1: Optional[torch.Tensor] = None,
    t2: Optional[torch.Tensor] = None,
) -> bool:
    """Fused 4-rank 1-shot Lamport broadcast from attn_tp rank 0 for 1 to 3 small int32/int64 tensors."""
    if not _EXT_ENABLED or not t0.is_cuda or not t0.is_contiguous():
        return False
    if t0.dtype not in (torch.int32, torch.int64):
        return False
    st = _get_bcast_state(t0.device)
    if st is None:
        return False

    p0 = t0.view(-1)
    n0 = p0.numel()
    if t1 is not None:
        if not t1.is_cuda or not t1.is_contiguous() or t1.dtype not in (torch.int32, torch.int64):
            return False
        p1 = t1.view(-1)
        n1 = p1.numel()
    else:
        p1 = st._dummy_i32
        n1 = 0
    if t2 is not None:
        if not t2.is_cuda or not t2.is_contiguous() or t2.dtype not in (torch.int32, torch.int64):
            return False
        p2 = t2.view(-1)
        n2 = p2.numel()
    else:
        p2 = st._dummy_i32
        n2 = 0

    total = n0 + n1 + n2
    if total == 0 or total > BCAST_MAX_ELEMS:
        return False

    _lamport_4rank_bcast3_kernel[(1,)](
        p0, p1, p2, n0, n1, n2,
        st.my_buf, st.peer_bufs[0], st.peer_bufs[1], st.peer_bufs[2],
        st.step, RANK=st.rank, BLOCK=BCAST_MAX_ELEMS, num_warps=8,
    )
    return True


# ---------------------------------------------------------------------------
# 32-rank Dense MLP MNNVL 1-shot Push AG & RS (SGLANG_MNNVL_DENSE_TP32_PUSH=1)
# ---------------------------------------------------------------------------

class _TP32MnnvlState:
    def __init__(self, tp_group, device: torch.device):
        from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
            get_all_reduce_config,
        )
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            V2_PUSH_SLOT,
            WorkspaceRequest,
            request_group_workspace,
            v2_push_slot_bytes,
        )

        # Share tp_group's finalized CustomAllReduceV2 symmetric workspace when available
        # (push_slot_bytes == V2_PUSH_SLOT), avoiding a duplicate 64 MB allocation.
        reg_slot = v2_push_slot_bytes(tp_group.cpu_group)
        want_slot = V2_PUSH_SLOT if (reg_slot is not None and reg_slot >= 512 * 1024) else 1024 * 1024
        self.lease = request_group_workspace(
            tp_group,
            WorkspaceRequest(
                owner="mnnvl_dense_tp32",
                push_slot_bytes=want_slot,
                semaphores=0,
            ),
        )
        if self.lease is None or not self.lease.has_multicast:
            raise RuntimeError("tp_group symmetric workspace has no multicast alias")
        self.world_size = int(tp_group.world_size)
        try:
            config = get_all_reduce_config(self.world_size)
        except KeyError:
            config = get_all_reduce_config(16)
        self.comm = self.lease.get_communicator(
            push_blocks=config.num_push_blocks, pull_blocks=config.num_pull_blocks
        )
        self.push_slot_bytes = int(self.lease.request.push_slot_bytes)

        self.has_ag = False
        self.has_rs = False
        try:
            from sglang.kernels.ops.communication import nvlink_comm
            w_in = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
            w_out = torch.empty((self.world_size, 64), dtype=torch.bfloat16, device=device)
            nvlink_comm.all_gather_push(self.comm, w_in, w_out)
            self._nvlink_comm = nvlink_comm
            self.has_ag = True
        except Exception as exc:
            logger.warning("TP%d MNNVL AG init failed: %s", self.world_size, exc)

        # Prefer nvlink_comm.reduce_scatter_push (chunked kGroup=8 polling, zero register spills at world=32)
        self._rs_backend = None
        try:
            from sglang.kernels.ops.communication import nvlink_comm
            if hasattr(nvlink_comm, "reduce_scatter_push"):
                w_in = torch.zeros((self.world_size, 64), dtype=torch.bfloat16, device=device)
                w_out = torch.empty((1, 64), dtype=torch.bfloat16, device=device)
                nvlink_comm.reduce_scatter_push(self.comm, w_in, w_out)
                self._nvlink_comm = nvlink_comm
                self._rs_backend = "nvlink_comm"
                self.has_rs = True
        except Exception as exc:
            logger.warning("TP%d MNNVL nvlink_comm RS init failed: %s", self.world_size, exc)

        if not self.has_rs and self.world_size <= 16:
            try:
                from sglang.kernels.ops.communication import sp_collective
                sp_collective.register_comm(lambda: self.comm, world_size=self.world_size)
                w_in = torch.zeros((self.world_size, 64), dtype=torch.bfloat16, device=device)
                w_out = torch.empty((1, 64), dtype=torch.bfloat16, device=device)
                sp_collective.reduce_scatter_res(
                    self.world_size,
                    w_in,
                    w_out,
                    None,
                    tuning=sp_collective.Tuning(num_blocks=64, block_size=512),
                )
                self._sp_collective = sp_collective
                self._rs_backend = "sp_collective"
                self.has_rs = True
            except Exception as exc:
                logger.warning("TP%d MNNVL sp_collective RS init failed: %s", self.world_size, exc)

        torch.cuda.synchronize(device)
        logger.info(
            "Initialized TP%d MNNVL Dense MLP collectives (push_slot=%d KB, has_ag=%s, has_rs=%s, rs_backend=%s)",
            self.world_size,
            self.push_slot_bytes >> 10,
            self.has_ag,
            self.has_rs,
            self._rs_backend,
        )


_TP32_MNNVL_STATE: Optional[_TP32MnnvlState] = None
_TP32_MNNVL_TRIED: bool = False


def _get_tp32_mnnvl_state(device: torch.device) -> Optional[_TP32MnnvlState]:
    global _TP32_MNNVL_STATE, _TP32_MNNVL_TRIED
    if not _DENSE_TP32_ENABLED:
        return None
    if _TP32_MNNVL_TRIED:
        return _TP32_MNNVL_STATE
    if torch.cuda.is_current_stream_capturing():
        return None
    from sglang.srt.runtime_context import get_parallel

    tp_group = get_parallel().tp_group
    if tp_group.world_size <= 1:
        _TP32_MNNVL_TRIED = True
        return None
    _TP32_MNNVL_TRIED = True
    try:
        _TP32_MNNVL_STATE = _TP32MnnvlState(tp_group, device)
    except Exception as exc:
        logger.warning("TP%d MNNVL Dense MLP init failed, falling back to NCCL: %s", tp_group.world_size, exc)
        _TP32_MNNVL_STATE = None
    return _TP32_MNNVL_STATE


def try_tp32_mnnvl_ag(output: torch.Tensor, input: torch.Tensor) -> bool:
    """32-rank MNNVL 1-shot push AllGather for Dense MLP layers 0-2."""
    if (
        not _DENSE_TP32_ENABLED
        or input.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not input.is_cuda
        or not output.is_cuda
        or not input.is_contiguous()
        or not output.is_contiguous()
        or input.dim() != 2
        or output.dim() != 2
    ):
        return False
    st = _get_tp32_mnnvl_state(input.device)
    if st is None or not st.has_ag:
        return False
    if output.shape != (input.shape[0] * st.world_size, input.shape[1]):
        return False
    if (input.shape[1] * input.element_size()) % 16 != 0:
        return False
    if input.nbytes == 0 or input.nbytes > st.push_slot_bytes:
        return False
    st._nvlink_comm.all_gather_push(st.comm, input, output)
    return True


def try_tp32_mnnvl_rs(output: torch.Tensor, input: torch.Tensor) -> bool:
    """32-rank MNNVL 1-shot push ReduceScatter for Dense MLP layers 0-2."""
    if (
        not _DENSE_TP32_ENABLED
        or input.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not input.is_cuda
        or not output.is_cuda
        or not input.is_contiguous()
        or not output.is_contiguous()
        or input.dim() != 2
        or output.dim() != 2
    ):
        return False
    st = _get_tp32_mnnvl_state(input.device)
    if st is None or not st.has_rs:
        return False
    if input.shape != (output.shape[0] * st.world_size, output.shape[1]):
        return False
    if (output.shape[1] * output.element_size()) % 16 != 0:
        return False
    if output.nbytes == 0 or output.nbytes > st.push_slot_bytes:
        return False

    aliases = output.untyped_storage().data_ptr() == input.untyped_storage().data_ptr()
    dst = torch.empty_like(output) if aliases else output
    if st._rs_backend == "nvlink_comm":
        st._nvlink_comm.reduce_scatter_push(st.comm, input, dst)
    else:
        global_tokens = input.shape[0]
        if global_tokens <= 256:
            tuning = st._sp_collective.Tuning(num_blocks=32, block_size=256)
        else:
            tuning = st._sp_collective.Tuning(num_blocks=128, block_size=512)
        st._sp_collective.reduce_scatter_res(
            st.world_size, input, dst, None, tuning=tuning
        )
    if aliases:
        output.copy_(dst)
    return True


# ---------------------------------------------------------------------------
# Intra-Tray 4-Rank 1-Shot Lamport int32 TopK Indices AllGather
# (SGLANG_MNNVL_LAMPORT_INDEXER_TP4_SPLIT=1)
# ---------------------------------------------------------------------------

@triton.jit
def _lamport_4rank_topk_ag_i32_kernel(
    in_ptr,           # [M_local, K] int32 (contiguous)
    out_ptr,          # [4 * M_local, K] int32 (contiguous)
    my_buf_ptr,       # [4, 3, MAX_M_C, K] uint32
    peer_buf0_ptr,    # peer (RANK+1)&3
    peer_buf1_ptr,    # peer (RANK+2)&3
    peer_buf2_ptr,    # peer (RANK+3)&3
    step_ptr,         # [MAX_M_C * NUM_K_TILES] int32
    M_local,
    K: tl.constexpr,
    NUM_K_TILES: tl.constexpr,
    MAX_M_C: tl.constexpr,
    NEXT_N: tl.constexpr,
    STRIDED: tl.constexpr,
    RANK: tl.constexpr,
    DST0: tl.constexpr,
    DST1: tl.constexpr,
    DST2: tl.constexpr,
    RPEER0: tl.constexpr,
    RPEER1: tl.constexpr,
    RPEER2: tl.constexpr,
    RSLOT0: tl.constexpr,
    RSLOT1: tl.constexpr,
    RSLOT2: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0)
    t = tl.program_id(1)
    if r >= M_local:
        return
    cta_id = r * NUM_K_TILES + t
    step = tl.load(step_ptr + cta_id)
    slot = step & 3
    clear_slot = (step + 2) & 3

    k_offs = t * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = k_offs < K
    peer_stride = MAX_M_C * K
    slot_stride = 3 * peer_stride
    buf_off = r * K + k_offs

    SENTINEL: tl.constexpr = 0x80000000
    NEG1_U32: tl.constexpr = 0xFFFFFFFF
    sent_u32 = tl.full([BLOCK_K], SENTINEL, dtype=tl.uint32)
    neg1_u32 = tl.full([BLOCK_K], NEG1_U32, dtype=tl.uint32)

    # 1. Load local int32 topk indices and canonicalize sentinel (valid indices >= -1, never INT32_MIN)
    x_i32 = tl.load(in_ptr + r * K + k_offs, mask=mask, other=-1)
    send_u32 = x_i32.to(tl.uint32, bitcast=True)
    send_u32 = tl.where(send_u32 == SENTINEL, neg1_u32, send_u32)

    # 2. Push to all 3 peers in cyclic zero-incast order FIRST
    tl.store(
        peer_buf0_ptr.to(tl.pointer_type(tl.uint32)) + slot * slot_stride + DST0 * peer_stride + buf_off,
        send_u32, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf1_ptr.to(tl.pointer_type(tl.uint32)) + slot * slot_stride + DST1 * peer_stride + buf_off,
        send_u32, mask=mask, cache_modifier=".wt",
    )
    tl.store(
        peer_buf2_ptr.to(tl.pointer_type(tl.uint32)) + slot * slot_stride + DST2 * peer_stride + buf_off,
        send_u32, mask=mask, cache_modifier=".wt",
    )

    # 3. Re-arm quiescent slot (step+2)&3 and store local row while pushes are in flight
    my_u32 = my_buf_ptr.to(tl.pointer_type(tl.uint32))
    clear_base = my_u32 + clear_slot * slot_stride + buf_off
    tl.store(clear_base + 0 * peer_stride, sent_u32, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 1 * peer_stride, sent_u32, mask=mask, cache_modifier=".wt")
    tl.store(clear_base + 2 * peer_stride, sent_u32, mask=mask, cache_modifier=".wt")

    if STRIDED:
        b_loc = r // NEXT_N
        d = r - b_loc * NEXT_N
        local_out_row = (b_loc * 4 + RANK) * NEXT_N + d
        p0_out_row = (b_loc * 4 + RPEER0) * NEXT_N + d
        p1_out_row = (b_loc * 4 + RPEER1) * NEXT_N + d
        p2_out_row = (b_loc * 4 + RPEER2) * NEXT_N + d
    else:
        local_out_row = RANK * M_local + r
        p0_out_row = RPEER0 * M_local + r
        p1_out_row = RPEER1 * M_local + r
        p2_out_row = RPEER2 * M_local + r

    tl.store(out_ptr + local_out_row * K + k_offs, x_i32, mask=mask)

    # 4. Poll 3 incoming slots in exact arrival order and write into global output
    recv_base = my_u32 + slot * slot_stride + buf_off

    src0 = recv_base + RSLOT0 * peer_stride
    u0 = tl.load(src0, mask=mask, other=0, volatile=True)
    d0 = tl.sum((u0 == SENTINEL).to(tl.int32), axis=0)
    spin = 0
    while (d0 != 0) & (spin < 50000000):
        u0 = tl.load(src0, mask=mask, other=0, volatile=True)
        d0 = tl.sum((u0 == SENTINEL).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ptr + p0_out_row * K + k_offs, u0.to(tl.int32, bitcast=True), mask=mask)

    src1 = recv_base + RSLOT1 * peer_stride
    u1 = tl.load(src1, mask=mask, other=0, volatile=True)
    d1 = tl.sum((u1 == SENTINEL).to(tl.int32), axis=0)
    spin = 0
    while (d1 != 0) & (spin < 50000000):
        u1 = tl.load(src1, mask=mask, other=0, volatile=True)
        d1 = tl.sum((u1 == SENTINEL).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ptr + p1_out_row * K + k_offs, u1.to(tl.int32, bitcast=True), mask=mask)

    src2 = recv_base + RSLOT2 * peer_stride
    u2 = tl.load(src2, mask=mask, other=0, volatile=True)
    d2 = tl.sum((u2 == SENTINEL).to(tl.int32), axis=0)
    spin = 0
    while (d2 != 0) & (spin < 50000000):
        u2 = tl.load(src2, mask=mask, other=0, volatile=True)
        d2 = tl.sum((u2 == SENTINEL).to(tl.int32), axis=0)
        spin += 1
    tl.store(out_ptr + p2_out_row * K + k_offs, u2.to(tl.int32, bitcast=True), mask=mask)

    tl.store(step_ptr + cta_id, step + 1)


class _LamportTP4TopkState:
    def __init__(self, group, rank_in_group: int, topk_k: int, device: torch.device):
        self.rank = rank_in_group
        self.topk_k = topk_k
        self.num_k_tiles = triton.cdiv(topk_k, TOPK_BLOCK_K)

        send_peers, send_dst_slots, recv_peers, recv_src_slots = _cyclic_peer_schedule(self.rank)
        self.dst0, self.dst1, self.dst2 = send_dst_slots
        self.rpeer0, self.rpeer1, self.rpeer2 = recv_peers
        self.rslot0, self.rslot1, self.rslot2 = recv_src_slots

        with torch.inference_mode(False):
            self._raw, self._hdl, self.my_buf, self.peer_bufs = _alloc_symm_ring_4(
                group,
                (4, 3, MAX_TOPK_M_LOCAL, topk_k),
                torch.uint32,
                0x80000000,
                device,
                self.rank,
                tuple(send_peers),
            )
            self.step = torch.zeros(MAX_TOPK_M_LOCAL * self.num_k_tiles, dtype=torch.int32, device=device)

        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        # Warmup JIT outside CUDA graph capture for next_n in (1, 7, 8) (both strided & contiguous)
        w_in = torch.zeros((8, topk_k), dtype=torch.int32, device=device)
        w_out = torch.empty((32, topk_k), dtype=torch.int32, device=device)
        for strided_flag in (False, True):
            for nn in (1, 7, 8):
                _lamport_4rank_topk_ag_i32_kernel[(nn, self.num_k_tiles)](
                    w_in[:nn], w_out[: 4 * nn],
                    self.my_buf, self.peer_bufs[0], self.peer_bufs[1], self.peer_bufs[2],
                    self.step, nn,
                    K=topk_k, NUM_K_TILES=self.num_k_tiles, MAX_M_C=MAX_TOPK_M_LOCAL,
                    NEXT_N=nn, STRIDED=strided_flag, RANK=self.rank,
                    DST0=self.dst0, DST1=self.dst1, DST2=self.dst2,
                    RPEER0=self.rpeer0, RPEER1=self.rpeer1, RPEER2=self.rpeer2,
                    RSLOT0=self.rslot0, RSLOT1=self.rslot1, RSLOT2=self.rslot2,
                    BLOCK_K=TOPK_BLOCK_K, num_warps=8,
                )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        # Re-arm all slots cleanly to step=0 after warmup
        self.my_buf.fill_(0x80000000)
        self.step.zero_()
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        logger.info(
            "Initialized intra-tray 4-rank 1-shot Lamport TopK int32 AG (rank=%d, K=%d, tiles=%d, MAX_M_LOCAL=%d)",
            self.rank, topk_k, self.num_k_tiles, MAX_TOPK_M_LOCAL,
        )


_TOPK_STATES: Dict[Tuple[str, int], Optional[_LamportTP4TopkState]] = {}
_INDEXER_SPLIT_ENABLED = os.environ.get("SGLANG_MNNVL_LAMPORT_INDEXER_TP4_SPLIT", "0") == "1"


def _get_topk_state(topk_k: int, device: torch.device) -> Optional[_LamportTP4TopkState]:
    if not _INDEXER_SPLIT_ENABLED:
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != 4:
        return None
    group_coord = parallel.attn_tp_group
    if group_coord.world_size != 4:
        return None
    key = (group_coord.unique_name, topk_k)
    if key in _TOPK_STATES:
        return _TOPK_STATES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        st = _LamportTP4TopkState(
            group_coord.device_group, group_coord.rank_in_group, topk_k, device
        )
        _TOPK_STATES[key] = st
        return st
    except Exception as exc:
        logger.warning("Lamport TP4 TopK AG init failed: %s", exc)
        _TOPK_STATES[key] = None
        return None


def warm_lamport_4rank_topk_ag(topk_k: int, device: torch.device) -> bool:
    """Eagerly rendezvous & JIT-compile Lamport 4-rank int32 TopK AG before CUDA graph capture."""
    return _get_topk_state(topk_k, device) is not None


def try_lamport_4rank_topk_ag(
    local_topk: torch.Tensor,
    next_n: int,
    *,
    strided: bool = True,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """1-shot 4-rank intra-tray Lamport int32 AllGather: [M_local, K] -> [4*M_local, K]."""
    if (
        not _INDEXER_SPLIT_ENABLED
        or local_topk.dtype != torch.int32
        or not local_topk.is_cuda
        or not local_topk.is_contiguous()
        or local_topk.dim() != 2
    ):
        return None
    m_local, k = local_topk.shape
    if m_local == 0 or m_local > MAX_TOPK_M_LOCAL:
        return None
    if strided and (m_local % next_n) != 0:
        return None
    st = _get_topk_state(k, local_topk.device)
    if st is None:
        return None
    if out is None:
        out = torch.empty((m_local * 4, k), dtype=torch.int32, device=local_topk.device)
    else:
        if out.shape != (m_local * 4, k) or out.dtype != torch.int32 or not out.is_contiguous():
            return None
    _lamport_4rank_topk_ag_i32_kernel[(m_local, st.num_k_tiles)](
        local_topk,
        out,
        st.my_buf,
        st.peer_bufs[0],
        st.peer_bufs[1],
        st.peer_bufs[2],
        st.step,
        m_local,
        K=k,
        NUM_K_TILES=st.num_k_tiles,
        MAX_M_C=MAX_TOPK_M_LOCAL,
        NEXT_N=next_n,
        STRIDED=strided,
        RANK=st.rank,
        DST0=st.dst0,
        DST1=st.dst1,
        DST2=st.dst2,
        RPEER0=st.rpeer0,
        RPEER1=st.rpeer1,
        RPEER2=st.rpeer2,
        RSLOT0=st.rslot0,
        RSLOT1=st.rslot1,
        RSLOT2=st.rslot2,
        BLOCK_K=TOPK_BLOCK_K,
        num_warps=8,
    )
    return out
