# Adapted from TokenSpeed (LightSeek Foundation, MIT License):
#   package tokenspeed-kernel-amd 0.1.4.post20261130, file
#   tokenspeed_kernel_amd/ops/gfx950/hyperconnection.py
#   (built from lightseekorg commit 60509dc6a9b4945090c5b6097d72e03140a5866c).
# Changes: imports upstream Triton and this package's _extern instead of the
#   tokenspeed_triton vendor build, and returns the inject logits in FP32 (the dtype the
#   SGLang combine kernel hc_apply_inject reads) instead of the input dtype.
#
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""GFX950 Qwen4 gated hyper-connection mix kernels.

Decode batches run the mix as two launches instead of two GEMMs and two
epilogues: a split-K down projection whose last split applies the projection
scale and SiLU (and emits the inject logits), and an up projection whose
epilogue gates and sums the normalized branches. Prefill batches keep the
down projection a GEMM and run the gated up projection as one pipelined
launch, so the ``[rows, 4 * H]`` gate tensor never reaches memory.
"""

from __future__ import annotations

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from sglang.kernels.jit.utils.gluon_gfx950.extern import (
    extern_compile_options,
    wait_vmem,
)

cdna4 = gl.amd.cdna4
async_copy = gl.amd.cdna4.async_copy

__all__ = [
    "launch_gluon_hyperconnection_mix_gfx950",
    "launch_gluon_hyperconnection_mix_up_prefill_gfx950",
    "supports_gluon_hyperconnection_mix_gfx950",
    "supports_gluon_hyperconnection_mix_up_prefill_gfx950",
]

# Above this many rows the split-K pair loses to a GEMM down projection plus
# the pipelined up projection: past 192 rows the pair needs a fourth 64-row
# tile.
MAX_ROWS = 192
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_workspaces: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _mix_down_launch_metadata(grid, kernel, args):
    """Report the down projection work and traffic, partials included."""
    m = args["M"]
    k = args["K"]
    n = args["NP"]
    elem = args["a_ptr"].element_size()
    partials = grid[0] * args["BLOCK_M"] * args["BLOCK_N"] * 4
    return {
        "name": kernel.name,
        "flops16": 2 * m * n * k,
        "bytes": m * k * elem + n * k * elem + m * n * elem + 2 * partials,
    }


def _mix_up_launch_metadata(grid, kernel, args):
    """Report the up projection plus the gated branch sum."""
    m = args["M"]
    rank = args["R"]
    hidden = args["H"]
    branches = args["HC"]
    elem = args["act_ptr"].element_size()
    return {
        "name": kernel.name,
        "flops16": 2 * m * branches * hidden * rank,
        "flops32": 3 * m * branches * hidden,
        "bytes": (
            m * rank + branches * hidden * rank + m * branches * hidden + m * hidden
        )
        * elem,
    }


@gluon.constexpr_function
def _coalesced_layout(rows, cols, num_warps, k_dim):
    """Blocked layout giving each lane 16 contiguous bytes along ``k_dim``.

    Operands loaded this way are read from memory once per workgroup; the
    conversion to the MFMA operand layout broadcasts them through LDS to
    every wave that needs them.
    """
    if k_dim == 1:
        lanes_k = min(64, cols // 8)
        return gl.BlockedLayout(
            [1, 8], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0]
        )
    lanes_k = min(64, rows // 8)
    return gl.BlockedLayout([8, 1], [lanes_k, 64 // lanes_k], [1, num_warps], [0, 1])


@gluon.jit(
    launch_metadata=_mix_down_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_gfx950(
    a_ptr,
    w_ptr,
    act_ptr,
    inject_ptr,
    partial_ptr,
    counter_ptr,
    M,
    stride_am,
    stride_actm,
    stride_injm,
    projection_scale,
    K: gl.constexpr,
    NP: gl.constexpr,
    LOWRANK: gl.constexpr,
    N_TILES: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
):
    """Down projection ``a @ w.T`` with a scale-SiLU epilogue.

    Programs are ``(m_tile, n_tile, split)``. Each split stores its FP32
    partial and bumps the tile counter; the last split sums the partials in
    split order (deterministic), rounds the projection to the input dtype as
    a standalone GEMM would, applies ``projection_scale``, writes
    ``silu(.)`` for the first ``LOWRANK`` columns and the scaled inject logits
    for the rest, and resets the counter.
    """
    pid = gl.program_id(0)
    split = pid % SPLIT_K
    tile = pid // SPLIT_K
    m_tile = tile // N_TILES
    n_tile = tile % N_TILES

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)

    # One K tile per program, so every load is issued before the first MFMA.
    gl.static_assert(K == SPLIT_K * BLOCK_K, "each split must be one K tile")
    k_base = split * BLOCK_K
    a_layout: gl.constexpr = _coalesced_layout(BLOCK_M, BLOCK_K, gl.num_warps(), 1)
    b_layout: gl.constexpr = _coalesced_layout(BLOCK_K, BLOCK_N, gl.num_warps(), 0)
    # Rows past M and weight rows past NP are clamped instead of masked; the
    # epilogue masks drop them.
    a_rows = gl.minimum(
        m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_layout)), M - 1
    )
    b_rows = gl.minimum(
        n_tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_layout)), NP - 1
    )
    a = cdna4.buffer_load(
        a_ptr,
        gl.expand_dims(a_rows * stride_am + k_base, 1)
        + gl.expand_dims(gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_layout)), 0),
    )
    b = cdna4.buffer_load(
        w_ptr,
        gl.expand_dims(gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_layout)) + k_base, 1)
        + gl.expand_dims(b_rows * K, 0),
    )
    acc = cdna4.mfma(
        gl.convert_layout(a, dot_a),
        gl.convert_layout(b, dot_b),
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma),
    )

    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    if SPLIT_K > 1:
        tile_elems: gl.constexpr = BLOCK_M * BLOCK_N
        partial_offsets = gl.expand_dims(offs_cm * BLOCK_N, 1) + gl.expand_dims(
            offs_cn, 0
        )
        cdna4.buffer_store(
            acc,
            partial_ptr + (tile * SPLIT_K + split) * tile_elems,
            partial_offsets,
            cache=".wt",
        )
        # Publish the partial without an acq_rel atomic: ".wt" writes
        # through, each wave waits for its stores (vmcnt), and the barrier
        # orders every wave's stores before the counter bump.
        wait_vmem()
        gl.barrier()
        arrived = gl.atomic_add(counter_ptr + tile, 1, sem="relaxed", scope="gpu")
        if arrived != SPLIT_K - 1:
            return
        # Sum in split order; ".cv" bypasses caches holding stale lines from
        # other XCDs.
        acc = cdna4.buffer_load(
            partial_ptr + tile * SPLIT_K * tile_elems, partial_offsets, cache=".cv"
        )
        for s in gl.static_range(1, SPLIT_K):
            acc += cdna4.buffer_load(
                partial_ptr + (tile * SPLIT_K + s) * tile_elems,
                partial_offsets,
                cache=".cv",
            )
        gl.store(counter_ptr + tile, 0)

    cm = m_tile * BLOCK_M + offs_cm
    cn = n_tile * BLOCK_N + offs_cn
    row_ok = gl.expand_dims(cm < M, 1)
    value = acc.to(act_ptr.dtype.element_ty).to(gl.float32) * projection_scale
    is_down = gl.expand_dims(cn < LOWRANK, 0)
    activated = value / (1.0 + gl.exp(-value))
    act_offs = gl.expand_dims(cm * stride_actm, 1) + gl.expand_dims(cn, 0)
    cdna4.buffer_store(
        activated.to(act_ptr.dtype.element_ty),
        act_ptr,
        act_offs,
        mask=row_ok & is_down,
    )
    if NP > LOWRANK:
        is_inject = gl.expand_dims((cn >= LOWRANK) & (cn < NP), 0)
        inj_offs = gl.expand_dims(cm * stride_injm, 1) + gl.expand_dims(cn - LOWRANK, 0)
        cdna4.buffer_store(
            value.to(inject_ptr.dtype.element_ty),
            inject_ptr,
            inj_offs,
            mask=row_ok & is_inject,
        )


@gluon.jit(
    launch_metadata=_mix_up_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_up_gfx950(
    act_ptr,
    up_ptr,
    normalized_ptr,
    out_ptr,
    M,
    stride_actm,
    stride_nm,
    stride_om,
    R: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_R: gl.constexpr,
    WARPS_M: gl.constexpr,
):
    """Up projection with the gated branch sum as its epilogue.

    Program ``(m_tile, h_tile)`` computes the gate logits of hidden columns
    ``h`` of every branch, ``act @ up[b * H + h].T``, as one MFMA tile whose
    columns are ``(branch, h)`` with one branch per wave column. It rounds
    them to the input dtype as a standalone GEMM would, and writes
    ``mean_b(sigmoid(gate_b) * normalized[:, b * H + h])``.
    """
    pid = gl.program_id(0)
    H_TILES: gl.constexpr = H // BLOCK_H
    m_tile = pid // H_TILES
    h_tile = pid % H_TILES
    BLOCK_N: gl.constexpr = HC * BLOCK_H

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, HC],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)

    # The rank is covered by a power-of-two head and tail so that every load
    # is issued before the first MFMA (one memory round trip). A tail must
    # fill at least one 32-deep MFMA K step.
    R_HEAD: gl.constexpr = BLOCK_R
    R_TAIL: gl.constexpr = R - BLOCK_R
    gl.static_assert(
        R_TAIL == 0 or (R_TAIL >= 32 and (R_TAIL & (R_TAIL - 1)) == 0),
        "rank must be the head tile plus a power-of-two tail of at least 32",
    )
    offs_bc = gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    b_rows = (offs_bc // BLOCK_H) * H + h_tile * BLOCK_H + offs_bc % BLOCK_H
    head_layout: gl.constexpr = _coalesced_layout(BLOCK_M, R_HEAD, gl.num_warps(), 1)
    head_rows = gl.minimum(
        m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, head_layout)), M - 1
    )
    a_head = cdna4.buffer_load(
        act_ptr,
        gl.expand_dims(head_rows * stride_actm, 1)
        + gl.expand_dims(gl.arange(0, R_HEAD, gl.SliceLayout(0, head_layout)), 0),
    )
    b_head = cdna4.buffer_load(
        up_ptr,
        gl.expand_dims(gl.arange(0, R_HEAD, gl.SliceLayout(1, dot_b)), 1)
        + gl.expand_dims(b_rows * R, 0),
    )
    if R_TAIL > 0:
        tail_layout: gl.constexpr = _coalesced_layout(
            BLOCK_M, R_TAIL, gl.num_warps(), 1
        )
        tail_rows = gl.minimum(
            m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, tail_layout)),
            M - 1,
        )
        a_tail = cdna4.buffer_load(
            act_ptr,
            gl.expand_dims(tail_rows * stride_actm + R_HEAD, 1)
            + gl.expand_dims(gl.arange(0, R_TAIL, gl.SliceLayout(0, tail_layout)), 0),
        )
        b_tail = cdna4.buffer_load(
            up_ptr,
            gl.expand_dims(gl.arange(0, R_TAIL, gl.SliceLayout(1, dot_b)), 1)
            + gl.expand_dims(b_rows * R + R_HEAD, 0),
        )

    offs_cm = m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, mfma))
    offs_cc = gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    c_cols = (offs_cc // BLOCK_H) * H + h_tile * BLOCK_H + offs_cc % BLOCK_H
    c_rows = gl.minimum(offs_cm, M - 1)
    normalized = cdna4.buffer_load(
        normalized_ptr,
        gl.expand_dims(c_rows * stride_nm, 1) + gl.expand_dims(c_cols, 0),
    )

    acc = cdna4.mfma(
        gl.convert_layout(a_head, dot_a),
        b_head,
        gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma),
    )
    if R_TAIL > 0:
        acc = cdna4.mfma(gl.convert_layout(a_tail, dot_a), b_tail, acc)
    gate = acc.to(out_ptr.dtype.element_ty).to(gl.float32)
    gated = normalized.to(gl.float32) / (1.0 + gl.exp(-gate))
    mixed = gl.sum(gl.reshape(gated, [BLOCK_M, HC, BLOCK_H]), axis=1) / HC

    out_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [64 // BLOCK_H, BLOCK_H], [WARPS_M * HC, 1], [1, 0]
    )
    mixed = gl.convert_layout(mixed, out_layout)
    offs_om = m_tile * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    offs_oh = h_tile * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, out_layout))
    cdna4.buffer_store(
        mixed.to(out_ptr.dtype.element_ty),
        out_ptr,
        gl.expand_dims(offs_om * stride_om, 1) + gl.expand_dims(offs_oh, 0),
        mask=gl.expand_dims(offs_om < M, 1),
    )


@gluon.constexpr_function
def _prefill_a_layout(block_m, block_k, num_warps):
    """16-byte lanes along K; each warp copies whole contiguous K rows."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([1, 8], [64 // lanes_k, lanes_k], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _prefill_b_layout(block_k, block_n, num_warps):
    """16-byte lanes along K of each weight row."""
    lanes_k = min(64, block_k // 8)
    return gl.BlockedLayout([8, 1], [lanes_k, 64 // lanes_k], [1, num_warps], [0, 1])


@gluon.constexpr_function
def _prefill_shared_a(block_m, block_k):
    """K-contiguous rows, padded by 16 elements every 512 against bank conflicts."""
    bases = [[0, 1 << i] for i in range(block_k.bit_length() - 1)]
    bases += [[1 << i, 0] for i in range(block_m.bit_length() - 1)]
    return gl.PaddedSharedLayout([[512, 16]], bases, [], [block_m, block_k])


@gluon.constexpr_function
def _prefill_shared_b(block_k, block_n):
    bases = [[1 << i, 0] for i in range(block_k.bit_length() - 1)]
    bases += [[0, 1 << i] for i in range(block_n.bit_length() - 1)]
    return gl.PaddedSharedLayout([[512, 16]], bases, [], [block_k, block_n])


@gluon.constexpr_function
def _branch_layout(hc, block_h, num_warps):
    """``[rows, branch, hidden]`` with every branch of 8 hidden columns in a lane.

    Loads of the normalized branches are 16 bytes per lane and the branch sum
    stays inside each lane.
    """
    lanes_h = min(64, block_h // 8)
    return gl.BlockedLayout(
        [1, hc, 8], [64 // lanes_h, 1, lanes_h], [num_warps, 1, 1], [2, 1, 0]
    )


@gluon.jit(
    launch_metadata=_mix_up_launch_metadata,
    do_not_specialize=("M",),
)
def gluon_hyperconnection_mix_up_prefill_gfx950(
    act_ptr,
    up_ptr,
    normalized_ptr,
    out_ptr,
    M,
    stride_actm,
    stride_nm,
    stride_om,
    R: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_H: gl.constexpr,
    BLOCK_K: gl.constexpr,
    STAGES: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Pipelined up projection with the gated branch sum as its epilogue.

    Program ``(m_tile, h_tile)`` computes ``act @ up[b * H + h].T`` for hidden
    columns ``h`` of every branch ``b`` as one ``BLOCK_M x HC * BLOCK_H`` MFMA
    tile, streaming the rank in ``BLOCK_K`` slices through ``STAGES`` LDS
    buffers while the normalized branches load into registers. It rounds the
    gate logits to the input dtype as a standalone GEMM would and writes
    ``mean_b(sigmoid(gate_b) * normalized[:, b * H + h])``.
    """
    pid = gl.program_id(0)
    H_TILES: gl.constexpr = H // BLOCK_H
    gl.static_assert(H_TILES % NUM_XCDS == 0, "hidden tiles must split over XCDs")
    # Hardware places program i on XCD i % NUM_XCDS; give each XCD a
    # contiguous range of hidden tiles so it reads its weight slice once.
    PER_XCD: gl.constexpr = H_TILES // NUM_XCDS
    local = pid // NUM_XCDS
    h_tile = (pid % NUM_XCDS) * PER_XCD + local % PER_XCD
    m_tile = local // PER_XCD
    BLOCK_N: gl.constexpr = HC * BLOCK_H
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    K_ITERS: gl.constexpr = R // BLOCK_K
    gl.static_assert(K_ITERS * BLOCK_K == R, "rank must be a multiple of BLOCK_K")
    gl.static_assert(K_ITERS >= STAGES, "rank must fill every LDS stage")

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    a_layout: gl.constexpr = _prefill_a_layout(BLOCK_M, BLOCK_K, NUM_WARPS)
    b_layout: gl.constexpr = _prefill_b_layout(BLOCK_K, BLOCK_N, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        act_ptr.dtype.element_ty,
        [STAGES, BLOCK_M, BLOCK_K],
        _prefill_shared_a(BLOCK_M, BLOCK_K),
    )
    smem_b = gl.allocate_shared_memory(
        up_ptr.dtype.element_ty,
        [STAGES, BLOCK_K, BLOCK_N],
        _prefill_shared_b(BLOCK_K, BLOCK_N),
    )

    # Row offsets grow with the token count: step the bases in int64 once,
    # then index inside the tile with int32 buffer offsets.
    row_base = m_tile * BLOCK_M
    tile_rows = M - row_base
    act_ptr += row_base.to(gl.int64) * stride_actm
    normalized_ptr += row_base.to(gl.int64) * stride_nm
    out_ptr += row_base.to(gl.int64) * stride_om

    a_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_layout))
    a_mask = gl.expand_dims(a_r < tile_rows, 1)
    a_offs = gl.expand_dims(a_r * stride_actm, 1) + gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_layout)), 0
    )
    # Tile column c is hidden column h_tile * BLOCK_H + c % BLOCK_H of
    # branch c // BLOCK_H.
    b_c = gl.arange(0, BLOCK_N, gl.SliceLayout(0, b_layout))
    b_rows = (b_c // BLOCK_H) * H + h_tile * BLOCK_H + b_c % BLOCK_H
    b_offs = gl.expand_dims(
        gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_layout)), 1
    ) + gl.expand_dims(b_rows * R, 0)
    for t in gl.static_range(STAGES):
        async_copy.buffer_load_to_shared(
            smem_a.index(t), act_ptr, a_offs + t * BLOCK_K, mask=a_mask
        )
        async_copy.buffer_load_to_shared(smem_b.index(t), up_ptr, b_offs + t * BLOCK_K)
        async_copy.commit_group()

    # Issued after the first slices so their waits do not cover it.
    branch: gl.constexpr = _branch_layout(HC, BLOCK_H, NUM_WARPS)
    e_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, gl.SliceLayout(2, branch)))
    e_b = gl.arange(0, HC, gl.SliceLayout(0, gl.SliceLayout(2, branch)))
    e_h = h_tile * BLOCK_H + gl.arange(
        0, BLOCK_H, gl.SliceLayout(0, gl.SliceLayout(1, branch))
    )
    rows3 = gl.expand_dims(gl.expand_dims(e_r, 1), 2)
    normalized = cdna4.buffer_load(
        normalized_ptr,
        rows3 * stride_nm
        + gl.expand_dims(gl.expand_dims(e_b * H, 0), 2)
        + gl.expand_dims(gl.expand_dims(e_h, 0), 1),
        mask=rows3 < tile_rows,
        other=0.0,
    )

    acc = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, mfma)
    for t in gl.static_range(K_ITERS):
        if K_ITERS - 1 - t < STAGES - 1:
            async_copy.wait_group(K_ITERS - 1 - t)
        else:
            async_copy.wait_group(STAGES - 1)
        a = smem_a.index(t % STAGES).load(dot_a)
        b = smem_b.index(t % STAGES).load(dot_b)
        if t + STAGES < K_ITERS:
            async_copy.buffer_load_to_shared(
                smem_a.index(t % STAGES),
                act_ptr,
                a_offs + (t + STAGES) * BLOCK_K,
                mask=a_mask,
            )
            async_copy.buffer_load_to_shared(
                smem_b.index(t % STAGES), up_ptr, b_offs + (t + STAGES) * BLOCK_K
            )
            async_copy.commit_group()
        acc = cdna4.mfma(a, b, acc)

    gate = gl.convert_layout(
        gl.reshape(acc.to(out_ptr.dtype.element_ty), [BLOCK_M, HC, BLOCK_H]), branch
    ).to(gl.float32)
    gated = normalized.to(gl.float32) / (1.0 + gl.exp(-gate))
    mixed = gl.sum(gated, axis=1) / HC
    out_layout: gl.constexpr = gl.SliceLayout(1, branch)
    o_r = gl.arange(0, BLOCK_M, gl.SliceLayout(1, out_layout))
    o_h = h_tile * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, out_layout))
    cdna4.buffer_store(
        mixed.to(out_ptr.dtype.element_ty),
        out_ptr,
        gl.expand_dims(o_r * stride_om, 1) + gl.expand_dims(o_h, 0),
        mask=gl.expand_dims(o_r < tile_rows, 1),
    )


def _workspace(
    device: torch.device, split_k: int, block_m: int, block_n: int, n_tiles: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 split partials and zeroed arrival counters for a tiling.

    Sized for ``MAX_ROWS`` so one buffer serves every row count of the
    tiling. The last split of each tile resets its counter, so the counters
    are zero again whenever a launch completes; launches sharing a workspace
    (one per device and tiling) must therefore be ordered on one stream, as
    the model's hyper-connection layers are.

    The first request for a tiling must run eagerly: under graph capture the
    counter zero fill would only run when that one graph replays, while every
    later launch of the tiling reuses the cached counters. Serving's eager
    warmups before each capture allocate every tiling a graph uses.
    """
    index = torch.cuda.current_device() if device.index is None else device.index
    key = (index, split_k, block_m, block_n, n_tiles)
    workspace = _workspaces.get(key)
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "gfx950 hyper-connection mix workspace is not initialized for "
                "graph capture; run this row count eagerly before capture"
            )
        tiles = -(-MAX_ROWS // block_m) * n_tiles
        workspace = (
            torch.empty(
                (tiles * split_k * block_m * block_n,),
                dtype=torch.float32,
                device=device,
            ),
            torch.zeros((tiles,), dtype=torch.int32, device=device),
        )
        _workspaces[key] = workspace
    return workspace


# Cold-cache rocprofv3 sweeps at the Qwen3.8 HC4/H2560/R320 shapes. Down:
# (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N), one K tile per split; 16-wide
# weight tiles and 1024-deep splits keep both the per-workgroup traffic and the last
# split's partial reduction small. Up: (BLOCK_M, BLOCK_H, BLOCK_R, WARPS_M).
def _down_config(rows: int) -> tuple[int, int, int, int, int]:
    if rows <= 32:
        return 16, 16, 1024, 1, 1
    return 64, 16, 1024, 4, 1


def _up_config(rows: int) -> tuple[int, int, int, int]:
    if rows <= 16:
        return 16, 16, 256, 1
    if rows <= 32:
        return 32, 16, 256, 1
    return 64, 16, 256, 1


def supports_gluon_hyperconnection_mix_gfx950(
    rows: int, hc_count: int, hidden_size: int, lowrank: int
) -> bool:
    """Whether the two-launch mix supports (and was tuned for) this shape."""
    wide = hc_count * hidden_size
    # The up kernel splits the rank into a 256 head and a power-of-two tail
    # that fills at least one 32-deep MFMA K step.
    tail = lowrank - 256
    return (
        1 <= rows <= MAX_ROWS
        and hc_count == 4
        and hidden_size % 16 == 0
        and wide % 10240 == 0
        and tail >= 32
        and tail & (tail - 1) == 0
    )


def launch_gluon_hyperconnection_mix_gfx950(
    normalized: torch.Tensor,
    projection_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
    projection_rows: int,
    projection_scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mix normalized hyper-connection branches in two launches.

    Args:
        normalized: Contiguous ``[rows, hc_count * hidden_size]`` FP16/BF16
            branches, ``1 <= rows <= MAX_ROWS``.
        projection_weight: Contiguous ``[stored_rows, wide]`` fused mix-down /
            inject weight; ``stored_rows`` is ``projection_rows`` or that
            rounded up to eight rows by model-loading padding, which is never
            read.
        up_weight: Contiguous ``[wide, lowrank]`` mix-up weight.
        hc_count: Number of branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.
        projection_rows: Logical weight rows: ``lowrank``, or ``lowrank +
            hc_count`` with inject logits.
        projection_scale: Scale applied to the down and inject projections.

    Returns:
        The mixed ``[rows, hidden_size]`` tensor in the input dtype and the
        ``[rows, hc_count]`` FP32 inject logits (``None`` without inject rows).
    """
    rows, wide = normalized.shape
    padded_rows = -(-projection_rows // 8) * 8
    if (
        normalized.dtype not in _SUPPORTED_DTYPES
        or projection_weight.dtype != normalized.dtype
        or up_weight.dtype != normalized.dtype
        or not all(
            t.is_contiguous() for t in (normalized, projection_weight, up_weight)
        )
        or wide != hc_count * hidden_size
        or up_weight.shape != (wide, lowrank)
        or projection_rows not in (lowrank, lowrank + hc_count)
        or projection_weight.shape not in ((projection_rows, wide), (padded_rows, wide))
        or not supports_gluon_hyperconnection_mix_gfx950(
            rows, hc_count, hidden_size, lowrank
        )
    ):
        raise ValueError(
            "GFX950 hyper-connection mix requires contiguous FP16/BF16 tensors, "
            f"1..{MAX_ROWS} rows, four branches, a wide dimension divisible by "
            "10240 and a rank of 256 plus a power of two of at least 32"
        )
    device = normalized.device
    dtype = normalized.dtype
    activated = torch.empty((rows, lowrank), dtype=dtype, device=device)
    inject = (
        torch.empty((rows, hc_count), dtype=torch.float32, device=device)
        if projection_rows > lowrank
        else None
    )
    mixed = torch.empty((rows, hidden_size), dtype=dtype, device=device)

    block_m, block_n, block_k, warps_m, warps_n = _down_config(rows)
    split_k = wide // block_k
    n_tiles = -(-projection_rows // block_n)
    partial, counters = _workspace(device, split_k, block_m, block_n, n_tiles)
    gluon_hyperconnection_mix_gfx950[(-(-rows // block_m) * n_tiles * split_k,)](
        normalized,
        projection_weight,
        activated,
        activated if inject is None else inject,
        partial,
        counters,
        rows,
        normalized.stride(0),
        activated.stride(0),
        0 if inject is None else inject.stride(0),
        float(projection_scale),
        K=wide,
        NP=projection_rows,
        LOWRANK=lowrank,
        N_TILES=n_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        num_warps=warps_m * warps_n,
        **extern_compile_options(),
    )

    block_m, block_h, block_r, warps_m = _up_config(rows)
    gluon_hyperconnection_mix_up_gfx950[
        (-(-rows // block_m) * (hidden_size // block_h),)
    ](
        activated,
        up_weight,
        normalized,
        mixed,
        rows,
        activated.stride(0),
        normalized.stride(0),
        mixed.stride(0),
        R=lowrank,
        H=hidden_size,
        HC=hc_count,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        BLOCK_R=block_r,
        WARPS_M=warps_m,
        num_warps=warps_m * hc_count,
    )
    return mixed, inject


# Cold-cache sweeps at the Qwen3.8 HC4/H2560/R320 shapes from 193 to 8192
# rows: (BLOCK_M, BLOCK_H, BLOCK_K, STAGES, WARPS_M, WARPS_N). 128-row by
# 4 x 32-column tiles keep three four-wave programs resident per CU, so one
# program's epilogue overlaps the others' weight and activation slices.
_PREFILL_UP_CONFIG = (128, 32, 32, 3, 2, 2)
_NUM_XCDS = 8


def supports_gluon_hyperconnection_mix_up_prefill_gfx950(
    hc_count: int, hidden_size: int, lowrank: int
) -> bool:
    """Whether the pipelined up projection supports this shape."""
    _, block_h, block_k, stages, _, _ = _PREFILL_UP_CONFIG
    return (
        hc_count == 4
        and hidden_size % (block_h * _NUM_XCDS) == 0
        and lowrank % block_k == 0
        and lowrank // block_k >= stages
    )


def launch_gluon_hyperconnection_mix_up_prefill_gfx950(
    activated: torch.Tensor,
    up_weight: torch.Tensor,
    normalized: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> torch.Tensor:
    """Gate and sum normalized branches with one pipelined up projection.

    Args:
        activated: ``[rows, lowrank]`` mix-down activation, unit inner stride.
        up_weight: Contiguous ``[hc_count * hidden_size, lowrank]`` weight.
        normalized: ``[rows, hc_count * hidden_size]`` branches, unit inner
            stride.
        hc_count: Number of branches.
        hidden_size: Width of one branch.
        lowrank: Rank of the mix gate bottleneck.

    Returns:
        ``mean_b(sigmoid(round(activated @ up_b.T)) * normalized_b)`` shaped
        ``[rows, hidden_size]`` in the input dtype, where ``round`` is the
        rounding to that dtype a standalone GEMM applies.
    """
    rows, wide = normalized.shape
    if (
        normalized.dtype not in _SUPPORTED_DTYPES
        or activated.dtype != normalized.dtype
        or up_weight.dtype != normalized.dtype
        or activated.shape != (rows, lowrank)
        or up_weight.shape != (wide, lowrank)
        or wide != hc_count * hidden_size
        or not up_weight.is_contiguous()
        or activated.stride(1) != 1
        or normalized.stride(1) != 1
        or not supports_gluon_hyperconnection_mix_up_prefill_gfx950(
            hc_count, hidden_size, lowrank
        )
    ):
        raise ValueError(
            "GFX950 prefill hyper-connection up projection requires FP16/BF16 "
            "tensors with unit inner strides, four branches, a branch width "
            "divisible by 256 and a rank divisible by 32 of at least 96"
        )
    mixed = torch.empty(
        (rows, hidden_size), dtype=normalized.dtype, device=normalized.device
    )
    if rows == 0:
        return mixed
    block_m, block_h, block_k, stages, warps_m, warps_n = _PREFILL_UP_CONFIG
    gluon_hyperconnection_mix_up_prefill_gfx950[
        (-(-rows // block_m) * (hidden_size // block_h),)
    ](
        activated,
        up_weight,
        normalized,
        mixed,
        rows,
        activated.stride(0),
        normalized.stride(0),
        mixed.stride(0),
        R=lowrank,
        H=hidden_size,
        HC=hc_count,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        BLOCK_K=block_k,
        STAGES=stages,
        WARPS_M=warps_m,
        WARPS_N=warps_n,
        NUM_XCDS=_NUM_XCDS,
        num_warps=warps_m * warps_n,
    )
    return mixed
