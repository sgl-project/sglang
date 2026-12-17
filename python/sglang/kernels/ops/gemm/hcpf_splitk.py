# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Vendored from flashinfer-ai/flashinfer PR #4266 at 629147317d4149a12e53bcef27808bac380c283f.
# With FlashInfer #7443 (854a896b3f, first released in v0.7.3) applied: the TMEM release waits for the barrier's
# phase 0, the owner reads the peers' partials at .acquire.cluster, and tcgen05 fences order the TMEM hand-offs.
"""Blackwell low-M BF16/FP16 GEMM with an in-kernel cluster split-K reduction.

Each cluster rank accumulates an exact K slice in FP32. Peers publish partials
to rank 0 through DSMEM; rank 0 reduces, casts, and stores once. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N and kernel-N carries public M.

LLHC2 copy (base: the dense split-K epilogue GEMM) with the HC producer-epilogue fold
("form c"), off unless ``fold`` is set:
  fold="down" (silu, split-K by branch): the activation is y_w = bf16(c * (1 + w)); the epilogue warps read the
    producer's per-(row, branch) sum-of-squares partials ss [rows, npp, 4], form rstd = rsqrt(sum / 2560 + eps), and
    scale each split's fp32 partial by its branch's rstd before the DSMEM reduce. Warp 3 of the bidx-0 CTAs writes
    the next read's gate partials part [rows, split_k, 4] = rstd * dot(y_w slice, inject slice) and (one CTA per
    branch) rstd [rows, 4].
  fold="up" (gate): x = y_w and xv = fp32(y_w) * rstd[m, g].

Options (compile-cache key; all bitwise; the served values are fixed in _get_compiled_splitk_kernel):
  rs=1 (fold down): rank-0 DSMEM gather of the live rows only (rows bucket fold_rows).
  rs=2 (fold down): reduce-scatter; live thread t sends its 4 values to rank t // (16 * rows / split_k),
    each rank sums its slice over source ranks 0..split_k-1 in order (the served order), applies silu, stores it.
  sgf=1 (fold down silu, gate sigmoid): sigmoid = rcp(exp(-v) + 1) with rcp.rn's fast path
    written out branch-free (rcp.approx + one FMA Newton step), so the per-thread sigmoids interleave instead of
    running one branchy rcp.rn / div.rn at a time; any d = exp(-v) + 1 outside [1, 2^126) sends the thread through
    the served expression. Exhaustively equal to rcp.rn on [1, 2^126) (hck2/bench/sgx.py).
  STAMP_BASE (module global, rig only): device address of a globaltimer/clock64 stamp buffer.
"""

from __future__ import annotations

import dataclasses
import logging

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cute_math
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = 227 * 1024

#: K extent of one CTA tile.
_CTA_K = 128

#: LLHC2 fold: hidden size per HC branch, branches, named barrier of the fold epilogue.
_FOLD_HIDDEN = 2560
_FOLD_HC = 4
_FOLD_BARRIER_ID = 6

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries public M, which is limited to 32.
_SUPPORTED_MMA_N = (8, 16, 32)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 8, 16)

#: Largest public M this low-M policy serves; a caller may raise it (``max_m``), the grid tiles public M.
_MAX_M = 32

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds.
_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 12


@dataclasses.dataclass(frozen=True, slots=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES

    if tactic.split_k == 1:
        return cursor

    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
    max_m: int = _MAX_M,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], "
            f"got {tactic.ab_stages}"
        )
    if not 1 <= m <= max(max_m, _MAX_M):
        raise ValueError(
            f"this low-M policy requires 1 <= M <= {max(max_m, _MAX_M)}, got {m}"
        )
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K or (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across "
            f"split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity)}"
        )


def default_tactic(m: int, n: int, k: int) -> SplitKTactic:
    """Choose the default occupancy-oriented tactic."""
    if n <= 512:
        mma_m = 64
        mma_n = 16 if n == 512 and m > 24 else 8
        requested_split = 4
    else:
        mma_n = 8 if m <= 8 else 16 if m <= 16 else 32
        if n <= 3072:
            mma_m = 128 if m <= 16 else 64
            requested_split = 4 if m <= 16 else 2
        elif n < 8192:
            mma_m = 64
            requested_split = 2
        else:
            mma_m = 128 if k <= 1024 and m <= 24 else 64
            requested_split = 1

    if k <= 4 * _CTA_K:
        requested_split = 1
    split_k = next(
        split_k
        for split_k in reversed(_SUPPORTED_SPLIT_K)
        if split_k <= requested_split and (k // _CTA_K) % split_k == 0
    )
    tactic = SplitKTactic(mma_m, mma_n, split_k, _MIN_AB_STAGES)
    max_stages = _max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES)
    tactic = dataclasses.replace(
        tactic,
        ab_stages=(
            _MIN_AB_STAGES
            if k <= 2 * _CTA_K and m > 8
            else min(max_stages, 6)
            if k <= 4 * _CTA_K
            else max_stages
        ),
    )
    validate_tactic(tactic, m, n, k)
    return tactic


__all__ = [
    "SplitKTactic",
    "default_tactic",
    "run_splitk_dense",
    "run_splitk_dense_silu",
    "run_splitk_dense_gate",
]


@dsl_user_op
def _map_shared_rank(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(
                smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(
                mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_ptr: "cute.Pointer",
    phase: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """``cute.arch.mbarrier_wait`` with ``.acquire.cluster`` semantics.

    The peers' ``st.async`` complete-tx operations release at cluster scope; the
    default ``.acquire.cta`` wait does not synchronize with other CTAs' threads.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "P1, [$0], $1, 10000000;\n\t"
        "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around an mbarrier hand-off of
    tcgen05 work (PTX ISA canonical tcgen05 synchronization patterns)."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0


def _sigmoid_f32(v):
    return cute_math.rcp(cute_math.exp(v * -1.0) + 1.0)


def _fasm(res, operands, text, constraints, loc, ip):
    return llvm.inline_asm(res, operands, text, constraints, has_side_effects=True, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _ld_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_fasm(T.f32(), [addr.ir_value(loc=loc, ip=ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def _st_f32(addr: Int64, v: Float32, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)], "st.global.f32 [$0], $1;", "l,f",
          loc, ip)


@dsl_user_op
def _st_v4_f32(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip)] + [x.ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
          "st.global.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f", loc, ip)


@dsl_user_op
def _ld_v4_b32(addr: Int64, *, loc=None, ip=None):
    res = _fasm(llvm.StructType.get_literal([T.i32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
                "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bf16x2_f32(word: Int32, *, loc=None, ip=None):
    res = _fasm(llvm.StructType.get_literal([T.f32()] * 2), [word.ir_value(loc=loc, ip=ip)],
                "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
                "and.b32 t, $2, 0xFFFF0000;\nmov.b32 $1, t;\n}\n", "=f,=f,r", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _div_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_fasm(T.f32(), [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)], "div.rn.f32 $0, $1, $2;",
                         "=f,f,f", loc, ip))


@dsl_user_op
def _ld_v4_cg(addr: Int64, *, loc=None, ip=None):
    res = _fasm(llvm.StructType.get_literal([T.i32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
                "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_shared_v4_b32(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _fasm(None, [x.ir_value(loc=loc, ip=ip) for x in (addr, a, b, c, d)], "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
          "r,r,r,r,r", loc, ip)


@dsl_user_op
def _fence_async_smem(*, loc=None, ip=None) -> None:
    _fasm(None, [], "fence.proxy.async.shared::cta;", "", loc, ip)


@dsl_user_op
def _tc_cp_a(taddr: Int32, desc: Int64, *, loc=None, ip=None) -> None:
    """HCX1 TS: one M128 x K16 bf16 slice of A (128 rows x 32 B, SW128 K-major descriptor) smem -> TMEM (8 columns)."""
    _fasm(None, [taddr.ir_value(loc=loc, ip=ip), desc.ir_value(loc=loc, ip=ip)],
          "tcgen05.cp.cta_group::1.128x256b [$0], $1;", "r,l", loc, ip)


@dsl_user_op
def _tc_mma_ts(d: Int32, a: Int32, bdesc: Int64, idesc: Int32, acc: Int32, *, loc=None, ip=None) -> None:
    """HCX1 TS: tcgen05.mma kind::f16 with A from TMEM, B from smem."""
    _fasm(None, [x.ir_value(loc=loc, ip=ip) for x in (d, a, bdesc, idesc, acc)],
          "{\n.reg .pred p;\nsetp.ne.b32 p, $4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [$0], [$1], $2, $3, p;\n}",
          "r,r,l,r,r", loc, ip)


@dsl_user_op
def _tc_mma_ss(d: Int32, adesc: Int64, bdesc: Int64, idesc: Int32, acc: Int32, *, loc=None, ip=None) -> None:
    """HCX3 DX 2: tcgen05.mma kind::f16 with A and B from smem (the served SS MMA, hand-built descriptors)."""
    _fasm(None, [x.ir_value(loc=loc, ip=ip) for x in (d, adesc, bdesc, idesc, acc)],
          "{\n.reg .pred p;\nsetp.ne.b32 p, $4, 0;\ntcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, p;\n}",
          "r,l,l,r,r", loc, ip)


@dsl_user_op
def _st_async_remote(vals, smem_ptr: cute.Pointer, mbar_ptr: cute.Pointer, rank: Int32, *, loc=None, ip=None) -> None:
    """HCX3 DX 1: publish 1, 2 or 4 FP32 values into a peer's SMEM, crediting their bytes (st.async b32 / v2 / v4)."""
    n = len(vals)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    vec = {1: ".b32", 2: ".v2.b32", 4: ".v4.b32"}[n]
    body = regs if n == 1 else "{" + regs + "}"
    llvm.inline_asm(
        None,
        [_map_shared_rank(smem_ptr, rank, loc=loc, ip=ip).ir_value()]
        + [v.bitcast(Int32).ir_value(loc=loc, ip=ip) for v in vals]
        + [_map_shared_rank(mbar_ptr, rank, loc=loc, ip=ip).ir_value()],
        f"st.async.shared::cluster.mbarrier::complete_tx::bytes{vec} [$0], {body}, [${n + 1}];",
        ",".join(["r"] * (n + 2)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


#: HCX1 BLD: B stage bytes (8 rows x 128 bf16, two 128B-swizzle atoms along K; the ARD v2 sB layout)
_BLD_STAGE_BYTES = 2048


@dsl_user_op
def _ko_clamp1(v: Float32, *, loc=None, ip=None) -> Float32:
    """HCX1 rig: clamp to [-1, 1] (NaN -> -1), keeping the data dependency on v (knocked-out MMA leaves TMEM stale)."""
    return Float32(_fasm(T.f32(), [v.ir_value(loc=loc, ip=ip)],
                         "{\n.reg .f32 t;\nmax.f32 t, $1, 0fBF800000;\nmin.f32 $0, t, 0f3F800000;\n}\n", "=f,f",
                         loc, ip))


@dsl_user_op
def _rsqrt_f32(v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_fasm(T.f32(), [v.ir_value(loc=loc, ip=ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


#: HCK2 rig stamps: [cta][point] of (globaltimer, clock64) u64 pairs; up' stamps start STAMP_UP_OFF bytes later.
STAMP_BASE = 0
STAMP_PTS = 16
STAMP_CTAS = 1280
STAMP_UP_OFF = STAMP_CTAS * STAMP_PTS * 16


@dsl_user_op
def _stamp_at(addr: Int64, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip)],
          "{\n.reg .u64 hk2t;\n.reg .u64 hk2c;\nmov.u64 hk2t, %globaltimer;\nmov.u64 hk2c, %clock64;\n"
          "st.global.v2.u64 [$0], {hk2t, hk2c};\n}\n", "l", loc, ip)


#: HCK2 SGF: d below this takes the branch-free reciprocal (normal result, no rcp.rn slow path).
SIG_FAST_LIM = 8.507059173023462e37  # 2^126


@dsl_user_op
def _rcp_nr(d: Float32, *, loc=None, ip=None) -> Float32:
    """rcp.rn.f32's fast path without its range branch: MUFU.RCP, e = 1 - d * r0, r0 + r0 * e (HCK2 SGF)."""
    return Float32(llvm.inline_asm(
        T.f32(), [d.ir_value(loc=loc, ip=ip)],
        "{\n.reg .f32 hk2r, hk2n, hk2e;\nrcp.approx.ftz.f32 hk2r, $1;\nneg.f32 hk2n, $1;\n"
        "fma.rn.f32 hk2e, hk2n, hk2r, 0f3F800000;\nfma.rn.f32 $0, hk2r, hk2e, hk2r;\n}\n",
        "=f,f", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _tc_ld8(taddr: Int32, *, loc=None, ip=None):
    """HCX2 GSH: this thread's TMEM lane x 8 fp32 columns (32x32b.x8: thread = lane), waited."""
    res = _fasm(llvm.StructType.get_literal([T.f32()] * 8), [taddr.ir_value(loc=loc, ip=ip)],
                "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];\n"
                "tcgen05.wait::ld.sync.aligned;", "=f,=f,=f,=f,=f,=f,=f,=f,r", loc, ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _tc_ld4(taddr: Int32, *, loc=None, ip=None):
    """UTAIL1 UT 4: this thread's TMEM lane x 4 fp32 columns (32x32b.x4: thread = lane), waited."""
    res = _fasm(llvm.StructType.get_literal([T.f32()] * 4), [taddr.ir_value(loc=loc, ip=ip)],
                "tcgen05.ld.sync.aligned.32x32b.x4.b32 {$0, $1, $2, $3}, [$4];\n"
                "tcgen05.wait::ld.sync.aligned;", "=f,=f,=f,=f,r", loc, ip)
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


#: Epilogue modes; "none" preserves the vendored store path byte-for-byte.
_EPILOGUE_MODES = ("none", "silu", "silu_mask", "gate")

#: Named barrier for the gate epilogue's SMEM staging round-trip.
_GATE_BARRIER_ID = 7

#: Alignment of the gate epilogue SMEM tile.
_GATE_TILE_ALIGN_BYTES = 16


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    # real_smem: _get_compiled_splitk_kernel may lower it; the default is the whole SM (stock).
    launch_smem = utils.get_smem_capacity_in_bytes("sm_100")

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        epilogue_mode: str = "none",
        epilogue_scale: float = 1.0,
        epilogue_group: int = 1,
        fold: str = "none",
        fold_npp: int = 10,
        fold_eps: float = 1e-6,
        fold_slots: int = 16,
        fold_rows: int = 8,
        upf: bool = False,
        rs: int = 0,
        sgf: int = 0,
        stamp: int = 0,
        ko: int = 0,
        bld: int = 0,
        padk: int = 0,
        ts: int = 0,
        gsh: int = 0,
        dx: int = 0,
        ut: int = 0,
    ) -> None:
        # HCX1 BLD (bitwise): warp 1 loads the B operand (the activation: y_w for down', t for up') with plain L2
        # loads after the grid wait and writes the B stages itself (ARD v2's swizzled layout) instead of the TMA.
        self.bld = bld
        if bld and not (tactic.mma_n == 8 and ((fold == "up" and tactic.split_k == 1 and tactic.ab_stages >= 3)
                                               or (fold == "down" and tactic.split_k == 16 and tactic.ab_stages >= 5))):
            raise ValueError("HCX1 bld needs mma_n 8 and fold up (split_k 1, >= 3 stages) or down (split_k 16, >= 5)")
        self.bld_kt = 3 if fold == "up" else 5
        # HCX1 PADK (bitwise: the pad columns of t and of the up weight are zero): the last k-tile issues only its
        # first padk MMAs (K real = 320 -> 4 of 8); 0 = all.
        self.padk = padk
        # HCX1 TS (fold up, M128 N8, split_k 1): the MMA warp copies each A (weight) K16 slice to TMEM with tcgen05.cp
        # as soon as its TMA lands (before the grid wait), then issues A-from-TMEM MMAs, so the post-wait MMAs stop
        # re-reading 4 KB of weights from smem per MMA. A lands on its own barriers (bar_a); bar_full counts B only.
        self.ts = ts
        if ts and not (fold == "up" and tactic.mma_m == 128 and tactic.mma_n == 8 and tactic.split_k == 1
                       and tactic.ab_stages >= 3):
            raise ValueError("HCX1 ts needs fold up, mma 128 x 8, split_k 1, >= 3 stages")
        # HCX2 GSH (fold up gate, M128 N8, group 4, UPF; bitwise): each epilogue thread holds the sigmoids of its
        # accumulator row (feature 4j + g) for the 8 token columns; the 4 g of output j sit in 4 consecutive lanes, so
        # lane l of warp w forms output (j = 8w + l // 4, token l % 4 (+ 4)) from 4 shuffles instead of the smem gate
        # tile + 128-thread barrier 7, with the served expression and order (gated = gated + sig * xv, g = 0..3).
        # Sigmoids and outputs of token columns 4..7 are skipped when the tile has <= 4 live rows. The accumulator is
        # loaded by 32x32b.x8 (thread = TMEM lane = row) instead of the served 16x256b copy.
        # HCX3 DX (fold down, M64 N8, split_k 16; bitwise, bits): 1 = direct send: each epilogue thread loads its own
        # accumulator row (32x32b.x8, thread = TMEM lane = row m = 16 w + l, lanes l < 16 of layout F) and sends its
        # fold_rows rstd-scaled values to rank 0 itself, skipping the fold tile smem stage + barrier 6 after the MMA
        # (the rstd barrier moves before the MMA wait); rank 0 sums the 15 peers in the served order. 2 = hand-built
        # SS MMA loop (8 tcgen05.mma per k-tile under one elect, precomputed SW128 descriptors) instead of the CuTe
        # dot loop. 4 = A (weights) lands on its own barriers, bar_full counts B only. 8 = gate rows spread: warp 3 of
        # CTA bx computes the gate partials of rows j = bx + 5 g (g < ceil(fold_rows / 5)) instead of bx 0 doing all
        # fold_rows rows; per-output arithmetic and the XOR shuffle tree are unchanged, so bits match. 16 (with 1) =
        # owner split: on rank 0 lane l + 16 takes the upper half of row (16 w + l)'s columns (own values by one
        # xor-16 shuffle), so 128 threads sum and store instead of 64; per-value order unchanged.
        self.dx = dx
        if dx and not (fold == "down" and tactic.mma_m == 64 and tactic.mma_n == 8 and tactic.split_k == 16
                       and rs == 1 and not ts and not bld and not padk):
            raise ValueError("HCX3 dx needs fold down, mma 64 x 8, split_k 16, rs 1, no ts / bld / padk")
        if (dx & 16) != 0 and not (dx & 1):
            raise ValueError("HCX3 dx 16 needs dx 1")
        self.gsh = gsh
        if gsh and not (fold == "up" and epilogue_mode == "gate" and epilogue_group == 4 and tactic.mma_m == 128
                        and tactic.mma_n == 8 and upf and not has_bias):
            raise ValueError("HCX2 gsh needs fold up gate, group 4, mma 128 x 8, UPF, no bias")
        # UTAIL1 UT (GSH gate tail; bitwise, bits): 4 = TMEM load 32x32b.x4 of token columns 0..3, plus a second x4
        # load of columns 4..7 only when the tile has > 4 live rows. 128 (needs SGF) = speculative store: the warp
        # stores the fast-form gate first, then votes once whether any lane had a d outside [1, 2^126); only then does
        # it redo the served form and store again (same final bits; the up' output is read only after this grid
        # completes). The common path runs straight to EXIT; the served layout jumps over ~1 KB of cold fallback
        # code there (rig5: -0.09 us/site with 4). 64 (test, with 128) = every warp takes the redo path.
        self.ut = ut
        if ut and not gsh:
            raise ValueError("UTAIL1 ut needs HCX2 gsh")
        if (ut & 128) and not sgf:
            raise ValueError("UTAIL1 ut 128 needs SGF")
        # HCX1 rig knockouts (timing only, results wrong; 0 = served code): 1 no tcgen05 MMA; 16 no grid wait before
        # the activation TMA / epilogue loads (warp 3 waits instead); down: 2 no DSMEM exchange, 4 no gate-partial warp,
        # 8 no rstd (ss) loads, 32 no TMEM load; up: 2 no gate math (sigmoid, staging, barrier 7, dot), 4 no TMEM
        # load, 8 no UPF loads.
        self.ko = ko
        if ko and fold not in ("down", "up"):
            raise ValueError("HCX1 ko needs fold down or up")
        self.upf = upf
        self.rs = rs
        self.sgf = sgf
        self.stamp = (stamp + (0 if fold == "down" else STAMP_UP_OFF)) if stamp else 0
        if rs and (fold != "down" or tactic.mma_m != 64 or tactic.mma_n != 8):
            raise ValueError("HCK2 rs needs fold=down with mma_m 64, mma_n 8")
        self.fold = fold
        self.fold_slots = fold_slots
        self.fold_rows = fold_rows
        if fold == "down" and (fold_slots not in (8, 16) or fold_rows not in (1, 2, 4, 8)):
            raise ValueError("fold=down: slots 8 or 16, rows bucket 1/2/4/8")
        self.fold_npp = fold_npp
        self.fold_eps = fold_eps
        if fold == "down" and (epilogue_mode != "silu" or tactic.split_k % _FOLD_HC or tactic.mma_n * _FOLD_HC != 32):
            raise ValueError("fold=down needs the silu epilogue, split_k divisible by 4 and mma_n 8")
        if fold == "up" and epilogue_mode != "gate":
            raise ValueError("fold=up needs the gate epilogue")
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.has_bias = has_bias
        self.epilogue_mode = epilogue_mode
        self.epilogue_scale = epilogue_scale
        self.epilogue_group = epilogue_group

        if epilogue_mode not in _EPILOGUE_MODES:
            raise ValueError(f"unsupported epilogue_mode={epilogue_mode}")
        if epilogue_mode == "gate":
            if tactic.split_k != 1:
                raise ValueError("gate epilogue requires split_k=1")
            if has_bias:
                raise ValueError("gate epilogue does not support bias")
            if epilogue_group < 2 or tactic.mma_m % epilogue_group:
                raise ValueError(
                    f"gate epilogue_group={epilogue_group} must divide "
                    f"mma_m={tactic.mma_m}"
                )
            gate_out_elems = (tactic.mma_m // epilogue_group) * tactic.mma_n
            if gate_out_elems % 128:
                raise ValueError(
                    f"gate tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                    f"{gate_out_elems} outputs; must be a multiple of 128"
                )
            gate_smem = (
                _align_up(_smem_bytes(tactic, tactic.ab_stages), _GATE_TILE_ALIGN_BYTES)
                + tactic.mma_m * tactic.mma_n * _FP32_BYTES
            )
            if gate_smem > _SMEM_CAPACITY_BYTES:
                raise ValueError(
                    f"gate epilogue needs {gate_smem} B of shared memory; "
                    f"only {_SMEM_CAPACITY_BYTES} B available"
                )

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(
                f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                f"{values_per_thread} "
                "values per epilogue thread; remote stores require a multiple of 4"
            )
        self.mailbox_elements = (
            (tactic.split_k - 1) * self.epilog_threads * values_per_thread
        )
        self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        x: cute.Tensor,
        out: cute.Tensor,
        f_ss: cute.Tensor,
        f_rstd: cute.Tensor,
        f_inj: cute.Tensor,
        f_part: cute.Tensor,
        f_yw: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias, x, out, f_ss, f_rstd, f_inj, f_part, f_yw).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.launch_smem),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        mX: cute.Tensor,  # Gate activation; dead unless epilogue_mode="gate"
        mOut: cute.Tensor,  # Gate output; dead unless epilogue_mode="gate"
        mSS: cute.Tensor,  # fold down: ss [rows, npp * 4] fp32
        mRstd: cute.Tensor,  # fold down (write) / up (read): rstd [rows, 4] fp32
        mInj: cute.Tensor,  # fold down: next read's inject weight [4, 4 * 2560] bf16
        mPart: cute.Tensor,  # fold down: next gate partials [rows, split_k * 4] fp32
        mYw: cute.Tensor,  # fold down: the activation y_w [rows, K] bf16 (row-major view of B)
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        if cutlass.const_expr(self.ts != 0 or (self.dx & 4) != 0):
            bar_a = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(stages),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            bar_a = bar_full
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if cutlass.const_expr(self.epilogue_mode == "gate"):
            gate_tile = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n)),
                alignment=_GATE_TILE_ALIGN_BYTES,
            )
        else:
            gate_tile = mailbox

        if cutlass.const_expr(self.fold == "down"):
            fold_tile = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout((self.cta_m, self.cta_n)),
                alignment=_GATE_TILE_ALIGN_BYTES,
            )
            fold_rstd = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.cta_n),
                alignment=_GATE_TILE_ALIGN_BYTES,
            )
        else:
            fold_tile = mailbox
            fold_rstd = mailbox

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    if cutlass.const_expr(self.ts != 0 or (self.dx & 4) != 0):
                        cute.arch.mbarrier_init(bar_full + i, 1)
                        cute.arch.mbarrier_init(bar_a + i, 1)
                    else:
                        cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp != 0):
            if warp_idx == 0:
                if cute.arch.lane_idx() == 0:
                    self._st(0)

        # Warp 3 is idle (fold down: the bidx-0 CTAs' warp 3 forms the next gate partials); warps 4-7 run the epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_a,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 1:
            if cutlass.const_expr(self.bld != 0):
                self.bld_b_warp(mB, sB, bar_full, bar_empty, n_idx, k_tile_start, k_tile_count)
            else:
                self.dma_warp(
                    bar_full,
                    bar_empty,
                    bar_tma_epilog,
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                    sB,
                    cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                    k_tile_start,
                    k_tile_count,
                    False,
                )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_a,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx == 3:
            if cutlass.const_expr(self.fold == "down" and not (self.ko & 4) and (self.dx & 8) != 0):
                if bidx < Int32(min(self.fold_rows, 5)):
                    self.fold_gate_warp(mSS, mRstd, mInj, mPart, mYw, split_rank, n_idx,
                                        cute.size(mA, mode=[1]) // self.split_k, bidx)
            elif cutlass.const_expr(self.fold == "down" and not (self.ko & 4)):
                if bidx == 0:
                    self.fold_gate_warp(mSS, mRstd, mInj, mPart, mYw, split_rank, n_idx,
                                        cute.size(mA, mode=[1]) // self.split_k, bidx)
            if cutlass.const_expr(self.ko & 16):
                cute.arch.griddepcontrol_wait()
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                gate_tile,
                mX,
                mOut,
                bidx,
                n_idx,
                mSS,
                mRstd,
                fold_tile,
                fold_rstd,
            )

    @cute.experimental.jit
    def fold_gate_warp(
        self,
        mSS: cute.Tensor,
        mRstd: cute.Tensor,
        mInj: cute.Tensor,
        mPart: cute.Tensor,
        mYw: cute.Tensor,
        split_rank: cutlass.Int32,
        n_idx: cutlass.Int32,
        k_split: cutlass.Int32,
        gbx: cutlass.Int32,
    ):
        """Next gate partials: slot q of [rows, slots, 4] = rstd[row, b] * sum_k y_w[row, k] * inject[c, k] over the
        slot's K span (slots 16: this split's 640 columns; slots 8: the even split's and its neighbour's 1280, the
        served hc_combine_norm_gate split). The inject span loads before the PDL wait; every y_w load issues before
        the first FMA (fold_rows rows, compile time; rows past the end read the last row and are not stored); the
        fold_rows * 4 sums are reduced over the warp, lane L ending with (row (L % live) // 4, c L % 4)."""
        lane = cute.arch.lane_idx()
        rows = cute.size(mYw, mode=[0])
        kdim = cute.size(mYw, mode=[1])
        spb = self.split_k // _FOLD_HC
        branch = split_rank // spb
        ksplit = cutlass.const_expr(_FOLD_HC * _FOLD_HIDDEN // self.split_k)
        pair = cutlass.const_expr(self.split_k // self.fold_slots)
        span_vecs = cutlass.const_expr(ksplit * pair // 8)
        nlv = cutlass.const_expr((span_vecs + 31) // 32)
        tail = cutlass.const_expr(span_vecs % 32)
        k0 = (split_rank // pair) * (ksplit * pair)
        vecs = []
        for vi in cutlass.range_constexpr(nlv):
            if cutlass.const_expr(vi == nlv - 1 and tail != 0):
                vecs.append(cutlass.select_(lane < tail, lane + 32 * vi, lane))
            else:
                vecs.append(lane + 32 * vi)
        wl = cutlass.select_(lane < tail, Float32(1.0), Float32(0.0)) if tail != 0 else Float32(1.0)
        inj_base = mInj.iterator.toint()
        inj = []
        for c in cutlass.range_constexpr(_FOLD_HC):
            for vi in cutlass.range_constexpr(nlv):
                inj.append(_ld_v4_b32(inj_base + (Int64(c) * Int64(kdim) + Int64(k0 + vecs[vi] * 8)) * Int64(2)))
        cute.arch.griddepcontrol_wait()
        yw_base = mYw.iterator.toint()
        yws = []
        # HCX3 DX 8: this CTA's rows are j = gbx + 5 g (g < grows); served: all fold_rows rows (j = g).
        grows = cutlass.const_expr((self.fold_rows + 4) // 5 if (self.dx & 8) != 0 else self.fold_rows)
        for j in cutlass.range_constexpr(grows):
            if cutlass.const_expr((self.dx & 8) != 0):
                gj = gbx + Int32(5 * j)
                row_j = cutlass.select_(n_idx * self.cta_n + gj < rows, n_idx * self.cta_n + gj, rows - 1)
            else:
                row_j = cutlass.select_(n_idx * self.cta_n + j < rows, n_idx * self.cta_n + j, rows - 1)
            for vi in cutlass.range_constexpr(nlv):
                yws.append(_ld_v4_b32(yw_base + (Int64(row_j) * Int64(kdim) + Int64(k0 + vecs[vi] * 8)) * Int64(2)))
        row_l = n_idx * self.cta_n + lane % self.cta_n
        row_ok = row_l < rows
        row_c = cutlass.select_(row_ok, row_l, rows - 1)
        tot = Float32(0.0)
        for p in cutlass.range_constexpr(self.fold_npp):
            tot = tot + mSS[row_c, p * _FOLD_HC + branch]
        rstd = cutlass.select_(row_ok, _rsqrt_f32(_div_rn(tot, Float32(_FOLD_HIDDEN)) + self.fold_eps), Float32(0.0))
        if split_rank % spb == 0:
            if lane < self.cta_n:
                if row_ok:
                    if cutlass.const_expr((self.dx & 8) != 0):
                        if gbx == 0:
                            mRstd[row_l, branch] = rstd
                    else:
                        mRstd[row_l, branch] = rstd
        live = cutlass.const_expr(grows * _FOLD_HC)
        d = [Float32(0.0)] * live
        for j in cutlass.range_constexpr(grows):
            for vi in cutlass.range_constexpr(nlv):
                for q in cutlass.range_constexpr(4):
                    y_lo, y_hi = _bf16x2_f32(yws[j * nlv + vi][q])
                    if cutlass.const_expr(vi == nlv - 1 and tail != 0):
                        y_lo = y_lo * wl
                        y_hi = y_hi * wl
                    for c in cutlass.range_constexpr(_FOLD_HC):
                        i_lo, i_hi = _bf16x2_f32(inj[c * nlv + vi][q])
                        d[j * _FOLD_HC + c] = d[j * _FOLD_HC + c] + y_lo * i_lo
                        d[j * _FOLD_HC + c] = d[j * _FOLD_HC + c] + y_hi * i_hi
        # Offsets >= live: plain butterfly sums; below: reduce-scatter, a lane keeping the half chosen by (lane & o).
        for lvl in cutlass.range_constexpr(5):
            o = cutlass.const_expr(16 >> lvl)
            if cutlass.const_expr(o >= live):
                for i in cutlass.range_constexpr(live):
                    d[i] = d[i] + cute.arch.shuffle_sync_bfly(d[i], offset=o)
            else:
                up = (lane & o) != 0
                for i in cutlass.range_constexpr(o):
                    send = cutlass.select_(up, d[i], d[i + o])
                    keep = cutlass.select_(up, d[i + o], d[i])
                    d[i] = keep + cute.arch.shuffle_sync_bfly(send, offset=o)
        jl = (lane % live) // _FOLD_HC
        if cutlass.const_expr((self.dx & 8) != 0):
            jl = gbx + Int32(5) * jl
        row_s = n_idx * self.cta_n + jl
        r_s = cute.arch.shuffle_sync(rstd, jl)
        if split_rank % pair == 0:
            if lane < live:
                if row_s < rows:
                    _st_f32(mPart.iterator.toint() + (Int64(row_s) * Int64(self.fold_slots * _FOLD_HC)
                                                      + Int64((split_rank // pair) * _FOLD_HC + lane % _FOLD_HC))
                            * Int64(4), r_s * d[0])
        if cutlass.const_expr(self.stamp != 0):
            if lane == 0:
                self._st(12)

    def _st(self, p):
        """HCK2 rig: stamp point p of this CTA (one thread calls it)."""
        if self.stamp:
            bx, by, _ = cute.arch.block_idx()
            cta = bx + by * Int32(80)
            _stamp_at(Int64(self.stamp) + (Int64(cta) * Int64(STAMP_PTS) + Int64(p)) * Int64(16))

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl and not (self.ko & 16)):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not is_a and self.stamp != 0):
            if cute.arch.lane_idx() == 0:
                self._st(2)

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(is_a and self.stamp != 0):
            if cute.arch.lane_idx() == 0:
                self._st(1)
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def bld_b_warp(self, mB: cute.Tensor, sB: cute.Tensor, bar_full, bar_empty, n_idx: cutlass.Int32,
                   k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32):
        """HCX1 BLD B producer: after the grid wait, every lane issues all of its 16-byte loads of the tile's 8 rows x
        (bld_kt * 128) columns (rows past the end read the last row, stored as zero: the TMA's OOB fill), writes them
        to the B stages (8 rows x 128 bf16 per stage, 128B swizzle), then arrives on every stage."""
        lane = cute.arch.lane_idx()
        rows = cute.size(mB, mode=[0])
        kdim = cute.size(mB, mode=[1])
        # lane = (row, l4): 4 lanes per row, lane covers 16-byte vectors kv = 4c + l4 (c < 4 * bld_kt), so the
        # global address is lane base + 64c and the 128B-swizzled smem offset is one of two lane bases + const(c)
        row = lane // Int32(4)
        l4 = lane % Int32(4)
        rg = n_idx * Int32(self.cta_n) + row
        ok = rg < rows
        rc = cutlass.select_(ok, rg, rows - 1)
        gl = (mB.iterator.toint() + Int64(k_tile_start) * Int64(self.cta_k * 2)
              + (Int64(rc) * Int64(kdim) + Int64(l4 * Int32(8))) * Int64(2))
        sr = sB.iterator.toint() + row * Int32(128)
        s0 = sr + (l4 ^ row) * Int32(16)
        s1 = sr + ((l4 ^ row) ^ Int32(4)) * Int32(16)
        if cutlass.const_expr(self.use_pdl and not (self.ko & 16)):
            cute.arch.griddepcontrol_wait()
        nc = cutlass.const_expr(4 * self.bld_kt)
        got = []
        if cutlass.const_expr(self.padk != 0):  # vectors c cover columns 32c..32c+31; the MMAs skip the last tile's pad
            nc = cutlass.const_expr(min(nc, 4 * (self.bld_kt - 1) + (self.padk * 16 + 31) // 32))
        for c in cutlass.range_constexpr(nc):
            got.append(_ld_v4_cg(gl + Int64(64 * c)))
        zero = Int32(0)
        for c in cutlass.range_constexpr(nc):
            w = got[c]
            so = (s1 if c % 2 else s0) + Int32((c // 4) * _BLD_STAGE_BYTES + ((c % 4) // 2) * 1024)
            _st_shared_v4_b32(so, cutlass.select_(ok, w[0], zero), cutlass.select_(ok, w[1], zero),
                              cutlass.select_(ok, w[2], zero), cutlass.select_(ok, w[3], zero))
        _fence_async_smem()
        cute.arch.sync_warp()
        if lane == Int32(0):
            for st in cutlass.range_constexpr(self.bld_kt):
                cute.arch.mbarrier_arrive(bar_full + st)
        self._drain_producer(bar_empty, Int32(1), k_tile_count)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_a,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = 256
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        if cutlass.const_expr(self.ts != 0):
            # SW128 K-major descriptors as the served MMA builds them: A stage 32 KB (two 16 KB atoms), B stage 2 KB
            tb = tmem_ptr.toint()
            a_lo = ((sA.iterator.toint() >> 4) & Int32(0x3FFF)) | Int32(0x10000)
            b_lo = ((sB.iterator.toint() >> 4) & Int32(0x3FFF)) | Int32(0x10000)
            a_hi = Int64(0x40004040) << Int64(32)
            b_hi = Int64(0x40004000) << Int64(32)
            idesc = Int32((1 << 4) | (1 << 7) | (1 << 10) | ((self.cta_n >> 3) << 17) | ((self.cta_m >> 4) << 24))
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                cute.arch.mbarrier_wait(bar_a + stage, 0)
                _tcgen05_fence(before=False)
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(mma_inst_tile_k):
                        ta = tb + Int32(32 + 8 * kb) + k_tile * Int32(8 * mma_inst_tile_k)
                        ad = a_hi | Int64(a_lo + stage * Int32(2048) + Int32((kb // 4) * 1024 + (kb % 4) * 2))
                        if cutlass.const_expr(self.padk != 0 and kb >= self.padk):
                            if k_tile != k_tile_count - 1:
                                _tc_cp_a(ta, ad)
                        else:
                            _tc_cp_a(ta, ad)
        if cutlass.const_expr((self.dx & 2) != 0):
            # HCX3 DX 2: SW128 K-major descriptors as the served MMA builds them (HCX2 TSD's SS slices): A stage 16 KB
            # (two 8 KB atoms of 64 rows x 128 B), B stage 2 KB (two 1 KB atoms of 8 rows x 128 B).
            dx_tb = tmem_ptr.toint()
            dx_alo = ((sA.iterator.toint() >> 4) & Int32(0x3FFF)) | Int32(0x10000)
            dx_blo = ((sB.iterator.toint() >> 4) & Int32(0x3FFF)) | Int32(0x10000)
            dx_ahi = Int64(0x40004040) << Int64(32)
            dx_bhi = Int64(0x40004000) << Int64(32)
            dx_id = Int32((1 << 4) | (1 << 7) | (1 << 10) | ((self.cta_n >> 3) << 17) | ((self.cta_m >> 4) << 24))
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            if cutlass.const_expr((self.dx & 4) != 0):
                cute.arch.mbarrier_wait(bar_a + stage, 0)
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            if cutlass.const_expr(self.stamp != 0):
                if cute.arch.lane_idx() == 0:
                    self._st(3)
                    if k_tile == 0:
                        self._st(15)
            _tcgen05_fence(before=False)
            if cutlass.const_expr((self.dx & 2) != 0 and not (self.ko & 1)):
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(mma_inst_tile_k):
                        dx_ad = dx_ahi | Int64(dx_alo + stage * Int32(1024) + Int32((kb // 4) * 512 + (kb % 4) * 2))
                        dx_bd = dx_bhi | Int64(dx_blo + stage * Int32(128) + Int32((kb // 4) * 64 + (kb % 4) * 2))
                        dx_acc = Int32(1) if kb > 0 else cutlass.select_(k_tile != 0, Int32(1), Int32(0))
                        _tc_mma_ss(dx_tb, dx_ad, dx_bd, dx_id, dx_acc)
            elif cutlass.const_expr(self.ts != 0):
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(mma_inst_tile_k):
                        ta = tb + Int32(32 + 8 * kb) + k_tile * Int32(8 * mma_inst_tile_k)
                        bd = b_hi | Int64(b_lo + stage * Int32(128) + Int32((kb // 4) * 64 + (kb % 4) * 2))
                        acc = Int32(1) if kb > 0 else cutlass.select_(k_tile != 0, Int32(1), Int32(0))
                        if cutlass.const_expr(self.padk != 0 and kb >= self.padk):
                            if k_tile != k_tile_count - 1:
                                _tc_mma_ts(tb, ta, bd, idesc, acc)
                        else:
                            _tc_mma_ts(tb, ta, bd, idesc, acc)
            elif cutlass.const_expr(not (self.ko & 1)):
                for k_block in range(mma_inst_tile_k):
                    if k_block == 0:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    else:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                    if cutlass.const_expr(self.padk != 0):
                        if k_block < self.padk or k_tile != k_tile_count - 1:
                            cute_ext.dot(
                                mma_atom,
                                cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                                cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                                accumulator,
                            )
                    else:
                        cute_ext.dot(
                            mma_atom,
                            cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                            cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                            accumulator,
                        )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        if cutlass.const_expr(self.stamp != 0):
            if cute.arch.lane_idx() == 0:
                self._st(4)
        # The release arrival must land in phase 1. Made while phase 0 is still
        # open, it counts toward phase 0, and the parity-1 wait can then pass
        # before the epilogue has read TMEM.
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        gate_tile,
        mX: cute.Tensor,
        mOut: cute.Tensor,
        bidx: cutlass.Int32,
        n_idx: cutlass.Int32,
        mSS: cute.Tensor,
        mRstd: cute.Tensor,
        fold_tile,
        fold_rstd,
    ):
        if cutlass.const_expr(self.fold == "down"):
            # rstd of this split's branch for the tile's rows, before the MMA completes.
            if cutlass.const_expr(not (self.ko & 16)):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.ko & 8):
                if epi_tid < self.cta_n:
                    fold_rstd[epi_tid] = Float32(1.0)
            else:
                if epi_tid < self.cta_n:
                    rows = cute.size(mSS, mode=[0])
                    row = n_idx * self.cta_n + epi_tid
                    row_ok = row < rows
                    row_c = cutlass.select_(row_ok, row, rows - 1)
                    branch = split_rank // (self.split_k // _FOLD_HC)
                    tot = Float32(0.0)
                    for p in cutlass.range_constexpr(self.fold_npp):
                        tot = tot + mSS[row_c, p * _FOLD_HC + branch]
                    fold_rstd[epi_tid] = cutlass.select_(
                        row_ok, _rsqrt_f32(_div_rn(tot, Float32(_FOLD_HIDDEN)) + self.fold_eps), Float32(0.0))
            if cutlass.const_expr(self.stamp != 0):
                if epi_tid == 0:
                    self._st(5)
            if cutlass.const_expr((self.dx & 1) != 0):
                # HCX3 DX 1: rstd visible to every epilogue thread before the MMA wait (barrier 6 moves here).
                cute.arch.barrier(barrier_id=_FOLD_BARRIER_ID, number_of_threads=self.epilog_threads)
                dx_r = [fold_rstd[n] for n in range(self.fold_rows)]
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        if cutlass.const_expr(self.has_bias):
            bias_dtype = gBias_tile.element_type
            rBias = cute_ext.allocate(
                bias_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            rBiasAcc = cute_ext.allocate(
                self.acc_dtype,
                cute.AddressSpace.rmem,
                rmem_layout,
                alignment=32,
            )
            if split_rank == OWNER_RANK:
                cute.arch.mbarrier_wait(bar_tma_epilog, 0)
                cute_ext.partition_and_copy(
                    cute.make_tiled_copy_D(
                        cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), bias_dtype),
                        tiled_copy_t2r,
                    ).get_slice(epi_tid),
                    cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0],
                    rBias,
                )
                rBiasAcc.store(rBias.load().to(self.acc_dtype))

        # upf: the gate epilogue's mX (and fold rstd) loads issue right after the grid wait,
        # overlapping the activation TMA and the MMA, instead of after the MMA + TMEM load + smem staging (same bits).
        pf_vals = []
        if cutlass.const_expr(self.upf and self.epilogue_mode == "gate" and (self.ko & 8)):
            for pf_it in cutlass.range_constexpr(((self.cta_m // self.epilogue_group) * self.cta_n) // self.epilog_threads):
                for pf_g in cutlass.range_constexpr(self.epilogue_group):
                    pf_vals.append(Float32(1.0))
        if cutlass.const_expr(self.upf and self.epilogue_mode == "gate" and not (self.ko & 8)):
            if cutlass.const_expr(self.use_pdl and not (self.ko & 16)):
                cute.arch.griddepcontrol_wait()
            pf_rows = cute.size(mOut, mode=[0])
            pf_hs = cute.size(mOut, mode=[1])
            pf_jpt = self.cta_m // self.epilogue_group
            for pf_it in cutlass.range_constexpr((pf_jpt * self.cta_n) // self.epilog_threads):
                pf_elem = pf_it * self.epilog_threads + epi_tid
                pf_m = n_idx * self.cta_n + pf_elem // pf_jpt
                pf_j = bidx * pf_jpt + pf_elem % pf_jpt
                if cutlass.const_expr(self.gsh != 0):
                    # GSH output map: lane l of epilogue warp w -> j = 8 w + l // 4, token 4 pf_it + l % 4
                    pf_m = n_idx * self.cta_n + Int32(4 * pf_it) + (epi_tid % 32) % 4
                    pf_j = bidx * pf_jpt + (epi_tid // 32) * 8 + (epi_tid % 32) // 4
                pf_mc = cutlass.select_(pf_m < pf_rows, pf_m, pf_rows - 1)
                for pf_g in cutlass.range_constexpr(self.epilogue_group):
                    pf_x = mX[pf_mc, pf_g * pf_hs + pf_j].to(cutlass.Float32)
                    if cutlass.const_expr(self.fold == "up"):
                        pf_x = pf_x * mRstd[pf_mc, pf_g]
                    pf_vals.append(pf_x)
        if cutlass.const_expr(self.stamp != 0 and self.epilogue_mode == "gate"):
            if epi_tid == 0:
                self._st(5)
        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        if cutlass.const_expr(self.stamp != 0):
            if epi_tid == 0:
                self._st(6)
        _tcgen05_fence(before=False)
        if cutlass.const_expr(self.gsh != 0):
            # GSH: the served copy is 16x256b (2 rows x 2 columns per thread); the shuffle map needs thread = row
            g_ta = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr).toint() + (
                ((epi_tid // 32) * Int32(32)) << Int32(16))
            if cutlass.const_expr((self.ut & 4) != 0):
                g_v4 = _tc_ld4(g_ta)
                for g_i in cutlass.range_constexpr(4):
                    rAcc[g_i] = g_v4[g_i]
                if n_idx * self.cta_n + Int32(4) < cute.size(mOut, mode=[0]):
                    g_v5 = _tc_ld4(g_ta + Int32(4))
                    for g_i in cutlass.range_constexpr(4):
                        rAcc[4 + g_i] = g_v5[g_i]
            else:
                g_v = _tc_ld8(g_ta)
                for g_i in cutlass.range_constexpr(8):
                    rAcc[g_i] = g_v[g_i]
        elif cutlass.const_expr((self.dx & 1) != 0):
            # HCX3 DX 1: thread = TMEM lane: lane l < 16 of epilogue warp w holds row m = 16 w + l (layout F, lane
            # alignment 0), columns n = 0..7; lanes 16-31 load lanes the M64 MMA never writes and send nothing.
            if cutlass.const_expr(not (self.ko & 32)):
                dx_v = _tc_ld8(cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr).toint()
                               + (((epi_tid // 32) * Int32(32)) << Int32(16)))
            else:
                dx_v = [Float32(epi_tid + i) * Float32(0.001) for i in range(8)]
            if cutlass.const_expr((self.ko & 1) and not (self.ko & 32)):
                dx_v = [_ko_clamp1(v) for v in dx_v]
        elif cutlass.const_expr(not (self.ko & (32 if self.fold == "down" else 4))):
            cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        else:
            for ko_i in cutlass.range_constexpr(cute.size(rAcc)):
                rAcc[ko_i] = Float32(epi_tid + ko_i) * Float32(0.001)
        if cutlass.const_expr((self.ko & 1) and not (self.ko & (32 if self.fold == "down" else 4))
                              and not (self.dx & 1)):
            for ko_i in cutlass.range_constexpr(cute.size(rAcc)):
                rAcc[ko_i] = _ko_clamp1(rAcc[ko_i])
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        if cutlass.const_expr(self.stamp != 0):
            if epi_tid == 0:
                self._st(7)

        if cutlass.const_expr(self.fold == "down"):
            if cutlass.const_expr((self.dx & 1) != 0):
                self.fold_direct(dx_v, dx_r, mailbox, bar_reduce, split_rank, epi_tid, gD_tile, n_idx,
                                 cute.size(mSS, mode=[0]))
            else:
                self.fold_reduce_store(rAcc, thr_t2r, epi_tile, fold_tile, fold_rstd, mailbox, bar_reduce,
                                       split_rank, epi_tid, gD_tile, n_idx, cute.size(mSS, mode=[0]))
        # Peers publish FP32 partials; only rank 0 reduces and stores.
        if cutlass.const_expr(self.split_k > 1 and self.fold != "down"):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(
                self.epilog_threads * values_per_thread
            )
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + epi_tid * values_per_thread
                        + value_idx,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(values_per_thread):
                        rAcc[value_idx] = (
                            rAcc[value_idx]
                            + mailbox[
                                peer * values_per_peer
                                + epi_tid * values_per_thread
                                + value_idx
                            ]
                        )

        if cutlass.const_expr(self.fold != "down"):
            if split_rank == OWNER_RANK:
                if cutlass.const_expr(self.has_bias and self.epilogue_mode != "silu_mask"):
                    rAcc.store(rAcc.load() + rBiasAcc.load())

                if cutlass.const_expr(self.epilogue_mode == "silu"):
                    scaled = rAcc.load() * self.epilogue_scale
                    rAcc.store(scaled * _sigmoid_f32(scaled))

                # silu_mask: the "bias" operand is a per-N 0/1 mask; masked-off columns keep scale * acc (no silu).
                if cutlass.const_expr(self.epilogue_mode == "silu_mask"):
                    scaled = rAcc.load() * self.epilogue_scale
                    mask = rBiasAcc.load()
                    rAcc.store(scaled * (_sigmoid_f32(scaled) * mask + (1.0 - mask)))

                if cutlass.const_expr(self.epilogue_mode == "gate" and (self.ko & 2)):
                    ko_rows = cute.size(mOut, mode=[0])
                    ko_jpt = self.cta_m // self.epilogue_group
                    for it in cutlass.range_constexpr((ko_jpt * self.cta_n) // self.epilog_threads):
                        elem = it * self.epilog_threads + epi_tid
                        m_global = n_idx * self.cta_n + elem // ko_jpt
                        j_global = bidx * ko_jpt + elem % ko_jpt
                        if m_global < ko_rows:
                            xv = pf_vals[it * self.epilogue_group] if self.upf else Float32(1.0)
                            mOut[m_global, j_global] = (rAcc[it] * xv).to(c_dtype)
                if cutlass.const_expr(self.epilogue_mode == "gate" and not (self.ko & 2) and self.gsh != 0):
                    if cutlass.const_expr((self.ut & 128) != 0):
                        self.gsh_gate_sp(rAcc, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype)
                    else:
                        self.gsh_gate(rAcc, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype)
                if cutlass.const_expr(self.epilogue_mode == "gate" and not (self.ko & 2) and self.gsh == 0):
                    group = self.epilogue_group
                    rSig = cute_ext.allocate(
                        self.acc_dtype,
                        cute.AddressSpace.rmem,
                        rmem_layout,
                        alignment=32,
                    )
                    if cutlass.const_expr(self.sgf):
                        # HCK2 SGF: interleaved branch-free sigmoids; a d outside [1, 2^126) redoes the served form.
                        nbad = Int32(0)
                        for si in cutlass.range_constexpr(cute.size(rmem_layout)):
                            sd = cute_math.exp(rAcc[si] * -1.0) + 1.0
                            rSig[si] = _rcp_nr(sd)
                            nbad = nbad + Int32(cutlass.select_(sd < SIG_FAST_LIM, Int32(0), Int32(1)))
                        if nbad != Int32(0):
                            rSig.store(_sigmoid_f32(rAcc.load()))
                    else:
                        rSig.store(_sigmoid_f32(rAcc.load()))
                    sGate_epi = cute.flat_divide(gate_tile, epi_tile)
                    cute_ext.partition_and_copy(thr_t2r, rSig, sGate_epi[None, None, 0, 0])
                    cute.arch.barrier(
                        barrier_id=_GATE_BARRIER_ID,
                        number_of_threads=self.epilog_threads,
                    )
                    if cutlass.const_expr(self.stamp != 0):
                        if epi_tid == 0:
                            self._st(8)
                    rows = cute.size(mOut, mode=[0])
                    hs = cute.size(mOut, mode=[1])
                    j_per_tile = self.cta_m // group
                    total_out = j_per_tile * self.cta_n
                    for it in cutlass.range_constexpr(total_out // self.epilog_threads):
                        elem = it * self.epilog_threads + epi_tid
                        j_local = elem % j_per_tile
                        m_local = elem // j_per_tile
                        m_global = n_idx * self.cta_n + m_local
                        j_global = bidx * j_per_tile + j_local
                        if m_global < rows:
                            gated = cutlass.Float32(0.0)
                            for g in cutlass.range_constexpr(group):
                                sig = gate_tile[j_local * group + g, m_local]
                                if cutlass.const_expr(self.upf):
                                    xv = pf_vals[it * group + g]
                                else:
                                    xv = mX[m_global, g * hs + j_global].to(cutlass.Float32)
                                    if cutlass.const_expr(self.fold == "up"):
                                        xv = xv * mRstd[m_global, g]
                                gated = gated + sig * xv
                            mOut[m_global, j_global] = (gated * self.epilogue_scale).to(
                                c_dtype
                            )
                    if cutlass.const_expr(self.stamp != 0):
                        if epi_tid == 0:
                            self._st(11)
                        if epi_tid == 64:
                            self._st(14)
                        if epi_tid == 127:
                            self._st(13)
                if cutlass.const_expr(not (self.epilogue_mode == "gate" and not (self.ko & 2))):
                    rD.store(rAcc.load().to(c_dtype))
                    # Preserve TMEM coordinates; the copy predicates output tails.
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

        # The reduction mbarrier covers remote stores; no cluster barrier needed.

    @cute.experimental.jit
    def gsh_gate(self, rAcc, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype: cutlass.Constexpr):
        """HCX2 GSH gate epilogue (see __init__): rAcc[n] = accumulator (row epi_tid, token column n)."""
        rows = cute.size(mOut, mode=[0])
        lane = epi_tid % 32
        q = lane % 4
        base = lane - q
        jg = bidx * (self.cta_m // 4) + (epi_tid // 32) * 8 + lane // 4
        for it in cutlass.range_constexpr(2):
            if n_idx * self.cta_n + Int32(4 * it) < rows:
                rSig = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, cute.make_layout(4), alignment=16)
                if cutlass.const_expr(self.sgf):
                    # SGF per 4 columns: in range the fast form equals the served one, so redoing only this half on
                    # an out-of-range d gives the served bits
                    nbad = Int32(0)
                    for si in cutlass.range_constexpr(4):
                        sd = cute_math.exp(rAcc[4 * it + si] * -1.0) + 1.0
                        rSig[si] = _rcp_nr(sd)
                        nbad = nbad + Int32(cutlass.select_(sd < SIG_FAST_LIM, Int32(0), Int32(1)))
                    if nbad != Int32(0):
                        for si in cutlass.range_constexpr(4):
                            rSig[si] = _sigmoid_f32(rAcc[4 * it + si])
                else:
                    for si in cutlass.range_constexpr(4):
                        rSig[si] = _sigmoid_f32(rAcc[4 * it + si])
                sig = [rSig[si] for si in range(4)]
                # round r: lane l reads lane base + (q + r) % 4 (its g), which sends its sig[(q_src - r) % 4] (= l's
                # token column)
                got = []
                for r in cutlass.range_constexpr(4):
                    si = (q + Int32(4 - r)) % 4
                    val = cutlass.select_(si == 0, sig[0], cutlass.select_(si == 1, sig[1], cutlass.select_(
                        si == 2, sig[2], sig[3])))
                    got.append(cute.arch.shuffle_sync(val, base + (q + Int32(r)) % 4))
                m_global = n_idx * self.cta_n + Int32(4 * it) + q
                if m_global < rows:
                    gated = cutlass.Float32(0.0)
                    for g in cutlass.range_constexpr(4):
                        rr = (Int32(g + 4) - q) % 4  # the round that carried g
                        sg = cutlass.select_(rr == 0, got[0], cutlass.select_(rr == 1, got[1], cutlass.select_(
                            rr == 2, got[2], got[3])))
                        gated = gated + sg * pf_vals[it * 4 + g]
                    mOut[m_global, jg] = (gated * self.epilogue_scale).to(c_dtype)

    @cute.experimental.jit
    def gsh_store_half(self, rSig, it: cutlass.Constexpr, pf_vals, mOut, n_idx, bidx, epi_tid,
                       c_dtype: cutlass.Constexpr):
        """UTAIL1 UT 128: gsh_gate's rounds, gate sum and store for half `it` (rSig = its 4 sigmoids)."""
        rows = cute.size(mOut, mode=[0])
        lane = epi_tid % 32
        q = lane % 4
        base = lane - q
        jg = bidx * (self.cta_m // 4) + (epi_tid // 32) * 8 + lane // 4
        sig = [rSig[si] for si in range(4)]
        got = []
        for r in cutlass.range_constexpr(4):
            si = (q + Int32(4 - r)) % 4
            val = cutlass.select_(si == 0, sig[0], cutlass.select_(si == 1, sig[1], cutlass.select_(
                si == 2, sig[2], sig[3])))
            got.append(cute.arch.shuffle_sync(val, base + (q + Int32(r)) % 4))
        m_global = n_idx * self.cta_n + Int32(4 * it) + q
        if m_global < rows:
            gated = cutlass.Float32(0.0)
            for g in cutlass.range_constexpr(4):
                rr = (Int32(g + 4) - q) % 4  # the round that carried g
                sg = cutlass.select_(rr == 0, got[0], cutlass.select_(rr == 1, got[1], cutlass.select_(
                    rr == 2, got[2], got[3])))
                gated = gated + sg * pf_vals[it * 4 + g]
            mOut[m_global, jg] = (gated * self.epilogue_scale).to(c_dtype)

    @cute.experimental.jit
    def gsh_gate_sp(self, rAcc, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype: cutlass.Constexpr):
        """UTAIL1 UT 128 (see __init__): fast-form store first; a warp with a d outside [1, 2^126) stores the served
        form again. Half 1 (tile rows > 4) and both redos sit behind one branch, so at rows <= 4 the common path ends
        in a predicated EXIT."""
        rows = cute.size(mOut, mode=[0])
        rSp0 = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, cute.make_layout(4), alignment=16)
        nbad0 = Int32(0)
        if n_idx * self.cta_n < rows:
            for si in cutlass.range_constexpr(4):
                sd0 = cute_math.exp(rAcc[si] * -1.0) + 1.0
                rSp0[si] = _rcp_nr(sd0)
                nbad0 = nbad0 + Int32(cutlass.select_(sd0 < SIG_FAST_LIM, Int32(0), Int32(1)))
            if cutlass.const_expr((self.ut & 64) != 0):  # test: every warp takes the redo path
                nbad0 = nbad0 + Int32(1)
            self.gsh_store_half(rSp0, 0, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype)
        bad0 = Int32(cutlass.select_(cute.arch.vote_any_sync(nbad0 != Int32(0)), Int32(1), Int32(0)))
        g1 = Int32(cutlass.select_(n_idx * self.cta_n + Int32(4) < rows, Int32(1), Int32(0)))
        if (bad0 | g1) != Int32(0):
            if bad0 != Int32(0):
                for si in cutlass.range_constexpr(4):
                    rSp0[si] = _sigmoid_f32(rAcc[si])
                self.gsh_store_half(rSp0, 0, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype)
            if g1 != Int32(0):
                rSp1 = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, cute.make_layout(4), alignment=16)
                nbad1 = Int32(0)
                for si in cutlass.range_constexpr(4):
                    sd1 = cute_math.exp(rAcc[4 + si] * -1.0) + 1.0
                    rSp1[si] = _rcp_nr(sd1)
                    nbad1 = nbad1 + Int32(cutlass.select_(sd1 < SIG_FAST_LIM, Int32(0), Int32(1)))
                if cutlass.const_expr((self.ut & 64) != 0):
                    nbad1 = nbad1 + Int32(1)
                self.gsh_store_half(rSp1, 1, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype)
                if cute.arch.vote_any_sync(nbad1 != Int32(0)):
                    for si in cutlass.range_constexpr(4):
                        rSp1[si] = _sigmoid_f32(rAcc[4 + si])
                    self.gsh_store_half(rSp1, 1, pf_vals, mOut, n_idx, bidx, epi_tid, c_dtype)

    @cute.experimental.jit
    def fold_reduce_store(
        self, rAcc, thr_t2r, epi_tile, fold_tile, fold_rstd, mailbox, bar_reduce, split_rank, epi_tid, gD_tile, n_idx,
        rows,
    ):
        """fold down: stage the split's TMEM partial in SMEM, scale it by its branch's rstd per row, reduce across
        the cluster in the stock peer order, and store bf16(silu(scale * sum)) (thread t: tile elements 4t..4t+3,
        M fastest). HCK2 rs 1: only the live rows (threads < 16 * fold_rows) go to rank 0; rs 2: reduce-scatter."""
        sTile_epi = cute.flat_divide(fold_tile, epi_tile)
        cute_ext.partition_and_copy(thr_t2r, rAcc, sTile_epi[None, None, 0, 0])
        cute.arch.barrier(barrier_id=_FOLD_BARRIER_ID, number_of_threads=self.epilog_threads)
        if cutlass.const_expr(self.stamp != 0):
            if epi_tid == 0:
                self._st(8)
        vpt = cutlass.const_expr((self.cta_m * self.cta_n) // self.epilog_threads)
        vals = []
        for i in cutlass.range_constexpr(vpt):
            e = epi_tid * vpt + i
            m = e % self.cta_m
            n = e // self.cta_m
            vals.append(fold_tile[m, n] * fold_rstd[n])
        values_per_peer = cutlass.const_expr(self.epilog_threads * vpt)
        # Live threads: tile rows n < fold_rows (16 threads per row of 64 values).
        live = cutlass.const_expr(min(self.epilog_threads, (self.cta_m // vpt) * self.fold_rows))
        if cutlass.const_expr(self.rs == 2):
            tpo = cutlass.const_expr(live // self.split_k)  # threads per owner rank
            owner = epi_tid // Int32(tpo)
            if epi_tid < live:
                if owner != split_rank:
                    _store_shared_remote_v4(
                        vals[0], vals[1], vals[2], vals[3],
                        mailbox.iterator + (split_rank * Int32(tpo) + epi_tid % Int32(tpo)) * Int32(4),
                        bar_reduce,
                        owner,
                    )
            if cutlass.const_expr(self.stamp != 0):
                if epi_tid == 0:
                    self._st(9)
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, (self.split_k - 1) * tpo * 16)
            if owner == split_rank:
                _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                if cutlass.const_expr(self.stamp != 0):
                    if epi_tid == split_rank * Int32(tpo):
                        self._st(10)
                slot = epi_tid % Int32(tpo)
                acc = []
                for vi in cutlass.range_constexpr(vpt):
                    acc.append(Float32(cutlass.select_(split_rank == 0, vals[vi], mailbox[slot * Int32(4) + vi])))
                for src in cutlass.range_constexpr(1, self.split_k):
                    for vi in cutlass.range_constexpr(vpt):
                        acc[vi] = acc[vi] + Float32(cutlass.select_(
                            split_rank == src, vals[vi], mailbox[(Int32(src * tpo) + slot) * Int32(4) + vi]))
                self._silu_store4(acc[0], acc[1], acc[2], acc[3], epi_tid, gD_tile, n_idx, rows)
                if cutlass.const_expr(self.stamp != 0):
                    if epi_tid == split_rank * Int32(tpo):
                        self._st(11)
        else:
            nsend = cutlass.const_expr(live if self.rs == 1 else self.epilog_threads)
            if cutlass.const_expr(self.ko & 2):
                if split_rank == OWNER_RANK:
                    if epi_tid < nsend:
                        self._silu_store4(vals[0], vals[1], vals[2], vals[3], epi_tid, gD_tile, n_idx, rows)
            else:
                if split_rank != OWNER_RANK:
                    if epi_tid < nsend:
                        for vi in cutlass.range_constexpr(0, vpt, 4):
                            _store_shared_remote_v4(
                                vals[vi], vals[vi + 1], vals[vi + 2], vals[vi + 3],
                                mailbox.iterator + (split_rank - Int32(1)) * values_per_peer + epi_tid * vpt + vi,
                                bar_reduce,
                                Int32(OWNER_RANK),
                            )
                    if cutlass.const_expr(self.stamp != 0):
                        if epi_tid == 0:
                            self._st(9)
                            self._st(11)
                else:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, (self.split_k - 1) * nsend * vpt * 4)
                    if epi_tid < nsend:
                        _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                        if cutlass.const_expr(self.stamp != 0):
                            if epi_tid == 0:
                                self._st(9)
                        for peer in cutlass.range_constexpr(self.split_k - 1):
                            for vi in cutlass.range_constexpr(vpt):
                                vals[vi] = vals[vi] + mailbox[peer * values_per_peer + epi_tid * vpt + vi]
                        if cutlass.const_expr(self.stamp != 0):
                            if epi_tid == 0:
                                self._st(10)
                        if cutlass.const_expr(vpt == 4):
                            self._silu_store4(vals[0], vals[1], vals[2], vals[3], epi_tid, gD_tile, n_idx, rows)
                        else:
                            for vi in cutlass.range_constexpr(vpt):
                                e = epi_tid * vpt + vi
                                m = e % self.cta_m
                                n = e // self.cta_m
                                scaled = vals[vi] * self.epilogue_scale
                                if n_idx * self.cta_n + n < rows:
                                    gD_tile[m, n] = (scaled * _sigmoid_f32(scaled)).to(gD_tile.element_type)
                        if cutlass.const_expr(self.stamp != 0):
                            if epi_tid == 0:
                                self._st(11)
        if cutlass.const_expr(self.stamp != 0):
            if epi_tid == 64:
                self._st(14)
            if epi_tid == 127:
                self._st(13)


    @cute.experimental.jit
    def fold_direct(self, dx_v, dx_r, mailbox, bar_reduce, split_rank, epi_tid, gD_tile, n_idx, rows):
        """HCX3 DX 1 (fold down, rs 1): lane l < 16 of epilogue warp w owns tile row m = 16 w + l and its fold_rows
        columns n (= token rows). Peers send rstd-scaled values with st.async to rank 0's mailbox slot
        ((rank - 1) * 64 + m) * fold_rows; rank 0 adds peers 1..15 in order onto its own scaled values (the served
        order, so bitwise), then stores bf16(silu(scale * sum)) for the live token rows."""
        nr = cutlass.const_expr(self.fold_rows)
        lane = epi_tid % Int32(32)
        m = (epi_tid // Int32(32)) * Int32(16) + lane
        vals = [dx_v[n] * dx_r[n] for n in range(nr)]
        per_peer = cutlass.const_expr(64 * nr)
        vw = cutlass.const_expr(min(nr, 4))
        if cutlass.const_expr(self.ko & 2):
            if split_rank == OWNER_RANK:
                if lane < Int32(16):
                    for c in cutlass.range_constexpr(0, nr, 4):
                        self._dx_silu_store(vals, c, m, gD_tile, n_idx, rows)
        else:
            if split_rank != OWNER_RANK:
                if lane < Int32(16):
                    for c in cutlass.range_constexpr(0, nr, vw):
                        _st_async_remote(vals[c:c + vw],
                                         mailbox.iterator + (split_rank - Int32(1)) * Int32(per_peer) + m * Int32(nr)
                                         + Int32(c), bar_reduce, Int32(OWNER_RANK))
                if cutlass.const_expr(self.stamp != 0):
                    if epi_tid == 0:
                        self._st(9)
                        self._st(11)
            else:
                if cutlass.const_expr((self.dx & 16) != 0 and nr >= 2):
                    # DX 16: lane l < 16 owns columns [0, hh) of row m16, lane l + 16 columns [hh, nr) of the same row.
                    hh = cutlass.const_expr(nr // 2)
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, (self.split_k - 1) * per_peer * 4)
                    up = lane >= Int32(16)
                    m16 = (epi_tid // Int32(32)) * Int32(16) + lane % Int32(16)
                    c0 = cutlass.select_(up, Int32(hh), Int32(0))
                    mine = []
                    for n in cutlass.range_constexpr(hh):
                        hi = cute.arch.shuffle_sync_bfly(vals[hh + n], offset=16)
                        mine.append(Float32(cutlass.select_(up, hi, vals[n])))
                    _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                    if cutlass.const_expr(self.stamp != 0):
                        if epi_tid == 0:
                            self._st(9)
                    for peer in cutlass.range_constexpr(self.split_k - 1):
                        for n in cutlass.range_constexpr(hh):
                            mine[n] = mine[n] + mailbox[peer * per_peer + m16 * Int32(nr) + c0 + Int32(n)]
                    if cutlass.const_expr(self.stamp != 0):
                        if epi_tid == 0:
                            self._st(10)
                    self._dx_silu_store_h(mine, c0, m16, gD_tile, n_idx, rows)
                    if cutlass.const_expr(self.stamp != 0):
                        if epi_tid == 0:
                            self._st(11)
                else:
                    if epi_tid == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, (self.split_k - 1) * per_peer * 4)
                    if lane < Int32(16):
                        _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
                        if cutlass.const_expr(self.stamp != 0):
                            if epi_tid == 0:
                                self._st(9)
                        for peer in cutlass.range_constexpr(self.split_k - 1):
                            for n in cutlass.range_constexpr(nr):
                                vals[n] = vals[n] + mailbox[peer * per_peer + m * Int32(nr) + n]
                        if cutlass.const_expr(self.stamp != 0):
                            if epi_tid == 0:
                                self._st(10)
                        for c in cutlass.range_constexpr(0, nr, 4):
                            self._dx_silu_store(vals, c, m, gD_tile, n_idx, rows)
                        if cutlass.const_expr(self.stamp != 0):
                            if epi_tid == 0:
                                self._st(11)
        if cutlass.const_expr(self.stamp != 0):
            if epi_tid == 64:
                self._st(14)
            if epi_tid == 127:
                self._st(13)

    @cute.experimental.jit
    def _dx_silu_store_h(self, vv, c0, m, gD_tile, n_idx, rows):
        """HCX3 DX 16: gD[m, c0 + i] = bf16(silu(scale * vv[i])) for i < len(vv) <= 4 within the live rows (c0 runtime),
        with _silu_store4's sigmoid (SGF interleave + served fallback); per-value results equal the served form."""
        hh = cutlass.const_expr(len(vv))
        a0 = vv[0]
        a1 = vv[1] if hh > 1 else Float32(0.0)
        a2 = vv[2] if hh > 2 else Float32(0.0)
        a3 = vv[3] if hh > 3 else Float32(0.0)
        x0 = a0 * self.epilogue_scale
        x1 = a1 * self.epilogue_scale
        x2 = a2 * self.epilogue_scale
        x3 = a3 * self.epilogue_scale
        if cutlass.const_expr(self.sgf):
            d0 = cute_math.exp(x0 * -1.0) + 1.0
            d1 = cute_math.exp(x1 * -1.0) + 1.0
            d2 = cute_math.exp(x2 * -1.0) + 1.0
            d3 = cute_math.exp(x3 * -1.0) + 1.0
            s0 = _rcp_nr(d0)
            s1 = _rcp_nr(d1)
            s2 = _rcp_nr(d2)
            s3 = _rcp_nr(d3)
            nbad = (Int32(cutlass.select_(d0 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d1 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d2 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d3 < SIG_FAST_LIM, Int32(0), Int32(1))))
            if nbad != Int32(0):
                s0 = _sigmoid_f32(x0)
                s1 = _sigmoid_f32(x1)
                s2 = _sigmoid_f32(x2)
                s3 = _sigmoid_f32(x3)
        else:
            s0 = _sigmoid_f32(x0)
            s1 = _sigmoid_f32(x1)
            s2 = _sigmoid_f32(x2)
            s3 = _sigmoid_f32(x3)
        xs = (x0, x1, x2, x3)
        ss = (s0, s1, s2, s3)
        for vi in cutlass.range_constexpr(4):
            if cutlass.const_expr(vi < hh):
                if n_idx * self.cta_n + c0 + Int32(vi) < rows:
                    gD_tile[m, c0 + Int32(vi)] = (xs[vi] * ss[vi]).to(gD_tile.element_type)

    @cute.experimental.jit
    def _dx_silu_store(self, vals, c, m, gD_tile, n_idx, rows):
        """HCX3 DX 1: gD[m, c + i] = bf16(silu(scale * vals[c + i])) for i < 4 within fold_rows and the live rows,
        with _silu_store4's sigmoid (SGF interleave + served fallback); per-value results equal the served form."""
        nr = cutlass.const_expr(self.fold_rows)
        a0 = vals[c]
        a1 = vals[c + 1] if c + 1 < nr else Float32(0.0)
        a2 = vals[c + 2] if c + 2 < nr else Float32(0.0)
        a3 = vals[c + 3] if c + 3 < nr else Float32(0.0)
        x0 = a0 * self.epilogue_scale
        x1 = a1 * self.epilogue_scale
        x2 = a2 * self.epilogue_scale
        x3 = a3 * self.epilogue_scale
        if cutlass.const_expr(self.sgf):
            d0 = cute_math.exp(x0 * -1.0) + 1.0
            d1 = cute_math.exp(x1 * -1.0) + 1.0
            d2 = cute_math.exp(x2 * -1.0) + 1.0
            d3 = cute_math.exp(x3 * -1.0) + 1.0
            s0 = _rcp_nr(d0)
            s1 = _rcp_nr(d1)
            s2 = _rcp_nr(d2)
            s3 = _rcp_nr(d3)
            nbad = (Int32(cutlass.select_(d0 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d1 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d2 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d3 < SIG_FAST_LIM, Int32(0), Int32(1))))
            if nbad != Int32(0):
                s0 = _sigmoid_f32(x0)
                s1 = _sigmoid_f32(x1)
                s2 = _sigmoid_f32(x2)
                s3 = _sigmoid_f32(x3)
        else:
            s0 = _sigmoid_f32(x0)
            s1 = _sigmoid_f32(x1)
            s2 = _sigmoid_f32(x2)
            s3 = _sigmoid_f32(x3)
        xs = (x0, x1, x2, x3)
        ss = (s0, s1, s2, s3)
        for vi in cutlass.range_constexpr(4):
            if cutlass.const_expr(c + vi < nr):
                if n_idx * self.cta_n + (c + vi) < rows:
                    gD_tile[m, c + vi] = (xs[vi] * ss[vi]).to(gD_tile.element_type)

    @cute.experimental.jit
    def _silu_store4(self, a0, a1, a2, a3, epi_tid, gD_tile, n_idx, rows):
        """Thread tile elements 4t..4t+3 (M fastest): gD = bf16(silu(scale * a)) for the live rows. SGF: the 4
        sigmoids interleave (branch-free reciprocal); a d outside [1, 2^126) redoes all 4 in the served form."""
        x0 = a0 * self.epilogue_scale
        x1 = a1 * self.epilogue_scale
        x2 = a2 * self.epilogue_scale
        x3 = a3 * self.epilogue_scale
        if cutlass.const_expr(self.sgf):
            d0 = cute_math.exp(x0 * -1.0) + 1.0
            d1 = cute_math.exp(x1 * -1.0) + 1.0
            d2 = cute_math.exp(x2 * -1.0) + 1.0
            d3 = cute_math.exp(x3 * -1.0) + 1.0
            s0 = _rcp_nr(d0)
            s1 = _rcp_nr(d1)
            s2 = _rcp_nr(d2)
            s3 = _rcp_nr(d3)
            nbad = (Int32(cutlass.select_(d0 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d1 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d2 < SIG_FAST_LIM, Int32(0), Int32(1)))
                    + Int32(cutlass.select_(d3 < SIG_FAST_LIM, Int32(0), Int32(1))))
            if nbad != Int32(0):
                s0 = _sigmoid_f32(x0)
                s1 = _sigmoid_f32(x1)
                s2 = _sigmoid_f32(x2)
                s3 = _sigmoid_f32(x3)
        else:
            s0 = _sigmoid_f32(x0)
            s1 = _sigmoid_f32(x1)
            s2 = _sigmoid_f32(x2)
            s3 = _sigmoid_f32(x3)
        xs = (x0, x1, x2, x3)
        ss = (s0, s1, s2, s3)
        for vi in cutlass.range_constexpr(4):
            e = epi_tid * 4 + vi
            m = e % self.cta_m
            n = e // self.cta_m
            if n_idx * self.cta_n + n < rows:
                gD_tile[m, n] = (xs[vi] * ss[vi]).to(gD_tile.element_type)


import torch as _torch

_UT_LOGGED = set()  # UTAIL1 UT: (ut, rows) pairs whose ENGAGED line is logged


_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        c,
        c,
        c,
        c,
        c,
        c,
        c,
        stream,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    stream: _cuda.CUstream,
):
    c_swapped = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c_swapped,
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        c_swapped,
        c_swapped,
        c_swapped,
        c_swapped,
        c_swapped,
        c_swapped,
        c_swapped,
        stream,
    )


@cute.experimental.jit
def _bmm_gate(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    x: cute.Tensor,
    out: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        x,
        out,
        c,
        c,
        c,
        c,
        c,
        stream,
    )


@cute.experimental.jit
def _bmm_fold_down(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    ss: cute.Tensor,
    rstd: cute.Tensor,
    inj: cute.Tensor,
    part: cute.Tensor,
    yw: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        c,
        c,
        ss,
        rstd,
        inj,
        part,
        yw,
        stream,
    )


@cute.experimental.jit
def _bmm_fold_up(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    x: cute.Tensor,
    out: cute.Tensor,
    rstd: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        x,
        out,
        c,
        rstd,
        c,
        c,
        c,
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(tensor, assumed_align=assumed_align).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _detect_leading_dim(tensor: _torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: _torch.dtype, leading_dim: int
) -> _torch.Tensor:
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [
        leading_dim
    ]
    return _torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device="cuda"
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
    epilogue_mode: str = "none",
    fold: str = "none",
    fold_npp: int = 10,
):
    m, n, k, batch = 64, 8, _CTA_K, 1
    tensors = tuple(
        _from_dlpack_dynamic(
            _make_layout_tensor(shape, dtype, leading_dim), leading_dim
        )
        for shape, leading_dim in zip(
            ((batch, n, k), (batch, k, m), (batch, n, m)),
            (a_leading, b_leading, c_leading),
            strict=True,
        )
    )
    if fold == "down":
        f32 = _torch.float32
        return (
            *tensors,
            _from_dlpack_dynamic(_torch.empty((n, 4 * fold_npp), dtype=f32, device="cuda"), 1, 16),
            _from_dlpack_dynamic(_torch.empty((n, 4), dtype=f32, device="cuda"), 1, 16),
            _from_dlpack_dynamic(_torch.empty((4, k * 16), dtype=dtype, device="cuda"), 1),
            _from_dlpack_dynamic(_torch.empty((n, 4 * 16), dtype=f32, device="cuda"), 1, 16),  # part (any slots)
            _from_dlpack_dynamic(_torch.empty((n, k * 16), dtype=dtype, device="cuda"), 1),
        )
    if epilogue_mode == "gate":
        out = (
            *tensors,
            _from_dlpack_dynamic(_torch.empty((n, m), dtype=dtype, device="cuda"), 1),
            _from_dlpack_dynamic(_torch.empty((n, m), dtype=dtype, device="cuda"), 1),
        )
        if fold == "up":
            out = out + (_from_dlpack_dynamic(_torch.empty((n, 4), dtype=_torch.float32, device="cuda"), 1, 16),)
        return out
    if not has_bias:
        return (*tensors, None)
    return (
        *tensors,
        _from_dlpack_dynamic(
            _torch.empty((n,), dtype=dtype, device="cuda").as_strided(
                size=(batch, n, m), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
    )


def _to_cute_swap(a, b, out, bias):
    a_swap = b.unsqueeze(0).transpose(-2, -1)
    b_swap = a.unsqueeze(0).transpose(-2, -1)
    c_swap = out.unsqueeze(0).transpose(-2, -1)
    leading_dims = tuple(
        _detect_leading_dim(tensor) for tensor in (a_swap, b_swap, c_swap)
    )
    cute_tensors = tuple(
        _from_dlpack_dynamic(tensor, leading_dim)
        for tensor, leading_dim in zip(
            (a_swap, b_swap, c_swap), leading_dims, strict=True
        )
    )
    if bias is None:
        return (*cute_tensors, None, leading_dims)
    return (
        *cute_tensors,
        _from_dlpack_dynamic(
            bias.as_strided(
                size=(1, c_swap.shape[1], c_swap.shape[2]), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
        leading_dims,
    )


# Tactic hashes all compile-time tile, split, and stage fields.
_SPLITK_COMPILE_CACHE: dict = {}


def _get_compiled_splitk_kernel(
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    epilogue_mode: str = "none",
    epilogue_scale: float = 1.0,
    epilogue_group: int = 1,
    fold: str = "none",
    fold_npp: int = 10,
    fold_eps: float = 1e-6,
    fold_slots: int = 16,
    fold_rows: int = 8,
    log_rows: int = 0,
    bld_ok: bool = False,
    fold_kreal: int = 0,
):
    # Served options, all bitwise: whole-SM smem launch (real_smem off), gate-epilogue operand prefetch (upf),
    # down' live-row gather (rs 1) and the interleaved exact sigmoid (sgf); no rig knockouts (ko), plain-load B
    # stages (bld) or partial-tile K padding (padk).
    real_smem = False
    upf = True
    rs = 1 if fold == "down" else 0
    sgf = 1 if (fold == "down" or epilogue_mode == "gate") else 0
    stamp = STAMP_BASE if fold in ("down", "up") else 0
    ko = bld = padk = 0
    # up' weights to TMEM before the grid wait, A-from-TMEM MMAs (fold up M128 N8 only).
    ts = int(fold == "up" and tactic.mma_m == 128 and tactic.mma_n == 8
             and tactic.split_k == 1 and tactic.ab_stages >= 3)
    # up' gate by warp shuffles (fold up gate M128 N8 group 4 with upf).
    gsh = int(fold == "up" and epilogue_mode == "gate" and epilogue_group == 4 and tactic.mma_m == 128
              and tactic.mma_n == 8 and upf)
    # fold down 64 x 8 split_k 16 with rs 1: the served dx form (bits 1, 8 and 16; bit 1 = direct send).
    dx = 25 if (
        fold == "down" and tactic.mma_m == 64 and tactic.mma_n == 8 and tactic.split_k == 16 and rs == 1
        and not ts) else 0
    # up' GSH gate tail (SGLANG_HCX5_UT, Rubin TEP default 132; bits 4 x4 TMEM load, 128 speculative store; 0 = served)
    ut = 0
    if gsh:
        from sglang.srt.environ import envs

        ut = envs.SGLANG_HCX5_UT.get()
        if ut & ~132:
            raise ValueError(f"SGLANG_HCX5_UT={ut}: bits 4 and 128 only")
        if log_rows and (ut, log_rows) not in _UT_LOGGED:
            _UT_LOGGED.add((ut, log_rows))
            logging.getLogger(__name__).info(
                "SGLANG_HCX5_UT ENGAGED rank=%d ut=%d rows=%d sgf=%d", _torch.distributed.get_rank()
                if _torch.distributed.is_initialized() else 0, ut, log_rows, sgf)
    key = (
        ut,
        dx,
        gsh,
        ko,
        bld,
        padk,
        ts,
        real_smem,
        upf,
        rs,
        sgf,
        stamp,
        dtype,
        tactic,
        use_pdl,
        has_bias,
        epilogue_mode,
        epilogue_scale,
        epilogue_group,
        fold,
        fold_npp,
        fold_eps,
        fold_slots,
        fold_rows,
        *leading_dims,
    )
    cached = _SPLITK_COMPILE_CACHE.get(key)
    if cached is not None:
        return cached

    if dtype not in _SUPPORTED_TORCH_DTYPES:
        raise ValueError(
            f"split-K dense GEMM supports {_SUPPORTED_TORCH_DTYPES}; got {dtype}"
        )

    kernel = SplitKDenseGemmKernel(
        tactic=tactic,
        use_pdl=use_pdl,
        has_bias=has_bias,
        epilogue_mode=epilogue_mode,
        epilogue_scale=epilogue_scale,
        epilogue_group=epilogue_group,
        fold=fold,
        fold_npp=fold_npp,
        fold_eps=fold_eps,
        fold_slots=fold_slots,
        fold_rows=fold_rows,
        upf=upf,
        rs=rs,
        sgf=sgf,
        stamp=stamp,
        ko=ko,
        bld=bld,
        padk=padk,
        ts=ts,
        gsh=gsh,
        dx=dx,
        ut=ut,
    )
    if real_smem:
        need = _smem_bytes(tactic, tactic.ab_stages)
        if epilogue_mode == "gate":
            need = _align_up(need, _GATE_TILE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _FP32_BYTES
        if fold == "down":
            need = _align_up(need, _GATE_TILE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _FP32_BYTES + 64
        kernel.launch_smem = int(need) + 1024
    compile_tensors = _make_compile_repr_tensors(
        dtype, has_bias, *leading_dims, epilogue_mode=epilogue_mode, fold=fold, fold_npp=fold_npp
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
    if fold == "down":
        compiled = cute_ext.compile(_bmm_fold_down, kernel, *compile_tensors, stream)
    elif fold == "up":
        compiled = cute_ext.compile(_bmm_fold_up, kernel, *compile_tensors, stream)
    elif epilogue_mode == "gate":
        compiled = cute_ext.compile(_bmm_gate, kernel, *compile_tensors, stream)
    elif has_bias:
        compiled = cute_ext.compile(_bmm_bias, kernel, *compile_tensors, stream)
    else:
        compiled = cute_ext.compile(_bmm_no_bias, kernel, *compile_tensors[:3], stream)
    _SPLITK_COMPILE_CACHE[key] = compiled
    return compiled


def _validate_runtime_tensors(a, b, bias, out) -> tuple[int, int, int]:
    tensors = (a, b, out) + ((bias,) if bias is not None else ())
    if any(not isinstance(tensor, _torch.Tensor) for tensor in tensors):
        raise ValueError("a, b, out, and bias must be torch tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("split-K dense GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if a.dtype not in _SUPPORTED_TORCH_DTYPES or any(
        tensor.dtype != a.dtype for tensor in tensors
    ):
        raise ValueError("a, b, out, and bias must share BF16 or FP16 dtype")

    def _is_dense_2d(tensor: _torch.Tensor) -> bool:
        rows, cols = tensor.shape
        return (tensor.stride(1) == 1 and tensor.stride(0) >= cols) or (
            tensor.stride(0) == 1 and tensor.stride(1) >= rows
        )

    if any(not _is_dense_2d(tensor) for tensor in (a, b, out)):
        raise ValueError(
            "a, b, and out must be row-major or column-major matrices "
            "(padded leading strides allowed)"
        )
    if any(tensor.data_ptr() % 32 for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be 32-byte aligned")

    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(
            f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}"
        )
    n = b.shape[1]
    if out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()
    ):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )

    return m, n, k


def run_splitk_dense(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
):
    """Run ``A[M,K] @ B[K,N]`` with the ``mm_bf16`` layouts."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, bias, out))
    has_bias = bias is not None
    cute_tensors = _to_cute_swap(a, b, out, bias)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=has_bias,
        leading_dims=cute_tensors[4],
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    if has_bias:
        compiled(*cute_tensors[:4], stream)
    else:
        compiled(*cute_tensors[:3], stream)
    return out


def run_splitk_dense_silu(
    a,
    b,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    scale: float,
    *,
    max_m: int = _MAX_M,
):
    """Run ``bf16(silu(scale * (A[M,K] @ B[K,N])))``."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, out), max_m=max_m)
    cute_tensors = _to_cute_swap(a, b, out, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="silu",
        epilogue_scale=scale,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], stream)
    return out


def run_splitk_dense_gate(
    a,
    b,
    x,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    scale: float,
    group: int,
):
    """Fused ``logits = A @ B`` (B pre-permuted so ``n = j*group + g``) with
    ``out[m, j] = bf16(scale * sum_g sigmoid(logits[m, j*group+g]) *
    fp32(x[m, g*hs+j]))``; the logits matrix is never materialized and ``x``
    doubles as its shape anchor."""
    m, n, k = _validate_runtime_tensors(a, b, None, x)
    validate_tactic(tactic, m, n, k)
    if n % group:
        raise ValueError(f"N={n} must be divisible by group={group}")
    if n % tactic.mma_m:
        raise ValueError(
            f"gate epilogue requires N={n} divisible by mma_m={tactic.mma_m}"
        )
    hs = n // group
    if (
        out.ndim != 2
        or out.shape != (m, hs)
        or out.dtype != a.dtype
        or out.device != a.device
        or out.stride(1) != 1
        or out.stride(0) < hs
        or out.data_ptr() % 32
        or x.stride(1) != 1
    ):
        raise ValueError(
            f"gate out must be a 32-byte-aligned row-major {(m, hs)} tensor "
            f"matching a, and x must be row-major"
        )
    cute_tensors = _to_cute_swap(a, b, x, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="gate",
        epilogue_scale=scale,
        epilogue_group=group,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(
        *cute_tensors[:3],
        _from_dlpack_dynamic(x, 1),
        _from_dlpack_dynamic(out, 1),
        stream,
    )
    return out


def run_splitk_dense_silu_mask(
    a,
    b,
    mask,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    scale: float,
    *,
    max_m: int = _MAX_M,
):
    """``out = scale * (A @ B)`` with ``bf16(silu(.))`` on the columns where ``mask`` (bf16 [N], 1/0) is 1."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, mask, out), max_m=max_m)
    cute_tensors = _to_cute_swap(a, b, out, mask)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=True,
        leading_dims=cute_tensors[4],
        epilogue_mode="silu_mask",
        epilogue_scale=scale,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:4], stream)
    return out


def run_splitk_dense_silu_fold(a, b, out, pdl: bool, tactic: SplitKTactic, scale: float, ss, rstd, inject, part,
                               *, npp: int, eps: float, slots: int = 16, max_m: int = _MAX_M):
    """LLHC2 fold down: ``out = bf16(silu(scale * sum_s rstd[:, b(s)] * (A @ B)_s))`` with A = y_w [M, 4 * 2560],
    ss [M, npp * 4] fp32 sum-of-squares partials, rstd [M, 4] fp32 (written), inject [4, 4 * 2560] bf16 and part
    [M, split_k * 4] fp32 (written: the next read's gate partials)."""
    validate_tactic(tactic, *_validate_runtime_tensors(a, b, None, out), max_m=max_m)
    m, k = a.shape
    if k != _FOLD_HC * _FOLD_HIDDEN or tactic.split_k % _FOLD_HC or (k // tactic.split_k) // 8 > 96:
        raise ValueError("fold down needs K = 4 * 2560 and split_k divisible by 4")
    assert ss.shape == (m, 4 * npp) and rstd.shape == (m, 4) and part.shape == (m, 4 * slots)
    assert inject.shape == (4, k) and a.is_contiguous() and inject.is_contiguous() and part.is_contiguous()
    cute_tensors = _to_cute_swap(a, b, out, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="silu",
        epilogue_scale=scale,
        fold="down",
        fold_npp=npp,
        fold_eps=eps,
        fold_slots=slots,
        fold_rows=next(r for r in (1, 2, 4, 8) if r >= min(m, 8)),
        log_rows=m,
        bld_ok=a.stride(0) == k and m <= 8 and k == tactic.split_k * 5 * _CTA_K,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], _from_dlpack_dynamic(ss, 1, 16), _from_dlpack_dynamic(rstd, 1, 16),
             _from_dlpack_dynamic(inject, 1), _from_dlpack_dynamic(part, 1, 16), _from_dlpack_dynamic(a, 1), stream)
    return out


def run_splitk_dense_gate_fold(a, b, x, out, pdl: bool, tactic: SplitKTactic, scale: float, group: int, rstd,
                               k_real: int = 0):
    """LLHC2 fold up: run_splitk_dense_gate with ``xv = fp32(x[m, g * hs + j]) * rstd[m, g]`` (x = y_w). k_real > 0:
    columns k_real.. of a and b are zero (HCX1 PADK may skip their MMAs)."""
    m, n, k = _validate_runtime_tensors(a, b, None, x)
    validate_tactic(tactic, m, n, k)
    hs = n // group
    assert out.shape == (m, hs) and out.stride(1) == 1 and x.stride(1) == 1 and rstd.shape == (m, group)
    cute_tensors = _to_cute_swap(a, b, x, None)
    compiled = _get_compiled_splitk_kernel(
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=False,
        leading_dims=cute_tensors[4],
        epilogue_mode="gate",
        epilogue_scale=scale,
        epilogue_group=group,
        fold="up",
        log_rows=m,
        bld_ok=a.stride(0) == k and m <= 8 and k == 3 * _CTA_K,
        fold_kreal=k_real if k - _CTA_K < k_real < k else 0,
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], _from_dlpack_dynamic(x, 1), _from_dlpack_dynamic(out, 1),
             _from_dlpack_dynamic(rstd, 1, 16), stream)
    return out
