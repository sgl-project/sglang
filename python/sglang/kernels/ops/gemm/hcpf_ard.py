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

LLHC2 copy (base: LLGF1 overlay f8k1-393f8222 = V6f + SGLANG_Q38_HC_REAL_SMEM) with the HC producer-epilogue fold
("form c"), off unless ``fold`` is set:
  fold="down" (silu, split-K by branch): the activation is y_w = bf16(c * (1 + w)); the epilogue warps read the
    producer's per-(row, branch) sum-of-squares partials ss [rows, npp, 4], form rstd = rsqrt(sum / 2560 + eps), and
    scale each split's fp32 partial by its branch's rstd before the DSMEM reduce. Warp 3 of the bidx-0 CTAs writes
    the next read's gate partials part [rows, split_k, 4] = rstd * dot(y_w slice, inject slice) and (one CTA per
    branch) rstd [rows, 4].
  fold="up" (gate): x = y_w and xv = fp32(y_w) * rstd[m, g].

HCK2 options (off by default; read per call, compile-cache key; all bitwise):
  SGLANG_Q38_HC_RS=1 (fold down): rank-0 DSMEM gather of the live rows only (rows bucket fold_rows).
  SGLANG_Q38_HC_RS=2 (fold down): reduce-scatter; live thread t sends its 4 values to rank t // (16 * rows / split_k),
    each rank sums its slice over source ranks 0..split_k-1 in order (the served order), applies silu, stores it.
  SGLANG_Q38_HC_SGF=1 (fold down silu, gate sigmoid): sigmoid = rcp(exp(-v) + 1) with rcp.rn's fast path
    written out branch-free (rcp.approx + one FMA Newton step), so the per-thread sigmoids interleave instead of
    running one branchy rcp.rn / div.rn at a time; any d = exp(-v) + 1 outside [1, 2^126) sends the thread through
    the served expression. Exhaustively equal to rcp.rn on [1, 2^126) (hck2/bench/sgx.py).
  STAMP_BASE (module global, rig only): device address of a globaltimer/clock64 stamp buffer.

HCK2 ARD (run_splitk_dense_silu_ard, fold="ard"): down' that does the attention TP sum + HC write-back itself after
the AR1 SR publish, replacing the _TpSumFold launch; bitwise the _TpSumFold -> down' chain (section at the end).
HCK3 ARD v2 (ver=2, the default; SplitKArd2Kernel): every warp of the CTA produces, one vector per thread at rows
1..8 (producers sized by the exact rows; gate warp / leaves / epilogue keep the 1/2/4/8 bucket); see "HCK3 ARD v2".
"""

from __future__ import annotations

import dataclasses
import os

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

from sglang.kernels.ops.trtllm_cute import tep_allreduce as TA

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
def _rsqrt_f32(v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_fasm(T.f32(), [v.ir_value(loc=loc, ip=ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


#: HCK2 rig stamps: [cta][point] of (globaltimer, clock64) u64 pairs; up' stamps start STAMP_UP_OFF bytes later.
STAMP_BASE = 0
STAMP_PTS = 16
STAMP_CTAS = 1280
STAMP_UP_OFF = STAMP_CTAS * STAMP_PTS * 16

#: HCK4 in-server ring (SGLANG_HCK4_STAMP, set by q38_hcpf before the first ARD compile; v2 only): ring[seq % HK_N]
#: [cta][pt] of (globaltimer, clock64) u64 pairs, cta = bx + 5 * by (80 CTAs); seq = int32 at HK_CTR read by every thread
#: at CTA start, bumped by CTA (0, 0) after its stores. Points: 0 wait return, 1 last warp's poll return (max clock64
#: over the CTA's warps), 2 B-ready, 3 MMA committed, 4 leaves landed, 5 rstd, 6 MMA done seen, 7 TMEM loaded,
#: 8 staged, 9 sent (peer) / received (owner), 10 owner sum, 11 stores (owner) or = 9, 12 gate warp end, 13/14 epilogue
#: thread 127 / 64 end, 15 CTA start.
HK_RING = 0
HK_CTR = 0
HK_N = 4096
HK_PTS = 16
HK_CTAS = 80


@dsl_user_op
def _stamp_at(addr: Int64, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip)],
          "{\n.reg .u64 hk2t;\n.reg .u64 hk2c;\nmov.u64 hk2t, %globaltimer;\nmov.u64 hk2c, %clock64;\n"
          "st.global.v2.u64 [$0], {hk2t, hk2c};\n}\n", "l", loc, ip)


@dsl_user_op
def _hk_ld_b32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(_fasm(T.i32(), [addr.ir_value(loc=loc, ip=ip)], "ld.relaxed.gpu.global.b32 $0, [$1];", "=r,l", loc, ip))


@dsl_user_op
def _hk_red_add(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)], "red.relaxed.gpu.global.add.u32 [$0], $1;",
          "l,r", loc, ip)


@dsl_user_op
def _hk_now(*, loc=None, ip=None):
    """(globaltimer, clock64) now, as values."""
    res = _fasm(llvm.StructType.get_literal([T.i64(), T.i64()]), [],
                "mov.u64 $0, %globaltimer;\nmov.u64 $1, %clock64;", "=l,=l", loc, ip)
    return (Int64(llvm.extractvalue(T.i64(), res, [0], loc=loc, ip=ip)),
            Int64(llvm.extractvalue(T.i64(), res, [1], loc=loc, ip=ip)))


@dsl_user_op
def _hk_put(addr: Int64, t: Int64, c: Int64, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip), t.ir_value(loc=loc, ip=ip), c.ir_value(loc=loc, ip=ip)],
          "st.global.v2.u64 [$0], {$1, $2};", "l,l,l", loc, ip)


@dsl_user_op
def _hk_warp_stamp(saddr: Int32, *, loc=None, ip=None) -> None:
    """After the warp's poll: warp-sync, then lane 0 puts (globaltimer, clock64) at smem saddr."""
    _fasm(None, [saddr.ir_value(loc=loc, ip=ip)],
          "{\n.reg .pred p;\n.reg .u32 l;\n.reg .u64 t, c;\nbar.warp.sync -1;\nmov.u32 l, %laneid;\n"
          "mov.u64 t, %globaltimer;\nmov.u64 c, %clock64;\nsetp.eq.u32 p, l, 0;\n@p st.shared.v2.u64 [$0], {t, c};\n}\n",
          "r", loc, ip)


_HK_ADDR = ("{\n.reg .u32 hx, hy, hs;\n.reg .u64 ha;\nmov.u32 hx, %ctaid.x;\nmov.u32 hy, %ctaid.y;\n"
            "mad.lo.u32 hx, hy, @CY@, hx;\nand.b32 hs, $1, @NM@;\nmad.lo.u32 hs, hs, @NC@, hx;\n"
            "mul.wide.u32 ha, hs, @RB@;\nadd.u64 ha, ha, $0;\n")


def _hk_addr_text(cy):
    return (_HK_ADDR.replace("@CY@", str(cy)).replace("@NM@", str(HK_N - 1)).replace("@NC@", str(HK_CTAS))
            .replace("@RB@", str(HK_PTS * 16)))


@dsl_user_op
def _hk_st(base_p: Int64, seq: Int32, cy: int, *, loc=None, ip=None) -> None:
    """Ring stamp now: address = base_p + ((seq % HK_N) * HK_CTAS + ctaid.x + cy * ctaid.y) * HK_PTS * 16."""
    _fasm(None, [base_p.ir_value(loc=loc, ip=ip), seq.ir_value(loc=loc, ip=ip)],
          _hk_addr_text(cy) + ".reg .u64 ht, hc;\nmov.u64 ht, %globaltimer;\nmov.u64 hc, %clock64;\n"
          "st.global.v2.u64 [ha], {ht, hc};\n}\n", "l,r", loc, ip)


@dsl_user_op
def _hk_st_tc(base_p: Int64, seq: Int32, cy: int, t: Int64, c: Int64, *, loc=None, ip=None) -> None:
    """Ring stamp of a (globaltimer, clock64) pair taken earlier."""
    _fasm(None, [base_p.ir_value(loc=loc, ip=ip), seq.ir_value(loc=loc, ip=ip), t.ir_value(loc=loc, ip=ip),
                 c.ir_value(loc=loc, ip=ip)],
          _hk_addr_text(cy) + "st.global.v2.u64 [ha], {$2, $3};\n}\n", "l,r,l,l", loc, ip)


@dsl_user_op
def _hk_maxw(saddr: Int32, nw: int, base_p: Int64, seq: Int32, cy: int, *, loc=None, ip=None) -> None:
    """Ring stamp of the (t, c) warp slot with the largest clock64 among nw smem slots at saddr."""
    body = "".join(f"ld.shared.v2.u64 {{wt, wc}}, [$2+{16 * w}];\nsetp.gt.s64 wp, wc, mc;\n@wp mov.u64 mc, wc;\n"
                   f"@wp mov.u64 mt, wt;\n" for w in range(nw))
    _fasm(None, [base_p.ir_value(loc=loc, ip=ip), seq.ir_value(loc=loc, ip=ip), saddr.ir_value(loc=loc, ip=ip)],
          _hk_addr_text(cy) + ".reg .pred wp;\n.reg .u64 wt, wc, mt, mc;\nmov.u64 mt, 0;\nmov.u64 mc, 0;\n" + body
          + "st.global.v2.u64 [ha], {mt, mc};\n}\n", "l,r,r", loc, ip)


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


#: Epilogue modes; "none" preserves the vendored store path byte-for-byte.
_EPILOGUE_MODES = ("none", "silu", "silu_mask", "gate")

#: Named barrier for the gate epilogue's SMEM staging round-trip.
_GATE_BARRIER_ID = 7

#: Alignment of the gate epilogue SMEM tile.
_GATE_TILE_ALIGN_BYTES = 16


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    # LLGF1 SGLANG_Q38_HC_REAL_SMEM: _get_compiled_splitk_kernel may lower it; the default is the whole SM (stock).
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
    ) -> None:
        self.upf = upf
        self.rs = rs
        self.sgf = sgf
        self.stamp = (stamp + (0 if fold == "down" else STAMP_UP_OFF)) if stamp else 0
        if rs and (fold not in ("down", "ard") or tactic.mma_m != 64 or tactic.mma_n != 8):
            raise ValueError("HCK2 rs needs fold=down with mma_m 64, mma_n 8")
        self.fold = fold
        self.fold_slots = fold_slots
        self.fold_rows = fold_rows
        if fold in ("down", "ard") and (fold_slots not in (8, 16) or fold_rows not in (1, 2, 4, 8)):
            raise ValueError("fold=down: slots 8 or 16, rows bucket 1/2/4/8")
        self.fold_npp = fold_npp
        self.fold_eps = fold_eps
        if fold in ("down", "ard") and (epilogue_mode != "silu" or tactic.split_k % _FOLD_HC
                                        or tactic.mma_n * _FOLD_HC != 32):
            raise ValueError("fold=down needs the silu epilogue, split_k divisible by 4 and mma_n 8")
        if fold == "up" and epilogue_mode != "gate":
            raise ValueError("fold=up needs the gate epilogue")
        self.acc_dtype = cutlass.Float32
        self.acc_k = 1  # TMEM accumulators the K loop rotates over (HCK5 ACC sets it on ARD v2)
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
                bar_full,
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
            if cutlass.const_expr(self.fold == "down"):
                if bidx == 0:
                    self.fold_gate_warp(mSS, mRstd, mInj, mPart, mYw, split_rank, n_idx,
                                        cute.size(mA, mode=[1]) // self.split_k)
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
        for j in cutlass.range_constexpr(self.fold_rows):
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
                    mRstd[row_l, branch] = rstd
        live = cutlass.const_expr(self.fold_rows * _FOLD_HC)
        d = [Float32(0.0)] * live
        for j in cutlass.range_constexpr(self.fold_rows):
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
        if cutlass.const_expr(not is_a and self.use_pdl):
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
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            if cutlass.const_expr(self.stamp != 0):
                if cute.arch.lane_idx() == 0:
                    self._st(3)
                    if k_tile == 0:
                        self._st(15)
            _tcgen05_fence(before=False)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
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
            cute.arch.griddepcontrol_wait()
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

        # HCK1 SGLANG_Q38_HC_UPF: the gate epilogue's mX (and fold rstd) loads issue right after the grid wait,
        # overlapping the activation TMA and the MMA, instead of after the MMA + TMEM load + smem staging (same bits).
        pf_vals = []
        if cutlass.const_expr(self.upf and self.epilogue_mode == "gate"):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            pf_rows = cute.size(mOut, mode=[0])
            pf_hs = cute.size(mOut, mode=[1])
            pf_jpt = self.cta_m // self.epilogue_group
            for pf_it in cutlass.range_constexpr((pf_jpt * self.cta_n) // self.epilog_threads):
                pf_elem = pf_it * self.epilog_threads + epi_tid
                pf_m = n_idx * self.cta_n + pf_elem // pf_jpt
                pf_mc = cutlass.select_(pf_m < pf_rows, pf_m, pf_rows - 1)
                pf_j = bidx * pf_jpt + pf_elem % pf_jpt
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
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        acc_more = []
        for acc_s in cutlass.range_constexpr(1, self.acc_k):
            r_s = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
            cute_ext.partition_and_copy(
                thr_t2r,
                cute.make_tensor(cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
                                 acc_layout)[((None, None), 0, 0, acc_s)],
                r_s)
            acc_more.append(r_s)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        for r_s in acc_more:  # HCK5 ACC (Q2): accumulator 0 + 1 + ... in this fixed order
            rAcc.store(rAcc.load() + r_s.load())
        if cutlass.const_expr(self.stamp != 0):
            if epi_tid == 0:
                self._st(7)

        if cutlass.const_expr(self.fold in ("down", "ard")):
            self.fold_reduce_store(rAcc, thr_t2r, epi_tile, fold_tile, fold_rstd, mailbox, bar_reduce, split_rank,
                                   epi_tid, gD_tile, n_idx, cute.size(mSS, mode=[0]))
        # Peers publish FP32 partials; only rank 0 reduces and stores.
        if cutlass.const_expr(self.split_k > 1 and self.fold not in ("down", "ard")):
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

        if cutlass.const_expr(self.fold not in ("down", "ard")):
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

                if cutlass.const_expr(self.epilogue_mode == "gate"):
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
                else:
                    rD.store(rAcc.load().to(c_dtype))
                    # Preserve TMEM coordinates; the copy predicates output tails.
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])

        # The reduction mbarrier covers remote stores; no cluster barrier needed.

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

from sglang.kernels.ops.q38_engaged import log_captured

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
):
    # LLGF1: launch with the smem the kernel allocates (its own accounting + gate tile + 1 KB) instead of the whole
    # SM, so PDL successors can become resident beside it. Read per call (q38_ab key); same code and bits.
    real_smem = os.environ.get("SGLANG_Q38_HC_REAL_SMEM", "0") == "1"
    # HCK1: gate-epilogue operand prefetch, read per call (q38_ab key SGLANG_Q38_HC_UPF); same bits.
    upf = os.environ.get("SGLANG_Q38_HC_UPF", "0") == "1"
    # HCK2: down' reduce-scatter / live-row gather and the interleaved exact sigmoid, read per call; same bits.
    rs = int(os.environ.get("SGLANG_Q38_HC_RS", "0")) if fold == "down" else 0
    sgf = int(os.environ.get("SGLANG_Q38_HC_SGF", "0")) if (fold == "down" or epilogue_mode == "gate") else 0
    stamp = STAMP_BASE if fold in ("down", "up") else 0
    key = (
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
    if real_smem:
        log_captured("SGLANG_Q38_HC_REAL_SMEM", key, "fold=%s epi=%s dims=%d/%d/%d", fold, epilogue_mode, *leading_dims)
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
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], _from_dlpack_dynamic(ss, 1, 16), _from_dlpack_dynamic(rstd, 1, 16),
             _from_dlpack_dynamic(inject, 1), _from_dlpack_dynamic(part, 1, 16), _from_dlpack_dynamic(a, 1), stream)
    return out


def run_splitk_dense_gate_fold(a, b, x, out, pdl: bool, tactic: SplitKTactic, scale: float, group: int, rstd):
    """LLHC2 fold up: run_splitk_dense_gate with ``xv = fp32(x[m, g * hs + j]) * rstd[m, g]`` (x = y_w)."""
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
    )
    stream = _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream)
    compiled(*cute_tensors[:3], _from_dlpack_dynamic(x, 1), _from_dlpack_dynamic(out, 1),
             _from_dlpack_dynamic(rstd, 1, 16), stream)
    return out


# ------------------------------------------------------------------------------------------------ HCK2 ARD ---
# fold="ard": down' does the attention TP sum and the HC write-back itself (no TP-sum fold kernel). The split-K
# GEMM before it published this rank's bf16 partial into the peers' slot (AR1 SR); each down' CTA (N tile bidx,
# split k = branch b * 4 + chunk c) polls the three peers' rows of its 640-column chunk, sums the 4 ranks in rank
# order (fp32, one rounding), forms c = bf16(gate * y + R) and y_w = bf16(c * (1 + w)) as _TpSumFold does, and
# writes y_w straight into its B stages. The 4 CTAs of a branch all-gather their per-thread sums of c^2 over DSMEM
# and form the served per-warp trees and slot sum, so rstd, the next gate partials and every output are bitwise the
# served chain. The N-tile-0 CTAs store y / comb / y_w; the chunk's last reader of 20 restores the slot sentinel.
_ARD_BAR_P = 8  # the 128 epilogue threads
_ARD_BAR_G = 9  # bidx-0 CTAs: epilogue threads arrive, warp 3 waits (y_w stored, rstd formed)
_ARD_SLOT_ROWS = 32  # tep_allreduce.TP_SUM_MAX_ROWS: rows of one [slot][rank] region
_ARD_READERS = 20  # CTAs reading one chunk: 5 N tiles x 4 branches
_ARD_KT = 5  # K tiles per split (640 / 128)
_ARD_STAGE_BYTES = 2048  # one B stage: 8 rows x 128 bf16, two 128B-swizzle atoms along K


@dsl_user_op
def _st_shared_v4(addr: Int32, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _fasm(None, [x.ir_value(loc=loc, ip=ip) for x in (addr, a, b, c, d)], "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
          "r,r,r,r,r", loc, ip)


@dsl_user_op
def _st_shared_f32(addr: Int32, v: Float32, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)], "st.shared.f32 [$0], $1;", "r,f", loc, ip)


@dsl_user_op
def _ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_fasm(T.f32(), [addr.ir_value(loc=loc, ip=ip)], "ld.shared.f32 $0, [$1];", "=f,r", loc, ip))


@dsl_user_op
def _ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    res = _fasm(llvm.StructType.get_literal([T.f32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
                "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", loc, ip)
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_shared_v4_b32(addr: Int32, *, loc=None, ip=None):
    res = _fasm(llvm.StructType.get_literal([T.i32()] * 4), [addr.ir_value(loc=loc, ip=ip)],
                "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", loc, ip)
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _bulk_g2s(dst: Int32, src: Int64, nbytes: int, mbar: Int32, *, loc=None, ip=None) -> None:
    """HCK6 GE2: bulk copy nbytes (multiple of 16) global -> this CTA's smem, complete_tx on its mbarrier."""
    _fasm(None, [dst.ir_value(loc=loc, ip=ip), src.ir_value(loc=loc, ip=ip), mbar.ir_value(loc=loc, ip=ip)],
          f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], {nbytes}, [$2];", "r,l,r",
          loc, ip)


@dsl_user_op
def _st_shared_b32(addr: Int32, v: Int32, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)], "st.shared.b32 [$0], $1;", "r,r", loc, ip)


@dsl_user_op
def _ld_shared_b32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_fasm(T.i32(), [addr.ir_value(loc=loc, ip=ip)], "ld.shared.b32 $0, [$1];", "=r,r", loc, ip))


@dsl_user_op
def _fence_async_smem(*, loc=None, ip=None) -> None:
    _fasm(None, [], "fence.proxy.async.shared::cta;", "", loc, ip)


@dsl_user_op
def _bar_sync_p(*, loc=None, ip=None) -> None:
    _fasm(None, [], f"bar.sync {_ARD_BAR_P}, 128;", "", loc, ip)


@dsl_user_op
def _bar_arrive_g(*, loc=None, ip=None) -> None:
    _fasm(None, [], f"bar.arrive {_ARD_BAR_G}, 160;", "", loc, ip)


@dsl_user_op
def _bar_sync_g(*, loc=None, ip=None) -> None:
    _fasm(None, [], f"bar.sync {_ARD_BAR_G}, 160;", "", loc, ip)


@dsl_user_op
def _atom_add_acq_rel(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(_fasm(T.i32(), [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)],
                       "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;", "=r,l,r", loc, ip))


@dsl_user_op
def _st_relaxed_b32(addr: Int64, v: Int32, *, loc=None, ip=None) -> None:
    _fasm(None, [addr.ir_value(loc=loc, ip=ip), v.ir_value(loc=loc, ip=ip)], "st.relaxed.gpu.global.b32 [$0], $1;",
          "l,r", loc, ip)


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_fasm(T.f32(), [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)], "mul.rn.f32 $0, $1, $2;",
                         "=f,f,f", loc, ip))


# ARD trace-time helpers (plain functions: their Python loops unroll when traced)
def _ard_w1(w0, branch, col):
    """(1 + w[branch, col..col+7]) as 8 fp32 (the served load_w1)."""
    wv = TA._ld_v4(w0 + (Int64(branch) * Int64(_FOLD_HIDDEN) + Int64(col)) * Int64(2))
    lanes = []
    for j in range(4):
        lo, hi = TA._unpack_bf16x2(wv[j])
        lanes += [TA._add(lo, Float32(1.0)), TA._add(hi, Float32(1.0))]
    return lanes


def _ard_own(x0, row, col):
    """This rank's bf16 partial (row, col..col+7), -0.0 lanes as +0.0 (TA._plain_partial)."""
    xw = TA._ld_v4(x0 + (Int64(row) * Int64(_FOLD_HIDDEN) + Int64(col)) * Int64(2))
    return [TA._sanitize(xw[j]) for j in range(4)]


def _ard_addrs(peers, s0, row, col, ok, ready):
    base = s0 + (Int64(row) * Int64(_FOLD_HIDDEN) + Int64(col)) * Int64(2)
    return [cutlass.select_(ok, base + Int64(p * _ARD_SLOT_ROWS * _FOLD_HIDDEN * 2), ready) for p in peers]


def _ard_sum(rank, peers, own, got):
    """Rank-order fp32 sum of the 4 partials (own in place), one rounding: y as 4 bf16x2 words."""
    words = {rank: own}
    for q, p in enumerate(peers):
        words[p] = [got[4 * q + j] for j in range(4)]
    red = [Float32(0.0)] * 8
    for r in range(4):
        for j in range(4):
            v_lo, v_hi = TA._unpack_bf16x2(words[r][j])
            red[2 * j] = TA._add(red[2 * j], v_lo)
            red[2 * j + 1] = TA._add(red[2 * j + 1], v_hi)
    return [TA._pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]


def _ard_gate_d(npin, p0, row, branch):
    """d = 1 + exp(-sum_s part[row, s, branch] / 4), slots in order (hcpf_kern.fold_gate_d)."""
    pv = [_ld_f32(p0 + ((Int64(row) * Int64(npin) + Int64(s)) * Int64(_FOLD_HC) + Int64(branch)) * Int64(4))
          for s in range(npin)]
    tot = Float32(0.0)
    for s in range(npin):
        tot = TA._add(tot, pv[s])
    return TA._add(Float32(1.0), cute_math.exp(_mul_rn(tot, Float32(-0.25))))


def _ard_fold(g, o, rv, w1):
    """hcpf_kern.fold_epilogue for one branch and 8 columns: (comb words, y_w words, the c^2 fma chain)."""
    cw, ww = [], []
    sq = Float32(0.0)
    for j in range(4):
        y_lo, y_hi = TA._unpack_bf16x2(o[j])
        r_lo, r_hi = TA._unpack_bf16x2(rv[j])
        word = TA._pack_bf16x2(TA._fma(g, y_lo, r_lo), TA._fma(g, y_hi, r_hi))
        c_lo, c_hi = TA._unpack_bf16x2(word)
        sq = TA._fma(c_lo, c_lo, sq)
        sq = TA._fma(c_hi, c_hi, sq)
        ww.append(TA._pack_bf16x2(_mul_rn(c_lo, w1[2 * j]), _mul_rn(c_hi, w1[2 * j + 1])))
        cw.append(word)
    return cw, ww, sq


def _ard_clean(ad):
    s = Int32(TA._SENTINEL_WORD)
    for a in ad:
        TA._st_v4_volatile(a, s, s, s, s)


def _ard_tree(addr):
    """The served warp sum of 32 leaves at smem addr: xor butterfly 16, 8, 4, 2, 1 as lane 0 forms it."""
    lv = []
    for j in range(8):
        lv += list(_ld_shared_v4_f32(addr + Int32(16 * j)))
    for o in (16, 8, 4, 2, 1):
        lv = [lv[i] + lv[i + o] for i in range(o)]
    return lv[0]


def _ard_tree_sw(addr, s):
    """_ard_tree over a TSW-swizzled 32-leaf block (16-byte group j stored at j ^ s): same adds, same order."""
    lv = []
    for j in range(8):
        lv += list(_ld_shared_v4_f32(addr + ((Int32(j) ^ s) * Int32(16))))
    for o in (16, 8, 4, 2, 1):
        lv = [lv[i] + lv[i + o] for i in range(o)]
    return lv[0]


def _leaf_sw(row, i):
    """HCK6 TSW: word of leaf i (0..319) in its row; the 16-byte group (i >> 2) & 7 of tree i >> 5 is XORed with
    (tree + 3 * row) & 7, so the 40 tree threads of rows 4 spread their v4 loads over all banks (was 32-way)."""
    tp = i // Int32(32)
    s = (tp + Int32(3) * row) % Int32(8)
    return tp * Int32(32) + ((((i // Int32(4)) % Int32(8)) ^ s) * Int32(4)) + i % Int32(4)


@dsl_user_op
def _store_shared_remote_f32(value: Float32, smem_ptr: cute.Pointer, mbar_ptr: cute.Pointer,
                             peer_cta_rank_in_cluster: Int32, *, loc=None, ip=None) -> None:
    """Publish one FP32 into a peer's SMEM, crediting 4 bytes on the peer's mbarrier (HCK5 LEAF)."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
            value.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _ard_slot_sum(addr, npp):
    """sum over the npp warp slots in order, from 0.0 (the served down' rstd sum)."""
    tot = Float32(0.0)
    for p in range(npp):
        tot = tot + _ld_shared_f32(addr + Int32(4 * p))
    return tot



@dsl_user_op
def _poll_lanes_v(addrs, *, loc=None, ip=None):
    """TA._poll3_lanes over any number of 16-byte vectors at once: every load of a spin round issues before any check,
    so a thread with several vectors pays one round trip after the last lane lands, not one per vector."""
    n = len(addrs)
    loads = "".join(f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, [${4 * n + i}];\n"
                    for i in range(n))
    checks = "".join(
        f"and.b32 t, ${w}, 0xFFFF0000;\nsetp.eq.u32 p, t, 0x80000000;\nselp.b32 t, 1, 0, p;\nor.b32 d, d, t;\n"
        f"and.b32 t, ${w}, 0xFFFF;\nsetp.eq.u32 p, t, 0x8000;\nselp.b32 t, 1, 0, p;\nor.b32 d, d, t;\n"
        for w in range(4 * n))
    text = ("{\n.reg .pred p;\n.reg .b32 t, d;\nHCK2ARD_POLL:\nmov.b32 d, 0;\n" + loads + checks
            + "setp.ne.u32 p, d, 0;\n@p bra HCK2ARD_POLL;\n}\n")
    res = _fasm(llvm.StructType.get_literal([T.i32()] * (4 * n)), [a.ir_value(loc=loc, ip=ip) for a in addrs], text,
                ",".join(["=r"] * (4 * n) + ["l"] * n), loc, ip)
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4 * n)]


class SplitKArdKernel(SplitKDenseGemmKernel):
    """fold="ard" down' (see the section comment). rank, npin (gate partial slots read) and the rows bucket are
    compile-time; K = 4 * 2560 with split_k 16 (one branch chunk of 640 columns per split), mma (64, 8)."""

    def __init__(self, *, rank: int, npin: int, ge: int = 0, **kw):
        super().__init__(fold="ard", **kw)
        if self.split_k != 16 or self.cta_m != 64 or self.cta_n != 8:
            raise ValueError("fold=ard needs split_k 16 and mma (64, 8)")
        self.rank = rank
        self.peers = [p for p in range(4) if p != rank]
        self.npin = npin
        self.ge = ge  # HCK6 GE: the gate warp forms its dots before the rstd barrier (v2 only)

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, f_rstd: cute.Tensor, f_inj: cute.Tensor,
                 f_part: cute.Tensor, f_yw: cute.Tensor, d_x: cute.Tensor, d_slot: cute.Tensor, d_res: cute.Tensor,
                 d_pprev: cute.Tensor, d_normw: cute.Tensor, d_comb: cute.Tensor, d_y: cute.Tensor,
                 d_cnt: cute.Tensor, stream: _cuda.CUstream):
        self.kernel(a, b, c, f_rstd, f_inj, f_part, f_yw, d_x, d_slot, d_res, d_pprev, d_normw, d_comb, d_y,
                    d_cnt).launch(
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
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mRstd: cute.Tensor, mInj: cute.Tensor,
               mPart: cute.Tensor, mYw: cute.Tensor, dX: cute.Tensor, dSlot: cute.Tensor, dRes: cute.Tensor,
               dPprev: cute.Tensor, dNormw: cute.Tensor, dComb: cute.Tensor, dY: cute.Tensor, dCnt: cute.Tensor):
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

        sA = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=_AB_BUFFER_ALIGN_BYTES)
        sB = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=_AB_BUFFER_ALIGN_BYTES)
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        def _mbar(n):
            return cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n),
                                     alignment=_MBARRIER_BYTES).iterator

        bar_full = _mbar(stages)
        bar_empty = _mbar(stages)
        bar_tma_epilog = _mbar(1)
        bar_mma_epilog = _mbar(1)
        bar_tmem_alloc = _mbar(1)
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
                                          alignment=_TMEM_POINTER_BYTES).iterator
        mailbox = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.mailbox_elements),
                                    alignment=_MAILBOX_ALIGN_BYTES)
        bar_reduce = _mbar(1)
        fold_tile = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                      cute.make_layout((self.cta_m, self.cta_n)), alignment=_GATE_TILE_ALIGN_BYTES)
        fold_rstd = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.cta_n),
                                      alignment=_GATE_TILE_ALIGN_BYTES)
        leaf = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                 cute.make_layout(self.fold_rows * _FOLD_HIDDEN // 8), alignment=16)
        ssw = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.fold_rows * 16),
                                alignment=16)
        gate_s = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(8), alignment=16)
        flag_s = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16)
        bar_ss = _mbar(1)

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
                cute.arch.mbarrier_init(bar_ss, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count
        cute.arch.cluster_wait()

        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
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
            if bidx == 0:
                self.ard_gate_warp(fold_rstd, mRstd, mInj, mPart, mYw, split_rank, n_idx)
        elif warp_idx >= 4:
            epi_tid = cute.arch.thread_idx()[0] - 128
            self.ard_produce(epi_tid, sB, leaf, ssw, gate_s, flag_s, bar_ss, bar_full, fold_rstd, mYw, bidx,
                             split_rank, dX, dSlot, dRes, dPprev, dNormw, dComb, dY, dCnt)
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                epi_tid,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                mailbox,
                mC,
                mC,
                bidx,
                n_idx,
                mRstd,
                mRstd,
                fold_tile,
                fold_rstd,
            )

    @cute.experimental.jit
    def ard_produce(self, epi_tid, sB, leaf, ssw, gate_s, flag_s, bar_ss, bar_full, fold_rstd, mYw, bidx,
                    split_rank, dX, dSlot, dRes, dPprev, dNormw, dComb, dY, dCnt):
        """The TP sum + write-back of this split's chunk into the B stages, then rstd (see the section comment)."""
        rows = cute.size(mYw, mode=[0])
        fr = cutlass.const_expr(self.fold_rows)
        nv = cutlass.const_expr((fr * 80 + 127) // 128)
        branch = split_rank // _FOLD_HC
        chunk = split_rank % _FOLD_HC
        h0 = chunk * 640
        sb0 = sB.iterator.toint()
        lf0 = leaf.iterator.toint()
        ss0 = ssw.iterator.toint()
        zero = Int32(0)
        for s in cutlass.range_constexpr(_ARD_KT):  # pad rows stay 0 (the TMA path's out-of-bounds fill)
            _st_shared_v4(sb0 + Int32(s * _ARD_STAGE_BYTES) + epi_tid * Int32(16), zero, zero, zero, zero)
        x0 = dX.iterator.toint()
        s0 = dSlot.iterator.toint()
        r0 = dRes.iterator.toint()
        p0 = dPprev.iterator.toint()
        w0 = dNormw.iterator.toint()
        c0 = dComb.iterator.toint()
        y0 = dY.iterator.toint()
        n0 = dCnt.iterator.toint()
        yw0 = mYw.iterator.toint()
        ready = n0 + Int64(16)  # words 4..7 of the counter buffer stay 0: what an idle vector polls
        oks, rws, kvs, cols, w1s = [], [], [], [], []
        for i in cutlass.range_constexpr(nv):
            v = epi_tid + Int32(128 * i)
            ok = v < rows * Int32(80)
            row = cutlass.select_(ok, v // Int32(80), Int32(0))
            kv = v % Int32(80)
            col = h0 + kv * Int32(8)
            oks.append(ok)
            rws.append(row)
            kvs.append(kv)
            cols.append(col)
            w1s.append(_ard_w1(w0, branch, col))
        cute.arch.griddepcontrol_wait()
        # gate of (row epi_tid, this branch): the served slot-order sum, exp and 2 / d (HCK2 GE form, bitwise div.rn)
        if epi_tid < rows:
            d = _ard_gate_d(self.npin, p0, epi_tid, branch)
            g = _mul_rn(Float32(2.0), _rcp_nr(d))
            bad = cutlass.select_(d < SIG_FAST_LIM, Int32(0), Int32(1))
            if bad != Int32(0):
                g = _div_rn(Float32(2.0), d)
            gate_s[epi_tid] = g
        owns, rvs = [], []
        for i in cutlass.range_constexpr(nv):
            owns.append(_ard_own(x0, rws[i], cols[i]))
            rvs.append(TA._ld_v4(r0 + ((Int64(rws[i]) * Int64(_FOLD_HC) + Int64(branch)) * Int64(_FOLD_HIDDEN)
                                       + Int64(cols[i])) * Int64(2)))
        addrs, ys = [], []
        for i in cutlass.range_constexpr(nv):
            addrs.append(_ard_addrs(self.peers, s0, rws[i], cols[i], oks[i], ready))
        got = _poll_lanes_v([a for ad in addrs for a in ad])  # all of this thread's vectors in one spin
        for i in cutlass.range_constexpr(nv):
            ys.append(_ard_sum(self.rank, self.peers, owns[i], got[12 * i:12 * i + 12]))
        if bidx == 0:
            if branch == 0:
                for i in cutlass.range_constexpr(nv):
                    if oks[i]:
                        o = ys[i]
                        TA._st_v4(y0 + (Int64(rws[i]) * Int64(_FOLD_HIDDEN) + Int64(cols[i])) * Int64(2),
                                  o[0], o[1], o[2], o[3])
        _bar_sync_p()  # every poll of this CTA is done; gate_s is formed
        if epi_tid == 0:
            old = _atom_add_acq_rel(n0 + Int64(chunk) * Int64(4), Int32(1))
            last = cutlass.select_(old == Int32(_ARD_READERS - 1), Int32(1), Int32(0))
            flag_s[0] = last
            if last != Int32(0):
                _st_relaxed_b32(n0 + Int64(chunk) * Int64(4), Int32(0))
        for i in cutlass.range_constexpr(nv):
            if oks[i]:
                row = rws[i]
                kv = kvs[i]
                cw, ww, sq = _ard_fold(gate_s[row], ys[i], rvs[i], w1s[i])
                kq = kv % Int32(16)
                boff = ((kv // Int32(16)) * Int32(_ARD_STAGE_BYTES) + (kq // Int32(8)) * Int32(1024)
                        + row * Int32(128) + ((kq % Int32(8)) ^ row) * Int32(16))
                _st_shared_v4(sb0 + boff, ww[0], ww[1], ww[2], ww[3])
                _st_shared_f32(lf0 + (row * Int32(320) + chunk * Int32(80) + kv) * Int32(4), sq)
                if bidx == 0:
                    goff = ((Int64(row) * Int64(_FOLD_HC) + Int64(branch)) * Int64(_FOLD_HIDDEN)
                            + Int64(cols[i])) * Int64(2)
                    TA._st_v4(c0 + goff, cw[0], cw[1], cw[2], cw[3])
                    TA._st_v4(yw0 + goff, ww[0], ww[1], ww[2], ww[3])
        _fence_async_smem()
        _bar_sync_p()
        if epi_tid == 0:
            for s in cutlass.range_constexpr(_ARD_KT):
                cute.arch.mbarrier_arrive(bar_full + s)
        if flag_s[0] != Int32(0):  # the chunk's last reader: restore the sentinel (the rows of this call)
            for i in cutlass.range_constexpr(nv):
                if oks[i]:
                    _ard_clean(addrs[i])
        # this branch's sums of squares: all-gather the 4 chunks' per-thread leaves, then the served trees
        for i in cutlass.range_constexpr((fr * 20 + 127) // 128):
            q = epi_tid + Int32(128 * i)
            if q < rows * Int32(20):
                li = (q // Int32(20)) * Int32(320) + chunk * Int32(80) + (q % Int32(20)) * Int32(4)
                lv = _ld_shared_v4_f32(lf0 + li * Int32(4))
                for sib in cutlass.range_constexpr(1, 4):
                    _store_shared_remote_v4(lv[0], lv[1], lv[2], lv[3], leaf.iterator + li, bar_ss,
                                            branch * Int32(_FOLD_HC) + (chunk + Int32(sib)) % Int32(_FOLD_HC))
        if epi_tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(bar_ss, rows * Int32(3 * 80 * 4))  # 3 siblings x 80 leaves
        _mbarrier_wait_acquire_cluster(bar_ss, Int32(0))
        if epi_tid < rows * Int32(10):
            tr = epi_tid // Int32(10)
            tp = epi_tid % Int32(10)
            _st_shared_f32(ss0 + (tr * Int32(16) + tp) * Int32(4),
                           _ard_tree(lf0 + (tr * Int32(320) + tp * Int32(32)) * Int32(4)))
        _bar_sync_p()
        if epi_tid < Int32(fr):
            row_ok = epi_tid < rows
            rc = cutlass.select_(row_ok, epi_tid, Int32(0))
            tot = _ard_slot_sum(ss0 + rc * Int32(64), self.fold_npp)
            fold_rstd[epi_tid] = cutlass.select_(
                row_ok, _rsqrt_f32(_div_rn(tot, Float32(_FOLD_HIDDEN)) + self.fold_eps), Float32(0.0))
        if bidx == 0:
            _bar_arrive_g()

    @cute.experimental.jit
    def ard_gate_warp(self, fold_rstd, mRstd: cute.Tensor, mInj: cute.Tensor, mPart: cute.Tensor, mYw: cute.Tensor,
                      split_rank: cutlass.Int32, n_idx: cutlass.Int32):
        """fold_gate_warp with rstd from this CTA's smem and y_w from its own stores (after _ARD_BAR_G)."""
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
        if cutlass.const_expr(not self.ge):
            _bar_sync_g()
        yw_base = mYw.iterator.toint()
        yws = []
        for j in cutlass.range_constexpr(self.fold_rows):
            row_j = cutlass.select_(n_idx * self.cta_n + j < rows, n_idx * self.cta_n + j, rows - 1)
            for vi in cutlass.range_constexpr(nlv):
                yws.append(_ld_v4_b32(yw_base + (Int64(row_j) * Int64(kdim) + Int64(k0 + vecs[vi] * 8)) * Int64(2)))
        row_l = n_idx * self.cta_n + lane % self.cta_n
        row_ok = row_l < rows
        rstd = Float32(0.0)
        if cutlass.const_expr(not self.ge):
            rstd = fold_rstd[lane % self.cta_n]
            if split_rank % spb == 0:
                if lane < self.cta_n:
                    if row_ok:
                        mRstd[row_l, branch] = rstd
        live = cutlass.const_expr(self.fold_rows * _FOLD_HC)
        d = [Float32(0.0)] * live
        for j in cutlass.range_constexpr(self.fold_rows):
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
        if cutlass.const_expr(self.ge):
            # y_w is in global memory since B-ready (bar P covers every thread); only rstd needs _ARD_BAR_G
            _bar_sync_g()
            rstd = fold_rstd[lane % self.cta_n]
            if split_rank % spb == 0:
                if lane < self.cta_n:
                    if row_ok:
                        mRstd[row_l, branch] = rstd
        jl = (lane % live) // _FOLD_HC
        row_s = n_idx * self.cta_n + jl
        r_s = cute.arch.shuffle_sync(rstd, jl)
        if split_rank % pair == 0:
            if lane < live:
                if row_s < rows:
                    _st_f32(mPart.iterator.toint() + (Int64(row_s) * Int64(self.fold_slots * _FOLD_HC)
                                                      + Int64((split_rank // pair) * _FOLD_HC + lane % _FOLD_HC))
                            * Int64(4), r_s * d[0])
        if cutlass.const_expr(getattr(self, "hk", 0) != 0):
            if lane == 0:
                self._st(12)


# ------------------------------------------------------------------------------------------ HCK3 ARD v2 ---
# v1 (SplitKArdKernel) folds the chunk with the 4 epilogue warps only, so after the data lands each of its threads
# folds nv = ceil(80 * rows / 128) vectors (~0.5 us each, HCK2 ard6). v2: every warp produces, ptid = thread index,
# P = 32 * warps >= 80 * rows, so nv = 1 (warp 0 after its A TMAs and the early PDL trigger, warp 2 after the TMEM
# alloc, warp 3 before the gate partials, warps 4-7 before the epilogue, warps 8+ only produce). Each thread forms
# its own row's gate (as TpSumFold's threads do), so no barrier sits between the poll and the fold; one fence + one
# CTA barrier hands the B stages to the MMA (warp 2 issues it at once). After that barrier warps 4-7 all-gather the
# c^2 leaves and form rstd, and warp 1 takes the chunk reader counter (atom.acq_rel, off the critical path) and, in
# the chunk's last reader, restores the slot sentinel. The arithmetic is v1's: bitwise the served chain.
_ARD2_BAR_P = 8  # all threads of the CTA: B stages written
_ARD2_BAR_E = 10  # warps 4-7: trees -> rstd


def ard2_warps(rows: int) -> int:
    """v2 CTA warps for rows: 8 role warps, more when 80 * rows vectors need more threads (one vector each)."""
    return max(8, (80 * rows + 31) // 32)


@dsl_user_op
def _bar_sync_n(bar_id: int, n: int, *, loc=None, ip=None) -> None:
    _fasm(None, [], f"bar.sync {bar_id}, {n};", "", loc, ip)


class SplitKArd2Kernel(SplitKArdKernel):
    """HCK3 ARD v2 (see the section comment). warps = CTA warps (>= 8); prod_rows = the exact rows the producer loops
    are sized for (fold_rows stays the 1/2/4/8 bucket: the gate warp's butterfly, leaves and epilogue use it)."""

    def __init__(self, *, warps: int, prod_rows: int, leaf: int = 0, tsw: int = 0, acc_k: int = 1, pw: int = 0,
                 **kw):
        super().__init__(**kw)
        self.pw = pw  # HCK6 PW: one thread reads every tensor param before the PDL wait (constant-cache warm)
        if acc_k not in (1, 2, 4, 8):
            raise ValueError("ARD v2 ACC: 1, 2, 4 or 8 accumulators")
        self.acc_k = acc_k
        if self.ge not in (0, 1, 2) or (self.ge == 2 and self.split_k != self.fold_slots):
            raise ValueError("ARD v2 GE: 0, 1 or 2 (GE2 needs fold_slots == split_k)")
        if not 1 <= prod_rows <= self.fold_rows:
            raise ValueError("ARD v2: prod_rows in 1..fold_rows")
        self.prod_rows = prod_rows
        self.leaf = leaf  # HCK5 LEAF: producers push their leaf to the 3 sibling CTAs right after the fold
        self.tsw = tsw  # HCK6 TSW: bank-spread (swizzled) leaf layout for the tree loads
        if not 8 <= warps <= 32:
            raise ValueError("ARD v2: 8..32 warps")
        if self.num_ab_stage < _ARD_KT:
            raise ValueError("ARD v2: warp 0 issues every A stage before it produces (ab_stages >= 5)")
        self.threads_per_cta = 32 * warps
        self.hk = HK_RING  # HCK4 ring stamps (0: off)
        self.hk_ctr = HK_CTR
        if self.hk:
            self.stamp = 1

    def _st(self, p):
        """HCK4 ring stamp of point p (one thread calls it); the HCK2 rig form when the ring is off."""
        if self.hk:
            _hk_st(Int64(self.hk + p * 16), self._hk_seq, 5)
        else:
            super()._st(p)

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mRstd: cute.Tensor, mInj: cute.Tensor,
               mPart: cute.Tensor, mYw: cute.Tensor, dX: cute.Tensor, dSlot: cute.Tensor, dRes: cute.Tensor,
               dPprev: cute.Tensor, dNormw: cute.Tensor, dComb: cute.Tensor, dY: cute.Tensor, dCnt: cute.Tensor):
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
        tid = cute.arch.thread_idx()[0]

        sA = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=_AB_BUFFER_ALIGN_BYTES)
        sB = cute_ext.allocate(ab_dtype, cute.AddressSpace.smem,
                               sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
                               alignment=_AB_BUFFER_ALIGN_BYTES)
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=self.acc_k)
        c_tiler_mn = (self.cta_m, self.cta_n)

        def _mbar(n):
            return cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(n),
                                     alignment=_MBARRIER_BYTES).iterator

        bar_full = _mbar(stages)
        bar_empty = _mbar(stages)
        bar_tma_epilog = _mbar(1)
        bar_mma_epilog = _mbar(1)
        bar_tmem_alloc = _mbar(1)
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1),
                                          alignment=_TMEM_POINTER_BYTES).iterator
        mailbox = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.mailbox_elements),
                                    alignment=_MAILBOX_ALIGN_BYTES)
        bar_reduce = _mbar(1)
        fold_tile = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                      cute.make_layout((self.cta_m, self.cta_n)), alignment=_GATE_TILE_ALIGN_BYTES)
        fold_rstd = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.cta_n),
                                      alignment=_GATE_TILE_ALIGN_BYTES)
        leaf = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem,
                                 cute.make_layout(self.fold_rows * _FOLD_HIDDEN // 8), alignment=16)
        ssw = cute_ext.allocate(cutlass.Float32, cute.AddressSpace.smem, cute.make_layout(self.fold_rows * 16),
                                alignment=16)
        bar_ss = _mbar(1)
        if cutlass.const_expr(self.pw != 0):
            pwscr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(4), alignment=16)
        if cutlass.const_expr(self.ge == 2):
            sinj = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(_FOLD_HC * 320),
                                     alignment=128)
            bar_inj = _mbar(1)
        if cutlass.const_expr(self.hk != 0):
            # HCK4: this call's ring slot (used only at the stamps) and the CTA start time
            self._hk_seq = _hk_ld_b32(Int64(self.hk_ctr))
            self._hk_t0 = _hk_now()
            hkw = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(64), alignment=16)
            self._hkw = hkw.iterator.toint()

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)
                cute.arch.mbarrier_init(bar_ss, 1)
                if cutlass.const_expr(self.ge == 2):
                    cute.arch.mbarrier_init(bar_inj, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        k_tile_start = split_rank * Int32(_ARD_KT)
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.pw != 0):
            # HCK6 PW: the tails' first param reads (store bases, rows) otherwise miss the constant cache late in the
            # kernel; one thread touches every tensor param's line here, before the PDL wait (writes a dummy word)
            if tid == Int32(32):
                pv = Int64(0)
                for t in (mA, mB, mC, mRstd, mInj, mPart, mYw, dX, dSlot, dRes, dPprev, dNormw, dComb, dY, dCnt):
                    pv = pv ^ t.iterator.toint()
                pv = pv ^ Int64(cute.size(mC, mode=[0])) ^ Int64(cute.size(mYw, mode=[0]))
                _st_shared_b32(pwscr.iterator.toint(), Int32(pv))
        if cutlass.const_expr(self.ge == 2):
            # HCK6 GE2: the gate warp's inj slice (weights, so before the PDL wait) lands in smem during the poll
            if warp_idx == 3:
                if bidx == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_inj, _FOLD_HC * 1280)
                        ib = mInj.iterator.toint() + Int64(split_rank) * Int64(1280)
                        for c in cutlass.range_constexpr(_FOLD_HC):
                            _bulk_g2s(sinj.iterator.toint() + Int32(c * 1280),
                                      ib + Int64(c) * Int64(cute.size(mInj, mode=[1])) * Int64(2), 1280,
                                      bar_inj.toint())

        # roles before producing: warp 0 issues the A stages (weights) and the early PDL trigger; warp 2 takes TMEM
        if warp_idx == 0:
            self.ard2_tma_a(bar_full, bar_empty, cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                            sA, cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"), k_tile_start)
        elif warp_idx == 2:
            cute.arch.alloc_tmem(256, tmem_base_ptr, is_two_cta=False)
            _tcgen05_fence(before=True)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
        self.ard2_produce(tid, sB, leaf, bar_full, mYw, bidx, split_rank, dX, dSlot, dRes, dPprev, dNormw, dComb,
                          dY, dCnt, bar_ss)
        if warp_idx == 0:
            self._drain_producer(bar_empty, Int32(1 ^ ((_ARD_KT // stages) & 1)), Int32(_ARD_KT))
        elif warp_idx == 1:
            self.ard2_counter(split_rank, mYw, dSlot, dCnt)
        elif warp_idx == 2:
            self.ard2_mma(bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                          acc_layout, self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]))
        elif warp_idx == 3:
            if bidx == 0:
                if cutlass.const_expr(self.ge == 2):
                    self.ard2_gate_warp(fold_rstd, mRstd, mPart, mYw, sB, sinj, bar_inj, split_rank, n_idx)
                else:
                    self.ard_gate_warp(fold_rstd, mRstd, mInj, mPart, mYw, split_rank, n_idx)
        elif warp_idx < 8:
            epi_tid = tid - 128
            self.ard2_rstd(epi_tid, leaf, ssw, bar_ss, fold_rstd, mYw, bidx, split_rank)
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                epi_tid,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                mailbox,
                mC,
                mC,
                bidx,
                n_idx,
                mRstd,
                mRstd,
                fold_tile,
                fold_rstd,
            )
            if cutlass.const_expr(self.hk != 0):
                if bidx == 0:
                    if split_rank == 0:
                        if epi_tid == 0:
                            _hk_red_add(Int64(self.hk_ctr), Int32(1))

    @cute.experimental.jit
    def ard2_gate_warp(self, fold_rstd, mRstd: cute.Tensor, mPart: cute.Tensor, mYw: cute.Tensor, sB: cute.Tensor,
                       sinj: cute.Tensor, bar_inj, split_rank: cutlass.Int32, n_idx: cutlass.Int32):
        """HCK6 GE2: ard_gate_warp (GE form) with y_w from this CTA's B stages (the fold wrote them before bar P) and
        inj from smem (bulk copy at kernel start): the dots need no global round trip after B-ready; only the rstd
        read and the stores wait for _ARD_BAR_G. Same adds in the same order: bitwise (rows >= rows read the zero
        pad instead of row rows-1; their partials are never stored)."""
        lane = cute.arch.lane_idx()
        rows = cute.size(mYw, mode=[0])
        spb = self.split_k // _FOLD_HC
        branch = split_rank // spb
        span_vecs = cutlass.const_expr(_FOLD_HC * _FOLD_HIDDEN // self.split_k // 8)
        nlv = cutlass.const_expr((span_vecs + 31) // 32)
        tail = cutlass.const_expr(span_vecs % 32)
        vecs = []
        for vi in cutlass.range_constexpr(nlv):
            if cutlass.const_expr(vi == nlv - 1 and tail != 0):
                vecs.append(cutlass.select_(lane < tail, lane + 32 * vi, lane))
            else:
                vecs.append(lane + 32 * vi)
        wl = cutlass.select_(lane < tail, Float32(1.0), Float32(0.0)) if tail != 0 else Float32(1.0)
        cute.arch.mbarrier_wait(bar_inj, Int32(0))
        si0 = sinj.iterator.toint()
        sb0 = sB.iterator.toint()
        inj = []
        for c in cutlass.range_constexpr(_FOLD_HC):
            for vi in cutlass.range_constexpr(nlv):
                inj.append(_ld_shared_v4_b32(si0 + Int32(c * 1280) + vecs[vi] * Int32(16)))
        yws = []
        for j in cutlass.range_constexpr(self.fold_rows):
            for vi in cutlass.range_constexpr(nlv):
                kv = vecs[vi]
                boff = ((kv // Int32(16)) * Int32(_ARD_STAGE_BYTES) + ((kv % Int32(16)) // Int32(8)) * Int32(1024)
                        + Int32(j * 128) + ((kv % Int32(8)) ^ Int32(j)) * Int32(16))
                yws.append(_ld_shared_v4_b32(sb0 + boff))
        row_l = n_idx * self.cta_n + lane % self.cta_n
        row_ok = row_l < rows
        live = cutlass.const_expr(self.fold_rows * _FOLD_HC)
        d = [Float32(0.0)] * live
        for j in cutlass.range_constexpr(self.fold_rows):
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
        _bar_sync_g()
        rstd = fold_rstd[lane % self.cta_n]
        if split_rank % spb == 0:
            if lane < self.cta_n:
                if row_ok:
                    mRstd[row_l, branch] = rstd
        jl = (lane % live) // _FOLD_HC
        row_s = n_idx * self.cta_n + jl
        r_s = cute.arch.shuffle_sync(rstd, jl)
        if lane < live:
            if row_s < rows:
                _st_f32(mPart.iterator.toint() + (Int64(row_s) * Int64(self.fold_slots * _FOLD_HC)
                                                  + Int64(split_rank * _FOLD_HC + lane % _FOLD_HC)) * Int64(4),
                        r_s * d[0])
        if cutlass.const_expr(self.hk != 0):
            if lane == 0:
                self._st(12)

    @cute.experimental.jit
    def ard2_tma_a(self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor, cta_v_map: cute.Layout,
                   k_tile_start: cutlass.Int32):
        """dma_warp(is_a=True) for the 5 K tiles without the drain (stages >= 5, so no empty wait blocks)."""
        for k_tile in cutlass.range_constexpr(_ARD_KT):
            cute.arch.mbarrier_wait(bar_empty + k_tile, Int32(1))
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + k_tile,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + Int32(k_tile)],
                s_tile[None, None, None, k_tile],
                (bar_full + k_tile).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
        cute.arch.griddepcontrol_launch_dependents()

    @cute.experimental.jit
    def ard2_mma(self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma: cute.TiledMma, sA: cute.Tensor,
                 sB: cute.Tensor, tmem_base_ptr, acc_layout: cutlass.Constexpr, mma_inst_tile_k: cutlass.Constexpr):
        """mma_warp after its TMEM alloc, for the 5 K tiles (stage = K tile, phase 0)."""
        num_tmem_cols = 256
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        accs = [cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, a] for a in range(self.acc_k)]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        for k_tile in cutlass.range_constexpr(_ARD_KT):
            cute.arch.mbarrier_wait(bar_full + k_tile, Int32(0))
            _tcgen05_fence(before=False)
            if cutlass.const_expr(self.acc_k == 1):
                for k_block in range(mma_inst_tile_k):
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0 or k_block != 0)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, k_tile], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, k_tile], up_to_rank=3),
                        accumulator,
                    )
            else:
                # HCK5 ACC: MMA g of 40 accumulates into TMEM accumulator g % acc_k (independent chains)
                for k_block in cutlass.range_constexpr(mma_inst_tile_k):
                    g = k_tile * mma_inst_tile_k + k_block
                    mma_atom.set(tcgen05.Field.ACCUMULATE, g >= self.acc_k)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, k_tile], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, k_tile], up_to_rank=3),
                        accs[g % self.acc_k],
                    )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + k_tile, None, self.cta_group)
        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
            if cutlass.const_expr(self.hk != 0):
                self._st(3)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def ard2_produce(self, tid, sB, leaf, bar_full, mYw, bidx, split_rank, dX, dSlot, dRes, dPprev, dNormw, dComb,
                     dY, dCnt, bar_ss):
        """Poll, sum and fold this thread's vector(s) of the chunk into the B stages; then B-ready (all threads)."""
        rows = cute.size(mYw, mode=[0])
        pt = cutlass.const_expr(self.threads_per_cta)
        fr = cutlass.const_expr(self.prod_rows)
        nv = cutlass.const_expr((fr * 80 + pt - 1) // pt)
        nz = cutlass.const_expr(_ARD_KT * _ARD_STAGE_BYTES // 16)
        branch = split_rank // _FOLD_HC
        chunk = split_rank % _FOLD_HC
        h0 = chunk * 640
        sb0 = sB.iterator.toint()
        lf0 = leaf.iterator.toint()
        zero = Int32(0)
        # pad rows (>= rows) of the 5 B stages = 0, the TMA path's out-of-bounds fill; live rows are written whole by
        # the fold below and by no one here, so no barrier separates the two
        for i in cutlass.range_constexpr((nz + pt - 1) // pt):
            z = tid + Int32(pt * i)
            if z < Int32(nz):
                if (z // Int32(8)) % Int32(8) >= rows:
                    _st_shared_v4(sb0 + z * Int32(16), zero, zero, zero, zero)
        x0 = dX.iterator.toint()
        s0 = dSlot.iterator.toint()
        r0 = dRes.iterator.toint()
        p0 = dPprev.iterator.toint()
        w0 = dNormw.iterator.toint()
        c0 = dComb.iterator.toint()
        y0 = dY.iterator.toint()
        n0 = dCnt.iterator.toint()
        yw0 = mYw.iterator.toint()
        ready = n0 + Int64(16)  # words 4..7 of the counter buffer stay 0: what an idle vector polls
        oks, rws, kvs, cols, w1s = [], [], [], [], []
        for i in cutlass.range_constexpr(nv):
            v = tid + Int32(pt * i)
            ok = v < rows * Int32(80)
            row = cutlass.select_(ok, v // Int32(80), Int32(0))
            kv = v % Int32(80)
            col = h0 + kv * Int32(8)
            oks.append(ok)
            rws.append(row)
            kvs.append(kv)
            cols.append(col)
            w1s.append(_ard_w1(w0, branch, col))
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.hk != 0):
            hk_wt = _hk_now()
        owns, rvs, gs = [], [], []
        for i in cutlass.range_constexpr(nv):
            owns.append(_ard_own(x0, rws[i], cols[i]))
            rvs.append(TA._ld_v4(r0 + ((Int64(rws[i]) * Int64(_FOLD_HC) + Int64(branch)) * Int64(_FOLD_HIDDEN)
                                       + Int64(cols[i])) * Int64(2)))
        for i in cutlass.range_constexpr(nv):
            # gate of (row, branch): the served slot-order sum, exp and 2 / d (HCK2 GE form, bitwise div.rn)
            d = _ard_gate_d(self.npin, p0, rws[i], branch)
            g = _mul_rn(Float32(2.0), _rcp_nr(d))
            bad = cutlass.select_(d < SIG_FAST_LIM, Int32(0), Int32(1))
            if bad != Int32(0):
                g = _div_rn(Float32(2.0), d)
            gs.append(g)
        addrs, ys = [], []
        for i in cutlass.range_constexpr(nv):
            addrs.append(_ard_addrs(self.peers, s0, rws[i], cols[i], oks[i], ready))
        got = _poll_lanes_v([a for ad in addrs for a in ad])  # all of this thread's vectors in one spin
        if cutlass.const_expr(self.hk != 0):
            _hk_warp_stamp(self._hkw + (tid // Int32(32)) * Int32(16))
        for i in cutlass.range_constexpr(nv):
            ys.append(_ard_sum(self.rank, self.peers, owns[i], got[12 * i:12 * i + 12]))
        if bidx == 0:
            if branch == 0:
                for i in cutlass.range_constexpr(nv):
                    if oks[i]:
                        o = ys[i]
                        TA._st_v4(y0 + (Int64(rws[i]) * Int64(_FOLD_HIDDEN) + Int64(cols[i])) * Int64(2),
                                  o[0], o[1], o[2], o[3])
        for i in cutlass.range_constexpr(nv):
            if oks[i]:
                row = rws[i]
                kv = kvs[i]
                cw, ww, sq = _ard_fold(gs[i], ys[i], rvs[i], w1s[i])
                kq = kv % Int32(16)
                boff = ((kv // Int32(16)) * Int32(_ARD_STAGE_BYTES) + (kq // Int32(8)) * Int32(1024)
                        + row * Int32(128) + ((kq % Int32(8)) ^ row) * Int32(16))
                _st_shared_v4(sb0 + boff, ww[0], ww[1], ww[2], ww[3])
                li = chunk * Int32(80) + kv
                if cutlass.const_expr(self.tsw):
                    li = _leaf_sw(row, li)
                li = row * Int32(320) + li
                _st_shared_f32(lf0 + li * Int32(4), sq)
                if cutlass.const_expr(self.leaf):
                    for sib in cutlass.range_constexpr(1, 4):
                        _store_shared_remote_f32(sq, leaf.iterator + li, bar_ss,
                                                 branch * Int32(_FOLD_HC) + (chunk + Int32(sib)) % Int32(_FOLD_HC))
                if bidx == 0:
                    goff = ((Int64(row) * Int64(_FOLD_HC) + Int64(branch)) * Int64(_FOLD_HIDDEN)
                            + Int64(cols[i])) * Int64(2)
                    TA._st_v4(c0 + goff, cw[0], cw[1], cw[2], cw[3])
                    TA._st_v4(yw0 + goff, ww[0], ww[1], ww[2], ww[3])
        _fence_async_smem()
        _bar_sync_n(_ARD2_BAR_P, pt)  # every poll of this CTA is done; B stages and leaves are written
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_ARD_KT):
                cute.arch.mbarrier_arrive(bar_full + s)
            if cutlass.const_expr(self.hk != 0):
                self._st(2)
                _hk_maxw(self._hkw, pt // 32, Int64(self.hk + 16), self._hk_seq, 5)
                _hk_st_tc(Int64(self.hk), self._hk_seq, 5, hk_wt[0], hk_wt[1])
                _hk_st_tc(Int64(self.hk + 15 * 16), self._hk_seq, 5, self._hk_t0[0], self._hk_t0[1])

    @cute.experimental.jit
    def ard2_counter(self, split_rank, mYw, dSlot, dCnt):
        """Warp 1: the chunk's reader count (20 CTAs); the last reader restores the sentinel of this call's rows."""
        rows = cute.size(mYw, mode=[0])
        fr = cutlass.const_expr(self.prod_rows)
        lane = cute.arch.lane_idx()
        chunk = split_rank % _FOLD_HC
        h0 = chunk * 640
        s0 = dSlot.iterator.toint()
        n0 = dCnt.iterator.toint()
        last = Int32(0)
        if lane == Int32(0):
            old = _atom_add_acq_rel(n0 + Int64(chunk) * Int64(4), Int32(1))
            last = cutlass.select_(old == Int32(_ARD_READERS - 1), Int32(1), Int32(0))
            if last != Int32(0):
                _st_relaxed_b32(n0 + Int64(chunk) * Int64(4), Int32(0))
        last = cute.arch.shuffle_sync(last, 0)
        if last != Int32(0):
            sw = Int32(TA._SENTINEL_WORD)
            for i in cutlass.range_constexpr((fr * 80 + 31) // 32):
                v = lane + Int32(32 * i)
                if v < rows * Int32(80):
                    base = s0 + (Int64(v // Int32(80)) * Int64(_FOLD_HIDDEN) + Int64(h0 + (v % Int32(80)) * Int32(8))) \
                        * Int64(2)
                    for p in self.peers:
                        TA._st_v4_volatile(base + Int64(p * _ARD_SLOT_ROWS * _FOLD_HIDDEN * 2), sw, sw, sw, sw)

    @cute.experimental.jit
    def ard2_rstd(self, epi_tid, leaf, ssw, bar_ss, fold_rstd, mYw, bidx, split_rank):
        """Warps 4-7 after B-ready: this branch's sums of squares (v1's all-gather + served trees), then rstd."""
        rows = cute.size(mYw, mode=[0])
        fr = cutlass.const_expr(self.fold_rows)
        branch = split_rank // _FOLD_HC
        chunk = split_rank % _FOLD_HC
        lf0 = leaf.iterator.toint()
        ss0 = ssw.iterator.toint()
        if cutlass.const_expr(not self.leaf):
            for i in cutlass.range_constexpr((self.prod_rows * 20 + 127) // 128):
                q = epi_tid + Int32(128 * i)
                if q < rows * Int32(20):
                    # 4 consecutive leaves stay one 16-byte group under TSW (the swizzle moves whole groups)
                    lq = chunk * Int32(80) + (q % Int32(20)) * Int32(4)
                    if cutlass.const_expr(self.tsw):
                        lq = _leaf_sw(q // Int32(20), lq)
                    li = (q // Int32(20)) * Int32(320) + lq
                    lv = _ld_shared_v4_f32(lf0 + li * Int32(4))
                    for sib in cutlass.range_constexpr(1, 4):
                        _store_shared_remote_v4(lv[0], lv[1], lv[2], lv[3], leaf.iterator + li, bar_ss,
                                                branch * Int32(_FOLD_HC) + (chunk + Int32(sib)) % Int32(_FOLD_HC))
        if epi_tid == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(bar_ss, rows * Int32(3 * 80 * 4))  # 3 siblings x 80 leaves
        _mbarrier_wait_acquire_cluster(bar_ss, Int32(0))
        if cutlass.const_expr(self.hk != 0):
            if epi_tid == Int32(0):
                self._st(4)
        if epi_tid < rows * Int32(10):
            tr = epi_tid // Int32(10)
            tp = epi_tid % Int32(10)
            if cutlass.const_expr(self.tsw):
                tv = _ard_tree_sw(lf0 + (tr * Int32(320) + tp * Int32(32)) * Int32(4), (tp + Int32(3) * tr) % Int32(8))
            else:
                tv = _ard_tree(lf0 + (tr * Int32(320) + tp * Int32(32)) * Int32(4))
            _st_shared_f32(ss0 + (tr * Int32(16) + tp) * Int32(4), tv)
        _bar_sync_n(_ARD2_BAR_E, 128)
        if epi_tid < Int32(fr):
            row_ok = epi_tid < rows
            rc = cutlass.select_(row_ok, epi_tid, Int32(0))
            tot = _ard_slot_sum(ss0 + rc * Int32(64), self.fold_npp)
            fold_rstd[epi_tid] = cutlass.select_(
                row_ok, _rsqrt_f32(_div_rn(tot, Float32(_FOLD_HIDDEN)) + self.fold_eps), Float32(0.0))
        if cutlass.const_expr(self.hk != 0):
            if epi_tid == Int32(0):
                self._st(5)
        if bidx == 0:
            _bar_arrive_g()


@cute.experimental.jit
def _bmm_fold_ard(gemm_op: cutlass.Constexpr, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, rstd: cute.Tensor,
                  inj: cute.Tensor, part: cute.Tensor, yw: cute.Tensor, x: cute.Tensor, slot: cute.Tensor,
                  res: cute.Tensor, pprev: cute.Tensor, normw: cute.Tensor, comb: cute.Tensor, y: cute.Tensor,
                  cnt: cute.Tensor, stream: _cuda.CUstream):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c, rstd, inj, part, yw, x, slot, res, pprev, normw, comb, y, cnt, stream,
    )


_ARD_COMPILE_CACHE: dict = {}


def ard_counter(device):
    """A zeroed int32 [16]: 4 chunk reader counters (reset by each chunk's last reader) + 12 zero words that idle
    vectors poll. One per rank and process, built outside graph capture."""
    return _torch.zeros(16, dtype=_torch.int32, device=device)


def run_splitk_dense_silu_ard(x, slot_buf, res, pprev, normw, b, out, tactic: SplitKTactic, scale: float, rstd, inject,
                              part, yw, comb, y, cnt, *, rank: int, eps: float, slots: int = 16,
                              compile_only: bool = False, ver: int | None = None, warps: int | None = None):
    """HCK2 ARD down': the folded TP sum of x (this rank's bf16 partial [rows, 2560], already published to the
    peers by the split-K GEMM into slot_buf = op.buffer[slot] [4, 32 * 2560]) + the HC write-back (res = R
    [rows, 4 * 2560], pprev = the gate partials [rows, npin * 4] the write-back closes, normw = the next read's
    hc_norm) + run_splitk_dense_silu_fold. Writes y [rows, 2560], comb and yw [rows, 4 * 2560], rstd [rows, 4],
    part [rows, 16 * 4] and out; all bitwise the _TpSumFold -> down' chain. Rows 1..8.
    ver (default env SGLANG_Q38_ARD_V, 2): 1 = HCK2 v1 (4 producer warps, rows buckets 1/2/4/8), 2 = HCK3 v2 (every
    warp produces, sized by the exact rows); warps (v2; default env SGLANG_Q38_ARD_W, 0 = ard2_warps(rows))."""
    rows = x.shape[0]
    m, n, k = _validate_runtime_tensors(yw, b, None, out)
    validate_tactic(tactic, m, n, k)
    npin = pprev.shape[1] // _FOLD_HC
    assert 1 <= rows <= 8 and k == _FOLD_HC * _FOLD_HIDDEN and tactic.split_k == 16 and slots == 16
    assert x.shape == (rows, _FOLD_HIDDEN) and x.is_contiguous() and res.shape == (rows, k) and res.is_contiguous()
    assert pprev.shape == (rows, npin * _FOLD_HC) and pprev.is_contiguous() and npin in (8, 16)
    assert slot_buf.shape == (4, _ARD_SLOT_ROWS * _FOLD_HIDDEN) and slot_buf.is_contiguous()
    assert comb.shape == yw.shape == (rows, k) and y.shape == (rows, _FOLD_HIDDEN) and cnt.numel() == 16
    assert rstd.shape == (rows, 4) and part.shape == (rows, 4 * slots) and inject.shape == (4, k)
    cute_tensors = _to_cute_swap(yw, b, out, None)
    rs = int(os.environ.get("SGLANG_Q38_HC_RS", "0"))
    sgf = int(os.environ.get("SGLANG_Q38_HC_SGF", "0"))
    ver = int(os.environ.get("SGLANG_Q38_ARD_V", "2")) if ver is None else int(ver)
    fr = next(r for r in (1, 2, 4, 8) if r >= rows)
    # HCK5/HCK6 v2 variants, read per call (q38_ab keys): LEAF, TSW, GE (1; 2 = smem y_w + bulk inj), PW (bitwise),
    # ACC (Q2)
    v2x = (0, 0, 0, 1, 0)
    if ver == 1:
        nw, pr = 8, fr
    else:
        nw = int(os.environ.get("SGLANG_Q38_ARD_W", "0")) if warps is None else int(warps)
        nw, pr = nw or ard2_warps(rows), rows
        v2x = (int(os.environ.get("SGLANG_HCK5_LEAF", "0")), int(os.environ.get("SGLANG_HCK6_TSW", "0")),
               int(os.environ.get("SGLANG_HCK6_GE", "0")), int(os.environ.get("SGLANG_HCK5_ACC", "1") or 1),
               int(os.environ.get("SGLANG_HCK6_PW", "0")))
    key = (ver, nw, pr, rs, sgf, int(rank), npin, fr, x.dtype, tactic, float(scale), float(eps), cute_tensors[4],
           HK_RING if ver != 1 else 0, v2x)
    if v2x != (0, 0, 0, 1, 0):
        log_captured("SGLANG_HCK6_ARD2", key, "v2x=%d/%d/%d/%d/%d rows=%d warps=%d", *v2x, rows, nw)
    compiled = _ARD_COMPILE_CACHE.get(key)
    if compiled is None:
        kw = dict(rank=int(rank), npin=npin, tactic=tactic, use_pdl=True, has_bias=False, epilogue_mode="silu",
                  epilogue_scale=scale, fold_npp=10, fold_eps=eps, fold_slots=slots, fold_rows=fr, rs=rs, sgf=sgf)
        if ver == 1:
            kernel = SplitKArdKernel(**kw)
        else:
            kernel = SplitKArd2Kernel(warps=nw, prod_rows=pr, leaf=v2x[0], tsw=v2x[1], ge=v2x[2], acc_k=v2x[3],
                                      pw=v2x[4], **kw)
        f32, bf = _torch.float32, _torch.bfloat16
        nn, kk = 8, _CTA_K * 80

        def dyn(t, ld=1, al=16):
            return _from_dlpack_dynamic(t, ld, al)

        reps = _make_compile_repr_tensors(x.dtype, False, *cute_tensors[4])[:3] + (
            dyn(_torch.empty((nn, 4), dtype=f32, device="cuda")),
            dyn(_torch.empty((4, kk), dtype=bf, device="cuda")),
            dyn(_torch.empty((nn, 64), dtype=f32, device="cuda")),
            dyn(_torch.empty((nn, kk), dtype=bf, device="cuda")),
            dyn(_torch.empty((nn, _FOLD_HIDDEN), dtype=bf, device="cuda")),
            dyn(_torch.empty((4, _ARD_SLOT_ROWS * _FOLD_HIDDEN), dtype=bf, device="cuda")),
            dyn(_torch.empty((nn, kk), dtype=bf, device="cuda")),
            dyn(_torch.empty((nn, npin * 4), dtype=f32, device="cuda")),
            dyn(_torch.empty((kk,), dtype=bf, device="cuda"), 0),
            dyn(_torch.empty((nn, kk), dtype=bf, device="cuda")),
            dyn(_torch.empty((nn, _FOLD_HIDDEN), dtype=bf, device="cuda")),
            dyn(_torch.empty((16,), dtype=_torch.int32, device="cuda"), 0),
        )
        stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
        compiled = cute_ext.compile(_bmm_fold_ard, kernel, *reps, stream)
        _ARD_COMPILE_CACHE[key] = compiled
    if compile_only:  # eager warmup outside capture: an eager launch would wait for a publish that never comes
        return out
    stream = _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream)
    compiled(*cute_tensors[:3], _from_dlpack_dynamic(rstd, 1, 16), _from_dlpack_dynamic(inject, 1, 16),
             _from_dlpack_dynamic(part, 1, 16), _from_dlpack_dynamic(yw, 1, 16), _from_dlpack_dynamic(x, 1, 16),
             _from_dlpack_dynamic(slot_buf, 1, 16), _from_dlpack_dynamic(res, 1, 16),
             _from_dlpack_dynamic(pprev, 1, 16), _from_dlpack_dynamic(normw, 0, 16),
             _from_dlpack_dynamic(comb, 1, 16), _from_dlpack_dynamic(y, 1, 16), _from_dlpack_dynamic(cnt, 0, 16),
             stream)
    return out
