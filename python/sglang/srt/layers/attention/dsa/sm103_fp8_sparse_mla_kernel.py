# SPDX-License-Identifier: Apache-2.0
"""SM103a rolled-loop CuTe DSL + inline PTX FP8 Sparse MLA Decode Kernel.

Implements rolled-loop FP8 sparse MLA decode (top-2048,
pure FP8 E4M3 576 B KV rows = 512 latent NoPE + 64 RoPE, FP8 E4M3 query, lossless BF16
output), adapted and hardened for SGLang's `a8ac8659` runtime (`CUDA 13.0` / `ptxas 13.0.88`,
PTX ISA 9.0, `nvidia-cutlass-dsl[cu13]==4.8.0`):

Architecture highlights:
  - Grid `(S, rows, 1)`, cluster `(S, 1, 1)` where `S in {1, 2, 4}` (1 CTA per `(row, split)`).
  - Producer warps (3 warps): single bulk copy of the CTA's top-k index slice into SMEM
    (score-interleaved across splits via `ilv`), LSU `cp.async.cg.shared.global` 16 B gather
    (1 key/warp-instr NoPE with 128 B swizzle, 8 keys/warp-instr RoPE with 64 B swizzle,
    zero-fill for `-1` holes), plus 2-tile-ahead `prefetch.global.L2`.
  - MMA issuer warp (1 warp): paired `tcgen05.mma.cta_group::1.kind::f8f6f4` FP8 MMAs
    (`QK(2i)`, `QK(2i+1)`, `PV(2i)`, `PV(2i+1)`) with FP32 TMEM accumulation.
  - Softmax / epilogue warps (`4` warps for `H in {16, 32}`, `8` warps for `H=64`):
    post-hoc lazy-max softmax (`bar.red.or.pred`), `b8` (`2^8`-biased E4M3 P matching
    `trtllm-gen` numerics, event threshold `P > 448`), `cheap` moved-head mask + 8-head
    chunk O-rescale, `seed` DSMEM broadcast of split-0 tile-0 `max - 3.0` to peers,
    DSMEM `(m, l)` stats exchange + FP32 L2 split workspace merge -> BF16 `[rows, H, 512]`.
  - Rolled tile loops (`cutlass.range(..., unroll=1)`) keeping cubin compact for I-cache.
  - `PDL=0` by default (`use_pdl=False`) due to ~210 KB SMEM + 512 TMEM cols (1 CTA/SM).

CUDA 13.0 + `nvidia-cutlass-dsl` compatibility notes:
  1. All inline PTX is emitted via `@dsl_user_op` + `cutlass._mlir.dialects.llvm.inline_asm`
     (zero dependency on `cute.arch.inline_ptx`).
  2. TMA 2D descriptors use `cutlass.experimental.cuda.create_tensor_map_tiled` (proven on
     `nvidia-cutlass-dsl 4.8.0`) with automatic support for `create_tensor_map_tiled_from_view`
     when available; unused output `t_o` TensorMap is removed.
  3. `%clock64` and `%globaltimer` are emitted via inline PTX (zero dependency on
     `cute.arch.clock64` / `cute.arch.globaltimer`).
  4. `mbar_wait` / `mbar_wait_cluster` use LLVM `${:uid}` unique spin labels in inline PTX
     (safe under LLVM block cloning/unrolling, zero `cute.make_ptr` int-to-smem friction).
  5. `griddepcontrol_wait` / `griddepcontrol_launch_dependents` are const-expr gated on
     `self.use_pdl` so `PDL=0` emits zero PDL instructions.
"""

from __future__ import annotations

from functools import wraps
import math
import os
from typing import Optional

D_NOPE = 512
D_ROPE = 64
D_QK = 576
TOPK = 2048
TILE = 128
SLAB = TILE * 128          # 16384 B (128 keys x 128 B NoPE slab)
ROPE_SLAB = TILE * 64      # 8192 B (128 keys x 64 B RoPE slab)
KV_STAGE = 4 * SLAB + ROPE_SLAB  # 73728 B
NUM_STAGES = 2
TAU = 8.0
M_INIT = -1.0e30
LOG2_448 = math.log2(448.0)

MB_Q = 0
MB_KV_FULL = 1
MB_KV_EMPTY = 3
MB_S_FULL = 5
MB_S_EMPTY = 7
MB_P_FULL = 9
MB_P_EMPTY = 11
MB_O_FULL = 13
MB_RECV = 14
MB_IDX = 15
MB_SEED = 16  # (seed flag) split 0's tile-0 max published to cluster peers
NUM_MB = 17
SEED_D = 3.0  # seed = global tile-0 max - SEED_D (log2)
NEEDS_WS = True

# Default kernel flag set
DEFAULT_FLAGS = frozenset({"b8", "cheap", "ilv", "seed"})

# GB300 / B300 SMEM capacity limit (227 KiB = 232,448 B)
SMEM_LIMIT_BYTES = 232448
TMEM_LIMIT_COLS = 512
MAX_REGS_PER_SM = 65536


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


class Layout:
    """Pure-Python SMEM / TMEM / register / warp layout for `KmlaDecode(heads, splits)`.

    Importable and verifiable on CPU without CUDA or `nvidia-cutlass-dsl`.
    """

    def __init__(self, heads: int, splits: int) -> None:
        if heads not in (16, 32, 64):
            raise ValueError(f"Unsupported head count {heads}; expected 16, 32, or 64")
        if splits not in (1, 2, 4, 8) or 16 % splits != 0:
            raise ValueError(f"Unsupported split factor {splits}; must divide 16 with even T")
        self.N = n = heads
        self.S = splits
        self.T = 16 // splits
        if self.T % 2 != 0:
            raise ValueError(f"Paired-MMA tile count T={self.T} must be even (splits={splits})")
        self.SMW = 2 if n == 64 else 1  # softmax column groups
        self.HPT = n // self.SMW        # heads per softmax thread (16 for H=16, 32 for H=32/64)
        self.NSM = 4 * self.SMW         # softmax warps (4 for H=16/32, 8 for H=64)
        self.NPROD = 3                  # producer warps
        self.W_PROD = self.NSM
        self.W_MMA = self.NSM + self.NPROD
        self.NW = self.NSM + self.NPROD + 1
        assert self.NW % 4 == 0, self.NW
        self.THREADS = 32 * self.NW     # 256 (H=16/32) or 384 (H=64)
        self.SM_THREADS = 32 * self.NSM # 128 (H=16/32) or 256 (H=64)
        self.DPC = 512 // splits        # output dims merged per CTA
        self.q_slab = n * 128
        self.off_q = 0
        self.q_bytes = n * D_QK
        self.off_kv = _align(self.q_bytes, 1024)
        self.off_p = _align(self.off_kv + NUM_STAGES * KV_STAGE, 1024)
        self.p_bytes = TILE * n
        self.off_idx = _align(self.off_p + 2 * self.p_bytes, 1024)
        self.idx_bytes = self.T * TILE * 4
        self.off_red = _align(self.off_idx + self.idx_bytes, 1024)  # [2 groups][4 warps][64] f32
        self.off_m = self.off_red + 8 * 64 * 4
        self.off_nm = self.off_m + 64 * 4
        self.off_alpha = self.off_nm + 64 * 4
        self.off_flag = self.off_alpha + 64 * 4
        self.off_fac = self.off_flag + 16                           # [S][64] f32
        self.off_stats = _align(self.off_fac + max(splits, 1) * 64 * 4, 16)  # [S][64] x (m, l)
        self.off_seed = _align(self.off_stats + max(splits, 1) * 64 * 8, 16) # [64] f32 seed m
        self.off_mb = _align(self.off_seed + 64 * 4, 64)
        self.off_tslot = self.off_mb + NUM_MB * 8
        self.smem_bytes = _align(self.off_tslot + 16, 128) + 1024
        self.slot_bytes = self.DPC * n * 4  # [N][DPC] f32 peer partial in L2 workspace
        self.off_ostage = self.off_kv
        self.tm_s = 0
        self.tm_o = 2 * n
        cols = 6 * n
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.p_swz = {64: 4, 32: 6, 16: 0}[n]
        assert self.smem_bytes <= SMEM_LIMIT_BYTES, (
            f"SMEM overflow: {self.smem_bytes} > {SMEM_LIMIT_BYTES}"
        )
        assert self.tmem_cols <= TMEM_LIMIT_COLS, (
            f"TMEM overflow: {self.tmem_cols} > {TMEM_LIMIT_COLS}"
        )
        base = min(255, (MAX_REGS_PER_SM // self.THREADS) // 8 * 8)
        self.REG_LOW = 96
        freed = (self.NPROD + 1) * 32 * (base - self.REG_LOW)
        self.REG_HIGH = min(248, (base + freed // self.SM_THREADS) // 8 * 8)
        # Producer group assignment: groups of 8 keys, interleaved over producer warps
        self.NG = TILE // 8
        self.GPW = (self.NG + self.NPROD - 1) // self.NPROD


def idesc_f8(m: int, n: int, a_mn: int, b_mn: int) -> int:
    """`tcgen05.mma.kind::f8f6f4` instruction descriptor: F32 accumulate, E4M3 x E4M3."""
    d = 1 << 4  # c_format F32
    d |= (a_mn & 1) << 15
    d |= (b_mn & 1) << 16
    d |= ((n >> 3) & 0x3F) << 17
    d |= ((m >> 4) & 0x1F) << 24
    return d


# --------------------------------------------------------------------------------------
# Inline PTX registry & CUDA 13.0 (`ptxas 13.0.88`) + `nvidia-cutlass-dsl 4.8.0` emitter
# --------------------------------------------------------------------------------------

# Catalog of every PTX helper emitted by this kernel: (name, builder_fn, result_spec,
# has_side_effects, has_memory_clobber). Used both by the MLIR `llvm.inline_asm` emitter
# at GPU compile time and by static CPU audits.
_PTX_REGISTRY: list[tuple[str, object, object, bool, bool]] = []

_HAS_CUTLASS = False
_TENSOR_MAP_MODE = "unavailable"

try:
    import cuda.bindings.driver as cuda  # type: ignore
    import cutlass  # type: ignore
    import cutlass.cute as cute  # type: ignore
    from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64  # type: ignore
    from cutlass._mlir.dialects import llvm  # type: ignore
    from cutlass.cutlass_dsl import dsl_user_op  # type: ignore

    try:
        from cutlass.experimental.cuda.tensor_map import (  # type: ignore
            TensorMap,
            TensorMapSwizzle,
            create_tensor_map_tiled_from_view as _create_tmap_from_view,
        )

        _TENSOR_MAP_MODE = "from_view"
        _create_tmap_tiled = None
    except ImportError:
        from cutlass.experimental.cuda import (  # type: ignore
            TensorMap,
            TensorMapSwizzle,
            create_tensor_map_tiled as _create_tmap_tiled,
        )

        _TENSOR_MAP_MODE = "tiled"
        _create_tmap_from_view = None

    _HAS_CUTLASS = True
except ImportError:
    cuda = None
    cutlass = None
    cute = None
    llvm = None
    TensorMap = object
    TensorMapSwizzle = None
    _create_tmap_from_view = None
    _create_tmap_tiled = None

    class _DummyNum:
        def __init__(self, v=0):
            self.v = v

    Float32 = Int32 = Int64 = Uint8 = Uint32 = Uint64 = _DummyNum

    def dsl_user_op(fn):
        return fn


def _resolve_cutlass_types():
    return {
        "r": (Int32, Uint32),
        "l": (Int64, Uint64),
        "f": (Float32,),
    }


def _resolve_result_type(spec):
    if spec is None:
        return None
    mapping = {"f32": Float32, "i32": Int32, "i64": Int64}
    if isinstance(spec, str):
        return mapping[spec]
    return tuple(mapping[s] for s in spec)


def _operand_ir(kind: str, value, loc, ip):
    if hasattr(value, "toint"):
        value = value.toint(loc=loc, ip=ip)
    accepted = _resolve_cutlass_types()[kind]
    if not isinstance(value, accepted):
        value = accepted[0](value)
    return value.ir_value(loc=loc, ip=ip)


def _emit_llvm_ptx(code: str, constraints: str, operands: tuple, result_spec, side_effects: bool, loc, ip):
    kinds = [c for c in constraints.split(",") if c and c[0] not in "=~"]
    if len(kinds) != len(operands):
        raise ValueError(
            f"PTX asm operand count mismatch: {len(operands)} operands vs {kinds} ({code})"
        )
    values = [_operand_ir(k, v, loc, ip) for k, v in zip(kinds, operands)]
    result = _resolve_result_type(result_spec)
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([t.mlir_type for t in result])
    else:
        ir_type = result.mlir_type
    out = llvm.inline_asm(
        ir_type,
        values,
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            t(llvm.extractvalue(t.mlir_type, out, [i], loc=loc, ip=ip))
            for i, t in enumerate(result)
        )
    return result(out)


def _ptx_decorator(result_spec, side_effects: bool, clobber: bool):
    def wrap(fn):
        _PTX_REGISTRY.append((fn.__name__, fn, result_spec, side_effects, clobber))

        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res = rest[0] if rest else result_spec
            if clobber:
                constraints = f"{constraints},~{{memory}}" if constraints else "~{memory}"
            return _emit_llvm_ptx(code, constraints, tuple(operands), res, side_effects, loc, ip)

        op._ptx_builder = fn  # exposed for CPU static audit
        return op

    return wrap


def _ptx_op(result_spec=None):
    """Memory / synchronization / barrier / tcgen05 / TMA / cp.async PTX instruction."""
    return _ptx_decorator(result_spec, side_effects=True, clobber=True)


def _ptx_warp(result_spec=None):
    """Warp-collective PTX (`shfl.sync`, `vote.sync`): side-effectful, no memory clobber."""
    return _ptx_decorator(result_spec, side_effects=True, clobber=False)


def _ptx_arith(result_spec):
    """Pure arithmetic / conversion PTX: no side effects, no memory clobber."""
    return _ptx_decorator(result_spec, side_effects=False, clobber=False)


# --------------------------------------------------------------------------------------
# PTX helpers (32-bit shared addresses, 64-bit global addresses, LLVM inline_asm syntax)
# --------------------------------------------------------------------------------------

@_ptx_op()
def mbar_init(addr, count):
    return "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r", (Int32(addr), Int32(count))


@_ptx_op()
def mbar_arrive(addr):
    return "mbarrier.arrive.shared::cta.b64 _, [$0];", "r", (Int32(addr),)


@_ptx_op()
def mbar_arrive_tx(addr, nbytes):
    return (
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        (Int32(addr), Int32(nbytes)),
    )


@_ptx_op()
def mbar_wait(addr, phase):
    """Spin on `mbarrier.try_wait.parity.shared::cta.b64` using an LLVM `${:uid}` label."""
    code = (
        "{ .reg .pred p; KMLA_MBW_${:uid}: "
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; "
        "@!p bra KMLA_MBW_${:uid}; }"
    )
    return code, "r,r", (Int32(addr), Int32(phase))


@_ptx_op()
def mbar_wait_cluster(addr, phase):
    """Spin on `mbarrier.try_wait.parity.acquire.cluster` (pairs with remote release.cluster)."""
    code = (
        "{ .reg .pred p; KMLA_SEED_${:uid}: "
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; "
        "@!p bra KMLA_SEED_${:uid}; }"
    )
    return code, "r,r", (Int32(addr), Int32(phase))


@_ptx_op()
def mbar_arrive_remote_if(raddr, pred):
    code = (
        "{ .reg .pred p; setp.ne.b32 p, $1, 0; "
        "@p mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0]; }"
    )
    return code, "r,r", (Int32(raddr), Int32(pred))


@_ptx_op()
def fence_mbar_init():
    return "fence.mbarrier_init.release.cluster;", "", ()


@_ptx_op()
def fence_async_smem():
    return "fence.proxy.async.shared::cta;", "", ()


@_ptx_op()
def tc_fence_before():
    return "tcgen05.fence::before_thread_sync;", "", ()


@_ptx_op()
def tc_fence_after():
    return "tcgen05.fence::after_thread_sync;", "", ()


@_ptx_op()
def named_bar(bar_id, nthreads):
    return "bar.sync $0, $1;", "r,r", (Int32(bar_id), Int32(nthreads))


@_ptx_op("i32")
def bar_red_or(bar_id, nthreads, pred):
    """Barrier over `nthreads` with OR reduction of `pred` (Int32 0/1) -> Int32 0/1."""
    code = (
        "{ .reg .pred p, q; setp.ne.b32 p, $3, 0; "
        "bar.red.or.pred q, $1, $2, p; selp.b32 $0, 1, 0, q; }"
    )
    return code, "=r,r,r,r", (Int32(bar_id), Int32(nthreads), Int32(pred))


@_ptx_op()
def cluster_arrive():
    return "barrier.cluster.arrive.release.aligned;", "", ()


@_ptx_op()
def cluster_wait():
    return "barrier.cluster.wait.acquire.aligned;", "", ()


@_ptx_op("f32")
def ld_shared_f32(addr):
    return "ld.shared.f32 $0, [$1];", "=f,r", (Int32(addr),)


@_ptx_op(("f32", "f32", "f32", "f32"))
def ld_shared_v4f32(addr):
    return "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", (Int32(addr),)


@_ptx_op(("i32", "i32", "i32", "i32"))
def ld_shared_v4s32(addr):
    return "ld.shared.v4.s32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", (Int32(addr),)


@_ptx_op("i32")
def ld_shared_u32(addr):
    return "ld.shared.b32 $0, [$1];", "=r,r", (Int32(addr),)


@_ptx_op()
def st_shared_f32(addr, v):
    return "st.shared.f32 [$0], $1;", "r,f", (Int32(addr), Float32(v))


@_ptx_op()
def st_shared_u32(addr, v):
    return "st.shared.b32 [$0], $1;", "r,r", (Int32(addr), Int32(v))


@_ptx_op()
def st_shared_v4u32(addr, a, b, c, d):
    return (
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        (Int32(addr), Int32(a), Int32(b), Int32(c), Int32(d)),
    )


@_ptx_op()
def st_shared_f32_if(addr, v, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared.f32 [$0], $1; }"
    return code, "r,f,r", (Int32(addr), Float32(v), Int32(pred))


@_ptx_op()
def st_shared_u32_if(addr, v, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared.b32 [$0], $1; }"
    return code, "r,r,r", (Int32(addr), Int32(v), Int32(pred))


@_ptx_arith("i32")
def mapa(addr, rank):
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (Int32(addr), Int32(rank))


@_ptx_op()
def st_cluster_f32_if(raddr, v, pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.shared::cluster.f32 [$0], $1; }"
    return code, "r,f,r", (Int32(raddr), Float32(v), Int32(pred))


@_ptx_op()
def st_cluster_f32(raddr, v):
    return "st.shared::cluster.f32 [$0], $1;", "r,f", (Int32(raddr), Float32(v))


@_ptx_arith("f32")
def fmax(a, b):
    return "max.f32 $0, $1, $2;", "=f,f,f", (Float32(a), Float32(b))


@_ptx_arith("f32")
def ex2(x):
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@_ptx_arith("f32")
def rcp(x):
    return "rcp.approx.ftz.f32 $0, $1;", "=f,f", (Float32(x),)


@_ptx_arith("f32")
def p_of(s, c, nm, vf):
    """`vf ? exp2(s * c + nm) : 0` (one FFMA, one MUFU, one SEL)."""
    code = (
        "{ .reg .f32 t; .reg .pred v; "
        "fma.rn.ftz.f32 t, $1, $2, $3; ex2.approx.ftz.f32 t, t; "
        "setp.ne.b32 v, $4, 0; selp.f32 $0, t, 0f00000000, v; }"
    )
    return code, "=f,f,f,f,r", (Float32(s), Float32(c), Float32(nm), Int32(vf))


@_ptx_arith("i32")
def cvt_e4m3x4(a, b, c, d):
    """Four FP32 -> four E4M3 bytes packed little-endian (`a` lowest byte)."""
    code = (
        "{ .reg .b16 lo, hi; "
        "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
        "mov.b32 $0, {lo, hi}; }"
    )
    return code, "=r,f,f,f,f", (Float32(a), Float32(b), Float32(c), Float32(d))


@_ptx_arith("i32")
def cvt_bf16x2(a, b):
    """Two FP32 -> packed bf16x2 (`a` in the low half)."""
    return "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", (Float32(a), Float32(b))


@_ptx_warp("f32")
def shfl_bfly(v, off):
    return f"shfl.sync.bfly.b32 $0, $1, {int(off)}, 0x1f, 0xffffffff;", "=f,f", (Float32(v),)


@_ptx_warp("i32")
def ballot(pred):
    code = "{ .reg .pred p; setp.ne.b32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }"
    return code, "=r,r", (Int32(pred),)


# tcgen05 ------------------------------------------------------------------------------

@_ptx_op()
def tmem_alloc(slot_addr, ncols):
    code = (
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {int(ncols)};\n"
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
    )
    return code, "r", (Int32(slot_addr),)


@_ptx_op()
def tmem_dealloc(taddr, ncols):
    return f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {int(ncols)};", "r", (Int32(taddr),)


@_ptx_op()
def umma_f8(d_tmem, a_desc, b_desc, idesc, acc):
    code = (
        "{ .reg .pred p; setp.ne.b32 p, $4, 0; "
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [$0], $1, $2, $3, p; }"
    )
    return (
        code,
        "r,l,l,r,r",
        (Int32(d_tmem), Int64(a_desc), Int64(b_desc), Int32(idesc), Int32(acc)),
    )


@_ptx_op()
def umma_commit(mbar_addr):
    return (
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r",
        (Int32(mbar_addr),),
    )


@_ptx_op()
def _tmem_ld_raw(taddr, n):
    n = int(n)
    regs = ", ".join(f"${i}" for i in range(n))
    code = f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}];"
    constraints = ",".join(["=f"] * n + ["r"])
    return code, constraints, (Int32(taddr),), ("f32",) * n


def tmem_ld(taddr, n: int):
    out = _tmem_ld_raw(taddr, n)
    return list(out) if n > 1 else [out]


@_ptx_op()
def tmem_ld_wait():
    return "tcgen05.wait::ld.sync.aligned;", "", ()


@_ptx_op()
def tmem_st(taddr, vals):
    n = len(vals)
    regs = ", ".join(f"${i + 1}" for i in range(n))
    code = f"tcgen05.st.sync.aligned.32x32b.x{n}.b32 [$0], {{{regs}}};"
    constraints = ",".join(["r"] + ["f"] * n)
    return code, constraints, (Int32(taddr), *(Float32(v) for v in vals))


@_ptx_op()
def tmem_st_wait():
    return "tcgen05.wait::st.sync.aligned;", "", ()


def smem_desc(addr, lbo: int, sbo: int, swz: int):
    """tcgen05 SMEM matrix descriptor (version 1): start>>4 [0:14), LBO>>4 [16:30),
    SBO>>4 [32:46), version 1 [46:48), swizzle [61:64) (0 none, 2=128B, 4=64B, 6=32B)."""
    lo = ((Int32(addr) & Int32(0x3FFFF)) >> Int32(4)) | Int32((lbo >> 4) << 16)
    hi = (sbo >> 4) | (1 << 14) | (swz << 29)
    return (Int64(hi) << Int64(32)) | (Int64(lo) & Int64(0xFFFFFFFF))


# TMA / async copies / global memory / timers ------------------------------------------

@_ptx_op()
def tma_load_2d(dst, tmap_addr, c0, c1, mbar):
    code = (
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[$0], [$1, {$2, $3}], [$4];"
    )
    return code, "r,l,r,r,r", (Int32(dst), Int64(tmap_addr), Int32(c0), Int32(c1), Int32(mbar))


@_ptx_op()
def bulk_g2s(dst, src, nbytes, mbar):
    code = (
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[$0], [$1], $2, [$3];"
    )
    return code, "r,l,r,r", (Int32(dst), Int64(src), Int32(nbytes), Int32(mbar))


@_ptx_op()
def prefetch_tmap(tmap_addr):
    return "prefetch.tensormap [$0];", "l", (Int64(tmap_addr),)


@_ptx_op()
def cp_async16(dst, src, nbytes):
    return "cp.async.cg.shared.global [$0], [$1], 16, $2;", "r,l,r", (Int32(dst), Int64(src), Int32(nbytes))


@_ptx_op()
def cp_async_arrive_noinc(mbar):
    return "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r", (Int32(mbar),)


@_ptx_op(("f32", "f32", "f32", "f32"))
def ld_global_cg_v4f32(gaddr):
    return "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l", (Int64(gaddr),)


@_ptx_op()
def st_global_v4f32(gaddr, a, b, c, d):
    return (
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        (Int64(gaddr), Float32(a), Float32(b), Float32(c), Float32(d)),
    )


@_ptx_op()
def st_global_bf16x2_split(ga, gb, packed):
    code = (
        "{ .reg .b16 a, b; mov.b32 {a, b}, $2; "
        "st.global.b16 [$0], a; st.global.b16 [$1], b; }"
    )
    return code, "l,l,r", (Int64(ga), Int64(gb), Int32(packed))


@_ptx_op()
def prefetch_line_l2(gaddr):
    return "prefetch.global.L2 [$0];", "l", (Int64(gaddr),)


@_ptx_op("i64")
def read_clock64():
    return "mov.u64 $0, %clock64;", "=l", ()


@_ptx_op("i64")
def read_globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@_ptx_op()
def st_global_i64_if(gaddr, pred, val):
    code = "{ .reg .pred p; setp.ne.b32 p, $1, 0; @p st.global.b64 [$0], $2; }"
    return code, "l,r,l", (Int64(gaddr), Int32(pred), Int64(val))


@_ptx_op()
def st_global_v2i64_if(gaddr, pred, v0, v1):
    code = "{ .reg .pred p; setp.ne.b32 p, $1, 0; @p st.global.v2.u64 [$0], {$2, $3}; }"
    return code, "l,r,l,l", (Int64(gaddr), Int32(pred), Int64(v0), Int64(v1))


def stamp(gaddr, pred):
    """Debug: clock64 to a global int64 slot when `pred != 0`."""
    st_global_i64_if(gaddr, pred, read_clock64())


def stamp_gt(gaddr, pred):
    """Debug: `(globaltimer ns, clock64)` pair to two int64 slots."""
    st_global_v2i64_if(gaddr, pred, read_globaltimer(), read_clock64())


# --------------------------------------------------------------------------------------
# Warp-level reduction helpers
# --------------------------------------------------------------------------------------

def warp_transpose_reduce(vals, lane, op):
    v = list(vals)
    c = len(v)
    off = 16
    while c > 1 and off >= 1:
        half = c // 2
        upper = (lane & off) != 0
        nv = []
        for i in range(half):
            send = cutlass.select_(upper, v[i], v[i + half])
            keep = cutlass.select_(upper, v[i + half], v[i])
            nv.append(op(keep, shfl_bfly(send, off)))
        v = nv
        c = half
        off //= 2
    while off >= 1:
        v = [op(v[0], shfl_bfly(v[0], off))]
        off //= 2
    return v


def store_reduced(red_base, qd, lane, v, n: int):
    """Lane-owned reduced values -> `red[qd][h]` (64 f32 per warp row)."""
    if n >= 32:
        for i in range(n // 32):
            st_shared_f32(red_base + (qd * 64 + lane * (n // 32) + i) * 4, v[i])
    else:
        pred = Int32((lane % (32 // n)) == 0)
        addr = red_base + (qd * 64 + lane // (32 // n)) * 4
        st_shared_f32_if(addr, v[0], pred)


def load_f32_list(addr0, n: int):
    out = []
    for c4 in range(n // 4):
        out += list(ld_shared_v4f32(addr0 + c4 * 16))
    return out


def tree_max(vals):
    v = list(vals)
    while len(v) > 1:
        nv = [fmax(v[2 * i], v[2 * i + 1]) for i in range(len(v) // 2)]
        if len(v) % 2:
            nv.append(v[-1])
        v = nv
    return v[0]


def _make_q_tmaps(q, qrows, heads: int):
    """Construct 2D TMA descriptors for `q_nope` `[512, qrows]` and `q_rope` `[64, qrows]`.

    Uses `create_tensor_map_tiled_from_view` when available, otherwise falls back to
    `create_tensor_map_tiled` (verified on `nvidia-cutlass-dsl 4.8.0`).
    """
    if _TENSOR_MAP_MODE == "from_view":
        q_nope = cute.make_tensor(q.iterator, cute.make_layout((D_NOPE, qrows), stride=(1, D_QK)))
        q_rope = cute.make_tensor(
            q.iterator + D_NOPE, cute.make_layout((D_ROPE, qrows), stride=(1, D_QK))
        )
        t_q = _create_tmap_from_view(q_nope, box_dims=(128, heads), swizzle=TensorMapSwizzle.s128b)
        t_qr = _create_tmap_from_view(q_rope, box_dims=(64, heads), swizzle=TensorMapSwizzle.s64b)
        return t_q, t_qr
    if _TENSOR_MAP_MODE == "tiled":
        q_ptr = q.iterator.toint()
        # `create_tensor_map_tiled` takes `global_strides` in 16-byte units (D_QK = 576 B -> 36).
        t_q = _create_tmap_tiled(
            q_ptr,
            Uint8,
            [D_NOPE, qrows],
            [D_QK // 16],
            [128, heads],
            swizzle=TensorMapSwizzle.s128b,
        )
        t_qr = _create_tmap_tiled(
            q_ptr + Int64(D_NOPE),
            Uint8,
            [D_ROPE, qrows],
            [D_QK // 16],
            [64, heads],
            swizzle=TensorMapSwizzle.s64b,
        )
        return t_q, t_qr
    raise RuntimeError(
        "nvidia-cutlass-dsl (>= 4.8.0) with cutlass.experimental.cuda.TensorMap is required"
    )


# --------------------------------------------------------------------------------------
# KmlaDecode kernel class
# --------------------------------------------------------------------------------------

if _HAS_CUTLASS:

    class KmlaDecode:
        """SM103a / SM100a rolled-loop FP8 Sparse MLA Decode kernel."""

        def __init__(
            self,
            heads: int,
            splits: int,
            topk: int = TOPK,
            stamps: bool = False,
            use_pdl: bool = False,
            flags: Optional[set[str] | frozenset[str]] = None,
        ) -> None:
            if topk != TOPK:
                raise ValueError(f"KmlaDecode requires topk == {TOPK}, got {topk}")
            self.L = Layout(heads, splits)
            self.K = topk
            self.stamps = bool(stamps)
            self.use_pdl = bool(use_pdl)
            extra = {x.strip() for x in os.environ.get("KMLA_V", "").split(",") if x.strip()}
            base_flags = set(DEFAULT_FLAGS) if flags is None else set(flags)
            self.V = base_flags | extra
            reg_override = os.environ.get("KMLA_REG", "").strip()
            if reg_override.startswith("rl"):
                lo, hi = (int(x) for x in reg_override[2:].split("/"))
                self.L.REG_LOW, self.L.REG_HIGH = lo, hi

        @cute.jit
        def __call__(
            self,
            kv: cute.Tensor,
            q: cute.Tensor,
            idx: cute.Tensor,
            out: cute.Tensor,
            ws: cute.Tensor,
            scale_log2: Float32,
            out_scale: Float32,
            stamps: cute.Tensor,
            stream: cuda.CUstream,
        ):
            L = self.L
            nrows = kv.shape[0]
            qrows = q.shape[0]
            R = idx.shape[0]
            kv_nope = cute.make_tensor(
                kv.iterator, cute.make_layout((D_NOPE, nrows), stride=(1, D_QK))
            )
            t_q, t_qr = _make_q_tmaps(q, qrows, L.N)
            pdl_on = self.use_pdl and ("nopdl" not in self.V)
            self.kernel(
                kv_nope,
                t_q,
                t_qr,
                out,
                idx,
                ws,
                scale_log2,
                out_scale,
                stamps,
            ).launch(
                grid=[L.S, R, 1],
                block=[L.THREADS, 1, 1],
                cluster=[1 if "nocluster" in self.V else L.S, 1, 1],
                smem=L.smem_bytes,
                stream=stream,
                use_pdl=pdl_on,
            )

        @cute.kernel
        def kernel(
            self,
            kv: cute.Tensor,
            t_q: cutlass.GridConstant[TensorMap],
            t_qr: cutlass.GridConstant[TensorMap],
            t_o_out: cute.Tensor,
            idx: cute.Tensor,
            ws: cute.Tensor,
            scale_log2: Float32,
            out_scale: Float32,
            stamps: cute.Tensor,
        ):
            L = self.L
            N = L.N
            S = L.S
            T = L.T
            HPT = L.HPT
            DPC = L.DPC
            PDL_ON = self.use_pdl and ("nopdl" not in self.V)
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            split = cute.arch.block_idx()[0]
            row = cute.arch.block_idx()[1]

            base_ptr = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
            sbase = (base_ptr.toint() + Int32(1023)) & Int32(-1024)
            s_q = sbase + L.off_q
            s_kv = sbase + L.off_kv
            s_p = sbase + L.off_p
            s_idx = sbase + L.off_idx
            s_red = sbase + L.off_red
            s_m = sbase + L.off_m
            s_nm = sbase + L.off_nm
            s_alpha = sbase + L.off_alpha
            s_fac = sbase + L.off_fac
            s_stats = sbase + L.off_stats
            s_mb = sbase + L.off_mb
            s_tslot = sbase + L.off_tslot

            kv_base = kv.iterator.toint()
            idx_base = idx.iterator.toint()
            a_q = t_q.get_ptr().toint()
            a_qr = t_qr.get_ptr().toint()
            SREC = self.stamps
            st_on = Int32(0)
            st_base = Int64(0)
            sp_base = Int64(0)
            if cutlass.const_expr(SREC):
                st_on = Int32(row < 2)
                st_base = stamps.iterator.toint() + Int64(row * S + split) * Int64(256 * 8)
                sp_base = stamps.iterator.toint() + Int64(2 * S + row * S + split) * Int64(256 * 8)
                stamp_gt(st_base + 240 * 8, st_on * Int32((warp == 0) & (lane == 0)))
                stamp_gt(sp_base, Int32((warp == 0) & (lane == 0)))

            # ---------------- setup (before optional PDL wait) ----------------
            if cutlass.const_expr("empty" in self.V):
                if cutlass.const_expr(PDL_ON):
                    cute.arch.griddepcontrol_wait()
                    cute.arch.griddepcontrol_launch_dependents()
                return
            if warp == L.W_MMA:
                if lane == 0:
                    mbar_init(s_mb + MB_Q * 8, 1)
                    mbar_init(s_mb + MB_IDX * 8, 1)
                    for st in cutlass.range_constexpr(NUM_STAGES):
                        mbar_init(s_mb + (MB_KV_FULL + st) * 8, 32 * L.NPROD)
                        mbar_init(s_mb + (MB_KV_EMPTY + st) * 8, 1)
                        mbar_init(s_mb + (MB_S_FULL + st) * 8, 1)
                        mbar_init(s_mb + (MB_S_EMPTY + st) * 8, L.SM_THREADS)
                        mbar_init(s_mb + (MB_P_FULL + st) * 8, L.SM_THREADS)
                        mbar_init(s_mb + (MB_P_EMPTY + st) * 8, 1)
                    mbar_init(s_mb + MB_O_FULL * 8, 1)
                    mbar_init(s_mb + MB_RECV * 8, 1)
                    mbar_init(s_mb + MB_SEED * 8, N)
                    fence_mbar_init()
                    prefetch_tmap(a_q)
                    prefetch_tmap(a_qr)
                tmem_alloc(s_tslot, L.tmem_cols)
            if warp < L.NSM:
                # Running max state per head: m = M_INIT (finite; first valid P -> exceed path)
                if warp < 2:
                    st_shared_f32(s_m + (warp * 32 + lane) * 4, Float32(M_INIT))
                    st_shared_f32(
                        s_nm + (warp * 32 + lane) * 4,
                        Float32((8.0 if "b8" in self.V else 0.0) - M_INIT),
                    )
            if cutlass.const_expr(L.S > 1):
                cluster_arrive()  # phase 0
            tc_fence_before()
            named_bar(15, L.THREADS)
            tc_fence_after()
            tbase = ld_shared_u32(s_tslot)
            if cutlass.const_expr(PDL_ON):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(SREC):
                stamp_gt(sp_base + 32, Int32((warp == 0) & (lane == 0)))
            kbase = split * Int32(T * TILE)
            row_idx = idx_base + Int64(row) * Int64(idx.layout.stride[0]) * 4

            if warp >= L.W_PROD and warp < L.W_MMA:
                # ---------------- producers: LSU gather, one key per NoPE warp-instr ----------------
                cute.arch.setmaxregister_decrease(L.REG_LOW)
                pw = warp - L.W_PROD
                if cutlass.const_expr(SREC):
                    stamp(st_base + 0 * 8, st_on * Int32((lane == 0) & (pw == 0)))
                if pw == 0:
                    if lane == 0:
                        mbar_arrive_tx(s_mb + MB_IDX * 8, L.idx_bytes)
                        if cutlass.const_expr("ilv" in self.V):
                            # Interleaved splits: tile t of split s = global tile t * S + s
                            for t in cutlass.range_constexpr(T):
                                bulk_g2s(
                                    s_idx + t * (TILE * 4),
                                    row_idx + Int64((t * S + split) * TILE) * 4,
                                    TILE * 4,
                                    s_mb + MB_IDX * 8,
                                )
                        else:
                            bulk_g2s(
                                s_idx,
                                row_idx + Int64(kbase) * 4,
                                L.idx_bytes,
                                s_mb + MB_IDX * 8,
                            )
                        mbar_arrive_tx(s_mb + MB_Q * 8, N * D_QK)
                        for sl in cutlass.range_constexpr(4):
                            tma_load_2d(
                                s_q + sl * L.q_slab,
                                a_q,
                                sl * 128,
                                row * N,
                                s_mb + MB_Q * 8,
                            )
                        tma_load_2d(
                            s_q + 4 * L.q_slab,
                            a_qr,
                            0,
                            row * N,
                            s_mb + MB_Q * 8,
                        )
                # Per-lane constants
                kvl = kv_base + Int64(lane * 16)
                kvr = kv_base + Int64(D_NOPE + (lane & 3) * 16)
                ED = []
                for r in cutlass.range_constexpr(8):
                    ED.append(Int32(r * 128) + (lane >> 3) * SLAB + (((lane & 7) ^ r) << 4))
                kr = lane >> 2
                DR = Int32(4 * SLAB) + kr * 64 + (((lane & 3) ^ ((kr >> 1) & 3)) << 4)
                pf_off = Int64((lane >> 3) * 128)
                mbar_wait(s_mb + MB_IDX * 8, 0)
                if cutlass.const_expr(SREC):
                    stamp(st_base + 34 * 8, st_on * Int32((lane == 0) & (pw == 0)))
                for j in cutlass.range(0, T, 1, unroll=1):
                    st = j & 1
                    if j >= NUM_STAGES:
                        mbar_wait(s_mb + (MB_KV_EMPTY + st) * 8, ((j >> 1) - 1) & 1)
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((1 + 2 * j) * 8),
                            st_on * Int32((lane == 0) & (pw == 0)),
                        )
                    stage = s_kv + st * KV_STAGE
                    for gi in cutlass.range_constexpr(L.GPW):
                        g = pw + Int32(gi * L.NPROD)
                        if g < L.NG:
                            ia = ld_shared_v4s32(s_idx + (j * TILE + g * 8) * 4)
                            ib = ld_shared_v4s32(s_idx + (j * TILE + g * 8 + 4) * 4)
                            ir = ld_shared_u32(s_idx + (j * TILE + g * 8 + kr) * 4)
                            gb = stage + g * 1024
                            for r in cutlass.range_constexpr(8):
                                ix = ia[r] if r < 4 else ib[r - 4]
                                ok = ix >= 0
                                src = kvl + Int64(cutlass.select_(ok, ix, Int32(0))) * Int64(D_QK)
                                cp_async16(
                                    gb + ED[r],
                                    src,
                                    cutlass.select_(ok, Int32(16), Int32(0)),
                                )
                            okr = ir >= 0
                            srcr = kvr + Int64(cutlass.select_(okr, ir, Int32(0))) * Int64(D_QK)
                            cp_async16(
                                stage + g * 512 + DR,
                                srcr,
                                cutlass.select_(okr, Int32(16), Int32(0)),
                            )
                    cp_async_arrive_noinc(s_mb + (MB_KV_FULL + st) * 8)
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((2 + 2 * j) * 8),
                            st_on * Int32((lane == 0) & (pw == 0)),
                        )
                    # Idle window: prefetch the next tile pair (2 tiles ahead) into L2
                    if cutlass.const_expr("nopf" not in self.V):
                        if (j & 1) == 1:
                            for dj in cutlass.range_constexpr(2):
                                jn = j + 1 + dj
                                if jn < T:
                                    for gi in cutlass.range_constexpr(L.GPW):
                                        g = pw + Int32(gi * L.NPROD)
                                        if g < L.NG:
                                            ip = ld_shared_u32(
                                                s_idx + (jn * TILE + g * 8 + (lane & 7)) * 4
                                            )
                                            if ip >= 0:
                                                pa = kv_base + Int64(ip) * Int64(D_QK)
                                                prefetch_line_l2(pa + pf_off)
                                                if lane < 8:
                                                    prefetch_line_l2(pa + Int64(512))
                if cutlass.const_expr(S > 1):
                    cluster_wait()
                    cluster_arrive()
                    cluster_wait()
            elif warp == L.W_MMA:
                # ---------------- MMA issuer: QK(2i), QK(2i+1), PV(2i), PV(2i+1) ----------------
                cute.arch.setmaxregister_decrease(L.REG_LOW)
                id_qk = idesc_f8(128, N, 0, 0)
                id_pv = idesc_f8(128, N, 1, 1)
                dq = smem_desc(s_q, 16, 1024, 2)
                dqr = smem_desc(s_q + 4 * L.q_slab, 16, 512, 4)
                mbar_wait(s_mb + MB_Q * 8, 0)
                if cutlass.const_expr(SREC):
                    stamp(st_base + 64 * 8, st_on * Int32(lane == 0))
                for i in cutlass.range(0, T // 2, 1, unroll=1):
                    for u in cutlass.range_constexpr(2):
                        j = 2 * i + u
                        st = u
                        mbar_wait(s_mb + (MB_KV_FULL + st) * 8, i & 1)
                        if i >= 1:
                            mbar_wait(s_mb + (MB_S_EMPTY + st) * 8, (i - 1) & 1)
                        if cutlass.const_expr(SREC):
                            stamp(st_base + Int64((65 + 4 * j) * 8), st_on * Int32(lane == 0))
                        fence_async_smem()
                        tc_fence_after()
                        if lane == 0:
                            dk = smem_desc(s_kv + st * KV_STAGE, 16, 1024, 2)
                            dkr = smem_desc(s_kv + st * KV_STAGE + 4 * SLAB, 16, 512, 4)
                            d_s = tbase + Int32(L.tm_s + st * N)
                            for sl in cutlass.range_constexpr(4):
                                for k in cutlass.range_constexpr(4):
                                    umma_f8(
                                        d_s,
                                        dk + Int64((sl * SLAB + k * 32) >> 4),
                                        dq + Int64((sl * L.q_slab + k * 32) >> 4),
                                        id_qk,
                                        1 if (sl + k) > 0 else 0,
                                    )
                            for k in cutlass.range_constexpr(2):
                                umma_f8(
                                    d_s,
                                    dkr + Int64((k * 32) >> 4),
                                    dqr + Int64((k * 32) >> 4),
                                    id_qk,
                                    1,
                                )
                            umma_commit(s_mb + (MB_S_FULL + st) * 8)
                    for u in cutlass.range_constexpr(2):
                        jp = 2 * i + u
                        stp = u
                        mbar_wait(s_mb + (MB_P_FULL + stp) * 8, i & 1)
                        if cutlass.const_expr(SREC):
                            stamp(st_base + Int64((66 + 4 * jp) * 8), st_on * Int32(lane == 0))
                        tc_fence_after()
                        if lane == 0:
                            dv = smem_desc(s_kv + stp * KV_STAGE, SLAB, 1024, 2)
                            if cutlass.const_expr(N == 16):
                                dp = smem_desc(s_p + stp * L.p_bytes, 128, 128, 0)
                            else:
                                dp = smem_desc(s_p + stp * L.p_bytes, 8192, 8 * N, L.p_swz)
                            for blk in cutlass.range_constexpr(4):
                                d_o = tbase + Int32(L.tm_o + blk * N)
                                for k in cutlass.range_constexpr(4):
                                    pstep = (k * 512) if N == 16 else (k * 32 * N)
                                    acc = Int32(1) if (u + k) > 0 else Int32(i > 0)
                                    umma_f8(
                                        d_o,
                                        dv + Int64((blk * SLAB + k * 4096) >> 4),
                                        dp + Int64(pstep >> 4),
                                        id_pv,
                                        acc,
                                    )
                            umma_commit(s_mb + (MB_KV_EMPTY + stp) * 8)
                            umma_commit(s_mb + (MB_P_EMPTY + stp) * 8)
                            if cutlass.const_expr(u == 1):
                                if i == T // 2 - 1:
                                    umma_commit(s_mb + MB_O_FULL * 8)
                if cutlass.const_expr(PDL_ON):
                    cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(S > 1):
                    cluster_wait()
                    cluster_arrive()
                    cluster_wait()
            else:
                # ---------------- softmax / split merge / BF16 epilogue ----------------
                cute.arch.setmaxregister_increase(L.REG_HIGH)
                qd = warp % 4
                cg = warp // 4  # column group
                h0 = cg * HPT
                gt = qd * 32 + lane  # group-local thread = key within tile
                key = gt
                bar_g = 1 + cg
                red = s_red + cg * (4 * 64 * 4)
                lane_off = Int32(qd * 32) << 16
                mbar_wait(s_mb + MB_IDX * 8, 0)
                lsum = [Float32(0.0)] * HPT
                CHEAP = "cheap" in self.V
                SEED = ("seed" in self.V) and (L.S > 1)
                assert not SEED or (CHEAP and "ilv" in self.V)
                s_seed = sbase + L.off_seed
                s_flg = sbase + L.off_flag + cg * 8
                BIAS = 8.0 if cutlass.const_expr("b8" in self.V) else 0.0
                TAU_X = (LOG2_448 - BIAS) if cutlass.const_expr("b8" in self.V) else TAU
                P_THR = 448.0 if cutlass.const_expr("b8" in self.V) else (2.0**TAU)
                for j in cutlass.range(0, T, 1, unroll=1):
                    st = j & 1
                    mbar_wait(s_mb + (MB_S_FULL + st) * 8, (j >> 1) & 1)
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((128 + 6 * j) * 8),
                            st_on * Int32(gt == 0) * Int32(cg == 0),
                        )
                    tc_fence_after()
                    s_raw = tmem_ld(tbase + lane_off + Int32(L.tm_s) + st * N + h0, HPT)
                    tmem_ld_wait()
                    tc_fence_before()
                    mbar_arrive(s_mb + (MB_S_EMPTY + st) * 8)
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((129 + 6 * j) * 8),
                            st_on * Int32(gt == 0) * Int32(cg == 0),
                        )
                    vf = Int32(ld_shared_u32(s_idx + (j * TILE + key) * 4) >= 0)
                    nm = load_f32_list(s_nm + h0 * 4, HPT)
                    p = [p_of(s_raw[i], scale_log2, nm[i], vf) for i in range(HPT)]
                    pm = tree_max(p)
                    exc = bar_red_or(bar_g, 128, Int32(pm > Float32(P_THR)) | Int32(j == 0))
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((130 + 6 * j) * 8),
                            st_on * Int32(gt == 0) * Int32(cg == 0),
                        )
                    if cutlass.const_expr("noslow" in self.V):
                        exc = Int32(0) | Int32(j == 0)
                    if cutlass.const_expr("allslow" in self.V):
                        exc = Int32(1)
                    if exc != 0:
                        xm = [
                            cutlass.select_(vf != 0, x * scale_log2, Float32(-math.inf))
                            for x in s_raw
                        ]
                        v = warp_transpose_reduce(xm, lane, fmax)
                        store_reduced(red, qd, lane, v, HPT)
                        named_bar(bar_g, 128)
                        if cutlass.const_expr(SEED):
                            if (j == 0) & (split == 0):
                                cluster_wait()  # phase 0: peers' mbarriers initialized
                        if cutlass.const_expr(CHEAP):
                            if qd == 0:
                                act = Int32(lane < HPT)
                                hl = cutlass.select_(lane < HPT, lane, Int32(0))
                                h = h0 + hl
                                tmax = fmax(
                                    fmax(
                                        ld_shared_f32(red + hl * 4),
                                        ld_shared_f32(red + (64 + hl) * 4),
                                    ),
                                    fmax(
                                        ld_shared_f32(red + (128 + hl) * 4),
                                        ld_shared_f32(red + (192 + hl) * 4),
                                    ),
                                )
                                mo = ld_shared_f32(s_m + h * 4)
                                if cutlass.const_expr(SEED):
                                    if j == 0:
                                        if split == 0:
                                            for c2 in cutlass.range_constexpr(1, S):
                                                st_cluster_f32_if(
                                                    mapa(s_seed + h * 4, c2),
                                                    tmax - Float32(SEED_D),
                                                    act,
                                                )
                                                mbar_arrive_remote_if(
                                                    mapa(s_mb + MB_SEED * 8, c2), act
                                                )
                                        else:
                                            if lane < HPT:
                                                mbar_wait_cluster(s_mb + MB_SEED * 8, 0)
                                                mo = fmax(mo, ld_shared_f32(s_seed + h * 4))
                                upd = act * Int32(tmax > mo + Float32(TAU_X))
                                big = upd * Int32((tmax - mo) > Float32(100.0))
                                mn = cutlass.select_(upd != 0, tmax, mo)
                                st_shared_f32_if(s_m + h * 4, mn, act)
                                st_shared_f32_if(s_nm + h * 4, Float32(BIAS) - mn, act)
                                st_shared_f32_if(
                                    s_alpha + h * 4,
                                    cutlass.select_(upd != 0, ex2(mo - mn), Float32(1.0)),
                                    act,
                                )
                                mkm = ballot(upd)
                                bgm = ballot(big)
                                st_shared_u32_if(s_flg, mkm, Int32(lane == 0))
                                st_shared_u32_if(s_flg + 4, bgm, Int32(lane == 0))
                        else:
                            if gt < HPT:
                                h = h0 + gt
                                tmax = fmax(
                                    fmax(
                                        ld_shared_f32(red + gt * 4),
                                        ld_shared_f32(red + (64 + gt) * 4),
                                    ),
                                    fmax(
                                        ld_shared_f32(red + (128 + gt) * 4),
                                        ld_shared_f32(red + (192 + gt) * 4),
                                    ),
                                )
                                mo = ld_shared_f32(s_m + h * 4)
                                upd = tmax > mo + Float32(TAU_X)
                                mn = cutlass.select_(upd, tmax, mo)
                                st_shared_f32(s_m + h * 4, mn)
                                st_shared_f32(s_nm + h * 4, Float32(BIAS) - mn)
                                st_shared_f32(
                                    s_alpha + h * 4,
                                    cutlass.select_(upd, ex2(mo - mn), Float32(1.0)),
                                )
                        named_bar(bar_g, 128)
                        mask = Int32(-1)
                        if cutlass.const_expr(CHEAP):
                            mask = ld_shared_u32(s_flg)
                            if (ld_shared_u32(s_flg + 4) == 0) & (j > 0):
                                pn = []
                                for c4 in cutlass.range_constexpr(HPT // 4):
                                    a4 = ld_shared_v4f32(s_alpha + h0 * 4 + c4 * 16)
                                    for i in cutlass.range_constexpr(4):
                                        pn.append(p[4 * c4 + i] * a4[i])
                                p = pn
                            else:
                                pn = []
                                for c4 in cutlass.range_constexpr(HPT // 4):
                                    n4 = ld_shared_v4f32(s_nm + h0 * 4 + c4 * 16)
                                    for i in cutlass.range_constexpr(4):
                                        pn.append(p_of(s_raw[4 * c4 + i], scale_log2, n4[i], vf))
                                p = pn
                        else:
                            pn = []
                            for c4 in cutlass.range_constexpr(HPT // 4):
                                n4 = ld_shared_v4f32(s_nm + h0 * 4 + c4 * 16)
                                for i in cutlass.range_constexpr(4):
                                    pn.append(p_of(s_raw[4 * c4 + i], scale_log2, n4[i], vf))
                            p = pn
                        ln = []
                        for c4 in cutlass.range_constexpr(HPT // 4):
                            a4 = ld_shared_v4f32(s_alpha + h0 * 4 + c4 * 16)
                            for i in cutlass.range_constexpr(4):
                                ln.append(lsum[4 * c4 + i] * a4[i])
                        lsum = ln
                        if cutlass.const_expr("noresc" not in self.V and not CHEAP):
                            if j > 0:
                                mbar_wait(
                                    s_mb + (MB_P_EMPTY + ((j - 1) & 1)) * 8,
                                    ((j - 1) >> 1) & 1,
                                )
                                tc_fence_after()
                                for blk in cutlass.range_constexpr(4):
                                    for hh in cutlass.range_constexpr(HPT // 16):
                                        ta = tbase + lane_off + Int32(L.tm_o + blk * N) + h0 + hh * 16
                                        o = tmem_ld(ta, 16)
                                        al = load_f32_list(s_alpha + (h0 + hh * 16) * 4, 16)
                                        tmem_ld_wait()
                                        tmem_st(ta, [o[i] * al[i] for i in range(16)])
                                tmem_st_wait()
                        if cutlass.const_expr("noresc" not in self.V and CHEAP):
                            if (j > 0) & (mask != 0):
                                mbar_wait(
                                    s_mb + (MB_P_EMPTY + ((j - 1) & 1)) * 8,
                                    ((j - 1) >> 1) & 1,
                                )
                                tc_fence_after()
                                for sc in cutlass.range_constexpr(HPT // 8):
                                    if (mask >> Int32(8 * sc)) & Int32(0xFF) != 0:
                                        o = []
                                        for blk in cutlass.range_constexpr(4):
                                            o += tmem_ld(
                                                tbase
                                                + lane_off
                                                + Int32(L.tm_o + blk * N)
                                                + h0
                                                + 8 * sc,
                                                8,
                                            )
                                        tmem_ld_wait()
                                        a8 = load_f32_list(s_alpha + (h0 + 8 * sc) * 4, 8)
                                        for blk in cutlass.range_constexpr(4):
                                            tmem_st(
                                                tbase
                                                + lane_off
                                                + Int32(L.tm_o + blk * N)
                                                + h0
                                                + 8 * sc,
                                                [o[8 * blk + i] * a8[i] for i in range(8)],
                                            )
                                tmem_st_wait()
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((131 + 6 * j) * 8),
                            st_on * Int32(gt == 0) * Int32(cg == 0),
                        )
                    lsum = [lsum[i] + p[i] for i in range(HPT)]
                    words = [
                        cvt_e4m3x4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3])
                        for c in range(HPT // 4)
                    ]
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((132 + 6 * j) * 8),
                            st_on * Int32(gt == 0) * Int32(cg == 0),
                        )
                    if j >= 2:
                        mbar_wait(s_mb + (MB_P_EMPTY + st) * 8, ((j >> 1) - 1) & 1)
                    pb = s_p + st * L.p_bytes
                    if cutlass.const_expr(N == 16):
                        st_shared_v4u32(
                            pb + (key // 8) * 128 + (key % 8) * 16,
                            words[0],
                            words[1],
                            words[2],
                            words[3],
                        )
                    else:
                        rr = key % 8
                        for c4 in cutlass.range_constexpr(HPT // 16):
                            cc = cg * (HPT // 16) + c4
                            if cutlass.const_expr(N == 64):
                                chunk = Int32(cc) ^ ((rr >> 1) & 3)
                            else:
                                chunk = Int32(cc) ^ ((rr >> 2) & 1)
                            st_shared_v4u32(
                                pb + (key // 8) * (8 * N) + rr * N + chunk * 16,
                                words[4 * c4],
                                words[4 * c4 + 1],
                                words[4 * c4 + 2],
                                words[4 * c4 + 3],
                            )
                    fence_async_smem()
                    tc_fence_before()
                    mbar_arrive(s_mb + (MB_P_FULL + st) * 8)
                    if cutlass.const_expr(SREC):
                        stamp(
                            st_base + Int64((133 + 6 * j) * 8),
                            st_on * Int32(gt == 0) * Int32(cg == 0),
                        )
                # ---- epilogue: row sums, stats via DSMEM, L2 split merge, BF16 out ----
                v = warp_transpose_reduce(lsum, lane, lambda a, b: a + b)
                store_reduced(red, qd, lane, v, HPT)
                named_bar(bar_g, 128)
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(SEED):
                        if split != 0:
                            cluster_wait()  # phase 0 (split 0 waited at tile 0)
                    else:
                        cluster_wait()  # phase 0: every peer started
                if gt < HPT:
                    h = h0 + gt
                    lh = (
                        ld_shared_f32(red + gt * 4) + ld_shared_f32(red + (64 + gt) * 4)
                    ) + (
                        ld_shared_f32(red + (128 + gt) * 4)
                        + ld_shared_f32(red + (192 + gt) * 4)
                    )
                    mh = ld_shared_f32(s_m + h * 4)
                    if cutlass.const_expr(S > 1):
                        for c2 in cutlass.range_constexpr(S):
                            ra = mapa(s_stats + (split * 64 + h) * 8, c2)
                            st_cluster_f32(ra, mh)
                            st_cluster_f32(ra + 4, lh)
                    else:
                        st_shared_f32(s_stats + h * 8, mh)
                        st_shared_f32(s_stats + h * 8 + 4, lh)
                mbar_wait(s_mb + MB_O_FULL * 8, 0)
                tc_fence_after()
                if cutlass.const_expr(SREC):
                    stamp(st_base + 224 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                ws_base = ws.iterator.toint()
                if cutlass.const_expr(S > 1):
                    for blk in cutlass.range_constexpr(4):
                        dim = Int32(blk * 128) + key
                        owner = dim // DPC
                        if owner != split:
                            o = tmem_ld(tbase + lane_off + Int32(L.tm_o + blk * N) + h0, HPT)
                            tmem_ld_wait()
                            slot = cutlass.select_(split < owner, split, split - 1)
                            wa = ws_base + (
                                Int64(((row * S + owner) * (S - 1) + slot) * N + h0) * Int64(DPC)
                                + Int64(dim - owner * DPC) * 4
                            ) * 4
                            for c in cutlass.range_constexpr(HPT // 4):
                                st_global_v4f32(
                                    wa + c * (DPC * 16),
                                    o[4 * c],
                                    o[4 * c + 1],
                                    o[4 * c + 2],
                                    o[4 * c + 3],
                                )
                    if cutlass.const_expr(SREC):
                        stamp(st_base + 228 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                    cluster_arrive()
                    cluster_wait()  # phase 1: peers' stats (DSMEM) and partials (L2) visible
                else:
                    named_bar(bar_g, 128)
                if cutlass.const_expr(SREC):
                    stamp(st_base + 225 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                if gt < HPT:
                    h = h0 + gt
                    mm = Float32(-math.inf)
                    for c2 in cutlass.range_constexpr(S):
                        mm = fmax(mm, ld_shared_f32(s_stats + (c2 * 64 + h) * 8))
                    tot = Float32(0.0)
                    for c2 in cutlass.range_constexpr(S):
                        w = ex2(ld_shared_f32(s_stats + (c2 * 64 + h) * 8) - mm)
                        tot = tot + w * ld_shared_f32(s_stats + (c2 * 64 + h) * 8 + 4)
                    inv = cutlass.select_(
                        tot > Float32(0.0), rcp(tot) * out_scale, Float32(0.0)
                    )
                    for c2 in cutlass.range_constexpr(S):
                        w = ex2(ld_shared_f32(s_stats + (c2 * 64 + h) * 8) - mm)
                        st_shared_f32(s_fac + (c2 * 64 + h) * 4, w * inv)
                named_bar(bar_g, 128)
                if cutlass.const_expr(SREC):
                    stamp(st_base + 226 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                out_base = t_o_out.iterator.toint()
                fo = load_f32_list(s_fac + (split * 64 + h0) * 4, HPT)
                for blk in cutlass.range_constexpr(4):
                    dim = Int32(blk * 128) + key
                    owner = dim // DPC
                    if owner == split:
                        dl = dim - split * DPC
                        pv = []
                        for sl in cutlass.range_constexpr(S - 1):
                            wa = ws_base + (
                                Int64(((row * S + split) * (S - 1) + sl) * N + h0) * Int64(DPC)
                                + Int64(dl) * 4
                            ) * 4
                            for c in cutlass.range_constexpr(HPT // 4):
                                pv += list(ld_global_cg_v4f32(wa + c * (DPC * 16)))
                        o = tmem_ld(tbase + lane_off + Int32(L.tm_o + blk * N) + h0, HPT)
                        tmem_ld_wait()
                        acc = [o[i] * fo[i] for i in range(HPT)]
                        for sl in cutlass.range_constexpr(S - 1):
                            c2 = Int32(sl) + Int32(Int32(sl) >= split)
                            fp = load_f32_list(s_fac + (c2 * 64 + h0) * 4, HPT)
                            acc = [acc[i] + pv[sl * HPT + i] * fp[i] for i in range(HPT)]
                        ob = out_base + (Int64(row * N + h0) * Int64(512) + Int64(dim)) * 2
                        for i2 in cutlass.range_constexpr(HPT // 2):
                            pk = cvt_bf16x2(acc[2 * i2], acc[2 * i2 + 1])
                            st_global_bf16x2_split(
                                ob + (2 * i2) * 1024, ob + (2 * i2 + 1) * 1024, pk
                            )
                if cutlass.const_expr(SREC):
                    stamp(st_base + 227 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                    stamp_gt(st_base + 242 * 8, st_on * Int32((warp == 0) & (lane == 0)))
                    stamp_gt(sp_base + 16, Int32((warp == 0) & (lane == 0)))
            tc_fence_before()
            named_bar(15, L.THREADS)
            if warp == L.W_MMA:
                tc_fence_after()
                tmem_dealloc(tbase, L.tmem_cols)

else:

    class KmlaDecode:  # type: ignore[no-redef]
        """CPU stub exposing `Layout` & configuration validation when `cutlass` is absent."""

        def __init__(
            self,
            heads: int,
            splits: int,
            topk: int = TOPK,
            stamps: bool = False,
            use_pdl: bool = False,
            flags: Optional[set[str] | frozenset[str]] = None,
        ) -> None:
            if topk != TOPK:
                raise ValueError(f"KmlaDecode requires topk == {TOPK}, got {topk}")
            self.L = Layout(heads, splits)
            self.K = topk
            self.stamps = bool(stamps)
            self.use_pdl = bool(use_pdl)
            base_flags = set(DEFAULT_FLAGS) if flags is None else set(flags)
            self.V = base_flags

        def __call__(self, *args, **kwargs):
            raise RuntimeError(
                "KmlaDecode requires nvidia-cutlass-dsl (>= 4.8.0) and a Blackwell SM100/SM103 GPU."
            )
