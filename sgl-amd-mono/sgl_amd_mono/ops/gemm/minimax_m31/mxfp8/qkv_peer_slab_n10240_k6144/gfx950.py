# SPDX-License-Identifier: Apache-2.0
"""V21a Brand-New FlyDSL Direct Peer-Slab 4-Wave MXFP8 GEMM for QKV-Full + QKV-A2A.

Computes C[p][M, 2560] = A[M, 6144] @ W_full[p*2560 : (p+1)*2560, 6144]^T for p = 0..3
in ONE single persistent 4-wave scaled MFMA launch (N=10240 = 40 x 256 tiles, exact multiple
of both 256 and 2560), scattering each peer's 2560-column slice directly into its own
independent contiguous BF16 slab pointer (arg_c0..arg_c3):
  - arg_c[my_rank] points directly into the local receive region slot (ZERO local copy!)
  - arg_c[peer]    points directly into the SDMA send buffer or IPC pool slot (ZERO staging!)

100% bit-exact BF16 output; eliminates 38.9 MB CODES All-Gather -> 31.46 MB QKV A2A (-19.2%)
and balances Seg E inside 2-lane SDMA DBO (killing exposed StreamWait on 16K/32K prefills).
"""
import functools
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from sgl_amd_mono.ops.common import buffer_ops as _buffer_ops
from sgl_amd_mono.ops.common.tensor_shim import _run_compiled
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from sgl_amd_mono.ops.gemm.common.mxfp8_gemm_4wave import (
    BLOCK_K,
    PARENT_M,
    PARENT_N,
    _LDS_BUF_BYTES,
    _N_WAVES,
    _PACK,
    _SCALE_A_REGION,
    _SCALE_B_REGION,
    _SCALE_SLOT_BYTES,
    _SCALE_SLOTS,
    G2SLoaderAsm,
    MfmaRowStationary,
    S2RLoader,
    ScaleGatherLDS,
    ScaleLoaderLDS,
    _Buf,
    _acc_read,
    _ceildiv,
    _cvt_pk_bf16,
    _divmod_nonneg,
    _g2s_thunks,
    _global_swizzle,
    _lds_ptr_t,
    _min,
    _riffle,
    _s2r_thunks,
    _xcd_swizzle,
    wait_barrier,
)

WORLD = 4
PEER_N = 2560
FULL_N = WORLD * PEER_N  # 10240 = 40 * 256 (exact multiple of 256 & 2560)
QKV_K = 6144


class StoreCLdsPeerSlab:
    """Per-wave LDS-transposed BF16 store writing each 2560-col peer slice directly into its
    own independent contiguous [c_rows, 2560] BF16 pointer (arg_c0..arg_c3).

    Because PEER_N=2560 is an exact multiple of BLOCK_N=256 and quadrant width=64, every
    quadrant belongs to a single peer p = base_col // 2560, and each peer's buffer resource
    is bounded to exactly c_rows * 2560 * 2 bytes so invalid/tail rows are silently dropped
    by gfx950 hardware buffer bounds with zero spillover across peers.
    """

    def __init__(
        self,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        c_rows,
        c_idx_fn,
        lds_base_ptr,
        wave_id,
        n_a: int,
        n_b: int,
        nt: bool = False,
    ):
        self.c0 = arg_c0
        self.c1 = arg_c1
        self.c2 = arg_c2
        self.c3 = arg_c3
        self.c_rows = c_rows
        self.peer_bytes = fx.Int64(c_rows) * fx.Int64(PEER_N * 2)
        self.c_idx_fn = c_idx_fn
        self.n_a = n_a
        self.n_b = n_b
        self.pieces = 2 * n_b
        self.rows_per_read = 64 // self.pieces
        self.slabs = 16 // self.rows_per_read
        self.buf_bytes = 16 * 32 * n_b
        self.cpol = 2 if nt else 0
        lane = fx.thread_idx.x % 64
        g = lane // 16
        r = lane % 16
        row_b = 32 * n_b
        base = fx.Int32(fx.ptrtoint(lds_base_ptr)) + wave_id * fx.Int32(2 * self.buf_bytes)
        self.w_off = [
            base
            + r * fx.Int32(row_b)
            + (((fx.Int32(2 * tj) + g // 2) ^ (r % self.pieces)) * fx.Int32(16))
            + (g % 2) * fx.Int32(8)
            for tj in range_constexpr(n_b)
        ]
        q = lane % self.pieces
        r2 = lane // self.pieces
        self.r_off = [
            base
            + (r2 + h * self.rows_per_read) * fx.Int32(row_b)
            + ((q ^ (r2 % self.pieces)) * fx.Int32(16))
            for h in range_constexpr(self.slabs)
        ]
        self.st_off = (r2 * PEER_N + q * 8) * 2

    @property
    def n_thunks(self):
        return self.n_a * (1 + self.slabs)

    def _write(self, c_frag, ti, tj, buf):
        v = c_frag[self.c_idx_fn(ti, tj)]
        rd = _acc_read
        d0 = _cvt_pk_bf16(rd(v, 0), rd(v, 1))
        d1 = _cvt_pk_bf16(rd(v, 2), rd(v, 3))
        vec = Vec.from_elements([fx.Int32(d0), fx.Int32(d1)], fx.Int32)
        ptr = _llvm.inttoptr(
            _lds_ptr_t(),
            fx.as_ir_value(self.w_off[tj] + fx.Int32(buf * self.buf_bytes)),
        )
        _llvm.StoreOp(fx.as_ir_value(vec), ptr, alignment=8)

    def _read_store(self, rsrc, base_row, col_p, ti, h, buf):
        ptr = _llvm.inttoptr(
            _lds_ptr_t(), fx.as_ir_value(self.r_off[h] + fx.Int32(buf * self.buf_bytes))
        )
        vec4 = _ir.VectorType.get([4], fx.Int32.ir_type)
        data = Vec(_llvm.LoadOp(vec4, ptr, alignment=16).result)
        off = (
            (base_row + ti * 16 + h * self.rows_per_read) * PEER_N + col_p
        ) * 2 + self.st_off
        _buffer_ops.buffer_store(
            data, rsrc, off, offset_is_bytes=True, cache_modifier=self.cpol
        )

    def thunks(self, c_frag, base_row, base_col):
        peer = base_col // fx.Int32(PEER_N)
        col_p = base_col - peer * fx.Int32(PEER_N)
        dst_addr = (peer == 0).select(
            self.c0, (peer == 1).select(self.c1, (peer == 2).select(self.c2, self.c3))
        )
        rsrc = _buffer_ops.create_buffer_resource_from_addr(
            dst_addr, num_records_bytes=self.peer_bytes
        )
        order = [("w", 0)]
        for b in range(1, self.n_a):
            order += [("w", b), ("r", b - 1)]
        order.append(("r", self.n_a - 1))
        ts = []
        for kind, ti in order:
            if kind == "w":
                ts.append(
                    lambda ti=ti: [
                        self._write(c_frag, ti, tj, ti % 2) for tj in range(self.n_b)
                    ]
                )
            else:
                for h in range(self.slabs):
                    ts.append(
                        lambda ti=ti, h=h, _r=rsrc, _cp=col_p: self._read_store(
                            _r, base_row, _cp, ti, h, ti % 2
                        )
                    )
        return ts

    def store(self, c_frag, base_row, base_col):
        for t in self.thunks(c_frag, base_row, base_col):
            t()


def compile_mxfp8_qkv_peer_slab_4w(
    *,
    K: int = QKV_K,
    store_nt: bool = True,
    tiles: tuple = (4, 4),
    grid_max: int = 256,
):
    N_TILES_A, N_TILES_B = tiles
    assert N_TILES_A in (2, 4) and N_TILES_B in (2, 4)
    BLOCK_M = 64 * N_TILES_A
    BLOCK_N = 64 * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    SUB_M = PARENT_M // BLOCK_M
    SUB_N = PARENT_N // BLOCK_N
    SUB_SPLIT = SUB_M * SUB_N
    assert K % 256 == 0
    K_ITERS = K // BLOCK_K
    UNROLL = 4 if (K_ITERS - 4) % 4 == 0 else 2
    assert (K_ITERS - 4) % UNROLL == 0, K_ITERS
    N_ACCUMS = N_TILES_A * N_TILES_B
    GRID_MAX = grid_max
    name = (
        f"m31_v21_qkv_peer_slab_4w_k{K}"
        + ("_nt" if store_nt else "")
        + ("" if grid_max == 256 else f"_g{grid_max}")
        + (f"_t{N_TILES_A}x{N_TILES_B}" if tiles != (4, 4) else "")
    )
    SCALE_SLOTS = _SCALE_SLOTS
    OUT_LDS_BYTES = _N_WAVES * 2 * 16 * 32 * N_TILES_B

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, 8 * _LDS_BUF_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, SCALE_SLOTS * _SCALE_SLOT_BYTES, 16]
        out_lds: fx.Array[fx.Int8, OUT_LDS_BYTES, 16]

    @flyc.kernel(name=name)
    def kernel_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _base_ptr = lds.all_lds.ptr

        def _buf(idx):
            return _Buf(_base_ptr, idx * _LDS_BUF_BYTES)

        a_cur0, a_cur1, a_next0, a_next1 = _buf(0), _buf(1), _buf(2), _buf(3)
        b_cur0, b_cur1, b_next0, b_next1 = _buf(4), _buf(5), _buf(6), _buf(7)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        c_n = const_expr(FULL_N)
        n_pid_m = _ceildiv(c_m, PARENT_M)
        n_blocks = const_expr(FULL_N // PARENT_N)  # 40
        grid = _min(fx.Int32(n_work), fx.Int32(GRID_MAX))
        wg = fx.Int32(fx.block_idx.x)
        my_tiles = (fx.Int32(n_work) - wg + grid - fx.Int32(1)) // grid
        wave_i = wave_id // 2
        wave_j = wave_id % 2
        A_K_STEP = BLOCK_K
        B_K_STEP = 2 * 1024

        def tile_coords(t):
            if const_expr(SUB_SPLIT > 1):
                q, x = _divmod_nonneg(t, 8)
                p_intra, sub = _divmod_nonneg(q, SUB_SPLIT)
                parent = fx.Int32(tile_off) + p_intra * 8 + x
            else:
                parent, sub = _divmod_nonneg(t, SUB_SPLIT)
                parent = fx.Int32(tile_off) + parent
            pi, pj = _xcd_swizzle(n_pid_m, n_blocks, parent)
            si, sj = _divmod_nonneg(sub, SUB_N)
            return pi * SUB_M + si, pj * SUB_N + sj

        def tile_bases(ti, tj):
            return (
                (ti * BLOCK_M) * K,
                (ti * BLOCK_M + LDS_BLOCK_M) * K,
                (tj * BLOCK_N) * K,
                (tj * BLOCK_N + LDS_BLOCK_N) * K,
            )

        mfma = MfmaRowStationary(N_TILES_A, N_TILES_B)
        _scale_base_ptr = lds.scale_lds.ptr
        scale_gather = ScaleGatherLDS(
            A_scale, B_scale, K, lane_id, wave_id, _scale_base_ptr,
            c_m, c_n, N_TILES_A, N_TILES_B,
        )
        scale_gather.set_wave_base()
        _gm0_s = (
            scale_gather._wave_base_s,
            fx.as_ir_value(
                fx.Int32(scale_gather._wave_base_s) + fx.Int32(_SCALE_SLOT_BYTES)
            ),
        )
        a_scale_ld = ScaleLoaderLDS(N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION)
        b_scale_ld = ScaleLoaderLDS(N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION)

        def _slot(b):
            return fx.Int32(b) % fx.Int32(SCALE_SLOTS)

        gl_off_a = _global_swizzle(lane_id, wave_id, K, N_TILES_A, False)
        gl_off_b = _global_swizzle(lane_id, wave_id, K, N_TILES_B, True)
        a_rsrc = _buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=c_m * K)
        b_rsrc = _buffer_ops.create_buffer_resource(B_T, max_size=False, num_records_bytes=c_n * K)
        a_g2s = G2SLoaderAsm(a_rsrc, gl_off_a, N_TILES_A, wave_id)
        b_g2s = G2SLoaderAsm(b_rsrc, gl_off_b, N_TILES_B, wave_id)
        a_g2s.set_wave_base(_base_ptr)
        b_g2s.set_wave_base(_base_ptr)
        a_s2r = S2RLoader(wave_i, N_TILES_A)
        b_s2r = S2RLoader(wave_j, N_TILES_B)
        store_c = StoreCLdsPeerSlab(
            arg_c0, arg_c1, arg_c2, arg_c3, c_m, mfma.idx,
            lds.out_lds.ptr, wave_id, N_TILES_A, N_TILES_B, nt=store_nt,
        )

        _MAIN_VMCNT = 2 * N_TILES_A + 2 * N_TILES_B
        _SEG2_VMCNT = 2 * N_TILES_A + N_TILES_B

        def _read_scale_thunks(block, holder):
            s = block

            def _r(dst, ld, half, _s=s):
                holder[dst] = ld.read_half(_s, half)

            return [
                lambda: _r(0, a_scale_ld, 0),
                lambda: _r(1, a_scale_ld, 1),
                lambda: _r(2, b_scale_ld, 0),
                lambda: _r(3, b_scale_ld, 1),
            ]

        def _g2s_bases(bases, step):
            a0, a1, b0, b1 = bases
            st = fx.Int32(step)
            return (
                fx.Int32(a0) + st * fx.Int32(A_K_STEP),
                fx.Int32(a1) + st * fx.Int32(A_K_STEP),
                fx.Int32(b0) + st * fx.Int32(B_K_STEP),
                fx.Int32(b1) + st * fx.Int32(B_K_STEP),
            )

        def _one_step(parity, a0f, b0f, b1f_in, sc, accs, bufs, load, gather, read_block, zero_acc=False, extra=None):
            ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
            saR0, saR1, sbC0, sbC1 = sc
            c00f, c01f, c10f, c11f = accs
            _a1 = [None] * N_TILES_A
            _a0n = [None] * N_TILES_A
            _b0n = [None] * N_TILES_B
            _b1n = [None] * N_TILES_B
            a0_off, a1_off, b0_off, b1_off = load
            _scn = [None, None, None, None]
            _rd_scn = _read_scale_thunks(read_block, _scn) if parity == 1 else []
            _sc_gather = [] if parity == 1 else [lambda: scale_gather.gather_soff(gather[0], gather[1])]
            ex = extra if extra is not None else (lambda g, c00, c01: ())

            wait_barrier(_MAIN_VMCNT)
            il = _riffle(
                _g2s_thunks(a_g2s, ac0, a0_off, N_TILES_A),
                _s2r_thunks(a_s2r, ac1, _a1, N_TILES_A, False),
            ) + list(ex(0, None, None))
            c00f = mfma.call(a0f, b0f, c00f, saR0, sbC0, parity, interleave=il, zero_acc=zero_acc)
            il = _riffle(_g2s_thunks(b_g2s, bc0, b0_off, N_TILES_B), list(ex(1, c00f, None)))
            c01f = mfma.call(a0f, b1f_in, c01f, saR0, sbC1, parity, interleave=il, zero_acc=zero_acc)
            a1f = _a1

            wait_barrier(_SEG2_VMCNT)
            il = (
                _riffle(_g2s_thunks(b_g2s, bc1, b1_off, N_TILES_B), _s2r_thunks(a_s2r, an0, _a0n, N_TILES_A, False))
                + _sc_gather + _rd_scn[:2] + list(ex(2, c00f, c01f))
            )
            c10f = mfma.call(a1f, b0f, c10f, saR1, sbC0, parity, interleave=il, zero_acc=zero_acc)
            a0nf = _a0n
            il = (
                _riffle(
                    _g2s_thunks(a_g2s, ac1, a1_off, N_TILES_A),
                    _s2r_thunks(b_s2r, bn0, _b0n, N_TILES_B, True) + _s2r_thunks(b_s2r, bn1, _b1n, N_TILES_B, True),
                )
                + _rd_scn[2:] + list(ex(3, c00f, c01f))
            )
            c11f = mfma.call(a1f, b1f_in, c11f, saR1, sbC1, parity, interleave=il, zero_acc=zero_acc)
            b0nf, b1nf = _b0n, _b1n

            sc_next = (_scn[0], _scn[1], _scn[2], _scn[3]) if parity == 1 else sc
            new_bufs = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
            return a0nf, b0nf, b1nf, sc_next, (c00f, c01f, c10f, c11f), new_bufs

        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)
        n_a = N_TILES_A
        n_b = N_TILES_B
        n_ga = N_TILES_A // _PACK
        n_gb = N_TILES_B // _PACK
        n_sc = 2 * n_ga + 2 * n_gb
        _R = fx.as_ir_value

        def _flat_sc(sc):
            saR0, saR1, sbC0, sbC1 = sc
            return [_R(v) for v in saR0] + [_R(v) for v in saR1] + [_R(v) for v in sbC0] + [_R(v) for v in sbC1]

        def _unflat_sc(flat):
            o = 0
            saR0 = list(flat[o : o + n_ga]); o += n_ga
            saR1 = list(flat[o : o + n_ga]); o += n_ga
            sbC0 = list(flat[o : o + n_gb]); o += n_gb
            sbC1 = list(flat[o : o + n_gb])
            return (saR0, saR1, sbC0, sbC1)

        t0 = wg
        ti0, tj0 = tile_coords(t0)
        bases0 = tile_bases(ti0, tj0)
        G0 = scale_gather.tile_group(ti0 * BLOCK_M, tj0 * BLOCK_N)
        scale_gather.set_tile_voff(G0)
        scale_gather.gather_soff(_gm0_s[0], 0)
        scale_gather.gather_soff(_gm0_s[1], 256)
        s0 = _g2s_bases(bases0, 0)
        s1 = _g2s_bases(bases0, 1)
        a_g2s.load(a_cur0, s0[0])
        b_g2s.load(b_cur0, s0[2])
        b_g2s.load(b_cur1, s0[3])
        a_g2s.load(a_cur1, s0[1])
        a_g2s.load(a_next0, s1[0])
        b_g2s.load(b_next0, s1[2])
        b_g2s.load(b_next1, s1[3])
        a_g2s.load(a_next1, s1[1])
        wait_barrier((3 * N_TILES_A) + (4 * N_TILES_B))
        a0_frag = a_s2r.load(a_cur0)
        wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))
        b0_frag = b_s2r.load(b_cur0, preshuffled=True)
        b1_frag = b_s2r.load(b_cur1, preshuffled=True)
        sc0_saR0, sc0_saR1 = a_scale_ld.read(_slot(0))
        sc0_sbC0, sc0_sbC1 = b_scale_ld.read(_slot(0))
        sc0 = (sc0_saR0, sc0_saR1, sc0_sbC0, sc0_sbC1)
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        c10_prev = [zero4] * N_ACCUMS
        c11_prev = [zero4] * N_ACCUMS

        tile_state = (
            [_R(x) for x in a0_frag] + [_R(x) for x in b0_frag] + [_R(x) for x in b1_frag] + _flat_sc(sc0)
            + [_R(x) for x in c10_prev] + [_R(x) for x in c11_prev] + [_R(fx.Int32(t0)), _R(fx.Int32(-1))]
        )
        for jt, tstate in range(0, my_tiles, 1, init=tile_state):
            off = 0
            a0f = list(tstate[off : off + n_a]); off += n_a
            b0f = list(tstate[off : off + n_b]); off += n_b
            b1f = list(tstate[off : off + n_b]); off += n_b
            sc = _unflat_sc(tstate[off : off + n_sc]); off += n_sc
            c10p = list(tstate[off : off + N_ACCUMS]); off += N_ACCUMS
            c11p = list(tstate[off : off + N_ACCUMS]); off += N_ACCUMS
            t_cur = fx.Int32(tstate[off])
            t_prev = fx.Int32(tstate[off + 1])
            t_next = t_cur + grid
            ti, tj = tile_coords(t_cur)
            bases = tile_bases(ti, tj)
            G = scale_gather.tile_group(ti * BLOCK_M, tj * BLOCK_N)
            scale_gather.set_tile_voff(G)
            tin, tjn = tile_coords(t_next)
            bases_n = tile_bases(tin, tjn)
            Gn = scale_gather.tile_group(tin * BLOCK_M, tjn * BLOCK_N)
            tip, tjp = tile_coords(t_prev)
            has_prev = t_prev >= fx.Int32(0)
            prev_row1 = fx.arith.select(has_prev, tip * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M, fx.Int32(c_m))
            prev_col0 = fx.arith.select(has_prev, tjp * BLOCK_N + wave_j * (N_TILES_B * 16), fx.Int32(0))
            prev_col1 = fx.arith.select(has_prev, prev_col0 + LDS_BLOCK_N, fx.Int32(0))
            base_row = ti * BLOCK_M + wave_i * (N_TILES_A * 16)
            base_col = tj * BLOCK_N + wave_j * (N_TILES_B * 16)

            accs = ([None] * N_ACCUMS, [None] * N_ACCUMS, [None] * N_ACCUMS, [None] * N_ACCUMS)
            prev_thunks = store_c.thunks(c10p, prev_row1, prev_col0) + store_c.thunks(c11p, prev_row1, prev_col1)
            n_prev3 = (len(prev_thunks) + 2) // 3
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, _g2s_bases(bases, 2), (_gm0_s[1], 256), None, zero_acc=True,
                extra=lambda g, c00, c01: prev_thunks[n_prev3 * g : n_prev3 * (g + 1)],
            )
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases, 3), None, 1
            )
            ka0 = fx.Int32(bases[0]) + fx.Int32(4 * A_K_STEP)
            ka1 = fx.Int32(bases[1]) + fx.Int32(4 * A_K_STEP)
            kb0 = fx.Int32(bases[2]) + fx.Int32(4 * B_K_STEP)
            kb1 = fx.Int32(bases[3]) + fx.Int32(4 * B_K_STEP)
            kg = fx.Int32(512)
            init_state = (
                [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                + [_R(x) for x in accs[0]] + [_R(x) for x in accs[1]] + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]]
                + [_R(ka0), _R(ka1), _R(kb0), _R(kb1), _R(kg)]
            )
            for kk, state in range(2, K_ITERS - 2, UNROLL, init=init_state):
                off = 0
                a0f = list(state[off : off + n_a]); off += n_a
                b0f = list(state[off : off + n_b]); off += n_b
                b1f = list(state[off : off + n_b]); off += n_b
                sc = _unflat_sc(state[off : off + n_sc]); off += n_sc
                c00f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
                c01f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
                c10f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
                c11f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
                accs = (c00f, c01f, c10f, c11f)
                bufs = bufs0
                ka0 = fx.Int32(state[off])
                ka1 = fx.Int32(state[off + 1])
                kb0 = fx.Int32(state[off + 2])
                kb1 = fx.Int32(state[off + 3])
                kg = fx.Int32(state[off + 4])
                for u in range_constexpr(UNROLL):
                    if const_expr(UNROLL == 4):
                        lds_off = (ka0, ka1, kb0, kb1)
                        gath = None
                        if const_expr(u % 2 == 0):
                            gath = (_gm0_s[u // 2], kg if u == 0 else kg + fx.Int32(256))
                        rslot = None
                        if const_expr(u % 2 == 1):
                            rslot = (fx.Int32(kk) // fx.Int32(2) + fx.Int32(1 + u // 2)) % fx.Int32(2)
                    else:
                        kc = fx.Int32(kk) + fx.Int32(u)
                        block = kc // fx.Int32(2) + fx.Int32(1)
                        lds_off = _g2s_bases(bases, kc + fx.Int32(2))
                        gath = None
                        if const_expr(u % 2 == 0):
                            gath = (
                                fx.as_ir_value(fx.Int32(scale_gather._wave_base_s) + (block % fx.Int32(2)) * fx.Int32(_SCALE_SLOT_BYTES)),
                                block * fx.Int32(256),
                            )
                        rslot = None
                        if const_expr(u % 2 == 1):
                            rslot = block % fx.Int32(2)
                    a0f, b0f, b1f, sc, accs, bufs = _one_step(
                        u % 2, a0f, b0f, b1f, sc, accs, bufs, lds_off, gath, rslot
                    )
                    ka0 = ka0 + fx.Int32(A_K_STEP)
                    ka1 = ka1 + fx.Int32(A_K_STEP)
                    kb0 = kb0 + fx.Int32(B_K_STEP)
                    kb1 = kb1 + fx.Int32(B_K_STEP)
                new_state = (
                    [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                    + [_R(x) for x in accs[0]] + [_R(x) for x in accs[1]] + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]]
                    + [_R(ka0), _R(ka1), _R(kb0), _R(kb1), _R(kg + fx.Int32(UNROLL * 128))]
                )
                state = yield new_state

            off = 0
            a0f = list(state[off : off + n_a]); off += n_a
            b0f = list(state[off : off + n_b]); off += n_b
            b1f = list(state[off : off + n_b]); off += n_b
            sc = _unflat_sc(state[off : off + n_sc]); off += n_sc
            c00f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
            c01f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
            c10f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
            c11f = list(state[off : off + N_ACCUMS]); off += N_ACCUMS
            accs = (c00f, c01f, c10f, c11f)
            scale_gather.set_tile_voff(Gn)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, _g2s_bases(bases_n, 0), (_gm0_s[0], 0), None
            )
            n_q3 = (2 * store_c.n_thunks + 2) // 3

            def _last_extra(g, c00, c01):
                if const_expr(g == 0):
                    return ()
                t00 = store_c.thunks(c00, base_row, base_col)
                if const_expr(g == 1):
                    return t00[:n_q3]
                t01 = store_c.thunks(c01, base_row, base_col + LDS_BLOCK_N)
                if const_expr(g == 2):
                    return t00[n_q3:] + t01[: 2 * n_q3 - len(t00)]
                return t01[2 * n_q3 - len(t00) :]

            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases_n, 1), None, 0, extra=_last_extra
            )
            new_tile_state = (
                [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]] + [_R(t_next), _R(t_cur)]
            )
            tstate = yield new_tile_state

        off = n_a + 2 * n_b + n_sc
        c10_last = list(tstate[off : off + N_ACCUMS]); off += N_ACCUMS
        c11_last = list(tstate[off : off + N_ACCUMS]); off += N_ACCUMS
        t_last = fx.Int32(tstate[off + 1])
        til, tjl = tile_coords(t_last)
        last_row1 = til * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M
        last_col0 = tjl * BLOCK_N + wave_j * (N_TILES_B * 16)
        store_c.store(c10_last, last_row1, last_col0)
        store_c.store(c11_last, last_row1, last_col0 + LDS_BLOCK_N)

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        arg_c0: fx.Int64,
        arg_c1: fx.Int64,
        arg_c2: fx.Int64,
        arg_c3: fx.Int64,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = _min(n_work, fx.Int32(GRID_MAX))
        kernel_gemm(
            A, B_T, arg_c0, arg_c1, arg_c2, arg_c3, A_scale, B_scale, c_m, tile_off, n_work,
            value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    launch_gemm.kernel_name = name
    launch_gemm.sub_split = SUB_SPLIT
    return launch_gemm


@functools.cache
def _launcher(tiles: tuple, store_nt: bool, grid_max: int):
    return compile_mxfp8_qkv_peer_slab_4w(K=QKV_K, store_nt=store_nt, tiles=tiles, grid_max=grid_max)


def _plan(m: int):
    parents = ((m + 255) // 256) * (FULL_N // 256)
    r = parents % 256
    if parents > 256 and 0 < r <= 128:
        tail = (2, 2) if r <= 64 else (2, 4)
        tail_split = (256 // (64 * tail[0])) * (256 // (64 * tail[1]))
        n_tail = ((r + 7) // 8) * 8 * tail_split
        return [((4, 4), 0, parents - r), (tail, parents - r, n_tail)]
    return [((4, 4), 0, parents)]


def mxfp8_qkv_full_peer_slab(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_full: torch.Tensor,
    weight_scale_full: torch.Tensor,
    c_ptrs: list[int],
    *,
    store_nt: bool = True,
    plain_grid: bool = False,
):
    """Run [M, 6144] @ [10240, 6144]^T -> four independent [M, 2560] BF16 peer slabs at c_ptrs[0..3]."""
    m, k = activation.shape
    assert k == QKV_K and weight_full.shape == (FULL_N, QKV_K) and len(c_ptrs) == WORLD
    i8 = lambda t: t.view(torch.int8).view(-1)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    stream = torch.cuda.current_stream(activation.device)
    grid_max = 32768 if plain_grid else 256
    for tiles, tile_off, n_work in _plan(m):
        _run_compiled(
            _launcher(tiles, store_nt, grid_max),
            i8(activation), i8(weight_full),
            int(c_ptrs[0]), int(c_ptrs[1]), int(c_ptrs[2]), int(c_ptrs[3]),
            u8(activation_scale), u8(weight_scale_full),
            m, tile_off, n_work, stream,
        )


def warmup_qkv_peer_slab(device: torch.device):
    """Compile all 4-wave peer-slab tile variants (4x4, 2x4, 2x2) for both persistent & plain grids."""
    a = torch.zeros((256, QKV_K), dtype=torch.float8_e4m3fn, device=device)
    as_ = torch.full((256, QKV_K // 32), 127, dtype=torch.uint8, device=device)
    w = torch.zeros((FULL_N, QKV_K), dtype=torch.float8_e4m3fn, device=device)
    ws = torch.full((FULL_N, QKV_K // 32), 127, dtype=torch.uint8, device=device)
    c = torch.empty((WORLD, 256, PEER_N), dtype=torch.bfloat16, device=device)
    ptrs = [c[p].data_ptr() for p in range(WORLD)]
    i8 = lambda t: t.view(torch.int8).view(-1)
    u8 = lambda t: t.view(torch.uint8).view(-1)
    stream = torch.cuda.current_stream(device)
    for gm in (256, 32768):
        for tiles in ((4, 4), (2, 4), (2, 2)):
            _run_compiled(
                _launcher(tiles, True, gm),
                i8(a), i8(w), *ptrs, u8(as_), u8(ws), 256, 0, 8, stream,
            )
    torch.cuda.synchronize(device)
