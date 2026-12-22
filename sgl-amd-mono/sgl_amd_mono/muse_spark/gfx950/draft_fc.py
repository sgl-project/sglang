# SPDX-License-Identifier: Apache-2.0
"""D-FC: fused small-row DFlash2 context projection ``project_target_hidden`` in one launch::

    part_r = target_hidden @ fc.weight_r^T   ([rows, 40960] @ [1024, 40960]^T, bf16)
    all_gather part_r across TP=8 ranks      ([rows, 8192], bf16)
    out    = RMSNorm(gathered, hidden_norm.weight, eps=1e-5)  ([rows, 8192], bf16)

Replaces the 3-launch path (``rowmajor_gemm`` + RCCL ``all_gather`` + Triton
``_gathered_rms_norm``) for ``1 <= rows <= MAX_TOKENS`` (all decode/verify widths and
short prefills).

Three stages on 256 CTAs (512 threads = 8 wave64s):
  - S1 (256 CTAs = 4 K-parts x 64 row groups): MFMA 16x16x32 bf16 GEMM streaming
    ``fc.weight_r`` once (``CM_NT``) while reusing L2-resident ``target_hidden`` across
    all 64 row groups per K-part (grouped by ``kp = bid // 64`` so each XCD pair caches
    only 1/4 of ``target_hidden``). Swizzled LDS reduction across 8 waves -> ``dfc_part``.
  - S2 (64 CTAs, ``bid < 64``): each CTA polls all 4 K-parts for its 16 local columns,
    sums to fp32, rounds to bf16 pairs, and pushes to all ``npes`` peers' double-buffered
    ``dfc_out`` slot ``(ep & 1)`` in rotated rank order.
  - S3 (64 CTAs, ``bid < 64``): each CTA owns 128 output columns (64 bf16 pairs = 1 lane
    per pair), polls its slice from ``own_dfc_out``, reduces per-CTA sum-of-squares into
    ``dfc_ss``, polls all 64 CTAs' ``dfc_ss`` across 64 lanes in one wave butterfly
    (zero LDS barriers), writes ``out`` for ``t < rows``, and CTA 0 advances ``epoch[0]``.
"""

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.epoch import kernel_symbol
from sgl_amd_mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf2_f32,
    bf16_pair,
    butterfly,
    hw_rsq,
    mfma_bf16,
    peer_bases,
    rsrc,
    uniform,
)
from sgl_amd_mono.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    kernel_sources,
    key_tuple,
    pair_layout,
)
from sgl_amd_mono.common.sync import Mailbox, preg, sreg
from sgl_amd_mono.muse_spark.gfx950 import compat
from sgl_amd_mono.muse_spark.gfx950.config import MAX_TOKENS
from sgl_amd_mono.muse_spark.gfx950.device import lds_barrier
from sgl_amd_mono.muse_spark.gfx950.layout import RED_FLOATS, TILE, scratch_bytes
from sgl_amd_mono.muse_spark.gfx950.stages.post_attn import acc_row_sum, acc_store

BRIDGE = compat.install()
SOURCES = kernel_sources(__name__)
_STREAM = fx.Stream(None)

H = 8192
K = 5 * H  # 40960 (5 captured target layers)
EPS = 1e-5
RG = 64  # row groups per rank
KP = 4  # K-parts across CTAs (RG * KP = 256 = BLOCKS)
assert RG * KP == BLOCKS
K_PART = K // KP  # 10240
K_WAVE = K_PART // WAVES  # 1280
K_STEP = 32  # MFMA 16x16x32 bf16
K_STEPS = K_WAVE // K_STEP  # 40
NORM_CTAS = 64  # 128 cols = 64 bf16 pairs per CTA (1 lane per pair)
NORM_COLS = H // NORM_CTAS  # 128
SLOT_ELEMS = MAX_TOKENS * H  # bf16 elements per double-buffered peer slot
SLOT_PAIRS = SLOT_ELEMS // 2  # tagged pairs per double-buffered peer slot
FC_BUCKETS = (8, 16, 32)
MAX_FC_ROWS = FC_BUCKETS[-1]


def fc_bucket(rows: int) -> int:
    """Smallest compiled bucket ``S`` covering ``rows`` (``1 <= rows <= MAX_FC_ROWS``)."""
    for b in FC_BUCKETS:
        if rows <= b:
            return b
    raise ValueError(f"rows={rows} exceeds MAX_FC_ROWS={MAX_FC_ROWS}")


def dfc_scratch_layout(npes: int = 8) -> dict:
    """Local scratch regions (tagged pairs): K-part partials + per-CTA norm sum-of-squares."""
    n_local = H // npes
    return pair_layout(
        [
            ("dfc_part", KP * MAX_TOKENS * n_local),
            ("dfc_ss", NORM_CTAS * MAX_TOKENS),
        ],
        align=256,
    )


def dfc_sym_layout() -> dict:
    """Symmetric peer region: double-buffered ``[2, MAX_TOKENS, H/2]`` tagged bf16 pairs."""
    return pair_layout([("dfc_out", 2 * SLOT_PAIRS)], align=256)


def dfc_sym_bytes() -> int:
    return scratch_bytes(dfc_sym_layout())


class DFCBuild(msgspec.Struct, frozen=True):
    tokens: int  # compile-time bucket S in (8, 16, 32, 64)
    npes: int = 8
    fault_site: int = 0
    fault_after: int = 0


def build_dfc(key: DFCBuild):
    """``@flyc.jit`` launcher of fused ``project_target_hidden`` for ``1 <= rows <= key.tokens``."""
    S, npes = key.tokens, key.npes
    assert S in FC_BUCKETS and H % npes == 0
    n_local = H // npes
    n_cta = n_local // RG
    assert n_cta % 16 == 0 and n_cta >= 16
    n_tiles = n_cta // 16
    pairs_cta = n_cta // 2
    mt_count = (S + TILE - 1) // TILE
    tpw = S // WAVES
    assert S % WAVES == 0

    name = kernel_symbol("muse_spark_dfc", s=S, w=npes, f=key.fault_site)
    keyed = key_tuple(key, SOURCES)
    sl = dfc_scratch_layout(npes)
    sy = dfc_sym_layout()
    flags_offset = scratch_bytes(sy)

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, mt_count * RED_FLOATS, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dfc(
        x: Int64,
        w: Int64,
        w_norm: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rows: Int32,
        rank: Int32,
        epoch: Int64,
    ):
        with guard.scope(
            guard.Guard(
                epoch,
                own=sym,
                peers=peers,
                rank=rank,
                npes=npes,
                flags_offset=flags_offset,
                fault_site=key.fault_site or None,
                fault_after=key.fault_after,
            )
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            red = lds.red.ptr
            ep = uniform(
                bo.buffer_load(
                    rsrc(epoch), 0, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            tag = ep + 1
            mb = Mailbox(tag)
            put, poll, put_bf = mb.put, mb.poll, mb.put_bf
            bid = fx.block_idx.x
            tid = fx.thread_idx.x
            lane = tid % 64
            wave = tid // 64
            part_reg = sreg(scratch, sl["dfc_part"][0], "dfc_part")
            ss_reg = sreg(scratch, sl["dfc_ss"][0], "dfc_ss")

            # ---- S1: Sharded GEMM X [rows, 40960] @ W_r^T [n_local, 40960] (256 CTAs)
            kp = bid // RG
            rg = bid % RG
            r_x = rsrc(x)
            r_w = rsrc(w)
            k_wave0 = kp * K_PART + wave * K_WAVE + 8 * (lane // 16)
            # Precompute clamped token indices for each M-tile (1..4)
            toks = [fx.min(mt * TILE + (lane % 16), rows - 1) for mt in range(mt_count)]

            for it in range_constexpr(n_tiles):
                row_l = rg * n_cta + it * 16 + (lane % 16)
                accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(mt_count)]
                if const_expr(n_tiles == 1):
                    # Production TP=8 path: 40 K-steps unrolled with deep load prefetch
                    # (cache_modifier=0 keeps 128 B cache lines across consecutive 64 B K-steps!)
                    PRE = 8 if mt_count <= 2 else 4

                    def _load_step(kc_i):
                        ko = k_wave0 + kc_i * K_STEP
                        aw = fx.Vector(
                            bo.buffer_load(
                                r_w,
                                (row_l * K + ko) // 2,
                                vec_width=4,
                                dtype=T.i32,
                            )
                        )
                        bxs = [
                            fx.Vector(
                                bo.buffer_load(
                                    r_x,
                                    (toks[mt] * K + ko) // 2,
                                    vec_width=4,
                                    dtype=T.i32,
                                )
                            )
                            for mt in range(mt_count)
                        ]
                        return aw, bxs

                    q_buf = [_load_step(kc) for kc in range(PRE)]
                    for kc in range_constexpr(K_STEPS):
                        aw, bxs = q_buf[kc % PRE]
                        if const_expr(kc + PRE < K_STEPS):
                            q_buf[kc % PRE] = _load_step(kc + PRE)
                        aw_bf = aw.bitcast(fx.BFloat16)
                        for mt in range_constexpr(mt_count):
                            accs[mt] = mfma_bf16(
                                aw_bf, bxs[mt].bitcast(fx.BFloat16), accs[mt]
                            )
                else:
                    # Single-GPU TP=1 path: runtime loop keeps code size compact
                    for kc in range(K_STEPS):
                        ko = k_wave0 + kc * K_STEP
                        aw = fx.Vector(
                            bo.buffer_load(
                                r_w,
                                (row_l * K + ko) // 2,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CM_NT,
                            )
                        ).bitcast(fx.BFloat16)
                        for mt in range_constexpr(mt_count):
                            bx = fx.Vector(
                                bo.buffer_load(
                                    r_x,
                                    (toks[mt] * K + ko) // 2,
                                    vec_width=4,
                                    dtype=T.i32,
                                )
                            ).bitcast(fx.BFloat16)
                            accs[mt] = mfma_bf16(aw, bx, accs[mt])

                for mt in range_constexpr(mt_count):
                    acc_store(red + mt * RED_FLOATS, wave, lane, accs[mt])
                lds_barrier()
                n_out = 16 * S
                for p in range_constexpr(-(-n_out // THREADS)):
                    idx = tid + p * THREADS
                    if idx < n_out:
                        r_in = idx % 16
                        tk = idx // 16
                        mt_i = tk // TILE
                        v = acc_row_sum(red + mt_i * RED_FLOATS, r_in, tk % TILE)
                        col_l = rg * n_cta + it * 16 + r_in
                        put(part_reg, (kp * MAX_TOKENS + tk) * n_local + col_l, v)
                if const_expr(n_tiles > 1):
                    lds_barrier()

            # ---- S2 & S3: 64 CTAs reduce K-parts -> peer all-gather -> fused RMSNorm
            if bid < RG:
                pb = peer_bases(peers, npes)
                out_off = sy["dfc_out"][0]
                own_out = preg(sym, out_off, "dfc_out")
                peer_outs = [preg(b, out_off, "dfc_out") for b in pb]
                slot_bit = ep & 1
                slot_elems = slot_bit * SLOT_ELEMS
                slot_pairs = slot_bit * SLOT_PAIRS

                # Rotated peer order (local rank last so remote XGMI pushes launch first)
                rot_boxes = []
                for k_r in range_constexpr(npes):
                    pe_r = (rank + 1 + k_r) % npes
                    b_r = peer_outs[npes - 1].value
                    for p_i in range_constexpr(npes - 2, -1, -1):
                        b_r = (pe_r == p_i).select(peer_outs[p_i].value, b_r)
                    rot_boxes.append(preg(b_r, 0, "dfc_out"))

                # S2: sum KP=4 fp32 partials per pair and push bf16 pair to all peers
                n_pairs = pairs_cta * S
                for p in range_constexpr(-(-n_pairs // THREADS)):
                    idx = tid + p * THREADS
                    if idx < n_pairs:
                        j = idx % pairs_cta
                        tk = idx // pairs_cta
                        col_l = bid * n_cta + 2 * j
                        got = poll(
                            [
                                (part_reg, (k_i * MAX_TOKENS + tk) * n_local + col_l, 2)
                                for k_i in range(KP)
                            ]
                        )
                        v0 = got[0][0].bitcast(fx.Float32)
                        v1 = got[0][1].bitcast(fx.Float32)
                        for k_i in range_constexpr(1, KP):
                            v0 = v0 + got[k_i][0].bitcast(fx.Float32)
                            v1 = v1 + got[k_i][1].bitcast(fx.Float32)
                        col_g = rank * n_local + col_l
                        elem_at = slot_elems + tk * H + col_g
                        for box in rot_boxes:
                            put_bf(box, elem_at, [v0, v1])

                # Wait for S2's peer pushes to issue before waves 1..7 start polling own_out
                lds_barrier()

                # S3: 64 CTAs x 128 cols (64 bf16 pairs = 1 lane/pair), 1 wave/token pass
                c0 = bid * NORM_COLS
                wn_w = fx.Int32(
                    bo.buffer_load(
                        rsrc(w_norm), bid * 64 + lane, vec_width=1, dtype=T.i32
                    )
                )
                wn0, wn1 = bf2_f32(wn_w)
                x_vals = []
                for p in range_constexpr(tpw):
                    tk = wave + WAVES * p
                    got_x = poll([(own_out, slot_pairs + (tk * H + c0) // 2 + lane, 1)])
                    x0, x1 = bf2_f32(got_x[0][0])
                    ss = butterfly(x0 * x0 + x1 * x1, (1, 2, 4, 8, 16, 32))
                    if lane == 0:
                        put(ss_reg, bid * MAX_TOKENS + tk, ss)
                    x_vals.append((x0, x1))

                r_out = rsrc(out)
                for p in range_constexpr(tpw):
                    tk = wave + WAVES * p
                    got_ss = poll([(ss_reg, lane * MAX_TOKENS + tk, 1)])
                    tot = butterfly(
                        got_ss[0][0].bitcast(fx.Float32), (1, 2, 4, 8, 16, 32)
                    )
                    rstd = hw_rsq(tot / float(H) + EPS)
                    if tk < rows:
                        x0, x1 = x_vals[p]
                        ow = bf16_pair(x0 * rstd * wn0, x1 * rstd * wn1).bitcast(
                            fx.Int32
                        )
                        bo.buffer_store(
                            ow,
                            r_out,
                            (tk * H + c0) // 2 + lane,
                            cache_modifier=CM_DEV,
                        )

                # CTA 0 tid 0 has polled all 64 CTAs' dfc_ss -> transitively proves all
                # 256 CTAs finished S1 (and read ep at entry); safe to advance epoch[0].
                if (bid == 0) & (tid == 0):
                    bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)

    @flyc.jit
    def launch(
        x: Int64,
        w: Int64,
        w_norm: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rows: Int32,
        rank: Int32,
        epoch: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        dfc(x, w, w_norm, out, scratch, sym, peers, rows, rank, epoch).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    preload = int(os.environ.get("SGLANG_AMD_MONO_KERNARG_PRELOAD", "8"))
    if preload > 0:
        launch = flyc.compile[
            {"llvm_options": {"amdgpu-kernarg-preload-count": preload}}
        ](launch)
    return launch
