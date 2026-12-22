# SPDX-License-Identifier: Apache-2.0
"""1-launch FlyDSL indexed exact multinomial sampler (gfx950) for V=200064 FP32 probabilities.

Computes exact categorical draw token_b ~ probs[b, row_idx[b], :] using the exact exponential-race
identity: for independent u_j ~ Uniform(0, 1), E_j = -log2(u_j) ~ Exp(ln 2),
argmax_j (p_j / E_j) has exact distribution P(k) = p_k / sum_j p_j.
Skips RNG/log2 completely when all 4 lanes of a float4 load are 0.0 (99.9%+ of top-p masked vocab).
Zero intermediate copy of the 800 KB probability row; zero PyTorch reduce/scan/rand launches.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from sgl_amd_mono.ops.common import buffer_ops
from sgl_amd_mono.ops.common.warm_up import launcher

VOCAB = 200064
V4 = VOCAB // 4  # 50016 float4 vectors (exact: 200064 = 4 * 50016)
THREADS = 1024
NW = THREADS // 64  # 16 waves


def _u32_hash(x, seed):
    """Fast 32-bit Murmur3/SplitMix finalizer for independent per-token uniform bits."""
    h = x ^ seed
    h = (h ^ h.shrui(fx.Int32(16))) * fx.Int32(0x85EBCA6B)
    h = (h ^ h.shrui(fx.Int32(13))) * fx.Int32(0xC2B2AE35)
    h = h ^ h.shrui(fx.Int32(16))
    return h


def _neg_log2_u(h):
    """Return -log2(u) > 0 for u in (2^-24, 1 - 2^-24) derived from 32-bit hash h."""
    # Map top 24 bits to [1, 2^24 - 1] * 2^-24 so u is strictly in (0, 1).
    u_int = h.shrui(fx.Int32(8))
    u_safe = (u_int == fx.Int32(0)).select(fx.Int32(1), u_int)
    u = u_safe.to(fx.Float32) * fx.Float32(5.960464477539063e-08)  # 2^-24
    # Fast hardware log2; negative since u < 1, so -log2(u) > 0.
    neg_l2 = fx.Float32(0.0) - fx.math.log2(u, fastmath=fx.FastMathFlags.afn)
    return (neg_l2 > fx.Float32(1.0e-12)).select(neg_l2, fx.Float32(1.0e-12))


def _wave_argmax(val, idx):
    """Reduce (val: Float32, idx: Int32) to max across 64 lanes of a wave."""
    for d in (32, 16, 8, 4, 2, 1):
        ov = val.shuffle_xor(fx.Int32(d), 64)
        oi = idx.shuffle_xor(fx.Int32(d), 64)
        take = ov > val
        val = take.select(ov, val)
        idx = take.select(oi, idx)
    return val, idx


@functools.cache
@launcher
def compile_multinomial_indexed_1wg():
    """Single-WG (1024 threads, 16 waves) 1-launch exact indexed multinomial over V=200064."""
    name = "multinomial_indexed_v200064_1wg_t1024"

    @fx.struct
    class Shared:
        vals: fx.Array[fx.Float32, NW]
        idxs: fx.Array[fx.Int32, NW]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        arg_probs: fx.Int64,     # float32 [B, stride, 200064] contiguous
        arg_row_idx: fx.Int64,   # int32 or int64 [B]
        arg_out: fx.Int64,       # int64 [B]
        i32_stride: fx.Int32,
        i32_idx_bytes: fx.Int32, # 4 for int32, 8 for int64
        i32_seed: fx.Int32,
        i32_bs: fx.Int32,
    ):
        b = fx.Int32(fx.block_idx.x)
        tx = fx.Int32(fx.thread_idx.x)
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        smem = fx.SharedAllocator().allocate(Shared).peek()

        # Load row_idx[b] (low 32 bits for both int32 and little-endian int64).
        idx_res = buffer_ops.create_buffer_resource_from_addr(
            arg_row_idx, num_records_bytes=i32_bs * i32_idx_bytes
        )
        r_elem = b * (i32_idx_bytes // 4)
        r = fx.Int32(buffer_ops.buffer_load(idx_res, r_elem, vec_width=1, dtype=fx.Int32, is_scalar=True))
        r = (r < fx.Int32(0)).select(fx.Int32(0), r)
        r = (r >= i32_stride).select(i32_stride - fx.Int32(1), r)

        row_byte_off = (fx.Int64(b) * fx.Int64(i32_stride) + fx.Int64(r)) * fx.Int64(VOCAB * 4)
        pr = buffer_ops.create_buffer_resource_from_addr(
            arg_probs + row_byte_off, num_records_bytes=VOCAB * 4
        )

        # Mix batch index into seed so each request gets independent RNG.
        b_seed = _u32_hash(b * fx.Int32(0x9E3779B9) + fx.Int32(0x7F4A7C15), i32_seed)

        best_val = fx.Float32(-1.0)
        best_idx = fx.Int32(0)

        # 50016 float4 vectors across 1024 threads -> 49 iterations (48 full + 1 tail).
        i = tx
        while i < fx.Int32(V4):
            v = Vec(buffer_ops.buffer_load(pr, i * fx.Int32(4), vec_width=4, dtype=fx.Float32))
            p0 = fx.Float32(v[0])
            p1 = fx.Float32(v[1])
            p2 = fx.Float32(v[2])
            p3 = fx.Float32(v[3])
            # Fast zero-skip: 99.9%+ of top-p masked vocab is 0.0 -> skip all RNG/log2!
            if (p0 + p1 + p2 + p3) > fx.Float32(0.0):
                base_tok = i * fx.Int32(4)
                if p0 > fx.Float32(0.0):
                    s0 = p0 / _neg_log2_u(_u32_hash(base_tok, b_seed))
                    take0 = s0 > best_val
                    best_val = take0.select(s0, best_val)
                    best_idx = take0.select(base_tok, best_idx)
                if p1 > fx.Float32(0.0):
                    t1 = base_tok + fx.Int32(1)
                    s1 = p1 / _neg_log2_u(_u32_hash(t1, b_seed))
                    take1 = s1 > best_val
                    best_val = take1.select(s1, best_val)
                    best_idx = take1.select(t1, best_idx)
                if p2 > fx.Float32(0.0):
                    t2 = base_tok + fx.Int32(2)
                    s2 = p2 / _neg_log2_u(_u32_hash(t2, b_seed))
                    take2 = s2 > best_val
                    best_val = take2.select(s2, best_val)
                    best_idx = take2.select(t2, best_idx)
                if p3 > fx.Float32(0.0):
                    t3 = base_tok + fx.Int32(3)
                    s3 = p3 / _neg_log2_u(_u32_hash(t3, b_seed))
                    take3 = s3 > best_val
                    best_val = take3.select(s3, best_val)
                    best_idx = take3.select(t3, best_idx)
            i = i + fx.Int32(THREADS)

        best_val, best_idx = _wave_argmax(best_val, best_idx)
        if lane == fx.Int32(0):
            smem.vals[wave] = best_val
            smem.idxs[wave] = best_idx
        fx.gpu.barrier()

        if wave == fx.Int32(0):
            in_nw = lane < fx.Int32(NW)
            safe_l = in_nw.select(lane, fx.Int32(0))
            wv = in_nw.select(fx.Float32(smem.vals[safe_l]), fx.Float32(-1.0))
            wi = in_nw.select(fx.Int32(smem.idxs[safe_l]), fx.Int32(0))
            wv, wi = _wave_argmax(wv, wi)
            if lane == fx.Int32(0):
                out_res = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=i32_bs * 8
                )
                buffer_ops.buffer_store(wi, out_res, b * fx.Int32(2))
                buffer_ops.buffer_store(fx.Int32(0), out_res, b * fx.Int32(2) + fx.Int32(1))

    @flyc.jit
    def launch(
        arg_probs: fx.Int64,
        arg_row_idx: fx.Int64,
        arg_out: fx.Int64,
        i32_stride: fx.Int32,
        i32_idx_bytes: fx.Int32,
        i32_seed: fx.Int32,
        i32_bs: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_probs, arg_row_idx, arg_out, i32_stride, i32_idx_bytes, i32_seed, i32_bs
        ).launch(grid=(i32_bs, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
