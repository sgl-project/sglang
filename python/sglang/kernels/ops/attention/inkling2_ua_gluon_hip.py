"""Inkling2 prefill attention for ROCm gfx950: a fork
of AITER's gfx950 Gluon unified-attention kernel with Inkling2's relative-position bias, a natural-log LSE
and its gate + sink epilogue. The launchers (local and global layers) and the KV staging are
in inkling2_ua_hip.py. Only the modes Inkling2 uses are enabled (static asserts below).

Adapted from AITER (https://github.com/ROCm/aiter), commit 581579ab5,
aiter/ops/triton/_gluon_kernels/gfx950/attention/unified_attention.py, itself adapted from vLLM's
vllm/v1/attention/ops/triton_unified_attention.py (https://github.com/vllm-project/vllm).
Changes, all marked "Inkling2":
- every score tile is SCALE * qk + bias. With FOLD the kernel computes the bias per key tile
  from r and the transposed projection; otherwise (a test reference) it reads a sheared layout
  (a row per token and head; column c is key key0 + c) by an async copy into LDS one key tile
  ahead. Key tiles beyond the bias extent skip the bias;
- P is rounded to nearest before the PV dot (AITER truncates);
- the epilogue writes o * sigmoid(gate) * sigmoid(lse - sink) per token and head, optionally
  the FP32 output and natural-log LSE, and stores only the block's own tokens.
Everything else is AITER's code.

The AITER source is under the MIT License:

    Copyright © Advanced Micro Devices, Inc. All rights reserved.

    MIT License

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

The vLLM source is under the Apache License 2.0 (SPDX-License-Identifier: Apache-2.0),
SPDX-FileCopyrightText: Copyright contributors to the vLLM project. Its authors:
Burkhard Ringlein, Jan van Lunteren, Chih-Chieh Yang and Thomas Parnell.
"""

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from aiter.ops.triton.utils.common_utils import strip_annotate
from aiter.ops.triton.utils.types import e4m3_dtype
from packaging.version import Version
from triton.experimental import gluon
from triton.language.core import PropagateNan
from triton.language.core import _aggregate as aggregate

triton_version = Version(triton.__version__)
TRITON_BEYOND_37 = gl.constexpr(triton_version >= Version("3.7"))


# Triton 3.7 renamed gl.thread_barrier to gl.barrier.
if hasattr(gl, "barrier"):

    @gluon.jit
    def _barrier():
        gl.barrier()

else:

    @gluon.jit
    def _barrier():
        gl.thread_barrier()


float8_info = torch.finfo(e4m3_dtype)


def _async_copy_accepts_distributed_layout() -> bool:
    # The offset_bases KV-load path builds a DistributedLinearLayout for the
    # async_copy offsets. Triton >=3.8 accepts that; 3.7.x's async_copy requires
    # BlockedLayout/SliceLayout. Detect by inspecting the op's source (version
    # numbers alone aren't reliable across ROCm forks / dev builds).
    try:
        import inspect

        from triton.experimental.gluon.language.amd.cdna4 import async_copy

        src = inspect.getsource(async_copy.global_load_to_shared)
    except (OSError, TypeError, ImportError, AttributeError):
        return False
    return "DistributedLayout" in src


# Use the offset_bases / DistributedLinearLayout KV-load path only when async_copy
# accepts it; otherwise fall back to the BlockedLayout path (works everywhere).
ASYNC_COPY_SUPPORTS_DISTRIBUTED = _async_copy_accepts_distributed_layout()

_MAX_PROPAGATE_NAN_ALL = gl.constexpr(PropagateNan.ALL)


@gluon.jit
def elementwise_max_prop_nan(a, b):
    return gl.maximum(a, b, propagate_nan=_MAX_PROPAGATE_NAN_ALL)


@gluon.jit
def reduce_max_prop_nan(input, axis=None, keep_dims=False):
    """Reduce-max that propagates NaN. Skipping NaN handling is extra work on AMD."""
    return gl.reduce(input, axis, elementwise_max_prop_nan, keep_dims=keep_dims)


@gluon.constexpr_function
def _offset_bases_to_blocked(offset_bases, contiguity, num_warps, warp_size, shape):
    """
    Derive a DistributedLinearLayout from a PaddedSharedLayout's offset_bases.

    Mirrors Triton's CoalesceAsyncCopy pass for CDNA4:
      1) First log2(contiguity) bases - reg  (contiguous elements per vector load)
      2) Next  log2(warp_size) bases  - lane (64 threads per warp)
      3) Next  log2(num_warps) bases  - warp
      4) Any remaining bases          - appended to reg
    """
    rank = len(shape)
    lg2_c = contiguity.bit_length() - 1
    lg2_nw = num_warps.bit_length() - 1
    lg2_ws = warp_size.bit_length() - 1

    i = 0
    reg_bases = offset_bases[i : i + lg2_c]
    i += lg2_c
    lane_bases = offset_bases[i : i + lg2_ws]
    i += lg2_ws
    warp_bases = offset_bases[i : i + lg2_nw]
    i += lg2_nw
    warp_bases = warp_bases + [[0] * rank] * (lg2_nw - len(warp_bases))
    reg_bases = reg_bases + offset_bases[i:]

    return gl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=lane_bases,
        warp_bases=warp_bases,
        block_bases=[],
        shape=shape,
    )


@gluon.constexpr_function
def _padded_pair(n0, n1, CONTIGUITY, NUM_WARPS, WARP_SIZE, padding):
    """Shared + load layout for a tile whose dim0 is the contiguous axis in memory.

    dim0 keeps identity bases, dim1's bases are cyclically rotated by the lane bits
    dim0 leaves over, which is what moves consecutive rows off the same LDS bank.
    """
    lg0 = n0.bit_length() - 1
    lg1 = n1.bit_length() - 1
    lane0 = lg0 - (CONTIGUITY.bit_length() - 1)
    bases = [[1 << i, 0] for i in range(lg0)] + [
        [0, 1 << ((i + lane0) % lg1)] for i in range(lg1)
    ]
    shared = gl.PaddedSharedLayout(
        interval_padding_pairs=[padding],
        offset_bases=bases,
        cga_layout=[],
        shape=[n0, n1],
    )
    blocked = _offset_bases_to_blocked(
        bases, CONTIGUITY, NUM_WARPS, WARP_SIZE, [n0, n1]
    )
    return blocked, shared


@gluon.constexpr_function
def _g_padded_layout(BM, GU, PAD):
    """FOLD's G buffer [BM, GU] (allocated two deep, as the K/V tiles): row-major, PAD
    elements (8 bytes) of padding after each row."""
    lg_u = GU.bit_length() - 1
    lg_m = BM.bit_length() - 1
    bases = [[0, 1 << i] for i in range(lg_u)] + [[1 << i, 0] for i in range(lg_m)]
    return gl.PaddedSharedLayout(
        interval_padding_pairs=[[GU, PAD]],
        offset_bases=bases,
        cga_layout=[],
        shape=[BM, GU],
    )


@gluon.constexpr_function
def _shuffled_kv_layouts(HEAD_SIZE, TILE_SIZE, NUM_WARPS, C, WARP_SIZE, GATHER):
    if GATHER:
        # A gathered tile carries a per-token page address. Direct-to-LDS only
        # lowers when that address is one scalar per lane, so the token axis has
        # to be one a lane does not span: split the tile into [outer, token, W]
        # and give the lane the W run alone.
        def blocked3(dim0, dim1):
            t1 = min(WARP_SIZE, dim1)
            t0 = WARP_SIZE // t1
            w0 = max(1, min(NUM_WARPS, dim0 // t0))
            return gl.BlockedLayout(
                size_per_thread=[1, 1, C],
                threads_per_warp=[t0, t1, 1],
                warps_per_cta=[w0, NUM_WARPS // w0, 1],
                order=[2, 1, 0],
            )

        flat3 = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[2, 1, 0]
        )
        return (
            blocked3(HEAD_SIZE // C, TILE_SIZE),
            blocked3(TILE_SIZE // C, HEAD_SIZE),
            flat3,
            flat3,
        )

    def blocked(cols):
        along_1 = max(1, min(NUM_WARPS, cols // (WARP_SIZE * C)))
        return gl.BlockedLayout(
            size_per_thread=[1, C],
            threads_per_warp=[1, WARP_SIZE],
            warps_per_cta=[NUM_WARPS // along_1, along_1],
            order=[1, 0],
        )

    flat = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    return blocked(TILE_SIZE * C), blocked(HEAD_SIZE * C), flat, flat


@gluon.constexpr_function
def _padded_kv_layouts(HEAD_SIZE, TILE_SIZE, NUM_WARPS, C, WARP_SIZE, FP8_KV):
    """Plain cache: padded shared layouts with a rotated basis, and the matching
    load layouts derived from the same bases the way CoalesceAsyncCopy would."""
    LG2_HS = HEAD_SIZE.bit_length() - 1
    LG2_TS = TILE_SIZE.bit_length() - 1
    LG2_NW = NUM_WARPS.bit_length() - 1
    LG2_WS = WARP_SIZE.bit_length() - 1

    # CDNA4 WARP_SIZE=64 -> 6 lane bits, split between the HEAD_SIZE and TILE_SIZE dims
    hs_lane = LG2_HS - (
        C.bit_length() - 1
    )  # lane bits on the HEAD_SIZE (contiguous) dim
    ts_lane = LG2_WS - hs_lane  # remaining lane bits for the TILE_SIZE dim
    ts_reg = LG2_TS - ts_lane - LG2_NW  # leftover reg bits for the TILE_SIZE dim

    # K shared [HEAD_SIZE, TILE_SIZE]
    blocked_k, shared_k = _padded_pair(
        HEAD_SIZE,
        TILE_SIZE,
        C,
        NUM_WARPS,
        WARP_SIZE,
        [1024, 16] if FP8_KV else [512, 8],
    )

    # V shared [TILE_SIZE, HEAD_SIZE] cannot reuse _padded_pair: dim1 (HEAD_SIZE)
    # is the identity one here, and dim0 (TILE_SIZE) rotates by v_N only within a
    # window of v_M bits, bits above v_M staying identity.
    if HEAD_SIZE <= TILE_SIZE:
        v_N = 1
    elif ts_reg >= ts_lane:
        v_N = LG2_NW + ts_reg
    else:
        v_N = LG2_NW
    v_M = v_N + ts_lane

    v_offset = [[0, 1 << i] for i in range(LG2_HS)] + [
        ([1 << ((i + v_N) % v_M), 0] if i < v_M else [1 << i, 0]) for i in range(LG2_TS)
    ]
    shared_v = gl.PaddedSharedLayout(
        interval_padding_pairs=[[1024, 32] if FP8_KV else [512, 32]],
        offset_bases=v_offset,
        cga_layout=[],
        shape=[TILE_SIZE, HEAD_SIZE],
    )
    blocked_v = _offset_bases_to_blocked(
        v_offset, C, NUM_WARPS, WARP_SIZE, [TILE_SIZE, HEAD_SIZE]
    )
    return blocked_k, blocked_v, shared_k, shared_v


@gluon.constexpr_function
def _legacy_kv_layouts(HEAD_SIZE, NUM_WARPS, C, WARP_SIZE, FP8_KV):
    """Fallback for a triton whose async_copy will not take a linear load layout:
    plain blocked loads over XOR-swizzled shared memory."""
    HEAD_SIZE_DIV = HEAD_SIZE // C
    blocked_v = gl.BlockedLayout(
        size_per_thread=[1, C],
        threads_per_warp=[WARP_SIZE // HEAD_SIZE_DIV, HEAD_SIZE_DIV],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    blocked_k = gl.BlockedLayout(
        size_per_thread=[C, 1],
        threads_per_warp=[HEAD_SIZE_DIV, WARP_SIZE // HEAD_SIZE_DIV],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    shared_k = gl.SwizzledSharedLayout(vec=C, per_phase=2, max_phase=8, order=[0, 1])
    shared_v = gl.SwizzledSharedLayout(
        vec=C, per_phase=1, max_phase=1 if not FP8_KV else 8, order=[1, 0]
    )
    return blocked_k, blocked_v, shared_k, shared_v


@gluon.constexpr_function
def _make_cdna4_kv_load_layouts(
    HEAD_SIZE,
    TILE_SIZE,
    NUM_WARPS,
    FP8_KV,
    WARP_SIZE=64,
    SHUFFLED=False,
    GATHER=False,
):
    """Load and shared layouts for CDNA4 async KV cache loading, as
    (blocked_k, blocked_v, shared_k, shared_v).

    Three paths:
     - a pre-shuffled cache
     - regular k cache with padded shared layout
     - swizzled shared layout
    """
    # elements per 128-bit vector load
    CONTIGUITY = 16 if FP8_KV else 8

    if SHUFFLED:
        return _shuffled_kv_layouts(
            HEAD_SIZE, TILE_SIZE, NUM_WARPS, CONTIGUITY, WARP_SIZE, GATHER
        )
    if TRITON_BEYOND_37 and ASYNC_COPY_SUPPORTS_DISTRIBUTED:
        return _padded_kv_layouts(
            HEAD_SIZE, TILE_SIZE, NUM_WARPS, CONTIGUITY, WARP_SIZE, FP8_KV
        )
    return _legacy_kv_layouts(HEAD_SIZE, NUM_WARPS, CONTIGUITY, WARP_SIZE, FP8_KV)


@aggregate
@strip_annotate
class AttentionConfig:
    """Layouts and derived constants for the unified attention kernel."""

    ARCH_NAME: gl.constexpr
    HEAD_SIZE: gl.constexpr
    BLOCK_SIZE: gl.constexpr
    BLOCK_M: gl.constexpr
    TILE_SIZE: gl.constexpr
    NUM_KV_BLOCKS: gl.constexpr
    NUM_QUERY_HEADS: gl.constexpr
    NUM_KV_HEADS: gl.constexpr
    SLIDING_WINDOW: gl.constexpr
    NUM_QUERIES_PER_KV: gl.constexpr
    BLOCK_Q: gl.constexpr
    RCP_LN2: gl.constexpr
    USE_SINKS: gl.constexpr
    WARP_SIZE: gl.constexpr
    NUM_WARPS: gl.constexpr
    qk_layout: gl.constexpr
    pv_layout: gl.constexpr

    q_layout: gl.constexpr
    k_layout: gl.constexpr
    v_layout: gl.constexpr
    p_layout: gl.constexpr

    Q_CACHE_MODIFIER: gl.constexpr
    KV_CACHE_MODIFIER: gl.constexpr
    USE_LOAD_BUFFER_OP: gl.constexpr
    USE_STORE_BUFFER_OP: gl.constexpr
    ALL_DECODE: gl.constexpr

    Q_FP8: gl.constexpr
    KV_FP8: gl.constexpr
    DOT_FP8: gl.constexpr
    K_WIDTH_QK: gl.constexpr
    K_WIDTH_PV: gl.constexpr
    CAUSAL: gl.constexpr
    NUM_MASKED_TILES: gl.constexpr
    NUM_BUFFERS: gl.constexpr
    MFMA_DIM: gl.constexpr
    SHUFFLED_KV_CACHE: gl.constexpr
    KV_SHUFFLE_WIDTH: gl.constexpr
    USE_SOFTCAP: gl.constexpr
    # constexpr so the allocated-once vLLM cache strides constant-fold into addressing
    stride_k_cache_0: gl.constexpr
    stride_k_cache_1: gl.constexpr
    stride_k_cache_2: gl.constexpr
    stride_k_cache_3: gl.constexpr
    stride_v_cache_0: gl.constexpr
    stride_v_cache_1: gl.constexpr
    stride_v_cache_2: gl.constexpr
    stride_v_cache_3: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        ARCH_NAME,
        NUM_WARPS,
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        NUM_QUERY_HEADS,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        USE_SINKS,
        USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP,
        ALL_DECODE,
        Q_FP8,
        KV_FP8,
        CAUSAL,
        NUM_BUFFERS,
        MFMA_DIM,
        SHUFFLED_KV_CACHE,
        KV_SHUFFLE_WIDTH,
        USE_SOFTCAP,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
        HEADS_PER_PROG=0,
    ):
        self.HEAD_SIZE = gl.constexpr(HEAD_SIZE)
        self.BLOCK_SIZE = gl.constexpr(BLOCK_SIZE)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.NUM_QUERY_HEADS = gl.constexpr(NUM_QUERY_HEADS)
        self.NUM_KV_HEADS = gl.constexpr(NUM_KV_HEADS)
        self.SLIDING_WINDOW = gl.constexpr(SLIDING_WINDOW)
        # Inkling2: the rows of one token in a block (row m is token m // this, head
        # head_base + m % this): all query heads of the KV head, or a group of them
        # (HEADS_PER_PROG) when a program takes only some heads over more tokens
        self.NUM_QUERIES_PER_KV = gl.constexpr(
            HEADS_PER_PROG if HEADS_PER_PROG > 0 else NUM_QUERY_HEADS // NUM_KV_HEADS
        )
        self.BLOCK_Q = gl.constexpr(BLOCK_Q)
        self.NUM_KV_BLOCKS = gl.constexpr(TILE_SIZE // BLOCK_SIZE)
        self.TILE_SIZE = gl.constexpr(TILE_SIZE)
        self.RCP_LN2 = gl.constexpr(1.4426950408889634)
        self.USE_LOAD_BUFFER_OP = gl.constexpr(USE_LOAD_BUFFER_OP)
        self.USE_STORE_BUFFER_OP = gl.constexpr(USE_STORE_BUFFER_OP)
        self.ALL_DECODE = gl.constexpr(ALL_DECODE)
        self.Q_FP8 = gl.constexpr(Q_FP8)
        self.KV_FP8 = gl.constexpr(KV_FP8)
        self.ARCH_NAME = gl.constexpr(ARCH_NAME)
        self.WARP_SIZE = gl.constexpr(64)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        self.DOT_FP8 = gl.constexpr(self.Q_FP8)
        self.MFMA_DIM = gl.constexpr(MFMA_DIM)
        self.SHUFFLED_KV_CACHE = gl.constexpr(SHUFFLED_KV_CACHE)
        self.KV_SHUFFLE_WIDTH = gl.constexpr(KV_SHUFFLE_WIDTH)
        self.USE_SOFTCAP = gl.constexpr(USE_SOFTCAP)
        # CDNA4 shapes: bf16 32x32x16 / 16x16x32, fp8 32x32x64 / 16x16x128.
        if MFMA_DIM == 32:
            mfma_instr = [32, 32, 16] if not self.DOT_FP8 else [32, 32, 64]
        else:
            mfma_instr = [16, 16, 32] if not self.DOT_FP8 else [16, 16, 128]
        if SHUFFLED_KV_CACHE:
            # Both operands read flat LDS, so use the width the kv cache shape enforces
            self.K_WIDTH_QK = gl.constexpr(KV_SHUFFLE_WIDTH)
            self.K_WIDTH_PV = gl.constexpr(KV_SHUFFLE_WIDTH)
        else:
            # K comes through swizzled LDS: take the widest read a lane can do, 16 B
            self.K_WIDTH_QK = gl.constexpr(16) if self.DOT_FP8 else gl.constexpr(8)
            if ALL_DECODE:
                self.K_WIDTH_PV = self.K_WIDTH_QK
            else:
                # P is the QK accumulator, whose contiguous run along the reduction
                # axis is 4 for every shape above, so 4 converts to the operand for
                # free. V is indifferent: ds_read_tr's granularity comes from the
                # instruction.
                self.K_WIDTH_PV = gl.constexpr(4)
        # The PV dot reduces over TILE_SIZE, so the tile has to supply at least the
        # instruction's K
        assert TILE_SIZE >= mfma_instr[2], (
            f"TILE_SIZE={TILE_SIZE} is below the MFMA K={mfma_instr[2]} of "
            f"{mfma_instr[0]}x{mfma_instr[1]}x{mfma_instr[2]} (MFMA_DIM={MFMA_DIM}): the PV "
            f"dot reduces over TILE_SIZE"
        )
        self.CAUSAL = gl.constexpr(CAUSAL)
        self.NUM_BUFFERS = gl.constexpr(NUM_BUFFERS)
        self.USE_SINKS = gl.constexpr(USE_SINKS)

        # calculate how many masked tiles we need, upper bound
        QUERY_SPAN = gl.constexpr((self.BLOCK_M - 1) // self.NUM_QUERIES_PER_KV + 1)
        self.NUM_MASKED_TILES = gl.constexpr(
            max(1, ((QUERY_SPAN + self.TILE_SIZE - 1) // self.TILE_SIZE))
        )
        self.qk_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=4,
                transposed=True,
                instr_shape=mfma_instr,
                warps_per_cta=[NUM_WARPS, 1],
            )
        )

        self.pv_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=4,
                transposed=True,
                instr_shape=mfma_instr,
                warps_per_cta=[NUM_WARPS, 1],
            )
        )
        self.q_layout = gl.constexpr(
            gl.DotOperandLayout(0, self.qk_layout, self.K_WIDTH_QK)
        )
        self.k_layout = gl.constexpr(
            gl.DotOperandLayout(1, self.qk_layout, self.K_WIDTH_QK)
        )
        self.v_layout = gl.constexpr(
            gl.DotOperandLayout(1, self.pv_layout, self.K_WIDTH_PV)
        )
        self.p_layout = gl.constexpr(
            gl.DotOperandLayout(0, self.pv_layout, self.K_WIDTH_PV)
        )

        self.Q_CACHE_MODIFIER = gl.constexpr(".cg")
        self.KV_CACHE_MODIFIER = gl.constexpr(".cg") if ALL_DECODE else gl.constexpr("")
        self.stride_k_cache_0 = gl.constexpr(stride_k_cache_0)
        self.stride_k_cache_1 = gl.constexpr(stride_k_cache_1)
        self.stride_k_cache_2 = gl.constexpr(stride_k_cache_2)
        self.stride_k_cache_3 = gl.constexpr(stride_k_cache_3)
        self.stride_v_cache_0 = gl.constexpr(stride_v_cache_0)
        self.stride_v_cache_1 = gl.constexpr(stride_v_cache_1)
        self.stride_v_cache_2 = gl.constexpr(stride_v_cache_2)
        self.stride_v_cache_3 = gl.constexpr(stride_v_cache_3)


@aggregate
@strip_annotate
class AsyncKVLoaderConfig:
    """Derived blocked / shared-memory layouts for the async KV load path.
    Only tuned for CDNA4. 2D (HEAD_SIZE, TILE_SIZE) / (TILE_SIZE, HEAD_SIZE)
    tile layouts from _make_cdna4_kv_load_layouts.
    """

    blocked_k: gl.constexpr
    blocked_v: gl.constexpr
    shared_k_layout: gl.constexpr
    shared_v_layout: gl.constexpr
    REMOVE_INDIRECT_ACCESS: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, cfg, REMOVE_INDIRECT_ACCESS):
        blocked_k, blocked_v, shared_k, shared_v = _make_cdna4_kv_load_layouts(
            cfg.HEAD_SIZE,
            cfg.TILE_SIZE,
            cfg.NUM_WARPS,
            cfg.KV_FP8,
            cfg.WARP_SIZE,
            cfg.SHUFFLED_KV_CACHE,
            cfg.TILE_SIZE != cfg.BLOCK_SIZE,
        )
        self.blocked_k = gl.constexpr(blocked_k)
        self.blocked_v = gl.constexpr(blocked_v)
        self.shared_k_layout = gl.constexpr(shared_k)
        self.shared_v_layout = gl.constexpr(shared_v)
        self.REMOVE_INDIRECT_ACCESS = gl.constexpr(REMOVE_INDIRECT_ACCESS)


@aggregate
@strip_annotate
class AsyncKVLoader:
    cfg: AttentionConfig
    kv_cfg: AsyncKVLoaderConfig
    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    block_tables_ptr_shifted: gl.tensor
    block_table_stride: gl.tensor
    k_shared: gl.shared_memory_descriptor
    v_shared: gl.shared_memory_descriptor
    k_base_offset: gl.tensor
    v_base_offset: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        kv_cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        k_shared,
        v_shared,
        k_base_offset,
        v_base_offset,
    ):
        self.cfg = cfg
        self.kv_cfg = kv_cfg
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.k_shared = k_shared
        self.v_shared = v_shared
        self.k_base_offset = k_base_offset
        self.v_base_offset = v_base_offset
        self.block_tables_ptr_shifted = block_tables_ptr_shifted
        self.block_table_stride = block_table_stride

    @gluon.jit
    def initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        kv_head_idx,
        num_blocks,
        REMOVE_INDIRECT_ACCESS,
    ):
        kv_cfg = AsyncKVLoaderConfig(cfg, REMOVE_INDIRECT_ACCESS)
        KW: gl.constexpr = cfg.KV_SHUFFLE_WIDTH
        if cfg.SHUFFLED_KV_CACHE:
            # HBM order, so a tile is one contiguous run; read un-shuffles by view.
            k_shape: gl.constexpr = [
                cfg.NUM_BUFFERS,
                cfg.HEAD_SIZE // KW,
                cfg.TILE_SIZE * KW,
            ]
            v_shape: gl.constexpr = [
                cfg.NUM_BUFFERS,
                cfg.TILE_SIZE // KW,
                cfg.HEAD_SIZE * KW,
            ]
        else:
            k_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.HEAD_SIZE, cfg.TILE_SIZE]
            v_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.TILE_SIZE, cfg.HEAD_SIZE]
        k_shared = gl.allocate_shared_memory(
            key_cache_ptr.type.element_ty, k_shape, layout=kv_cfg.shared_k_layout
        )
        v_shared = gl.allocate_shared_memory(
            value_cache_ptr.type.element_ty, v_shape, layout=kv_cfg.shared_v_layout
        )

        # Precompute KV load offsets (constant across tiles)
        offs_d_k = gl.arange(
            0, cfg.HEAD_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_k)
        )[:, None]
        offs_n_k = gl.arange(
            0, cfg.TILE_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_k)
        )[None, :]
        if cfg.SHUFFLED_KV_CACHE:
            # [.., HEAD_SIZE // W, TILE_SIZE, W]: row i is stride_k_cache_2 apart,
            # and within a row the shuffled bytes are already consecutive.
            rows_k = gl.arange(
                0, cfg.HEAD_SIZE // KW, layout=gl.SliceLayout(1, kv_cfg.blocked_k)
            )[:, None]
            cols_k = gl.arange(
                0, cfg.TILE_SIZE * KW, layout=gl.SliceLayout(0, kv_cfg.blocked_k)
            )[None, :]
            k_base_offset = (
                kv_head_idx * cfg.stride_k_cache_1
                + rows_k * cfg.stride_k_cache_2
                + cols_k
            )
        else:
            k_base_offset = (
                kv_head_idx * cfg.stride_k_cache_2
                + offs_d_k * cfg.stride_k_cache_3
                + offs_n_k * cfg.stride_k_cache_1
            )

        offs_d_v = gl.arange(
            0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_v)
        )[None, :]
        offs_n_v = gl.arange(
            0, cfg.TILE_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_v)
        )[:, None]
        if cfg.SHUFFLED_KV_CACHE:
            rows_v = gl.arange(
                0, cfg.TILE_SIZE // KW, layout=gl.SliceLayout(1, kv_cfg.blocked_v)
            )[:, None]
            cols_v = gl.arange(
                0, cfg.HEAD_SIZE * KW, layout=gl.SliceLayout(0, kv_cfg.blocked_v)
            )[None, :]
            v_base_offset = (
                kv_head_idx * cfg.stride_v_cache_1
                + rows_v * cfg.stride_v_cache_2
                + cols_v
            )
        else:
            v_base_offset = (
                kv_head_idx * cfg.stride_v_cache_2
                + offs_d_v * cfg.stride_v_cache_3
                + offs_n_v * cfg.stride_v_cache_1
            )

        return AsyncKVLoader(
            cfg,
            kv_cfg,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr_shifted,
            block_table_stride,
            k_shared,
            v_shared,
            k_base_offset,
            v_base_offset,
        )

    @gluon.jit
    def load_k_to_shared(self, k_offset, buffer_id=0):
        # Async copy K tile from global to shared memory
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr,
                self.k_base_offset + k_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr + self.k_base_offset + k_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_v_to_shared(self, v_offset, buffer_id=0):
        # Async copy V tile from global to shared memory
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr,
                self.v_base_offset + v_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr + self.v_base_offset + v_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def k_tile(self, buffer_id):
        # [HEAD_SIZE // W, TILE_SIZE * W] -> [HEAD_SIZE, TILE_SIZE]
        KW: gl.constexpr = self.cfg.KV_SHUFFLE_WIDTH
        if self.cfg.SHUFFLED_KV_CACHE:
            return (
                self.k_shared.index(buffer_id)
                .reshape((self.cfg.HEAD_SIZE // KW, self.cfg.TILE_SIZE, KW))
                .permute((0, 2, 1))
                .reshape((self.cfg.HEAD_SIZE, self.cfg.TILE_SIZE))
            )
        else:
            return self.k_shared.index(buffer_id)

    @gluon.jit
    def v_tile(self, buffer_id):
        # [TILE_SIZE // W, HEAD_SIZE * W] -> [TILE_SIZE, HEAD_SIZE]
        KW: gl.constexpr = self.cfg.KV_SHUFFLE_WIDTH
        if self.cfg.SHUFFLED_KV_CACHE:
            return (
                self.v_shared.index(buffer_id)
                .reshape((self.cfg.TILE_SIZE // KW, self.cfg.HEAD_SIZE, KW))
                .permute((0, 2, 1))
                .reshape((self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE))
            )
        else:
            return self.v_shared.index(buffer_id)

    @gluon.jit
    def load_k_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        # Wait for async K copy and load from shared memory
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.k_tile(buffer_id), self.cfg.k_layout
            )
        else:
            raw = self.k_tile(buffer_id).load(layout=self.cfg.k_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_v_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        # Wait for async V copy and load from shared memory
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.v_tile(buffer_id), self.cfg.v_layout
            )
        else:
            raw = self.v_tile(buffer_id).load(layout=self.cfg.v_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_block_ids(self, i):
        if self.kv_cfg.REMOVE_INDIRECT_ACCESS:
            blk = i
        else:
            # clamp to the last column so the loop's j+2 prefetch
            # never reads past the (padded) block table
            if self.cfg.ALL_DECODE:
                i = gl.minimum(i, self.block_table_stride - 1)
            blk = gl.load(self.block_tables_ptr_shifted + i)
        # For >2 GB caches (not USE_LOAD_BUFFER_OP) this is the one term that can exceed int32
        if self.cfg.USE_LOAD_BUFFER_OP:
            return blk * self.cfg.stride_k_cache_0
        else:
            return blk.to(gl.int64) * self.cfg.stride_k_cache_0


@aggregate
@strip_annotate
class AsyncGatherKVLoader:
    """Async CDNA4 KV loader supporting TILE_SIZE != BLOCK_SIZE.

    Works for:
        TILE_SIZE > BLOCK_SIZE
        TILE_SIZE < BLOCK_SIZE
    """

    cfg: AttentionConfig
    kv_cfg: AsyncKVLoaderConfig
    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    block_tables_ptr_shifted: gl.tensor
    block_table_stride: gl.tensor
    k_shared: gl.shared_memory_descriptor
    v_shared: gl.shared_memory_descriptor
    k_head_d_offset: gl.tensor
    v_head_d_offset: gl.tensor
    offs_n_k: gl.tensor
    offs_n_v: gl.tensor
    num_blocks: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        kv_cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        k_shared,
        v_shared,
        k_head_d_offset,
        v_head_d_offset,
        offs_n_k,
        offs_n_v,
        num_blocks,
    ):
        self.cfg = cfg
        self.kv_cfg = kv_cfg
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.block_tables_ptr_shifted = block_tables_ptr_shifted
        self.block_table_stride = block_table_stride
        self.k_shared = k_shared
        self.v_shared = v_shared
        self.k_head_d_offset = k_head_d_offset
        self.v_head_d_offset = v_head_d_offset
        self.offs_n_k = offs_n_k
        self.offs_n_v = offs_n_v
        self.num_blocks = num_blocks

    @gluon.jit
    def initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        kv_head_idx,
        num_blocks,
        REMOVE_INDIRECT_ACCESS,
    ):
        kv_cfg = AsyncKVLoaderConfig(cfg, REMOVE_INDIRECT_ACCESS)
        KW: gl.constexpr = cfg.KV_SHUFFLE_WIDTH
        if cfg.SHUFFLED_KV_CACHE:
            k_shape: gl.constexpr = [
                cfg.NUM_BUFFERS,
                cfg.HEAD_SIZE // KW,
                cfg.TILE_SIZE,
                KW,
            ]
            v_shape: gl.constexpr = [
                cfg.NUM_BUFFERS,
                cfg.TILE_SIZE // KW,
                cfg.HEAD_SIZE,
                KW,
            ]
        else:
            k_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.HEAD_SIZE, cfg.TILE_SIZE]
            v_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.TILE_SIZE, cfg.HEAD_SIZE]
        k_shared = gl.allocate_shared_memory(
            key_cache_ptr.type.element_ty, k_shape, layout=kv_cfg.shared_k_layout
        )
        v_shared = gl.allocate_shared_memory(
            value_cache_ptr.type.element_ty, v_shape, layout=kv_cfg.shared_v_layout
        )
        if cfg.SHUFFLED_KV_CACHE:
            # Shuffled K is [.., HEAD_SIZE // W, BLOCK_SIZE, W]. The tile keeps
            # that shape so the token index sits on its own axis, which is what
            # load_block_ids turns into a page plus a within-page token.
            bk: gl.constexpr = kv_cfg.blocked_k
            rows_k = gl.arange(
                0,
                cfg.HEAD_SIZE // KW,
                layout=gl.SliceLayout(1, gl.SliceLayout(2, bk)),
            )[:, None, None]
            toks_k = gl.arange(
                0, cfg.TILE_SIZE, layout=gl.SliceLayout(0, gl.SliceLayout(2, bk))
            )[None, :, None]
            lane_k = gl.arange(0, KW, layout=gl.SliceLayout(0, gl.SliceLayout(1, bk)))[
                None, None, :
            ]
            offs_n_k = toks_k
            k_head_d_offset = (
                kv_head_idx * cfg.stride_k_cache_1
                + rows_k * cfg.stride_k_cache_2
                + lane_k
            )
            # Shuffled V is [.., BLOCK_SIZE // W, HEAD_SIZE, W]: a row is a group
            # of W consecutive tokens whose whole d axis is contiguous, so only
            # the group index needs the page.
            bv: gl.constexpr = kv_cfg.blocked_v
            rows_v = gl.arange(
                0,
                cfg.TILE_SIZE // KW,
                layout=gl.SliceLayout(1, gl.SliceLayout(2, bv)),
            )[:, None, None]
            cols_v = gl.arange(
                0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, gl.SliceLayout(2, bv))
            )[None, :, None]
            lane_v = gl.arange(0, KW, layout=gl.SliceLayout(0, gl.SliceLayout(1, bv)))[
                None, None, :
            ]
            offs_n_v = rows_v * KW
            v_head_d_offset = (
                kv_head_idx * cfg.stride_v_cache_1
                + cols_v * cfg.stride_v_cache_3
                + lane_v
            )
        else:
            offs_d_k = gl.arange(
                0, cfg.HEAD_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_k)
            )[:, None]
            offs_n_k = gl.arange(
                0, cfg.TILE_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_k)
            )[None, :]
            k_head_d_offset = (
                kv_head_idx * cfg.stride_k_cache_2 + offs_d_k * cfg.stride_k_cache_3
            )

            offs_d_v = gl.arange(
                0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_v)
            )[None, :]
            offs_n_v = gl.arange(
                0, cfg.TILE_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_v)
            )[:, None]
            v_head_d_offset = (
                kv_head_idx * cfg.stride_v_cache_2 + offs_d_v * cfg.stride_v_cache_3
            )

        return AsyncGatherKVLoader(
            cfg,
            kv_cfg,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr_shifted,
            block_table_stride,
            k_shared,
            v_shared,
            k_head_d_offset,
            v_head_d_offset,
            offs_n_k,
            offs_n_v,
            num_blocks,
        )

    @gluon.jit
    def k_tile(self, buffer_id):
        # [HEAD_SIZE // W, TILE_SIZE, W] -> [HEAD_SIZE, TILE_SIZE]
        if self.cfg.SHUFFLED_KV_CACHE:
            return (
                self.k_shared.index(buffer_id)
                .permute((0, 2, 1))
                .reshape((self.cfg.HEAD_SIZE, self.cfg.TILE_SIZE))
            )
        else:
            return self.k_shared.index(buffer_id)

    @gluon.jit
    def v_tile(self, buffer_id):
        # [TILE_SIZE // W, HEAD_SIZE, W] -> [TILE_SIZE, HEAD_SIZE]
        if self.cfg.SHUFFLED_KV_CACHE:
            return (
                self.v_shared.index(buffer_id)
                .permute((0, 2, 1))
                .reshape((self.cfg.TILE_SIZE, self.cfg.HEAD_SIZE))
            )
        else:
            return self.v_shared.index(buffer_id)

    @gluon.jit
    def load_k_to_shared(self, k_offset, buffer_id=0):
        # load_block_ids returns the (k, v) offset pair
        k_offset_tensor = k_offset[0]
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr,
                k_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr + k_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_v_to_shared(self, v_offset, buffer_id=0):
        v_offset_tensor = v_offset[1]
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr,
                v_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr + v_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_k_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.k_tile(buffer_id), self.cfg.k_layout
            )
        else:
            raw = self.k_tile(buffer_id).load(layout=self.cfg.k_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_v_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.v_tile(buffer_id), self.cfg.v_layout
            )
        else:
            raw = self.v_tile(buffer_id).load(layout=self.cfg.v_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_block_ids(self, i):
        # The loop calls this two tiles ahead of the copy that uses it
        seq_offset_k = i * self.cfg.TILE_SIZE + self.offs_n_k
        seq_offset_v = i * self.cfg.TILE_SIZE + self.offs_n_v
        # clamp so the loop's j+2 prefetch never reads past the block table
        block_table_idx_k = gl.minimum(
            seq_offset_k // self.cfg.BLOCK_SIZE, self.block_table_stride - 1
        ).to(gl.int32)
        block_table_idx_v = gl.minimum(
            seq_offset_v // self.cfg.BLOCK_SIZE, self.block_table_stride - 1
        ).to(gl.int32)
        block_ids_k = gl.amd.cdna4.buffer_load(
            ptr=self.block_tables_ptr_shifted, offsets=block_table_idx_k
        )
        block_ids_v = gl.amd.cdna4.buffer_load(
            ptr=self.block_tables_ptr_shifted, offsets=block_table_idx_v
        )
        if self.cfg.SHUFFLED_KV_CACHE:
            within_block_k = (
                seq_offset_k % self.cfg.BLOCK_SIZE
            ) * self.cfg.stride_k_cache_3
            within_block_v = (
                (seq_offset_v % self.cfg.BLOCK_SIZE) // self.cfg.KV_SHUFFLE_WIDTH
            ) * self.cfg.stride_v_cache_2
        else:
            within_block_k = (
                seq_offset_k % self.cfg.BLOCK_SIZE
            ) * self.cfg.stride_k_cache_1
            within_block_v = (
                seq_offset_v % self.cfg.BLOCK_SIZE
            ) * self.cfg.stride_v_cache_1
        # Widen the block index for >2 GB caches (constexpr stride stays baked in).
        if self.cfg.USE_LOAD_BUFFER_OP:
            block_base_k = block_ids_k * self.cfg.stride_k_cache_0
            block_base_v = block_ids_v * self.cfg.stride_v_cache_0
        else:
            block_base_k = block_ids_k.to(gl.int64) * self.cfg.stride_k_cache_0
            block_base_v = block_ids_v.to(gl.int64) * self.cfg.stride_v_cache_0
        return (
            self.k_head_d_offset + within_block_k + block_base_k,
            self.v_head_d_offset + within_block_v + block_base_v,
        )


@aggregate
@strip_annotate
class AttentionProgram:
    cfg: AttentionConfig

    q: gl.tensor

    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    output_ptr: gl.tensor

    tile_start: gl.tensor
    tile_end: gl.tensor
    safe_tile_end: gl.tensor
    query_mask_qk: gl.tensor
    context_len_q_pos_qk: gl.tensor
    QK_scale: gl.tensor
    SM_scale: gl.tensor
    SOFTCAP: gl.tensor
    SOFTCAP_SCALE: gl.tensor
    out_scale: gl.tensor
    v_descale: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        tile_start,
        tile_end,
        safe_tile_end,
        query_mask_qk,
        context_len_q_pos_qk,
        QK_scale,
        SM_scale,
        SOFTCAP,
        SOFTCAP_SCALE,
        out_scale,
        v_descale,
    ):
        self.cfg = cfg
        self.q = q
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.output_ptr = output_ptr
        self.tile_start = tile_start
        self.tile_end = tile_end
        self.safe_tile_end = safe_tile_end
        self.query_mask_qk = query_mask_qk
        self.context_len_q_pos_qk = context_len_q_pos_qk
        self.QK_scale = QK_scale
        self.SM_scale = SM_scale
        self.SOFTCAP = SOFTCAP
        self.SOFTCAP_SCALE = SOFTCAP_SCALE
        self.out_scale = out_scale
        self.v_descale = v_descale

    @gluon.jit
    def initialize(
        cfg,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        q_descale_ptr,
        k_descale_ptr,
        v_descale_ptr,
        out_scale_ptr,
        SCALE,
        SOFTCAP,
        max_seq_prefix_len,
        q_block_local_idx,
        cur_batch_query_len,
        context_len,
        query_pos,
        query_mask,
        cur_batch_in_all_start_index,
        kv_head_idx,
        output_stride_0,
        output_stride_1,
        split_idx=0,
        NUM_SPLITS: gl.constexpr = 1,
        PRESCALED: gl.constexpr = False,
    ):
        num_tiles = (max_seq_prefix_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
        tile_start = 0
        tile_end = num_tiles
        if cfg.CAUSAL:
            if cfg.SLIDING_WINDOW > 0:
                qpos_lo = q_block_local_idx * cfg.BLOCK_Q
                qpos_hi = gl.minimum(
                    qpos_lo + (cfg.BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV,
                    cur_batch_query_len - 1,
                )
                first_allowed_key = context_len + qpos_lo - cfg.SLIDING_WINDOW + 1
                last_allowed_key = context_len + qpos_hi
                tile_start = gl.maximum(0, first_allowed_key // cfg.TILE_SIZE)
                tile_end = gl.minimum(
                    (last_allowed_key // cfg.TILE_SIZE) + 1, num_tiles
                )

            query_pos_qk = gl.convert_layout(
                query_pos, gl.SliceLayout(1, cfg.qk_layout)
            )[:, None]
            query_mask_qk = gl.convert_layout(query_mask, cfg.qk_layout)

            context_len_q_pos_qk = context_len + query_pos_qk

            min_causal_pos = context_len + q_block_local_idx * cfg.BLOCK_Q
            safe_tile_end = (min_causal_pos + 1) // cfg.TILE_SIZE

        else:
            context_len_q_pos_qk = max_seq_prefix_len - 1

            tile_start = 0
            tile_end = (max_seq_prefix_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
            # Last tile is almost never safe
            safe_tile_end = tile_end - 1
            query_pos_qk = gl.convert_layout(
                query_pos, gl.SliceLayout(1, cfg.qk_layout)
            )[:, None]
            query_mask_qk = gl.convert_layout(query_mask, cfg.qk_layout)

        # Split-KV: carve the sequence as reduce_segments does, so every query
        # block of a sequence agrees on the split boundaries
        if NUM_SPLITS > 1:
            seq_len = context_len + cur_batch_query_len
            if cfg.SLIDING_WINDOW > 0:
                # only the window's tiles: no row sees a key before row 0's first
                kv_lo = gl.maximum(context_len - cfg.SLIDING_WINDOW + 1, 0)
                tile_lo = kv_lo // cfg.TILE_SIZE
                seq_tiles = (seq_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
                tiles_per_split = (seq_tiles - tile_lo + NUM_SPLITS - 1) // NUM_SPLITS
                split_start = tile_lo + split_idx * tiles_per_split
            else:
                split_len = NUM_SPLITS * cfg.TILE_SIZE
                tiles_per_split = (seq_len + split_len - 1) // split_len
                split_start = split_idx * tiles_per_split
            tile_end = gl.minimum(split_start + tiles_per_split, tile_end)
            tile_start = gl.maximum(split_start, tile_start)

        safe_tile_end = gl.minimum(safe_tile_end, tile_end - 1)
        safe_tile_end = gl.maximum(safe_tile_end, tile_start)

        QK_scale = cfg.RCP_LN2 * SCALE

        if q_descale_ptr is not None:
            QK_scale = QK_scale * gl.load(q_descale_ptr)
        if k_descale_ptr is not None:
            QK_scale = QK_scale * gl.load(k_descale_ptr)

        if cfg.USE_SOFTCAP:
            # the cap consumes QK_scale, leaving the softmax the log2 conversion;
            # folding the divide in here keeps the tanh to a multiply per element
            SM_scale = cfg.RCP_LN2
            SOFTCAP_SCALE = 2.0 * QK_scale / SOFTCAP
        else:
            SM_scale = QK_scale
            SOFTCAP_SCALE = QK_scale
        if PRESCALED:
            # Inkling2: the score tile is already SCALE * qk + bias (_add_rel_bias)
            SM_scale = cfg.RCP_LN2

        if out_scale_ptr is not None:
            out_scale = 1.0 / gl.load(out_scale_ptr)
        else:
            out_scale = 1.0
        v_descale = 1.0
        if v_descale_ptr is not None:
            v_descale = gl.load(v_descale_ptr)
            out_scale = out_scale * v_descale

        return AttentionProgram(
            cfg,
            q,
            key_cache_ptr,
            value_cache_ptr,
            output_ptr,
            tile_start,
            tile_end,
            safe_tile_end,
            query_mask_qk,
            context_len_q_pos_qk,
            QK_scale,
            SM_scale,
            SOFTCAP,
            SOFTCAP_SCALE,
            out_scale,
            v_descale,
        )

    @gluon.jit
    def compute_qk(self, k):
        S = gl.zeros(
            [self.cfg.BLOCK_M, self.cfg.TILE_SIZE],
            dtype=gl.float32,
            layout=self.cfg.qk_layout,
        )
        if not self.cfg.DOT_FP8:
            S = gl.amd.cdna4.mfma(self.q, k, S)
        else:
            S = gl.amd.cdna4.mfma_scaled(
                a=self.q,
                a_scale=None,
                a_format="e4m3",
                b=k,
                b_scale=None,
                b_format="e4m3",
                acc=S,
            )
        if self.cfg.USE_SOFTCAP:
            # before any mask: tanh(-inf) is -1, which would undo it
            S = self.apply_softcap(S)
        return S

    @gluon.jit
    def apply_softcap(self, S):
        # softcap * tanh(score / softcap), as (e - 1)/(e + 1) with e = 2**(2d) since
        # 2**-d is 1/2**d, so one exp2 instead of two, reusing the log2 in the scale.
        # Returns natural units, which is why SM_scale drops to RCP_LN2.
        e = gl.exp2(S * self.SOFTCAP_SCALE)
        return self.SOFTCAP * (e - 1.0) / (e + 1.0)

    @gluon.jit
    def apply_mask_qk(self, S, j, CAUSAL_EDGE: gl.constexpr = False):
        # one threshold per row (each lane holds one row), so a compare and a select
        # per score: key col of tile j is visible iff rel - SW < col <= rel
        col = gl.arange(0, self.cfg.TILE_SIZE, layout=gl.SliceLayout(0, S.type.layout))[
            None, :
        ]
        rel = self.context_len_q_pos_qk - j * self.cfg.TILE_SIZE
        seq_mask = col <= rel
        if self.cfg.SLIDING_WINDOW > 0:
            # a causal-edge tile's keys are all within every row's window when the
            # window outspans a tile plus the block's query span
            WIDE: gl.constexpr = self.cfg.SLIDING_WINDOW > (
                self.cfg.TILE_SIZE
                + (self.cfg.BLOCK_M - 1) // self.cfg.NUM_QUERIES_PER_KV
                + 1
            )
            if not (CAUSAL_EDGE and WIDE):
                seq_mask = seq_mask & (col > rel - self.cfg.SLIDING_WINDOW)
        S = gl.where(seq_mask, S, float("-inf"))
        return S

    @gluon.jit
    def apply_window_mask(self, S, j):
        # a causally safe tile at the window's far edge: only the window bound
        col = gl.arange(0, self.cfg.TILE_SIZE, layout=gl.SliceLayout(0, S.type.layout))[
            None, :
        ]
        thr = self.context_len_q_pos_qk - (
            j * self.cfg.TILE_SIZE + self.cfg.SLIDING_WINDOW
        )
        return gl.where(col > thr, S, float("-inf"))

    @gluon.jit
    def softmax_part0(self, S, M, scale, MASKED: gl.constexpr = True):
        # Inkling2: M is kept in log2 units (the scaled row max), so a tile may bring its own
        # scale: the far tiles pass SCALE * log2(e) and skip the separate SCALE multiply.
        # scale > 0, so max(S) * scale is the max of S * scale.
        if self.cfg.USE_SINKS:
            return self.softmax_part0_cdna4(S, M)
        m = reduce_max_prop_nan(S, -1)
        m_ij = elementwise_max_prop_nan(M, m * scale)
        if MASKED:
            # Guard against all-masked rows (an unmasked tile's max is finite)
            m_ij = gl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = gl.exp2(S * scale - m_ij[:, None])
        alpha = gl.exp2(M - m_ij)
        return p, alpha, m_ij

    @gluon.jit
    def softmax_part0_cdna4(self, S, M):
        # QK_scale > 0, so scaling the reduced vector is equivalent to scaling the tile.
        # Delaying the scaling fixes certain compilation issues
        m_ij = gl.maximum(M, gl.max(S, axis=1) * self.SM_scale)
        m_ij = gl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = gl.exp2(S * self.SM_scale - m_ij[:, None])
        alpha = gl.exp2(M - m_ij)
        return p, alpha, m_ij

    @gluon.jit
    def softmax_part1(self, p, L, acc, alpha, target_dtype=gl.bfloat16):
        acc = acc * alpha[:, None]
        l_ij = gl.sum(p, 1)
        if target_dtype != gl.bfloat16:
            p = p.to(target_dtype)
        else:
            # Inkling2: round to nearest; truncation costs ~3e-3 relative error in o
            p = p.to(target_dtype)
        L = L * alpha + l_ij
        return p, L, acc

    @gluon.jit
    def compute_pv(self, p, v, acc):
        p = gl.convert_layout(p, self.cfg.p_layout, assert_trivial=False)
        if not self.cfg.DOT_FP8:
            return gl.amd.cdna4.mfma(p, v, acc)
        else:
            return gl.amd.cdna4.mfma_scaled(
                a=p,
                a_scale=None,
                a_format="e4m3",
                b=v,
                b_scale=None,
                b_format="e4m3",
                acc=acc,
            )

    @gluon.jit
    def store_output(
        self,
        out,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        kv_head_idx,
        cur_batch_query_len,
        output_stride_0,
        output_stride_1,
    ):
        casted_out = out.to(self.output_ptr.dtype.element_ty)

        layout: gl.constexpr = self.cfg.pv_layout
        offs_m_out = gl.arange(0, self.cfg.BLOCK_M, layout=gl.SliceLayout(1, layout))
        offs_d_out = gl.arange(0, self.cfg.HEAD_SIZE, layout=gl.SliceLayout(0, layout))
        query_pos_out = (
            q_block_local_idx * self.cfg.BLOCK_Q
            + offs_m_out // self.cfg.NUM_QUERIES_PER_KV
        )
        query_offset_0_out = cur_batch_in_all_start_index + query_pos_out
        query_offset_1_out = (
            kv_head_idx * self.cfg.NUM_QUERIES_PER_KV
            + offs_m_out % self.cfg.NUM_QUERIES_PER_KV
        )
        o_offs = (
            query_offset_0_out[:, None] * output_stride_0
            + query_offset_1_out[:, None] * output_stride_1
            + offs_d_out[None, :]
        )
        query_mask_0_out = query_pos_out < cur_batch_query_len
        query_mask_1_out = query_offset_1_out < self.cfg.NUM_QUERY_HEADS
        o_mask = query_mask_0_out[:, None] & query_mask_1_out[:, None]
        if self.cfg.USE_STORE_BUFFER_OP:
            gl.amd.cdna4.buffer_store(
                casted_out, self.output_ptr, offsets=o_offs, mask=o_mask
            )
        else:
            gl.store(self.output_ptr + o_offs, casted_out, mask=o_mask)

    @gluon.jit
    def store_partial(
        self,
        M,
        L,
        acc,
        partial_m_ptr,
        partial_l_ptr,
        partial_acc_ptr,
        split_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        kv_head_idx,
        cur_batch_query_len,
        NUM_SPLITS: gl.constexpr,
    ):
        """Split-KV partials: store the un-reduced M (row max), L (exp sum) and acc
        (un-normalized PV accumulator) for this split. The cross-split reduction is
        done later by the shared Triton reduce_segments.

        Buffers are contiguous:
            partial_acc : [num_tokens, NUM_QUERY_HEADS, NUM_SPLITS, HEAD_SIZE]
            partial_m/l : [num_tokens, NUM_QUERY_HEADS, NUM_SPLITS]
        """
        cfg: gl.constexpr = self.cfg
        # The reduce takes no scale, so the partial max leaves here in log2 space,
        # where both softmax paths keep it (Inkling2).
        # no visible key in this split: keep the guarded 0 out of the reduce max
        M = gl.where(L > 0.0, M, float("-inf"))
        layout: gl.constexpr = cfg.pv_layout
        offs_m = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, layout))
        offs_d = gl.arange(0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, layout))
        query_pos = q_block_local_idx * cfg.BLOCK_Q + offs_m // cfg.NUM_QUERIES_PER_KV
        query_offset_0 = cur_batch_in_all_start_index + query_pos
        query_offset_1 = (
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m % cfg.NUM_QUERIES_PER_KV
        )
        row_mask = (query_pos < cur_batch_query_len) & (
            query_offset_1 < cfg.NUM_QUERY_HEADS
        )

        # acc: [BLOCK_M, HEAD_SIZE]
        acc_stride_0: gl.constexpr = cfg.NUM_QUERY_HEADS * NUM_SPLITS * cfg.HEAD_SIZE
        acc_stride_1: gl.constexpr = NUM_SPLITS * cfg.HEAD_SIZE
        acc_offs = (
            query_offset_0[:, None] * acc_stride_0
            + query_offset_1[:, None] * acc_stride_1
            + split_idx * cfg.HEAD_SIZE
            + offs_d[None, :]
        )
        gl.store(
            partial_acc_ptr + acc_offs, acc * self.v_descale, mask=row_mask[:, None]
        )

        ml_stride_0: gl.constexpr = cfg.NUM_QUERY_HEADS * NUM_SPLITS
        ml_offs = query_offset_0 * ml_stride_0 + query_offset_1 * NUM_SPLITS + split_idx
        gl.store(partial_m_ptr + ml_offs, M, mask=row_mask)
        gl.store(partial_l_ptr + ml_offs, L, mask=row_mask)


@gluon.jit
def _load_rel_bias(j, bias_ptr, b_row, b_key0, b_pos, b_ok, TILE_SIZE: gl.constexpr):
    """The bias tile of key tile j. Row r's bias of key n sits at b_row[r] + n of the sheared
    buffer (keys from b_key0[r] on); rows or keys outside the request load 0 (masked later).
    The b_* rows are in a blocked layout, so a row's keys load as 16-byte runs."""
    keys = (
        j * TILE_SIZE
        + gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, b_row.type.layout))[None, :]
    )
    keep = b_ok & (keys >= b_key0) & (keys <= b_pos)
    return gl.amd.cdna4.buffer_load(
        ptr=bias_ptr, offsets=b_row + keys, mask=keep, other=0.0
    )


@gluon.jit
def _rel_bias_to_shared(dest, j, bias_ptr, b_row, TILE_SIZE: gl.constexpr):
    """The bias tile of key tile j as an async copy into LDS, its own commit group (drained by
    the loop's wait_group(0)); a register buffer_load between the K/V copies would serialise
    with them. Unmasked (a masked copy does not lower on Triton 3.7): window keys never sit
    below key0 (key0 <= pos - 1032 < pos - 1023), so a value read outside [key0, pos] lands on
    a key the window or causal mask sets to -inf; reads outside the buffer return 0."""
    keys = (
        j * TILE_SIZE
        + gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, b_row.type.layout))[None, :]
    )
    gl.amd.cdna4.async_copy.buffer_load_to_shared(dest, bias_ptr, b_row + keys)
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _fold_bias_to_shared(
    dest, j, r_a, wt_ptr, g_base0, TILE_SIZE: gl.constexpr, REL_E: gl.constexpr
):
    """FOLD: G[m, u] = r_m . proj[:, d0 + u], d0 = g_base0 - j * TILE_SIZE, for the key tile j,
    as bf16 in LDS (one K = d_rel MFMA, the producer's instruction, so bitwise its bias); row m's
    bias of tile key c is then G[m, t_m + TILE_SIZE - 1 - c] (_score_tile). Distances outside
    [0, REL_E) give 0: their keys are masked (causal, or past the window). Computing only the
    TILE_SIZE + BLOCK_Q - 1 columns the gather reads (two MFMAs) was no faster (MI350X)."""
    gmfma: gl.constexpr = r_a.type.layout.parent
    BM: gl.constexpr = r_a.shape[0]
    D_REL: gl.constexpr = r_a.shape[1]
    GU: gl.constexpr = dest.shape[1]
    NW: gl.constexpr = gl.num_warps()
    # Inkling2: w loads straight into the MFMA B-operand layout (8 contiguous d_rel values, 16 B,
    # per lane), so no convert through LDS and no barrier per key tile
    # (with 8 warps, where G's warps split its columns; at 4 warps every warp would load all of
    # w, and the blocked load plus convert measured no slower there)
    w_op: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=gmfma, k_width=8)
    if NW * 32 > BM:
        kk = gl.arange(0, D_REL, layout=gl.SliceLayout(1, w_op))
        d = g_base0 - j * TILE_SIZE + gl.arange(0, GU, layout=gl.SliceLayout(0, w_op))
        w = gl.load(
            wt_ptr + d[None, :] * D_REL + kk[:, None],
            mask=((d >= 0) & (d < REL_E))[None, :],
            other=0.0,
        )
    else:
        blk_w: gl.constexpr = gl.BlockedLayout(
            [8, 1], [D_REL // 8, 64 // (D_REL // 8)], [1, NW], [0, 1]
        )
        kk = gl.arange(0, D_REL, layout=gl.SliceLayout(1, blk_w))
        d = g_base0 - j * TILE_SIZE + gl.arange(0, GU, layout=gl.SliceLayout(0, blk_w))
        w = gl.convert_layout(
            gl.load(
                wt_ptr + d[None, :] * D_REL + kk[:, None],
                mask=((d >= 0) & (d < REL_E))[None, :],
                other=0.0,
            ),
            w_op,
        )
    g = gl.amd.cdna4.mfma(
        r_a,
        w,
        gl.zeros([BM, GU], gl.float32, layout=gmfma),
    )
    dest.store(g.to(dest.dtype))


@gluon.jit
def _load_fold_w(
    j,
    wt_ptr,
    g_base0,
    gmfma: gl.constexpr,
    D_REL: gl.constexpr,
    GU: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    REL_E: gl.constexpr,
):
    """FOLD: the G MFMA's B operand [2 * d_rel, GU] of key tile j, read straight into the
    operand layout (16-byte runs along d_rel; every warp reads its own copy), so no LDS
    round trip. Column v holds proj row e = g_base0 - j * TILE_SIZE - v (descending, so the
    bias run of a row reads upwards) in rows k < d_rel, and row e + 1 in rows k >= d_rel
    (the odd-token copy, see the r operand). Issued one key tile ahead of its use.
    D_REL here is the operand's K: twice d_rel."""
    DR: gl.constexpr = D_REL // 2
    wl: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=gmfma, k_width=8)
    kk = gl.arange(0, D_REL, layout=gl.SliceLayout(1, wl))
    e = g_base0 - j * TILE_SIZE - gl.arange(0, GU, layout=gl.SliceLayout(0, wl))
    d = e[None, :] + (kk // DR)[:, None]
    # row (e + k // DR), column k % DR: e * DR + k
    offs = e[None, :] * DR + kk[:, None]
    ok = (d >= 0) & (d < REL_E)
    # no `other`: a masked lane reads out of the buffer's range, which returns 0, so no
    # select waits on the load (a vmcnt that would drain the K/V copies issued before it)
    return gl.amd.cdna4.buffer_load(ptr=wt_ptr, offsets=offs, mask=ok)


@gluon.jit
def _fold_g_store1(dest, r_a, w):
    """FOLD: G = r . w (one K = d_rel MFMA per 32 columns) as bf16 into dest."""
    gmfma: gl.constexpr = r_a.type.layout.parent
    BM: gl.constexpr = r_a.shape[0]
    GU: gl.constexpr = w.shape[1]
    g = gl.amd.cdna4.mfma(r_a, w, gl.zeros([BM, GU], gl.float32, layout=gmfma))
    dest.store(g.to(dest.dtype))


@gluon.jit
def _fold_w(
    j,
    wt_ptr,
    g_base0,
    gmfma: gl.constexpr,
    D_REL: gl.constexpr,
    GU: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    REL_E: gl.constexpr,
):
    """The proj rows of key tile j's G."""
    return _load_fold_w(j, wt_ptr, g_base0, gmfma, D_REL, GU, TILE_SIZE, REL_E)


@gluon.jit
def _fold_g_store(dest, r_a, w):
    """FOLD: G of a key tile into dest from _fold_w's rows."""
    _fold_g_store1(dest, r_a, w)


@gluon.jit
def _score_tile(S, src, FOLD: gl.constexpr, g_idx, layout: gl.constexpr, b_scale, near):
    """SCALE * qk plus the key tile's bias. FOLD skips the bias on far tiles (near False):
    all their distances are >= REL_E, where the bias is 0."""
    if FOLD:
        if near:
            # G holds a row's bias run upwards from an even column (_load_fold_w and the
            # parity-split r), so the tile's bias is 32 bf16 pairs per row, one int32 read each
            BM: gl.constexpr = S.shape[0]
            TS: gl.constexpr = S.shape[1]
            GU: gl.constexpr = src.shape[1]
            g32 = src._reinterpret(
                gl.int32, [BM, GU // 2], _g_padded_layout(BM, GU // 2, 2)
            )
            x = g32.gather(g_idx, axis=1)
            lo = (x << 16).to(gl.float32, bitcast=True)
            hi = (x & -65536).to(gl.float32, bitcast=True)
            bias = gl.join(lo, hi).reshape([BM, TS])
            S = S * b_scale + gl.convert_layout(
                bias, S.type.layout, assert_trivial=True
            )
        else:
            S = S * b_scale
    else:
        S = _apply_rel_bias(
            S, gl.amd.cdna4.async_copy.load_shared_relaxed(src, layout), b_scale
        )
    return S


@gluon.jit
def _apply_rel_bias(S, bias, b_scale):
    """SCALE * S + bias, the bias tile moved to the score layout through LDS."""
    return S * b_scale + gl.convert_layout(bias, S.type.layout).to(gl.float32)


@gluon.jit
def _add_rel_bias(
    S, j, bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, TILE_SIZE: gl.constexpr
):
    return _apply_rel_bias(
        S, _load_rel_bias(j, bias_ptr, b_row, b_key0, b_pos, b_ok, TILE_SIZE), b_scale
    )


@gluon.jit
def attention_loop_single_buffer(
    pgm, kv_loader, q, M, L, acc, bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale
):
    # One shared buffer, and every warp reads the whole tile because operand B is
    # replicated across warps
    # barriers are needed for correctness but I expect compiler to insert them automatically.
    # Not sure why that does not happen
    for j in range(pgm.tile_start, pgm.safe_tile_end):
        blk = kv_loader.load_block_ids(j)
        kv_loader.load_k_to_shared(blk, buffer_id=0)
        kv_loader.load_v_to_shared(blk, buffer_id=0)
        gl.amd.cdna4.async_copy.wait_group(1)
        _barrier()
        k = kv_loader.load_k_from_shared(
            wait_count=1, target_dtype=q.dtype, buffer_id=0, skip_wait=True
        )
        S = _add_rel_bias(
            pgm.compute_qk(k),
            j,
            bias_ptr,
            b_row,
            b_key0,
            b_pos,
            b_ok,
            b_scale,
            pgm.cfg.TILE_SIZE,
        )
        if pgm.cfg.SLIDING_WINDOW > 0:
            S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M, pgm.SM_scale)
        p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
        gl.amd.cdna4.async_copy.wait_group(0)
        _barrier()
        v = kv_loader.load_v_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=0, skip_wait=True
        )
        acc = pgm.compute_pv(p, v, acc)
        _barrier()

    if not pgm.cfg.ALL_DECODE:
        for j in range(pgm.safe_tile_end, pgm.tile_end - 1):
            blk = kv_loader.load_block_ids(j)
            kv_loader.load_k_to_shared(blk, buffer_id=0)
            kv_loader.load_v_to_shared(blk, buffer_id=0)
            gl.amd.cdna4.async_copy.wait_group(1)
            _barrier()
            k = kv_loader.load_k_from_shared(
                wait_count=1, target_dtype=q.dtype, buffer_id=0, skip_wait=True
            )
            S = _add_rel_bias(
                pgm.compute_qk(k),
                j,
                bias_ptr,
                b_row,
                b_key0,
                b_pos,
                b_ok,
                b_scale,
                pgm.cfg.TILE_SIZE,
            )
            S = pgm.apply_mask_qk(S, j)
            S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
            p, alpha, M = pgm.softmax_part0(S, M, pgm.SM_scale)
            p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
            gl.amd.cdna4.async_copy.wait_group(0)
            _barrier()
            v = kv_loader.load_v_from_shared(
                wait_count=0, target_dtype=q.dtype, buffer_id=0, skip_wait=True
            )
            acc = pgm.compute_pv(p, v, acc)
            _barrier()

    # Last tile is always masked
    j = pgm.tile_end - 1
    blk = kv_loader.load_block_ids(j)
    kv_loader.load_k_to_shared(blk, buffer_id=0)
    kv_loader.load_v_to_shared(blk, buffer_id=0)
    gl.amd.cdna4.async_copy.wait_group(1)
    _barrier()
    k = kv_loader.load_k_from_shared(
        wait_count=1, target_dtype=q.dtype, buffer_id=0, skip_wait=True
    )
    S = _add_rel_bias(
        pgm.compute_qk(k),
        j,
        bias_ptr,
        b_row,
        b_key0,
        b_pos,
        b_ok,
        b_scale,
        pgm.cfg.TILE_SIZE,
    )
    S = pgm.apply_mask_qk(S, j)
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    p, alpha, M = pgm.softmax_part0(S, M, pgm.SM_scale)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    v = kv_loader.load_v_from_shared(
        wait_count=0, target_dtype=q.dtype, buffer_id=0, skip_wait=True
    )
    acc = pgm.compute_pv(p, v, acc)
    return M, L, acc


@gluon.jit
def _pin(x):
    """x unchanged (fp32), by an empty asm with side effects on a tied register: what computes
    x stays above the next barrier (side effects keep their order), and no instruction is
    emitted."""
    return gl.inline_asm_elementwise(
        asm="",
        constraints="=v,0",
        args=[x],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _sched_fence_s(x):
    """An empty asm with side effects on a scalar: memory operations do not move across it,
    and no instruction is emitted."""
    return gl.inline_asm_elementwise(
        asm="",
        constraints="=s,0",
        args=[x],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _pin_bf16(x):
    """x unchanged (bf16, two per register), by an empty asm with side effects: x's uses stay
    below the memory operations before it."""
    return gl.inline_asm_elementwise(
        asm="",
        constraints="=v,0",
        args=[x],
        dtype=gl.bfloat16,
        is_pure=False,
        pack=2,
    )


@gluon.jit
def _g_cur(bias_smem, buffer_id, FOLD: gl.constexpr):
    """The bias buffer of a tile outside the paired loop: FOLD's GA (bias_smem is a single
    [BM, GU] allocation), else the copied bias tile's slot buffer_id."""
    if FOLD:
        return bias_smem
    else:
        return bias_smem.index(buffer_id)


@gluon.jit
def _tile_off(kv_loader, j, contig_base, CONTIG: gl.constexpr, RAIL: gl.constexpr = 0):
    """The K/V offset of key tile j. CONTIG (Inkling2 local layers): the request's staged rows
    are contiguous, so a tile is TILE_SIZE rows from contig_base, with no block-table load.
    RAIL (Inkling2 local layers without staging): the tile index itself (RAIL 1, every key a
    new one), or with the rail slots of its rows (RAIL 2), loaded a tile ahead of the copy.
    The slots keep kv_indices' dtype: the copy's address math uses all of each one (a
    narrowed int64 would free its high word while the load still writes it)."""
    if RAIL == 1:
        return j
    elif RAIL == 2:
        c2 = contig_base[0]
        idx0 = contig_base[3]
        kidx_ptr = contig_base[6]
        TS: gl.constexpr = kv_loader.cfg.TILE_SIZE
        nk = gl.arange(0, TS, layout=gl.SliceLayout(0, kv_loader.kv_cfg.blocked_k))
        nv = gl.arange(0, TS, layout=gl.SliceLayout(1, kv_loader.kv_cfg.blocked_v))
        pk = j * TS + nk
        pv = j * TS + nv
        # a lane outside the rail reads out of range (0), and its row reads k / v instead
        sk = gl.amd.cdna4.buffer_load(ptr=kidx_ptr, offsets=idx0 + pk, mask=pk < c2)
        sv = gl.amd.cdna4.buffer_load(ptr=kidx_ptr, offsets=idx0 + pv, mask=pv < c2)
        return (j, sk, sv)
    elif CONTIG:
        if kv_loader.cfg.USE_LOAD_BUFFER_OP:
            return (
                contig_base
                + j * kv_loader.cfg.stride_k_cache_1 * kv_loader.cfg.TILE_SIZE
            )
        else:
            return contig_base.to(gl.int64) + j.to(gl.int64) * (
                kv_loader.cfg.stride_k_cache_1 * kv_loader.cfg.TILE_SIZE
            )
    else:
        return kv_loader.load_block_ids(j)


@gluon.jit
def _copy_tile(
    kv_loader, handle, buffer_id, rinfo, RAIL: gl.constexpr, FAST: gl.constexpr
):
    """Async copies of one key tile's K and V into buffer buffer_id.
    RAIL 0: the loader's own path (pages through the block table, or the staged rows).
    RAIL 1 (Inkling2 local, a block past the rail): the tile's keys are the extend's own k / v
    rows, consecutive; FAST when every row is a key of the request (else rows past its last key
    read out of range, 0).
    RAIL 2 (a block whose window reaches the rail): a row below the request's context reads the
    pool slot the rail names, a later one its k / v row (per-lane addresses, so a tile may mix
    both); rows past the last key read the request's first new row (finite, and masked)."""
    if RAIL == 0:
        kv_loader.load_k_to_shared(handle, buffer_id=buffer_id)
        kv_loader.load_v_to_shared(handle, buffer_id=buffer_id)
    else:
        cfg = kv_loader.cfg
        c2 = rinfo[0]
        seq2 = rinfo[1]
        new_row0 = rinfo[2]
        kp_ptr = rinfo[4]
        vp_ptr = rinfo[5]
        TS: gl.constexpr = cfg.TILE_SIZE
        SK: gl.constexpr = cfg.stride_k_cache_1
        SV: gl.constexpr = cfg.stride_v_cache_1
        if RAIL >= 2:
            t = handle[0]
        else:
            t = handle
        p0 = t * TS
        if RAIL == 1 and FAST:
            row0 = new_row0 + p0
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                kv_loader.k_shared.index(buffer_id),
                kv_loader.key_cache_ptr,
                kv_loader.k_base_offset + row0 * SK,
            )
            gl.amd.cdna4.async_copy.commit_group()
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                kv_loader.v_shared.index(buffer_id),
                kv_loader.value_cache_ptr,
                kv_loader.v_base_offset + row0 * SV,
            )
            gl.amd.cdna4.async_copy.commit_group()
        else:
            bk: gl.constexpr = kv_loader.kv_cfg.blocked_k
            bv: gl.constexpr = kv_loader.kv_cfg.blocked_v
            nk = gl.arange(0, TS, layout=gl.SliceLayout(0, bk))
            dk = gl.arange(0, cfg.HEAD_SIZE, layout=gl.SliceLayout(1, bk))
            nv = gl.arange(0, TS, layout=gl.SliceLayout(1, bv))
            dv = gl.arange(0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, bv))
            pk = p0 + nk
            pv = p0 + nv
            if RAIL == 1:
                rk = gl.where(pk < seq2, new_row0 + pk, -1)
                rv = gl.where(pv < seq2, new_row0 + pv, -1)
                # row -1: a negative offset, out of the buffer's range, so the row reads 0
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    kv_loader.k_shared.index(buffer_id),
                    kv_loader.key_cache_ptr,
                    rk[None, :] * SK + dk[:, None],
                )
                gl.amd.cdna4.async_copy.commit_group()
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    kv_loader.v_shared.index(buffer_id),
                    kv_loader.value_cache_ptr,
                    rv[:, None] * SV + dv[None, :],
                )
                gl.amd.cdna4.async_copy.commit_group()
            elif FAST:
                # (a clean-loop tile: every row a key of the request) each lane's address
                # is its precomputed k / v row base plus the tile's offset, or its pool base
                # plus its slot's row: one select per address
                sk = handle[1]
                sv = handle[2]
                prk = gl.where(
                    (pk < c2)[None, :],
                    rinfo[9] + (sk * SK)[None, :],
                    rinfo[7] + p0 * SK,
                )
                prv = gl.where(
                    (pv < c2)[:, None],
                    rinfo[10] + (sv * SV)[:, None],
                    rinfo[8] + p0 * SV,
                )
                gl.amd.cdna4.async_copy.global_load_to_shared(
                    kv_loader.k_shared.index(buffer_id), prk
                )
                gl.amd.cdna4.async_copy.commit_group()
                gl.amd.cdna4.async_copy.global_load_to_shared(
                    kv_loader.v_shared.index(buffer_id), prv
                )
                gl.amd.cdna4.async_copy.commit_group()
            else:
                sk = handle[1]
                sv = handle[2]
                rk = gl.where(pk < seq2, new_row0 + pk, new_row0 + c2)
                rv = gl.where(pv < seq2, new_row0 + pv, new_row0 + c2)
                prk = gl.where(
                    pk < c2, kp_ptr + sk * SK, kv_loader.key_cache_ptr + rk * SK
                )
                prv = gl.where(
                    pv < c2, vp_ptr + sv * SV, kv_loader.value_cache_ptr + rv * SV
                )
                gl.amd.cdna4.async_copy.global_load_to_shared(
                    kv_loader.k_shared.index(buffer_id), prk[None, :] + dk[:, None]
                )
                gl.amd.cdna4.async_copy.commit_group()
                gl.amd.cdna4.async_copy.global_load_to_shared(
                    kv_loader.v_shared.index(buffer_id), prv[:, None] + dv[None, :]
                )
                gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _bias_tile_step(
    pgm,
    kv_loader,
    q,
    M,
    L,
    acc,
    j,
    buffer_id,
    next_physical_block_idx,
    bias_ptr,
    b_row,
    b_scale,
    g_read,
    g_write,
    FOLD: gl.constexpr,
    r_a,
    wt_ptr,
    g_base0,
    g_idx,
    REL_E: gl.constexpr,
    WINDOW_MASK: gl.constexpr,
    contig_base,
    CONTIG: gl.constexpr,
    w_next,
    PIN_ACC: gl.constexpr = True,
    W_MODE: gl.constexpr = 0,
    RAIL: gl.constexpr = 0,
    FAST: gl.constexpr = False,
):
    """One causally safe key tile with its bias (NUM_WARPS > 1): K/V and the next tile's
    bias double-buffered; WINDOW_MASK applies the window's far edge, else no mask.
    g_read holds this tile's bias (G), g_write takes the next tile's. Two separate
    allocations need no barrier between this tile's gather and the next tile's store
    (the top barrier of the next iteration fences both); one allocation for both gets
    that barrier from the compiler."""
    # Manually inserting barriers to compensate for the relaxed loads
    # Also merged waits to have fewer barriers.
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    # below the drain, or vmcnt(0) waits on this load too
    if RAIL != 2:
        next2_physical_block_idx = _tile_off(
            kv_loader, j + 2, contig_base, CONTIG, RAIL
        )
    k = kv_loader.load_k_from_shared(
        wait_count=0,
        target_dtype=q.dtype,
        buffer_id=buffer_id,
        skip_wait=True,
        RELAXED=True,
    )
    if FOLD:
        GMFMA: gl.constexpr = r_a.type.layout.parent
        D_REL_: gl.constexpr = r_a.shape[1]
        GU_: gl.constexpr = g_read.shape[1]
        if pgm.cfg.SLIDING_WINDOW > 0:
            # Inkling2 local layers: next tile's proj^T rows ahead of its K/V copies, so
            # their wait leaves the copies in flight and used by G after the QK; not
            # carried, so no back-edge copies (carrying the second tile of a pair's rows
            # from the first spilled 17 VGPRs). W_MODE 2 (second tile of a pair): the
            # rows came from the first tile's end (W_MODE 1)
            if W_MODE >= 2:
                w_cur = w_next
            else:
                w_cur = _fold_w(
                    j + 1, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE, REL_E
                )
    _copy_tile(
        kv_loader, next_physical_block_idx, 1 - buffer_id, contig_base, RAIL, FAST
    )
    if RAIL == 2:
        # the rail slots of tile j + 2 after tile j + 1's copy has used its own, so one
        # tile's slots are live at a time
        next2_physical_block_idx = _tile_off(
            kv_loader, j + 2, contig_base, CONTIG, RAIL
        )
    if FOLD:
        if pgm.cfg.SLIDING_WINDOW == 0:
            # global: tile j + 1's rows were loaded one tile ago (drained by the
            # wait_group(0) at the top); issue tile j + 2's with the K/V copies
            w_cur = w_next
            w_next = _fold_w(
                j + 2, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE, REL_E
            )
    else:
        _rel_bias_to_shared(
            g_write,
            j + 1,
            bias_ptr,
            b_row,
            pgm.cfg.TILE_SIZE,
        )

    S = _score_tile(
        pgm.compute_qk(k),
        g_read,
        FOLD,
        g_idx,
        pgm.cfg.qk_layout,
        b_scale,
        True,
    )
    if WINDOW_MASK:
        S = pgm.apply_window_mask(S, j)
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    # an unmasked tile shows every row a key, so its max needs no -inf guard
    p, alpha, M = pgm.softmax_part0(S, M, pgm.SM_scale, MASKED=WINDOW_MASK)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
    if FOLD:
        # G of tile j + 1 after the softmax, where the LDS is idle (after the K reads
        # and the gather, the store waited behind them); the next top barrier fences it
        _fold_g_store(g_write, r_a, w_cur)
    # ordered by the wait at the top of the iteration
    v = kv_loader.load_v_from_shared(
        wait_count=0,
        target_dtype=q.dtype,
        buffer_id=buffer_id,
        skip_wait=True,
        RELAXED=True,
    )
    if W_MODE == 1 or W_MODE == 3:
        # (mode 3: rows given, and the next tile's issued here as in mode 1)
        # the pair's second tile's proj rows, issued below this tile's V reads (an asm
        # with side effects keeps them there, after this tile's G consumed its rows): they
        # land under the PV MFMAs and the barrier, and the second tile's G waits on nothing
        _sched_fence_s(j)
        w_next = _fold_w(
            j + 2, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE, REL_E
        )
    acc = pgm.compute_pv(p, v, acc)
    # the PV MFMAs stay in their tile: unpinned, the paired loop sank the first tile's below
    # the second's top barrier, where they ran as a dependent chain padded with s_nops
    if PIN_ACC:
        acc = _pin(acc)
    return M, L, acc, next2_physical_block_idx, w_next


@gluon.jit
def attention_loop_far(pgm, kv_loader, q, M, L, acc, t_lo, t_hi, b_scale):
    """Inkling2 split launch: the far key tiles [t_lo, t_hi) only (no bias, no mask: every
    distance >= REL_E, every key causal), as the far loop of attention_loop_standard. t_hi is
    below the block's last tile, so the prefetch of tile t_hi stays inside its pages; it is
    drained before the return."""
    physical_block_idx = _tile_off(kv_loader, t_lo, 0, False)
    next_physical_block_idx = _tile_off(kv_loader, t_lo + 1, 0, False)
    buffer_id: gl.int32 = 0
    kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
    kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
    far_scale = b_scale * pgm.SM_scale
    for j in range(t_lo, t_hi):
        gl.amd.cdna4.async_copy.wait_group(0)
        _barrier()
        next2_physical_block_idx = _tile_off(kv_loader, j + 2, 0, False)
        k = kv_loader.load_k_from_shared(
            wait_count=0,
            target_dtype=q.dtype,
            buffer_id=buffer_id,
            skip_wait=True,
            RELAXED=True,
        )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        S = pgm.compute_qk(k)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M, far_scale, MASKED=False)
        p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
        v = kv_loader.load_v_from_shared(
            wait_count=0,
            target_dtype=q.dtype,
            buffer_id=buffer_id,
            skip_wait=True,
            RELAXED=True,
        )
        acc = pgm.compute_pv(p, v, acc)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    return M, L, acc


@gluon.jit
def _store_split_partial(ws_ptr, slot, M, L, acc):
    """Inkling2 split launch: one piece's un-normalised (acc, M in log2 units, L) of a block
    to workspace slot `slot` ([BM * D] acc row-major, then [BM] M, then [BM] L, fp32)."""
    BM: gl.constexpr = acc.shape[0]
    D: gl.constexpr = acc.shape[1]
    layout: gl.constexpr = acc.type.layout
    base = ws_ptr + slot.to(gl.int64) * (BM * D + 2 * BM)
    offs_m = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    offs_d = gl.arange(0, D, layout=gl.SliceLayout(0, layout))
    gl.store(base + offs_m[:, None] * D + offs_d[None, :], acc)
    gl.store(base + BM * D + offs_m, M)
    gl.store(base + BM * D + BM + offs_m, L)


@gluon.jit
def attention_loop_standard(
    pgm,
    kv_loader,
    q,
    M,
    L,
    acc,
    bias_ptr,
    b_row,
    b_key0,
    b_pos,
    b_ok,
    b_scale,
    bias_smem,
    g_b,
    FOLD: gl.constexpr,
    r_a,
    wt_ptr,
    g_base0,
    g_idx,
    REL_E: gl.constexpr,
    j_near,
    j_full,
    gate_blk,
    gate_offs,
    gate_ok,
    sink_blk,
    sink_offs,
    ok_o,
    contig_base,
    CONTIG: gl.constexpr,
    RAIL: gl.constexpr = 0,
):
    """Double-buffered attention loop, safe/masked tile split.

    Per iter:
        QK -> SM0 -> SM1 -> PV (K/V double-buffered across iters)

    FOLD: bias_smem (GA) and g_b (GB) are two separate [BM, GU] allocations. Between the
    loops the current tile's G is always in GA. The long safe loop runs tile pairs (GA -> GB,
    GB -> GA), statically chosen, so no barrier sits between a gather and the next tile's
    store; the other tiles read and write GA, with the compiler's barrier between.
    """
    if RAIL == 2:
        # Inkling2: each lane's addresses of key position 0 in k / v (row new_row0) and of its
        # head-dim run in the pools, once per block (the clean loop's copies add a tile
        # offset or a slot's row to them)
        TS_: gl.constexpr = pgm.cfg.TILE_SIZE
        bk_: gl.constexpr = kv_loader.kv_cfg.blocked_k
        bv_: gl.constexpr = kv_loader.kv_cfg.blocked_v
        SK_: gl.constexpr = pgm.cfg.stride_k_cache_1
        SV_: gl.constexpr = pgm.cfg.stride_v_cache_1
        nk_ = gl.arange(0, TS_, layout=gl.SliceLayout(0, bk_))
        dk_ = gl.arange(0, pgm.cfg.HEAD_SIZE, layout=gl.SliceLayout(1, bk_))
        nv_ = gl.arange(0, TS_, layout=gl.SliceLayout(1, bv_))
        dv_ = gl.arange(0, pgm.cfg.HEAD_SIZE, layout=gl.SliceLayout(0, bv_))
        nr0 = contig_base[2]
        contig_base = (
            contig_base[0],
            contig_base[1],
            contig_base[2],
            contig_base[3],
            contig_base[4],
            contig_base[5],
            contig_base[6],
            kv_loader.key_cache_ptr + ((nr0 + nk_) * SK_)[None, :] + dk_[:, None],
            kv_loader.value_cache_ptr + ((nr0 + nv_) * SV_)[:, None] + dv_[None, :],
            contig_base[4] + dk_[:, None],
            contig_base[5] + dv_[None, :],
        )
    physical_block_idx = _tile_off(kv_loader, pgm.tile_start, contig_base, CONTIG, RAIL)
    next_physical_block_idx = _tile_off(
        kv_loader, pgm.tile_start + 1, contig_base, CONTIG, RAIL
    )

    buffer_id: gl.int32 = 0
    # FOLD: key tiles before j_near (the first within REL_E - 1 of the block; on local layers'
    # windows none) carry no bias and run in their own loop, without the bias code (a per-tile
    # branch cost ~0.11 ms per 1x16K global layer, MI350X)
    far_end = gl.maximum(pgm.tile_start, gl.minimum(j_near, pgm.safe_tile_end))
    w_next = 0
    if FOLD:
        GMFMA: gl.constexpr = r_a.type.layout.parent
        D_REL_: gl.constexpr = r_a.shape[1]
        GU_: gl.constexpr = bias_smem.shape[1]
        if pgm.cfg.SLIDING_WINDOW > 0:
            # Inkling2 local layers (no far tiles): the first tile's proj^T rows are loaded
            # ahead of its K/V copies, so the wait for them leaves the copies in flight under
            # the first G's MFMA; a global layer loads them after its far loop (live across
            # it, they cost its schedule more than their latency once per block)
            w_first = _fold_w(
                far_end, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE, REL_E
            )
            if CONTIG:
                # the window-edge tile's G needs the second tile's rows: loaded here, so its
                # G MFMA waits on nothing (loaded in its step, it waited ~540 cycles)
                w_pre = _fold_w(
                    far_end + 1, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE,
                    REL_E,
                )  # fmt: skip
    _copy_tile(kv_loader, physical_block_idx, buffer_id, contig_base, RAIL, False)
    # Inkling2: the bias tile is copied to LDS one key tile ahead, double-buffered with K/V;
    # the wait_group(0) + barrier at the top of each iteration drains and fences it
    gl.static_assert(
        pgm.cfg.NUM_WARPS > 1, "the bias copy relies on the merged wait_group(0)"
    )
    if not FOLD:
        _rel_bias_to_shared(
            bias_smem.index(buffer_id),
            pgm.tile_start,
            bias_ptr,
            b_row,
            pgm.cfg.TILE_SIZE,
        )
    # ---- Safe tiles beyond the bias extent (FOLD only; no bias) ----
    far_scale = b_scale * pgm.SM_scale
    for j in range(pgm.tile_start, far_end):
        if pgm.cfg.NUM_WARPS == 1:
            next2_physical_block_idx = _tile_off(kv_loader, j + 2, contig_base, CONTIG)
            k = kv_loader.load_k_from_shared(
                wait_count=1, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # Manually inserting barriers to compensate for the relaxed loads
            # Also merged waits to have fewer barriers.
            # this leads to better code-gen
            gl.amd.cdna4.async_copy.wait_group(0)
            _barrier()
            # below the drain, or vmcnt(0) waits on this load too
            next2_physical_block_idx = _tile_off(
                kv_loader, j + 2, contig_base, CONTIG, RAIL
            )
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        _copy_tile(
            kv_loader, next_physical_block_idx, 1 - buffer_id, contig_base, RAIL, False
        )

        # no bias: SCALE folds into the softmax's log2 scale (one FMA per score)
        S = pgm.compute_qk(k)
        if pgm.cfg.SLIDING_WINDOW > 0:
            S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(
            S, M, far_scale, MASKED=pgm.cfg.SLIDING_WINDOW > 0
        )
        p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)

        if pgm.cfg.NUM_WARPS == 1:
            v = kv_loader.load_v_from_shared(
                wait_count=2, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # ordered by the wait at the top of the iteration
            v = kv_loader.load_v_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        acc = pgm.compute_pv(p, v, acc)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx
    if FOLD:
        # G of the first tile after the far loop; the next iteration's barrier fences it
        if pgm.cfg.SLIDING_WINDOW == 0:
            w_first = _fold_w(
                far_end, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE, REL_E
            )
        _fold_g_store(bias_smem, r_a, w_first)
        if pgm.cfg.SLIDING_WINDOW == 0:
            # a global layer carries the proj rows one tile ahead (measured faster there
            # than loading them in the iteration, which a local layer prefers)
            w_next = _fold_w(
                far_end + 1,
                wt_ptr,
                g_base0,
                GMFMA,
                D_REL_,
                GU_,
                pgm.cfg.TILE_SIZE,
                REL_E,
            )
    # ---- Safe tiles (no causal mask) ----
    # Inkling2: on a windowed layer only the tiles below j_full (the first whose keys are
    # inside every row's window) need the window mask; the rest run without any mask
    # Inkling2 RAIL 1: when the block's last tile runs past the request's last key (its last
    # blocks), the clean loop must not copy it (that needs the masked copy): a clean tile left
    # over runs in the causal-edge loop, whose causal mask keeps all of its keys
    causal_start = pgm.safe_tile_end
    if pgm.cfg.SLIDING_WINDOW > 0:
        win_end = gl.minimum(gl.maximum(j_full, far_end), pgm.safe_tile_end)
        if RAIL != 0:
            if pgm.tile_end * pgm.cfg.TILE_SIZE > contig_base[1]:
                causal_start = gl.maximum(
                    win_end, gl.minimum(pgm.safe_tile_end, pgm.tile_end - 2)
                )
        win_start = far_end
        if FOLD and CONTIG:
            # CONTIG: the block's first window key starts a tile, so at most one tile (rows
            # span BLOCK_Q <= TILE_SIZE keys) needs the window mask; its G uses w_pre
            if far_end < win_end:
                # mode 3: also issues the next tile's rows at its end, for the odd step below
                M, L, acc, next_physical_block_idx, w_pre = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, far_end, buffer_id,
                    next_physical_block_idx, bias_ptr, b_row, b_scale, bias_smem, bias_smem,
                    FOLD, r_a, wt_ptr, g_base0, g_idx, REL_E, True, contig_base, CONTIG,
                    w_pre, True, 3, RAIL, False,
                )  # fmt: skip
                buffer_id = 1 - buffer_id
            win_start = far_end + 1
            gl.static_assert(pgm.cfg.BLOCK_Q <= pgm.cfg.TILE_SIZE)
        else:
            # (with CONTIG this loop never runs: compiled out there)
            for j in range(win_start, win_end):
                M, L, acc, next_physical_block_idx, w_next = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j, buffer_id, next_physical_block_idx,
                    bias_ptr, b_row, b_scale, _g_cur(bias_smem, buffer_id, FOLD),
                    _g_cur(bias_smem, 1 - buffer_id, FOLD), FOLD, r_a, wt_ptr, g_base0,
                    g_idx, REL_E, True, contig_base, CONTIG, w_next, True, 0,
                    RAIL, False,
                )  # fmt: skip
                buffer_id = 1 - buffer_id
        pair_start = win_end
        if FOLD and CONTIG:
            # an odd count of unmasked tiles: the odd one runs here, before the pairs, on
            # the rows issued by the window-edge step (or w_pre when there was none), GA to GA
            if (causal_start - win_end) % 2 == 1:
                M, L, acc, next_physical_block_idx, w_pre = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, win_end, buffer_id,
                    next_physical_block_idx, bias_ptr, b_row, b_scale, bias_smem, bias_smem,
                    FOLD, r_a, wt_ptr, g_base0, g_idx, REL_E, False, contig_base, CONTIG,
                    w_pre, True, 3, RAIL, True,
                )  # fmt: skip
                buffer_id = 1 - buffer_id
                pair_start = win_end + 1
    else:
        pair_start = far_end
    if FOLD:
        # tile pairs: G of the first in GA, of the second in GB, of the next pair's in GA
        pair_end = pair_start + (causal_start - pair_start) // 2 * 2
        for j in range(pair_start, pair_end, 2):
            if pgm.cfg.SLIDING_WINDOW > 0 and CONTIG:
                # local, carried: every step takes its rows from the step before (issued at
                # that step's end, fenced) and issues the next step's at its own end
                M, L, acc, next_physical_block_idx, w_pre = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j, buffer_id, next_physical_block_idx,
                    bias_ptr, b_row, b_scale, bias_smem, g_b, FOLD, r_a, wt_ptr, g_base0,
                    g_idx, REL_E, False, contig_base, CONTIG, w_pre, True, 3,
                    RAIL, True,
                )  # fmt: skip
                M, L, acc, next_physical_block_idx, w_pre = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j + 1, 1 - buffer_id,
                    next_physical_block_idx, bias_ptr, b_row, b_scale, g_b, bias_smem, FOLD,
                    r_a, wt_ptr, g_base0, g_idx, REL_E, False, contig_base, CONTIG, w_pre,
                    True, 3, RAIL, True,
                )  # fmt: skip
            elif pgm.cfg.SLIDING_WINDOW > 0:
                # local: the second tile's proj rows are issued at the end of the first
                M, L, acc, next_physical_block_idx, w_pair = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j, buffer_id, next_physical_block_idx,
                    bias_ptr, b_row, b_scale, bias_smem, g_b, FOLD, r_a, wt_ptr, g_base0,
                    g_idx, REL_E, False, contig_base, CONTIG, w_next, True, 1,
                    RAIL, True,
                )  # fmt: skip
                M, L, acc, next_physical_block_idx, w_pair = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j + 1, 1 - buffer_id,
                    next_physical_block_idx, bias_ptr, b_row, b_scale, g_b, bias_smem, FOLD,
                    r_a, wt_ptr, g_base0, g_idx, REL_E, False, contig_base, CONTIG, w_pair,
                    True, 2, RAIL, True,
                )  # fmt: skip
            else:
                M, L, acc, next_physical_block_idx, w_next = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j, buffer_id, next_physical_block_idx,
                    bias_ptr, b_row, b_scale, bias_smem, g_b, FOLD, r_a, wt_ptr, g_base0,
                    g_idx, REL_E, False, contig_base, CONTIG, w_next,
                )  # fmt: skip
                M, L, acc, next_physical_block_idx, w_next = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j + 1, 1 - buffer_id,
                    next_physical_block_idx, bias_ptr, b_row, b_scale, g_b, bias_smem, FOLD,
                    r_a, wt_ptr, g_base0, g_idx, REL_E, False, contig_base, CONTIG, w_next,
                )  # fmt: skip
        # an odd tile left: GA to GA (one barrier). Local CONTIG ran its odd tile before
        # the pairs, so none is left there (compiled out)
        if not (pgm.cfg.SLIDING_WINDOW > 0 and CONTIG):
            for j in range(pair_end, causal_start):
                M, L, acc, next_physical_block_idx, w_next = _bias_tile_step(
                    pgm, kv_loader, q, M, L, acc, j, buffer_id, next_physical_block_idx,
                    bias_ptr, b_row, b_scale, bias_smem, bias_smem, FOLD, r_a, wt_ptr,
                    g_base0, g_idx, REL_E, False, contig_base, CONTIG, w_next,
                    True, 0, RAIL, True,
                )  # fmt: skip
                buffer_id = 1 - buffer_id
    else:
        for j in range(pair_start, causal_start):
            M, L, acc, next_physical_block_idx, w_next = _bias_tile_step(
                pgm, kv_loader, q, M, L, acc, j, buffer_id, next_physical_block_idx,
                bias_ptr, b_row, b_scale, bias_smem.index(buffer_id),
                bias_smem.index(1 - buffer_id), FOLD, r_a, wt_ptr, g_base0, g_idx,
                REL_E, False, contig_base, CONTIG, w_next,
            )  # fmt: skip
            buffer_id = 1 - buffer_id
    if not pgm.cfg.ALL_DECODE:
        # ---- Masked tiles (causal boundary) ----
        for j in range(causal_start, pgm.tile_end - 1):
            if pgm.cfg.NUM_WARPS == 1:
                next2_physical_block_idx = _tile_off(
                    kv_loader, j + 2, contig_base, CONTIG
                )
                k = kv_loader.load_k_from_shared(
                    wait_count=1, target_dtype=q.dtype, buffer_id=buffer_id
                )
            else:
                # same merged wait as the safe-tile loop
                gl.amd.cdna4.async_copy.wait_group(0)
                _barrier()
                next2_physical_block_idx = _tile_off(
                    kv_loader, j + 2, contig_base, CONTIG, RAIL
                )
                k = kv_loader.load_k_from_shared(
                    wait_count=0,
                    target_dtype=q.dtype,
                    buffer_id=buffer_id,
                    skip_wait=True,
                    RELAXED=True,
                )
            if FOLD:
                if pgm.cfg.SLIDING_WINDOW > 0:
                    w_cur = _fold_w(
                        j + 1, wt_ptr, g_base0, GMFMA, D_REL_, GU_, pgm.cfg.TILE_SIZE,
                        REL_E,
                    )  # fmt: skip
            _copy_tile(
                kv_loader,
                next_physical_block_idx,
                1 - buffer_id,
                contig_base,
                RAIL,
                False,
            )
            if FOLD:
                if pgm.cfg.SLIDING_WINDOW == 0:
                    w_cur = w_next
                    w_next = _fold_w(
                        j + 2,
                        wt_ptr,
                        g_base0,
                        GMFMA,
                        D_REL_,
                        GU_,
                        pgm.cfg.TILE_SIZE,
                        REL_E,
                    )
            else:
                _rel_bias_to_shared(
                    bias_smem.index(1 - buffer_id),
                    j + 1,
                    bias_ptr,
                    b_row,
                    pgm.cfg.TILE_SIZE,
                )

            S = _score_tile(
                pgm.compute_qk(k),
                _g_cur(bias_smem, buffer_id, FOLD),
                FOLD,
                g_idx,
                pgm.cfg.qk_layout,
                b_scale,
                True,
            )
            S = pgm.apply_mask_qk(S, j, CAUSAL_EDGE=True)
            S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
            p, alpha, M = pgm.softmax_part0(S, M, pgm.SM_scale)
            p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype)
            if FOLD:
                # GA to GA: the compiler's barrier orders the gather above before it
                _fold_g_store(bias_smem, r_a, w_cur)

            if pgm.cfg.NUM_WARPS == 1:
                v = kv_loader.load_v_from_shared(
                    wait_count=2, target_dtype=q.dtype, buffer_id=buffer_id
                )
            else:
                v = kv_loader.load_v_from_shared(
                    wait_count=0,
                    target_dtype=q.dtype,
                    buffer_id=buffer_id,
                    skip_wait=True,
                    RELAXED=True,
                )
            acc = pgm.compute_pv(p, v, acc)
            buffer_id = 1 - buffer_id
            next_physical_block_idx = next2_physical_block_idx

    # Last tile is always masked
    gl.static_assert(pgm.cfg.NUM_WARPS > 1)
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    # drained and fenced just above: no second wait (and barrier) for the K read
    k = kv_loader.load_k_from_shared(
        wait_count=0,
        target_dtype=q.dtype,
        buffer_id=buffer_id,
        skip_wait=True,
        RELAXED=True,
    )
    # Inkling2: the epilogue's gate and sink, issued here, where no K/V copy is in flight and
    # nothing waits on vmcnt before the epilogue, so the last tile's work hides them; the
    # fence keeps the scheduler from sinking them to their use
    # (no `other`: a masked lane reads out of bounds, which is 0, and its row is not stored;
    # a select would pull the wait for the data up into the tile)
    gate_raw = gl.amd.cdna4.buffer_load(
        ptr=gate_blk, offsets=gate_offs, mask=gate_ok[:, None]
    )
    sink_raw = gl.amd.cdna4.buffer_load(ptr=sink_blk, offsets=sink_offs, mask=ok_o)
    _sched_fence(sink_offs)
    S = _score_tile(
        pgm.compute_qk(k),
        _g_cur(bias_smem, buffer_id, FOLD),
        FOLD,
        g_idx,
        pgm.cfg.qk_layout,
        b_scale,
        True,
    )
    S = pgm.apply_mask_qk(S, pgm.tile_end - 1, CAUSAL_EDGE=True)
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    p, alpha, M = pgm.softmax_part0(S, M, pgm.SM_scale)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype)
    if pgm.cfg.NUM_WARPS == 1:
        v = kv_loader.load_v_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=buffer_id
        )
    else:
        v = kv_loader.load_v_from_shared(
            wait_count=0,
            target_dtype=q.dtype,
            buffer_id=buffer_id,
            skip_wait=True,
            RELAXED=True,
        )
    acc = pgm.compute_pv(p, v, acc)

    return M, L, acc, gate_raw, sink_raw


@gluon.jit
def _sched_fence(x):
    """A register move in asm with side effects: memory operations do not move across it."""
    return gl.inline_asm_elementwise(
        asm="v_mov_b32 $0, $1",
        constraints="=v,v",
        args=[x],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _after_memory_ops(x):
    """x unchanged (bf16, two per register), by an asm with side effects: it stays below the
    memory operations before it (the last tile's LDS reads), and so does any use of x."""
    return gl.inline_asm_elementwise(
        asm="v_mov_b32 $0, $1",
        constraints="=v,v",
        args=[x],
        dtype=gl.bfloat16,
        is_pure=False,
        pack=2,
    )


@gluon.jit
def _rcp_approx(x):
    """1 / x by v_rcp_f32 (1 ulp). The nops give the transcendental's result the wait state
    gfx950 requires before a VALU reads it, which the compiler cannot see inside the asm."""
    return gl.inline_asm_elementwise(
        asm="s_nop 0\n\tv_rcp_f32 $0, $1\n\ts_nop 0",
        constraints="=v,v",
        args=[x],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _zero_pad_rows(
    pid,
    q_end,
    num_tokens,
    y_ptr,
    stride_y,
    output_ptr,
    output_stride_0,
    output_stride_1,
    lse_ptr,
    stride_lse,
    BLOCK_Q: gl.constexpr,
    NUM_QUERY_HEADS: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    ZR: gl.constexpr,
    ZC: gl.constexpr,
    WRITE_O: gl.constexpr,
    head_grp,
):
    """Inkling2: zero the rows [pid * BLOCK_Q, pid * BLOCK_Q + BLOCK_Q) of y (and of o and lse)
    past the batch's last query q_end and below num_tokens."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    # (one head group zeroes them; the others hold the same rows)
    if ((pid + 1) * BLOCK_Q > q_end) & (head_grp == 0):
        z_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [1, 64], [NUM_WARPS, 1], [1, 0]
        )
        zr = pid * BLOCK_Q + gl.arange(0, ZR, layout=gl.SliceLayout(1, z_layout))
        zc = gl.arange(0, ZC, layout=gl.SliceLayout(0, z_layout))
        z_ok = (zr >= q_end) & (zr < num_tokens) & (zr < pid * BLOCK_Q + BLOCK_Q)
        z_row = z_ok[:, None] & (zc < NUM_QUERY_HEADS * HEAD_SIZE)[None, :]
        zr64 = zr.to(gl.int64)[:, None]
        gl.store(
            y_ptr + zr64 * stride_y + zc[None, :],
            gl.zeros([ZR, ZC], y_ptr.dtype.element_ty, layout=z_layout),
            mask=z_row,
        )
        if WRITE_O:
            gl.store(
                output_ptr
                + zr64 * output_stride_0
                + (zc // HEAD_SIZE)[None, :] * output_stride_1
                + (zc % HEAD_SIZE)[None, :],
                gl.zeros([ZR, ZC], output_ptr.dtype.element_ty, layout=z_layout),
                mask=z_row,
            )
            gl.store(
                lse_ptr + zr64 * stride_lse + zc[None, :],
                gl.zeros([ZR, ZC], lse_ptr.dtype.element_ty, layout=z_layout),
                mask=z_ok[:, None] & (zc < NUM_QUERY_HEADS)[None, :],
            )


@gluon.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    use_q_block_mode: tl.constexpr = True,
):
    left = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = gl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@gluon.jit
def _rank_major_slots(query_start_len_ptr, num_seqs, n_rows, BLOCK_Q: gl.constexpr):
    """Inkling2: the request slots that the rank-major order runs over (through the last one
    with queries), or 0 when their ranks do not fit in the grid's n_rows rows."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    s_layout: gl.constexpr = gl.SliceLayout(
        0, gl.BlockedLayout([1, 1], [1, 64], [NUM_WARPS, 1], [1, 0])
    )
    n_slots: gl.int32 = 1
    max_nb: gl.int32 = 0
    for c in range(0, num_seqs, 64):
        s = c + gl.arange(0, 64, layout=s_layout)
        ok = s < num_seqs
        lo = gl.load(query_start_len_ptr + s, mask=ok, other=0).to(gl.int32)
        hi = gl.load(query_start_len_ptr + s + 1, mask=ok, other=0).to(gl.int32)
        n_slots = gl.maximum(n_slots, gl.max(gl.where(hi > lo, s + 1, 0), axis=0))
        max_nb = gl.maximum(max_nb, gl.max((hi - lo + BLOCK_Q - 1) // BLOCK_Q, axis=0))
    return gl.where(n_slots * max_nb <= n_rows, n_slots, 0)


@gluon.jit
def _ua_block(
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    sink_ptr,  # [num_query_heads]
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs+1]
    query_stride_0,
    query_stride_1,
    output_stride_0,
    output_stride_1,
    k_descale_ptr,
    v_descale_ptr,
    q_descale_ptr,
    out_scale_ptr,
    USE_SINKS: gl.constexpr,  # bool
    SLIDING_WINDOW: gl.constexpr,  # int
    num_blocks,
    stride_k_cache_0: gl.constexpr,
    stride_k_cache_1: gl.constexpr,
    stride_k_cache_2: gl.constexpr,
    stride_k_cache_3: gl.constexpr,
    stride_v_cache_0: gl.constexpr,
    stride_v_cache_1: gl.constexpr,
    stride_v_cache_2: gl.constexpr,
    stride_v_cache_3: gl.constexpr,
    block_table_stride: tl.int32,
    num_seqs: tl.int32,
    SCALE,
    SOFTCAP,
    NUM_QUERY_HEADS: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ARCH_NAME: gl.constexpr,
    USE_LOAD_BUFFER_OP: gl.constexpr = False,
    USE_STORE_BUFFER_OP: gl.constexpr = False,
    ALL_DECODE: gl.constexpr = False,
    FP8_MIN: gl.constexpr = float8_info.min,
    FP8_MAX: gl.constexpr = float8_info.max,
    CAUSAL: gl.constexpr = True,
    REMOVE_INDIRECT_ACCESS: gl.constexpr = False,
    NUM_BUFFERS: gl.constexpr = 2,
    MFMA_DIM: gl.constexpr = 32,
    USE_SOFTCAP: gl.constexpr = False,
    SHUFFLED_KV_CACHE: gl.constexpr = False,
    KV_SHUFFLE_WIDTH: gl.constexpr = 0,
    # Split-KV (3d grid)
    NUM_SPLITS: gl.constexpr = 1,
    partial_m_ptr=None,  # [num_tokens, num_query_heads, NUM_SPLITS]
    partial_l_ptr=None,  # [num_tokens, num_query_heads, NUM_SPLITS]
    partial_acc_ptr=None,  # [num_tokens, num_query_heads, NUM_SPLITS, head_size]
    # Inkling2: relative bias, sheared (num_tokens, num_query_heads, E_PAD); see key0 below
    rel_bias_ptr=None,
    stride_rb_t=0,
    stride_rb_h=0,
    E_PAD: gl.constexpr = 1040,
    gate_ptr=None,  # [num_tokens, num_query_heads * head_size]
    stride_gate=0,
    tsink_ptr=None,  # [num_tokens, num_query_heads], per-token sink logits
    stride_tsink=0,
    y_ptr=None,  # [num_tokens, num_query_heads * head_size], gated output
    stride_y=0,
    lse_ptr=None,  # [num_tokens, num_query_heads], natural-log LSE (WRITE_O)
    stride_lse=0,
    WRITE_O: gl.constexpr = False,
    # Inkling2 FOLD: the bias computed in the kernel from r (num_tokens, num_query_heads, d_rel)
    # and proj^T (REL_E, d_rel), instead of read from rel_bias_ptr
    FOLD: gl.constexpr = False,
    r_ptr=None,
    stride_r_t=0,
    stride_r_h=0,
    wt_ptr=None,
    D_REL: gl.constexpr = 16,
    REL_E: gl.constexpr = 1024,
    # Inkling2: the output rows (T) and the power-of-two tile that zeroes padded rows
    num_tokens=0,
    ZERO_ROWS: gl.constexpr = 32,
    ZERO_COLS: gl.constexpr = 1024,
    CONTIG_KV: gl.constexpr = False,
    ZERO_PAD: gl.constexpr = True,
    # Inkling2 RAIL_KV (local layers, no staging launch): key_cache_ptr / value_cache_ptr are
    # the extend's k / v (rows of stride_k_cache_1), kpool_ptr / vpool_ptr the layer's pools
    # (rows of the same strides) whose slots kv_indices names, request i's window rail being
    # kv_indices[kv_indptr[i] : kv_indptr[i + 1]] (its last SLIDING_WINDOW - 1 used)
    RAIL_KV: gl.constexpr = False,
    kpool_ptr=None,
    vpool_ptr=None,
    kv_indptr_ptr=None,
    kv_indices_ptr=None,
    # Inkling2: query heads per program (a divisor of the KV head's query heads); grid axis 0
    # runs KV head x head group, and a block holds BLOCK_M // HEADS_PER_PROG tokens
    HEADS_PER_PROG: gl.constexpr = 0,
    p_ax0=0,
    p_ax1=0,
    # Inkling2 split launch (SPLIT): piece 1 runs the block's key tiles from its cut on (the
    # tail, with the near tiles), piece 2 the far tiles before the cut (the head); each stores
    # its partial (acc, M, L) to ws_ptr and _split_merge_kernel finishes the block. The cut
    # leaves split_tau tiles to the tail (all of them when the block has no more).
    SPLIT: gl.constexpr = False,
    piece=0,
    split_tau=0,
    ws_ptr=None,
    RANK_MAJOR: gl.constexpr = False,
):
    """One query block: (KV head x head group) p_ax0, block position p_ax1 (the grid row of
    the non-persistent launch), ordered as the launch order below says."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    QPK: gl.constexpr = NUM_QUERY_HEADS // NUM_KV_HEADS
    gl.static_assert(HEADS_PER_PROG > 0 and QPK % HEADS_PER_PROG == 0)
    NGRP: gl.constexpr = QPK // HEADS_PER_PROG
    kv_head_idx = p_ax0 // NGRP
    head_grp = p_ax0 % NGRP
    # = kv_head_idx * QPK + head_grp * HEADS_PER_PROG
    head_base = p_ax0 * HEADS_PER_PROG
    q_block_global_idx = 0
    # program_id(2) is 0 for a 2d grid (NUM_SPLITS==1), so this is always safe.
    split_idx = gl.program_id(2)
    Q_FP8: gl.constexpr = query_ptr.dtype.is_fp8()
    KV_FP8: gl.constexpr = key_cache_ptr.dtype.is_fp8()
    # Inkling2: AITER modes this fork never launches. Split-KV and the single-buffer loop
    # would drop the bias, gate or sink; the rest are untested with them.
    gl.static_assert(not ALL_DECODE and NUM_SPLITS == 1 and NUM_BUFFERS == 2)
    gl.static_assert(CAUSAL and not REMOVE_INDIRECT_ACCESS and not SHUFFLED_KV_CACHE)
    gl.static_assert(not USE_SINKS and not USE_SOFTCAP and not Q_FP8 and not KV_FP8)

    cfg = AttentionConfig(
        ARCH_NAME,
        NUM_WARPS,
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        NUM_QUERY_HEADS,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        USE_SINKS,
        USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP,
        ALL_DECODE,
        Q_FP8,
        KV_FP8,
        CAUSAL,
        NUM_BUFFERS,
        MFMA_DIM,
        SHUFFLED_KV_CACHE,
        KV_SHUFFLE_WIDTH,
        USE_SOFTCAP,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
        HEADS_PER_PROG,
    )

    if not USE_STORE_BUFFER_OP:
        output_stride_0 = output_stride_0.to(gl.int64)
        output_stride_1 = output_stride_1.to(gl.int64)

    if not ALL_DECODE:
        # Inkling2 launch order: rank-major, so position p is rank p // n (0 = the request's
        # last, heaviest, block) of request p % n, with n = num_seqs (RANK_MAJOR) or the slots
        # through the last with queries, leaving a prefill graph's empty slots out; when those
        # ranks overflow the grid, p is a row of AITER's block index space instead.
        pid = p_ax1
        # Inkling2: rows past the batch's last query (a graph's bucket padding) are never
        # stored by an attention program; program p zeroes those of rows [p*BQ, p*BQ + BQ).
        # (ZERO_PAD False: a local layer's staging launch already zeroed them. RAIL_KV: at
        # the program's end instead, so no load waits for the batch's last query here)
        if ZERO_PAD and not RAIL_KV:
            q_end = gl.load(query_start_len_ptr + num_seqs).to(gl.int32)
            _zero_pad_rows(
                pid, q_end, num_tokens, y_ptr, stride_y, output_ptr, output_stride_0,
                output_stride_1, lse_ptr, stride_lse, cfg.BLOCK_Q, NUM_QUERY_HEADS,
                HEAD_SIZE, ZERO_ROWS, ZERO_COLS, WRITE_O, head_grp,
            )  # fmt: skip
        if RANK_MAJOR:
            seq_idx = pid % num_seqs
        else:
            if num_seqs == 1:
                n_rm: gl.int32 = 1
            else:
                n_rm = _rank_major_slots(
                    query_start_len_ptr, num_seqs, gl.num_programs(1), cfg.BLOCK_Q
                )
            if n_rm > 0:
                seq_idx = pid % n_rm
            else:
                seq_idx = find_seq_idx(query_start_len_ptr, pid, num_seqs, cfg.BLOCK_Q)

        if RAIL_KV:
            # issued with the request's query extent, not after it
            r_lo = gl.load(kv_indptr_ptr + seq_idx).to(gl.int32)
            r_hi = gl.load(kv_indptr_ptr + seq_idx + 1).to(gl.int32)
            q_end = gl.load(query_start_len_ptr + num_seqs).to(gl.int32)
        else:
            # Inkling2 prologue: the request's length and (staged rows) first page id need
            # only seq_idx, so they go out with the query extent, one scalar round trip
            # instead of three; the early return tests them too (never true for a request
            # with tokens), so the compiler cannot sink their loads past it
            if CONTIG_KV:
                blk0_ld = gl.load(block_tables_ptr + seq_idx * block_table_stride)
            seq_len_ld = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
        cur_batch_in_all_start_index = gl.load(query_start_len_ptr + seq_idx).to(
            gl.int32
        )
        cur_batch_in_all_stop_index = gl.load(query_start_len_ptr + seq_idx + 1).to(
            gl.int32
        )
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index
        if RANK_MAJOR:
            q_block_rank = pid // num_seqs
        elif n_rm > 0:
            q_block_rank = pid // n_rm
        else:
            q_block_rank = pid - (cur_batch_in_all_start_index // cfg.BLOCK_Q + seq_idx)
        q_block_local_idx = (
            (cur_batch_query_len + cfg.BLOCK_Q - 1) // cfg.BLOCK_Q - 1 - q_block_rank
        )
        if RAIL_KV:
            # (the rail bounds in the test, which kv_indptr never meets, so their loads issue
            # with the query extent's instead of after this branch)
            no_block = (q_block_local_idx < 0) | (r_hi < r_lo)
        elif CONTIG_KV:
            no_block = (q_block_local_idx < 0) | (seq_len_ld < 0) | (blk0_ld < 0)
        else:
            no_block = (q_block_local_idx < 0) | (seq_len_ld < 0)
        if no_block:
            if RAIL_KV:
                _zero_pad_rows(
                    pid, q_end, num_tokens, y_ptr, stride_y, output_ptr, output_stride_0,
                    output_stride_1, lse_ptr, stride_lse, cfg.BLOCK_Q, NUM_QUERY_HEADS,
                    HEAD_SIZE, ZERO_ROWS, ZERO_COLS, WRITE_O, head_grp,
                )  # fmt: skip
            return
    else:
        # Decode fast path: one program per sequence, no binary search
        seq_idx = q_block_global_idx
        q_block_local_idx: gl.int32 = 0
        cur_batch_query_len: gl.int32 = 1
        cur_batch_in_all_start_index: gl.int32 = q_block_global_idx

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.q_layout))
    offs_d = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.q_layout))
    query_pos = q_block_local_idx * cfg.BLOCK_Q + offs_m // cfg.NUM_QUERIES_PER_KV

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = head_base + offs_m % cfg.NUM_QUERIES_PER_KV

    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = query_offset_1 < NUM_QUERY_HEADS
    query_mask = query_mask_0[:, None] & query_mask_1[:, None]

    q_offs = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    if RAIL_KV:
        # Inkling2: no `other` (a masked row reads out of range, 0), so no select waits for q
        # here: its latency runs under the rest of the block's setup until the first QK
        q = gl.amd.cdna4.buffer_load(
            ptr=query_ptr,
            offsets=q_offs,
            mask=query_mask,
            cache=cfg.Q_CACHE_MODIFIER,
        )
    else:
        q = gl.amd.cdna4.buffer_load(
            ptr=query_ptr,
            offsets=q_offs,
            mask=query_mask,
            other=0.0,
            cache=cfg.Q_CACHE_MODIFIER,
        )

    if RAIL_KV:
        seq_len = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
    else:
        seq_len = seq_len_ld
    context_len = seq_len - cur_batch_query_len
    block_tables_ptr_shifted = block_tables_ptr + seq_idx * block_table_stride
    if CONTIG_KV:
        # Inkling2 local layers: the request's staged rows are contiguous, so the key tiles can
        # start at the block's first window key instead of a page edge: shift every position
        # back by kv_shift (scores, masks and the bias depend on distances only). The band is
        # then 17 tiles with one window-edge tile, not 17-18 with one or two.
        gl.static_assert(SLIDING_WINDOW > 0 and FOLD and TILE_SIZE == BLOCK_SIZE)
        kv_shift = (
            gl.maximum(
                context_len + q_block_local_idx * cfg.BLOCK_Q - SLIDING_WINDOW + 1, 0
            )
            % TILE_SIZE
        )
        seq_len = seq_len - kv_shift
        context_len = context_len - kv_shift
        contig_base = blk0_ld * stride_k_cache_0 + kv_shift * stride_k_cache_1
    elif RAIL_KV:
        # Inkling2 local layers without staging: positions count from the rail's first used
        # key (the request's last SLIDING_WINDOW - 1 cached keys, pn of them), as the staged
        # rows did, then shift back by kv_shift so the key tiles start at the block's first
        # window key (CONTIG_KV's band). A row below the context reads its pool slot through
        # kv_indices, a later one its row of k / v.
        gl.static_assert(SLIDING_WINDOW > 0 and FOLD and TILE_SIZE == BLOCK_SIZE)
        pn = gl.minimum(r_hi - r_lo, SLIDING_WINDOW - 1)
        qlo_r = q_block_local_idx * cfg.BLOCK_Q
        kv_shift = gl.maximum(pn + qlo_r - SLIDING_WINDOW + 1, 0) % TILE_SIZE
        # the block's window reaches the rail
        rail_blk = (qlo_r < SLIDING_WINDOW - 1) & (pn > 0)
        context_len = pn - kv_shift
        seq_len = context_len + cur_batch_query_len
        contig_base = (
            context_len,
            seq_len,
            cur_batch_in_all_start_index - context_len,
            r_hi - context_len,
            kpool_ptr,
            vpool_ptr,
            kv_indices_ptr,
        )
    else:
        contig_base = 0
    if CAUSAL:
        max_seq_prefix_len = (
            context_len
            + q_block_local_idx * cfg.BLOCK_Q
            + (BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV
            + 1
        )
        # Clamp to [1, seq_len]. The lower bound handles the degenerate case
        # where every query in this M-block has an empty causally-allowed key
        # set (happens when cur_batch_query_len > kv_len and q_pos+context_len<0
        # for the whole block). Forcing tile_end >= 1 keeps the loop-final
        # "last masked tile" well-defined (j=0 with all-mask, not j=-N).
        max_seq_prefix_len = gl.maximum(1, gl.minimum(max_seq_prefix_len, seq_len))
    else:
        max_seq_prefix_len = seq_len

    pgm = AttentionProgram.initialize(
        cfg,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        q_descale_ptr,
        k_descale_ptr,
        v_descale_ptr,
        out_scale_ptr,
        SCALE,
        SOFTCAP,
        max_seq_prefix_len,
        q_block_local_idx,
        cur_batch_query_len,
        context_len,
        query_pos,
        query_mask,
        cur_batch_in_all_start_index,
        kv_head_idx,
        output_stride_0,
        output_stride_1,
        split_idx,
        NUM_SPLITS,
        PRESCALED=True,
    )

    if NUM_SPLITS > 1 and pgm.tile_start >= pgm.tile_end:
        # past this block's causal or window edge, but reduce_segments still
        # reads it
        if pgm.tile_start * TILE_SIZE < seq_len:
            empty_m = gl.zeros(
                [BLOCK_M], dtype=gl.float32, layout=gl.SliceLayout(1, cfg.pv_layout)
            )
            empty_l = empty_m
            if USE_SINKS:
                offs_m_pv = gl.arange(
                    0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout)
                )
                query_offset_1_pv = head_base + offs_m_pv % cfg.NUM_QUERIES_PER_KV
                empty_m = (
                    gl.amd.cdna4.buffer_load(
                        ptr=sink_ptr,
                        offsets=query_offset_1_pv,
                        mask=(query_offset_1_pv < NUM_QUERY_HEADS) & (split_idx == 0),
                        other=float("-inf"),
                    ).to(dtype=gl.float32)
                    * cfg.RCP_LN2
                )
                empty_l = gl.where(empty_m > float("-inf"), 1.0, 0.0)
            pgm.store_partial(
                empty_m,
                empty_l,
                gl.zeros([BLOCK_M, HEAD_SIZE], dtype=gl.float32, layout=cfg.pv_layout),
                partial_m_ptr,
                partial_l_ptr,
                partial_acc_ptr,
                split_idx,
                q_block_local_idx,
                cur_batch_in_all_start_index,
                kv_head_idx,
                cur_batch_query_len,
                NUM_SPLITS,
            )
        return

    # TILE_SIZE == BLOCK_SIZE: one page per tile (fast path). Otherwise gather
    if TILE_SIZE == BLOCK_SIZE:
        KVLoader: gl.constexpr = AsyncKVLoader
    else:
        KVLoader: gl.constexpr = AsyncGatherKVLoader

    kv_loader = KVLoader.initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        kv_head_idx,
        num_blocks,
        REMOVE_INDIRECT_ACCESS,
    )

    if not USE_SINKS:
        M = gl.full(
            [BLOCK_M],
            float("-inf"),
            dtype=gl.float32,
            layout=gl.SliceLayout(1, cfg.pv_layout),
        )
    else:
        offs_m_pv = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
        query_offset_1_pv = head_base + offs_m_pv % cfg.NUM_QUERIES_PER_KV
        query_mask_1_pv = query_offset_1_pv < NUM_QUERY_HEADS
        # Split-KV: only split 0 seeds M with the sink logit so it is counted
        # exactly once
        if NUM_SPLITS == 1 or split_idx == 0:
            M = gl.amd.cdna4.buffer_load(
                ptr=sink_ptr,
                offsets=query_offset_1_pv,
                mask=query_mask_1_pv,
                other=float("-inf"),
            ).to(dtype=gl.float32)
            # NOTE: See softmax0 why
            M = M * cfg.RCP_LN2
        else:
            M = gl.full(
                [BLOCK_M],
                float("-inf"),
                dtype=gl.float32,
                layout=gl.SliceLayout(1, cfg.pv_layout),
            )

    L = gl.full(
        [BLOCK_M], 1.0, dtype=gl.float32, layout=gl.SliceLayout(1, cfg.pv_layout)
    )

    acc = gl.zeros([BLOCK_M, HEAD_SIZE], dtype=gl.float32, layout=cfg.pv_layout)
    if SPLIT:
        # the cut: split_tau tiles stay with the tail, the far tiles before it go to the head
        split_pos = p_ax1 * (NUM_KV_HEADS * NGRP) + p_ax0
        j_near_s = gl.maximum(
            (context_len + q_block_local_idx * cfg.BLOCK_Q - REL_E + 1) // TILE_SIZE, 0
        )
        far_end_s = gl.maximum(pgm.tile_start, gl.minimum(j_near_s, pgm.safe_tile_end))
        cut = gl.maximum(
            gl.minimum(gl.maximum(pgm.tile_end - split_tau, 0), far_end_s),
            pgm.tile_start,
        )
        if piece == 2:
            if cut > pgm.tile_start:
                M, L, acc = attention_loop_far(
                    pgm, kv_loader, q, M, L, acc, pgm.tile_start, cut, SCALE
                )
                _store_split_partial(ws_ptr, split_pos * 2 + 1, M, L, acc)
            return
        no_head = cut <= pgm.tile_start
        # the tail: the same block from tile `cut` on
        pgm = AttentionProgram(
            pgm.cfg,
            pgm.q,
            pgm.key_cache_ptr,
            pgm.value_cache_ptr,
            pgm.output_ptr,
            cut,
            pgm.tile_end,
            gl.maximum(pgm.safe_tile_end, cut),
            pgm.query_mask_qk,
            pgm.context_len_q_pos_qk,
            pgm.QK_scale,
            pgm.SM_scale,
            pgm.SOFTCAP,
            pgm.SOFTCAP_SCALE,
            pgm.out_scale,
            pgm.v_descale,
        )
    # Inkling2 bias rows: row r of token t, head h reads the sheared row (t, h), whose column c
    # is key key0(t) + c with key0 = floor8(pos) - (E_PAD - 8) (inkling2_ua_hip)
    gl.static_assert(TILE_SIZE >= 8, "the bias tile loads 8 keys per thread")
    BIAS_TPW_N: gl.constexpr = TILE_SIZE // 8 if TILE_SIZE <= 512 else 64
    bias_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // BIAS_TPW_N, BIAS_TPW_N], [NUM_WARPS, 1], [1, 0]
    )
    offs_m_qk = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, bias_layout))
    qpos_qk = q_block_local_idx * cfg.BLOCK_Q + offs_m_qk // cfg.NUM_QUERIES_PER_KV
    head_qk = head_base + offs_m_qk % cfg.NUM_QUERIES_PER_KV
    ok_qk = (qpos_qk < cur_batch_query_len) & (head_qk < NUM_QUERY_HEADS)
    qpos_c = gl.minimum(qpos_qk, cur_batch_query_len - 1)
    key0_r = (context_len + qpos_c) // 8 * 8 - (E_PAD - 8)
    row_r = (
        (cur_batch_in_all_start_index + qpos_c) * stride_rb_t
        + head_qk * stride_rb_h
        - key0_r
    )
    b_row = row_r[:, None]
    b_key0 = key0_r[:, None]
    b_pos = (context_len + qpos_c)[:, None]
    b_ok = ok_qk[:, None]
    b_scale = SCALE
    # Inkling2 epilogue operands: buffer loads from the block's first token (no per-row
    # branches; masked rows read 0), issued by the loop at its last tile
    offs_m_o = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
    offs_d_o = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
    row_o = offs_m_o // cfg.NUM_QUERIES_PER_KV
    qpos_o = q_block_local_idx * cfg.BLOCK_Q + row_o
    head_o = head_base + offs_m_o % cfg.NUM_QUERIES_PER_KV
    # BLOCK_M rows past BLOCK_Q * NUM_QUERIES_PER_KV repeat the next block's first token, which
    # that block also writes; storing them here too races two accumulation orders
    ok_o = (
        (qpos_o < cur_batch_query_len)
        & (head_o < NUM_QUERY_HEADS)
        & (row_o < cfg.BLOCK_Q)
    )
    tok0_o = (cur_batch_in_all_start_index + q_block_local_idx * cfg.BLOCK_Q).to(
        gl.int64
    )
    # the gate and y in the A-operand layout (k_width 8): 8 consecutive columns per lane, so
    # 16-byte accesses; v_permlane32_swap moves them to and from the accumulator layout
    st_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=cfg.pv_layout, k_width=8
    )
    offs_m_s = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, st_layout))
    offs_d_s = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, st_layout))
    row_s = offs_m_s // cfg.NUM_QUERIES_PER_KV
    head_s = head_base + offs_m_s % cfg.NUM_QUERIES_PER_KV
    ok_s = (
        (q_block_local_idx * cfg.BLOCK_Q + row_s < cur_batch_query_len)
        & (head_s < NUM_QUERY_HEADS)
        & (row_s < cfg.BLOCK_Q)
    )
    cols_s = (head_s * HEAD_SIZE)[:, None] + offs_d_s[None, :]
    gate_blk = gate_ptr + tok0_o * stride_gate
    gate_offs = (row_s * stride_gate)[:, None] + cols_s
    sink_blk = tsink_ptr + tok0_o * stride_tsink
    sink_offs = row_o * stride_tsink + head_o
    # Inkling2: the first key tile inside every row's window (rows up to the block's last,
    # padding rows included); tiles from it on need no window mask
    if SLIDING_WINDOW > 0:
        p_max = (
            context_len
            + q_block_local_idx * cfg.BLOCK_Q
            + (BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV
        )
        j_full = (
            gl.maximum(p_max - SLIDING_WINDOW + 1, 0) + TILE_SIZE - 1
        ) // TILE_SIZE
    else:
        j_full = 0
    if NUM_BUFFERS == 1:
        M, L, acc = attention_loop_single_buffer(
            pgm,
            kv_loader,
            q,
            M,
            L,
            acc,
            rel_bias_ptr,
            b_row,
            b_key0,
            b_pos,
            b_ok,
            b_scale,
        )
    elif FOLD:
        # G per key tile: BLOCK_Q tokens x 6 heads rows over the tile's distances plus BLOCK_Q - 1
        GU: gl.constexpr = 2 * TILE_SIZE
        gl.static_assert(
            TILE_SIZE + cfg.BLOCK_Q <= GU, "G must cover the tile's skewed distances"
        )
        G_WM: gl.constexpr = min(NUM_WARPS, BLOCK_M // 32)
        gmfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[32, 32, 16],
            transposed=True,
            warps_per_cta=[G_WM, NUM_WARPS // G_WM],
        )
        # r split by token parity along K: [r, 0] for an even token t_m = m // 6, [0, r] for
        # an odd one. With _load_fold_w's B (rows e and e + 1 per column), row m of G is
        # r_m . proj[e + (t_m & 1)]: one exact product plus zero terms, so bitwise the K = d_rel
        # product, and a row's bias run starts at an even column (int32 pair reads)
        KR: gl.constexpr = 2 * D_REL
        # loaded straight in the MFMA's A operand layout (16-byte runs along d_rel), so no
        # convert through LDS waits on it (and on every load before it) with a vmcnt(0)
        blk_r: gl.constexpr = gl.DotOperandLayout(
            operand_index=0, parent=gmfma, k_width=8
        )
        mr = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blk_r))
        qpos_r = gl.minimum(
            q_block_local_idx * cfg.BLOCK_Q + mr // cfg.NUM_QUERIES_PER_KV,
            cur_batch_query_len - 1,
        )
        head_r = gl.minimum(
            head_base + mr % cfg.NUM_QUERIES_PER_KV,
            NUM_QUERY_HEADS - 1,
        )
        dr = gl.arange(0, KR, layout=gl.SliceLayout(0, blk_r))
        par_r = (mr // cfg.NUM_QUERIES_PER_KV) % 2
        # a buffer load without `other`: the masked half reads out of range, which returns 0,
        # so no select waits on it here
        r_a = gl.amd.cdna4.buffer_load(
            ptr=r_ptr,
            offsets=(
                (cur_batch_in_all_start_index + qpos_r) * stride_r_t
                + head_r * stride_r_h
            )[:, None]
            + (dr % D_REL)[None, :],
            mask=(dr // D_REL)[None, :] == par_r[:, None],
        )
        # G column v of tile j holds distance P0 + TILE_SIZE - j * TILE_SIZE - v (+ the row's
        # parity), P0 the block's first query position; row m's bias of key c then sits at
        # column GU - TILE_SIZE - (t_m - t_m % 2) + c, an even start
        g_base0 = context_len + q_block_local_idx * cfg.BLOCK_Q + TILE_SIZE
        gl.static_assert(
            BLOCK_M == 128 and TILE_SIZE == 64 and GU == 128,
            "the pair layouts below are written for the 128 x 64 score tile",
        )
        # the score tile's layout (transposed MFMA, warps along rows) on bf16 pairs:
        # joined with the pair's second element and reshaped, it is cfg.qk_layout
        if MFMA_DIM == 32:
            gl.static_assert(NUM_WARPS == 4)
            pair_l: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 1], [0, 4], [0, 8], [0, 16]],
                lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 2]],
                warp_bases=[[32, 0], [64, 0]],
                block_bases=[],
                shape=[BLOCK_M, TILE_SIZE // 2],
            )
        else:
            # Inkling2 local layers: 16x16 MFMA on 8 warps
            gl.static_assert(MFMA_DIM == 16 and NUM_WARPS == 8)
            pair_l: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 1], [0, 8], [0, 16]],
                lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 2], [0, 4]],
                warp_bases=[[16, 0], [32, 0], [64, 0]],
                block_bases=[],
                shape=[BLOCK_M, TILE_SIZE // 2],
            )
        mg = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pair_l))
        cg = gl.arange(0, TILE_SIZE // 2, layout=gl.SliceLayout(0, pair_l))
        g_idx = ((GU - TILE_SIZE) // 2 - (mg // cfg.NUM_QUERIES_PER_KV) // 2)[
            :, None
        ] + cg[None, :]
        # Row-major G with 4 bf16 (8 bytes) of padding per row: a row starts 66 dwords after
        # the last, so the 32 rows of a store (a lane holds one row) land on distinct bank
        # pairs; the vec-4 / 8-phase swizzle put them on 8 (an 8-way conflicted store)
        # two separate allocations (GA, GB), so the compiler sees that a tile's gather and the
        # next tile's store touch different memory (one [2, ...] allocation indexed at run
        # time drew a barrier between them every tile)
        g_a = gl.allocate_shared_memory(
            gl.bfloat16,
            [BLOCK_M, GU],
            layout=_g_padded_layout(BLOCK_M, GU, 4),
        )
        g_b = gl.allocate_shared_memory(
            gl.bfloat16,
            [BLOCK_M, GU],
            layout=_g_padded_layout(BLOCK_M, GU, 4),
        )
        j_near = gl.maximum(
            (context_len + q_block_local_idx * cfg.BLOCK_Q - REL_E + 1) // TILE_SIZE, 0
        )
        if RAIL_KV:
            # a block whose window reaches the rail gathers its rows per lane; any other reads
            # consecutive k / v rows (its own loop instance, so its copies stay as cheap)
            if rail_blk:
                M, L, acc, gate_raw, sink_raw = attention_loop_standard(
                    pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok,
                    b_scale, g_a, g_b, True, r_a, wt_ptr, g_base0, g_idx, REL_E, j_near,
                    j_full, gate_blk, gate_offs, ok_s, sink_blk, sink_offs, ok_o,
                    contig_base, True, 2,
                )  # fmt: skip
            else:
                M, L, acc, gate_raw, sink_raw = attention_loop_standard(
                    pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok,
                    b_scale, g_a, g_b, True, r_a, wt_ptr, g_base0, g_idx, REL_E, j_near,
                    j_full, gate_blk, gate_offs, ok_s, sink_blk, sink_offs, ok_o,
                    contig_base, True, 1,
                )  # fmt: skip
        else:
            M, L, acc, gate_raw, sink_raw = attention_loop_standard(
                pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, g_a,
                g_b, True, r_a, wt_ptr, g_base0, g_idx, REL_E, j_near,
                j_full, gate_blk, gate_offs, ok_s, sink_blk, sink_offs, ok_o,
                contig_base, CONTIG_KV,
            )  # fmt: skip
    else:
        bias_smem = gl.allocate_shared_memory(
            rel_bias_ptr.type.element_ty,
            [2, BLOCK_M, TILE_SIZE],
            layout=gl.SwizzledSharedLayout(
                vec=8, per_phase=1, max_phase=8, order=[1, 0]
            ),
        )
        M, L, acc, gate_raw, sink_raw = attention_loop_standard(
            pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, bias_smem,
            bias_smem, False, 0, wt_ptr, 0, 0, REL_E, 0, j_full, gate_blk, gate_offs, ok_s, sink_blk,
            sink_offs, ok_o, 0, False,
        )  # fmt: skip

    if SPLIT:
        # the tail's partial; a block with no head gets an empty head partial from its tail.
        # The epilogue below then stores nothing: _split_merge_kernel finishes the block
        _store_split_partial(ws_ptr, split_pos * 2, M, L, acc)
        if no_head:
            _store_split_partial(
                ws_ptr,
                split_pos * 2 + 1,
                gl.full(
                    [BLOCK_M], float("-inf"), dtype=gl.float32, layout=M.type.layout
                ),
                gl.zeros([BLOCK_M], dtype=gl.float32, layout=L.type.layout),
                gl.zeros(
                    [BLOCK_M, HEAD_SIZE], dtype=gl.float32, layout=acc.type.layout
                ),
            )
        ok_s = ok_s & (row_s < 0)

    if NUM_SPLITS > 1:
        pgm.store_partial(
            M,
            L,
            acc,
            partial_m_ptr,
            partial_l_ptr,
            partial_acc_ptr,
            split_idx,
            q_block_local_idx,
            cur_batch_in_all_start_index,
            kv_head_idx,
            cur_batch_query_len,
            NUM_SPLITS,
        )
        return

    # Inkling2 epilogue: o * sigmoid(gate) * sigmoid(lse - sink) (gate_sink's math), per token and
    # head; M is the row max in log2 units (softmax_part0), so lse = (M + log2 L) * ln 2.
    # Per row one reciprocal of L and one sink sigmoid, folded into one factor; per element
    # the gate sigmoid with a hardware reciprocal (1 ulp) instead of an IEEE divide
    has_keys = L > 0.0
    L_safe = gl.where(has_keys, L, 1.0)
    inv_l = 1.0 / L_safe
    lse = gl.where(
        has_keys,
        (M + gl.log2(L_safe)) * 0.6931471805599453,
        float("-inf"),
    )
    sink = sink_raw.to(gl.float32)
    row_f = inv_l / (gl.exp2(-(lse - sink) * 1.4426950408889634) + 1.0)
    # the gate's first use stays past the last tile's work, so its load's wait does too; it
    # arrives in 16-byte runs (the A-operand layout) and moves to the accumulator's by swaps
    gate = gl.convert_layout(_after_memory_ops(gate_raw), cfg.pv_layout).to(gl.float32)
    sig_g = _rcp_approx(gl.exp2(gate * -1.4426950408889634) + 1.0)
    y = acc * row_f[:, None] * sig_g
    # stored from the A-operand layout: 16-byte stores, half the accumulator layout's count
    gl.amd.cdna4.buffer_store(
        gl.convert_layout(y.to(y_ptr.dtype.element_ty), st_layout),
        y_ptr + tok0_o * stride_y,
        offsets=(row_s * stride_y)[:, None] + cols_s,
        mask=ok_s[:, None],
    )
    if WRITE_O:
        tok_o = (cur_batch_in_all_start_index + qpos_o).to(gl.int64)
        out = acc * inv_l[:, None]
        o_offs = (
            tok_o[:, None] * output_stride_0
            + head_o[:, None] * output_stride_1
            + offs_d_o[None, :]
        )
        gl.store(
            output_ptr + o_offs, out.to(output_ptr.dtype.element_ty), mask=ok_o[:, None]
        )
        gl.store(lse_ptr + tok_o * stride_lse + head_o, lse, mask=ok_o)
    if RAIL_KV:
        # padded rows: no attention program stores them, so the order does not matter
        _zero_pad_rows(
            pid, q_end, num_tokens, y_ptr, stride_y, output_ptr, output_stride_0,
            output_stride_1, lse_ptr, stride_lse, cfg.BLOCK_Q, NUM_QUERY_HEADS,
            HEAD_SIZE, ZERO_ROWS, ZERO_COLS, WRITE_O, head_grp,
        )  # fmt: skip


@gluon.jit(do_not_specialize=["num_blocks", "n_ranks"])
def _unified_attention_gluon_kernel(
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    output_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    query_start_len_ptr,
    query_stride_0,
    query_stride_1,
    output_stride_0,
    output_stride_1,
    k_descale_ptr,
    v_descale_ptr,
    q_descale_ptr,
    out_scale_ptr,
    USE_SINKS: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
    num_blocks,
    stride_k_cache_0: gl.constexpr,
    stride_k_cache_1: gl.constexpr,
    stride_k_cache_2: gl.constexpr,
    stride_k_cache_3: gl.constexpr,
    stride_v_cache_0: gl.constexpr,
    stride_v_cache_1: gl.constexpr,
    stride_v_cache_2: gl.constexpr,
    stride_v_cache_3: gl.constexpr,
    block_table_stride: tl.int32,
    num_seqs: tl.int32,
    SCALE,
    SOFTCAP,
    NUM_QUERY_HEADS: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ARCH_NAME: gl.constexpr,
    USE_LOAD_BUFFER_OP: gl.constexpr = False,
    USE_STORE_BUFFER_OP: gl.constexpr = False,
    ALL_DECODE: gl.constexpr = False,
    FP8_MIN: gl.constexpr = float8_info.min,
    FP8_MAX: gl.constexpr = float8_info.max,
    CAUSAL: gl.constexpr = True,
    REMOVE_INDIRECT_ACCESS: gl.constexpr = False,
    NUM_BUFFERS: gl.constexpr = 2,
    MFMA_DIM: gl.constexpr = 32,
    USE_SOFTCAP: gl.constexpr = False,
    SHUFFLED_KV_CACHE: gl.constexpr = False,
    KV_SHUFFLE_WIDTH: gl.constexpr = 0,
    NUM_SPLITS: gl.constexpr = 1,
    partial_m_ptr=None,
    partial_l_ptr=None,
    partial_acc_ptr=None,
    rel_bias_ptr=None,
    stride_rb_t=0,
    stride_rb_h=0,
    E_PAD: gl.constexpr = 1040,
    gate_ptr=None,
    stride_gate=0,
    tsink_ptr=None,
    stride_tsink=0,
    y_ptr=None,
    stride_y=0,
    lse_ptr=None,
    stride_lse=0,
    WRITE_O: gl.constexpr = False,
    FOLD: gl.constexpr = False,
    r_ptr=None,
    stride_r_t=0,
    stride_r_h=0,
    wt_ptr=None,
    D_REL: gl.constexpr = 16,
    REL_E: gl.constexpr = 1024,
    num_tokens=0,
    ZERO_ROWS: gl.constexpr = 32,
    ZERO_COLS: gl.constexpr = 1024,
    CONTIG_KV: gl.constexpr = False,
    ZERO_PAD: gl.constexpr = True,
    RAIL_KV: gl.constexpr = False,
    kpool_ptr=None,
    vpool_ptr=None,
    kv_indptr_ptr=None,
    kv_indices_ptr=None,
    HEADS_PER_PROG: gl.constexpr = 0,
    # Inkling2 persistent launch (PERSIST): the grid is (1, C) with C the compute units, one
    # program per unit, and program c runs the blocks at three rank-major positions whose
    # costs sum to about the same for every c (a causal layer's block cost falls linearly with
    # its position): c, C + (c + C/2) % C, 2C + rho(c), rho a permutation with the position
    # indices summing to 3C/2 - 2 or - 1. Positions from 3C on (none when the requests split
    # into exactly 3C blocks) follow round robin. No block waits on the dispatcher.
    PERSIST: gl.constexpr = False,
    n_ranks=0,
    # Inkling2 split launch (one request whose blocks are fewer than the compute units): the
    # grid is (1, C); programs c < split_ntail run block c's tail, the other K = C -
    # split_ntail programs the far heads (three each, balanced as above, when 3K ==
    # split_ntail). The cut leaves each tail tau tiles, tau + 17 (its near tiles cost about
    # twice) equal to a head program's mean load; _split_merge_kernel finishes the blocks.
    SPLIT: gl.constexpr = False,
    split_ntail=0,
    ws_ptr=None,
):
    N_AX0: gl.constexpr = NUM_KV_HEADS * (
        NUM_QUERY_HEADS // NUM_KV_HEADS // HEADS_PER_PROG
    )
    if SPLIT:
        c = gl.program_id(1)
        n_prog = gl.num_programs(1)
        # (int32 like _ua_block's: the index tensors may be int64)
        sq0 = gl.load(query_start_len_ptr).to(gl.int32)
        sqn = gl.load(query_start_len_ptr + 1).to(gl.int32) - sq0
        sctx = gl.load(seq_lens_ptr).to(gl.int32) - sqn
        snb = (sqn + BLOCK_Q - 1) // BLOCK_Q
        sP = N_AX0 * snb
        sK = n_prog - split_ntail
        # tau = (P * mean_tiles + 6 P - 11 K) / (P + K): a near tile costs ~1.66 far ones
        # (traced: 17 near tiles ~ 11 far tiles extra per tail), and each head pays ~6 tiles
        # of prologue, first-copy latency and partial store (measured: 164 -> 167 tiles per
        # tail took global p12288 from 0.799 to 0.775 of the baseline)
        tau = (
            sP * (2 * sctx + (snb + 1) * BLOCK_Q) + (12 * sP - 22 * sK) * TILE_SIZE
        ) // (2 * TILE_SIZE * (sP + sK))
        kk = c - split_ntail
        is_tail = (c < split_ntail).to(gl.int32)
        n_items = is_tail + (1 - is_tail) * ((split_ntail - kk + sK - 1) // sK)
        magic = ((3 * sK == split_ntail) & (sK % 2 == 0)).to(gl.int32)
        khalf = sK // 2
        klo = (kk < khalf).to(gl.int32)
        mp1 = sK + (kk + khalf) % sK
        mp2 = 2 * sK + klo * (sK - 2 - 2 * kk) + (1 - klo) * (2 * sK - 1 - 2 * kk)
        for it in range(n_items):
            i0 = (it == 0).to(gl.int32)
            i1 = (it == 1).to(gl.int32)
            pos_m = i0 * kk + i1 * mp1 + (1 - i0 - i1) * mp2
            pos_h = magic * pos_m + (1 - magic) * (kk + it * sK)
            pos = is_tail * c + (1 - is_tail) * pos_h
            spiece = 2 - is_tail
            _ua_block(
                query_ptr, key_cache_ptr, value_cache_ptr, sink_ptr, output_ptr,
                block_tables_ptr, seq_lens_ptr, query_start_len_ptr, query_stride_0,
                query_stride_1, output_stride_0, output_stride_1, k_descale_ptr,
                v_descale_ptr, q_descale_ptr, out_scale_ptr, USE_SINKS, SLIDING_WINDOW,
                num_blocks, stride_k_cache_0, stride_k_cache_1, stride_k_cache_2,
                stride_k_cache_3, stride_v_cache_0, stride_v_cache_1, stride_v_cache_2,
                stride_v_cache_3, block_table_stride, num_seqs, SCALE, SOFTCAP,
                NUM_QUERY_HEADS, NUM_KV_HEADS, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, BLOCK_Q,
                BLOCK_M, ARCH_NAME, USE_LOAD_BUFFER_OP, USE_STORE_BUFFER_OP, ALL_DECODE,
                FP8_MIN, FP8_MAX, CAUSAL, REMOVE_INDIRECT_ACCESS, NUM_BUFFERS, MFMA_DIM,
                USE_SOFTCAP, SHUFFLED_KV_CACHE, KV_SHUFFLE_WIDTH, NUM_SPLITS, partial_m_ptr,
                partial_l_ptr, partial_acc_ptr, rel_bias_ptr, stride_rb_t, stride_rb_h, E_PAD,
                gate_ptr, stride_gate, tsink_ptr, stride_tsink, y_ptr, stride_y, lse_ptr,
                stride_lse, WRITE_O, FOLD, r_ptr, stride_r_t, stride_r_h, wt_ptr, D_REL, REL_E,
                num_tokens, ZERO_ROWS, ZERO_COLS, CONTIG_KV, ZERO_PAD,
                RAIL_KV, kpool_ptr, vpool_ptr, kv_indptr_ptr, kv_indices_ptr, HEADS_PER_PROG,
                pos % N_AX0, pos // N_AX0, True, spiece, tau, ws_ptr, RANK_MAJOR=True,
            )  # fmt: skip
    elif PERSIST:
        c = gl.program_id(1)
        n_prog = gl.num_programs(1)
        half = n_prog // 2
        n_pos = N_AX0 * num_seqs * n_ranks
        n_extra = gl.maximum(n_pos - 3 * n_prog - c + n_prog - 1, 0) // n_prog
        lo = (c < half).to(gl.int32)
        pos1 = n_prog + (c + half) % n_prog
        pos2 = (
            2 * n_prog + lo * (n_prog - 2 - 2 * c) + (1 - lo) * (2 * n_prog - 1 - 2 * c)
        )
        for it in range(3 + n_extra):
            # attention_loop_standard returns while other waves may still read its last K/V
            # tile from the buffers that this block's first copies refill
            _barrier()
            i0 = (it == 0).to(gl.int32)
            i1 = (it == 1).to(gl.int32)
            i2 = (it == 2).to(gl.int32)
            i3 = (it >= 3).to(gl.int32)
            pos = (
                i0 * c
                + i1 * pos1
                + i2 * pos2
                + i3 * (3 * n_prog + c + (it - 3) * n_prog)
            )
            _ua_block(
                query_ptr, key_cache_ptr, value_cache_ptr, sink_ptr, output_ptr,
                block_tables_ptr, seq_lens_ptr, query_start_len_ptr, query_stride_0,
                query_stride_1, output_stride_0, output_stride_1, k_descale_ptr,
                v_descale_ptr, q_descale_ptr, out_scale_ptr, USE_SINKS, SLIDING_WINDOW,
                num_blocks, stride_k_cache_0, stride_k_cache_1, stride_k_cache_2,
                stride_k_cache_3, stride_v_cache_0, stride_v_cache_1, stride_v_cache_2,
                stride_v_cache_3, block_table_stride, num_seqs, SCALE, SOFTCAP,
                NUM_QUERY_HEADS, NUM_KV_HEADS, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, BLOCK_Q,
                BLOCK_M, ARCH_NAME, USE_LOAD_BUFFER_OP, USE_STORE_BUFFER_OP, ALL_DECODE,
                FP8_MIN, FP8_MAX, CAUSAL, REMOVE_INDIRECT_ACCESS, NUM_BUFFERS, MFMA_DIM,
                USE_SOFTCAP, SHUFFLED_KV_CACHE, KV_SHUFFLE_WIDTH, NUM_SPLITS, partial_m_ptr,
                partial_l_ptr, partial_acc_ptr, rel_bias_ptr, stride_rb_t, stride_rb_h, E_PAD,
                gate_ptr, stride_gate, tsink_ptr, stride_tsink, y_ptr, stride_y, lse_ptr,
                stride_lse, WRITE_O, FOLD, r_ptr, stride_r_t, stride_r_h, wt_ptr, D_REL, REL_E,
                num_tokens, ZERO_ROWS, ZERO_COLS, CONTIG_KV, ZERO_PAD,
                RAIL_KV, kpool_ptr, vpool_ptr, kv_indptr_ptr, kv_indices_ptr, HEADS_PER_PROG,
                pos % N_AX0, pos // N_AX0, RANK_MAJOR=True,
            )  # fmt: skip
    else:
        _ua_block(
            query_ptr, key_cache_ptr, value_cache_ptr, sink_ptr, output_ptr,
            block_tables_ptr, seq_lens_ptr, query_start_len_ptr, query_stride_0,
            query_stride_1, output_stride_0, output_stride_1, k_descale_ptr,
            v_descale_ptr, q_descale_ptr, out_scale_ptr, USE_SINKS, SLIDING_WINDOW,
            num_blocks, stride_k_cache_0, stride_k_cache_1, stride_k_cache_2,
            stride_k_cache_3, stride_v_cache_0, stride_v_cache_1, stride_v_cache_2,
            stride_v_cache_3, block_table_stride, num_seqs, SCALE, SOFTCAP,
            NUM_QUERY_HEADS, NUM_KV_HEADS, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, BLOCK_Q,
            BLOCK_M, ARCH_NAME, USE_LOAD_BUFFER_OP, USE_STORE_BUFFER_OP, ALL_DECODE,
            FP8_MIN, FP8_MAX, CAUSAL, REMOVE_INDIRECT_ACCESS, NUM_BUFFERS, MFMA_DIM,
            USE_SOFTCAP, SHUFFLED_KV_CACHE, KV_SHUFFLE_WIDTH, NUM_SPLITS, partial_m_ptr,
            partial_l_ptr, partial_acc_ptr, rel_bias_ptr, stride_rb_t, stride_rb_h, E_PAD,
            gate_ptr, stride_gate, tsink_ptr, stride_tsink, y_ptr, stride_y, lse_ptr,
            stride_lse, WRITE_O, FOLD, r_ptr, stride_r_t, stride_r_h, wt_ptr, D_REL, REL_E,
            num_tokens, ZERO_ROWS, ZERO_COLS, CONTIG_KV, ZERO_PAD,
            RAIL_KV, kpool_ptr, vpool_ptr, kv_indptr_ptr, kv_indices_ptr, HEADS_PER_PROG,
            gl.program_id(0), gl.program_id(1),
        )  # fmt: skip
