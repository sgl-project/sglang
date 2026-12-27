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
- on global layers, V rows of the last key tile past the sequence enter the PV dot as zeros
  (a recycled page's stale rows);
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
    ):
        self.HEAD_SIZE = gl.constexpr(HEAD_SIZE)
        self.BLOCK_SIZE = gl.constexpr(BLOCK_SIZE)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.NUM_QUERY_HEADS = gl.constexpr(NUM_QUERY_HEADS)
        self.NUM_KV_HEADS = gl.constexpr(NUM_KV_HEADS)
        self.SLIDING_WINDOW = gl.constexpr(SLIDING_WINDOW)
        self.NUM_QUERIES_PER_KV = gl.constexpr(NUM_QUERY_HEADS // NUM_KV_HEADS)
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
    def apply_mask_qk(self, S, j):
        seq_offset = (
            j * self.cfg.TILE_SIZE
            + gl.arange(0, self.cfg.TILE_SIZE, layout=gl.SliceLayout(0, S.type.layout))[
                None, :
            ]
        )

        seq_mask = seq_offset < (self.context_len_q_pos_qk + 1)
        if self.cfg.SLIDING_WINDOW > 0:
            seq_mask = seq_mask & (
                (self.context_len_q_pos_qk - seq_offset) < self.cfg.SLIDING_WINDOW
            )
        full_mask = seq_mask
        S = gl.where(full_mask, S, float("-inf"))
        return S

    @gluon.jit
    def softmax_part0(self, S, M):
        # more numerically stable
        # TODO: investigate why
        if self.cfg.USE_SINKS:
            return self.softmax_part0_cdna4(S, M)
        m = reduce_max_prop_nan(S, -1)
        m_ij = elementwise_max_prop_nan(M, m)
        # Guard against all-masked rows
        m_ij = gl.where(m_ij > float("-inf"), m_ij, 0.0)
        m_ij_scaled = m_ij * self.SM_scale
        q_shifted = S * self.SM_scale - m_ij_scaled[:, None]
        p = gl.exp2(q_shifted)
        m_diff_scaled = M * self.SM_scale - m_ij_scaled
        alpha = gl.exp2(m_diff_scaled)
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
        # The reduce takes no scale, so the partial max leaves here in log2 space.
        # softmax_part0_cdna4 already keeps it there; the plain path keeps the raw
        # row-max, so it needs whatever scale the softmax used.
        if not cfg.USE_SINKS:
            M = M * self.SM_scale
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
    blk_w: gl.constexpr = gl.BlockedLayout(
        [8, 1], [D_REL // 8, 64 // (D_REL // 8)], [1, NW], [0, 1]
    )
    kk = gl.arange(0, D_REL, layout=gl.SliceLayout(1, blk_w))
    d = g_base0 - j * TILE_SIZE + gl.arange(0, GU, layout=gl.SliceLayout(0, blk_w))
    w = gl.load(
        wt_ptr + d[None, :] * D_REL + kk[:, None],
        mask=((d >= 0) & (d < REL_E))[None, :],
        other=0.0,
    )
    g = gl.amd.cdna4.mfma(
        r_a,
        gl.convert_layout(
            w, gl.DotOperandLayout(operand_index=1, parent=gmfma, k_width=8)
        ),
        gl.zeros([BM, GU], gl.float32, layout=gmfma),
    )
    dest.store(g.to(dest.dtype))


@gluon.jit
def _score_tile(S, src, FOLD: gl.constexpr, g_idx, layout: gl.constexpr, b_scale, near):
    """SCALE * qk plus the key tile's bias. FOLD skips the bias on far tiles (near False):
    all their distances are >= REL_E, where the bias is 0."""
    if FOLD:
        if near:
            S = S * b_scale + src.gather(g_idx, axis=1).to(gl.float32)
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
        p, alpha, M = pgm.softmax_part0(S, M)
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
            p, alpha, M = pgm.softmax_part0(S, M)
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
    p, alpha, M = pgm.softmax_part0(S, M)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    v = kv_loader.load_v_from_shared(
        wait_count=0, target_dtype=q.dtype, buffer_id=0, skip_wait=True
    )
    acc = pgm.compute_pv(p, v, acc)
    return M, L, acc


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
    FOLD: gl.constexpr,
    r_a,
    wt_ptr,
    g_base0,
    g_idx,
    REL_E: gl.constexpr,
    j_near,
    seq_len,
):
    """Double-buffered attention loop, safe/masked tile split.

    Per iter:
        QK -> SM0 -> SM1 -> PV (K/V double-buffered across iters)
    """
    physical_block_idx = kv_loader.load_block_ids(pgm.tile_start)
    next_physical_block_idx = kv_loader.load_block_ids(pgm.tile_start + 1)

    buffer_id: gl.int32 = 0
    kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
    kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
    # Inkling2: the bias tile is copied to LDS one key tile ahead, double-buffered with K/V;
    # the wait_group(0) + barrier at the top of each iteration drains and fences it
    gl.static_assert(
        pgm.cfg.NUM_WARPS > 1, "the bias copy relies on the merged wait_group(0)"
    )
    # FOLD: key tiles before j_near (the first within REL_E - 1 of the block; on local layers'
    # windows none) carry no bias and run in their own loop, without the bias code (a per-tile
    # branch cost ~0.11 ms per 1x16K global layer, MI350X)
    far_end = gl.maximum(pgm.tile_start, gl.minimum(j_near, pgm.safe_tile_end))
    if FOLD:
        if far_end == pgm.tile_start:
            _fold_bias_to_shared(
                bias_smem.index(buffer_id),
                pgm.tile_start,
                r_a,
                wt_ptr,
                g_base0,
                pgm.cfg.TILE_SIZE,
                REL_E,
            )
    else:
        _rel_bias_to_shared(
            bias_smem.index(buffer_id),
            pgm.tile_start,
            bias_ptr,
            b_row,
            pgm.cfg.TILE_SIZE,
        )
    # ---- Safe tiles beyond the bias extent (FOLD only; no bias) ----
    for j in range(pgm.tile_start, far_end):
        if pgm.cfg.NUM_WARPS == 1:
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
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
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)

        S = pgm.compute_qk(k) * b_scale
        if pgm.cfg.SLIDING_WINDOW > 0:
            S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M)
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
        if far_end > pgm.tile_start:
            _fold_bias_to_shared(
                bias_smem.index(buffer_id),
                far_end,
                r_a,
                wt_ptr,
                g_base0,
                pgm.cfg.TILE_SIZE,
                REL_E,
            )
    # ---- Safe tiles (no mask) ----
    for j in range(far_end, pgm.safe_tile_end):
        if pgm.cfg.NUM_WARPS == 1:
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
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
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        if FOLD:
            _fold_bias_to_shared(
                bias_smem.index(1 - buffer_id),
                j + 1,
                r_a,
                wt_ptr,
                g_base0,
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
            bias_smem.index(buffer_id),
            FOLD,
            g_idx,
            pgm.cfg.qk_layout,
            b_scale,
            True,
        )
        if pgm.cfg.SLIDING_WINDOW > 0:
            S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M)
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
    if not pgm.cfg.ALL_DECODE:
        # ---- Masked tiles (causal boundary) ----
        for j in range(pgm.safe_tile_end, pgm.tile_end - 1):
            if pgm.cfg.NUM_WARPS == 1:
                next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
                k = kv_loader.load_k_from_shared(
                    wait_count=1, target_dtype=q.dtype, buffer_id=buffer_id
                )
            else:
                # same merged wait as the safe-tile loop
                gl.amd.cdna4.async_copy.wait_group(0)
                _barrier()
                next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
                k = kv_loader.load_k_from_shared(
                    wait_count=0,
                    target_dtype=q.dtype,
                    buffer_id=buffer_id,
                    skip_wait=True,
                    RELAXED=True,
                )
            kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
            kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
            if FOLD:
                _fold_bias_to_shared(
                    bias_smem.index(1 - buffer_id),
                    j + 1,
                    r_a,
                    wt_ptr,
                    g_base0,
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
                bias_smem.index(buffer_id),
                FOLD,
                g_idx,
                pgm.cfg.qk_layout,
                b_scale,
                True,
            )
            S = pgm.apply_mask_qk(S, j)
            S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
            p, alpha, M = pgm.softmax_part0(S, M)
            p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype)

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
    if pgm.cfg.NUM_WARPS > 1:
        gl.amd.cdna4.async_copy.wait_group(0)
        _barrier()
    k = kv_loader.load_k_from_shared(
        wait_count=1,
        target_dtype=q.dtype,
        buffer_id=buffer_id,
        RELAXED=pgm.cfg.NUM_WARPS > 1,
    )
    S = _score_tile(
        pgm.compute_qk(k),
        bias_smem.index(buffer_id),
        FOLD,
        g_idx,
        pgm.cfg.qk_layout,
        b_scale,
        True,
    )
    S = pgm.apply_mask_qk(S, pgm.tile_end - 1)
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    p, alpha, M = pgm.softmax_part0(S, M)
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
    # Inkling2: on global layers (the pool's pages) the last tile can reach past the sequence, into
    # rows of its last page that no token of it wrote: a recycled page's stale rows, possibly NaN
    # or Inf. The mask zeroes their P, but 0 * NaN is NaN in the PV dot, so their V enters it as
    # zeros (their K is harmless: the mask selects -inf over its scores). Earlier tiles end before
    # the sequence does, and local layers' staged pages are zero past it (inkling2_ua_hip).
    if pgm.cfg.SLIDING_WINDOW == 0:
        if pgm.tile_end * pgm.cfg.TILE_SIZE > seq_len:
            key = (pgm.tile_end - 1) * pgm.cfg.TILE_SIZE + gl.arange(
                0, pgm.cfg.TILE_SIZE, layout=gl.SliceLayout(1, pgm.cfg.v_layout)
            )
            v = gl.where((key < seq_len)[:, None], v, 0.0)
    acc = pgm.compute_pv(p, v, acc)

    return M, L, acc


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


@gluon.jit(do_not_specialize=["num_blocks"])
def _unified_attention_gluon_kernel(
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
):
    NUM_WARPS: gl.constexpr = gl.num_warps()
    if ALL_DECODE:
        q_block_global_idx = gl.num_programs(0) - 1 - gl.program_id(0)
        kv_head_idx = gl.program_id(1)
    else:
        kv_head_idx = gl.program_id(0)
        q_block_global_idx = gl.num_programs(1) - 1 - gl.program_id(1)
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
    )

    if not USE_STORE_BUFFER_OP:
        output_stride_0 = output_stride_0.to(gl.int64)
        output_stride_1 = output_stride_1.to(gl.int64)

    if not ALL_DECODE:
        seq_idx = find_seq_idx(
            query_start_len_ptr, q_block_global_idx, num_seqs, cfg.BLOCK_Q
        )

        cur_batch_in_all_start_index = gl.load(query_start_len_ptr + seq_idx).to(
            gl.int32
        )
        q_block_start_idx = cur_batch_in_all_start_index // cfg.BLOCK_Q + seq_idx
        q_block_local_idx = q_block_global_idx - q_block_start_idx

        cur_batch_in_all_stop_index = gl.load(query_start_len_ptr + seq_idx + 1).to(
            gl.int32
        )
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

        # Not needed when num programs is computed precisely
        if q_block_local_idx * cfg.BLOCK_Q >= cur_batch_query_len:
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
    query_offset_1 = (
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m % cfg.NUM_QUERIES_PER_KV
    )

    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = query_offset_1 < NUM_QUERY_HEADS
    query_mask = query_mask_0[:, None] & query_mask_1[:, None]

    q_offs = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    q = gl.amd.cdna4.buffer_load(
        ptr=query_ptr,
        offsets=q_offs,
        mask=query_mask,
        other=0.0,
        cache=cfg.Q_CACHE_MODIFIER,
    )

    seq_len = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
    context_len = seq_len - cur_batch_query_len
    block_tables_ptr_shifted = block_tables_ptr + seq_idx * block_table_stride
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
                query_offset_1_pv = (
                    kv_head_idx * cfg.NUM_QUERIES_PER_KV
                    + offs_m_pv % cfg.NUM_QUERIES_PER_KV
                )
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
        query_offset_1_pv = (
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m_pv % cfg.NUM_QUERIES_PER_KV
        )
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
    # Inkling2 bias rows: row r of token t, head h reads the sheared row (t, h), whose column c
    # is key key0(t) + c with key0 = floor8(pos) - (E_PAD - 8) (inkling2_ua_hip)
    gl.static_assert(TILE_SIZE >= 8, "the bias tile loads 8 keys per thread")
    BIAS_TPW_N: gl.constexpr = TILE_SIZE // 8 if TILE_SIZE <= 512 else 64
    bias_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // BIAS_TPW_N, BIAS_TPW_N], [NUM_WARPS, 1], [1, 0]
    )
    offs_m_qk = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, bias_layout))
    qpos_qk = q_block_local_idx * cfg.BLOCK_Q + offs_m_qk // cfg.NUM_QUERIES_PER_KV
    head_qk = kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m_qk % cfg.NUM_QUERIES_PER_KV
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
        gmfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[32, 32, 16],
            transposed=True,
            warps_per_cta=[NUM_WARPS, 1],
        )
        blk_r: gl.constexpr = gl.BlockedLayout(
            [1, 8], [64 // (D_REL // 8), D_REL // 8], [NUM_WARPS, 1], [1, 0]
        )
        mr = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blk_r))
        qpos_r = gl.minimum(
            q_block_local_idx * cfg.BLOCK_Q + mr // cfg.NUM_QUERIES_PER_KV,
            cur_batch_query_len - 1,
        )
        head_r = gl.minimum(
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + mr % cfg.NUM_QUERIES_PER_KV,
            NUM_QUERY_HEADS - 1,
        )
        dr = gl.arange(0, D_REL, layout=gl.SliceLayout(0, blk_r))
        r = gl.load(
            r_ptr
            + (
                (cur_batch_in_all_start_index + qpos_r).to(gl.int64) * stride_r_t
                + head_r * stride_r_h
            )[:, None]
            + dr[None, :]
        )
        r_a = gl.convert_layout(
            r, gl.DotOperandLayout(operand_index=0, parent=gmfma, k_width=8)
        )
        # tile 0's first G distance: P0 - (TILE_SIZE - 1), P0 the block's first query position
        g_base0 = context_len + q_block_local_idx * cfg.BLOCK_Q - (TILE_SIZE - 1)
        mg = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.qk_layout))
        cg = gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, cfg.qk_layout))
        g_idx = (mg // cfg.NUM_QUERIES_PER_KV)[:, None] + (TILE_SIZE - 1) - cg[None, :]
        g_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [2, BLOCK_M, GU],
            # swizzled: unswizzled G stores cost ~0.10 ms per 2x8K layer (MI350X)
            layout=gl.SwizzledSharedLayout(
                vec=4, per_phase=1, max_phase=8, order=[1, 0]
            ),
        )
        M, L, acc = attention_loop_standard(
            pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, g_smem,
            True, r_a, wt_ptr, g_base0, g_idx, REL_E,
            gl.maximum((context_len + q_block_local_idx * cfg.BLOCK_Q - REL_E + 1) // TILE_SIZE, 0),
            seq_len,
        )  # fmt: skip
    else:
        bias_smem = gl.allocate_shared_memory(
            rel_bias_ptr.type.element_ty,
            [2, BLOCK_M, TILE_SIZE],
            layout=gl.SwizzledSharedLayout(
                vec=8, per_phase=1, max_phase=8, order=[1, 0]
            ),
        )
        M, L, acc = attention_loop_standard(
            pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, bias_smem,
            False, 0, wt_ptr, 0, 0, REL_E, 0, seq_len,
        )  # fmt: skip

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
    # head; M is the raw row max (no-sink path), so lse = (M * SM_scale + log2 L) * ln 2
    offs_m_o = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
    offs_d_o = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
    qpos_o = q_block_local_idx * cfg.BLOCK_Q + offs_m_o // cfg.NUM_QUERIES_PER_KV
    head_o = kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m_o % cfg.NUM_QUERIES_PER_KV
    # BLOCK_M rows past BLOCK_Q * NUM_QUERIES_PER_KV repeat the next block's first token, which
    # that block also writes; storing them here too races two accumulation orders
    ok_o = (
        (qpos_o < cur_batch_query_len)
        & (head_o < NUM_QUERY_HEADS)
        & (offs_m_o // cfg.NUM_QUERIES_PER_KV < cfg.BLOCK_Q)
    )
    tok_o = (cur_batch_in_all_start_index + qpos_o).to(gl.int64)
    has_keys = L > 0.0
    L_safe = gl.where(has_keys, L, 1.0)
    out = acc / L_safe[:, None]
    lse = gl.where(
        has_keys,
        (M * pgm.SM_scale + gl.log2(L_safe)) * 0.6931471805599453,
        float("-inf"),
    )
    cols = head_o[:, None] * HEAD_SIZE + offs_d_o[None, :]
    gate = gl.load(
        gate_ptr + tok_o[:, None] * stride_gate + cols, mask=ok_o[:, None], other=0.0
    ).to(gl.float32)
    sink = gl.load(tsink_ptr + tok_o * stride_tsink + head_o, mask=ok_o, other=0.0).to(
        gl.float32
    )
    y = out * (1.0 / (gl.exp2(-gate * 1.4426950408889634) + 1.0))
    y = y * (1.0 / (gl.exp2(-(lse - sink) * 1.4426950408889634) + 1.0))[:, None]
    gl.store(
        y_ptr + tok_o[:, None] * stride_y + cols,
        y.to(y_ptr.dtype.element_ty),
        mask=ok_o[:, None],
    )
    if WRITE_O:
        o_offs = (
            tok_o[:, None] * output_stride_0
            + head_o[:, None] * output_stride_1
            + offs_d_o[None, :]
        )
        gl.store(
            output_ptr + o_offs, out.to(output_ptr.dtype.element_ty), mask=ok_o[:, None]
        )
        gl.store(lse_ptr + tok_o * stride_lse + head_o, lse, mask=ok_o)
