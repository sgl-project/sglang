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
# Inkling2 (rel_bias path, FOLD off): the next bias tile's copy is issued right after the top barrier, before
# the K reads, so its offset permutes (ds_bpermute) no longer sit between the K reads and the QK MFMAs
RB_EARLY = gl.constexpr(True)
# Inkling2 split-KV (global layers, a single short extend): the fewest key tiles a split takes
SPLIT_MIN_TILES = gl.constexpr(1)
# (local layers: a window of at most 17 tiles a query block)
SPLIT_MIN_TILES_LOCAL = gl.constexpr(1)
# Inkling2 FOLD_REG: the FOLD bias of a key tile computed straight into registers by a batched MFMA per
# warp (one d_rel step per token of the warp's rows), instead of G stored to LDS and gathered back
FOLD_REG = gl.constexpr(True)
# ... on global (full-attention) layers too
FOLD_REG_GLOBAL = gl.constexpr(True)
# ... also on longest-first batch launches where the launcher sets REG_G_LPT (request-slot graphs of
# over a round of programs, eager batches)
FOLD_REG_LPT = gl.constexpr(True)
# ... with the masked (global) B loads on the interior one-offset path too (no mask on interior tiles)
FOLD_INTERIOR_MASKED = gl.constexpr(True)
# ... its first B operands ahead of the first K/V copies when the program has no far loop
FRL_EARLY = gl.constexpr(True)
# ... its B loads in thirds (top third masked, the two after the QK / softmax on the interior path)
REG_G_THIRDS = gl.constexpr(False)
# ... with its B operands staged per warp in LDS (one async copy of the warp's proj^T rows per tile,
# two tiles ahead) instead of 12 global loads per lane per tile (windowed layers). Off: Triton 3.7 refuses
# the slots' shared-memory subslices at row offsets 5 - s (not a multiple of the slice length)
FOLD_STAGE = gl.constexpr(False)
# FOLD_REG without staging: the B operands loaded two tiles ahead, issued after the PV
FOLD_W2 = gl.constexpr(True)
# ... with tile j + 1's bias MFMAs right after the K/V copies (under the K reads) and tile j + 2's B
# operands issued after the QK (landed long before the next top wait)
FOLD_W2E = gl.constexpr(True)
# FOLD_REG: tile j + 1's B operands loaded right after the top barrier (ahead of the K/V copies) and its
# bias MFMAs placed right after tile j's QK, under the softmax, instead of after the PV
FOLD_EARLY = gl.constexpr(True)
# FOLD_REG, windowed layers: tiles whose distances all lie in the bias extent load the B operands from one
# address per lane (no per-slot clamp)
FOLD_INTERIOR = gl.constexpr(False)
# FOLD_REG, windowed layers: the clamped B-operand loads as buffer loads (32-bit offsets)
FOLD_BUF_CLAMPED = gl.constexpr(True)
# FOLD_W2E: tile j + 2's B operands in two halves, after the QK and after the softmax's first part
FOLD_SPLIT = gl.constexpr(True)
# ... in thirds: right after the top wait, after the QK, after the softmax's first part
FOLD_SPLIT3 = gl.constexpr(True)
# FOLD_REG: the six slot-masked copies of r built once before the key loops (no selects per tile)
FOLD_PREMASK = gl.constexpr(False)
# FOLD_REG, windowed layers: a tile whose distances all lie in the bias extent loads its B operands as
# buffer loads from one offset per lane, the slots at immediate offsets (no per-slot add/clamp/shift)
FOLD_INTERIOR_BUF = gl.constexpr(True)
# ... also for the thirds of the direct-window variant (measured slower there: +1.5-2.8%; halves of the
# staged variant -2.3..-4.6%)
FOLD_INTERIOR_THIRDS = gl.constexpr(False)
# the staged local variant on thirds too (with every third's interior path): measured slower (the staged
# cases lose the halves' interior gain)
STAGED_THIRDS = gl.constexpr(False)
# ... for the thirds issued after the QK and after the softmax only (the top third stays clamped: no
# branch between the top barrier and the K reads)
FOLD_INTERIOR_LATE = gl.constexpr(True)
# the G tile's swizzle (global layers' LDS bias path): 32 phases put a wave's 32 rows of a G store on
# distinct 8-byte slots (8 phases left 4 rows per bank pair), and spread the gather's reads too
G_PHASES = gl.constexpr(32)
# one G buffer on global layers too (loop-invariant gather addresses, -64 KB... -32 KB LDS)
G_SINGLE = gl.constexpr(True)
# Inkling2 epilogue: the gate tile (bf16, coalesced) loaded in the prologue, held across the key loop.
# Off: +60 VGPRs across the loop, measured 1-7% slower on unsplit layers (global long cases most)
GATE_EARLY = gl.constexpr(False)
# Inkling2 epilogue: the gate tile async-copied to shared memory before the key loop, read back at the end.
# Off: does not compile with this Triton (make_llir fails on the copy / read-back pair)
GATE_LDS = gl.constexpr(False)
# Inkling2 epilogue: the gate tile loaded in the peeled last key tile (after its copies' wait), held
# only across that tile, so the epilogue does not wait for its round trip (unsplit programs)
GATE_LAST = gl.constexpr(True)
# ... also on single-request (program-order) launches of windowed layers (measured on this stack:
# local single requests 0.5-0.8% faster; global ones -0.3% without a prefix, +0.1% over one)
GATE_LAST_SINGLE = gl.constexpr(True)
# Inkling2 direct window loader: the first two key tiles' rail lookups issued together (one round
# trip), not each just before its own tile's offsets
RAIL_PAIR = gl.constexpr(True)
# ... on split launches of at least this many splits only (the <= 128-token extends)
RAIL_PAIR_MIN_SPLITS = gl.constexpr(16)
# Inkling2 split-KV: the partial acc stored in whole rows (converted from the accumulator layout)
PARTIAL_COALESCED = gl.constexpr(True)
# Inkling2 launch, longest-first order: a batch with one request that has blocks skips the rank search
LPT_SINGLE_FAST = gl.constexpr(True)
# Inkling2 launch: the request lookups of batches of at least LOOKUP_LANES_MIN request slots (prefill
# graphs' 16 / 32) hold the per-request values a request per lane (vector loads, VALU, cross-lane
# sums), not every request in every thread (scalar loads and per-request SALU, SGPR spills at 32)
LOOKUP_LANES = gl.constexpr(True)
LOOKUP_LANES_MIN = gl.constexpr(16)
# Inkling2 LONG_SPLIT (one global request of 1-2 rounds of work-groups): the CU count the split
# point is chosen for (MI355X: 256 CUs, one work-group each)
LONG_SPLIT_CUS = gl.constexpr(256)
# ... the split point, in hundredths of a CU's share of the request's key tiles
LONG_SPLIT_B100 = gl.constexpr(47)
# Inkling2 XS (tail split): a tail block (rank past 3 rounds) is cut into pieces only with at least
# this many key tiles (measured: a 16384-token request after a 16k+ prefix; never its own first blocks)
XS_MIN_TILES = gl.constexpr(32)
# Inkling2 launch: the request's seq_len and rail (kv_indptr) loaded with its query start / stop,
# before the padded-row stores (scalar loads in one round trip, not vector loads after a store)
SEQ_LOADS_EARLY = gl.constexpr(True)
# Inkling2 (kv-source) PAGED_TILE copies (a > 2 GB pool) as buffer loads from a resource rebased per
# tile on its page (the block id read into an SGPR), with the tile's 32-bit lane offsets
PAGE_BUF = gl.constexpr(True)
# ... the id moved to an SGPR by an explicit v_readfirstlane (off: the compiler's own)
PAGE_BUF_ASM = gl.constexpr(True)
# ... and on a paged global launch without splits, the id of the page of key tiles 0 and 1
BLK0_EARLY = gl.constexpr(True)
# ... only on launches of fewer request slots than this (the 16/32-slot graph batches go without)
BLK0_MAX_BS = gl.constexpr(2)
# Inkling2 (far-loop-memory): the far loop's next-tile V copy issued before its K copy (PAGE_NOP
# launches only)
FAR_V_FIRST = gl.constexpr(False)
# Inkling2 far loop, global layers on the LDS bias (LDS-G: batched, _exact, split launches): the first
# biased tile's w loaded after the far loop (as the in-register-bias launches do), not held in
# registers across it; with no far loop it is still loaded ahead of the first K/V copies
FAR_W_LATE = gl.constexpr(True)
# Inkling2 far loop (global layers): tile j's row sum and L update issued in iteration j + 1 beside
# its QK MFMAs (the MFMA-bound half), out of the VALU-bound softmax; same sum tree, same fma
FAR_LSUM_LAG = gl.constexpr(True)
# ... and in the global layers' safe (biased, unmasked) loop
SAFE_LSUM_LAG = gl.constexpr(True)
# Inkling2 far loop (global layers, split-KV launches only): software-pipelined by one tile
# (_far_loop_pipe): tile j - 1's acc scaling and hi/lo PV beside tile j's QK, V copies one tile
# behind K's (measured slower on unsplit launches on this build: +3..9% far cases)
FAR_PIPE = gl.constexpr(True)
# Inkling2 launch, unsplit program-order grids the launcher marks ROUND_REV: the longest-first
# order with each ROUND_CHUNK run of ranks reversed in the odd rounds of ROUND_CUS programs
# (MI355X: 256 CUs, one work-group each)
ROUND_ORDER = gl.constexpr(True)
ROUND_CUS = gl.constexpr(256)
ROUND_CHUNK = gl.constexpr(64)
# ... with round 1's chunks permuted so each CU's three blocks sum to about the same (3-round grids)
ROUND_TRIPLE = gl.constexpr(True)
# Inkling2 launch, program-order batches (split launches): the request search a lane per request
# with no division (start + i * BLOCK_Q < (target + 1) * BLOCK_Q), not ~12 scalar instructions per
# request in every program (a 32-slot graph's 1000 split programs are mostly empty slots)
SEQ_PAR_LANES = gl.constexpr(True)
# ... and the request's query start / stop, seq_len, rail and the batch's q_end read from lane
# vectors loaded with the search's (one round trip, no dependent scalar loads after it)
SEQ_PAR_EXT = gl.constexpr(True)
# Inkling2 safe (biased) loop, windowed layers: the QK without the zero accumulator's issue fence
# (which costs 32 v_mov 0 per tile); the QK takes the inline 0, the compiler interleaves the K reads
QK_NOFENCE_LOCAL = gl.constexpr(True)


# Inkling2 SPLIT_FIT (global split launches of 513-2048 rows): the XCDs (consecutive work-group ids
# go to them in turn) and the CUs of one (one work-group each), a piece's fixed cost in tenths of a
# sixteenth of a block's key walk, and the fewest key tiles a piece of 16 takes
SPLIT_FIT_XCDS = gl.constexpr(8)
SPLIT_FIT_XCD_CUS = gl.constexpr(32)
SPLIT_FIT_F = gl.constexpr(1)
SPLIT_FIT_MIN_TILES = gl.constexpr(16)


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
    # Inkling2 split-KV: P enters the PV dot as bf16 hi + lo (two MFMAs), so the split's o is
    # no farther from float64 than the unsplit kernel's
    PV_HILO: gl.constexpr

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
        PV_HILO=False,
    ):
        self.PV_HILO = gl.constexpr(PV_HILO)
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

        # Inkling2: q cached in L1 (default), not streamed: a q row's 128-byte line is read by
        # 4 of the MFMA-layout loads, which then hit L1 instead of each going to L2
        self.Q_CACHE_MODIFIER = gl.constexpr("")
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
    # PAGE_BUF: an s_nop ahead of the block id's readfirstlane asm (launches whose id passes
    # through a VALU copy right before it, the in-register-bias global variant)
    PAGE_NOP: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, cfg, REMOVE_INDIRECT_ACCESS, PAGE_NOP=False):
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
        self.PAGE_NOP = gl.constexpr(PAGE_NOP)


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
        PAGE_NOP: gl.constexpr = False,
    ):
        kv_cfg = AsyncKVLoaderConfig(cfg, REMOVE_INDIRECT_ACCESS, PAGE_NOP)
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
        elif PAGE_BUF and self.cfg.BLOCK_SIZE > self.cfg.TILE_SIZE:
            # the tile's base as the (uniform) resource, its lanes' offsets 32-bit
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr + self._page_base(k_offset, self.cfg.stride_k_cache_0),
                self.k_base_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        elif self.cfg.BLOCK_SIZE > self.cfg.TILE_SIZE:
            # Inkling2 sub-page tile of a > 2 GB pool: the 64-bit page offset rebases the
            # (uniform) pointer, the tile's own offsets stay 32-bit
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.k_shared.index(buffer_id),
                (self.key_cache_ptr + k_offset) + self.k_base_offset,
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
        elif PAGE_BUF and self.cfg.BLOCK_SIZE > self.cfg.TILE_SIZE:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr + self._page_base(v_offset, self.cfg.stride_v_cache_0),
                self.v_base_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        elif self.cfg.BLOCK_SIZE > self.cfg.TILE_SIZE:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.v_shared.index(buffer_id),
                (self.value_cache_ptr + v_offset) + self.v_base_offset,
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
    def _page_base(self, off, stride0):
        # PAGE_BUF: (raw block id, the tile's offset in its page) -> the tile's 64-bit element
        # offset, the id read into an SGPR (v_readfirstlane: it is uniform over the program)
        if PAGE_BUF_ASM:
            # s_nop first: the hazard recognizer does not look into inline asm, and a VALU
            # write of the id's VGPR right before (an AGPR -> VGPR copy under register pressure;
            # 0 wait states in the AMD Triton 3.7.0 build's 32-slot persistent o/lse variant, an
            # illegal address there) is otherwise read stale
            blk = gl.inline_asm_elementwise(
                "s_nop 4\n\tv_readfirstlane_b32 $0, $1", "=s,v", [off[0]], dtype=gl.int32,
                is_pure=True, pack=1,
            )  # fmt: skip
        else:
            # a load from a uniform address: the compiler keeps the id uniform (an SGPR)
            blk = off[0]
        return blk.to(gl.int64) * stride0 + off[1]

    @gluon.jit
    def copy_page_tile0(self, blk, buffer_id):
        # BLK0_EARLY (PAGE_BUF page tiles): key tile 0's K and V copies, the first tile of page
        # blk (an id already uniform: no readfirstlane), as load_k/v_to_shared's buffer path
        gl.static_assert(PAGE_BUF and self.cfg.BLOCK_SIZE > self.cfg.TILE_SIZE)
        gl.static_assert(not self.cfg.USE_LOAD_BUFFER_OP)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            self.k_shared.index(buffer_id),
            self.key_cache_ptr + blk.to(gl.int64) * self.cfg.stride_k_cache_0,
            self.k_base_offset,
            cache_modifier=self.cfg.KV_CACHE_MODIFIER,
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            self.v_shared.index(buffer_id),
            self.value_cache_ptr + blk.to(gl.int64) * self.cfg.stride_v_cache_0,
            self.v_base_offset,
            cache_modifier=self.cfg.KV_CACHE_MODIFIER,
        )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def block_ids_of(self, blk, i: gl.constexpr):
        # load_block_ids(i)'s value for a tile i < PER of the page whose id blk is already loaded
        PER: gl.constexpr = self.cfg.BLOCK_SIZE // self.cfg.TILE_SIZE
        if PAGE_BUF and PER > 1 and not self.cfg.USE_LOAD_BUFFER_OP:
            # a tensor, as load_block_ids' (a loop-carried value, not a constant)
            res = (blk, blk * 0 + (i % PER) * (self.cfg.TILE_SIZE * self.cfg.stride_k_cache_1))
        else:
            if self.cfg.USE_LOAD_BUFFER_OP:
                off = blk * self.cfg.stride_k_cache_0
            else:
                off = blk.to(gl.int64) * self.cfg.stride_k_cache_0
            if PER > 1:
                off = off + (i % PER) * (self.cfg.TILE_SIZE * self.cfg.stride_k_cache_1)
            res = off
        return res

    @gluon.jit
    def load_block_ids(self, i):
        # Inkling2: a page of PER key tiles (global layers' 128-token pages, 64-key tiles): tile i
        # is the (i % PER)-th run of page i // PER, one uniform block id per tile
        PER: gl.constexpr = self.cfg.BLOCK_SIZE // self.cfg.TILE_SIZE
        if self.kv_cfg.REMOVE_INDIRECT_ACCESS:
            blk = i
        elif PER > 1:
            # clamp so the loop's j+2 prefetch never reads past the block table
            blk = gl.load(
                self.block_tables_ptr_shifted
                + gl.minimum(i // PER, self.block_table_stride - 1)
            )
        else:
            # clamp to the last column so the loop's j+2 prefetch
            # never reads past the (padded) block table
            if self.cfg.ALL_DECODE:
                i = gl.minimum(i, self.block_table_stride - 1)
            blk = gl.load(self.block_tables_ptr_shifted + i)
        if PAGE_BUF and PER > 1 and not self.cfg.USE_LOAD_BUFFER_OP:
            # PAGE_BUF: the raw id (a VGPR until its copy) and the tile's place in its page;
            # _page_base moves the id to an SGPR at the copy, a tile after this load
            res = (blk, (i % PER) * (self.cfg.TILE_SIZE * self.cfg.stride_k_cache_1))
        else:
            # For >2 GB caches (not USE_LOAD_BUFFER_OP) this is the one term that can exceed int32
            if self.cfg.USE_LOAD_BUFFER_OP:
                off = blk * self.cfg.stride_k_cache_0
            else:
                off = blk.to(gl.int64) * self.cfg.stride_k_cache_0
            if PER > 1:
                off = off + (i % PER) * (self.cfg.TILE_SIZE * self.cfg.stride_k_cache_1)
            res = off
        return res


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
        PAGE_NOP: gl.constexpr = False,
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
        if (
            not self.cfg.SHUFFLED_KV_CACHE
            and self.cfg.BLOCK_SIZE % self.cfg.TILE_SIZE == 0
        ):
            # Inkling2: a key tile lies in one page (global layers: 64-key tiles of 128-token
            # pages), so its page id is one scalar load, not one load per row; same offsets
            TILES_PER_BLOCK: gl.constexpr = self.cfg.BLOCK_SIZE // self.cfg.TILE_SIZE
            blk = gl.load(
                self.block_tables_ptr_shifted
                + gl.minimum(i // TILES_PER_BLOCK, self.block_table_stride - 1)
            )
            within = (i % TILES_PER_BLOCK) * self.cfg.TILE_SIZE
            if self.cfg.USE_LOAD_BUFFER_OP:
                base_k = blk * self.cfg.stride_k_cache_0
                base_v = blk * self.cfg.stride_v_cache_0
            else:
                base_k = blk.to(gl.int64) * self.cfg.stride_k_cache_0
                base_v = blk.to(gl.int64) * self.cfg.stride_v_cache_0
            return (
                self.k_head_d_offset
                + (within + self.offs_n_k) * self.cfg.stride_k_cache_1
                + base_k,
                self.v_head_d_offset
                + (within + self.offs_n_v) * self.cfg.stride_v_cache_1
                + base_v,
            )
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
class AsyncWindowKVLoader:
    """Inkling2 launch: the local layers' keys read where they live, no staging copy. Key s of a
    request's staged order (inkling2_ua_hip._stage_window_kv: 0-7 pad rows, the window rail, the
    extend) is pool row rail[s] for rail_lo <= s < rail_hi, the extend's row ext_base + s *
    stride_ext for rail_hi <= s < seq_end (offsets from the pool's base), and otherwise the
    extend's first row: a key the window or causal mask drops (P = 0), whose finite values stand
    in for the staged zeros. Gathered per row as AsyncGatherKVLoader does pages."""

    cfg: AttentionConfig
    kv_cfg: AsyncKVLoaderConfig
    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    rail_ptr: gl.tensor
    k_shared: gl.shared_memory_descriptor
    v_shared: gl.shared_memory_descriptor
    k_head_d_offset: gl.tensor
    v_head_d_offset: gl.tensor
    offs_n_k: gl.tensor
    offs_n_v: gl.tensor
    rail_lo: gl.tensor
    rail_hi: gl.tensor
    seq_end: gl.tensor
    k_ext_base: gl.tensor
    v_ext_base: gl.tensor
    stride_k_ext: gl.tensor
    stride_v_ext: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        kv_cfg,
        key_cache_ptr,
        value_cache_ptr,
        rail_ptr,
        k_shared,
        v_shared,
        k_head_d_offset,
        v_head_d_offset,
        offs_n_k,
        offs_n_v,
        rail_lo,
        rail_hi,
        seq_end,
        k_ext_base,
        v_ext_base,
        stride_k_ext,
        stride_v_ext,
    ):
        self.cfg = cfg
        self.kv_cfg = kv_cfg
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.rail_ptr = rail_ptr
        self.k_shared = k_shared
        self.v_shared = v_shared
        self.k_head_d_offset = k_head_d_offset
        self.v_head_d_offset = v_head_d_offset
        self.offs_n_k = offs_n_k
        self.offs_n_v = offs_n_v
        self.rail_lo = rail_lo
        self.rail_hi = rail_hi
        self.seq_end = seq_end
        self.k_ext_base = k_ext_base
        self.v_ext_base = v_ext_base
        self.stride_k_ext = stride_k_ext
        self.stride_v_ext = stride_v_ext

    @gluon.jit
    def initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        rail_ptr,
        kv_head_idx,
        rail_lo,
        rail_hi,
        seq_end,
        k_ext_base,
        v_ext_base,
        stride_k_ext,
        stride_v_ext,
    ):
        gl.static_assert(not cfg.SHUFFLED_KV_CACHE and not cfg.USE_LOAD_BUFFER_OP)
        kv_cfg = AsyncKVLoaderConfig(cfg, False)
        k_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.HEAD_SIZE, cfg.TILE_SIZE]
        v_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.TILE_SIZE, cfg.HEAD_SIZE]
        k_shared = gl.allocate_shared_memory(
            key_cache_ptr.type.element_ty, k_shape, layout=kv_cfg.shared_k_layout
        )
        v_shared = gl.allocate_shared_memory(
            value_cache_ptr.type.element_ty, v_shape, layout=kv_cfg.shared_v_layout
        )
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
        return AsyncWindowKVLoader(
            cfg,
            kv_cfg,
            key_cache_ptr,
            value_cache_ptr,
            rail_ptr,
            k_shared,
            v_shared,
            k_head_d_offset,
            v_head_d_offset,
            offs_n_k,
            offs_n_v,
            rail_lo,
            rail_hi,
            seq_end,
            k_ext_base,
            v_ext_base,
            stride_k_ext,
            stride_v_ext,
        )

    @gluon.jit
    def load_k_to_shared(self, k_offset, buffer_id=0):
        gl.amd.cdna4.async_copy.global_load_to_shared(
            self.k_shared.index(buffer_id),
            self.key_cache_ptr + k_offset[0],
            cache_modifier=self.cfg.KV_CACHE_MODIFIER,
        )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_v_to_shared(self, v_offset, buffer_id=0):
        gl.amd.cdna4.async_copy.global_load_to_shared(
            self.v_shared.index(buffer_id),
            self.value_cache_ptr + v_offset[1],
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
                self.k_shared.index(buffer_id), self.cfg.k_layout
            )
        else:
            raw = self.k_shared.index(buffer_id).load(layout=self.cfg.k_layout)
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
                self.v_shared.index(buffer_id), self.cfg.v_layout
            )
        else:
            raw = self.v_shared.index(buffer_id).load(layout=self.cfg.v_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def _slots(self, s):
        # a buffer load: a masked row reads 0 without a branch around the load
        in_rail = (s >= self.rail_lo) & (s < self.rail_hi)
        return gl.amd.cdna4.buffer_load(
            ptr=self.rail_ptr, offsets=s, mask=in_rail, other=0
        )

    @gluon.jit
    def _rows(self, s, slot, ext_base, stride_ext, stride_pool):
        # ext_base and stride_ext count 16-byte units (KV_VEC elements): the copy's rows stay
        # provably 16-byte aligned
        KV_VEC: gl.constexpr = 8
        in_rail = (s >= self.rail_lo) & (s < self.rail_hi)
        slot = slot.to(gl.int64)
        in_ext = (s >= self.rail_hi) & (s < self.seq_end)
        ext = ext_base + gl.where(in_ext, s, self.rail_hi).to(gl.int64) * stride_ext
        return gl.where(in_rail, slot * (stride_pool // KV_VEC), ext) * KV_VEC

    @gluon.jit
    def load_block_ids_pair(self, i):
        # Inkling2 (prologue): tiles i and i + 1's rail lookups all issued before either tile's
        # offsets wait for them (the fence keeps the four loads ahead of tile i's branches), so
        # the two lookups share one round trip
        s_k = i * self.cfg.TILE_SIZE + self.offs_n_k
        s_v = i * self.cfg.TILE_SIZE + self.offs_n_v
        s_k1 = s_k + self.cfg.TILE_SIZE
        s_v1 = s_v + self.cfg.TILE_SIZE
        slot_k = self._slots(s_k)
        slot_v = self._slots(s_v)
        slot_k1 = self._slots(s_k1)
        slot_v1 = self._slots(s_v1)
        s_k = _issue_fence(s_k)
        return (
            self._offsets_from_slots(i, s_k, s_v, slot_k, slot_v),
            self._offsets_from_slots(i + 1, s_k1, s_v1, slot_k1, slot_v1),
        )

    @gluon.jit
    def _offsets_from_slots(self, i, s_k, s_v, slot_k, slot_v):
        t0 = i * self.cfg.TILE_SIZE
        if (t0 >= self.rail_hi) & (t0 + self.cfg.TILE_SIZE <= self.seq_end):
            k_off = self.k_head_d_offset + (self.k_ext_base + s_k.to(gl.int64) * self.stride_k_ext) * 8
            v_off = self.v_head_d_offset + (self.v_ext_base + s_v.to(gl.int64) * self.stride_v_ext) * 8
        elif (t0 >= self.rail_lo) & (t0 + self.cfg.TILE_SIZE <= self.rail_hi):
            k_off = self.k_head_d_offset + slot_k.to(gl.int64) * self.cfg.stride_k_cache_0
            v_off = self.v_head_d_offset + slot_v.to(gl.int64) * self.cfg.stride_v_cache_0
        else:
            k_off = self.k_head_d_offset + self._rows(s_k, slot_k, self.k_ext_base, self.stride_k_ext, self.cfg.stride_k_cache_0)
            v_off = self.v_head_d_offset + self._rows(s_v, slot_v, self.v_ext_base, self.stride_v_ext, self.cfg.stride_v_cache_0)
        return (k_off, v_off)  # fmt: skip

    @gluon.jit
    def load_block_ids(self, i):
        # The loop calls this two tiles ahead of the copy that uses it
        s_k = i * self.cfg.TILE_SIZE + self.offs_n_k
        s_v = i * self.cfg.TILE_SIZE + self.offs_n_v
        # the rail lookups issue unconditionally (all rows masked on an extend tile)
        slot_k = self._slots(s_k)
        slot_v = self._slots(s_v)
        t0 = i * self.cfg.TILE_SIZE
        if (t0 >= self.rail_hi) & (t0 + self.cfg.TILE_SIZE <= self.seq_end):
            # a tile of the extend alone (most tiles): the same rows, without the selects
            k_off = self.k_head_d_offset + (self.k_ext_base + s_k.to(gl.int64) * self.stride_k_ext) * 8
            v_off = self.v_head_d_offset + (self.v_ext_base + s_v.to(gl.int64) * self.stride_v_ext) * 8
        elif (t0 >= self.rail_lo) & (t0 + self.cfg.TILE_SIZE <= self.rail_hi):
            # a tile of the rail alone: pool rows only
            k_off = self.k_head_d_offset + slot_k.to(gl.int64) * self.cfg.stride_k_cache_0
            v_off = self.v_head_d_offset + slot_v.to(gl.int64) * self.cfg.stride_v_cache_0
        else:
            k_off = self.k_head_d_offset + self._rows(s_k, slot_k, self.k_ext_base, self.stride_k_ext, self.cfg.stride_k_cache_0)
            v_off = self.v_head_d_offset + self._rows(s_v, slot_v, self.v_ext_base, self.stride_v_ext, self.cfg.stride_v_cache_0)
        return (k_off, v_off)  # fmt: skip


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
        LONG_SPLIT: gl.constexpr = False,
        ls_b=0,
        XS: gl.constexpr = 1,
        xs_lo=0,
        xs_hi=0,
        SPLIT_FIT: gl.constexpr = False,
        rq0=0,
        rh0=0,
    ):
        num_tiles = (max_seq_prefix_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
        tile_start = 0
        tile_end = num_tiles
        if cfg.CAUSAL:
            if cfg.SLIDING_WINDOW > 0:
                qpos_lo = rq0
                qpos_hi = gl.minimum(
                    qpos_lo + (cfg.BLOCK_M - 1 + rh0) // cfg.NUM_QUERIES_PER_KV,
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

            min_causal_pos = context_len + rq0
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
                tiles_per_split = gl.maximum(
                    (seq_tiles - tile_lo + NUM_SPLITS - 1) // NUM_SPLITS, SPLIT_MIN_TILES_LOCAL
                )
                split_start = tile_lo + split_idx * tiles_per_split
            else:
                # Inkling2: at least SPLIT_MIN_TILES key tiles a split, so a short sequence
                # stays whole in split 0 (the others empty)
                seq_tiles = (seq_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
                if SPLIT_FIT:
                    # Inkling2 SPLIT_FIT (split-major grid of 16 splits a block: work-group id
                    # s + 16 b, so split s runs on XCD s % 8): the keys in 8 ranges, one an XCD
                    # (its CUs stream one range, shared in its L2), each range in fit_k pieces;
                    # fit_k 2 when the request's blocks fill fewer rounds of an XCD's CUs per
                    # piece that way (from its own extent: the same alone and slot-padded);
                    # splits past 8 fit_k start past the last tile (empty)
                    fit_nb = (cur_batch_query_len + cfg.BLOCK_Q - 1) // cfg.BLOCK_Q
                    fit_r1 = (fit_nb + SPLIT_FIT_XCD_CUS - 1) // SPLIT_FIT_XCD_CUS
                    fit_r2 = (2 * fit_nb + SPLIT_FIT_XCD_CUS - 1) // SPLIT_FIT_XCD_CUS
                    fit_k = gl.where(
                        (fit_r2 * (10 + SPLIT_FIT_F) < fit_r1 * (20 + SPLIT_FIT_F))
                        & (seq_tiles >= 2 * SPLIT_FIT_XCDS * SPLIT_FIT_MIN_TILES),
                        2,
                        1,
                    )
                    fit_p = SPLIT_FIT_XCDS * fit_k
                    tiles_per_split = gl.maximum(
                        (seq_tiles + fit_p - 1) // fit_p, SPLIT_MIN_TILES
                    )
                    fit_r = (split_idx % SPLIT_FIT_XCDS) * fit_k + split_idx // SPLIT_FIT_XCDS
                    split_start = gl.where(split_idx < fit_p, fit_r, fit_p) * tiles_per_split
                else:
                    tiles_per_split = gl.maximum(
                        (seq_tiles + NUM_SPLITS - 1) // NUM_SPLITS, SPLIT_MIN_TILES
                    )
                    split_start = split_idx * tiles_per_split
            tile_end = gl.minimum(split_start + tiles_per_split, tile_end)
            tile_start = gl.maximum(split_start, tile_start)
        elif LONG_SPLIT:
            # Inkling2 LONG_SPLIT: split 0 the key tiles before ls_b, split 1 those from ls_b
            # (ls_b past every tile when the launch does not split)
            tile_end = gl.minimum(tile_end, gl.where(split_idx == 0, ls_b, tile_end))
            tile_start = gl.maximum(tile_start, gl.where(split_idx == 0, tile_start, ls_b))
        elif XS > 1:
            # Inkling2 XS: this piece's key tiles [xs_lo, xs_hi) (0, 2**30 on a whole block)
            tile_end = gl.minimum(tile_end, xs_hi)
            tile_start = gl.maximum(tile_start, xs_lo)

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

        if self.cfg.SLIDING_WINDOW > 0:
            # 0 <= pos - key < SLIDING_WINDOW (causal and window) as one unsigned compare
            seq_mask = (self.context_len_q_pos_qk - seq_offset).to(
                gl.uint32, bitcast=True
            ) < self.cfg.SLIDING_WINDOW
        else:
            seq_mask = seq_offset < (self.context_len_q_pos_qk + 1)
        full_mask = seq_mask
        S = gl.where(full_mask, S, float("-inf"))
        return S

    @gluon.jit
    def softmax_part0(self, S, M, GUARD: gl.constexpr = True, LAST: gl.constexpr = False):
        # more numerically stable
        # TODO: investigate why
        if self.cfg.USE_SINKS:
            return self.softmax_part0_cdna4(S, M)
        m = reduce_max_prop_nan(S, -1)
        m_ij = elementwise_max_prop_nan(M, m)
        # Guard against all-masked rows (Inkling2: GUARD False on unmasked tiles of finite
        # scores, where the row max is finite and the guard the identity)
        if GUARD:
            m_ij = gl.where(m_ij > float("-inf"), m_ij, 0.0)
        # fma(x, s, +0) = fl(x s), a product no FMA contraction can absorb (Triton contracts)
        m_ij_scaled = gl.fma(m_ij, self.SM_scale, 0.0)
        q_shifted = S * self.SM_scale - m_ij_scaled[:, None]
        p = gl.exp2(q_shifted)
        if LAST:
            # the peeled last tile: fma(M, s, -fl(m s)), as the PR compiles it on both stacks
            m_diff_scaled = gl.fma(M, self.SM_scale, -m_ij_scaled)
        else:
            # key loops: fl(M s) - fl(m s), exactly 0 while the row max holds; fused, L drifts
            m_diff_scaled = gl.fma(M, self.SM_scale, 0.0) - m_ij_scaled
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
    def softmax_part1(self, p, L, acc, alpha, target_dtype=gl.bfloat16, HILO: gl.constexpr = False):
        acc = acc * alpha[:, None]
        l_ij = gl.sum(p, 1)
        if self.cfg.PV_HILO or HILO:
            # compute_pv rounds it, as hi + lo
            pass
        elif target_dtype != gl.bfloat16:
            p = p.to(target_dtype)
        else:
            # Inkling2: round to nearest; truncation costs ~3e-3 relative error in o
            p = p.to(target_dtype)
        L = L * alpha + l_ij
        return p, L, acc

    @gluon.jit
    def compute_pv(self, p, v, acc, HILO: gl.constexpr = False, hl=None):
        if HILO and hl is not None:
            # XS pieces (hl != 0): P as bf16 hi + lo; a whole block (hl == 0): hi alone, the plain
            # path's bits (the same round to nearest)
            p_hi = p.to(v.dtype)
            acc = gl.amd.cdna4.mfma(gl.convert_layout(p_hi, self.cfg.p_layout, assert_trivial=False), v, acc)
            if hl != 0:
                p_lo = (p - p_hi.to(gl.float32)).to(v.dtype)
                acc = gl.amd.cdna4.mfma(gl.convert_layout(p_lo, self.cfg.p_layout, assert_trivial=False), v, acc)
            return acc
        if self.cfg.PV_HILO or HILO:
            # split-KV: fp32 P as bf16 hi + lo, two MFMAs (P to ~2^-17 instead of 2^-9)
            p_hi = p.to(v.dtype)
            p_lo = (p - p_hi.to(gl.float32)).to(v.dtype)
            p_hi = gl.convert_layout(p_hi, self.cfg.p_layout, assert_trivial=False)
            p_lo = gl.convert_layout(p_lo, self.cfg.p_layout, assert_trivial=False)
            acc = gl.amd.cdna4.mfma(p_hi, v, acc)
            return gl.amd.cdna4.mfma(p_lo, v, acc)
        elif not self.cfg.DOT_FP8:
            p = gl.convert_layout(p, self.cfg.p_layout, assert_trivial=False)
            return gl.amd.cdna4.mfma(p, v, acc)
        else:
            p = gl.convert_layout(p, self.cfg.p_layout, assert_trivial=False)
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
        STORE_ACC: gl.constexpr = True,
        rq0=None,
        rh0=0,
        ROWQ: gl.constexpr = 0,
    ):
        """Split-KV partials: store the un-reduced M (row max), L (exp sum) and acc
        (un-normalized PV accumulator) for this split. The cross-split reduction is
        done later by the shared Triton reduce_segments.

        Buffers are contiguous:
            partial_acc : [num_tokens, NUM_QUERY_HEADS, NUM_SPLITS, HEAD_SIZE]
            partial_m/l : [num_tokens, NUM_QUERY_HEADS, NUM_SPLITS]
        """
        cfg: gl.constexpr = self.cfg
        if rq0 is None:
            rq0 = q_block_local_idx * cfg.BLOCK_Q
        RQ: gl.constexpr = cfg.BLOCK_Q if ROWQ == 0 else ROWQ
        # Inkling2: the raw row max (PRESCALED, no sinks); the combine scales it as the
        # unsplit epilogue does, so a sequence whole in split 0 gets the unsplit lse
        # no visible key in this split: keep the guarded 0 out of the reduce max
        M = gl.where(L > 0.0, M, float("-inf"))
        layout: gl.constexpr = cfg.pv_layout
        offs_m = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, layout))
        offs_d = gl.arange(0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, layout))
        query_pos = rq0 + (offs_m + rh0) // cfg.NUM_QUERIES_PER_KV
        query_offset_0 = cur_batch_in_all_start_index + query_pos
        query_offset_1 = (
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m + rh0) % cfg.NUM_QUERIES_PER_KV
        )
        # (Inkling2: not the rows past BLOCK_Q tokens, which the next block also stores)
        row_mask = (
            (query_pos < cur_batch_query_len)
            & (query_offset_1 < cfg.NUM_QUERY_HEADS)
            & ((offs_m + rh0) // cfg.NUM_QUERIES_PER_KV < RQ)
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
        if STORE_ACC and PARTIAL_COALESCED:
            # Inkling2: acc stored in whole 512-byte rows (a warp's instruction: two full rows,
            # 8 cache lines) after a layout convert, not the accumulator layout's 16-byte runs
            # over 32 rows per instruction; the same values
            pbl: gl.constexpr = gl.BlockedLayout(
                [1, 4], [64 // (cfg.HEAD_SIZE // 4), cfg.HEAD_SIZE // 4], [cfg.NUM_WARPS, 1], [1, 0]
            )
            acc_c = gl.convert_layout(acc * self.v_descale, pbl)
            offs_m_c = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, pbl))
            offs_d_c = gl.arange(0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, pbl))
            query_pos_c = rq0 + (offs_m_c + rh0) // cfg.NUM_QUERIES_PER_KV
            query_offset_1_c = (
                kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m_c + rh0) % cfg.NUM_QUERIES_PER_KV
            )
            row_mask_c = (
                (query_pos_c < cur_batch_query_len)
                & (query_offset_1_c < cfg.NUM_QUERY_HEADS)
                & ((offs_m_c + rh0) // cfg.NUM_QUERIES_PER_KV < RQ)
            )
            gl.store(
                partial_acc_ptr
                + (
                    (cur_batch_in_all_start_index + query_pos_c)[:, None] * acc_stride_0
                    + query_offset_1_c[:, None] * acc_stride_1
                    + split_idx * cfg.HEAD_SIZE
                    + offs_d_c[None, :]
                ),
                acc_c,
                mask=row_mask_c[:, None],
            )
        elif STORE_ACC:
            # (an empty split's acc is never read: the combine skips a -inf max)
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
    _fold_store_g(dest, r_a, _fold_load_w(dest, j, r_a, wt_ptr, g_base0, TILE_SIZE, REL_E))


@gluon.jit
def _fold_load_w(
    dest,
    j,
    r_a,
    wt_ptr,
    g_base0,
    TILE_SIZE: gl.constexpr,
    REL_E: gl.constexpr,
    CLAMPED: gl.constexpr = False,
):
    """proj^T rows of key tile j's G, loaded straight into the MFMA's B-operand layout (a lane's
    8 d_rel values are one 16-byte run of a proj^T row): no LDS round trip and barrier, and it can
    be issued ahead of the K/V copies so its wait does not drain them."""
    gmfma: gl.constexpr = r_a.type.layout.parent
    D_REL: gl.constexpr = r_a.shape[1]
    GU: gl.constexpr = dest.shape[1]
    w_layout: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=gmfma, k_width=8)
    # G's first GU / 2 + GU / 4 columns only: the gather reads TILE_SIZE + BLOCK_Q - 1 <= 3 GU / 4
    GA: gl.constexpr = GU // 2
    GB: gl.constexpr = GU // 4
    kk = gl.arange(0, D_REL, layout=gl.SliceLayout(1, w_layout))
    da = g_base0 - j * TILE_SIZE + gl.arange(0, GA, layout=gl.SliceLayout(0, w_layout))
    db = g_base0 - j * TILE_SIZE + GA + gl.arange(0, GB, layout=gl.SliceLayout(0, w_layout))
    if CLAMPED:
        # windows within REL_E (local layers): every distance outside [0, REL_E) is a key the
        # causal or window mask drops, so clamped unmasked loads do (no zeros, no descriptor)
        wa = gl.load(
            wt_ptr + gl.minimum(gl.maximum(da, 0), REL_E - 1)[None, :] * D_REL + kk[:, None]
        )
        wb = gl.load(
            wt_ptr + gl.minimum(gl.maximum(db, 0), REL_E - 1)[None, :] * D_REL + kk[:, None]
        )
    else:
        # a buffer load: masked runs read 0 (out of range) without a branch or a select (a masked global load branches)
        wa = gl.amd.cdna4.buffer_load(
            ptr=wt_ptr,
            offsets=da[None, :] * D_REL + kk[:, None],
            mask=((da >= 0) & (da < REL_E))[None, :],
        )
        wb = gl.amd.cdna4.buffer_load(
            ptr=wt_ptr,
            offsets=db[None, :] * D_REL + kk[:, None],
            mask=((db >= 0) & (db < REL_E))[None, :],
        )
    return wa, wb


@gluon.jit
def _fold_store_g(dest, r_a, w):
    """Each 32-column block of G is one MFMA as before (bitwise the same G); the last GU / 4
    columns, which no gather reads, are left unwritten."""
    gmfma: gl.constexpr = r_a.type.layout.parent
    BM: gl.constexpr = r_a.shape[0]
    GU: gl.constexpr = dest.shape[1]
    GA: gl.constexpr = GU // 2
    GB: gl.constexpr = GU // 4
    ga = gl.amd.cdna4.mfma(r_a, w[0], gl.zeros([BM, GA], gl.float32, layout=gmfma))
    gb = gl.amd.cdna4.mfma(r_a, w[1], gl.zeros([BM, GB], gl.float32, layout=gmfma))
    dest.slice(0, GA, dim=1).store(ga.to(dest.dtype))
    dest.slice(GA, GB, dim=1).store(gb.to(dest.dtype))


@gluon.constexpr_function
def _fold3_slots(NW, RW, NQ):
    """The most tokens the rows of one warp span (FOLD_REG's B operands per tile)."""
    return max(((b + 1) * RW - 1) // NQ - (b * RW) // NQ + 1 for b in range(NW))


@gluon.jit
def _fold3_w1(wt_ptr, d3, kk, s: gl.constexpr, D_REL: gl.constexpr, REL_E: gl.constexpr,
              CLAMPED: gl.constexpr):  # fmt: skip
    d = d3 + s
    if CLAMPED and FOLD_BUF_CLAMPED:
        # 32-bit offsets on one descriptor: no 64-bit address per load
        w = gl.amd.cdna4.buffer_load(
            ptr=wt_ptr, offsets=gl.minimum(gl.maximum(d, 0), REL_E - 1) * D_REL + kk
        )
    elif CLAMPED:
        w = gl.load(wt_ptr + gl.minimum(gl.maximum(d, 0), REL_E - 1) * D_REL + kk)
    else:
        w = gl.amd.cdna4.buffer_load(
            ptr=wt_ptr, offsets=d * D_REL + kk, mask=(d >= 0) & (d < REL_E), other=0.0
        )
    return w


@gluon.jit
def _fold3_load_w(
    j, r3, wt_ptr, g_base0, TILE_SIZE: gl.constexpr, REL_E: gl.constexpr,
    NQ: gl.constexpr, CLAMPED: gl.constexpr = False, PART: gl.constexpr = 2, RH0=0,
):  # fmt: skip
    """FOLD_REG: the proj^T rows of key tile j's bias, one [warps, d_rel, TILE_SIZE] B operand per
    token slot s of a warp: warp b's slot s is its token t0(b) + s, whose key c sits at distance
    P0 + t0(b) + s - (j * TILE_SIZE + c). Distances outside [0, REL_E) give 0 (their keys are
    masked on windowed layers, where the loads are clamped instead)."""
    g3: gl.constexpr = r3.type.layout.parent
    NW: gl.constexpr = r3.shape[0]
    RW: gl.constexpr = r3.shape[1]
    D_REL: gl.constexpr = r3.shape[2]
    b3_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=g3, k_width=8)
    dl: gl.constexpr = gl.SliceLayout(1, b3_l)
    ib = gl.arange(0, NW, layout=gl.SliceLayout(1, dl))
    ic = gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, dl))
    dd = (g_base0 + (TILE_SIZE - 1) - j * TILE_SIZE) + ((ib * RW + RH0) // NQ)[:, None] - ic[None, :]
    d3 = dd[:, None, :]
    kk = gl.arange(0, D_REL, layout=gl.SliceLayout(0, gl.SliceLayout(2, b3_l)))[None, :, None]
    gl.static_assert(_fold3_slots(NW, RW, NQ) <= 6, "a warp's rows span at most 6 tokens")
    if CLAMPED and FOLD_INTERIOR:
        # a tile whose distances all lie in [0, REL_E) (every one but the window's edges) needs no
        # clamp: one address per lane, the slots at immediate offsets
        d_lo = g_base0 - j * TILE_SIZE
        d_hi = g_base0 + (TILE_SIZE - 1) - j * TILE_SIZE + ((NW - 1) * RW + RH0) // NQ + 5
        if (d_lo >= 0) & (d_hi < REL_E):
            wp = wt_ptr + d3 * D_REL + kk
            w0 = gl.load(wp)
            w1 = gl.load(wp + D_REL)
            w2 = gl.load(wp + 2 * D_REL)
            w3 = gl.load(wp + 3 * D_REL)
            w4 = gl.load(wp + 4 * D_REL)
            w5 = gl.load(wp + 5 * D_REL)
        else:
            w0 = _fold3_w1(wt_ptr, d3, kk, 0, D_REL, REL_E, CLAMPED)
            w1 = _fold3_w1(wt_ptr, d3, kk, 1, D_REL, REL_E, CLAMPED)
            w2 = _fold3_w1(wt_ptr, d3, kk, 2, D_REL, REL_E, CLAMPED)
            w3 = _fold3_w1(wt_ptr, d3, kk, 3, D_REL, REL_E, CLAMPED)
            w4 = _fold3_w1(wt_ptr, d3, kk, 4, D_REL, REL_E, CLAMPED)
            w5 = _fold3_w1(wt_ptr, d3, kk, 5, D_REL, REL_E, CLAMPED)
        return (w0, w1, w2, w3, w4, w5)
    if (
        ((CLAMPED and FOLD_BUF_CLAMPED) or (not CLAMPED and FOLD_INTERIOR_MASKED))
        and FOLD_INTERIOR_BUF
        and (
            PART <= 1 or (PART >= 3 and PART <= 5 and FOLD_INTERIOR_THIRDS)
            or (PART >= 4 and PART <= 5 and FOLD_INTERIOR_LATE)
        )
    ):  # fmt: skip
        # every distance of the tile in [0, REL_E): no clamp, one offset per lane
        d_lo = g_base0 - j * TILE_SIZE
        d_hi = g_base0 + (TILE_SIZE - 1) - j * TILE_SIZE + ((NW - 1) * RW + RH0) // NQ + 5
        inner = (d_lo >= 0) & (d_hi < REL_E)
        if PART >= 3:
            S0: gl.constexpr = 2 * (PART - 3)
            if inner:
                ob = d3 * D_REL + kk
                x0 = gl.amd.cdna4.buffer_load(ptr=wt_ptr, offsets=ob + S0 * D_REL)
                x1 = gl.amd.cdna4.buffer_load(ptr=wt_ptr, offsets=ob + (S0 + 1) * D_REL)
            else:
                x0 = _fold3_w1(wt_ptr, d3, kk, S0, D_REL, REL_E, CLAMPED)
                x1 = _fold3_w1(wt_ptr, d3, kk, S0 + 1, D_REL, REL_E, CLAMPED)
            return (x0, x1)
        elif PART <= 1:
            S1: gl.constexpr = 3 * PART
            if inner:
                ob = d3 * D_REL + kk
                x0 = gl.amd.cdna4.buffer_load(ptr=wt_ptr, offsets=ob + S1 * D_REL)
                x1 = gl.amd.cdna4.buffer_load(ptr=wt_ptr, offsets=ob + (S1 + 1) * D_REL)
                x2 = gl.amd.cdna4.buffer_load(ptr=wt_ptr, offsets=ob + (S1 + 2) * D_REL)
            else:
                x0 = _fold3_w1(wt_ptr, d3, kk, S1, D_REL, REL_E, CLAMPED)
                x1 = _fold3_w1(wt_ptr, d3, kk, S1 + 1, D_REL, REL_E, CLAMPED)
                x2 = _fold3_w1(wt_ptr, d3, kk, S1 + 2, D_REL, REL_E, CLAMPED)
            return (x0, x1, x2)
    if PART >= 3:
        # thirds: slots 2 (PART - 3) and 2 (PART - 3) + 1 (PART 6 to 8: the same thirds as 3 to 5,
        # always clamped)
        return (
            _fold3_w1(wt_ptr, d3, kk, 2 * ((PART - 3) % 3), D_REL, REL_E, CLAMPED),
            _fold3_w1(wt_ptr, d3, kk, 2 * ((PART - 3) % 3) + 1, D_REL, REL_E, CLAMPED),
        )
    if PART == 0:
        return (
            _fold3_w1(wt_ptr, d3, kk, 0, D_REL, REL_E, CLAMPED),
            _fold3_w1(wt_ptr, d3, kk, 1, D_REL, REL_E, CLAMPED),
            _fold3_w1(wt_ptr, d3, kk, 2, D_REL, REL_E, CLAMPED),
        )
    if PART == 1:
        return (
            _fold3_w1(wt_ptr, d3, kk, 3, D_REL, REL_E, CLAMPED),
            _fold3_w1(wt_ptr, d3, kk, 4, D_REL, REL_E, CLAMPED),
            _fold3_w1(wt_ptr, d3, kk, 5, D_REL, REL_E, CLAMPED),
        )
    return (
        _fold3_w1(wt_ptr, d3, kk, 0, D_REL, REL_E, CLAMPED),
        _fold3_w1(wt_ptr, d3, kk, 1, D_REL, REL_E, CLAMPED),
        _fold3_w1(wt_ptr, d3, kk, 2, D_REL, REL_E, CLAMPED),
        _fold3_w1(wt_ptr, d3, kk, 3, D_REL, REL_E, CLAMPED),
        _fold3_w1(wt_ptr, d3, kk, 4, D_REL, REL_E, CLAMPED),
        _fold3_w1(wt_ptr, d3, kk, 5, D_REL, REL_E, CLAMPED),
    )


@gluon.jit
def _fold3_stage_w(
    dest, j, r3, wt_ptr, g_base0, TILE_SIZE: gl.constexpr, REL_E: gl.constexpr,
    NQ: gl.constexpr, RH0=0,
):  # fmt: skip
    """FOLD_STAGE (windowed layers): warp b's proj^T rows of key tile j as an async copy into its
    own region of dest [warps, rows, d_rel], reversed: row y holds distance
    P0 + t0(b) + 5 - j * TILE_SIZE - y (clamped: distances outside [0, REL_E) belong to keys the
    window or causal mask drops), so slot s's B operand is rows 5 - s .. 5 - s + TILE_SIZE - 1."""
    _fold3_stage_rows(dest.slice(0, TILE_SIZE, dim=1), 0, j, r3, wt_ptr, g_base0, TILE_SIZE, REL_E, NQ, RH0)
    _fold3_stage_rows(
        dest.slice(TILE_SIZE, 32, dim=1), TILE_SIZE, j, r3, wt_ptr, g_base0, TILE_SIZE, REL_E, NQ, RH0
    )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _fold3_stage_rows(
    dest, y0: gl.constexpr, j, r3, wt_ptr, g_base0, TILE_SIZE: gl.constexpr,
    REL_E: gl.constexpr, NQ: gl.constexpr, RH0=0,
):  # fmt: skip
    NW: gl.constexpr = dest.shape[0]
    PR: gl.constexpr = dest.shape[1]
    D_REL: gl.constexpr = dest.shape[2]
    RW: gl.constexpr = r3.shape[1]
    TK: gl.constexpr = D_REL // 8
    cp_l: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 64 // TK, TK], [NW, 1, 1], [2, 1, 0])
    ib = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, cp_l)))
    iy = gl.arange(0, PR, layout=gl.SliceLayout(0, gl.SliceLayout(2, cp_l)))
    ik = gl.arange(0, D_REL, layout=gl.SliceLayout(0, gl.SliceLayout(1, cp_l)))
    d = (g_base0 + (TILE_SIZE - 1) + 5 - y0 - j * TILE_SIZE) + ((ib * RW + RH0) // NQ)[:, None] - iy[None, :]
    d = gl.minimum(gl.maximum(d, 0), REL_E - 1)
    gl.amd.cdna4.async_copy.global_load_to_shared(
        dest, wt_ptr + (d * D_REL)[:, :, None] + ik[None, None, :]
    )


@gluon.jit
def _fold3_read_w1(src, s: gl.constexpr, b3_l: gl.constexpr, TILE_SIZE: gl.constexpr):
    return gl.amd.cdna4.async_copy.load_shared_relaxed(
        src.slice(5 - s, TILE_SIZE, dim=1).permute([0, 2, 1]), b3_l
    )


@gluon.jit
def _fold3_read_w(src, r3, TILE_SIZE: gl.constexpr):
    """FOLD_STAGE: the six B operands of a staged tile, read from the warp's own region."""
    g3: gl.constexpr = r3.type.layout.parent
    b3_l: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=g3, k_width=8)
    return (
        _fold3_read_w1(src, 0, b3_l, TILE_SIZE),
        _fold3_read_w1(src, 1, b3_l, TILE_SIZE),
        _fold3_read_w1(src, 2, b3_l, TILE_SIZE),
        _fold3_read_w1(src, 3, b3_l, TILE_SIZE),
        _fold3_read_w1(src, 4, b3_l, TILE_SIZE),
        _fold3_read_w1(src, 5, b3_l, TILE_SIZE),
    )


@gluon.jit
def _fold3_bias(r3, s3, w):
    """FOLD_REG: the key tile's bias in registers, bf16: per warp, one d_rel MFMA per token slot,
    its rows masked to the slot's token (the producer's instruction on the same products; the
    other slots add exact zeros), so bitwise the G the gather read."""
    g3: gl.constexpr = r3.type.layout.parent
    TS: gl.constexpr = w[0].shape[2]
    acc = gl.zeros([r3.shape[0], r3.shape[1], TS], gl.float32, layout=g3)
    if FOLD_PREMASK:
        # s3 holds the six slot-masked copies of r (built once, before the key loops)
        for s in gl.static_range(6):
            acc = gl.amd.cdna4.mfma(s3[s], w[s], acc)
    else:
        zr = gl.zeros_like(r3)
        for s in gl.static_range(6):
            acc = gl.amd.cdna4.mfma(gl.where(s3 == s, r3, zr), w[s], acc)
    return acc.to(gl.bfloat16)


@gluon.jit
def _fold3_apply(S, bias3, b_scale):
    """SCALE * qk + the in-register bias (rows of warp b are its 32 rows of S)."""
    b = gl.reshape(bias3.to(gl.float32), [S.shape[0], S.shape[1]])
    b = gl.convert_layout(b, S.type.layout, assert_trivial=True)
    return S * b_scale + b


@gluon.jit
def _issue_fence(x):
    """x unchanged through an empty side-effecting asm: memory reads issued before it stay
    before it, and whatever depends on the result stays after it (emits no instruction)."""
    return gl.inline_asm_elementwise(
        "", "=v,0", [x], dtype=x.dtype, is_pure=False, pack=1
    )


@gluon.jit
def _rcp_ieee_seed(d):
    """y1 = fma(fma(-d, rcp(d), 1), rcp(d), rcp(d)): the refined reciprocal that LLVM's IEEE f32
    divide computes from its (unscaled) denominator; the TRANS result's wait state is in the
    asm block, so no VALU reads v_rcp_f32's result too early."""
    y0 = gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1\n\ts_nop 0", "=v,v", [d], dtype=gl.float32, is_pure=True, pack=1
    )
    return gl.fma(gl.fma(-d, y0, 1.0), y0, y0)


@gluon.jit
def _div_ieee_tail(a, d, y1):
    """a / d rounded as LLVM's IEEE f32 divide rounds it (v_div_scale / v_div_fmas / v_div_fixup
    are identities while a and d are in range: |a| above 2^-103, a / d normal, d normal), from
    the refined reciprocal y1 = _rcp_ieee_seed(d): q0 = a y1 and two exact-residual corrections."""
    q0 = a * y1
    q1 = gl.fma(gl.fma(-d, q0, a), y1, q0)
    return gl.fma(gl.fma(-d, q1, a), y1, q1)


@gluon.jit
def _gbuf(bias_smem, i):
    """Buffer i of the bias tiles, or the only one of a single-buffered G."""
    if bias_smem.shape[0] == 1:
        return bias_smem.index(0)
    else:
        return bias_smem.index(i)


@gluon.jit
def _score_tile(
    S, src, FOLD: gl.constexpr, g_idx, layout: gl.constexpr, b_scale, near,
    FENCE: gl.constexpr = False,
):  # fmt: skip
    """SCALE * qk plus the key tile's bias. FOLD skips the bias on far tiles (near False):
    all their distances are >= REL_E, where the bias is 0."""
    if FOLD:
        if near:
            bias = src.gather(g_idx, axis=1)
            if FENCE:
                # every gather read issued before the first FMA that needs one (global layers;
                # measured slower on windowed ones)
                S = _issue_fence(S)
            S = S * b_scale + bias.to(gl.float32)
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
    p, alpha, M = pgm.softmax_part0(S, M, LAST=True)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    v = kv_loader.load_v_from_shared(
        wait_count=0, target_dtype=q.dtype, buffer_id=0, skip_wait=True
    )
    acc = pgm.compute_pv(p, v, acc)
    return M, L, acc


@gluon.jit
def _far_loop_lag(
    pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id, next_physical_block_idx
):
    """Inkling2 FAR_LSUM_LAG: the bias-free far tiles [tile_start, far_end) of a global layer
    (far_end > tile_start, NUM_WARPS > 1). The plain far loop, except that tile j's row sum and
    L update (the same gl.sum of the same fp32 P, the same L * alpha + l fma) are issued in
    iteration j + 1 next to its QK MFMAs, the MFMA-bound half of the tile, instead of in the
    VALU-bound softmax; the last one after the loop. Unmasked far tiles of finite scores have a
    finite row max, so the -inf guard (the identity there) is left out."""
    p_prev = gl.zeros(
        [pgm.cfg.BLOCK_M, pgm.cfg.TILE_SIZE], dtype=gl.float32, layout=pgm.cfg.pv_layout
    )
    alpha_prev = gl.full(
        [pgm.cfg.BLOCK_M], 1.0, dtype=gl.float32, layout=gl.SliceLayout(1, pgm.cfg.pv_layout)
    )
    for j in range(pgm.tile_start, far_end):
        gl.amd.cdna4.async_copy.wait_group(0)
        _barrier()
        # below the drain, or vmcnt(0) waits on this load too
        next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
        k = kv_loader.load_k_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=buffer_id, skip_wait=True, RELAXED=True
        )
        if FAR_V_FIRST and kv_loader.kv_cfg.PAGE_NOP:
            # Inkling2 (far-loop-memory): the next tile's V copy issued ahead of its K copy
            # (measured -0.2..-0.3% on the unsplit REG_G launches, +0.1..1.8% elsewhere)
            kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
            kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        else:
            kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
            kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        S = pgm.compute_qk(k) * b_scale
        # tile j - 1's row sum and L update (first iteration: L * 1 + 0 = L)
        L = L * alpha_prev + gl.sum(p_prev, 1)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M, False)
        acc = acc * alpha[:, None]
        p_prev = p
        alpha_prev = alpha
        # ordered by the wait at the top of the iteration
        v = kv_loader.load_v_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=buffer_id, skip_wait=True, RELAXED=True
        )
        if pgm.cfg.PV_HILO:
            # split-KV: compute_pv rounds the fp32 P itself, as hi + lo (as softmax_part1)
            acc = pgm.compute_pv(p, v, acc)
        else:
            acc = pgm.compute_pv(p.to(q.dtype), v, acc)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx
    L = L * alpha_prev + gl.sum(p_prev, 1)
    return M, L, acc, buffer_id, next_physical_block_idx


@gluon.jit
def _far_loop_pipe(
    pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id, next_physical_block_idx
):
    """Inkling2 FAR_PIPE (split-KV launches): _far_loop_lag software-pipelined by one tile.
    Iteration j runs tile j's QK and softmax and tile j - 1's L update, acc * alpha and PV (the
    hi + lo pair of MFMAs), so the PV MFMAs need not wait for tile j's softmax. The same
    operations on M, L and acc in the same order (bit-identical). V copies run one tile later
    than K's (V_j issued in iteration j, read in j + 1), so two V buffers still suffice: V_j's
    buffer held V_{j-2}, read in iteration j - 1 before the top barrier. On entry the caller has
    issued tile tile_start's K and V copies into buffer_id; on return tile far_end's K and V copies
    are in flight into buffer_id, next_physical_block_idx the ids of tile far_end + 1."""
    # peeled tile tile_start: QK and softmax only
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    next2_physical_block_idx = kv_loader.load_block_ids(pgm.tile_start + 2)
    k = kv_loader.load_k_from_shared(
        wait_count=0, target_dtype=q.dtype, buffer_id=buffer_id, skip_wait=True, RELAXED=True
    )
    kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
    S = pgm.compute_qk(k) * b_scale
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    p_prev, alpha_prev, M = pgm.softmax_part0(S, M, False)
    buffer_id = 1 - buffer_id
    cur_physical_block_idx = next_physical_block_idx
    next_physical_block_idx = next2_physical_block_idx
    for j in range(pgm.tile_start + 1, far_end):
        gl.amd.cdna4.async_copy.wait_group(0)
        _barrier()
        # below the drain, or vmcnt(0) waits on this load too
        next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
        k = kv_loader.load_k_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=buffer_id, skip_wait=True, RELAXED=True
        )
        # K of tile j + 1 (its buffer held K_{j-1}); V of tile j (its buffer held V_{j-2})
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(cur_physical_block_idx, buffer_id=buffer_id)
        # V of tile j - 1, landed before the top barrier
        v = kv_loader.load_v_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=1 - buffer_id, skip_wait=True,
            RELAXED=True,
        )  # fmt: skip
        S = pgm.compute_qk(k) * b_scale
        # tile j - 1: row sum and L update, acc * alpha, PV
        L = L * alpha_prev + gl.sum(p_prev, 1)
        acc = acc * alpha_prev[:, None]
        if pgm.cfg.PV_HILO:
            p_mm = p_prev
        else:
            p_mm = p_prev.to(q.dtype)
        acc = pgm.compute_pv(p_mm, v, acc)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M, False)
        p_prev = p
        alpha_prev = alpha
        buffer_id = 1 - buffer_id
        cur_physical_block_idx = next_physical_block_idx
        next_physical_block_idx = next2_physical_block_idx
    # tile far_end - 1's PV; V of tile far_end issued into its buffer (V_{far_end-2}'s)
    gl.amd.cdna4.async_copy.wait_group(0)
    _barrier()
    kv_loader.load_v_to_shared(cur_physical_block_idx, buffer_id=buffer_id)
    L = L * alpha_prev + gl.sum(p_prev, 1)
    acc = acc * alpha_prev[:, None]
    if pgm.cfg.PV_HILO:
        p_mm = p_prev
    else:
        p_mm = p_prev.to(q.dtype)
    v = kv_loader.load_v_from_shared(
        wait_count=0, target_dtype=q.dtype, buffer_id=1 - buffer_id, skip_wait=True, RELAXED=True
    )
    acc = pgm.compute_pv(p_mm, v, acc)
    return M, L, acc, buffer_id, next_physical_block_idx


@gluon.jit
def _far_loop_go(
    pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id, next_physical_block_idx
):
    # Inkling2 FAR_PIPE: the pipelined far loop on split-KV launches (PV_HILO), else
    # _far_loop_lag
    if FAR_PIPE and pgm.cfg.PV_HILO:
        M, L, acc, buffer_id, next_physical_block_idx = _far_loop_pipe(
            pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id, next_physical_block_idx
        )
    else:
        M, L, acc, buffer_id, next_physical_block_idx = _far_loop_lag(
            pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id, next_physical_block_idx
        )
    return M, L, acc, buffer_id, next_physical_block_idx


@gluon.jit
def _far_loop(pgm, kv_loader, q, M, L, acc, b_scale, buffer_id, next_physical_block_idx, far_end):
    """The bias-free far loop of attention_loop_standard (global layers, FRL_EARLY), its tiles
    tile_start .. far_end - 1; the first K/V copies are issued by the caller."""
    for j in range(pgm.tile_start, far_end):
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
    return M, L, acc, buffer_id, next_physical_block_idx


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
    j_win=2147483647,
    r3=0,
    s3=0,
    SPLIT3: gl.constexpr = False,
    blk0=None,
    INNER_LATE: gl.constexpr = True,
    INNER_TOP: gl.constexpr = False,
    REG_GLOBAL: gl.constexpr = False,
    gate_args=None,
    PAIR_IDS: gl.constexpr = False,
    W_LATE: gl.constexpr = True,
    NEAR_HILO: gl.constexpr = False,
    hl=None,
    rh0=0,
):
    """Double-buffered attention loop, safe/masked tile split.

    Per iter:
        QK -> SM0 -> SM1 -> PV (K/V double-buffered across iters)
    """
    FR: gl.constexpr = FOLD and FOLD_REG and (pgm.cfg.SLIDING_WINDOW > 0 or REG_GLOBAL)
    # FOLD_STAGE: B operands staged per warp in LDS two tiles ahead (windowed layers)
    FRS: gl.constexpr = FR and FOLD_STAGE and pgm.cfg.SLIDING_WINDOW > 0
    FR2: gl.constexpr = FR and not FRS and FOLD_W2
    FRE: gl.constexpr = FR and not FRS and not FR2 and FOLD_EARLY and pgm.cfg.NUM_WARPS > 1
    # global layers: the first B operands loaded after the far loop
    FRL: gl.constexpr = FR and not FRS and pgm.cfg.SLIDING_WINDOW == 0
    # FAR_W_LATE: LDS-G global layers (the LDS bias), the far loop run before the safe loop
    FWL: gl.constexpr = (
        FAR_W_LATE and W_LATE and FOLD and not FR and FAR_LSUM_LAG
        and pgm.cfg.SLIDING_WINDOW == 0 and pgm.cfg.NUM_WARPS > 1
    )  # fmt: skip
    if blk0 is not None:
        # Inkling2 (kv-source): tile_start 0 and a page of two tiles: tile 0's copies use page
        # 0's id loaded in the prologue (copy_page_tile0, an SGPR id, no asm); tile 1's id is
        # loaded here and drained by the first top wait with tile 0's copies
        physical_block_idx = 0
        next_physical_block_idx = kv_loader.load_block_ids(pgm.tile_start + 1)
    elif PAIR_IDS:
        # Inkling2 (direct window loader): both tiles' rail lookups in one round trip
        physical_block_idx, next_physical_block_idx = kv_loader.load_block_ids_pair(
            pgm.tile_start
        )
    else:
        physical_block_idx = kv_loader.load_block_ids(pgm.tile_start)
        next_physical_block_idx = kv_loader.load_block_ids(pgm.tile_start + 1)

    buffer_id: gl.int32 = 0
    sb: gl.int32 = 0
    far_end = gl.maximum(pgm.tile_start, gl.minimum(j_near, pgm.safe_tile_end))
    if FRS:
        _fold3_stage_w(
            bias_smem.index(0), far_end, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
            pgm.cfg.NUM_QUERIES_PER_KV, RH0=rh0
        )  # fmt: skip
        _fold3_stage_w(
            bias_smem.index(1), far_end + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
            pgm.cfg.NUM_QUERIES_PER_KV, RH0=rh0
        )  # fmt: skip
    elif FR and not FRL:
        w_first = _fold3_load_w(
            far_end, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
            pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
        )  # fmt: skip
        if FR2:
            w_nn = _fold3_load_w(
                far_end + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
            )  # fmt: skip
    elif FOLD and not FR and not FWL:
        # the first biased tile's w, ahead of the first K/V copies: its wait no longer waits
        # for them (nor, past a far loop, for that loop's last copies)
        w_first = _fold_load_w(
            bias_smem.index(0), far_end, r_a, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
            pgm.cfg.SLIDING_WINDOW > 0,
        )  # fmt: skip
    if FWL:
        # FAR_W_LATE (LDS-G global layers): with no far loop, w ahead of the first K/V copies
        # and G stored after them, as below; past a far loop, w loaded and G stored after it
        if far_end == pgm.tile_start:
            w_first = _fold_load_w(
                bias_smem.index(0), far_end, r_a, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                False,
            )  # fmt: skip
            if blk0 is not None:
                kv_loader.copy_page_tile0(blk0, buffer_id)
            else:
                kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
                kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
            _fold_store_g(_gbuf(bias_smem, buffer_id), r_a, w_first)
        else:
            if blk0 is not None:
                kv_loader.copy_page_tile0(blk0, buffer_id)
            else:
                kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
                kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
            M, L, acc, buffer_id, next_physical_block_idx = _far_loop_go(
                pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id,
                next_physical_block_idx,
            )  # fmt: skip
            w_late = _fold_load_w(
                bias_smem.index(0), far_end, r_a, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                False,
            )  # fmt: skip
            # G of the first tile after the far loop; the next iteration's barrier fences it
            _fold_store_g(_gbuf(bias_smem, buffer_id), r_a, w_late)
    elif FRL and FRL_EARLY:
        # global layers, in-register bias: with no far loop, the first B operands go ahead of
        # the first K/V copies (the bias waits for them only); past a far loop, after it
        if far_end == pgm.tile_start:
            w_first = _fold3_load_w(
                far_end, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, False, RH0=rh0
            )  # fmt: skip
            w_nn = _fold3_load_w(
                far_end + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, False, RH0=rh0
            )  # fmt: skip
            if blk0 is not None:
                kv_loader.copy_page_tile0(blk0, buffer_id)
            else:
                kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
                kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
            bias_cur = _fold3_bias(r3, s3, w_first)
        else:
            if blk0 is not None:
                kv_loader.copy_page_tile0(blk0, buffer_id)
            else:
                kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
                kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
            if FAR_LSUM_LAG and pgm.cfg.NUM_WARPS > 1:
                # FAR_LSUM_LAG: the far loop with its row sums one iteration late
                M, L, acc, buffer_id, next_physical_block_idx = _far_loop_go(
                    pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id,
                    next_physical_block_idx,
                )  # fmt: skip
            else:
                M, L, acc, buffer_id, next_physical_block_idx = _far_loop(
                    pgm, kv_loader, q, M, L, acc, b_scale, buffer_id, next_physical_block_idx,
                    far_end,
                )  # fmt: skip
            w_first = _fold3_load_w(
                far_end, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, False, RH0=rh0
            )  # fmt: skip
            w_nn = _fold3_load_w(
                far_end + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, False, RH0=rh0
            )  # fmt: skip
            bias_cur = _fold3_bias(r3, s3, w_first)
    elif blk0 is not None:
        kv_loader.copy_page_tile0(blk0, buffer_id)
    else:
        kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
        kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
    if FR:
        if FRS:
            # the first staged tile landed (the second stage, K and V copies may be in flight)
            gl.amd.cdna4.async_copy.wait_group(3)
            w_first = _fold3_read_w(bias_smem.index(0), r3, pgm.cfg.TILE_SIZE)
        # the first biased tile's bias, in registers across the far loop (bf16, 16 VGPRs)
        if not FRL:
            bias_cur = _fold3_bias(r3, s3, w_first)
    # Inkling2: the bias tile is copied to LDS one key tile ahead, double-buffered with K/V;
    # the wait_group(0) + barrier at the top of each iteration drains and fences it
    gl.static_assert(
        pgm.cfg.NUM_WARPS > 1, "the bias copy relies on the merged wait_group(0)"
    )
    # FOLD: key tiles before j_near (the first within REL_E - 1 of the block; on local layers'
    # windows none) carry no bias and run in their own loop, without the bias code (a per-tile
    # branch cost ~0.11 ms per 1x16K global layer, MI350X); far_end is set above
    if FR or FWL:
        pass
    elif FOLD:
        if far_end == pgm.tile_start:
            # G of tile_start (_fold_bias_to_shared, its w loaded above)
            _fold_store_g(_gbuf(bias_smem, buffer_id), r_a, w_first)
    else:
        _rel_bias_to_shared(
            _gbuf(bias_smem, buffer_id),
            pgm.tile_start,
            bias_ptr,
            b_row,
            pgm.cfg.TILE_SIZE,
        )
    # ---- Safe tiles beyond the bias extent (FOLD only; no bias) ----
    if (FRL and FRL_EARLY) or FWL:
        # ran above (_far_loop): a constant empty range, folded away
        far_lo = 0
        far_stop = 0
    elif FAR_LSUM_LAG and pgm.cfg.SLIDING_WINDOW == 0 and pgm.cfg.NUM_WARPS > 1:
        # FAR_LSUM_LAG (global layers): a far tile's row sum and L update run one iteration
        # late (_far_loop_lag, entered only when there is a far tile)
        if far_end > pgm.tile_start:
            M, L, acc, buffer_id, next_physical_block_idx = _far_loop_go(
                pgm, kv_loader, q, M, L, acc, b_scale, far_end, buffer_id,
                next_physical_block_idx,
            )  # fmt: skip
        far_lo = far_end
        far_stop = far_end
    else:
        far_lo = pgm.tile_start
        far_stop = far_end
    for j in range(far_lo, far_stop):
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
        # unmasked far tiles of a global layer: no all-masked row, no guard
        p, alpha, M = pgm.softmax_part0(S, M, pgm.cfg.SLIDING_WINDOW > 0)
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
    if FR:
        if FRL and not FRL_EARLY:
            # global layers: nothing of the bias lives across the far loop
            w_first = _fold3_load_w(
                far_end, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, False, RH0=rh0
            )  # fmt: skip
            if FR2:
                w_nn = _fold3_load_w(
                    far_end + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, False, RH0=rh0
                )  # fmt: skip
            bias_cur = _fold3_bias(r3, s3, w_first)
    elif FOLD and not FWL:
        # G of the first tile after the far loop; the next iteration's barrier fences it
        if far_end > pgm.tile_start:
            # _fold_bias_to_shared of far_end, its w loaded before the far loop
            _fold_store_g(_gbuf(bias_smem, buffer_id), r_a, w_first)
    # ---- Safe tiles (no mask) ----
    # SAFE_LAG (global layers): as in _far_loop_lag, a tile's row sum and L update run one
    # iteration late, beside the next tile's QK MFMAs; flushed after the loop
    SAFE_LAG: gl.constexpr = (
        FAR_LSUM_LAG and SAFE_LSUM_LAG and FOLD and not FR
        and pgm.cfg.SLIDING_WINDOW == 0 and pgm.cfg.NUM_WARPS > 1
    )  # fmt: skip
    if SAFE_LAG:
        p_prev = gl.zeros(
            [pgm.cfg.BLOCK_M, pgm.cfg.TILE_SIZE], dtype=gl.float32, layout=pgm.cfg.pv_layout
        )
        alpha_prev = gl.full(
            [pgm.cfg.BLOCK_M], 1.0, dtype=gl.float32, layout=gl.SliceLayout(1, pgm.cfg.pv_layout)
        )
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
            if not FOLD and RB_EARLY:
                _rel_bias_to_shared(
                    bias_smem.index(1 - buffer_id), j + 1, bias_ptr, b_row, pgm.cfg.TILE_SIZE
                )
            # below the drain, or vmcnt(0) waits on this load too
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            if FR2 and FOLD_W2E and SPLIT3:
                # first third of tile j + 2's B operands, into the VMEM queue the top wait emptied
                w_t0 = _fold3_load_w(
                    j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, 3 if INNER_TOP else 6, RH0=rh0
                )  # fmt: skip
            if FRE:
                # tile j + 1's B operands ahead of the K/V copies: its bias is built right
                # after this tile's QK, under the softmax
                w_next = _fold3_load_w(
                    j + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
                )  # fmt: skip
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        if FR2 and FOLD_W2E:
            # tile j + 1's bias while this tile's K reads land (its B operands, loaded during
            # iteration j - 1, were drained by the top wait)
            bias_nx = _fold3_bias(r3, s3, w_nn)
        if FRS:
            # tile j + 2's B operands into tile j's stage, read at the end of iteration j - 1
            _fold3_stage_w(
                bias_smem.index(sb), j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                pgm.cfg.NUM_QUERIES_PER_KV, RH0=rh0
            )  # fmt: skip
        if not FOLD and not RB_EARLY:
            _rel_bias_to_shared(
                bias_smem.index(1 - buffer_id),
                j + 1,
                bias_ptr,
                b_row,
                pgm.cfg.TILE_SIZE,
            )

        if FOLD and QK_NOFENCE_LOCAL and pgm.cfg.SLIDING_WINDOW > 0:
            # windowed layers: the QK on the inline 0 accumulator, no fence (same products, same
            # sum; measured 1-5% faster on local layers, 1-3% slower on global ones, which keep it)
            S = pgm.compute_qk(k)
        elif FOLD:
            # compute_qk with its zero accumulator through the fence: every K read is issued
            # before the QK MFMAs (same products, same sum)
            S = gl.amd.cdna4.mfma(
                pgm.q,
                k,
                _issue_fence(
                    gl.zeros(
                        [pgm.cfg.BLOCK_M, pgm.cfg.TILE_SIZE],
                        dtype=gl.float32,
                        layout=pgm.cfg.qk_layout,
                    )
                ),
            )
        else:
            S = pgm.compute_qk(k)
        if SAFE_LAG:
            # tile j - 1's row sum and L update beside tile j's QK MFMAs (first: L * 1 + 0 = L)
            L = L * alpha_prev + gl.sum(p_prev, 1)
        if FR:
            if not FRS and not FR2 and not FRE:
                w_next = _fold3_load_w(
                    j + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
                )  # fmt: skip
            S = _fold3_apply(S, bias_cur, b_scale)
            if FRE:
                bias_nx = _fold3_bias(r3, s3, w_next)
            if FR2 and FOLD_W2E:
                w_na = _fold3_load_w(
                    j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0,
                    (4 if INNER_LATE else 7) if SPLIT3 else (0 if FOLD_SPLIT else 2), RH0=rh0
                )  # fmt: skip
        else:
            if FOLD:
                # w of tile j + 1, issued once K's registers are free and consumed after the PV,
                # when the K/V copies above have landed: its wait drains nothing in flight
                w_next = _fold_load_w(
                    bias_smem.index(0), j + 1, r_a, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.SLIDING_WINDOW > 0,
                )  # fmt: skip
            S = _score_tile(
                S,
                _gbuf(bias_smem, buffer_id),
                FOLD,
                g_idx,
                pgm.cfg.qk_layout,
                b_scale,
                True,
                pgm.cfg.SLIDING_WINDOW == 0,
            )
        if pgm.cfg.SLIDING_WINDOW > 0:
            # a safe tile at or past j_win is inside every row's window (and causal): no mask
            if j < j_win:
                S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        # SAFE_LAG (global, unmasked, finite scores): no all-masked row, no guard
        p, alpha, M = pgm.softmax_part0(S, M, not SAFE_LAG)
        if FR2 and FOLD_W2E:
            if SPLIT3:
                w_t2 = _fold3_load_w(
                    j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, 5 if INNER_LATE else 8, RH0=rh0
                )  # fmt: skip
                w_nn = (w_t0[0], w_t0[1], w_na[0], w_na[1], w_t2[0], w_t2[1])
            elif FOLD_SPLIT:
                # the other half of tile j + 2's B operands, past the mask branch: the VMEM
                # queue has drained the K/V copies and the first half by now
                w_nb = _fold3_load_w(
                    j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, 1, RH0=rh0
                )  # fmt: skip
                w_nn = (w_na[0], w_na[1], w_na[2], w_nb[0], w_nb[1], w_nb[2])
            else:
                w_nn = w_na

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
        if FOLD:
            # every V read issued before the rescale and the PV that depend on this fence
            alpha = _issue_fence(alpha)
        if SAFE_LAG:
            acc = acc * alpha[:, None]
            p_prev = p
            alpha_prev = alpha
            if not (pgm.cfg.PV_HILO or NEAR_HILO):
                # (split-KV: compute_pv rounds the fp32 P itself, as hi + lo)
                p = p.to(q.dtype)
        else:
            p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype, HILO=NEAR_HILO)
        acc = pgm.compute_pv(p, v, acc, HILO=NEAR_HILO, hl=hl)
        if FR:
            if FRS:
                # tile j + 1's stage landed before this iteration's barrier
                w_next = _fold3_read_w(bias_smem.index(1 - sb), r3, pgm.cfg.TILE_SIZE)
                sb = 1 - sb
            if FR2 and FOLD_W2E:
                bias_cur = bias_nx
            elif FR2:
                bias_cur = _fold3_bias(r3, s3, w_nn)
                w_nn = _fold3_load_w(
                    j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
                )  # fmt: skip
            elif FRE:
                bias_cur = bias_nx
            else:
                bias_cur = _fold3_bias(r3, s3, w_next)
        elif FOLD:
            # G of tile j + 1 into the other buffer; the next iteration's barrier fences it
            _fold_store_g(_gbuf(bias_smem, 1 - buffer_id), r_a, w_next)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx
    if SAFE_LAG:
        # the last safe tile's row sum (with no safe tile the identity L * 1 + 0, skipped)
        if pgm.safe_tile_end > far_end:
            L = L * alpha_prev + gl.sum(p_prev, 1)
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
                if not FOLD and RB_EARLY:
                    _rel_bias_to_shared(
                        bias_smem.index(1 - buffer_id), j + 1, bias_ptr, b_row, pgm.cfg.TILE_SIZE
                    )
                next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
                if FR2 and FOLD_W2E and SPLIT3:
                    w_t0 = _fold3_load_w(
                        j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, 3 if INNER_TOP else 6, RH0=rh0
                    )  # fmt: skip
                if FRE:
                    w_next = _fold3_load_w(
                        j + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
                    )  # fmt: skip
                k = kv_loader.load_k_from_shared(
                    wait_count=0,
                    target_dtype=q.dtype,
                    buffer_id=buffer_id,
                    skip_wait=True,
                    RELAXED=True,
                )
            kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
            kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
            if FR2 and FOLD_W2E:
                bias_nx = _fold3_bias(r3, s3, w_nn)
            if FRS:
                _fold3_stage_w(
                    bias_smem.index(sb), j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                    pgm.cfg.NUM_QUERIES_PER_KV, RH0=rh0
                )  # fmt: skip
            if not FOLD and not RB_EARLY:
                _rel_bias_to_shared(
                    bias_smem.index(1 - buffer_id),
                    j + 1,
                    bias_ptr,
                    b_row,
                    pgm.cfg.TILE_SIZE,
                )

            S = pgm.compute_qk(k)
            if FR:
                if not FRS and not FR2 and not FRE:
                    w_next = _fold3_load_w(
                        j + 1, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
                    )  # fmt: skip
                S = _fold3_apply(S, bias_cur, b_scale)
                if FRE:
                    bias_nx = _fold3_bias(r3, s3, w_next)
                if FR2 and FOLD_W2E:
                    w_na = _fold3_load_w(
                        j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0,
                        (4 if INNER_LATE else 7) if SPLIT3 else (0 if FOLD_SPLIT else 2), RH0=rh0
                    )  # fmt: skip
            else:
                if FOLD:
                    w_next = _fold_load_w(
                        bias_smem.index(0), j + 1, r_a, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.SLIDING_WINDOW > 0,
                    )  # fmt: skip
                S = _score_tile(
                    S,
                    _gbuf(bias_smem, buffer_id),
                    FOLD,
                    g_idx,
                    pgm.cfg.qk_layout,
                    b_scale,
                    True,
                    pgm.cfg.SLIDING_WINDOW == 0,
                )
            S = pgm.apply_mask_qk(S, j)
            S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
            p, alpha, M = pgm.softmax_part0(S, M)
            if FR2 and FOLD_W2E:
                if SPLIT3:
                    w_t2 = _fold3_load_w(
                        j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, 5 if INNER_LATE else 8, RH0=rh0
                    )  # fmt: skip
                    w_nn = (w_t0[0], w_t0[1], w_na[0], w_na[1], w_t2[0], w_t2[1])
                elif FOLD_SPLIT:
                    w_nb = _fold3_load_w(
                        j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, 1, RH0=rh0
                    )  # fmt: skip
                    w_nn = (w_na[0], w_na[1], w_na[2], w_nb[0], w_nb[1], w_nb[2])
                else:
                    w_nn = w_na
            p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype, HILO=NEAR_HILO)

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
            acc = pgm.compute_pv(p, v, acc, HILO=NEAR_HILO, hl=hl)
            if FR:
                if FRS:
                    w_next = _fold3_read_w(bias_smem.index(1 - sb), r3, pgm.cfg.TILE_SIZE)
                    sb = 1 - sb
                if FR2 and FOLD_W2E:
                    bias_cur = bias_nx
                elif FR2:
                    bias_cur = _fold3_bias(r3, s3, w_nn)
                    w_nn = _fold3_load_w(
                        j + 2, r3, wt_ptr, g_base0, pgm.cfg.TILE_SIZE, REL_E,
                        pgm.cfg.NUM_QUERIES_PER_KV, pgm.cfg.SLIDING_WINDOW > 0, RH0=rh0
                    )  # fmt: skip
                elif FRE:
                    bias_cur = bias_nx
                else:
                    bias_cur = _fold3_bias(r3, s3, w_next)
            elif FOLD:
                _fold_store_g(_gbuf(bias_smem, 1 - buffer_id), r_a, w_next)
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
    gate_l = 0
    if gate_args is not None:
        # Inkling2 GATE_LAST: the epilogue's gate tile (whole-row 16-byte runs) issued here,
        # after the last copies' wait, so its round trip runs under the last tile's work; the
        # QK's zero accumulator through the fence keeps the loads ahead of the QK MFMAs
        gate_l = _gate_tile_load(gate_args, pgm.cfg)
        S_last = gl.amd.cdna4.mfma(
            pgm.q,
            k,
            _issue_fence(
                gl.zeros(
                    [pgm.cfg.BLOCK_M, pgm.cfg.TILE_SIZE],
                    dtype=gl.float32,
                    layout=pgm.cfg.qk_layout,
                )
            ),
        )
    else:
        S_last = pgm.compute_qk(k)
    if FR:
        S = _fold3_apply(S_last, bias_cur, b_scale)
    else:
        S = _score_tile(
            S_last,
            _gbuf(bias_smem, buffer_id),
            FOLD,
            g_idx,
            pgm.cfg.qk_layout,
            b_scale,
            True,
            pgm.cfg.SLIDING_WINDOW == 0,
        )
    S = pgm.apply_mask_qk(S, pgm.tile_end - 1)
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    p, alpha, M = pgm.softmax_part0(S, M, LAST=True)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype, HILO=NEAR_HILO)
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
    acc = pgm.compute_pv(p, v, acc, HILO=NEAR_HILO, hl=hl)

    if gate_args is not None:
        return M, L, acc, gate_l
    else:
        return M, L, acc


@gluon.jit
def _gate_tile_load(gate_args, cfg):
    """Inkling2 epilogue's gate tile (bf16) in whole-row 16-byte runs, as the epilogue loads it:
    rows past the request read its last token (unmasked, never stored)."""
    gate_ptr, t0, rq0, rh0, query_len, kv_head_idx, stride_gate = gate_args
    gbl: gl.constexpr = gl.BlockedLayout(
        [cfg.BLOCK_M // (cfg.NUM_WARPS * (512 // cfg.HEAD_SIZE)), 8],
        [512 // cfg.HEAD_SIZE, cfg.HEAD_SIZE // 8],
        [cfg.NUM_WARPS, 1],
        [1, 0],
    )
    mb = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, gbl))
    db = gl.arange(0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, gbl))
    qpos_b = gl.minimum(
        rq0 + (mb + rh0) // cfg.NUM_QUERIES_PER_KV, query_len - 1
    )
    head_b = gl.minimum(
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + (mb + rh0) % cfg.NUM_QUERIES_PER_KV,
        cfg.NUM_QUERY_HEADS - 1,
    )
    return gl.load(
        gate_ptr
        + ((t0 + qpos_b).to(gl.int64) * stride_gate)[:, None]
        + (head_b * cfg.HEAD_SIZE)[:, None]
        + db[None, :]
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
def _find_seq_idx_par(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    BS_P2: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    EXACT: gl.constexpr,
):
    """find_seq_idx's request (q-block mode) from one load of the batch's query starts held in
    every thread: the number of requests i < num_seqs with start_i // BLOCK_Q + i <= target,
    minus 1 (the binary search's answer: that sequence is increasing in i)."""
    if SEQ_PAR_LANES:
        # start_i // BLOCK_Q + i <= target  <=>  start_i + i * BLOCK_Q < (target + 1) * BLOCK_Q
        # (start_i >= 0): the same count, a lane per request
        NL: gl.constexpr = 64 if BS_P2 <= 64 else BS_P2
        lay_l: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        i_l = gl.arange(0, NL, layout=lay_l)
        q0_l = gl.load(query_start_len_ptr + gl.minimum(i_l, num_seqs)).to(gl.int32)
        hit_l = (q0_l + i_l * BLOCK_Q < (target_idx + 1) * BLOCK_Q) & (i_l < num_seqs)
        return gl.sum(gl.where(hit_l, 1, 0), axis=0) - 1
    if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
        # a request per lane (one vector load, a few VALU and a cross-lane sum), not every
        # request in every thread (BS_P2 scalar loads, then BS_P2 x the SALU of the test)
        lay: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    else:
        lay: gl.constexpr = gl.BlockedLayout([BS_P2], [64], [NUM_WARPS], [0])
    i = gl.arange(0, BS_P2, layout=lay)
    if EXACT:
        # num_seqs == BS_P2: one contiguous run (wide scalar loads)
        q0 = gl.load(query_start_len_ptr + i).to(gl.int32)
    else:
        q0 = gl.load(query_start_len_ptr + gl.minimum(i, num_seqs)).to(gl.int32)
    hit = (q0 // BLOCK_Q + i <= target_idx) & (i < num_seqs)
    if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
        # (the cross-lane sum's VGPR result moved to an SGPR: the request stays uniform)
        return _uniform_i32(gl.sum(gl.where(hit, 1, 0), axis=0) - 1)
    else:
        return gl.sum(gl.where(hit, 1, 0), axis=0) - 1


@gluon.jit
def _find_seq_par_ext(
    query_start_len_ptr,
    seq_lens_ptr,
    kv_indptr_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    BS_P2: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WINDOW_DIRECT: gl.constexpr,
):
    """_find_seq_idx_par's request (SEQ_PAR_LANES), and with it the request's query start and
    stop, seq_len, rail start and stop, and the batch's q_end, taken from lane vectors loaded in
    the same round trip (no dependent scalar loads after the search)."""
    NL: gl.constexpr = 64 if BS_P2 < 64 else 2 * BS_P2
    lay_l: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    i_l = gl.arange(0, NL, layout=lay_l)
    q0_l = gl.load(query_start_len_ptr + gl.minimum(i_l, num_seqs)).to(gl.int32)
    sl_l = gl.load(seq_lens_ptr + gl.minimum(i_l, num_seqs - 1)).to(gl.int32)
    if WINDOW_DIRECT:
        kv_l = gl.load(kv_indptr_ptr + gl.minimum(i_l, num_seqs)).to(gl.int32)
    hit_l = (q0_l + i_l * BLOCK_Q < (target_idx + 1) * BLOCK_Q) & (i_l < num_seqs)
    seq = gl.sum(gl.where(hit_l, 1, 0), axis=0) - 1
    start = gl.sum(gl.where(i_l == seq, q0_l, 0), axis=0)
    stop = gl.sum(gl.where(i_l == seq + 1, q0_l, 0), axis=0)
    q_end = gl.sum(gl.where(i_l == num_seqs, q0_l, 0), axis=0)
    sl = gl.sum(gl.where(i_l == seq, sl_l, 0), axis=0)
    if WINDOW_DIRECT:
        r0 = gl.sum(gl.where(i_l == seq, kv_l, 0), axis=0)
        r1 = gl.sum(gl.where(i_l == seq + 1, kv_l, 0), axis=0)
    else:
        r0 = start * 0
        r1 = r0
    return seq, start, stop, sl, r0, r1, q_end


@gluon.constexpr_function
def _pow2_at_least(n):
    p = 1
    while p < n:
        p *= 2
    return p


@gluon.jit
def _lpt_q_block(
    query_start_len_ptr,
    seq_lens_ptr,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    BS_P2: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    p=None,
):
    """Inkling2 launch: this program's (request, local query block) in longest-first order over
    a batch. A block's cost grows with its last key, so blocks are ranked by their distance from
    the batch's longest sequence end, in steps of BLOCK_Q: request i's last block has rank
    s_i = (max seq_len - seq_len_i) // BLOCK_Q, its previous block s_i + 1, ...; programs take
    rank 0, then rank 1, ..., requests in order within a rank, so a batch's long blocks start
    first and its short ones fill in at the end (one request's reversed block ids are this
    order too). Past the batch's blocks: block 2**24."""
    if p is None:
        p = gl.program_id(1)
    lay: gl.constexpr = gl.BlockedLayout([BS_P2], [64], [NUM_WARPS], [0])
    i = gl.arange(0, BS_P2, layout=lay)
    # unmasked loads (indices clamped to the last entry: no blocks past num_seqs), issued together
    q0 = gl.load(query_start_len_ptr + gl.minimum(i, num_seqs)).to(gl.int32)
    q1 = gl.load(query_start_len_ptr + gl.minimum(i + 1, num_seqs)).to(gl.int32)
    sl = gl.load(seq_lens_ptr + gl.minimum(i, num_seqs - 1)).to(gl.int32)
    nb = (q1 - q0 + (BLOCK_Q - 1)) // BLOCK_Q
    sl = gl.where(nb > 0, sl, 0)
    s = (gl.max(sl, axis=0) - sl) // BLOCK_Q
    total = gl.sum(nb, axis=0)
    # rank: the largest r with sum(clamp(r - s, 0, nb)) <= p
    lo = p * 0
    hi = gl.max(s + nb, axis=0)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if gl.sum(gl.minimum(gl.maximum(mid - s, 0), nb), axis=0) <= p:
            lo = mid
        else:
            hi = mid
    k = p - gl.sum(gl.minimum(gl.maximum(lo - s, 0), nb), axis=0)
    alive = gl.where((s <= lo) & (lo - s < nb), 1, 0)
    # request: the (k + 1)-th one with a block of rank lo
    jl = p * 0 - 1
    jh = p * 0 + (BS_P2 - 1)
    while jh - jl > 1:
        jm = (jl + jh) // 2
        if gl.sum(gl.where(i <= jm, alive, 0), axis=0) > k:
            jh = jm
        else:
            jl = jm
    blk = gl.sum(gl.where(i == jh, nb + s, 0), axis=0) - 1 - lo
    in_batch = p < total
    seq = gl.where(in_batch, jh, 0)
    blk = gl.where(in_batch, blk, 1 << 24)
    return seq, blk


@gluon.jit
def _lpt_q_block_par(
    query_start_len_ptr,
    seq_lens_ptr,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    BS_P2: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    EXACT: gl.constexpr = False,
    LS: gl.constexpr = False,
    p=None,
    PK: gl.constexpr = 0,
    PKQ: gl.constexpr = 1,
):
    """_lpt_q_block's (request, block), its searches run across a warp's 64 lanes: the rank by
    64-ary search (a lane per candidate rank, ranks below 64 in one step) and the request by a
    lane per prefix count, instead of serial binary searches in scalar code."""
    if p is None:
        p = gl.program_id(1)
    l2: gl.constexpr = gl.BlockedLayout([1, BS_P2], [64, 1], [NUM_WARPS, 1], [1, 0])
    i = gl.arange(0, BS_P2, layout=gl.SliceLayout(0, l2))
    c = gl.arange(0, 64, layout=gl.SliceLayout(1, l2))
    if EXACT:
        # num_seqs == BS_P2 (the launcher's LPT_EXACT): no clamp, so each vector is one run of
        # contiguous words from one base (a few wide scalar loads, not one s_load per entry)
        q0 = gl.load(query_start_len_ptr + i).to(gl.int32)
        q1 = gl.load((query_start_len_ptr + 1) + i).to(gl.int32)
        sl = gl.load(seq_lens_ptr + i).to(gl.int32)
    else:
        # unmasked loads (indices clamped to the last entry: no blocks past num_seqs), issued
        # together
        q0 = gl.load(query_start_len_ptr + gl.minimum(i, num_seqs)).to(gl.int32)
        q1 = gl.load(query_start_len_ptr + gl.minimum(i + 1, num_seqs)).to(gl.int32)
        sl = gl.load(seq_lens_ptr + gl.minimum(i, num_seqs - 1)).to(gl.int32)
    if PK > 0:
        # (ROW_PACK: PK rows a block, PKQ a token)
        nb = ((q1 - q0) * PKQ + (PK - 1)) // PK
    else:
        nb = (q1 - q0 + (BLOCK_Q - 1)) // BLOCK_Q
    sl = gl.where(nb > 0, sl, 0)
    s = (gl.max(sl, axis=0) - sl) // BLOCK_Q
    total = gl.sum(nb, axis=0)
    # rank: the largest r in [0, max(s + nb)) with sum(clamp(r - s, 0, nb)) <= p (count(0) = 0)
    lo = p * 0
    span = gl.max(s + nb, axis=0)
    if LPT_SINGLE_FAST:
        # one request with blocks (a graph batch's one real request): count(r) = min(r, nb), so
        # the rank is p itself (past the batch: dropped below), no search
        single = gl.sum(gl.where(nb > 0, 1, 0), axis=0) <= 1
        lo = gl.where(single, p, lo)
        span = gl.where(single, 1, span)
    while span > 1:
        step = (span + 63) // 64
        r = lo + c * step
        cnt = gl.sum(
            gl.minimum(gl.maximum(r[:, None] - s[None, :], 0), nb[None, :]), axis=1
        )
        lo = gl.max(gl.where((cnt <= p) & (c * step < span), r, 0), axis=0)
        span = step
    k = p - gl.sum(gl.minimum(gl.maximum(lo - s, 0), nb), axis=0)
    alive = gl.where((s <= lo) & (lo - s < nb), 1, 0)
    # request: the (k + 1)-th one with a block of rank lo = the number of requests j whose
    # alive count up to j is at most k
    cum = gl.sum(gl.where(i[None, :] <= c[:, None], alive[None, :], 0), axis=1)
    jh = gl.minimum(gl.sum(gl.where((cum <= k) & (c < BS_P2), 1, 0), axis=0), BS_P2 - 1)
    blk = gl.sum(gl.where(i == jh, nb + s, 0), axis=0) - 1 - lo
    in_batch = p < total
    seq = gl.where(in_batch, jh, 0)
    blk = gl.where(in_batch, blk, 1 << 24)
    if LS:
        # LONG_SPLIT: whether the batch has one request with blocks (LPT_SINGLE_FAST's test)
        return seq, blk, single
    else:
        return seq, blk


@gluon.jit
def _lpt_q_block_lanes(
    query_start_len_ptr,
    seq_lens_ptr,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    BS_P2: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    EXACT: gl.constexpr = False,
    LS: gl.constexpr = False,
    p=None,
    PK: gl.constexpr = 0,
    PKQ: gl.constexpr = 1,
):
    """_lpt_q_block_par's (request, block), same integer math, the batch's per-request values
    held a request per lane (one vector load each, a few VALU, cross-lane sums) instead of every
    request in every thread (3 x BS_P2 scalar loads and BS_P2 x the SALU of each step, which
    spill SGPRs at 32 request slots). One request with blocks (a graph's one live request):
    no rank search (rank p, its block nb - 1 - p). Otherwise the requests' s and nb are moved
    to every thread for the 64-ary rank search and the request pick, as _lpt_q_block_par."""
    gl.static_assert(LPT_SINGLE_FAST)
    if p is None:
        p = gl.program_id(1)
    lv: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    iv = gl.arange(0, BS_P2, layout=lv)
    if EXACT:
        q0 = gl.load(query_start_len_ptr + iv).to(gl.int32)
        q1 = gl.load((query_start_len_ptr + 1) + iv).to(gl.int32)
        sl = gl.load(seq_lens_ptr + iv).to(gl.int32)
    else:
        q0 = gl.load(query_start_len_ptr + gl.minimum(iv, num_seqs)).to(gl.int32)
        q1 = gl.load(query_start_len_ptr + gl.minimum(iv + 1, num_seqs)).to(gl.int32)
        sl = gl.load(seq_lens_ptr + gl.minimum(iv, num_seqs - 1)).to(gl.int32)
    if PK > 0:
        # (ROW_PACK: PK rows a block, PKQ a token)
        nb = ((q1 - q0) * PKQ + (PK - 1)) // PK
    else:
        nb = (q1 - q0 + (BLOCK_Q - 1)) // BLOCK_Q
    sl = gl.where(nb > 0, sl, 0)
    s = (gl.max(sl, axis=0) - sl) // BLOCK_Q
    total = gl.sum(nb, axis=0)
    n_live = gl.sum(gl.where(nb > 0, 1, 0), axis=0)
    single = n_live <= 1
    # one request with blocks: its s is 0, its blocks rank p = nb - 1 - blk
    seq = gl.sum(gl.where(nb > 0, iv, 0), axis=0)
    blk = total - 1 - p
    if n_live > 1:
        l2: gl.constexpr = gl.BlockedLayout([1, BS_P2], [64, 1], [NUM_WARPS, 1], [1, 0])
        i2 = gl.arange(0, BS_P2, layout=gl.SliceLayout(0, l2))
        c = gl.arange(0, 64, layout=gl.SliceLayout(1, l2))
        s2 = gl.convert_layout(s, gl.SliceLayout(0, l2))
        nb2 = gl.convert_layout(nb, gl.SliceLayout(0, l2))
        # rank: the largest r in [0, max(s + nb)) with sum(clamp(r - s, 0, nb)) <= p
        lo = p * 0
        span = gl.max(s + nb, axis=0)
        while span > 1:
            step = (span + 63) // 64
            r = lo + c * step
            cnt = gl.sum(
                gl.minimum(gl.maximum(r[:, None] - s2[None, :], 0), nb2[None, :]), axis=1
            )
            lo = gl.max(gl.where((cnt <= p) & (c * step < span), r, 0), axis=0)
            span = step
        k = p - gl.sum(gl.minimum(gl.maximum(lo - s, 0), nb), axis=0)
        alive2 = gl.where((s2 <= lo) & (lo - s2 < nb2), 1, 0)
        cum = gl.sum(gl.where(i2[None, :] <= c[:, None], alive2[None, :], 0), axis=1)
        jh = gl.minimum(gl.sum(gl.where((cum <= k) & (c < BS_P2), 1, 0), axis=0), BS_P2 - 1)
        blk = gl.sum(gl.where(iv == jh, nb + s, 0), axis=0) - 1 - lo
        seq = jh
    in_batch = p < total
    # (cross-lane sums leave their results in VGPRs: moved to SGPRs, so the program's request,
    # block and everything derived from them stay uniform, as from _lpt_q_block_par's loads)
    seq = _uniform_i32(gl.where(in_batch, seq, 0))
    blk = _uniform_i32(gl.where(in_batch, blk, 1 << 24))
    if LS:
        return seq, blk, _uniform_i32(n_live) <= 1
    else:
        return seq, blk


@gluon.jit
def _uniform_i32(x):
    """x (int32, the same in every lane) read into an SGPR. s_nop first: the hazard recognizer
    does not look into inline asm, and the VALU write of x's VGPR may sit right before it."""
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_readfirstlane_b32 $0, $1", "=s,v", [x], dtype=gl.int32, is_pure=True,
        pack=1,
    )


@gluon.jit
def _zero_padded_rows(
    query_start_len_ptr,
    num_seqs,
    num_tokens,
    y_ptr,
    stride_y,
    output_ptr,
    output_stride_0,
    output_stride_1,
    lse_ptr,
    stride_lse,
    WRITE_O: gl.constexpr,
    NUM_QUERY_HEADS: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PID_AXIS: gl.constexpr = 1,
    pid=None,
    q_end=None,
    PACK_M: gl.constexpr = 0,
):
    """Inkling2 launch: zero this program's share, rows [pid * BLOCK_Q, pid * BLOCK_Q + BLOCK_Q),
    of the rows past the batch's last query (a prefill graph's bucket padding). No query block
    stores them, so the launcher needs no fill kernels. pid: the block axis PID_AXIS's id."""
    if q_end is None:
        q_end = gl.load(query_start_len_ptr + num_seqs).to(gl.int32)
    if pid is None:
        pid = gl.program_id(PID_AXIS)
    if PACK_M > 0:
        t0 = (pid * PACK_M) // NUM_QUERY_HEADS
        t1 = gl.minimum(((pid + 1) * PACK_M) // NUM_QUERY_HEADS, num_tokens)
    else:
        t0 = pid * BLOCK_Q
        t1 = gl.minimum(t0 + BLOCK_Q, num_tokens)
    if t1 > q_end:
        ROWS: gl.constexpr = _pow2_at_least(BLOCK_Q + (1 if PACK_M > 0 else 0))
        zl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NUM_WARPS, 1], [1, 0])
        rows = t0 + gl.arange(0, ROWS, layout=gl.SliceLayout(1, zl))
        d = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, zl))
        ok = (rows >= q_end) & (rows < t1)
        tok = rows.to(gl.int64)
        zy = gl.zeros([ROWS, HEAD_SIZE], dtype=y_ptr.dtype.element_ty, layout=zl)
        for h in gl.static_range(NUM_QUERY_HEADS):
            gl.store(
                y_ptr + tok[:, None] * stride_y + (h * HEAD_SIZE + d)[None, :],
                zy,
                mask=ok[:, None],
            )
            if WRITE_O:
                gl.store(
                    output_ptr
                    + tok[:, None] * output_stride_0
                    + h * output_stride_1
                    + d[None, :],
                    gl.zeros(
                        [ROWS, HEAD_SIZE], dtype=output_ptr.dtype.element_ty, layout=zl
                    ),
                    mask=ok[:, None],
                )
                gl.store(
                    lse_ptr + tok * stride_lse + h,
                    gl.zeros(
                        [ROWS],
                        dtype=lse_ptr.dtype.element_ty,
                        layout=gl.SliceLayout(1, zl),
                    ),
                    mask=ok,
                )


@gluon.jit(do_not_specialize=["num_blocks"])
def _unified_attention_gluon_kernel(
    # Inkling2 launch: the request lookup's arguments first (keyword-launched): the first kernel
    # arguments arrive preloaded in SGPRs, so the lookup's loads issue without the kernarg fetch
    query_start_len_ptr,  # [num_seqs+1]
    seq_lens_ptr,  # [num_seqs]
    num_seqs: tl.int32,
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    sink_ptr,  # [num_query_heads]
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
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
    # Inkling2 launch: longest-first program order over a batch (_lpt_q_block), and the rows past
    # the batch's last query zeroed by the kernel (num_tokens = the rows of y)
    LPT_ORDER: gl.constexpr = False,
    BS_P2: gl.constexpr = 1,
    num_tokens=0,
    ZERO_PAD: gl.constexpr = False,
    # Inkling2 launch, local layers: keys read from the window rail (kv_indices into the pool,
    # key_cache_ptr) and the extend (k_ext_delta elements from the pool's base) by
    # AsyncWindowKVLoader, no staging copy; seq_lens_ptr then holds absolute lengths
    WINDOW_DIRECT: gl.constexpr = False,
    kv_indptr_ptr=None,
    kv_indices_ptr=None,
    k_ext_delta=0,
    v_ext_delta=0,
    stride_k_ext=0,
    stride_v_ext=0,
    # Inkling2 PAGED_TILE (global, > 2 GB pool): the page loader, one uniform block id per tile
    PAGED_TILE: gl.constexpr = False,
    # Inkling2 epilogue: acc / L and sigmoid(gate) from a refined v_rcp_f32 and the IEEE
    # divide's exact-residual corrections (same bits, no per-element scale / fixup)
    FAST_DIV: gl.constexpr = True,
    # Inkling2 epilogue: the gate tile loaded in whole-row 16-byte runs, then converted
    GATE_COALESCED: gl.constexpr = True,
    # Inkling2 epilogue: y converted to the gate's whole-row layout for its stores
    Y_COALESCED: gl.constexpr = True,
    # Inkling2 launch: the longest-first order's searches across a warp's lanes
    LPT_PAR: gl.constexpr = True,
    # Inkling2 FOLD on direct local layers: r loaded straight in the G MFMA A layout (its wait
    # moves from the prologue's convert to the first G, after the first K/V copies issue)
    R_A_DIRECT: gl.constexpr = True,
    # Inkling2 epilogue: the per-token sink logit loaded in the prologue with q
    SINK_EARLY: gl.constexpr = True,
    # Inkling2 epilogue: the y stores' cache modifier (written once, read by the next layer)
    Y_STORE_CACHE: gl.constexpr = ".cs",
    # Inkling2 launch: padded rows zeroed after the request lookup's loads
    ZERO_PAD_LATE: gl.constexpr = False,
    # Inkling2 launch: num_seqs == BS_P2 (a power-of-2 batch, e.g. a graph's 16 request slots):
    # the longest-first order's loads unclamped
    LPT_EXACT: gl.constexpr = False,
    # Inkling2 split launch: grid (heads, splits, blocks) with blocks in order (SPLIT_MAJOR)
    SPLIT_MAJOR: gl.constexpr = False,
    # Inkling2 launch: the round order of ROUND_ORDER on this grid (the launcher's choice)
    ROUND_REV: gl.constexpr = False,
    # Inkling2 LONG_SPLIT (the launcher's one global request of 1-2 rounds of work-groups, grid
    # (heads, blocks, 2)): when the request's longest block is at most a CU's share of the work,
    # split 0 takes each block's keys before the split point (half a CU's share) and split 1 the
    # rest, as partials for the combine; otherwise split 0 runs the whole block and split 1 exits
    LONG_SPLIT: gl.constexpr = False,
    # Inkling2 launch: the row strides of q, gate, sink, y and r as constants (the launcher sets
    # them on longest-first batch launches, where they measured faster: fewer SGPRs held)
    CONST_STRIDES: gl.constexpr = False,
    Q_S0_C: gl.constexpr = 0,
    Q_S1_C: gl.constexpr = 0,
    GATE_S_C: gl.constexpr = 0,
    TSINK_S_C: gl.constexpr = 0,
    Y_S_C: gl.constexpr = 0,
    R_ST_C: gl.constexpr = 0,
    R_SH_C: gl.constexpr = 0,
    # ... and the token count (num_tokens), and num_seqs on LPT_EXACT launches
    CONST_COUNTS: gl.constexpr = False,
    NT_C: gl.constexpr = 0,
    # persistent launch (sglang PR #56755): (rank-major position, positions) of the block that
    # _ua_persistent_kernel runs through this call; None: the grid's program is the block
    pid1=None,
    # Inkling2 XS (the launcher's tail split): XS pieces per tail block (1: off); programs from
    # xs_np on are pieces 1.. of the tail ranks from xs_base; xs_rec_ptr: per tail block its
    # first token * 32 + rows when split, else -1
    XS: gl.constexpr = 1,
    xs_np=0,
    xs_base=0,
    xs_rec_ptr=None,
    # ... the fewest key tiles of a block that runs as pieces (XS_MIN_TILES; the one-round use:
    # the launcher's _XS_ROUND1_MIN_TILES)
    XS_MIN: gl.constexpr = 32,
    # ... the pieces a block is cut into (0: XS; fewer than XS: the partials' pieces past them
    # have no program, the combine reads them as empty)
    XS_LIVE: gl.constexpr = 0,
    # Inkling2 launch: the in-register bias (FOLD_REG_LPT) on this longest-first launch (the
    # launcher's choice: measured slower on 32-slot launches of at most a round of programs)
    REG_G_LPT: gl.constexpr = False,
    # Inkling2 launch: ROUND_REV's round order on a longest-first launch's ranks (the launcher's
    # choice, with REG_G_LPT)
    ROUND_LPT: gl.constexpr = False,
    # Inkling2 SPLIT_FIT (the launcher's global split launches of 513-2048 rows): a request's
    # pieces per block (at most NUM_SPLITS) chosen on the device from its own blocks and keys, so
    # its blocks x pieces fill whole rounds of SPLIT_FIT_CUS work-groups; the splits past them exit
    SPLIT_FIT: gl.constexpr = False,
    # Inkling2 XS: the near (biased) tiles of a cut block's pieces with the PV in hi + lo (the launcher's choice on
    # the one-round use); a whole block keeps the plain PV's bits
    XS_HILO: gl.constexpr = False,
    # Inkling2 ROW_PACK (the launcher's local unsplit launches): BLOCK_M rows of the request a block, no padding rows
    ROW_PACK: gl.constexpr = False,
    XS_EXTRA: gl.constexpr = 0,
):
    NUM_WARPS: gl.constexpr = gl.num_warps()
    # (ROW_PACK: every row of a block is its own: no row past BLOCK_Q tokens to drop)
    ROWQ: gl.constexpr = BLOCK_M if ROW_PACK else BLOCK_Q
    # (XS: a block's tail rows, the tokens a block's rows span)
    XSR: gl.constexpr = BLOCK_Q + 1 if ROW_PACK else BLOCK_Q
    # Inkling2 XS: the pieces a cut block runs as
    XS_P: gl.constexpr = XS_LIVE if XS_LIVE > 0 else XS
    if CONST_STRIDES:
        query_stride_0 = Q_S0_C
        query_stride_1 = Q_S1_C
        stride_gate = GATE_S_C
        stride_tsink = TSINK_S_C
        stride_y = Y_S_C
        stride_r_t = R_ST_C
        stride_r_h = R_SH_C
        if CONST_COUNTS:
            # the batch's request count (num_seqs == BS_P2 on LPT_EXACT launches) and the token
            # count as constants too (shapes): fewer SGPRs held
            if LPT_EXACT:
                num_seqs = BS_P2
            num_tokens = NT_C
    if ALL_DECODE:
        q_block_global_idx = gl.num_programs(0) - 1 - gl.program_id(0)
        kv_head_idx = gl.program_id(1)
    else:
        kv_head_idx = gl.program_id(0)
        if SPLIT_MAJOR:
            # Inkling2 split launch, grid (heads, splits, blocks): a block's splits dispatch
            # together and the blocks in order, so the batch's blocks (low ids) dispatch before
            # the empty request slots' and the padding's
            q_block_global_idx = gl.program_id(2)
            if SPLIT_FIT:
                # Inkling2 SPLIT_FIT: grid (heads, 8, 2 x blocks): work-group id s % 8 + 8 (b +
                # blocks (s // 8)), so split s runs on XCD s % 8 and a request of 8 pieces a block
                # has its live programs first, consecutive (every shader array of the XCD)
                q_block_global_idx = gl.program_id(2) % (gl.num_programs(2) // 2)
        elif pid1 is not None:
            q_block_global_idx = pid1[1] - 1 - pid1[0]
        else:
            n_pg = gl.num_programs(1)
            pid = gl.program_id(1)
            if XS > 1:
                # Inkling2 XS: a piece runs its tail rank's block (the rank order is the base grid's)
                n_pg = xs_np
                pid = gl.where(pid >= xs_np, xs_base + (pid - xs_np) // (XS_P - 1), pid)
            q_block_global_idx = n_pg - 1 - pid
            lpt_rank = pid
            if ROUND_ORDER and ROUND_REV and (not LPT_ORDER or ROUND_LPT) and NUM_SPLITS == 1:
                # Inkling2 launch (ROUND_REV: the launcher's unsplit grids of over two rounds of
                # ROUND_CUS programs and a short last round, a 16384-token extend's 781):
                # longest-first rank r = pid, except in the 1st, 3rd, ... round, where each
                # ROUND_CHUNK run of ranks is reversed: a round's shortest blocks then finish
                # in program-id order, the order in which the next round's programs wait for a
                # free CU (no head-of-line wait)
                c0 = pid - pid % ROUND_CHUNK
                rev = 2 * c0 + gl.minimum(n_pg - c0, ROUND_CHUNK) - 1 - pid
                keep = (pid // ROUND_CUS) % 2
                rank = pid + (1 - keep) * (rev - pid)
                if ROUND_TRIPLE and SLIDING_WINDOW == 0:
                    # (global layers: windowed layers' blocks cost alike, measured slower there)
                    # round 1 (whole on these grids): its 32-rank chunk q // 2 + 4 * (1 - q % 2)
                    # in order for program chunk q, so that an SE's m-th round-0 finisher gets
                    # the round-1 block that, with the round-2 block its finish order then gives
                    # it, makes each CU's three ranks sum to about the same (longest-first alone
                    # pairs rounds 0 + 1 to equal totals and leaves round 2's 86..2-tile spread
                    # as the imbalance)
                    w = pid % ROUND_CUS
                    q = w // 32
                    rk1 = ROUND_CUS + 32 * (q // 2 + 4 * (1 - q % 2)) + w % 32
                    is1 = (pid // ROUND_CUS == 1).to(gl.int32)
                    rank = rank + is1 * (rk1 - rank)
                    # round 2 reversed in 32-rank chunks (64-rank chunks swapped each pair of an
                    # SE's coarse round-2 steps: its m-th finisher got chunk m XOR 1)
                    c32 = pid - pid % 32
                    rev32 = 2 * c32 + gl.minimum(n_pg - c32, 32) - 1 - pid
                    is2 = (pid // ROUND_CUS == 2).to(gl.int32)
                    rank = rank + is2 * (rev32 - rank)
                q_block_global_idx = n_pg - 1 - rank
                # ROUND_LPT: the longest-first lookup's rank (a 32-slot bucket's one request then
                # runs the single-request launch's order)
                lpt_rank = rank
    # program_id(2) is 0 for a 2d grid (NUM_SPLITS==1), so this is always safe.
    pos1 = None
    if pid1 is not None:
        pos1 = pid1[0]
    xs_t = -1
    xs_piece = 0
    if XS > 1:
        # Inkling2 XS: tail index (rank - xs_base, -1 before the tail) and piece (0: the base program)
        gl.static_assert(pid1 is None and not SPLIT_MAJOR)
        pos1 = pid
        xs_t = gl.where(pid >= xs_base, pid - xs_base, -1)
        xs_piece = gl.where(gl.program_id(1) >= xs_np, (gl.program_id(1) - xs_np) % (XS_P - 1) + 1, 0)
    if SPLIT_MAJOR:
        split_idx = gl.program_id(1)
        if SPLIT_FIT:
            split_idx = gl.program_id(1) + SPLIT_FIT_XCDS * (
                gl.program_id(2) // (gl.num_programs(2) // 2)
            )
    else:
        split_idx = gl.program_id(2)
    Q_FP8: gl.constexpr = query_ptr.dtype.is_fp8()
    KV_FP8: gl.constexpr = key_cache_ptr.dtype.is_fp8()
    # Inkling2: AITER modes this fork never launches. Split-KV and the single-buffer loop
    # would drop the bias, gate or sink; the rest are untested with them.
    # Inkling2 split-KV (NUM_SPLITS > 1): partials only; _ua_split_combine_kernel applies the
    # gate and sink, and split 0 zeroes the padded rows
    gl.static_assert(not ALL_DECODE and NUM_SPLITS >= 1 and NUM_BUFFERS == 2)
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
        NUM_SPLITS > 1,
    )

    if not USE_STORE_BUFFER_OP:
        output_stride_0 = output_stride_0.to(gl.int64)
        output_stride_1 = output_stride_1.to(gl.int64)

    if ZERO_PAD and not ZERO_PAD_LATE:
        if NUM_SPLITS == 1 or split_idx == 0:
            _zero_padded_rows(
                query_start_len_ptr, num_seqs, num_tokens, y_ptr, stride_y, output_ptr,
                output_stride_0, output_stride_1, lse_ptr, stride_lse, WRITE_O,
                NUM_QUERY_HEADS, HEAD_SIZE, cfg.BLOCK_Q, NUM_WARPS, 2 if SPLIT_MAJOR else 1, pos1,
                        PACK_M=BLOCK_M if ROW_PACK else 0,
            )  # fmt: skip

    # Inkling2 SEQ_PAR_EXT: program-order batches (split launches) take the request's extent from
    # the search's own lane loads
    SEQ_EXT: gl.constexpr = (
        SEQ_PAR_LANES and SEQ_PAR_EXT and BS_P2 > 1 and not LPT_ORDER and SEQ_LOADS_EARLY
    )
    # Inkling2 BLK0_EARLY only on launches of fewer than BLK0_MAX_BS request slots (off on the
    # 16/32-slot graph batches: measured faster there off, slower off on eager single requests)
    BLK0_ON: gl.constexpr = BLK0_EARLY and BS_P2 < BLK0_MAX_BS
    if not ALL_DECODE:
        if LPT_ORDER and LPT_PAR and LONG_SPLIT:
            if split_idx > 0:
                # LONG_SPLIT on a batch: only one request with blocks may split, so split 1 of a
                # batch of more exits before the block search
                if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
                    # (a request per lane: vector loads and a cross-lane sum)
                    lay_e: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
                else:
                    lay_e: gl.constexpr = gl.BlockedLayout([BS_P2], [64], [NUM_WARPS], [0])
                i_e = gl.arange(0, BS_P2, layout=lay_e)
                if LPT_EXACT:
                    e0 = gl.load(query_start_len_ptr + i_e).to(gl.int32)
                    e1 = gl.load((query_start_len_ptr + 1) + i_e).to(gl.int32)
                else:
                    e0 = gl.load(query_start_len_ptr + gl.minimum(i_e, num_seqs)).to(gl.int32)
                    e1 = gl.load(query_start_len_ptr + gl.minimum(i_e + 1, num_seqs)).to(
                        gl.int32
                    )
                n_e = gl.sum(gl.where(e1 > e0, 1, 0), axis=0)
                if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
                    n_e = _uniform_i32(n_e)
                if n_e != 1:
                    return
            if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
                seq_idx, q_block_local_idx, ls_one_b = _lpt_q_block_lanes(
                    query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS,
                    LPT_EXACT, True,
                PK=BLOCK_M if ROW_PACK else 0, PKQ=cfg.NUM_QUERIES_PER_KV,
                )
            else:
                seq_idx, q_block_local_idx, ls_one_b = _lpt_q_block_par(
                    query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS,
                    LPT_EXACT, True,
                PK=BLOCK_M if ROW_PACK else 0, PKQ=cfg.NUM_QUERIES_PER_KV,
                )
        elif LPT_ORDER and LPT_PAR and ROUND_LPT:
            # Inkling2 ROUND_LPT: the longest-first rank permuted by the round order
            if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
                seq_idx, q_block_local_idx = _lpt_q_block_lanes(
                    query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS,
                    LPT_EXACT, p=lpt_rank,
                PK=BLOCK_M if ROW_PACK else 0, PKQ=cfg.NUM_QUERIES_PER_KV,
                )
            else:
                seq_idx, q_block_local_idx = _lpt_q_block_par(
                    query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS,
                    LPT_EXACT, p=lpt_rank,
                PK=BLOCK_M if ROW_PACK else 0, PKQ=cfg.NUM_QUERIES_PER_KV,
                )
        elif LPT_ORDER and LPT_PAR:
            if LOOKUP_LANES and BS_P2 >= LOOKUP_LANES_MIN:
                seq_idx, q_block_local_idx = _lpt_q_block_lanes(
                    query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS,
                    LPT_EXACT, p=pos1,
                PK=BLOCK_M if ROW_PACK else 0, PKQ=cfg.NUM_QUERIES_PER_KV,
                )
            else:
                seq_idx, q_block_local_idx = _lpt_q_block_par(
                    query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS,
                    LPT_EXACT, p=pos1,
                PK=BLOCK_M if ROW_PACK else 0, PKQ=cfg.NUM_QUERIES_PER_KV,
                )
        elif LPT_ORDER:
            seq_idx, q_block_local_idx = _lpt_q_block(
                query_start_len_ptr, seq_lens_ptr, num_seqs, cfg.BLOCK_Q, BS_P2, NUM_WARPS, pos1
            )
        elif SEQ_EXT:
            # Inkling2 launch (SEQ_PAR_EXT, a batch in program order): the request and its
            # extent from one round trip of lane loads
            seq_idx, x_start, x_stop, x_sl, x_r0, x_r1, x_qend = _find_seq_par_ext(
                query_start_len_ptr, seq_lens_ptr, kv_indptr_ptr, q_block_global_idx, num_seqs,
                cfg.BLOCK_Q, BS_P2, NUM_WARPS, WINDOW_DIRECT,
            )  # fmt: skip
        elif num_seqs == 1:
            # Inkling2: one request (Triton specializes num_seqs == 1): no search, one
            # dependent load less before the program's first loads
            seq_idx = num_seqs - 1
        elif BS_P2 > 1:
            # Inkling2 launch (a batch in program order, BS_P2 = its power-of-2 size): the
            # request found from one load of the query starts, not a serial binary search
            seq_idx = _find_seq_idx_par(
                query_start_len_ptr, q_block_global_idx, num_seqs, cfg.BLOCK_Q, BS_P2,
                NUM_WARPS, LPT_EXACT,
            )  # fmt: skip
        else:
            seq_idx = find_seq_idx(
                query_start_len_ptr, q_block_global_idx, num_seqs, cfg.BLOCK_Q
            )

        if SEQ_EXT:
            cur_batch_in_all_start_index = x_start
        else:
            cur_batch_in_all_start_index = gl.load(query_start_len_ptr + seq_idx).to(
                gl.int32
            )
        if not LPT_ORDER:
            q_block_start_idx = cur_batch_in_all_start_index // cfg.BLOCK_Q + seq_idx
            q_block_local_idx = q_block_global_idx - q_block_start_idx

        if SEQ_EXT:
            cur_batch_in_all_stop_index = x_stop
        else:
            cur_batch_in_all_stop_index = gl.load(query_start_len_ptr + seq_idx + 1).to(
                gl.int32
            )
        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index
        if ROW_PACK:
            # Inkling2 ROW_PACK: the block's rows are the request's rows [BLOCK_M b, BLOCK_M b + BLOCK_M), a token's
            # NUM_QUERIES_PER_KV heads consecutive: first token rq0, its first row's head rh0
            # (halves: a block past the batch is 2**24, whose BLOCK_M rows overflow int32)
            gl.static_assert(BLOCK_M % 2 == 0 and cfg.NUM_QUERIES_PER_KV % 2 == 0)
            rq0 = (q_block_local_idx * (BLOCK_M // 2)) // (cfg.NUM_QUERIES_PER_KV // 2)
            rh0 = (q_block_local_idx * (BLOCK_M // 2)) % (cfg.NUM_QUERIES_PER_KV // 2) * 2
        else:
            rq0 = q_block_local_idx * cfg.BLOCK_Q
            rh0 = 0
        if SEQ_EXT:
            seq_len_e = x_sl
            if WINDOW_DIRECT:
                rail_0_e = x_r0
                rail_1_e = x_r1
        elif SEQ_LOADS_EARLY:
            # the request's seq_len (and rail) loaded before the padded-row stores: after a store
            # they may alias, the compiler issues them as vector loads waited with vmcnt(0)
            seq_len_e = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
            if WINDOW_DIRECT:
                rail_0_e = gl.load(kv_indptr_ptr + seq_idx).to(gl.int32)
                rail_1_e = gl.load(kv_indptr_ptr + seq_idx + 1).to(gl.int32)
            if BLK0_ON and PAGED_TILE and NUM_SPLITS == 1:
                # the page of key tiles 0 and 1 (tile_start is 0 here): its id with the extent
                blk0_e = gl.load(block_tables_ptr + seq_idx * block_table_stride)

        if ZERO_PAD and ZERO_PAD_LATE:
            # after the request lookup's loads: the padded-row check's q_end load shares their
            # round trip instead of adding one before them
            if NUM_SPLITS == 1 or split_idx == 0:
                if SEQ_EXT:
                    _zero_padded_rows(
                        query_start_len_ptr, num_seqs, num_tokens, y_ptr, stride_y, output_ptr,
                        output_stride_0, output_stride_1, lse_ptr, stride_lse, WRITE_O,
                        NUM_QUERY_HEADS, HEAD_SIZE, cfg.BLOCK_Q, NUM_WARPS, 2 if SPLIT_MAJOR else 1, pos1,
                        PACK_M=BLOCK_M if ROW_PACK else 0,
                        q_end=x_qend,
                    )  # fmt: skip
                else:
                    _zero_padded_rows(
                        query_start_len_ptr, num_seqs, num_tokens, y_ptr, stride_y, output_ptr,
                        output_stride_0, output_stride_1, lse_ptr, stride_lse, WRITE_O,
                        NUM_QUERY_HEADS, HEAD_SIZE, cfg.BLOCK_Q, NUM_WARPS, 2 if SPLIT_MAJOR else 1, pos1,
                        PACK_M=BLOCK_M if ROW_PACK else 0,
                    )  # fmt: skip

        # Not needed when num programs is computed precisely
        if rq0 >= cur_batch_query_len:
            if XS > 1:
                # Inkling2 XS: a tail rank without a block: nothing for the combine
                if (xs_t >= 0) & (xs_piece == 0):
                    gl.store(xs_rec_ptr + xs_t, -1)
            return
        ls_b = 0
        ls_split = 0
        if LONG_SPLIT:
            # Inkling2 LONG_SPLIT (one request; _ua_split_combine_kernel decides alike): the
            # request's work w in keys (each block's last key summed); it splits when its longest
            # block (seq_len keys) is at most a CU's share w / CUS, at half that share
            ls_nb = (cur_batch_query_len + cfg.BLOCK_Q - 1) // cfg.BLOCK_Q
            ls_w = ls_nb * (seq_len_e - cur_batch_query_len) + (
                cfg.BLOCK_Q * ls_nb * (ls_nb + 1)
            ) // 2
            ls_ok = seq_len_e * LONG_SPLIT_CUS <= ls_w
            if LPT_ORDER:
                # a batch (longest-first order): it splits only with one request with blocks (a
                # graph batch's one real request), this program's
                ls_ok = ls_ok & ls_one_b
            ls_split = ls_ok.to(gl.int32)
            # the split point on a page boundary (split 1 starts a page: BLK0_EARLY's copy)
            LS_PER: gl.constexpr = BLOCK_SIZE // TILE_SIZE if BLOCK_SIZE > TILE_SIZE else 1
            ls_b = gl.where(
                ls_split != 0,
                ((ls_w // (LONG_SPLIT_CUS * TILE_SIZE)) * LONG_SPLIT_B100 // (100 * LS_PER))
                * LS_PER,
                1 << 30,
            )
            if (split_idx > 0) & (ls_split == 0):
                return
            if BLK0_ON and PAGED_TILE and SEQ_LOADS_EARLY:
                if split_idx != 0:
                    # split 1 starts at tile ls_b, the first of page ls_b / LS_PER
                    blk0_e = gl.load(
                        block_tables_ptr + seq_idx * block_table_stride + ls_b // LS_PER
                    )
        xs_on = 0
        xs_lo = 0
        xs_hi = 1 << 30
        if XS > 1:
            # Inkling2 XS: this block's key tiles as AttentionProgram.initialize carves them (the
            # staged extent on local layers); a tail block of XS_MIN_TILES or more runs as XS
            # pieces of whole pages, its partials in tail rows xs_t * BLOCK_Q + row for the combine
            gl.static_assert(SEQ_LOADS_EARLY and CAUSAL and NUM_SPLITS == 1 and not LONG_SPLIT)
            xs_sl = seq_len_e
            if WINDOW_DIRECT:
                xs_wn = gl.minimum(rail_1_e - rail_0_e, SLIDING_WINDOW - 1)
                xs_sl = (seq_len_e - cur_batch_query_len - xs_wn) % 8 + xs_wn + cur_batch_query_len
            xs_ctx = xs_sl - cur_batch_query_len
            xs_q0 = xs_ctx + rq0
            xs_msp = gl.maximum(
                1, gl.minimum(xs_q0 + (BLOCK_M - 1 + rh0) // cfg.NUM_QUERIES_PER_KV + 1, xs_sl)
            )
            xs_te = (xs_msp + TILE_SIZE - 1) // TILE_SIZE
            xs_ts = 0
            if SLIDING_WINDOW > 0:
                xs_ts = gl.maximum(0, (xs_q0 - SLIDING_WINDOW + 1) // TILE_SIZE)
            xs_on = ((xs_t >= 0) & (xs_te - xs_ts >= XS_MIN)).to(gl.int32)
            if (xs_t >= 0) & (xs_piece == 0):
                xs_rows = gl.minimum(
                    cur_batch_query_len - rq0, XSR
                )
                xs_tok0 = cur_batch_in_all_start_index + rq0
                if ROW_PACK:
                    # (a packed block: its first row's head too)
                    gl.store(xs_rec_ptr + xs_t, gl.where(xs_on != 0, (xs_tok0 * 8 + rh0) * 32 + xs_rows, -1))
                else:
                    gl.store(xs_rec_ptr + xs_t, gl.where(xs_on != 0, xs_tok0 * 32 + xs_rows, -1))
            if (xs_piece > 0) & (xs_on == 0):
                return
            XS_PER: gl.constexpr = BLOCK_SIZE // TILE_SIZE if BLOCK_SIZE > TILE_SIZE else 1
            # (XS_EXTRA: the last piece's near tiles cost more: the others take XS_EXTRA tiles of its share)
            xs_tps = ((xs_te - xs_ts + XS_EXTRA + XS_P - 1) // XS_P + XS_PER - 1) // XS_PER * XS_PER
            xs_lo = gl.where(xs_on != 0, xs_ts + xs_piece * xs_tps, 0)
            xs_hi = gl.where(xs_on != 0, xs_lo + xs_tps, 1 << 30)
            if BLK0_ON and PAGED_TILE:
                if xs_piece > 0:
                    # a piece starts at tile xs_lo, the first of page xs_lo / XS_PER
                    blk0_e = gl.load(
                        block_tables_ptr + seq_idx * block_table_stride
                        + gl.minimum(xs_lo, xs_te - 1) // XS_PER
                    )
    else:
        # Decode fast path: one program per sequence, no binary search
        seq_idx = q_block_global_idx
        q_block_local_idx: gl.int32 = 0
        rq0 = 0
        rh0 = 0
        cur_batch_query_len: gl.int32 = 1
        cur_batch_in_all_start_index: gl.int32 = q_block_global_idx

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.q_layout))
    offs_d = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.q_layout))
    query_pos = rq0 + (offs_m + rh0) // cfg.NUM_QUERIES_PER_KV

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = (
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m + rh0) % cfg.NUM_QUERIES_PER_KV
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
    if SINK_EARLY and NUM_SPLITS == 1:
        # Inkling2 epilogue's sink logit, one per row (1 VGPR across the key loop), loaded with q
        # so the epilogue never waits for it; rows past the request read its last token (never
        # stored)
        offs_m_s = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
        sink_e = gl.load(
            tsink_ptr
            + (
                cur_batch_in_all_start_index
                + gl.minimum(
                    rq0 + (offs_m_s + rh0) // cfg.NUM_QUERIES_PER_KV,
                    cur_batch_query_len - 1,
                )
            ).to(gl.int64)
            * stride_tsink
            + gl.minimum(
                kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m_s + rh0) % cfg.NUM_QUERIES_PER_KV,
                NUM_QUERY_HEADS - 1,
            )
        ).to(gl.float32)
    if GATE_EARLY and GATE_COALESCED and NUM_SPLITS == 1:
        # Inkling2 epilogue's gate tile (bf16, whole-row 16-byte runs: 32 VGPRs across the key
        # loop) loaded with q, so the epilogue does not wait for its round trip
        gbl_e: gl.constexpr = gl.BlockedLayout(
            [BLOCK_M // (NUM_WARPS * (512 // HEAD_SIZE)), 8],
            [512 // HEAD_SIZE, HEAD_SIZE // 8],
            [NUM_WARPS, 1],
            [1, 0],
        )
        mb_e = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, gbl_e))
        db_e = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, gbl_e))
        gate_b_e = gl.load(
            gate_ptr
            + (
                (
                    cur_batch_in_all_start_index
                    + gl.minimum(
                        rq0 + (mb_e + rh0) // cfg.NUM_QUERIES_PER_KV,
                        cur_batch_query_len - 1,
                    )
                ).to(gl.int64)
                * stride_gate
            )[:, None]
            + (
                gl.minimum(
                    kv_head_idx * cfg.NUM_QUERIES_PER_KV + (mb_e + rh0) % cfg.NUM_QUERIES_PER_KV,
                    NUM_QUERY_HEADS - 1,
                )
                * HEAD_SIZE
            )[:, None]
            + db_e[None, :]
        )
    if GATE_LDS and GATE_COALESCED and NUM_SPLITS == 1:
        # Inkling2 epilogue's gate tile copied to shared memory (async, its own commit group,
        # issued before the key loop's first copies) and read back in the epilogue: no
        # registers held across the loop, no global round trip at the end
        gcp: gl.constexpr = gl.BlockedLayout(
            [1, 8], [512 // HEAD_SIZE, HEAD_SIZE // 8], [NUM_WARPS, 1], [1, 0]
        )
        mg_e = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, gcp))
        dg_e = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, gcp))
        gate_smem = gl.allocate_shared_memory(
            gate_ptr.dtype.element_ty,
            [BLOCK_M, HEAD_SIZE],
            layout=gl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=1, order=[1, 0]),
        )
        # the request's first token as the (uniform) base, the tile's offsets 32-bit
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            gate_smem,
            gate_ptr + cur_batch_in_all_start_index.to(gl.int64) * stride_gate,
            (
                gl.minimum(
                    rq0 + (mg_e + rh0) // cfg.NUM_QUERIES_PER_KV,
                    cur_batch_query_len - 1,
                )
                * stride_gate
                + gl.minimum(
                    kv_head_idx * cfg.NUM_QUERIES_PER_KV + (mg_e + rh0) % cfg.NUM_QUERIES_PER_KV,
                    NUM_QUERY_HEADS - 1,
                )
                * HEAD_SIZE
            )[:, None]
            + dg_e[None, :],
        )
        gl.amd.cdna4.async_copy.commit_group()

    if WINDOW_DIRECT:
        # the staged order's extent (inkling2_ua_hip._request_extent): the rail's last
        # SLIDING_WINDOW - 1 keys behind 0-7 pad rows, then the extend
        if SEQ_LOADS_EARLY and not ALL_DECODE:
            rail_0 = rail_0_e
            rail_n = rail_1_e - rail_0
            seq_len_abs = seq_len_e
        else:
            rail_0 = gl.load(kv_indptr_ptr + seq_idx).to(gl.int32)
            rail_n = gl.load(kv_indptr_ptr + seq_idx + 1).to(gl.int32) - rail_0
            seq_len_abs = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
        win_n = gl.minimum(rail_n, SLIDING_WINDOW - 1)
        win_pad = (seq_len_abs - cur_batch_query_len - win_n) % 8
        seq_len = win_pad + win_n + cur_batch_query_len
    elif SEQ_LOADS_EARLY and not ALL_DECODE:
        seq_len = seq_len_e
    else:
        seq_len = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
    context_len = seq_len - cur_batch_query_len
    block_tables_ptr_shifted = block_tables_ptr + seq_idx * block_table_stride
    if CAUSAL:
        max_seq_prefix_len = (
            context_len
            + rq0
            + (BLOCK_M - 1 + rh0) // cfg.NUM_QUERIES_PER_KV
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
        LONG_SPLIT=LONG_SPLIT,
        ls_b=ls_b,
        XS=XS,
        xs_lo=xs_lo,
        xs_hi=xs_hi,
        SPLIT_FIT=SPLIT_FIT,
        rq0=rq0,
        rh0=rh0,
    )

    # the partials' split count (LONG_SPLIT: 2, on a grid of NUM_SPLITS 1 programs per split)
    NS_P: gl.constexpr = 2 if LONG_SPLIT else (XS if XS > 1 else NUM_SPLITS)
    p_split = split_idx
    p_start = cur_batch_in_all_start_index
    if XS > 1:
        # Inkling2 XS: a piece's partials in its tail rows
        p_split = xs_piece
        p_start = xs_t * XSR - rq0
    if (NUM_SPLITS > 1 or LONG_SPLIT or XS > 1) and pgm.tile_start >= pgm.tile_end:
        # past this block's causal or window edge, but reduce_segments still
        # reads it (Inkling2: so does the combine, past the sequence too)
        if True:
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
                    + (offs_m_pv + rh0) % cfg.NUM_QUERIES_PER_KV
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
                p_split,
                q_block_local_idx,
                p_start,
                kv_head_idx,
                cur_batch_query_len,
                NS_P,
                USE_SINKS,
                rq0=rq0,
                rh0=rh0,
                ROWQ=ROWQ,
            )
        return

    # TILE_SIZE == BLOCK_SIZE: one page per tile (fast path). Otherwise gather
    # Inkling2 PAGED_TILE: a page of whole tiles (BLOCK_SIZE a multiple of TILE_SIZE) also takes
    # the page path, one uniform block id per tile instead of a per-token gather
    if TILE_SIZE == BLOCK_SIZE or (PAGED_TILE and BLOCK_SIZE % TILE_SIZE == 0):
        KVLoader: gl.constexpr = AsyncKVLoader
    else:
        KVLoader: gl.constexpr = AsyncGatherKVLoader

    if WINDOW_DIRECT:
        win_hi = win_pad + win_n
        kv_loader = AsyncWindowKVLoader.initialize(
            cfg,
            key_cache_ptr,
            value_cache_ptr,
            kv_indices_ptr + (rail_0 + rail_n - win_hi),
            kv_head_idx,
            win_pad,
            win_hi,
            seq_len,
            k_ext_delta.to(gl.int64)
            + (cur_batch_in_all_start_index - win_hi).to(gl.int64) * stride_k_ext,
            v_ext_delta.to(gl.int64)
            + (cur_batch_in_all_start_index - win_hi).to(gl.int64) * stride_v_ext,
            stride_k_ext,
            stride_v_ext,
        )
    else:
        kv_loader = KVLoader.initialize(
            cfg,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr_shifted,
            block_table_stride,
            kv_head_idx,
            num_blocks,
            REMOVE_INDIRECT_ACCESS,
            # the in-register-bias global variant (REG_G below)
            PAGE_NOP=FOLD_REG_GLOBAL and SLIDING_WINDOW == 0
            and (not LPT_ORDER or (FOLD_REG_LPT and REG_G_LPT))
            and NUM_SPLITS == 1 and not USE_LOAD_BUFFER_OP,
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
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m_pv + rh0) % cfg.NUM_QUERIES_PER_KV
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
    qpos_qk = rq0 + (offs_m_qk + rh0) // cfg.NUM_QUERIES_PER_KV
    head_qk = kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m_qk + rh0) % cfg.NUM_QUERIES_PER_KV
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
    # first key tile inside every row's window (rows up to BLOCK_M - 1, past the request too):
    # its keys are >= the last row's position - (SLIDING_WINDOW - 1)
    j_win = (
        gl.maximum(
            context_len
            + rq0
            + (BLOCK_M - 1 + rh0) // cfg.NUM_QUERIES_PER_KV
            - SLIDING_WINDOW
            + TILE_SIZE,
            0,
        )
        // TILE_SIZE
    )
    # Inkling2 GATE_LAST: the gate tile's arguments for the peeled last key tile (unsplit
    # longest-first batches: measured faster there, slower on single-request launches)
    GL_ON: gl.constexpr = (
        GATE_LAST and GATE_COALESCED and NUM_SPLITS == 1 and not GATE_EARLY and not GATE_LDS
        and (LPT_ORDER or (GATE_LAST_SINGLE and SLIDING_WINDOW > 0))
        # (local batches of 5-8 requests keep only the constant strides: measured faster)
        and not (SLIDING_WINDOW > 0 and BS_P2 == 8)
    )
    gate_args = None
    gate_l = 0
    if GL_ON:
        gate_args = (
            gate_ptr, cur_batch_in_all_start_index, rq0, rh0, cur_batch_query_len,
            kv_head_idx, stride_gate,
        )  # fmt: skip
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
            TILE_SIZE + cfg.BLOCK_Q <= GU // 2 + GU // 4,
            "G's computed columns must cover the tile's skewed distances",
        )
        # _fold_load_w's clamped loads on windowed layers rely on every distance a window keeps
        # being below REL_E
        gl.static_assert(SLIDING_WINDOW <= REL_E, "the window must fit the bias extent")
        gmfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[32, 32, 16],
            transposed=True,
            warps_per_cta=[NUM_WARPS, 1],
        )
        # Inkling2: r loaded straight in the MFMA A-operand layout (a lane's 8 d_rel values are
        # 16 contiguous bytes), so r_a's convert_layout below is trivial (no LDS round trip);
        # not with the per-token gather loader (small-pool _exact), where it measured slower
        if (WINDOW_DIRECT and R_A_DIRECT) or (not WINDOW_DIRECT and (
            TILE_SIZE == BLOCK_SIZE or (PAGED_TILE and BLOCK_SIZE % TILE_SIZE == 0)
        )):
            blk_r: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=gmfma, k_width=8)
        else:
            blk_r: gl.constexpr = gl.BlockedLayout(
                [1, 8], [64 // (D_REL // 8), D_REL // 8], [NUM_WARPS, 1], [1, 0]
            )
        mr = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blk_r))
        qpos_r = gl.minimum(
            rq0 + (mr + rh0) // cfg.NUM_QUERIES_PER_KV,
            cur_batch_query_len - 1,
        )
        head_r = gl.minimum(
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + (mr + rh0) % cfg.NUM_QUERIES_PER_KV,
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
        g_base0 = context_len + rq0 - (TILE_SIZE - 1)
        mg = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.qk_layout))
        cg = gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, cfg.qk_layout))
        g_idx = ((mg + rh0) // cfg.NUM_QUERIES_PER_KV)[:, None] + (TILE_SIZE - 1) - cg[None, :]
        # windowed layers, one buffer: G of tile j + 1 is stored after tile j's PV, behind the
        # barrier that orders it after tile j's gather, and read after the next iteration's
        # barrier; a fixed buffer keeps the gather's addresses loop-invariant (measured slower on
        # global layers, which keep two)
        # global layers keep two G buffers unless G_SINGLE: the membar barrier that fences the
        # store after the gather is in their loop either way (it cannot tell the buffers apart)
        G_BUFS: gl.constexpr = 1 if (SLIDING_WINDOW > 0 or G_SINGLE) else 2
        # global layers on the in-register bias: single-request, unsplit, > 2 GB pool launches
        # only (faster there; slower on batched short extends, split-KV and _exact)
        REG_G: gl.constexpr = (
            FOLD_REG_GLOBAL and SLIDING_WINDOW == 0
            and (not LPT_ORDER or (FOLD_REG_LPT and REG_G_LPT))
            and NUM_SPLITS == 1 and not USE_LOAD_BUFFER_OP
        )
        if FOLD_REG and (SLIDING_WINDOW > 0 or REG_G):
            # r as the batched MFMA's A operand: [warp, row of the warp, d_rel], and each row's
            # token slot within its warp's rows (the B operand of slot s is per warp)
            g3: gl.constexpr = gl.amd.AMDMFMALayout(
                version=4,
                instr_shape=[32, 32, 16],
                transposed=True,
                warps_per_cta=[NUM_WARPS, 1, 1],
            )
            a3_l: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=g3, k_width=8)
            RW: gl.constexpr = BLOCK_M // NUM_WARPS
            ib3 = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, a3_l)))
            im3 = gl.arange(0, RW, layout=gl.SliceLayout(0, gl.SliceLayout(2, a3_l)))
            ik3 = gl.arange(0, D_REL, layout=gl.SliceLayout(0, gl.SliceLayout(1, a3_l)))
            m3 = ib3[:, None] * RW + im3[None, :]
            qpos3 = gl.minimum(
                rq0 + (m3 + rh0) // cfg.NUM_QUERIES_PER_KV,
                cur_batch_query_len - 1,
            )
            head3 = gl.minimum(
                kv_head_idx * cfg.NUM_QUERIES_PER_KV + (m3 + rh0) % cfg.NUM_QUERIES_PER_KV,
                NUM_QUERY_HEADS - 1,
            )
            r3 = gl.load(
                r_ptr
                + (
                    (cur_batch_in_all_start_index + qpos3).to(gl.int64) * stride_r_t
                    + head3 * stride_r_h
                )[:, :, None]
                + ik3[None, None, :]
            )
            s3 = (
                (m3 + rh0) // cfg.NUM_QUERIES_PER_KV - (ib3[:, None] * RW + rh0) // cfg.NUM_QUERIES_PER_KV
            )[:, :, None]
            if FOLD_PREMASK:
                zr3 = gl.zeros_like(r3)
                s3 = (
                    gl.where(s3 == 0, r3, zr3),
                    gl.where(s3 == 1, r3, zr3),
                    gl.where(s3 == 2, r3, zr3),
                    gl.where(s3 == 3, r3, zr3),
                    gl.where(s3 == 4, r3, zr3),
                    gl.where(s3 == 5, r3, zr3),
                )
            if FOLD_STAGE and SLIDING_WINDOW > 0:
                # per warp: TILE_SIZE + 5 rows of proj^T, padded to whole 32-row copies
                w_smem = gl.allocate_shared_memory(
                    gl.bfloat16,
                    [2, NUM_WARPS, 2 * TILE_SIZE, D_REL],
                    layout=gl.SwizzledSharedLayout(
                        vec=1, per_phase=1, max_phase=1, order=[2, 1, 0]
                    ),
                )
            else:
                w_smem = 0
            blk0_r = None
            if REG_G and SEQ_LOADS_EARLY and BLK0_ON and PAGED_TILE and NUM_SPLITS == 1:
                blk0_r = blk0_e
            res = attention_loop_standard(
                pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, w_smem,
                True, 0, wt_ptr, g_base0, 0, REL_E,
                gl.maximum((context_len + rq0 - REL_E + 1) // TILE_SIZE, 0),
                j_win, r3, s3,
                # thirds measured faster on the direct window loader, slower on the staged one
                FOLD_SPLIT3 and (WINDOW_DIRECT or STAGED_THIRDS or (REG_G and REG_G_THIRDS)),
                blk0=blk0_r,
                # interior late thirds: faster on whole extends, slower on split-KV programs
                INNER_LATE=NUM_SPLITS == 1,
                # interior top third: the staged variant only (slower on the direct one)
                INNER_TOP=STAGED_THIRDS and not WINDOW_DIRECT,
                REG_GLOBAL=REG_G,
                gate_args=gate_args,
                # (short extends, many splits: their programs start in the rail; elsewhere the
                # paired lookups measured slower)
                PAIR_IDS=WINDOW_DIRECT and RAIL_PAIR and NUM_SPLITS >= RAIL_PAIR_MIN_SPLITS,
                NEAR_HILO=XS_HILO, hl=xs_on, rh0=rh0,
            )  # fmt: skip
            M = res[0]
            L = res[1]
            acc = res[2]
            if GL_ON:
                gate_l = res[3]
        else:
            g_smem = gl.allocate_shared_memory(
                gl.bfloat16,
                [G_BUFS, BLOCK_M, GU],
                # swizzled: unswizzled G stores cost ~0.10 ms per 2x8K layer (MI350X)
                layout=gl.SwizzledSharedLayout(
                    vec=4, per_phase=1, max_phase=G_PHASES, order=[1, 0]
                ),
            )
            blk0_arg = None
            if SEQ_LOADS_EARLY and BLK0_ON and PAGED_TILE and NUM_SPLITS == 1:
                blk0_arg = blk0_e
            res = attention_loop_standard(
                pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, g_smem,
                True, r_a, wt_ptr, g_base0, g_idx, REL_E,
                gl.maximum((context_len + rq0 - REL_E + 1) // TILE_SIZE, 0),
                j_win, blk0=blk0_arg, gate_args=gate_args,
                # FAR_W_LATE where it measured faster: split and non-graph batch launches (on
                # the 16-slot graph batches, with the peeled-tile gate load, it measured slower)
                W_LATE=(NUM_SPLITS > 1) or (BS_P2 < 16),
                NEAR_HILO=XS_HILO, hl=xs_on, rh0=rh0,
            )  # fmt: skip
            M = res[0]
            L = res[1]
            acc = res[2]
            if GL_ON:
                gate_l = res[3]
    else:
        bias_smem = gl.allocate_shared_memory(
            rel_bias_ptr.type.element_ty,
            [2, BLOCK_M, TILE_SIZE],
            layout=gl.SwizzledSharedLayout(
                vec=8, per_phase=1, max_phase=8, order=[1, 0]
            ),
        )
        res = attention_loop_standard(
            pgm, kv_loader, q, M, L, acc, rel_bias_ptr, b_row, b_key0, b_pos, b_ok, b_scale, bias_smem,
            False, 0, wt_ptr, 0, 0, REL_E, 0, j_win, gate_args=gate_args, NEAR_HILO=XS_HILO, hl=xs_on, rh0=rh0,
        )  # fmt: skip
        M = res[0]
        L = res[1]
        acc = res[2]
        if GL_ON:
            gate_l = res[3]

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
            rq0=rq0,
            rh0=rh0,
            ROWQ=ROWQ,
        )
        return
    if XS > 1:
        if xs_on != 0:
            # Inkling2 XS: a tail block's piece: its partials (the combine merges, then the epilogue)
            pgm.store_partial(
                M, L, acc, partial_m_ptr, partial_l_ptr, partial_acc_ptr, p_split,
                q_block_local_idx, p_start, kv_head_idx, cur_batch_query_len, NS_P,
                rq0=rq0, rh0=rh0, ROWQ=ROWQ,
            )  # fmt: skip
            return
    if LONG_SPLIT:
        if ls_split != 0:
            # a split launch: this split's partials (the combine merges both, then the epilogue)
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
                NS_P,
                rq0=rq0,
                rh0=rh0,
                ROWQ=ROWQ,
            )
            return

    # Inkling2 epilogue: o * sigmoid(gate) * sigmoid(lse - sink) (gate_sink's math), per token and
    # head; M is the raw row max (no-sink path), so lse = (M * SM_scale + log2 L) * ln 2
    offs_m_o = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
    offs_d_o = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
    qpos_o = rq0 + (offs_m_o + rh0) // cfg.NUM_QUERIES_PER_KV
    head_o = kv_head_idx * cfg.NUM_QUERIES_PER_KV + (offs_m_o + rh0) % cfg.NUM_QUERIES_PER_KV
    # BLOCK_M rows past BLOCK_Q * NUM_QUERIES_PER_KV repeat the next block's first token, which
    # that block also writes; storing them here too races two accumulation orders
    ok_o = (
        (qpos_o < cur_batch_query_len)
        & (head_o < NUM_QUERY_HEADS)
        & ((offs_m_o + rh0) // cfg.NUM_QUERIES_PER_KV < ROWQ)
    )
    tok_o = (cur_batch_in_all_start_index + qpos_o).to(gl.int64)
    has_keys = L > 0.0
    L_safe = gl.where(has_keys, L, 1.0)
    if FAST_DIV:
        # acc / L with one refined reciprocal per row: the same bits as the IEEE divide (L in
        # [1, keys]; acc 0 gives +0 as the divide does)
        out = _div_ieee_tail(acc, L_safe[:, None], _rcp_ieee_seed(L_safe)[:, None])
    else:
        out = acc / L_safe[:, None]
    lse = gl.where(
        has_keys,
        # fl(M s), the last tile's reference (a fused M s + log2 L misses it by its rounding)
        (gl.fma(M, pgm.SM_scale, 0.0) + gl.log2(L_safe)) * 0.6931471805599453,
        float("-inf"),
    )
    cols = head_o[:, None] * HEAD_SIZE + offs_d_o[None, :]
    if GATE_COALESCED:
        # the gate rows in 16-byte runs, a warp over 4 whole rows per load (the MFMA layout
        # reads 16 bytes of 32 rows per load: 8x the cache-line requests), then moved to the
        # accumulator layout; each warp keeps its own 32 rows. Rows past the request read its
        # last token (unmasked, never stored)
        gbl: gl.constexpr = gl.BlockedLayout(
            [BLOCK_M // (NUM_WARPS * (512 // HEAD_SIZE)), 8],
            [512 // HEAD_SIZE, HEAD_SIZE // 8],
            [NUM_WARPS, 1],
            [1, 0],
        )
        mb = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, gbl))
        db = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, gbl))
        qpos_b = gl.minimum(
            rq0 + (mb + rh0) // cfg.NUM_QUERIES_PER_KV,
            cur_batch_query_len - 1,
        )
        head_b = gl.minimum(
            kv_head_idx * cfg.NUM_QUERIES_PER_KV + (mb + rh0) % cfg.NUM_QUERIES_PER_KV,
            NUM_QUERY_HEADS - 1,
        )
        if GL_ON:
            gate_b = gate_l
        elif GATE_EARLY and NUM_SPLITS == 1:
            gate_b = gate_b_e
        elif GATE_LDS and NUM_SPLITS == 1:
            # every wave's copies landed (wait), then visible to the other waves (barrier)
            gl.amd.cdna4.async_copy.wait_group(0)
            gl.barrier()
            gate_b = gate_smem.load(layout=gbl)
        else:
            gate_b = gl.load(
                gate_ptr
                + ((cur_batch_in_all_start_index + qpos_b).to(gl.int64) * stride_gate)[:, None]
                + (head_b * HEAD_SIZE)[:, None]
                + db[None, :]
            )
        gate = gl.convert_layout(gate_b, cfg.pv_layout).to(gl.float32)
    else:
        gate = gl.load(
            gate_ptr + tok_o[:, None] * stride_gate + cols, mask=ok_o[:, None], other=0.0
        ).to(gl.float32)
    if SINK_EARLY and NUM_SPLITS == 1:
        sink = sink_e
    else:
        sink = gl.load(tsink_ptr + tok_o * stride_tsink + head_o, mask=ok_o, other=0.0).to(
            gl.float32
        )
    if FAST_DIV:
        # sigmoid(gate) = 1 / (exp2(-gate log2 e) + 1) as the IEEE divide rounds it; the
        # denominator is >= 1, clamped below inf (gate < -88: ~0 instead of 0, never NaN)
        den = gl.minimum(gl.exp2(-gate * 1.4426950408889634) + 1.0, 3.0e38)
        y1 = _rcp_ieee_seed(den)
        y = out * _div_ieee_tail(1.0, den, y1)
    else:
        y = out * (1.0 / (gl.exp2(-gate * 1.4426950408889634) + 1.0))
    y = y * (1.0 / (gl.exp2(-(lse - sink) * 1.4426950408889634) + 1.0))[:, None]
    if GATE_COALESCED and Y_COALESCED:
        # y stored as the gate was loaded: whole-row 16-byte runs (8x fewer cache-line
        # requests than the MFMA layout's stores, which back up the next program's loads)
        qpos_y = rq0 + (mb + rh0) // cfg.NUM_QUERIES_PER_KV
        ok_y = (
            (qpos_y < cur_batch_query_len)
            & (kv_head_idx * cfg.NUM_QUERIES_PER_KV + (mb + rh0) % cfg.NUM_QUERIES_PER_KV < NUM_QUERY_HEADS)
            & ((mb + rh0) // cfg.NUM_QUERIES_PER_KV < ROWQ)
        )
        gl.store(
            y_ptr
            + ((cur_batch_in_all_start_index + qpos_b).to(gl.int64) * stride_y)[:, None]
            + (head_b * HEAD_SIZE)[:, None]
            + db[None, :],
            gl.convert_layout(y.to(y_ptr.dtype.element_ty), gbl),
            mask=ok_y[:, None],
            cache_modifier=Y_STORE_CACHE,
        )
    else:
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


@gluon.jit(do_not_specialize=["num_blocks", "n_pid1", "n_cu"])
def _ua_persistent_kernel(
    # _unified_attention_gluon_kernel's parameters
    query_start_len_ptr,
    seq_lens_ptr,
    num_seqs: tl.int32,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    output_ptr,
    block_tables_ptr,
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
    LPT_ORDER: gl.constexpr = False,
    BS_P2: gl.constexpr = 1,
    num_tokens=0,
    ZERO_PAD: gl.constexpr = False,
    WINDOW_DIRECT: gl.constexpr = False,
    kv_indptr_ptr=None,
    kv_indices_ptr=None,
    k_ext_delta=0,
    v_ext_delta=0,
    stride_k_ext=0,
    stride_v_ext=0,
    PAGED_TILE: gl.constexpr = False,
    FAST_DIV: gl.constexpr = True,
    GATE_COALESCED: gl.constexpr = True,
    Y_COALESCED: gl.constexpr = True,
    LPT_PAR: gl.constexpr = True,
    R_A_DIRECT: gl.constexpr = True,
    SINK_EARLY: gl.constexpr = True,
    Y_STORE_CACHE: gl.constexpr = ".cs",
    ZERO_PAD_LATE: gl.constexpr = False,
    LPT_EXACT: gl.constexpr = False,
    SPLIT_MAJOR: gl.constexpr = False,
    ROUND_REV: gl.constexpr = False,
    LONG_SPLIT: gl.constexpr = False,
    CONST_STRIDES: gl.constexpr = False,
    Q_S0_C: gl.constexpr = 0,
    Q_S1_C: gl.constexpr = 0,
    GATE_S_C: gl.constexpr = 0,
    TSINK_S_C: gl.constexpr = 0,
    Y_S_C: gl.constexpr = 0,
    R_ST_C: gl.constexpr = 0,
    R_SH_C: gl.constexpr = 0,
    CONST_COUNTS: gl.constexpr = False,
    NT_C: gl.constexpr = 0,
    # the launcher's REG_G_LPT: the in-register bias, as on the launch this one replaces
    REG_G_LPT: gl.constexpr = False,
    # ... and its ROW_PACK
    ROW_PACK: gl.constexpr = False,
    n_pid1=0,
    n_cu=0,
):
    """Inkling2 persistent launch (sglang PR #56755): grid (heads, n_cu + E), one program per compute
    unit. Program c < n_cu runs rank-major positions c, n_cu + (c + n_cu/2) % n_cu and 2 n_cu + rho(c)
    (rho a permutation that makes the three blocks' costs sum about equally on every c: a causal
    block's cost falls linearly with its rank); the E programs past n_cu one position each from
    3 n_cu on (the lightest). n_pid1: the positions. Unrolled: a loop over the blocks keeps the
    block prologue's loop-invariant values live across every block (+126 VGPRs on Triton 3.8)."""
    c = gl.program_id(1)
    half = n_cu // 2
    lo = (c < half).to(gl.int32)
    _unified_attention_gluon_kernel(
        query_start_len_ptr=query_start_len_ptr, seq_lens_ptr=seq_lens_ptr, num_seqs=num_seqs,
        query_ptr=query_ptr, key_cache_ptr=key_cache_ptr, value_cache_ptr=value_cache_ptr,
        sink_ptr=sink_ptr, output_ptr=output_ptr, block_tables_ptr=block_tables_ptr,
        query_stride_0=query_stride_0, query_stride_1=query_stride_1,
        output_stride_0=output_stride_0, output_stride_1=output_stride_1,
        k_descale_ptr=k_descale_ptr, v_descale_ptr=v_descale_ptr, q_descale_ptr=q_descale_ptr,
        out_scale_ptr=out_scale_ptr, USE_SINKS=USE_SINKS, SLIDING_WINDOW=SLIDING_WINDOW,
        num_blocks=num_blocks, stride_k_cache_0=stride_k_cache_0,
        stride_k_cache_1=stride_k_cache_1, stride_k_cache_2=stride_k_cache_2,
        stride_k_cache_3=stride_k_cache_3, stride_v_cache_0=stride_v_cache_0,
        stride_v_cache_1=stride_v_cache_1, stride_v_cache_2=stride_v_cache_2,
        stride_v_cache_3=stride_v_cache_3, block_table_stride=block_table_stride, SCALE=SCALE,
        SOFTCAP=SOFTCAP, NUM_QUERY_HEADS=NUM_QUERY_HEADS, NUM_KV_HEADS=NUM_KV_HEADS,
        BLOCK_SIZE=BLOCK_SIZE, TILE_SIZE=TILE_SIZE, HEAD_SIZE=HEAD_SIZE, BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M, ARCH_NAME=ARCH_NAME, USE_LOAD_BUFFER_OP=USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP=USE_STORE_BUFFER_OP, ALL_DECODE=ALL_DECODE, FP8_MIN=FP8_MIN,
        FP8_MAX=FP8_MAX, CAUSAL=CAUSAL, REMOVE_INDIRECT_ACCESS=REMOVE_INDIRECT_ACCESS,
        NUM_BUFFERS=NUM_BUFFERS, MFMA_DIM=MFMA_DIM, USE_SOFTCAP=USE_SOFTCAP,
        SHUFFLED_KV_CACHE=SHUFFLED_KV_CACHE, KV_SHUFFLE_WIDTH=KV_SHUFFLE_WIDTH,
        NUM_SPLITS=NUM_SPLITS, partial_m_ptr=partial_m_ptr, partial_l_ptr=partial_l_ptr,
        partial_acc_ptr=partial_acc_ptr, rel_bias_ptr=rel_bias_ptr, stride_rb_t=stride_rb_t,
        stride_rb_h=stride_rb_h, E_PAD=E_PAD, gate_ptr=gate_ptr, stride_gate=stride_gate,
        tsink_ptr=tsink_ptr, stride_tsink=stride_tsink, y_ptr=y_ptr, stride_y=stride_y,
        lse_ptr=lse_ptr, stride_lse=stride_lse, WRITE_O=WRITE_O, FOLD=FOLD, r_ptr=r_ptr,
        stride_r_t=stride_r_t, stride_r_h=stride_r_h, wt_ptr=wt_ptr, D_REL=D_REL, REL_E=REL_E,
        LPT_ORDER=LPT_ORDER, BS_P2=BS_P2, num_tokens=num_tokens, ZERO_PAD=ZERO_PAD,
        WINDOW_DIRECT=WINDOW_DIRECT, kv_indptr_ptr=kv_indptr_ptr, kv_indices_ptr=kv_indices_ptr,
        k_ext_delta=k_ext_delta, v_ext_delta=v_ext_delta, stride_k_ext=stride_k_ext,
        stride_v_ext=stride_v_ext, PAGED_TILE=PAGED_TILE, FAST_DIV=FAST_DIV,
        GATE_COALESCED=GATE_COALESCED, Y_COALESCED=Y_COALESCED, LPT_PAR=LPT_PAR,
        R_A_DIRECT=R_A_DIRECT, SINK_EARLY=SINK_EARLY, Y_STORE_CACHE=Y_STORE_CACHE,
        ZERO_PAD_LATE=ZERO_PAD_LATE, LPT_EXACT=LPT_EXACT, SPLIT_MAJOR=SPLIT_MAJOR,
        ROUND_REV=ROUND_REV, LONG_SPLIT=LONG_SPLIT, CONST_STRIDES=CONST_STRIDES, Q_S0_C=Q_S0_C,
        Q_S1_C=Q_S1_C, GATE_S_C=GATE_S_C, TSINK_S_C=TSINK_S_C, Y_S_C=Y_S_C, R_ST_C=R_ST_C,
        R_SH_C=R_SH_C, CONST_COUNTS=CONST_COUNTS, NT_C=NT_C, REG_G_LPT=REG_G_LPT, ROW_PACK=ROW_PACK,
        pid1=(gl.where(c < n_cu, c, 2 * n_cu + c), n_pid1),
    )  # fmt: skip
    if c < n_cu:
        # the last block's waves may still read its K/V and bias buffers (PR #56755 fee20260)
        _barrier()
        _unified_attention_gluon_kernel(
            query_start_len_ptr=query_start_len_ptr, seq_lens_ptr=seq_lens_ptr, num_seqs=num_seqs,
            query_ptr=query_ptr, key_cache_ptr=key_cache_ptr, value_cache_ptr=value_cache_ptr,
            sink_ptr=sink_ptr, output_ptr=output_ptr, block_tables_ptr=block_tables_ptr,
            query_stride_0=query_stride_0, query_stride_1=query_stride_1,
            output_stride_0=output_stride_0, output_stride_1=output_stride_1,
            k_descale_ptr=k_descale_ptr, v_descale_ptr=v_descale_ptr, q_descale_ptr=q_descale_ptr,
            out_scale_ptr=out_scale_ptr, USE_SINKS=USE_SINKS, SLIDING_WINDOW=SLIDING_WINDOW,
            num_blocks=num_blocks, stride_k_cache_0=stride_k_cache_0,
            stride_k_cache_1=stride_k_cache_1, stride_k_cache_2=stride_k_cache_2,
            stride_k_cache_3=stride_k_cache_3, stride_v_cache_0=stride_v_cache_0,
            stride_v_cache_1=stride_v_cache_1, stride_v_cache_2=stride_v_cache_2,
            stride_v_cache_3=stride_v_cache_3, block_table_stride=block_table_stride, SCALE=SCALE,
            SOFTCAP=SOFTCAP, NUM_QUERY_HEADS=NUM_QUERY_HEADS, NUM_KV_HEADS=NUM_KV_HEADS,
            BLOCK_SIZE=BLOCK_SIZE, TILE_SIZE=TILE_SIZE, HEAD_SIZE=HEAD_SIZE, BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M, ARCH_NAME=ARCH_NAME, USE_LOAD_BUFFER_OP=USE_LOAD_BUFFER_OP,
            USE_STORE_BUFFER_OP=USE_STORE_BUFFER_OP, ALL_DECODE=ALL_DECODE, FP8_MIN=FP8_MIN,
            FP8_MAX=FP8_MAX, CAUSAL=CAUSAL, REMOVE_INDIRECT_ACCESS=REMOVE_INDIRECT_ACCESS,
            NUM_BUFFERS=NUM_BUFFERS, MFMA_DIM=MFMA_DIM, USE_SOFTCAP=USE_SOFTCAP,
            SHUFFLED_KV_CACHE=SHUFFLED_KV_CACHE, KV_SHUFFLE_WIDTH=KV_SHUFFLE_WIDTH,
            NUM_SPLITS=NUM_SPLITS, partial_m_ptr=partial_m_ptr, partial_l_ptr=partial_l_ptr,
            partial_acc_ptr=partial_acc_ptr, rel_bias_ptr=rel_bias_ptr, stride_rb_t=stride_rb_t,
            stride_rb_h=stride_rb_h, E_PAD=E_PAD, gate_ptr=gate_ptr, stride_gate=stride_gate,
            tsink_ptr=tsink_ptr, stride_tsink=stride_tsink, y_ptr=y_ptr, stride_y=stride_y,
            lse_ptr=lse_ptr, stride_lse=stride_lse, WRITE_O=WRITE_O, FOLD=FOLD, r_ptr=r_ptr,
            stride_r_t=stride_r_t, stride_r_h=stride_r_h, wt_ptr=wt_ptr, D_REL=D_REL, REL_E=REL_E,
            LPT_ORDER=LPT_ORDER, BS_P2=BS_P2, num_tokens=num_tokens, ZERO_PAD=ZERO_PAD,
            WINDOW_DIRECT=WINDOW_DIRECT, kv_indptr_ptr=kv_indptr_ptr,
            kv_indices_ptr=kv_indices_ptr, k_ext_delta=k_ext_delta, v_ext_delta=v_ext_delta,
            stride_k_ext=stride_k_ext, stride_v_ext=stride_v_ext, PAGED_TILE=PAGED_TILE,
            FAST_DIV=FAST_DIV, GATE_COALESCED=GATE_COALESCED, Y_COALESCED=Y_COALESCED,
            LPT_PAR=LPT_PAR, R_A_DIRECT=R_A_DIRECT, SINK_EARLY=SINK_EARLY,
            Y_STORE_CACHE=Y_STORE_CACHE, ZERO_PAD_LATE=ZERO_PAD_LATE, LPT_EXACT=LPT_EXACT,
            SPLIT_MAJOR=SPLIT_MAJOR, ROUND_REV=ROUND_REV, LONG_SPLIT=LONG_SPLIT,
            CONST_STRIDES=CONST_STRIDES, Q_S0_C=Q_S0_C, Q_S1_C=Q_S1_C, GATE_S_C=GATE_S_C,
            TSINK_S_C=TSINK_S_C, Y_S_C=Y_S_C, R_ST_C=R_ST_C, R_SH_C=R_SH_C,
            CONST_COUNTS=CONST_COUNTS, NT_C=NT_C, REG_G_LPT=REG_G_LPT, ROW_PACK=ROW_PACK,
            pid1=(n_cu + (c + half) % n_cu, n_pid1),
        )  # fmt: skip
        _barrier()
        _unified_attention_gluon_kernel(
            query_start_len_ptr=query_start_len_ptr, seq_lens_ptr=seq_lens_ptr, num_seqs=num_seqs,
            query_ptr=query_ptr, key_cache_ptr=key_cache_ptr, value_cache_ptr=value_cache_ptr,
            sink_ptr=sink_ptr, output_ptr=output_ptr, block_tables_ptr=block_tables_ptr,
            query_stride_0=query_stride_0, query_stride_1=query_stride_1,
            output_stride_0=output_stride_0, output_stride_1=output_stride_1,
            k_descale_ptr=k_descale_ptr, v_descale_ptr=v_descale_ptr, q_descale_ptr=q_descale_ptr,
            out_scale_ptr=out_scale_ptr, USE_SINKS=USE_SINKS, SLIDING_WINDOW=SLIDING_WINDOW,
            num_blocks=num_blocks, stride_k_cache_0=stride_k_cache_0,
            stride_k_cache_1=stride_k_cache_1, stride_k_cache_2=stride_k_cache_2,
            stride_k_cache_3=stride_k_cache_3, stride_v_cache_0=stride_v_cache_0,
            stride_v_cache_1=stride_v_cache_1, stride_v_cache_2=stride_v_cache_2,
            stride_v_cache_3=stride_v_cache_3, block_table_stride=block_table_stride, SCALE=SCALE,
            SOFTCAP=SOFTCAP, NUM_QUERY_HEADS=NUM_QUERY_HEADS, NUM_KV_HEADS=NUM_KV_HEADS,
            BLOCK_SIZE=BLOCK_SIZE, TILE_SIZE=TILE_SIZE, HEAD_SIZE=HEAD_SIZE, BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M, ARCH_NAME=ARCH_NAME, USE_LOAD_BUFFER_OP=USE_LOAD_BUFFER_OP,
            USE_STORE_BUFFER_OP=USE_STORE_BUFFER_OP, ALL_DECODE=ALL_DECODE, FP8_MIN=FP8_MIN,
            FP8_MAX=FP8_MAX, CAUSAL=CAUSAL, REMOVE_INDIRECT_ACCESS=REMOVE_INDIRECT_ACCESS,
            NUM_BUFFERS=NUM_BUFFERS, MFMA_DIM=MFMA_DIM, USE_SOFTCAP=USE_SOFTCAP,
            SHUFFLED_KV_CACHE=SHUFFLED_KV_CACHE, KV_SHUFFLE_WIDTH=KV_SHUFFLE_WIDTH,
            NUM_SPLITS=NUM_SPLITS, partial_m_ptr=partial_m_ptr, partial_l_ptr=partial_l_ptr,
            partial_acc_ptr=partial_acc_ptr, rel_bias_ptr=rel_bias_ptr, stride_rb_t=stride_rb_t,
            stride_rb_h=stride_rb_h, E_PAD=E_PAD, gate_ptr=gate_ptr, stride_gate=stride_gate,
            tsink_ptr=tsink_ptr, stride_tsink=stride_tsink, y_ptr=y_ptr, stride_y=stride_y,
            lse_ptr=lse_ptr, stride_lse=stride_lse, WRITE_O=WRITE_O, FOLD=FOLD, r_ptr=r_ptr,
            stride_r_t=stride_r_t, stride_r_h=stride_r_h, wt_ptr=wt_ptr, D_REL=D_REL, REL_E=REL_E,
            LPT_ORDER=LPT_ORDER, BS_P2=BS_P2, num_tokens=num_tokens, ZERO_PAD=ZERO_PAD,
            WINDOW_DIRECT=WINDOW_DIRECT, kv_indptr_ptr=kv_indptr_ptr,
            kv_indices_ptr=kv_indices_ptr, k_ext_delta=k_ext_delta, v_ext_delta=v_ext_delta,
            stride_k_ext=stride_k_ext, stride_v_ext=stride_v_ext, PAGED_TILE=PAGED_TILE,
            FAST_DIV=FAST_DIV, GATE_COALESCED=GATE_COALESCED, Y_COALESCED=Y_COALESCED,
            LPT_PAR=LPT_PAR, R_A_DIRECT=R_A_DIRECT, SINK_EARLY=SINK_EARLY,
            Y_STORE_CACHE=Y_STORE_CACHE, ZERO_PAD_LATE=ZERO_PAD_LATE, LPT_EXACT=LPT_EXACT,
            SPLIT_MAJOR=SPLIT_MAJOR, ROUND_REV=ROUND_REV, LONG_SPLIT=LONG_SPLIT,
            CONST_STRIDES=CONST_STRIDES, Q_S0_C=Q_S0_C, Q_S1_C=Q_S1_C, GATE_S_C=GATE_S_C,
            TSINK_S_C=TSINK_S_C, Y_S_C=Y_S_C, R_ST_C=R_ST_C, R_SH_C=R_SH_C,
            CONST_COUNTS=CONST_COUNTS, NT_C=NT_C, REG_G_LPT=REG_G_LPT, ROW_PACK=ROW_PACK,
            pid1=(2 * n_cu + lo * (n_cu - 2 - 2 * c) + (1 - lo) * (2 * n_cu - 1 - 2 * c), n_pid1),
        )  # fmt: skip
