# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/mm_fp8/gfx950.py at 9bcff0b9d (MIT); see kernels/README.md.
"""TLX gfx950 GEMM over FP8 E4M3 operands with a per-row and a per-column scale.

``C[M, N] = (A[M, K] @ B[N, K]^T) * a_scale[M, None] * b_scale[None, N]`` with FP32 accumulation and a BF16 result,
the contract of aiter's ``gemm_a8w8`` CK kernels and of ``torch._scaled_mm`` with row-wise scales. Products run on
gfx950's ``v_mfma_f32_16x16x128_f8f6f4`` without block scales; both scales are applied once, to the FP32 accumulator in
the epilogue. Shapes with at least one whole 256x256 tile per CU use the LDS-pipelined interwave kernel; the rest
(ragged M or N, fewer tiles) use a simple register-operand kernel. K must be a multiple of 128.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.jit.utils.tlx_runtime import InvalidInput


class Config(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    group_m: int


# Picked from a sweep against aiter's gemm_a8w8 CK kernel on MI350X at the Muse Spark prefill projections
# (_shapes.MUSE_PREFILL_SHAPES): 256x256 tiles when they alone fill the 256 CUs, 128x256 when those do,
# 128x128 otherwise and for M that is not a multiple of 256 (fewer masked rows per tile).
_LARGE = Config(256, 256, 128, 8, 2, 4)
_MEDIUM = Config(128, 256, 128, 8, 2, 4)
# 8 waves and 3 stages per 128x128 tile (CUDA-graph timed): 1024 x 4096 x 8192 in 38.5 vs 47.8 us with 4 waves, 2 stages.
_SMALL = Config(128, 128, 128, 8, 3, 4)
_RAGGED = Config(128, 128, 128, 8, 3, 16)
_NUM_CUS = 256
# The interwave kernels address each operand with buffer ops: 32-bit byte offsets from the tensor's base, in a
# descriptor of INT_MAX - 1 bytes (BufferOpsEmitter); stores beyond it are dropped.
_BUFFER_BYTES = 2**31 - 2


def pick_config(m: int, n: int, k: int) -> Config:
    if m % 256:
        return _RAGGED
    if (m // 256) * triton.cdiv(n, 256) >= _NUM_CUS:
        return _LARGE
    if (m // 128) * triton.cdiv(n, 256) >= _NUM_CUS:
        return _MEDIUM
    return _SMALL


@triton.jit
def _mm_fp8_kernel(a_ptr, b_ptr, as_ptr, bs_ptr, c_ptr, M, N, K: tl.constexpr, stride_cm, BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, EVEN_M: tl.constexpr,
                   EVEN_N: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    # Grouped order: GROUP_M row blocks sweep the columns together, so their A rows stay in L2.
    width = GROUP_M * num_pid_n
    first_m = (pid // width) * GROUP_M
    group_size = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % width) % group_size
    pid_n = (pid % width) // group_size
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    # Clamped rows/columns read valid memory; their results are masked out at the store.
    rm_ld = rm if EVEN_M else tl.minimum(rm, M - 1)
    rn_ld = rn if EVEN_N else tl.minimum(rn, N - 1)
    a_ptrs = a_ptr + rm_ld.to(tl.int64)[:, None] * K + rk[None, :]
    b_ptrs = b_ptr + rn_ld.to(tl.int64)[None, :] * K + rk[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    acc = acc * tl.load(as_ptr + rm_ld)[:, None] * tl.load(bs_ptr + rn_ld)[None, :]
    c_ptrs = c_ptr + rm.to(tl.int64)[:, None] * stride_cm + rn[None, :]
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, acc.to(tl.bfloat16))
    else:
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=(rm < M)[:, None] & (rn < N)[None, :])


# Each 128x128 operand tile in LDS keeps its K bytes contiguous for direct copies; a 32-byte pad per 1024 bytes spreads
# row strides over the banks. Passed to the kernels as a constexpr: a layout read from a global inside the kernel would
# be recorded as a used global and keep the launch off Triton's C fast path (~20 us of host time per call).
_TILE_LAYOUT = tlx.padded_shared_layout_encoding.with_bases(
    [[1024, 32]],
    [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 0], [32, 0], [64, 0], [2, 0], [4, 0], [8, 0],
     [16, 0]],
    [128, 128],
)

# 128-row LDS buffers for blocks of fewer rows: rows in natural order (same 1024 + 32-byte padding) so the top 64 rows
# are one contiguous range for the direct copy.
_SMALL_BLOCK_LAYOUT = tlx.padded_shared_layout_encoding.with_bases([[1024, 32]],
                                                                   [[0, 1 << c]
                                                                    for c in range(7)] + [[1 << r, 0]
                                                                                          for r in range(7)],
                                                                   [128, 128])


@triton.jit
def _store_scaled_quadrant(acc, C, AS, BS, rows, cols, LDC: tl.constexpr, M=0, MASKED: tl.constexpr = False):
    # Each lane owns eight adjacent BF16 columns at a time for 16-byte stores (mm_mxfp's 128x128 quadrant store).
    store_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
        stride=((8, 16, 32, 64, 128, 256, 512, 1024, 2048), (1, 2, 4, 4096, 8192)),
    )
    acc = tlx.require_layout(acc, tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4]))
    if MASKED:
        acc = acc * tl.load(AS + tl.minimum(rows, M - 1))[:, None] * tl.load(BS + cols)[None, :]
    else:
        acc = acc * tl.load(AS + rows)[:, None] * tl.load(BS + cols)[None, :]
    result = tlx.require_layout(acc.to(tl.bfloat16), store_layout, late_address_compute=True)
    if MASKED:
        # Rows >= M of a ragged last row tile are skipped; same 16-byte stores as the unmasked path.
        keep = tlx.require_layout((rows[:, None] < M) & (cols[None, :] >= 0), store_layout)
        tlx.buffer_store(result, C, rows[:, None] * LDC + cols[None, :], mask=keep)
    else:
        tlx.buffer_store(result, C, rows[:, None] * LDC + cols[None, :])


@triton.jit
def _store_scaled_masked(acc, C, AS, BS, rows, cols, LDC: tl.constexpr, M):
    """Scale and store a sub-tile of any power-of-two shape, skipping rows >= M."""
    keep = rows < M
    acc = acc * tl.load(AS + rows, mask=keep, other=0.0)[:, None] * tl.load(BS + cols)[None, :]
    tl.store(C + rows[:, None] * LDC + cols[None, :], acc.to(tl.bfloat16), mask=keep[:, None])


@triton.jit
def _top_rows(buf, ROWS: tl.constexpr):
    """The top ROWS of a 128-row LDS block; blocks of fewer rows live in 128-row buffers with _SMALL_BLOCK_LAYOUT."""
    return tlx.local_slice(buf, [0, 0], [ROWS, 128]) if ROWS < 128 else buf


@triton.jit
def _load_rows(buf, ROWS: tl.constexpr, COPY_ROWS: tl.constexpr, layout: tl.constexpr = None):
    """Read the top ROWS of a COPY_ROWS-row LDS block, in ``layout`` when given. Blocks under 64 rows are copied as 64
    rows: a 32 x 128 E4M3 block is 4 KB, half of one 8-wave direct copy."""
    view = tlx.local_slice(buf, [0, 0], [ROWS, 128]) if ROWS < COPY_ROWS else buf
    if layout is None:
        return tlx.local_load(view, relaxed=True)
    return tlx.local_load(view, layout=layout, relaxed=True)


@triton.jit
def _mm_fp8_interwave(A, B, AS, BS, C, N: tl.constexpr, K: tl.constexpr, LDC: tl.constexpr, tile_layout: tl.constexpr,
                      M=0, A_BOT: tl.constexpr = 128, B_RIGHT: tl.constexpr = 128, RAGGED_M: tl.constexpr = False,
                      bot_layout: tl.constexpr = None, right_layout: tl.constexpr = None):
    """(128 + A_BOT) x (128 + B_RIGHT) tiles as four quadrants (A top/bottom x B left/right) on 8 waves, with every
    operand double-buffered in LDS through direct global-to-LDS copies (the mm_mxfp gfx950 interwave pipeline without
    its E8M0 scale path). Each step reads one quadrant's operands from LDS and refills the slot it frees while the
    previous quadrant's MFMAs run; three copy groups stay in flight.

    A_BOT in {32, 64, 128} and B_RIGHT in {64, 128} give the non-power-of-two tiles 160 / 192 / 256 x 192 / 256, so
    the tile count can fill whole waves and a ragged M can be padded by a little instead of taking a second pass.
    With RAGGED_M the last row tile clamps its A rows to M - 1 and skips rows >= M at the store."""
    BM: tl.constexpr = 128 + A_BOT
    BN: tl.constexpr = 128 + B_RIGHT
    BOT_COPY: tl.constexpr = max(A_BOT, 64)
    FAST_STORE: tl.constexpr = A_BOT == 128 and B_RIGHT == 128 and not RAGGED_M
    # Every dot on one [2, 4]-wave MFMA layout with operands loaded straight into it (see _mm_fp8_interwave_n128).
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4])
    dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    a_top_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=bot_layout if A_BOT < 128 else tile_layout)
    b_left_s = tlx.local_alloc((128, 128), tlx.dtype_of(B), 2, layout=tile_layout)
    b_right_s = tlx.local_alloc((128, 128), tlx.dtype_of(B), 2, layout=right_layout if B_RIGHT < 128 else tile_layout)
    # Row-major tiles: consecutive programs share A rows (2048 x 18432 x 8192 in 260 vs 281 us with 4-row groups).
    pm = tl.program_id(0) // (N // BN)
    pn = tl.program_id(0) % (N // BN)
    row0 = pm * BM
    a_base = A + row0 * K
    a_bot_base = a_base + 128 * K
    b_base = B + pn * BN * K
    b_right_base = b_base + 128 * K
    kk = tl.arange(0, 128)
    data_off = tl.arange(0, 128)[:, None] * K + kk[None, :]
    if RAGGED_M:
        top_off = (tl.minimum(row0 + tl.arange(0, 128), M - 1) - row0)[:, None] * K + kk[None, :]
    else:
        top_off = data_off
    if RAGGED_M or A_BOT < BOT_COPY:
        bot_off = (tl.minimum(row0 + 128 + tl.arange(0, BOT_COPY), M - 1) - row0 - 128)[:, None] * K + kk[None, :]
    else:
        bot_off = data_off
    right_off = tl.arange(0, B_RIGHT)[:, None] * K + kk[None, :]
    acc_tl = tlx.zeros((128, 128), tl.float32, layout=mma)
    acc_bl = tlx.zeros((A_BOT, 128), tl.float32, layout=mma)
    acc_tr = tlx.zeros((128, B_RIGHT), tl.float32, layout=mma)
    acc_br = tlx.zeros((A_BOT, B_RIGHT), tl.float32, layout=mma)

    for slot in tl.static_range(2):
        tlx.buffer_load_to_local(b_left_s[slot], b_base + slot * 128, data_off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, top_off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(_top_rows(a_bot_s[slot], BOT_COPY), a_bot_base + slot * 128, bot_off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(_top_rows(b_right_s[slot], B_RIGHT), b_right_base + slot * 128, right_off)
        tlx.async_load_commit_group()
    a_base += 256
    a_bot_base += 256
    b_base += 256
    b_right_base += 256
    # 2 slots x 4 operands = 8 groups; wait(6) completes slot 0's B-left and A-top.
    tlx.async_load_wait_group(6)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[0]), layout=dot_b, relaxed=True)
    a_top = tlx.local_load(a_top_s[0], layout=dot_a, relaxed=True)

    # Each refill adds one group; wait(5) completes the next operand's group before its LDS read.
    for _ in tl.range(0, K // 128 - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tl = tl.dot_scaled(a_top, None, "e4m3", b_left, None, "e4m3", acc_tl)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = _load_rows(a_bot_s[slot], A_BOT, 128, dot_a)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(b_left_s[slot], b_base + slot * 128, data_off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_bl = tl.dot_scaled(a_bot, None, "e4m3", b_left, None, "e4m3", acc_bl)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_right = tlx.local_load(tlx.local_trans(_top_rows(b_right_s[slot], B_RIGHT)), layout=dot_b,
                                         relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, top_off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tr = tl.dot_scaled(a_top, None, "e4m3", b_right, None, "e4m3", acc_tr)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_left = tlx.local_load(tlx.local_trans(b_left_s[1 - slot]), layout=dot_b, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(_top_rows(a_bot_s[slot], BOT_COPY), a_bot_base + slot * 128, bot_off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_br = tl.dot_scaled(a_bot, None, "e4m3", b_right, None, "e4m3", acc_br)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_top = tlx.local_load(a_top_s[1 - slot], layout=dot_a, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(_top_rows(b_right_s[slot], B_RIGHT), b_right_base + slot * 128, right_off)
                tlx.async_load_commit_group()
                if slot == 1:
                    a_base += 256
                    a_bot_base += 256
                    b_base += 256
                    b_right_base += 256

    # Without refills, wait(5), ..., wait(0) drains the remaining groups in issue order.
    acc_tl = tl.dot_scaled(a_top, None, "e4m3", b_left, None, "e4m3", acc_tl)
    tlx.async_load_wait_group(5)
    a_bot = _load_rows(a_bot_s[0], A_BOT, 128, dot_a)
    acc_bl = tl.dot_scaled(a_bot, None, "e4m3", b_left, None, "e4m3", acc_bl)
    tlx.async_load_wait_group(4)
    b_right = tlx.local_load(tlx.local_trans(_top_rows(b_right_s[0], B_RIGHT)), layout=dot_b, relaxed=True)
    acc_tr = tl.dot_scaled(a_top, None, "e4m3", b_right, None, "e4m3", acc_tr)
    tlx.async_load_wait_group(3)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[1]), layout=dot_b, relaxed=True)
    acc_br = tl.dot_scaled(a_bot, None, "e4m3", b_right, None, "e4m3", acc_br)
    tlx.async_load_wait_group(2)
    a_top = tlx.local_load(a_top_s[1], layout=dot_a, relaxed=True)
    acc_tl = tl.dot_scaled(a_top, None, "e4m3", b_left, None, "e4m3", acc_tl)
    tlx.async_load_wait_group(1)
    a_bot = _load_rows(a_bot_s[1], A_BOT, 128, dot_a)
    acc_bl = tl.dot_scaled(a_bot, None, "e4m3", b_left, None, "e4m3", acc_bl)
    tlx.async_load_wait_group(0)
    b_right = tlx.local_load(tlx.local_trans(_top_rows(b_right_s[1], B_RIGHT)), layout=dot_b, relaxed=True)
    acc_tr = tl.dot_scaled(a_top, None, "e4m3", b_right, None, "e4m3", acc_tr)
    acc_br = tl.dot_scaled(a_bot, None, "e4m3", b_right, None, "e4m3", acc_br)

    if FAST_STORE:
        cm = row0 + tlx.rematerialized_range(0, 128, 10, placement=K // 128)
        cn = pn * BN + tlx.rematerialized_range(0, 128, 11, placement=K // 128)
        _store_scaled_quadrant(acc_tl, C, AS, BS, cm, cn, LDC)
        _store_scaled_quadrant(acc_bl, C, AS, BS, cm + 128, cn, LDC)
        _store_scaled_quadrant(acc_tr, C, AS, BS, cm, cn + 128, LDC)
        _store_scaled_quadrant(acc_br, C, AS, BS, cm + 128, cn + 128, LDC)
    else:
        # 128 x 128 quadrants keep the vectorized store (masked when the tile is ragged, ~4 us a wave cheaper than the
        # generic masked store); the smaller blocks use the generic one.
        top_rows = row0 + tl.arange(0, 128)
        bot_rows = row0 + 128 + tl.arange(0, A_BOT)
        left_cols = pn * BN + tl.arange(0, 128)
        right_cols = pn * BN + 128 + tl.arange(0, B_RIGHT)
        _store_scaled_quadrant(acc_tl, C, AS, BS, top_rows, left_cols, LDC, M, RAGGED_M)
        if A_BOT == 128:
            _store_scaled_quadrant(acc_bl, C, AS, BS, bot_rows, left_cols, LDC, M, RAGGED_M)
        else:
            _store_scaled_masked(acc_bl, C, AS, BS, bot_rows, left_cols, LDC, M)
        if B_RIGHT == 128:
            _store_scaled_quadrant(acc_tr, C, AS, BS, top_rows, right_cols, LDC, M, RAGGED_M)
        else:
            _store_scaled_masked(acc_tr, C, AS, BS, top_rows, right_cols, LDC, M)
        _store_scaled_masked(acc_br, C, AS, BS, bot_rows, right_cols, LDC, M)


@triton.jit
def _mm_fp8_interwave_n128(A, B, AS, BS, C, N: tl.constexpr, K: tl.constexpr, LDC: tl.constexpr,
                           tile_layout: tl.constexpr, M, M_MAIN, EXTRA: tl.constexpr, extra_layout: tl.constexpr,
                           A_BOT: tl.constexpr = 128, RAGGED_M: tl.constexpr = False, bot_layout: tl.constexpr = None):
    """(128 + A_BOT) x 128 tiles as two quadrants (A top/bottom x one B block), the interwave pipeline with three
    operands per K step: twice the tiles of the 256x256 kernel for shapes that would leave CUs idle. A_BOT and
    RAGGED_M as in _mm_fp8_interwave.

    With EXTRA > 0, row tile pm also computes rows M_MAIN + pm * EXTRA ... + EXTRA - 1 (those < M) against the same
    B tile, so the rows past the last whole row tile do not stream the weight a second time. Their A slice rides in
    A-bottom's copy group, so the wait counts are unchanged."""
    BM: tl.constexpr = 128 + A_BOT
    BOT_COPY: tl.constexpr = max(A_BOT, 64)
    X_COPY: tl.constexpr = max(EXTRA, 64)
    FAST_STORE: tl.constexpr = A_BOT == 128 and not RAGGED_M
    # Every dot on one [2, 4]-wave MFMA layout, operands loaded straight from LDS into it. Left to the compiler, a
    # 32-row dot gets a [1, 8]-wave layout, so the B it shares with the 128-row dot is converted to two layouts through
    # scratch LDS, and results were wrong once the K loop reused the slots (K >= 1024).
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4])
    dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    a_top_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=bot_layout if A_BOT < 128 else tile_layout)
    b_s = tlx.local_alloc((128, 128), tlx.dtype_of(B), 2, layout=tile_layout)
    pm = tl.program_id(0) // (N // 128)
    pn = tl.program_id(0) % (N // 128)
    row0 = pm * BM
    a_base = A + row0 * K
    a_bot_base = a_base + 128 * K
    b_base = B + pn * 128 * K
    kk = tl.arange(0, 128)
    data_off = tl.arange(0, 128)[:, None] * K + kk[None, :]
    if RAGGED_M:
        top_off = (tl.minimum(row0 + tl.arange(0, 128), M - 1) - row0)[:, None] * K + kk[None, :]
    else:
        top_off = data_off
    if RAGGED_M or A_BOT < BOT_COPY:
        bot_off = (tl.minimum(row0 + 128 + tl.arange(0, BOT_COPY), M - 1) - row0 - 128)[:, None] * K + kk[None, :]
    else:
        bot_off = data_off
    acc_t = tlx.zeros((128, 128), tl.float32, layout=mma)
    acc_b = tlx.zeros((A_BOT, 128), tl.float32, layout=mma)
    if EXTRA:
        a_x_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=extra_layout)
        x_rows = M_MAIN + pm * EXTRA + tl.arange(0, EXTRA)
        x_off = tl.minimum(M_MAIN + pm * EXTRA + tl.arange(0, X_COPY), M - 1)[:, None] * K + kk[None, :]
        x_base = A
        acc_x = tlx.zeros((EXTRA, 128), tl.float32, layout=mma)

    for slot in tl.static_range(2):
        tlx.buffer_load_to_local(b_s[slot], b_base + slot * 128, data_off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, top_off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(_top_rows(a_bot_s[slot], BOT_COPY), a_bot_base + slot * 128, bot_off)
        if EXTRA:
            tlx.buffer_load_to_local(_top_rows(a_x_s[slot], X_COPY), x_base + slot * 128, x_off)
        tlx.async_load_commit_group()
    a_base += 256
    a_bot_base += 256
    b_base += 256
    if EXTRA:
        x_base += 256
    # 2 slots x 3 operands = 6 groups; wait(4) completes slot 0's B and A-top.
    tlx.async_load_wait_group(4)
    b = tlx.local_load(tlx.local_trans(b_s[0]), layout=dot_b, relaxed=True)
    a_top = tlx.local_load(a_top_s[0], layout=dot_a, relaxed=True)

    # Groups in flight at each wait, oldest first: before the first step, slot s's A-bottom and the next slot's three
    # (wait(3)); before the second, the next slot's B and A-top are the oldest two of four (wait(2)).
    for _ in tl.range(0, K // 128 - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            tlx.async_load_wait_group(3)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_t = tl.dot_scaled(a_top, None, "e4m3", b, None, "e4m3", acc_t)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = _load_rows(a_bot_s[slot], A_BOT, 128, dot_a)
                if EXTRA:
                    a_x = _load_rows(a_x_s[slot], EXTRA, 128, dot_a)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(b_s[slot], b_base + slot * 128, data_off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(2)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_b = tl.dot_scaled(a_bot, None, "e4m3", b, None, "e4m3", acc_b)
                if EXTRA:
                    acc_x = tl.dot_scaled(a_x, None, "e4m3", b, None, "e4m3", acc_x)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b = tlx.local_load(tlx.local_trans(b_s[1 - slot]), layout=dot_b, relaxed=True)
                a_top = tlx.local_load(a_top_s[1 - slot], layout=dot_a, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, top_off)
                tlx.async_load_commit_group()
                tlx.buffer_load_to_local(_top_rows(a_bot_s[slot], BOT_COPY), a_bot_base + slot * 128, bot_off)
                if EXTRA:
                    tlx.buffer_load_to_local(_top_rows(a_x_s[slot], X_COPY), x_base + slot * 128, x_off)
                tlx.async_load_commit_group()
                if slot == 1:
                    a_base += 256
                    a_bot_base += 256
                    b_base += 256
                    if EXTRA:
                        x_base += 256

    # In flight: slot 0's A-bottom, then slot 1's B, A-top and A-bottom.
    acc_t = tl.dot_scaled(a_top, None, "e4m3", b, None, "e4m3", acc_t)
    tlx.async_load_wait_group(3)
    a_bot = _load_rows(a_bot_s[0], A_BOT, 128, dot_a)
    acc_b = tl.dot_scaled(a_bot, None, "e4m3", b, None, "e4m3", acc_b)
    if EXTRA:
        acc_x = tl.dot_scaled(_load_rows(a_x_s[0], EXTRA, 128, dot_a), None, "e4m3", b, None, "e4m3", acc_x)
    tlx.async_load_wait_group(1)
    b = tlx.local_load(tlx.local_trans(b_s[1]), layout=dot_b, relaxed=True)
    a_top = tlx.local_load(a_top_s[1], layout=dot_a, relaxed=True)
    acc_t = tl.dot_scaled(a_top, None, "e4m3", b, None, "e4m3", acc_t)
    tlx.async_load_wait_group(0)
    a_bot = _load_rows(a_bot_s[1], A_BOT, 128, dot_a)
    acc_b = tl.dot_scaled(a_bot, None, "e4m3", b, None, "e4m3", acc_b)
    if EXTRA:
        acc_x = tl.dot_scaled(_load_rows(a_x_s[1], EXTRA, 128, dot_a), None, "e4m3", b, None, "e4m3", acc_x)

    if FAST_STORE:
        cm = row0 + tlx.rematerialized_range(0, 128, 10, placement=K // 128)
        cn = pn * 128 + tlx.rematerialized_range(0, 128, 11, placement=K // 128)
        _store_scaled_quadrant(acc_t, C, AS, BS, cm, cn, LDC)
        _store_scaled_quadrant(acc_b, C, AS, BS, cm + 128, cn, LDC)
    else:
        cols = pn * 128 + tl.arange(0, 128)
        _store_scaled_quadrant(acc_t, C, AS, BS, row0 + tl.arange(0, 128), cols, LDC, M, RAGGED_M)
        if A_BOT == 128:
            _store_scaled_quadrant(acc_b, C, AS, BS, row0 + 128 + tl.arange(0, 128), cols, LDC, M, RAGGED_M)
        else:
            _store_scaled_masked(acc_b, C, AS, BS, row0 + 128 + tl.arange(0, A_BOT), cols, LDC, M)
    if EXTRA:
        _store_scaled_masked(acc_x, C, AS, BS, x_rows, pn * 128 + tl.arange(0, 128), LDC, M)


def _interwave_kernel(m: int, n: int, k: int):
    """The interwave variant for ``m`` 256-aligned rows and its tile width: 256x256 tiles when they alone give every CU
    a tile, else 256x128 (1024 x 8192 x 8192: 56 vs 66 us), else None (the simple kernel's smaller tiles). Taking
    256x128 whenever it fills the CUs, so leftover rows ride along, was slower on 12 and never faster on 24 ragged
    Muse shapes."""
    if m == 0 or m % 256 or k % 256 or k < 512:
        return None
    if n % 256 == 0 and (m // 256) * (n // 256) >= _NUM_CUS:
        return _mm_fp8_interwave, 256
    if n % 128 == 0 and (m // 256) * (n // 128) >= _NUM_CUS:
        return _mm_fp8_interwave_n128, 128
    return None


def _tail_config(rows: int, n: int, k: int) -> Config:
    """Simple-kernel tile for the < 256 rows left after the interwave kernel, CUDA-graph timed on the Muse projections
    at 7, 52, 64, 76, 192 and 200 rows (e.g. 76 x 18432 x 8192 in 30.6 us, 76 x 4096 x 8192 in 11.4 us)."""
    if n >= 16384:
        table = ((16, Config(16, 64, 256, 4, 2,
                             1)), (64, Config(64, 128, 128, 8, 4,
                                              1)), (128, Config(32, 256, 128, 8, 4,
                                                                1)), (256, Config(64, 256, 128, 8, 3, 1)))
    elif n >= 8192:
        table = ((16, Config(16, 16, 512, 2, 3, 1)), (64, Config(32, 64, 256, 8, 4,
                                                                 1)), (256, Config(128, 64, 128, 8, 4, 1)))
    else:
        table = ((16, Config(16, 16, 512, 2, 3,
                             1)), (64, Config(32, 32, 256, 4, 4,
                                              1)), (128, Config(64, 32, 256, 8, 4,
                                                                1)), (256, Config(64, 64, 256, 8, 3, 1)))
    cfg = next(c for limit, c in table if rows <= limit)
    while k % cfg.block_k:
        cfg = cfg._replace(block_k=cfg.block_k // 2)
    return cfg


def _launch_simple(a, a_scale, b, b_scale, out, cfg: Config) -> None:
    M, K = a.shape
    N = b.shape[0]
    if K % cfg.block_k:
        raise InvalidInput(f"tlx.ops.mm_fp8 on gfx950 requires K divisible by {cfg.block_k}; got K={K}")
    grid = (triton.cdiv(M, cfg.block_m) * triton.cdiv(N, cfg.block_n), )
    _mm_fp8_kernel[grid](a, b, a_scale, b_scale, out, M, N, K, out.stride(0), BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n,
                         BLOCK_K=cfg.block_k, GROUP_M=cfg.group_m, EVEN_M=M % cfg.block_m == 0,
                         EVEN_N=N % cfg.block_n == 0, num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                         matrix_instr_nonkdim=16)


def _wave_columns(m: int, n: int, block_n: int) -> int:
    """Columns of whole tile waves for the interwave kernel: with 256-row tiles, a last partial wave leaves most CUs
    idle (2048 x 18432: 576 tiles = 2.25 waves on 256 CUs), so only the columns that fill whole waves run here and
    the rest take another kernel."""
    row_tiles = m // 256
    tiles = row_tiles * (n // block_n)
    whole = tiles // _NUM_CUS * _NUM_CUS
    if whole == tiles or whole % row_tiles:
        return n
    return whole // row_tiles * block_n


def _extra_rows(rest: int, row_tiles: int) -> int:
    """Rows of the leftover strip each 256-row tile also computes, or 0 when a separate tail launch is used."""
    if rest == 0:
        return 0
    for extra in (32, 64, 128):
        if extra * row_tiles >= rest:
            return extra
    return 0


def _npot_rows_kernel(m: int, n: int, k: int):
    """NPOT row tiles (128 + 32 or 128 + 64 rows, as tlx.ops.mm's m192n256 tile splits rows) for a ragged M whose
    256-row route has at most four whole row tiles and must stream the weight a second time for its leftover rows (no
    ride-along). Returns (kernel, rows of the A bottom, tile width) or None. Measured on the 32 Muse focus shapes,
    this wins only there: 1100 x 18432 x 8192 on 160 x 256 tiles in 148 vs 152-167 us, 1100 x 4096 x 8192 on
    192 x 128 tiles in 45.7 vs 51.9 us; on every other shape the existing route is faster (by 0-32%)."""
    m_main = m // 256 * 256
    if m % 256 == 0 or m_main == 0 or m_main > 1024 or k % 256 or k < 512 or n % 128:
        return None
    interwave = _interwave_kernel(m_main, n, k)
    if interwave is not None and interwave[0] is _mm_fp8_interwave_n128 and _wave_columns(m_main, n, 128) == n and \
            _extra_rows(m - m_main, m_main // 256):
        return None
    if n % 256 == 0 and triton.cdiv(m, 160) * (n // 256) >= _NUM_CUS:
        return _mm_fp8_interwave, 32, 256
    if triton.cdiv(m, 192) * (n // 128) >= _NUM_CUS // 2:
        return _mm_fp8_interwave_n128, 64, 128
    return None


def _buffer_addressable(m: int, n: int, k: int, out_stride: int, out_bytes: int = 2) -> bool:
    """Whether A [m, k] and B [n, k] (one byte per element) and the output rows (``out_stride`` elements apart, of
    ``out_bytes`` each) lie within one buffer descriptor from their bases, as the interwave kernels need."""
    return (m * k <= _BUFFER_BYTES and n * k <= _BUFFER_BYTES
            and ((m - 1) * out_stride + n) * out_bytes <= _BUFFER_BYTES)


def mm_fp8(a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor,
           out: torch.Tensor | None = None, config: Config | None = None) -> torch.Tensor:
    """gfx950 backend of ``tlx.ops.mm_fp8``; the public wrapper has validated the operands. The 256-aligned rows run
    on the interwave kernel over the columns that fill whole waves of tiles (the remaining column strip recurses) or,
    for shapes too small for it, on the simple kernel. Rows left over past the last whole 256-row tile ride along in
    the 256x128 kernel's tiles when it covers every column (sharing their B tiles), otherwise take one tail launch. A
    shifted last row tile instead was slower on 18 of 20 ragged Muse shapes (e.g. 2055 x 8192 x 8192: 161 vs 107 us),
    as the extra row of tiles breaks the whole waves. Operands beyond one buffer descriptor (e.g. 65536 x 18432 x
    8192, whose output spans 2.4 GB) take the simple kernel, which uses 64-bit offsets. ``config`` forces the simple
    kernel (benchmarks only)."""
    M, K = a.shape
    N = b.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
    m_main = M // 256 * 256
    if config is None and not _buffer_addressable(M, N, K, out.stride(0), out.element_size()):
        _launch_simple(a, a_scale, b, b_scale, out, pick_config(M, N, K))
        return out
    if config is not None or m_main == 0:
        _launch_simple(a, a_scale, b, b_scale, out, config or _tail_config(M, N, K))
        return out
    npot = _npot_rows_kernel(M, N, K)
    if npot is not None:
        kernel, a_bot, block_n = npot
        block_m = 128 + a_bot
        grid = (triton.cdiv(M, block_m) * (N // block_n), )
        if kernel is _mm_fp8_interwave:
            kernel[grid](a, b, a_scale, b_scale, out, N, K, out.stride(0), _TILE_LAYOUT, M, a_bot, 128, M % block_m
                         != 0, _SMALL_BLOCK_LAYOUT, _SMALL_BLOCK_LAYOUT, num_warps=8, num_stages=1,
                         matrix_instr_nonkdim=16)
        else:
            kernel[grid](a, b, a_scale, b_scale, out, N, K, out.stride(0), _TILE_LAYOUT, M, M, 0, _TILE_LAYOUT, a_bot,
                         M % block_m != 0, _SMALL_BLOCK_LAYOUT, num_warps=8, num_stages=1, matrix_instr_nonkdim=16)
        return out
    rest = M - m_main
    interwave = _interwave_kernel(m_main, N, K)
    if interwave is None:
        _launch_simple(a[:m_main], a_scale[:m_main], b, b_scale, out[:m_main], pick_config(m_main, N, K))
        n_main = N
        extra = 0
    else:
        kernel, block_n = interwave
        n_main = _wave_columns(m_main, N, block_n)
        grid = (m_main // 256 * (n_main // block_n), )
        # One tail launch over all columns beats a tail per column strip (1100 x 18432 x 8192: 184 vs 203 us), so
        # rows ride along only when the 256x128 kernel covers every column.
        extra = _extra_rows(rest, m_main // 256) if kernel is _mm_fp8_interwave_n128 and n_main == N else 0
        if kernel is _mm_fp8_interwave_n128:
            kernel[grid](a, b, a_scale, b_scale, out, n_main, K, out.stride(0), _TILE_LAYOUT, M, m_main, extra,
                         _SMALL_BLOCK_LAYOUT if 0 < extra < 128 else _TILE_LAYOUT, num_warps=8, num_stages=1,
                         matrix_instr_nonkdim=16)
        else:
            kernel[grid](a, b, a_scale, b_scale, out, n_main, K, out.stride(0), _TILE_LAYOUT, num_warps=8, num_stages=1,
                         matrix_instr_nonkdim=16)
    if n_main < N:
        mm_fp8(a[:m_main], a_scale[:m_main], b[n_main:], b_scale[n_main:], out[:m_main, n_main:])
    if rest and not extra:
        _launch_simple(a[m_main:], a_scale[m_main:], b, b_scale, out[m_main:], _tail_config(rest, N, K))
    return out
