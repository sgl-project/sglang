# Vendored from facebookexperimental/triton at d353549fbf65b2f4aaf2ec6fa8d6476bc8b63591 (MIT).
# Sources: third_party/tlx/ops/kernels/{grouped_gemm,mm}/gfx1250.py.
"""BF16 gfx1250 GEMM using stock Triton and the uTLX extension.

The persistent core, shape selection, row tail and Stream-K completion are
maintained together here. A is row-major [M,K], B column-major [K,N], and
output is BF16 [M,N]. Only the single-workgroup, non-multicast schedules are
exposed by this dense wrapper.
"""
import torch
import triton
import triton.language as tl
from triton.language import core as tl_core
import utlx_plugin as tlx

from sglang.kernels.jit.utils.tlx_runtime import InvalidInput


@triton.jit
def _enable_wmma_queuing():
    # Set only SCHED_MODE[2], preserving LLVM's scheduling-mode bits 0..1.
    tl.inline_asm_elementwise(
        "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 2, 1), 1; s_mov_b32 $0, 0",
        constraints="=s", args=[], dtype=tl.int32, is_pure=False, pack=1,
    )


@tl_core.builtin
def _local_alloc(shape, dtype, num, reuse=None, padding=None, _semantic=None):
    shape = tl_core._unwrap_shape(shape)
    dtype = tl_core._unwrap_if_constexpr(dtype)
    padding = tl_core._unwrap_if_constexpr(padding)
    if padding is None:
        padding = 128 // dtype.primitive_bitwidth
    layout = tlx.padded_shared_layout_encoding.with_identity_for(
        [(shape[-1], padding)], shape, [1, 0])
    return tlx.local_alloc(shape, dtype, num, layout=layout, reuse=reuse, _semantic=_semantic)


@triton.jit
def _tdm_store(desc, src, offsets, clamp_bounds: tl.constexpr = True):
    desc = tlx.tdm_update_tensor_descriptor(desc, add_offsets=offsets, clamp_bounds=clamp_bounds)
    tlx.tdm_async_store(desc, src)


@triton.jit
def _tdm_load_subtile(
    a_buf,
    b_buf,
    consumer,
    start: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUBTILE_LEN: tl.constexpr,
):
    slot = consumer % NUM_BUFFERS
    a_view = tlx.local_slice(a_buf[slot], [0, start], [BLOCK_M, SUBTILE_LEN])
    b_view = tlx.local_slice(b_buf[slot], [0, start], [BLOCK_N, SUBTILE_LEN])
    return tlx.local_load(a_view), tlx.local_load(tlx.local_trans(b_view))


@triton.jit
def _tdm_load_fused(a_desc, b_desc, a_view, b_view, CLUSTER_SIZE: tl.constexpr, CLUSTER_MULTICAST: tl.constexpr,
                    CLUSTER_RENDEZVOUS: tl.constexpr = True):
    tl.static_assert(CLUSTER_SIZE == 1, "uTLX dense GEMM does not use clusters")
    tlx.tdm_async_load_fused([(a_desc, a_view, 3), (b_desc, b_view, 12)])


@triton.jit
def _tdm_issue_loads(
    a_desc,
    b_desc,
    a_buf,
    b_buf,
    producer,
    off_m,
    off_n,
    pred,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr = 1,
    CLUSTER_MULTICAST: tl.constexpr = True,
):
    slot = producer % NUM_BUFFERS
    a_desc = tlx.tdm_update_tensor_descriptor(a_desc, add_offsets=[off_m, producer * BLOCK_K], clamp_bounds=False,
                                          pred=pred)
    b_desc = tlx.tdm_update_tensor_descriptor(b_desc, add_offsets=[off_n, producer * BLOCK_K], clamp_bounds=False,
                                          pred=pred)
    _tdm_load_fused(a_desc, b_desc, a_buf[slot], b_buf[slot], CLUSTER_SIZE, CLUSTER_MULTICAST)
    return producer + 1


@triton.jit
def _tdm_issue_loads_unpredicated(
    a_desc,
    b_desc,
    a_buf,
    b_buf,
    producer,
    off_m,
    off_n,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr = 1,
    CLUSTER_MULTICAST: tl.constexpr = True,
    CLUSTER_RENDEZVOUS: tl.constexpr = True,
):
    slot = producer % NUM_BUFFERS
    a_desc = tlx.tdm_update_tensor_descriptor(a_desc, add_offsets=[off_m, producer * BLOCK_K], clamp_bounds=False)
    b_desc = tlx.tdm_update_tensor_descriptor(b_desc, add_offsets=[off_n, producer * BLOCK_K], clamp_bounds=False)
    _tdm_load_fused(a_desc, b_desc, a_buf[slot], b_buf[slot], CLUSTER_SIZE, CLUSTER_MULTICAST, CLUSTER_RENDEZVOUS)
    return producer + 1


@triton.jit
def _tdm_prefetch_unpredicated(a_desc, b_desc, prefetch_iter, off_m, off_n, BLOCK_K: tl.constexpr):
    tlx.tdm_prefetch(a_desc, [off_m, prefetch_iter * BLOCK_K])
    tlx.tdm_prefetch(b_desc, [off_n, prefetch_iter * BLOCK_K])


@triton.jit
def _tdm_accumulate_subtiles(
    acc,
    a0,
    b0,
    a_desc,
    b_desc,
    a_buf,
    b_buf,
    consumer,
    producer,
    L2_PREFETCH_DISTANCE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUBTILE_LEN: tl.constexpr,
    LIMIT_DOT_LIFETIME: tl.constexpr = False,
):
    a1, b1 = _tdm_load_subtile(a_buf, b_buf, consumer, SUBTILE_LEN, NUM_BUFFERS, BLOCK_M, BLOCK_N, SUBTILE_LEN)
    acc = tl.dot(a0, b0, acc)
    if LIMIT_DOT_LIFETIME:
        # Bound live operand tiles while allowing loads to interleave with
        # this dot. The following dot starts a new scheduling region.
        tlx.amd_sched_barrier()

    if L2_PREFETCH_DISTANCE > 0:
        prefetch_iter = producer + L2_PREFETCH_DISTANCE - 1
        _tdm_prefetch_unpredicated(a_desc, b_desc, prefetch_iter, 0, 0, BLOCK_K)

    a2, b2 = _tdm_load_subtile(a_buf, b_buf, consumer, 2 * SUBTILE_LEN, NUM_BUFFERS, BLOCK_M, BLOCK_N, SUBTILE_LEN)
    acc = tl.dot(a1, b1, acc)
    if LIMIT_DOT_LIFETIME:
        tlx.amd_sched_barrier()

    a3, b3 = _tdm_load_subtile(a_buf, b_buf, consumer, 3 * SUBTILE_LEN, NUM_BUFFERS, BLOCK_M, BLOCK_N, SUBTILE_LEN)
    acc = tl.dot(a2, b2, acc)
    if LIMIT_DOT_LIFETIME:
        tlx.amd_sched_barrier()
    return acc, a3, b3


@triton.jit
def _tdm_wait_and_finish_k_block(
    acc,
    a3,
    b3,
    a_buf,
    b_buf,
    consumer,
    NUM_BUFFERS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUBTILE_LEN: tl.constexpr,
    LIMIT_DOT_LIFETIME: tl.constexpr = False,
):
    tlx.tdm_async_wait(NUM_BUFFERS - 1)
    a0, b0 = _tdm_load_subtile(a_buf, b_buf, consumer, 0, NUM_BUFFERS, BLOCK_M, BLOCK_N, SUBTILE_LEN)
    acc = tl.dot(a3, b3, acc)
    if LIMIT_DOT_LIFETIME:
        tlx.amd_sched_barrier()
    return acc, a0, b0


@triton.jit
def _tdm_c_store_chunk(acc, part: tl.constexpr):
    """Select 32 rows without keeping a second full output tile in registers."""
    width: tl.constexpr = acc.shape[1]
    lo, hi = tl.split(tl.reshape(acc, (2, 128, width)).permute(1, 2, 0))
    half = lo if part < 4 else hi
    lo2, hi2 = tl.split(tl.reshape(half, (2, 64, width)).permute(1, 2, 0))
    quarter = lo2 if part % 4 < 2 else hi2
    lo3, hi3 = tl.split(tl.reshape(quarter, (2, 32, width)).permute(1, 2, 0))
    return lo3 if part % 2 == 0 else hi3


@triton.jit
def _grouped_tile_offsets(
    tile_idx,
    last_problem_end,
    num_m_tiles,
    num_n_tiles,
    GROUP_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_idx_in_gemm = tile_idx - last_problem_end
    num_pid_in_group = GROUP_M * num_n_tiles
    group_id = tile_idx_in_gemm // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_m_tiles - first_pid_m, GROUP_M)
    tile_m_idx = first_pid_m + ((tile_idx_in_gemm % num_pid_in_group) % group_size_m)
    tile_n_idx = (tile_idx_in_gemm % num_pid_in_group) // group_size_m
    return tile_m_idx * BLOCK_M, tile_n_idx * BLOCK_N


@triton.jit
def _remap_grouped_program_id(
    pid,
    num_programs,
    XCD_REMAP_MODE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    XCD_CHUNK: tl.constexpr,
):
    if XCD_REMAP_MODE == 0 or NUM_XCDS == 1:
        return pid
    elif XCD_REMAP_MODE == 1:
        # Physical workgroups are assigned round-robin across XCDs. Map each
        # XCD's local sequence onto one balanced contiguous logical range.
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        min_per_xcd = num_programs // NUM_XCDS
        extra = num_programs % NUM_XCDS
        return xcd * min_per_xcd + min(xcd, extra) + local_pid
    else:
        tl.static_assert(XCD_REMAP_MODE == 2, "XCD_REMAP_MODE must be none, balanced, or chunked")
        tl.static_assert(XCD_CHUNK >= 1, "XCD_CHUNK must be positive")
        aligned = (num_programs // (NUM_XCDS * XCD_CHUNK)) * (NUM_XCDS * XCD_CHUNK)
        if pid >= aligned:
            return pid
        xcd = pid % NUM_XCDS
        local_pid = pid // NUM_XCDS
        return ((local_pid // XCD_CHUNK) * NUM_XCDS * XCD_CHUNK + xcd * XCD_CHUNK + (local_pid % XCD_CHUNK))


@triton.jit
def _grouped_gemm_matrix_pointer(base, group, packed_offset, POINTER_TABLES: tl.constexpr,
                                 TABLE_DTYPE: tl.constexpr = tl.float16):
    if POINTER_TABLES:
        ptr = tl.load(base + group).to(tl.pointer_type(TABLE_DTYPE))
        # The list wrapper validates every matrix's base alignment. A scalar
        # group index selects the same pointer for all lanes in the workgroup.
        return tl.multiple_of(tlx.assume_uniform(ptr), 16)
    else:
        return base + packed_offset


@triton.jit
def grouped_gemm_tdm_impl(
    a_packed,
    b_t,
    c_packed,
    group_offsets,
    group_size,
    N,
    stride_am,
    stride_bg,
    stride_bn,
    stride_cm,
    K: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    L2_PREFETCH_DISTANCE: tl.constexpr,
    C_STAGING_MODE: tl.constexpr,
    CROSS_TILE_PREFETCH: tl.constexpr,
    XCD_REMAP_MODE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    XCD_CHUNK: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr = 1,
    CLUSTER_MULTICAST: tl.constexpr = True,
    POINTER_TABLES: tl.constexpr = False,
    group_lds=None,
    ALLOW_MN_TAILS: tl.constexpr = False,
    TABLE_DTYPE: tl.constexpr = tl.float16,
    TILE_LIMIT: tl.constexpr = 0,
    TILE_LIMIT_IS_GLOBAL: tl.constexpr = False,
):
    """Shared packed/list ragged-M scheduler and TDM compute pipeline.

    With POINTER_TABLES, the first three arguments hold per-group TABLE_DTYPE matrix
    addresses, group_offsets holds gfx950-style [M, N, K] rows, and group_lds
    holds [lda, ldb, ldc] rows. Otherwise inputs are packed tensors and
    group_offsets holds cumulative M offsets. Both paths load B as
    [BLOCK_N, BLOCK_K] and transpose locally before ``tl.dot``.
    TILE_LIMIT selects an initial tile prefix per matrix for Stream-K completion.
    TILE_LIMIT_IS_GLOBAL selects a prefix across the combined group.
    Its default of zero executes every tile.
    """
    tl.static_assert(NUM_BUFFERS >= 2, "NUM_BUFFERS must be at least 2")
    tl.static_assert(TILE_LIMIT >= 0, "TILE_LIMIT must be nonnegative")
    tl.static_assert(C_STAGING_MODE == 0 or C_STAGING_MODE == 1, "C_STAGING_MODE must be 0 or 1")
    tl.static_assert(not CROSS_TILE_PREFETCH or C_STAGING_MODE == 1 or (BLOCK_M == 256 and BLOCK_N == 256),
                     "alias-C cross-tile prefetch requires a 256x256 tile")
    tl.static_assert(not CROSS_TILE_PREFETCH or NUM_BUFFERS == 2, "cross-tile prefetch currently requires depth 2")
    tl.static_assert(NUM_XCDS >= 1, "NUM_XCDS must be positive")
    tl.static_assert(not ALLOW_MN_TAILS or (POINTER_TABLES and CLUSTER_SIZE == 1),
                     "M/N tails require pointer tables and cluster size 1")
    # The square tile uses one third fewer LDS reads per WMMA than 128x256.
    # Limit operand lifetimes and K-loop scope to keep it free of scratch spills.
    OPTIMIZE_CROSS_TILE: tl.constexpr = CROSS_TILE_PREFETCH and BLOCK_M == 256 and BLOCK_N == 256
    HYBRID_TILE_PREFETCH: tl.constexpr = OPTIMIZE_CROSS_TILE and C_STAGING_MODE == 0
    tl.static_assert(CLUSTER_SIZE == 1 or CLUSTER_SIZE == 2 or CLUSTER_SIZE == 4 or CLUSTER_SIZE == 16,
                     "cluster size must be 1, 2, 4, or 16")
    tl.static_assert(CLUSTER_SIZE == 1 or HYBRID_TILE_PREFETCH, "clustering requires the square within-group hybrid")
    CROSS_GROUP_PREFETCH: tl.constexpr = OPTIMIZE_CROSS_TILE and not HYBRID_TILE_PREFETCH
    tl.static_assert(not TILE_LIMIT_IS_GLOBAL or not CROSS_GROUP_PREFETCH,
                     "global tile prefixes require within-group prefetch")
    OPTIMIZE_ALIAS_C: tl.constexpr = C_STAGING_MODE == 0 and BLOCK_M == 256 and BLOCK_N == 256 and NUM_BUFFERS == 2
    # Cross-tile prefetch with dedicated C staging also bounds operand
    # lifetimes. Otherwise the scheduler may hoist each K block's TDM refill and
    # its workgroup barrier ahead of most of the block's dots, then read LDS
    # operands far ahead of their dots, which raises register pressure and
    # slows the 128x256 tile.
    LIMIT_DOT_LIFETIME: tl.constexpr = (OPTIMIZE_CROSS_TILE or OPTIMIZE_ALIAS_C
                                        or (CROSS_TILE_PREFETCH and C_STAGING_MODE == 1))
    DIRECT_LOAD_OFFSETS: tl.constexpr = OPTIMIZE_CROSS_TILE and L2_PREFETCH_DISTANCE == 0
    K_BLOCKS_PER_LOOP: tl.constexpr = 1 if CROSS_GROUP_PREFETCH else NUM_BUFFERS
    NUM_SUBTILES: tl.constexpr = 4
    SUBTILE_LEN: tl.constexpr = BLOCK_K // NUM_SUBTILES
    K_ITERS: tl.constexpr = K // BLOCK_K
    USE_FULL_C_TILE: tl.constexpr = (NUM_BUFFERS * BLOCK_K) % BLOCK_N == 0
    tl.static_assert(K % BLOCK_K == 0, "K must be divisible by BLOCK_K")
    tl.static_assert(K_ITERS >= NUM_BUFFERS, "K must cover the TDM pipeline")
    tl.static_assert(SUBTILE_LEN == 32, "BLOCK_K must be 128 for the first TDM schedule")

    pid = _remap_grouped_program_id(tl.program_id(0), NUM_PROGRAMS, XCD_REMAP_MODE, NUM_XCDS, XCD_CHUNK)
    tile_idx = pid
    last_problem_end = 0
    num_n_tiles = tl.cdiv(N, BLOCK_N)

    a_dtype: tl.constexpr = TABLE_DTYPE if POINTER_TABLES else tlx.dtype_of(a_packed)
    b_dtype: tl.constexpr = TABLE_DTYPE if POINTER_TABLES else tlx.dtype_of(b_t)
    c_dtype: tl.constexpr = TABLE_DTYPE if POINTER_TABLES else tlx.dtype_of(c_packed)
    a_buf = _local_alloc((BLOCK_M, BLOCK_K), a_dtype, NUM_BUFFERS)
    b_buf = _local_alloc((BLOCK_N, BLOCK_K), b_dtype, NUM_BUFFERS, padding=16)
    # TLXRewriteLocalAlias only accepts size-mismatched shared aliases when
    # the backing allocation is an integer multiple of the alias.  Reuse A only
    # when that ratio is legal.  Otherwise store C in BLOCK_K-wide chunks that
    # are each small enough to alias A.  Reusing B can satisfy the size check
    # for asymmetric tiles, but B's TDM-load/dot-transpose layout constraints
    # conflict with C's TDM-store layout constraints.
    if HYBRID_TILE_PREFETCH:
        # Two 16-KiB output slots fit alongside the input rings. TDM drains
        # one chunk while the other is filled, leaving prefetched A/B intact.
        c_buf = _local_alloc((32, BLOCK_N), c_dtype, 2)
    elif C_STAGING_MODE == 1:
        tl.static_assert(USE_FULL_C_TILE, "dedicated C staging currently requires a full C buffer")
        c_buf = _local_alloc((BLOCK_M, BLOCK_N), c_dtype, 1)
    elif USE_FULL_C_TILE:
        c_buf = _local_alloc((BLOCK_M, BLOCK_N), c_dtype, 1, reuse=a_buf)
    else:
        tl.static_assert(BLOCK_N == 2 * BLOCK_K, "split C store currently supports BLOCK_N == 2 * BLOCK_K")
        c_buf = _local_alloc((BLOCK_M, BLOCK_K), c_dtype, 1, reuse=a_buf)

    group_primed = False
    if CROSS_GROUP_PREFETCH:
        # Keep four upcoming boundaries available across output stores. Refill
        # the window in a tile's tail so group entry needs no metadata load.
        if POINTER_TABLES:
            # Pointer-table matrices start at row zero. Carry their M sizes
            # instead of packed boundaries; no prefix-sum buffer is needed.
            carried_m_start = tl.full((), 0, tl.int32)
            carried_m_end = tl.load(group_offsets, mask=group_size > 0, other=0)
            carried_following_m_end = tl.load(group_offsets + 3, mask=group_size > 1, other=0)
            carried_third_m_end = tl.load(group_offsets + 6, mask=group_size > 2, other=0)
            carried_fourth_m_end = tl.load(group_offsets + 9, mask=group_size > 3, other=0)
        else:
            carried_m_start = tl.load(group_offsets)
            carried_m_end = tl.load(group_offsets + 1, mask=group_size > 0, other=0)
            carried_following_m_end = tl.load(group_offsets + tl.minimum(2, group_size))
            carried_third_m_end = tl.load(group_offsets + tl.minimum(3, group_size))
            carried_fourth_m_end = tl.load(group_offsets + tl.minimum(4, group_size))
    for g in range(group_size):
        if CROSS_GROUP_PREFETCH:
            m_start, m_end = carried_m_start, carried_m_end
            following_m_end = carried_following_m_end
            third_m_end = carried_third_m_end
            fourth_m_end = carried_fourth_m_end
            prefetched_boundary = g + 4 >= group_size
        elif POINTER_TABLES:
            m_start = tl.full((), 0, tl.int32)
            m_end = tl.load(group_offsets + 3 * g)
        else:
            m_start = tl.load(group_offsets + g)
            m_end = tl.load(group_offsets + g + 1)
        gm = m_end - m_start
        if POINTER_TABLES:
            group_stride_am = tl.multiple_of(tl.load(group_lds + 3 * g), 8)
            group_stride_bn = tl.multiple_of(tl.load(group_lds + 3 * g + 1), 8)
            if ALLOW_MN_TAILS:
                group_stride_cm = tl.load(group_lds + 3 * g + 2)
            else:
                group_stride_cm = tl.multiple_of(tl.load(group_lds + 3 * g + 2), 8)
        else:
            group_stride_am, group_stride_bn, group_stride_cm = stride_am, stride_bn, stride_cm

        num_m_tiles = tl.cdiv(gm, BLOCK_M)
        num_tiles = num_m_tiles * num_n_tiles
        if TILE_LIMIT > 0:
            if TILE_LIMIT_IS_GLOBAL:
                num_tiles = tl.maximum(0, tl.minimum(num_tiles, TILE_LIMIT - last_problem_end))
            else:
                num_tiles = tl.minimum(num_tiles, TILE_LIMIT)
        group_base_m = m_start.to(tl.int64) * group_stride_am
        group_base_c = m_start.to(tl.int64) * group_stride_cm
        group_base_b = g.to(tl.int64) * stride_bg
        a_group = _grouped_gemm_matrix_pointer(a_packed, g, group_base_m, POINTER_TABLES, TABLE_DTYPE)
        b_group = _grouped_gemm_matrix_pointer(b_t, g, group_base_b, POINTER_TABLES, TABLE_DTYPE)
        c_group = _grouped_gemm_matrix_pointer(c_packed, g, group_base_c, POINTER_TABLES, TABLE_DTYPE)

        a_desc_base = tl.make_tensor_descriptor(
            a_group,
            # The launcher validates exact BLOCK_K coverage. Keeping the K
            # extent static avoids rebuilding dynamic bounds at every TDM issue.
            shape=[gm, K],
            strides=[group_stride_am, tl.constexpr(1)],
            block_shape=[BLOCK_M, BLOCK_K],
        )
        b_desc_base = tl.make_tensor_descriptor(
            b_group,
            shape=[N, K],
            strides=[group_stride_bn, tl.constexpr(1)],
            block_shape=[BLOCK_N, BLOCK_K],
        )
        if USE_FULL_C_TILE:
            c_desc_base = tl.make_tensor_descriptor(
                c_group,
                shape=[gm, N],
                strides=[group_stride_cm, tl.constexpr(1)],
                block_shape=[32 if HYBRID_TILE_PREFETCH else BLOCK_M, BLOCK_N],
            )
        else:
            c_desc_base = tl.make_tensor_descriptor(
                c_group,
                shape=[gm, N],
                strides=[group_stride_cm, tl.constexpr(1)],
                # Match the BLOCK_K-wide LDS alias above: when a full C tile
                # cannot legally alias the A ring, store its two halves. This
                # is an aliasing constraint, not a store-efficiency choice.
                block_shape=[BLOCK_M, BLOCK_K],
            )

        if CROSS_TILE_PREFETCH:
            # Prime only when the predecessor did not provide K0/K1. The
            # cross-group mode also carries inputs across group boundaries.
            if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles and (not CROSS_GROUP_PREFETCH
                                                                                             or not group_primed):
                if HYBRID_TILE_PREFETCH:
                    # Retire the previous group's outstanding output chunks.
                    tlx.tdm_async_wait(0)
                first_off_m, first_off_n = _grouped_tile_offsets(tile_idx, last_problem_end, num_m_tiles, num_n_tiles,
                                                                 GROUP_M, BLOCK_M, BLOCK_N)
                if ALLOW_MN_TAILS and DIRECT_LOAD_OFFSETS:
                    # Keep the group address and fold tile offsets into each
                    # load, as in the full-tile path. Only bounds vary per tile.
                    prime_a_desc = tlx.tdm_update_tensor_descriptor(a_desc_base,
                                                                set_bounds=[tl.maximum(gm - first_off_m, 0), K])
                    prime_b_desc = tlx.tdm_update_tensor_descriptor(b_desc_base,
                                                                set_bounds=[tl.maximum(N - first_off_n, 0), K])
                    prime_m, prime_n = first_off_m, first_off_n
                elif ALLOW_MN_TAILS:
                    # Clamp once at tile entry, keeping K-loop updates address-only.
                    prime_a_desc = tlx.tdm_update_tensor_descriptor(a_desc_base, add_offsets=[first_off_m, 0],
                                                                clamp_bounds=True)
                    prime_b_desc = tlx.tdm_update_tensor_descriptor(b_desc_base, add_offsets=[first_off_n, 0],
                                                                clamp_bounds=True)
                    prime_m, prime_n = 0, 0
                else:
                    prime_a_desc, prime_b_desc = a_desc_base, b_desc_base
                    prime_m, prime_n = first_off_m, first_off_n
                _tdm_issue_loads_unpredicated(
                    prime_a_desc,
                    prime_b_desc,
                    a_buf,
                    b_buf,
                    0,
                    prime_m,
                    prime_n,
                    BLOCK_K,
                    NUM_BUFFERS,
                    CLUSTER_SIZE,
                    CLUSTER_MULTICAST,
                )
                # Fold the tile position into each fused load to shorten
                # descriptor lifetimes. L2 prefetch retains the positioned path.
                if ALLOW_MN_TAILS:
                    first_a_desc, first_b_desc = prime_a_desc, prime_b_desc
                    first_load_m, first_load_n = prime_m, prime_n
                elif DIRECT_LOAD_OFFSETS:
                    first_a_desc, first_b_desc = a_desc_base, b_desc_base
                    first_load_m, first_load_n = first_off_m, first_off_n
                else:
                    first_a_desc = tlx.tdm_update_tensor_descriptor(a_desc_base, add_offsets=[first_off_m, 0])
                    first_b_desc = tlx.tdm_update_tensor_descriptor(b_desc_base, add_offsets=[first_off_n, 0])
                    first_load_m, first_load_n = 0, 0
                _tdm_issue_loads_unpredicated(
                    first_a_desc,
                    first_b_desc,
                    a_buf,
                    b_buf,
                    1,
                    first_load_m,
                    first_load_n,
                    BLOCK_K,
                    NUM_BUFFERS,
                    CLUSTER_SIZE,
                    CLUSTER_MULTICAST,
                )
                tlx.tdm_async_wait(NUM_BUFFERS - 1)

        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            off_m, off_n = _grouped_tile_offsets(tile_idx, last_problem_end, num_m_tiles, num_n_tiles, GROUP_M, BLOCK_M,
                                                 BLOCK_N)
            if DIRECT_LOAD_OFFSETS:
                a_desc, b_desc = a_desc_base, b_desc_base
                if ALLOW_MN_TAILS:
                    a_desc = tlx.tdm_update_tensor_descriptor(a_desc, set_bounds=[tl.maximum(gm - off_m, 0), K])
                    b_desc = tlx.tdm_update_tensor_descriptor(b_desc, set_bounds=[tl.maximum(N - off_n, 0), K])
                load_off_m, load_off_n = off_m, off_n
            else:
                a_desc = tlx.tdm_update_tensor_descriptor(a_desc_base, add_offsets=[off_m, 0], clamp_bounds=ALLOW_MN_TAILS)
                b_desc = tlx.tdm_update_tensor_descriptor(b_desc_base, add_offsets=[off_n, 0], clamp_bounds=ALLOW_MN_TAILS)
                load_off_m, load_off_n = 0, 0

            producer = 0
            consumer = 0

            if C_STAGING_MODE == 0 and not HYBRID_TILE_PREFETCH:
                # The previous tile's async C store may still be reading from
                # c_buf, which aliases a_buf. Delay the drain until the next
                # actual LDS overwrite hazard instead of waiting immediately
                # after the store.
                tlx.tdm_async_wait(0)

            if not CROSS_TILE_PREFETCH:
                # Prime all ring slots up front so the first consumer load only
                # waits until the oldest TDM op is complete, leaving newer
                # slots in flight.
                for _ in tl.static_range(NUM_BUFFERS):
                    producer = _tdm_issue_loads_unpredicated(
                        a_desc,
                        b_desc,
                        a_buf,
                        b_buf,
                        producer,
                        0,
                        0,
                        BLOCK_K,
                        NUM_BUFFERS,
                        CLUSTER_SIZE,
                        CLUSTER_MULTICAST,
                    )
                # With dedicated C staging, the previous C store is older than
                # these input groups. This count-based wait retires that store
                # and the oldest input group before the first LDS read.
                tlx.tdm_async_wait(NUM_BUFFERS - 1)

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            epilogue_lb = K_ITERS - (NUM_BUFFERS - 1)
            a0, b0 = _tdm_load_subtile(a_buf, b_buf, consumer, 0, NUM_BUFFERS, BLOCK_M, BLOCK_N, SUBTILE_LEN)

            if CROSS_TILE_PREFETCH:
                if not OPTIMIZE_CROSS_TILE:
                    next_tile_idx = tile_idx + NUM_PROGRAMS
                    group_end = last_problem_end + num_tiles
                    has_next = next_tile_idx < group_end
                    safe_next_tile_idx = min(next_tile_idx, group_end - 1)
                    next_off_m, next_off_n = _grouped_tile_offsets(safe_next_tile_idx, last_problem_end, num_m_tiles,
                                                                   num_n_tiles, GROUP_M, BLOCK_M, BLOCK_N)
                    if DIRECT_LOAD_OFFSETS:
                        next_a_desc, next_b_desc = a_desc_base, b_desc_base
                        next_load_m, next_load_n = next_off_m, next_off_n
                    else:
                        next_a_desc = tlx.tdm_update_tensor_descriptor(a_desc_base, add_offsets=[next_off_m, 0],
                                                                   clamp_bounds=ALLOW_MN_TAILS)
                        next_b_desc = tlx.tdm_update_tensor_descriptor(b_desc_base, add_offsets=[next_off_n, 0],
                                                                   clamp_bounds=ALLOW_MN_TAILS)
                        next_load_m, next_load_n = 0, 0

                steady_end = K_ITERS - NUM_BUFFERS
                # Producer and consumer are affine functions of the canonical
                # loop IV; deriving them avoids two scalar loop-carried values.
                # Cross-group lookahead keeps one K block per loop to limit
                # live state. Other paths retain ring-sized chunks; the
                # host contract makes steady_end divisible by NUM_BUFFERS.
                chunk_end = steady_end // K_BLOCKS_PER_LOOP
                for chunk in tl.range(0, chunk_end):
                    for phase in tl.static_range(K_BLOCKS_PER_LOOP):
                        i = chunk * K_BLOCKS_PER_LOOP + phase
                        producer_i = i + NUM_BUFFERS
                        acc, a3, b3 = _tdm_accumulate_subtiles(acc, a0, b0, a_desc, b_desc, a_buf, b_buf, i, producer_i,
                                                               L2_PREFETCH_DISTANCE, BLOCK_K, NUM_BUFFERS, BLOCK_M,
                                                               BLOCK_N, SUBTILE_LEN, LIMIT_DOT_LIFETIME)
                        # One cluster rendezvous per ring rotation keeps the
                        # members' multicast requests matching; the other
                        # refills need only the local slot-reuse barrier.
                        _tdm_issue_loads_unpredicated(
                            a_desc,
                            b_desc,
                            a_buf,
                            b_buf,
                            producer_i,
                            load_off_m,
                            load_off_n,
                            BLOCK_K,
                            NUM_BUFFERS,
                            CLUSTER_SIZE,
                            CLUSTER_MULTICAST,
                            CLUSTER_RENDEZVOUS=phase == 0,
                        )
                        acc, a0, b0 = _tdm_wait_and_finish_k_block(acc, a3, b3, a_buf, b_buf, i + 1, NUM_BUFFERS,
                                                                   BLOCK_M, BLOCK_N, SUBTILE_LEN, LIMIT_DOT_LIFETIME)

                if CROSS_GROUP_PREFETCH:
                    if not prefetched_boundary:
                        if POINTER_TABLES:
                            carried_fourth_m_end = tl.load(group_offsets + 3 * (g + 4))
                        else:
                            carried_fourth_m_end = tl.load(group_offsets + g + 5)
                        prefetched_boundary = True
                    # Discover the next tile only after the steady K loop, so its
                    # descriptors are not live through the main matrix schedule.
                    tlx.amd_sched_barrier()
                    next_tile_idx = tile_idx + NUM_PROGRAMS
                    next_group = g
                    next_group_start = last_problem_end
                    next_group_end = last_problem_end + num_tiles
                    next_m_start = m_start
                    next_gm = gm
                    next_num_m_tiles = num_m_tiles
                    while next_tile_idx >= next_group_end and next_group + 1 < group_size:
                        next_group += 1
                        if not POINTER_TABLES:
                            next_m_start += next_gm
                        if next_group == g + 1:
                            next_m_end = following_m_end
                        elif next_group == g + 2:
                            next_m_end = third_m_end
                        elif next_group == g + 3:
                            next_m_end = fourth_m_end
                        elif POINTER_TABLES:
                            next_m_end = tl.load(group_offsets + 3 * next_group)
                        else:
                            next_m_end = tl.load(group_offsets + next_group + 1)
                        next_gm = next_m_end - next_m_start
                        next_num_m_tiles = tl.cdiv(next_gm, BLOCK_M)
                        next_group_start = next_group_end
                        next_group_end += next_num_m_tiles * num_n_tiles
                    has_next = next_tile_idx < next_group_end
                    # Keep descriptor dimensions and tile arithmetic valid even
                    # when the final groups are empty and these loads are disabled.
                    next_group = tl.where(has_next, next_group, g)
                    next_group_start = tl.where(has_next, next_group_start, last_problem_end)
                    next_m_start = tl.where(has_next, next_m_start, m_start)
                    next_gm = tl.where(has_next, next_gm, gm)
                    next_num_m_tiles = tl.where(has_next, next_num_m_tiles, num_m_tiles)
                    safe_next_tile_idx = tl.where(has_next, next_tile_idx, tile_idx)
                    next_off_m, next_off_n = _grouped_tile_offsets(safe_next_tile_idx, next_group_start,
                                                                   next_num_m_tiles, num_n_tiles, GROUP_M, BLOCK_M,
                                                                   BLOCK_N)
                    next_a_group = _grouped_gemm_matrix_pointer(a_packed, next_group,
                                                                next_m_start.to(tl.int64) * group_stride_am,
                                                                POINTER_TABLES, TABLE_DTYPE)
                    next_b_group = _grouped_gemm_matrix_pointer(b_t, next_group,
                                                                next_group.to(tl.int64) * stride_bg, POINTER_TABLES,
                                                                TABLE_DTYPE)
                    if POINTER_TABLES:
                        next_stride_am = tl.multiple_of(tl.load(group_lds + 3 * next_group), 8)
                        next_stride_bn = tl.multiple_of(tl.load(group_lds + 3 * next_group + 1), 8)
                    else:
                        next_stride_am, next_stride_bn = group_stride_am, group_stride_bn
                    next_a_desc = tl.make_tensor_descriptor(next_a_group, shape=[next_gm, K],
                                                            strides=[next_stride_am,
                                                                     tl.constexpr(1)], block_shape=[BLOCK_M, BLOCK_K])
                    next_b_desc = tl.make_tensor_descriptor(next_b_group, shape=[N, K],
                                                            strides=[next_stride_bn,
                                                                     tl.constexpr(1)], block_shape=[BLOCK_N, BLOCK_K])
                    next_load_m, next_load_n = next_off_m, next_off_n
                    group_primed = has_next
                    tlx.amd_sched_barrier()
                elif HYBRID_TILE_PREFETCH:
                    # Keep only the current group's descriptors alive.
                    tlx.amd_sched_barrier()
                    next_tile_idx = tile_idx + NUM_PROGRAMS
                    group_end = last_problem_end + num_tiles
                    has_next = next_tile_idx < group_end
                    safe_next_tile_idx = min(next_tile_idx, group_end - 1)
                    next_off_m, next_off_n = _grouped_tile_offsets(safe_next_tile_idx, last_problem_end, num_m_tiles,
                                                                   num_n_tiles, GROUP_M, BLOCK_M, BLOCK_N)
                    next_a_desc, next_b_desc = a_desc_base, b_desc_base
                    next_load_m, next_load_n = next_off_m, next_off_n
                    tlx.amd_sched_barrier()

                if ALLOW_MN_TAILS and OPTIMIZE_CROSS_TILE:
                    # Both within-group and cross-group lookahead need the next
                    # tile's remaining extents, not the current tile's bounds.
                    if DIRECT_LOAD_OFFSETS:
                        next_rows = next_gm if CROSS_GROUP_PREFETCH else gm
                        next_a_desc = tlx.tdm_update_tensor_descriptor(
                            next_a_desc, set_bounds=[tl.maximum(next_rows - next_off_m, 0), K])
                        next_b_desc = tlx.tdm_update_tensor_descriptor(next_b_desc,
                                                                   set_bounds=[tl.maximum(N - next_off_n, 0), K])
                    else:
                        next_a_desc = tlx.tdm_update_tensor_descriptor(next_a_desc, add_offsets=[next_off_m, 0],
                                                                   clamp_bounds=True)
                        next_b_desc = tlx.tdm_update_tensor_descriptor(next_b_desc, add_offsets=[next_off_n, 0],
                                                                   clamp_bounds=True)
                        next_load_m, next_load_n = 0, 0

                # Peel one full ring rotation. Once a current-tile slot has
                # been read into registers, recycle it for the matching K
                # block of the next tile handled by this persistent program.
                # Prefer the late unroll hint over static_range. Early
                # expansion lets LICM hoist both iterations' LDS view setup
                # across the group loop, increasing C-store barrier skew.
                for j in tl.range(0, NUM_BUFFERS, loop_unroll_factor=NUM_BUFFERS):
                    consumer_j = steady_end + j
                    acc, a3, b3 = _tdm_accumulate_subtiles(acc, a0, b0, a_desc, b_desc, a_buf, b_buf, consumer_j, j, 0,
                                                           BLOCK_K, NUM_BUFFERS, BLOCK_M, BLOCK_N, SUBTILE_LEN,
                                                           LIMIT_DOT_LIFETIME)
                    _tdm_issue_loads(
                        next_a_desc,
                        next_b_desc,
                        a_buf,
                        b_buf,
                        j,
                        next_load_m,
                        next_load_n,
                        has_next,
                        BLOCK_K,
                        NUM_BUFFERS,
                        CLUSTER_SIZE,
                        CLUSTER_MULTICAST,
                    )
                    acc, a0, b0 = _tdm_wait_and_finish_k_block(acc, a3, b3, a_buf, b_buf, consumer_j + 1, NUM_BUFFERS,
                                                               BLOCK_M, BLOCK_N, SUBTILE_LEN, LIMIT_DOT_LIFETIME)
            else:
                for i in tl.range(0, K_ITERS):
                    acc, a3, b3 = _tdm_accumulate_subtiles(acc, a0, b0, a_desc, b_desc, a_buf, b_buf, consumer,
                                                           producer, L2_PREFETCH_DISTANCE, BLOCK_K, NUM_BUFFERS,
                                                           BLOCK_M, BLOCK_N, SUBTILE_LEN, LIMIT_DOT_LIFETIME)
                    consumer += 1
                    pred = (i + 1) - epilogue_lb
                    pred = (pred >> 31) & 1
                    producer = _tdm_issue_loads(
                        a_desc,
                        b_desc,
                        a_buf,
                        b_buf,
                        producer,
                        0,
                        0,
                        pred,
                        BLOCK_K,
                        NUM_BUFFERS,
                        CLUSTER_SIZE,
                        CLUSTER_MULTICAST,
                    )
                    # Issue first so the next producer group can overlap the
                    # final WMMA, then wait until the older consumer group is
                    # complete.
                    acc, a0, b0 = _tdm_wait_and_finish_k_block(acc, a3, b3, a_buf, b_buf, consumer, NUM_BUFFERS,
                                                               BLOCK_M, BLOCK_N, SUBTILE_LEN, LIMIT_DOT_LIFETIME)

            if HYBRID_TILE_PREFETCH:
                tlx.amd_sched_barrier()
                for part in tl.static_range(BLOCK_M // 32):
                    if part >= 2:
                        # The older output must finish before its slot is
                        # overwritten. Keep the newer chunk in flight.
                        tlx.tdm_async_wait(1)
                    c_part = _tdm_c_store_chunk(acc, part)
                    c_part = c_part.to(c_dtype)
                    c_view = c_buf[part % 2]
                    c_desc = tlx.tdm_update_tensor_descriptor(c_desc_base, add_offsets=[off_m + part * 32, off_n],
                                                          clamp_bounds=ALLOW_MN_TAILS)
                    tlx.local_store(c_view, c_part)
                    _tdm_store(c_desc, c_view, [0, 0], clamp_bounds=False)
                # The last two output stores overlap the next tile's entry.
                # Its input waits also retire them before C staging is reused.
            elif OPTIMIZE_CROSS_TILE:
                # Direct C stores leave both input rings intact without a
                # full C tile in LDS or serialized stores through a small one.
                tlx.amd_sched_barrier()
                cols = off_n + tl.arange(0, BLOCK_N)
                if POINTER_TABLES:
                    rows = off_m.to(tl.int64) + tl.arange(0, BLOCK_M)
                    c_ptrs = c_group + rows[:, None] * group_stride_cm + cols[None, :]
                else:
                    rows = (m_start + off_m).to(tl.int64) + tl.arange(0, BLOCK_M)
                    c_ptrs = c_packed + rows[:, None] * group_stride_cm + cols[None, :]
                c = acc.to(c_dtype)
                tlx.amd_sched_barrier()
                if ALLOW_MN_TAILS:
                    tl.store(c_ptrs, c, mask=(rows[:, None] < gm) & (cols[None, :] < N))
                else:
                    tl.store(c_ptrs, c)

            else:
                c_view = c_buf[0]
                c = acc.to(c_dtype)
                # The descriptor update is pure, so LICM otherwise hoists it into
                # the tile preheader and lengthens its live range through the K
                # loop. Keep it in the epilogue to avoid an extra gfx1250 VGPR-MSB
                # mode transition in the steady body.
                tlx.amd_sched_barrier()
                c_desc = tlx.tdm_update_tensor_descriptor(c_desc_base, add_offsets=[off_m, off_n],
                                                      clamp_bounds=ALLOW_MN_TAILS)
                tlx.amd_sched_barrier()
                if USE_FULL_C_TILE:
                    tlx.local_store(c_view, c)
                    _tdm_store(c_desc, c_view, [0, 0], clamp_bounds=False)
                else:
                    c_pair = tl.reshape(c, (BLOCK_M, 2, BLOCK_K)).permute(0, 2, 1)
                    c0, c1 = tl.split(c_pair)
                    tlx.local_store(c_view, c0)
                    _tdm_store(c_desc, c_view, [0, 0], clamp_bounds=False)
                    # c1 reuses the same LDS view immediately, so this wait is
                    # still required; the second-half store is drained lazily.
                    tlx.tdm_async_wait(0)
                    tlx.local_store(c_view, c1)
                    _tdm_store(c_desc, c_view, [0, BLOCK_K], clamp_bounds=ALLOW_MN_TAILS)

            tile_idx += NUM_PROGRAMS

        last_problem_end += num_tiles
        if CROSS_GROUP_PREFETCH:
            if not prefetched_boundary:
                # Groups with no tile still advance the boundary pipeline.
                if POINTER_TABLES:
                    carried_fourth_m_end = tl.load(group_offsets + 3 * (g + 4))
                else:
                    carried_fourth_m_end = tl.load(group_offsets + g + 5)
            if POINTER_TABLES:
                carried_m_start = tl.full((), 0, tl.int32)
            else:
                carried_m_start = m_end
            carried_m_end = following_m_end
            carried_following_m_end, carried_third_m_end = third_m_end, fourth_m_end


@triton.jit
def grouped_gemm_tdm_list_kernel(
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    group_gemm_sizes,
    g_lds,
    group_size,
    K: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    L2_PREFETCH_DISTANCE: tl.constexpr,
    C_STAGING_MODE: tl.constexpr,
    CROSS_TILE_PREFETCH: tl.constexpr,
    XCD_REMAP_MODE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    XCD_CHUNK: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr = 1,
    CLUSTER_MULTICAST: tl.constexpr = True,
    ALLOW_MN_TAILS: tl.constexpr = True,
    TABLE_DTYPE: tl.constexpr = tl.float16,
    TILE_LIMIT: tl.constexpr = 0,
    TILE_LIMIT_IS_GLOBAL: tl.constexpr = False,
    ENABLE_WMMA_QUEUING: tl.constexpr = False,
):
    """Ragged-M GEMM over independently allocated A/B/C matrices.

    A is row-major [M_g, K], B is column-major [K, N], and C is row-major
    [M_g, N]. The first six arguments match gfx950 grouped_gemm_kernel:
    three int64 pointer tables, int32 [G, 3] sizes (M, N, K), int32 [G, 3]
    leading strides (lda, ldb, ldc), and the group count. Flat tables work too.
    The caller must validate common N/K, K matching the constexpr argument,
    full K tiles covering NUM_BUFFERS, 16-byte-aligned matrix bases, and A/B
    leading strides divisible by 8. M/N tails and arbitrary C leading strides
    are supported with cluster size 1. Set ALLOW_MN_TAILS=False only when M/N
    cover full tiles and ldc is divisible by 8; clustering requires this mode.
    No offsets, descriptor buffers, or matrix repacking are required.
    """
    N = tl.load(group_gemm_sizes + 1)
    if ENABLE_WMMA_QUEUING:
        _enable_wmma_queuing()
    grouped_gemm_tdm_impl(
        group_a_ptrs,
        group_b_ptrs,
        group_c_ptrs,
        group_gemm_sizes,
        group_size,
        N,
        K,
        0,
        K,
        N,
        K,
        NUM_PROGRAMS,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        GROUP_M,
        NUM_BUFFERS,
        L2_PREFETCH_DISTANCE,
        C_STAGING_MODE,
        CROSS_TILE_PREFETCH,
        XCD_REMAP_MODE,
        NUM_XCDS,
        XCD_CHUNK,
        CLUSTER_SIZE,
        CLUSTER_MULTICAST,
        POINTER_TABLES=True,
        group_lds=g_lds,
        ALLOW_MN_TAILS=ALLOW_MN_TAILS,
        TABLE_DTYPE=TABLE_DTYPE,
        TILE_LIMIT=TILE_LIMIT,
        TILE_LIMIT_IS_GLOBAL=TILE_LIMIT_IS_GLOBAL,
    )


_SMALL_TILE_SHAPES = frozenset({
    (512, 6144, 6144),
    (512, 6144, 18432),
    (512, 6144, 15360),
    (3600, 128, 6144),
})

# Repeatable Stream-K wins measured on the 256-WGP device.
_STREAM_K_SHAPES = frozenset({
    (4112, 55296, 6144),
    (4112, 6144, 24576),
    (3600, 6144, 6144),
    (3600, 6144, 18432),
    (512, 6144, 6144),
    (512, 6144, 18432),
    (512, 36864, 6144),
    (512, 6144, 15360),
    (3600, 128, 6144),
})


def _tail_reduces_rounds(m, n, block_m, processors):
    """A small remainder is eligible only if padding adds a persistent round.

    This is a geometry gate, not a performance guarantee on unmeasured shapes.
    Use the selected main tile, not the smaller tail tile, to count work.
    """
    if m <= block_m or not 0 < m % block_m <= 16:
        return False
    workers = min(256, processors)
    n_tiles = triton.cdiv(n, 256)
    padded_tiles = triton.cdiv(m, block_m) * n_tiles
    aligned_tiles = (m // block_m) * n_tiles
    return triton.cdiv(aligned_tiles, workers) < triton.cdiv(padded_tiles, workers)


@triton.jit
def _small_tail_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    """One 16-row output tile per program, with an unsplit FP32 K reduction.

    Regular loads let the compiler manage the operand pipeline. This tail has
    no cluster synchronization, manual async ring, or intermediate rounding.
    A/B/C already point at the tail and retain their canonical strides.
    """
    rows = tl.arange(0, 16)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.full((16, BLOCK_N), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK_K)):
        offsets_k = start * BLOCK_K + ks
        a = tl.load(A + rows[:, None] * K + offsets_k[None, :], mask=(rows[:, None] < M) & (offsets_k[None, :] < K),
                    other=0)
        b = tl.load(B + offsets_k[:, None] + cols[None, :] * K, mask=(offsets_k[:, None] < K) & (cols[None, :] < N),
                    other=0)
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _initialize_metadata(storage, a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Each table starts at a 16-byte-aligned offset in one 128-byte allocation.
    tl.store(storage, a.to(tl.int64))
    tl.store(storage + 2, b.to(tl.int64))
    tl.store(storage + 4, c.to(tl.int64))
    sizes = (storage + 8).to(tl.pointer_type(tl.int32))
    strides = (storage + 10).to(tl.pointer_type(tl.int32))
    tl.store(sizes, M)
    tl.store(sizes + 1, N)
    tl.store(sizes + 2, K)
    tl.store(strides, K)
    tl.store(strides + 1, K)
    tl.store(strides + 2, N)


# Stream-K partitions the incomplete work round into K256 units. Each worker
# writes at most two FP32 tile fragments; a separate kernel reduces them in
# worker order. The compute pipeline reuses the grouped TDM/WMMA helpers.
def stream_k_plan(tile_count, k, workers):
    """Return complete-round tiles, remaining tiles and Stream-K workers."""
    stream_tiles = tile_count % workers
    if stream_tiles == 0 or k < 512:
        return tile_count, 0, 0
    full_tiles = tile_count - stream_tiles
    stream_workers = min(workers, stream_tiles * (k // 256))
    return full_tiles, stream_tiles, stream_workers


@triton.jit
def _streamk_accumulate(a_desc, b_desc, a_buf, b_buf, k_panels, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # K256 partitioning guarantees at least two K128 panels per fragment.
    for stage in tl.static_range(2):
        _tdm_issue_loads_unpredicated(a_desc, b_desc, a_buf, b_buf, stage, 0, 0, 128, 2)
    tlx.tdm_async_wait(1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    a0, b0 = _tdm_load_subtile(a_buf, b_buf, 0, 0, 2, BLOCK_M, BLOCK_N, 32)
    for consumer in range(k_panels):
        producer = consumer + 2
        acc, a3, b3 = _tdm_accumulate_subtiles(acc, a0, b0, a_desc, b_desc, a_buf, b_buf, consumer, producer, 0, 128, 2,
                                               BLOCK_M, BLOCK_N, 32, True)
        _tdm_issue_loads(a_desc, b_desc, a_buf, b_buf, producer, 0, 0, producer < k_panels, 128, 2)
        acc, a0, b0 = _tdm_wait_and_finish_k_block(acc, a3, b3, a_buf, b_buf, consumer + 1, 2, BLOCK_M, BLOCK_N, 32,
                                                   True)
    # Complete the input ring before a following fragment reuses its storage.
    tlx.tdm_async_wait(0)
    return acc


@triton.jit
def _streamk_output_chunk(acc, part: tl.constexpr):
    if acc.shape[0] == 256:
        return _tdm_c_store_chunk(acc, part)
    else:
        tl.static_assert(acc.shape[0] == 128)
        width: tl.constexpr = acc.shape[1]
        lo, hi = tl.split(tl.reshape(acc, (2, 64, width)).permute(1, 2, 0))
        half = lo if part < 2 else hi
        first, second = tl.split(tl.reshape(half, (2, 32, width)).permute(1, 2, 0))
        return first if part % 2 == 0 else second


@triton.jit
def _streamk_partials(A, B, Partials, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FULL_TILES: tl.constexpr,
                      STREAM_TILES: tl.constexpr, NUM_WORKERS: tl.constexpr, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr = 256, ENABLE_WMMA_QUEUING: tl.constexpr = False):
    if ENABLE_WMMA_QUEUING:
        _enable_wmma_queuing()
    K_UNITS: tl.constexpr = K // 256
    TOTAL_UNITS: tl.constexpr = STREAM_TILES * K_UNITS
    tl.static_assert(K % 256 == 0)
    tl.static_assert(STREAM_TILES <= NUM_WORKERS <= TOTAL_UNITS)
    worker = _remap_grouped_program_id(tl.program_id(0), NUM_WORKERS, 2, 8, 2)
    begin = (worker.to(tl.int64) * TOTAL_UNITS // NUM_WORKERS).to(tl.int32)
    end = ((worker.to(tl.int64) + 1) * TOTAL_UNITS // NUM_WORKERS).to(tl.int32)
    a_base = tl.make_tensor_descriptor(A, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, 128])
    b_base = tl.make_tensor_descriptor(B, shape=[N, K], strides=[K, 1], block_shape=[BLOCK_N, 128])
    a_buf = _local_alloc((BLOCK_M, 128), tl.bfloat16, 2)
    b_buf = _local_alloc((BLOCK_N, 128), tl.bfloat16, 2, padding=16)
    # The existing 32-row accumulator slice avoids a cross-wave conversion.
    # One FP32 slot fits alongside the input rings within the WGP LDS budget.
    c_buf = _local_alloc((32, BLOCK_N), tl.float32, 1)
    c_base = tl.make_tensor_descriptor(Partials, shape=[NUM_WORKERS * 2 * BLOCK_M, BLOCK_N], strides=[BLOCK_N, 1],
                                       block_shape=[32, BLOCK_N])
    slot = 0
    while begin < end:
        tile = begin // K_UNITS
        fragment_end = tl.minimum(end, (tile + 1) * K_UNITS)
        off_m, off_n = _grouped_tile_offsets(FULL_TILES + tile, 0, tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N), 4, BLOCK_M,
                                             BLOCK_N)
        k_start = (begin % K_UNITS) * 256
        a_desc = tlx.tdm_update_tensor_descriptor(a_base, add_offsets=[off_m, k_start], clamp_bounds=True)
        b_desc = tlx.tdm_update_tensor_descriptor(b_base, add_offsets=[off_n, k_start], clamp_bounds=True)
        acc = _streamk_accumulate(a_desc, b_desc, a_buf, b_buf, (fragment_end - begin) * 2, BLOCK_M, BLOCK_N)
        tlx.amd_sched_barrier()
        for part in tl.static_range(BLOCK_M // 32):
            if part > 0:
                tlx.tdm_async_wait(0)
            chunk = _streamk_output_chunk(acc, part)
            c_desc = tlx.tdm_update_tensor_descriptor(c_base, add_offsets=[(worker * 2 + slot) * BLOCK_M + part * 32, 0])
            tlx.local_store(c_buf[0], chunk)
            _tdm_store(c_desc, c_buf[0], [0, 0], clamp_bounds=False)
        begin = fragment_end
        slot += 1


@triton.jit
def _streamk_reduce(Partials, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FULL_TILES: tl.constexpr,
                    STREAM_TILES: tl.constexpr, NUM_WORKERS: tl.constexpr, BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr = 256, BLOCK_ELEMENTS: tl.constexpr = 1024):
    tile = tl.program_id(0)
    elements = tl.program_id(1) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    K_UNITS: tl.constexpr = K // 256
    TOTAL_UNITS: tl.constexpr = STREAM_TILES * K_UNITS
    tile_begin = tile.to(tl.int64) * K_UNITS
    # Invert floor(worker * TOTAL_UNITS / NUM_WORKERS). The half-open
    # interval endpoints ensure every read refers to a fragment that was written.
    first_worker = ((tile_begin + 1) * NUM_WORKERS - 1) // TOTAL_UNITS
    last_worker = ((tile_begin + K_UNITS) * NUM_WORKERS - 1) // TOTAL_UNITS
    values = tl.full((BLOCK_ELEMENTS, ), 0, tl.float32)
    for worker in range(first_worker, last_worker + 1):
        worker_begin = worker * TOTAL_UNITS // NUM_WORKERS
        slot = tl.where(worker_begin // K_UNITS == tile, 0, 1)
        offsets = (worker * 2 + slot) * (BLOCK_M * BLOCK_N) + elements
        values += tl.load(Partials + offsets)
    off_m, off_n = _grouped_tile_offsets(FULL_TILES + tile, 0, tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N), 4, BLOCK_M,
                                         BLOCK_N)
    rows = off_m + elements // BLOCK_N
    cols = off_n + elements % BLOCK_N
    tl.store(C + rows.to(tl.int64) * N + cols, values.to(tl.bfloat16), mask=(rows < M) & (cols < N))


def launch_stream_k(a, b, out, m, n, k, block_m, full_tiles, stream_tiles, workers):
    partials = torch.empty((workers, 2, block_m, 256), device=a.device, dtype=torch.float32)
    _streamk_partials[(workers, )](a, b, partials, m, n, k, full_tiles, stream_tiles, workers, block_m, num_warps=4,
                                   waves_per_eu=1, ENABLE_WMMA_QUEUING=block_m == 256)
    _streamk_reduce[(stream_tiles, triton.cdiv(block_m * 256, 1024))](partials, out, m, n, k, full_tiles, stream_tiles,
                                                                      workers, block_m, num_warps=4)


def _mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False, split_tail=False, tail_block_n=128,
        tail_block_k=128, tail_num_stages=3, stream_k=False):
    """Run ``a @ b`` with the measured hybrid schedule; no input repacking.

    Only the heuristic space is supported. ``b_static`` is accepted without
    changing synchronization: all launches use the current stream.
    """
    if space != "heuristic":
        raise InvalidInput(f"gfx1250 mm does not provide space={space!r}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise InvalidInput("gfx1250 mm requires compatible rank-2 operands")
    m, k = a.shape
    n = b.shape[1]
    if a.dtype != torch.bfloat16 or b.dtype != a.dtype:
        raise InvalidInput("gfx1250 mm requires BF16 operands")
    if a.device.type != "cuda" or a.device != b.device:
        raise InvalidInput("gfx1250 mm operands must share an AMD GPU")
    if min(m, n, k) <= 0 or k % 256:
        raise InvalidInput("gfx1250 mm requires positive M/N and K divisible by 256")
    if max(m, n, k) >= 1 << 31:
        raise InvalidInput("gfx1250 mm dimensions must fit in int32")
    if a.stride() != (k, 1) or b.stride() != (1, k):
        raise InvalidInput("gfx1250 mm requires canonical row-major A and column-major B")
    if any(t.data_ptr() % 16 for t in (a, b)):
        raise InvalidInput("gfx1250 mm operand base pointers must be 16-byte aligned")
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device
                or out.stride() != (n, 1) or out.data_ptr() % 16):
            raise InvalidInput("gfx1250 mm out must be an aligned canonical BF16 [M, N] tensor on the input GPU")
        if any(out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in (a, b)):
            raise InvalidInput("gfx1250 mm out must not share storage with an input")

    block_m = 128 if (m, n, k) in _SMALL_TILE_SHAPES else 256
    processors = torch.cuda.get_device_properties(a.device).multi_processor_count
    if stream_k == "heuristic":
        stream_k = processors == 256 and (m, n, k) in _STREAM_K_SHAPES
    if split_tail == "round_reduction":
        split_tail = _tail_reduces_rounds(m, n, block_m, processors)
    tail_rows = m % block_m if split_tail and m > block_m and 0 < m % block_m <= 16 else 0
    main_rows = m - tail_rows
    tile_count = triton.cdiv(main_rows, block_m) * triton.cdiv(n, 256)
    workers = min(256, processors)
    full_tiles, stream_tiles, stream_workers = stream_k_plan(tile_count, k, workers) if stream_k else (tile_count, 0, 0)
    num_programs = min(workers, full_tiles)
    if tile_count + num_programs >= 1 << 31:
        raise InvalidInput("gfx1250 mm tile count plus program count must fit in int32")
    with torch.cuda.device(a.device):
        if out is None:
            out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        if full_tiles:
            storage = torch.empty(16, device=a.device, dtype=torch.int64)
            ints = storage.view(torch.int32)
            _initialize_metadata[(1, )](storage, a, b, out, main_rows, n, k, num_warps=4)
            grouped_gemm_tdm_list_kernel[(num_programs, )](
                storage[:1], storage[2:3], storage[4:5], ints[16:19], ints[20:23],
                tl.constexpr(1) if block_m == 256 else 1, K=k, NUM_PROGRAMS=num_programs, BLOCK_M=block_m, BLOCK_N=256,
                BLOCK_K=128, GROUP_M=4, NUM_BUFFERS=2, L2_PREFETCH_DISTANCE=0,
                C_STAGING_MODE=0 if block_m == 256 else 1, CROSS_TILE_PREFETCH=True, XCD_REMAP_MODE=2, NUM_XCDS=8,
                XCD_CHUNK=2, CLUSTER_SIZE=1, CLUSTER_MULTICAST=False, ALLOW_MN_TAILS=bool(main_rows % block_m
                                                                                          or n % 256),
                TABLE_DTYPE=tl.bfloat16, TILE_LIMIT=full_tiles if stream_tiles else 0, num_warps=4, waves_per_eu=1,
                ENABLE_WMMA_QUEUING=block_m == 256)
        if stream_tiles:
            launch_stream_k(a, b, out, main_rows, n, k, block_m, full_tiles, stream_tiles, stream_workers)
        if tail_rows:
            _small_tail_kernel[(triton.cdiv(n, tail_block_n), )](a[main_rows:], b, out[main_rows:], tail_rows, n, k,
                                                                 BLOCK_N=tail_block_n, BLOCK_K=tail_block_k,
                                                                 num_warps=4, num_stages=tail_num_stages)
    return out


def mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False):
    """Run BF16 GEMM with measured Stream-K and small-row-tail selection."""
    return _mm(a, b, out=out, space=space, invariance=invariance, b_static=b_static, split_tail="round_reduction",
               stream_k="heuristic")
