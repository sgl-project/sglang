"""CuTeDSL kernel for fused MOE finalize with RMSNorm.

Used with FlashInfer TRTLLM NVFP4 MoE and Muse Spark post-expert
normalization.

The kernel fuses three operations per token:
1. Gather expert output from permuted positions (unpermute)
2. Apply weight-first RMSNorm (multiply by weight+1.0, then normalize)
3. Weighted accumulation across top-K experts

Uses vectorized 128-bit tiled copies (cute.copy with CopyUniversalOp) for
global memory loads and stores. TensorSSA is used for register-level
computation (weight scaling, sum-of-squares reduction, normalization).

Algorithm for each token (1 block or DSMEM cluster per token):
  For each group of experts in topK:
    - Gather expert output from gemm2_output[permuted_idx] (skip if -1)
    - Vectorized load of expert rows
    - Apply weight scaling: scaled = input * rms_norm_weight
    - Compute sum_sq per expert via local, warp, and CTA/DSMEM reduction
    - Compute inv_rms = rsqrt(sum_sq / hidden_dim + eps)
    - Normalize: normalized = scaled * inv_rms
    - Accumulate: output += expert_weight * normalized
  Convert the FP32 accumulator to the output dtype once.

The public API is ``FusedPostExpertNormWeightedSumTRTLLM`` in
``muse_spark_moe_finalize_all_reduce.py``.  This module exposes
the CuTeDSL kernel and its compilation cache; the borrowed TP push workspace
is ``sglang.srt.layers.communication.muse_spark_finalize_workspace``.
"""

import functools
import math

import torch

from sglang.kernels.arch import current_arch

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    HAS_CUTEDSL = True
except ImportError:
    HAS_CUTEDSL = False


# A fused all-reduce build up to this many tokens takes M at run time: one
# compile per launch structure instead of one per captured row count. The
# kernel only addresses through its layouts (no extent is read), so this is
# just the depth of the static layouts; larger M (prefill chunks) keep the
# exact-M build.
RUNTIME_NUM_TOKENS_MAX = 4096


def finalize_block_structure(
    num_tokens: int,
    num_threads: int,
    cluster_size: int,
    ar_world_size: int,
    ar_controller_count: int,
    ar_multicast: bool,
    ar_two_shot: bool,
) -> tuple[int, int, int, bool]:
    """Return (rows, group_width, num_workers, is_persistent) of a build."""
    # Two tokens per block (one row of threads each) where the grid would otherwise be
    # capped at the controller count; not for the multicast one-shot push, which
    # measured slower.
    rows = (
        2
        if ar_world_size > 0
        and cluster_size == 1
        and num_tokens > ar_controller_count
        and (ar_two_shot or not ar_multicast)
        and 2 * num_threads <= 1024
        else 1
    )
    # Four experts per group keep their loads in flight together under one barrier pair;
    # eight measured slower. Two-row blocks (1024 threads cap registers) and the standalone
    # finalize measured best with one.
    group_width = 4 if cluster_size > 1 or (ar_world_size > 0 and rows == 1) else 1
    # One block (a cluster of C CTAs) finalizes `rows` tokens and owns one epoch controller.
    num_workers = math.ceil(num_tokens / rows)
    is_persistent = (
        ar_world_size > 0 and num_workers * cluster_size > ar_controller_count
    )
    return rows, group_width, num_workers, is_persistent


def finalize_num_blocks(
    num_tokens,
    rows: int,
    cluster_size: int,
    is_persistent: bool,
    ar_controller_count: int,
):
    """Grid size at ``num_tokens`` rows (a Python int or a run-time Int32)."""
    if is_persistent:
        # A persistent build has more workers than controllers at every M it
        # serves, so the grid is the controller count.
        return ar_controller_count
    return (num_tokens + (rows - 1)) // rows * cluster_size


# =====================================================================
# CuTeDSL kernel
# =====================================================================

if HAS_CUTEDSL:
    # =================================================================
    # One-shot push AR helpers
    # =================================================================
    # All ranks use identical collective order and M/H. Wait on predecessor
    # completion before reading shared epochs or reusing inboxes (PDL wait).
    # Two slots suffice: publishing N+2 requires consuming N+1 from every peer;
    # each peer publishes N+1 only after its previous launch cleared N.

    AR_COPY_BITS = 128
    AR_VEC_SIZE = AR_COPY_BITS // cutlass.BFloat16.width
    AR_VEC_WORDS = AR_COPY_BITS // cutlass.Uint32.width

    def make_ar_compile_args(ar_world_size: int):
        """Compilation placeholders matching FinalizePushWorkspace.arguments()."""
        if not ar_world_size:
            return None

        from cutlass.cute.runtime import make_ptr

        def uint32_ptr():
            return make_ptr(
                cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16
            )

        return (
            tuple(uint32_ptr() for _ in range(ar_world_size)),  # peer inboxes
            uint32_ptr(),  # push plane phase word (EpochCounter, u64 as two u32)
            Int32(0),  # TP rank
            Int32(1),  # slot size in uint32 elements
            uint32_ptr(),  # local inbox
            uint32_ptr(),  # multicast inbox mapping
        )

    @dsl_user_op
    def _commit_epoch(ptr, value, *, loc=None, ip=None):
        # EpochCounter::commit: participants add 2^32 in total on the u64 phase word.
        llvm.inline_asm(
            None,
            [ptr.toint(loc=loc, ip=ip).ir_value(), value.ir_value(loc=loc, ip=ip)],
            "red.relaxed.gpu.global.add.u64 [$0], $1;",
            "l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def _store_multicast(ptr, a, b, c, d, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                ptr.toint(loc=loc, ip=ip).ir_value(),
                a.ir_value(),
                b.ir_value(),
                c.ir_value(),
                d.ir_value(),
            ],
            "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    # =================================================================
    # Push AR building blocks shared by the one-shot and two-shot exchanges
    # =================================================================

    def _peer_store_atom():
        return cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            cutlass.Uint32,
            num_bits_per_copy=AR_COPY_BITS,
            memory_order=cute.nvgpu.MemoryOrder.RELAXED,
            memory_scope=cute.nvgpu.MemoryScope.SYS,
        )

    def _peer_load_atom():
        return cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.Uint32,
            num_bits_per_copy=AR_COPY_BITS,
            memory_order=cute.nvgpu.MemoryOrder.RELAXED,
            memory_scope=cute.nvgpu.MemoryScope.SYS,
        )

    def _local_store_atom():
        return cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(),
            cutlass.Uint32,
            num_bits_per_copy=AR_COPY_BITS,
            memory_order=cute.nvgpu.MemoryOrder.WEAK,
            memory_scope=cute.nvgpu.MemoryScope.CTA,
        )

    @cute.jit
    def _vec_at(ptr):
        """The 16-byte vector at ptr as uint32 words; slot and output offsets are vector-aligned."""
        words = cute.recast_ptr(ptr, dtype=cutlass.Uint32)
        return cute.make_tensor(
            words.align(min_align=AR_COPY_BITS // 8), cute.make_layout((AR_VEC_WORDS,))
        )

    @cute.jit
    def _epoch_base(epoch, world: cutlass.Constexpr, slot_words):
        """Word offset of this launch's half of the double-buffered push slots."""
        return Int32(epoch & 1) * world * slot_words

    @cute.jit
    def _remap_sentinel(words):
        """+0 is the not-arrived sentinel: send a +0 word as 0x8000 (-0.0 in the low bf16)."""
        for v in cutlass.range_constexpr(AR_VEC_WORDS):
            value = words[v]
            if value == 0:
                value = cutlass.Uint32(0x8000)
            words[v] = value

    @cute.jit
    def _poll_arrived(load_atom, slots, values):
        """Spin until every word of every source slot is non-zero.
        slots: [AR_VEC_WORDS, num_sources] in gmem; values: the same shape in registers."""
        num_sources = cute.size(slots, mode=[1])
        # Issue all source probes before any load-dependent readiness test.
        # Ready slots stay intact until the consumer clears them.
        ready = False
        while not ready:
            for src in cutlass.range_constexpr(num_sources):
                cute.copy(load_atom, slots[None, src], values[None, src])
            ready = True
            for src in cutlass.range_constexpr(num_sources):
                for a in cutlass.range_constexpr(AR_VEC_WORDS):
                    ready = ready & (values[a, src] != 0)

    @cute.jit
    def _sum_ranks(values, result, world: cutlass.Constexpr):
        """Every rank's bf16 partial -> fp32 sum in rank order -> one bf16 rounding."""
        partials = cute.recast_tensor(values, cutlass.BFloat16)
        total = partials[None, 0].load().to(Float32)
        for src in cutlass.range_constexpr(1, world):
            total = total + partials[None, src].load().to(Float32)
        result.store(total.to(cutlass.BFloat16))

    @cute.jit
    def push_token(
        acc,
        ar,
        token,
        offset,
        threads: cutlass.Constexpr,
        hidden: cutlass.Constexpr,
        cluster: cutlass.Constexpr,
        epoch,
        multicast: cutlass.Constexpr,
    ):
        peers, _, rank, slot_words, _, mc_workspace = ar
        vec, iters = acc.shape
        assert cutlass.const_expr(vec == AR_VEC_SIZE), "Finalize AR requires vec=8"
        world = len(peers)
        base = _epoch_base(epoch, world, slot_words)
        expert_values = cute.make_rmem_tensor(
            cute.make_layout((vec,)), cutlass.BFloat16
        )
        packed = cute.recast_tensor(expert_values, cutlass.Uint32)
        store_atom = _peer_store_atom()
        # Publish this token without polling. Its inbox slot remains distinct from
        # every later token assigned to this persistent cluster.
        for p in cutlass.range_constexpr(iters):
            # Round once at the finalize boundary, then view pairs as Lamport words.
            expert_values.store(acc[None, p].load().to(cutlass.BFloat16))
            _remap_sentinel(packed)
            word = (token * hidden + offset + p * threads * cluster * vec) // 2
            if cutlass.const_expr(multicast):
                _store_multicast(
                    mc_workspace + base + rank * slot_words + word,
                    packed[0],
                    packed[1],
                    packed[2],
                    packed[3],
                )
            else:
                for dst in cutlass.range_constexpr(world):
                    ptr = peers[dst] + base + rank * slot_words + word
                    cute.copy(store_atom, packed, _vec_at(ptr))

    @cute.jit
    def reduce_token(
        output,
        ar,
        token,
        tidx: Int32,
        cta_rank: Int32,
        threads: cutlass.Constexpr,
        hidden: cutlass.Constexpr,
        cluster: cutlass.Constexpr,
        epoch,
    ):
        peers, _, _, slot_words, poll_workspace, _ = ar
        world = len(peers)
        base = _epoch_base(epoch, world, slot_words)
        # Interleave AR warps across CTAs.
        vector = (
            tidx // cute.arch.WARP_SIZE * cluster + cta_rank
        ) * cute.arch.WARP_SIZE + tidx % cute.arch.WARP_SIZE
        load_atom = _peer_load_atom()
        store_atom = _local_store_atom()
        assert cutlass.const_expr(threads % cute.arch.WARP_SIZE == 0)
        assert cutlass.const_expr(hidden % (threads * cluster * AR_VEC_SIZE) == 0)
        num_iters = hidden // (threads * cluster * AR_VEC_SIZE)
        vector_stride = threads * cluster * AR_VEC_WORDS
        word = token * (hidden // AR_VEC_SIZE * AR_VEC_WORDS) + vector * AR_VEC_WORDS
        # Per-thread partitions: [word, iteration] and [word, source, iteration].
        output_tensor = cute.make_tensor(
            cute.recast_ptr(
                output.iterator + token * hidden + vector * AR_VEC_SIZE,
                dtype=cutlass.Uint32,
            ).align(min_align=AR_COPY_BITS // 8),
            cute.make_layout((AR_VEC_WORDS, num_iters), stride=(1, vector_stride)),
        )
        poll_ptrs = cute.make_tensor(
            cute.recast_ptr(poll_workspace + base + word, dtype=cutlass.Uint32).align(
                min_align=AR_COPY_BITS // 8
            ),
            cute.make_layout(
                (AR_VEC_WORDS, world, num_iters),
                stride=(1, cute.assume(slot_words, divby=AR_VEC_WORDS), vector_stride),
            ),
        )
        rank_values = cute.make_rmem_tensor(
            cute.make_layout((AR_VEC_WORDS, world)), cutlass.Uint32
        )
        result = cute.make_rmem_tensor(
            cute.make_layout((AR_VEC_SIZE,)), cutlass.BFloat16
        )
        zero = cute.make_rmem_tensor(cute.make_layout((AR_VEC_WORDS,)), cutlass.Uint32)
        zero.fill(0)
        for vector_iter in cutlass.range_constexpr(num_iters):
            slots = poll_ptrs[None, None, vector_iter]
            _poll_arrived(load_atom, slots, rank_values)
            _sum_ranks(rank_values, result, world)
            cute.copy(
                store_atom,
                cute.recast_tensor(result, cutlass.Uint32),
                output_tensor[None, vector_iter],
            )
            for src in cutlass.range_constexpr(world):
                cute.copy(store_atom, zero, slots[None, src])

    # =================================================================
    # Two-shot push AR helpers (the 2shot_push protocol of custom_all_reduce.cuh)
    # =================================================================
    # Same borrowed push slots, epoch parity and empty word 0 as the one-shot
    # path. Slot (dst, src) holds two halves: [0, slot_words / 2) takes src's
    # partial of dst's column slice, [slot_words / 2, slot_words) takes src's
    # reduced slice src. Two epochs suffice for the same reason as one-shot:
    # every phase of launch N+1 waits on every peer's launch N+1 data.

    @cute.jit
    def _worker_token(token_start, token_stride, token_rows: cutlass.Constexpr, k):
        """Token of the worker's k-th (row, iteration) pair, rows fastest."""
        return token_start + k % token_rows + k // token_rows * token_stride

    @cute.jit
    def push_token_two_shot(
        acc,
        ar,
        token,
        offset,
        threads: cutlass.Constexpr,
        hidden: cutlass.Constexpr,
        cluster: cutlass.Constexpr,
        epoch,
    ):
        """Phase 1: each 8-column vector of this token's partial goes to the
        owner of its column slice (this rank included)."""
        peers, _, rank, slot_words, _, _ = ar
        vec, iters = acc.shape
        assert cutlass.const_expr(vec == AR_VEC_SIZE), "Finalize AR requires vec=8"
        world = len(peers)
        slice_cols = hidden // world
        slice_words = slice_cols // 2
        base = _epoch_base(epoch, world, slot_words) + rank * slot_words
        expert_values = cute.make_rmem_tensor(
            cute.make_layout((vec,)), cutlass.BFloat16
        )
        packed = cute.recast_tensor(expert_values, cutlass.Uint32)
        store_atom = _peer_store_atom()
        for p in cutlass.range_constexpr(iters):
            # Round once at the finalize boundary, then view pairs as Lamport words.
            expert_values.store(acc[None, p].load().to(cutlass.BFloat16))
            _remap_sentinel(packed)
            col = offset + p * threads * cluster * vec
            owner = col // slice_cols
            word = base + token * slice_words + (col - owner * slice_cols) // 2
            for dst in cutlass.range_constexpr(world):
                if owner == dst:
                    cute.copy(store_atom, packed, _vec_at(peers[dst] + word))

    @cute.jit
    def reduce_slice_two_shot(
        output,
        ar,
        token_start,
        token_stride,
        token_count,
        thread: Int32,
        num_threads: cutlass.Constexpr,
        hidden: cutlass.Constexpr,
        epoch,
        multicast: cutlass.Constexpr = False,
        token_rows: cutlass.Constexpr = 1,
        num_tokens=1 << 30,
    ):
        """Owner: every source's partial of this rank's slice -> fp32 sum in
        source order -> one bf16 rounding -> output and every peer's phase-2 half."""
        peers, _, rank, slot_words, poll_workspace, mc_workspace = ar
        world = len(peers)
        slice_cols = hidden // world
        slice_words = slice_cols // 2
        slice_vecs = slice_words // AR_VEC_WORDS
        epoch_base = _epoch_base(epoch, world, slot_words)
        half = slot_words // 2
        load_atom = _peer_load_atom()
        store_atom = _peer_store_atom()
        local_atom = _local_store_atom()
        rank_values = cute.make_rmem_tensor(
            cute.make_layout((AR_VEC_WORDS, world)), cutlass.Uint32
        )
        result = cute.make_rmem_tensor(
            cute.make_layout((AR_VEC_SIZE,)), cutlass.BFloat16
        )
        result_words = cute.recast_tensor(result, cutlass.Uint32)
        zero = cute.make_rmem_tensor(cute.make_layout((AR_VEC_WORDS,)), cutlass.Uint32)
        zero.fill(0)
        # (token, vector) items of every token this worker owns, over all its threads.
        for item in range(thread, token_count * slice_vecs, num_threads):
            token = _worker_token(
                token_start, token_stride, token_rows, item // slice_vecs
            )
            j = item % slice_vecs
            if token < num_tokens:
                word = token * slice_words + j * AR_VEC_WORDS
                # [word, source]: every rank's partial of this vector of my slice.
                slots = cute.make_tensor(
                    cute.recast_ptr(
                        poll_workspace + epoch_base + word, dtype=cutlass.Uint32
                    ).align(min_align=AR_COPY_BITS // 8),
                    cute.make_layout(
                        (AR_VEC_WORDS, world),
                        stride=(1, cute.assume(slot_words, divby=AR_VEC_WORDS)),
                    ),
                )
                _poll_arrived(load_atom, slots, rank_values)
                _sum_ranks(rank_values, result, world)
                # Remap before the local store too, so every rank holds identical bits.
                _remap_sentinel(result_words)
                if cutlass.const_expr(multicast):
                    # One store reaches slot (dst, rank) on every rank, this one included.
                    _store_multicast(
                        mc_workspace + epoch_base + rank * slot_words + half + word,
                        result_words[0],
                        result_words[1],
                        result_words[2],
                        result_words[3],
                    )
                else:
                    for dst in cutlass.range_constexpr(world):
                        if dst != rank:
                            cute.copy(
                                store_atom,
                                result_words,
                                _vec_at(
                                    peers[dst]
                                    + epoch_base
                                    + rank * slot_words
                                    + half
                                    + word
                                ),
                            )
                cute.copy(
                    local_atom,
                    result_words,
                    _vec_at(
                        output.iterator
                        + token * hidden
                        + rank * slice_cols
                        + j * AR_VEC_SIZE
                    ),
                )
                for src in cutlass.range_constexpr(world):
                    cute.copy(local_atom, zero, slots[None, src])

    @cute.jit
    def gather_slices_two_shot(
        output,
        ar,
        token_start,
        token_stride,
        token_count,
        thread: Int32,
        num_threads: cutlass.Constexpr,
        hidden: cutlass.Constexpr,
        epoch,
        multicast: cutlass.Constexpr = False,
        token_rows: cutlass.Constexpr = 1,
        num_tokens=1 << 30,
    ):
        """Every other owner's reduced slice of this token -> output; re-armed."""
        peers, _, rank, slot_words, poll_workspace, _ = ar
        world = len(peers)
        slice_cols = hidden // world
        slice_words = slice_cols // 2
        slice_vecs = slice_words // AR_VEC_WORDS
        epoch_base = _epoch_base(epoch, world, slot_words)
        half = slot_words // 2
        load_atom = _peer_load_atom()
        local_atom = _local_store_atom()
        values = cute.make_rmem_tensor(
            cute.make_layout((AR_VEC_WORDS, 1)), cutlass.Uint32
        )
        zero = cute.make_rmem_tensor(cute.make_layout((AR_VEC_WORDS,)), cutlass.Uint32)
        zero.fill(0)
        # A multicast phase 2 also lands in this rank's own slot (rank, rank): drain and
        # re-arm it too, since the one-shot path reuses that memory.
        per_token = (world if multicast else world - 1) * slice_vecs
        for item in range(thread, token_count * per_token, num_threads):
            token = _worker_token(
                token_start, token_stride, token_rows, item // per_token
            )
            rest = item % per_token
            if token < num_tokens:
                owner = (rank + 1 + rest // slice_vecs) % world
                j = rest % slice_vecs
                slot = cute.make_tensor(
                    cute.recast_ptr(
                        poll_workspace
                        + epoch_base
                        + owner * slot_words
                        + half
                        + token * slice_words
                        + j * AR_VEC_WORDS,
                        dtype=cutlass.Uint32,
                    ).align(min_align=AR_COPY_BITS // 8),
                    cute.make_layout((AR_VEC_WORDS, 1)),
                )
                _poll_arrived(load_atom, slot, values)
                cute.copy(
                    local_atom,
                    values[None, 0],
                    _vec_at(
                        output.iterator
                        + token * hidden
                        + owner * slice_cols
                        + j * AR_VEC_SIZE
                    ),
                )
                cute.copy(local_atom, zero, slot[None, 0])

    _torch_to_cutlass_dtype = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
    }

    @functools.lru_cache(maxsize=16)
    def _get_sm_version(device=None) -> int:
        cuda_arch = current_arch().cuda
        if cuda_arch is None:
            return 80
        return cuda_arch.sm_version

    # =================================================================
    # PTX Wrappers
    # =================================================================

    @dsl_user_op
    def _first_lane(mask, *, loc=None, ip=None):
        # Find the lowest set-bit lane in a nonzero mask.
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [Int32(mask).ir_value(loc=loc, ip=ip)],
                "{ .reg .b32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
                "=r,r",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
            )
        )

    @dsl_user_op
    def _store_dsmem(dst, bar, peer, a, b, c, d, *, loc=None, ip=None):
        # Store four FP32 sums to a peer CTA and complete 16 barrier bytes.
        # The caller includes self in the same DSMEM completion protocol.
        llvm.inline_asm(
            None,
            [
                dst.toint(loc=loc, ip=ip).ir_value(),
                bar.toint(loc=loc, ip=ip).ir_value(),
                peer.ir_value(),
                a.bitcast(Int32).ir_value(),
                b.bitcast(Int32).ir_value(),
                c.bitcast(Int32).ir_value(),
                d.bitcast(Int32).ir_value(),
            ],
            "{ .reg .b32 rd, rb; "
            "mapa.shared::cluster.u32 rd, $0, $2; "
            "mapa.shared::cluster.u32 rb, $1, $2; "
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
            "[rd], {$3, $4, $5, $6}, [rb]; }",
            "r,r,r,r,r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def _wait_cluster_tx(bar, *, loc=None, ip=None):
        # Wait for phase-0 transactions and acquire visibility of DSMEM writes.
        llvm.inline_asm(
            None,
            [bar.toint(loc=loc, ip=ip).ir_value()],
            "{ .reg .pred ready; WAIT: "
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 ready, [$0], 0; "
            "@!ready bra WAIT; }",
            "r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    # =================================================================
    # Reduction helpers
    # =================================================================

    @cute.jit
    def _warp_sum(x: Float32, width: cutlass.Constexpr = 32):
        for i in cutlass.range_constexpr(5):
            if cutlass.const_expr((16 >> i) < width):
                x = x + cute.arch.shuffle_sync_bfly(x, offset=16 >> i)
        return x

    @cute.jit
    def _joint(s: cute.Tensor, num_valids: Int32):
        # Reduce 1-4 independent expert sums across a full warp, in place.
        # Input: each lane holds its partial sum for each expert in s[e].
        # Output: every lane holds sum_over_lanes(s[e]) for each valid expert.
        # Assign experts to lane residues (lane % 2 or lane % 4), reduce them
        # together, then broadcast from lanes 0..num_valids-1.
        lane = cute.arch.lane_idx()
        if num_valids == 1:
            s[0] = _warp_sum(s[0])
        else:
            a = Float32(0)
            b = Float32(0)
            if num_valids == 2:
                send = s[0] if lane & 1 else s[1]
                recv = cute.arch.shuffle_sync_bfly(send, offset=1)
                a = (s[1] if lane & 1 else s[0]) + recv
                for i in cutlass.range_constexpr(1, 5):
                    a = a + cute.arch.shuffle_sync_bfly(a, offset=1 << i)
            else:
                if num_valids == 3:
                    s[3] = Float32(0)
                send0 = s[0] if lane & 2 else s[2]
                send1 = s[1] if lane & 2 else s[3]
                a = (s[2] if lane & 2 else s[0]) + cute.arch.shuffle_sync_bfly(
                    send0, offset=2
                )
                b = (s[3] if lane & 2 else s[1]) + cute.arch.shuffle_sync_bfly(
                    send1, offset=2
                )
                send = a if lane & 1 else b
                recv = cute.arch.shuffle_sync_bfly(send, offset=1)
                a = (b if lane & 1 else a) + recv
                for i in cutlass.range_constexpr(2, 5):
                    a = a + cute.arch.shuffle_sync_bfly(a, offset=1 << i)
                s[2] = cute.arch.shuffle_sync(a, 2)
                s[3] = cute.arch.shuffle_sync(a, 3)
            s[0] = cute.arch.shuffle_sync(a, 0)
            s[1] = cute.arch.shuffle_sync(a, 1)

    # =================================================================
    # Configuration
    # =================================================================

    class MOEFinalizeRMSNormConfig:
        """Configuration for the MOE finalize + RMSNorm kernel.

        One token per block or cluster, all threads process the same row.
        Uses tiled copies vectorized up to 128 bits for global memory access.
        """

        COPY_BITS = 128

        def __init__(
            self,
            dtype: type,
            hidden_dim: int,
            hidden_dim_padded: int,
            threads_per_row=None,
            cluster_size=1,
        ):
            if cluster_size not in (1, 2, 4, 8, 16):
                raise ValueError("cluster_size must be 1, 2, 4, 8, or 16")
            self.dtype = dtype
            self.N = hidden_dim
            self.cluster_size = cluster_size
            self.threads_per_row, self.vec_size = self._compute_threads_per_row(
                hidden_dim, hidden_dim_padded, threads_per_row
            )
            self.num_threads = self.threads_per_row
            self.num_iters = hidden_dim // (
                self.num_threads * cluster_size * self.vec_size
            )
            self.warps_per_row = max(self.threads_per_row // 32, 1)

        def _compute_threads_per_row(
            self, N: int, hidden_dim_padded: int, threads_per_row=None
        ) -> tuple[int, int]:
            """Select compatible threads per row and vector width together."""
            # Initial preference based on dimension size
            if N <= 64:
                tpr = 8
            elif N <= 128:
                tpr = 16
            elif N <= 2048:
                tpr = 32
            elif N <= 2560:
                tpr = 64
            elif N <= 16384:
                tpr = 128
            else:
                tpr = 256
            if threads_per_row is not None:
                tpr = threads_per_row
            if tpr < 1 or tpr > 1024 or tpr & (tpr - 1):
                raise ValueError("threads_per_row must be a power of two up to 1024")
            # Select an aligned copy width; scalar copies handle odd row strides.
            while tpr >= (32 if self.cluster_size > 1 else 1):
                for vec_size in (8, 4, 2, 1):
                    if (
                        vec_size * self.dtype.width <= self.COPY_BITS
                        and N > 0
                        and N % (tpr * self.cluster_size * vec_size) == 0
                        and hidden_dim_padded % vec_size == 0
                    ):
                        return tpr, vec_size
                if threads_per_row is not None:
                    break
                tpr //= 2
            raise ValueError("No compatible thread/vector layout")

        def smem_size_in_bytes(
            self, topk_groups: int, rows: int = 1, group_width: int = 1
        ) -> int:
            """Shared memory for expert sums, transaction barriers, and warp sums."""
            inbox_and_barriers = (
                topk_groups * self.cluster_size * self.warps_per_row * 16
                + topk_groups * 8
            )
            # warp_sums starts at the next 16-byte boundary.
            return (
                math.ceil(inbox_and_barriers / 16) * 16
                + rows * self.warps_per_row * group_width * 4
            )

    # =================================================================
    # Kernel
    # =================================================================

    class MOEFinalizeRMSNormKernel:
        """CuTeDSL kernel: unpermute + RMSNorm + weighted accumulate.

        Supports both weight-first (``rms_norm(weight*x)``) and standard
        (``rms_norm(x)*weight``) forms, parametrised by ``weight_first`` and
        ``eps`` so the kernel reproduces the same math as the Python
        ``MuseSpark1xRMSNorm`` modules.

        Uses tiled copies vectorized up to 128 bits for global memory access
        and FP32 register-level computation.
        """

        def __init__(
            self,
            dtype: type,
            num_tokens: int,
            hidden_dim: int,
            topk: int,
            hidden_dim_padded: int,
            threads_per_row=None,
            use_pdl=False,
            eps: float = 1e-8,
            weight_first: bool = True,
            cluster_size: int = 1,
            ar_world_size: int = 0,
            ar_controller_count: int = 0,
            ar_multicast: bool = False,
            ar_two_shot: bool = False,
            runtime_num_tokens: bool = False,
        ):
            self.cfg = MOEFinalizeRMSNormConfig(
                dtype, hidden_dim, hidden_dim_padded, threads_per_row, cluster_size
            )
            self.ar_controller_count = ar_controller_count
            self.cluster_size = cluster_size
            self.topk = topk
            self.hidden_dim_padded = hidden_dim_padded
            (
                self.rows,
                self.group_width,
                self.num_workers,
                self.is_persistent,
            ) = finalize_block_structure(
                num_tokens,
                self.cfg.num_threads,
                cluster_size,
                ar_world_size,
                ar_controller_count,
                ar_multicast,
                ar_two_shot,
            )
            self.topk_groups = (topk + self.group_width - 1) // self.group_width
            self.use_pdl = use_pdl
            self.eps = float(eps)
            self.weight_first = bool(weight_first)
            self.ar_world_size = ar_world_size
            # One-shot: push each partial with one multimem store. Two-shot: multicast phase 2.
            self.ar_multicast = ar_multicast
            self.ar_two_shot = ar_two_shot
            self.num_tokens = num_tokens
            # An exact build specializes M. A run-time-M build serves every M with
            # this build's (rows, group_width, is_persistent): only the grid and the
            # device-side token bounds depend on M, and they take the launch argument.
            self.runtime_num_tokens = runtime_num_tokens
            self.layout_num_tokens = (
                RUNTIME_NUM_TOKENS_MAX if runtime_num_tokens else num_tokens
            )
            if ar_world_size > 0 and self.cfg.vec_size != AR_VEC_SIZE:
                raise ValueError("Finalize push requires eight BF16 values per lane")
            # Named per-row barriers count whole warps.
            if ar_world_size > 0 and self.cfg.num_threads % 32:
                raise ValueError("Finalize push requires whole warps per row")

        def _token_count(self, num_tokens):
            """The launch's row count: the constant M of an exact build, else the argument."""
            return num_tokens if self.runtime_num_tokens else self.num_tokens

        @cute.jit
        def __call__(
            self,
            gemm2_ptr: cute.Pointer,
            expert_weights_ptr: cute.Pointer,
            idx_map_ptr: cute.Pointer,
            rms_weight_ptr: cute.Pointer,
            out_ptr: cute.Pointer,
            num_tokens: Int32,
            stream: cuda.CUstream,
            ar=None,
        ):
            """Host function to launch the kernel.

            ar is None for standalone finalize, otherwise a tuple from
            FinalizePushWorkspace.arguments(): (peer Uint32 pointers, controller
            Uint32 pointer, rank, slot_words, local inbox Uint32 pointer).
            """
            cfg = self.cfg
            hidden_dim = cfg.N
            topk = self.topk
            hidden_dim_padded = self.hidden_dim_padded
            # An exact build specializes M and keeps the argument for the ABI; a
            # run-time-M build takes the grid and the token bounds from it.
            total_tokens = self._token_count(num_tokens)
            layout_tokens = self.layout_num_tokens

            mGemm2 = cute.make_tensor(
                gemm2_ptr,
                cute.make_layout(
                    (layout_tokens * topk, hidden_dim),
                    stride=(hidden_dim_padded, 1),
                ),
            )

            mOut = cute.make_tensor(
                out_ptr,
                cute.make_layout((layout_tokens, hidden_dim), stride=(hidden_dim, 1)),
            )

            mW = cute.make_tensor(
                rms_weight_ptr,
                cute.make_layout((1, hidden_dim), stride=(hidden_dim, 1)),
            )

            mExpW = cute.make_tensor(
                expert_weights_ptr,
                cute.make_layout((layout_tokens * topk,), stride=(1,)),
            )

            mIdx = cute.make_tensor(
                idx_map_ptr,
                cute.make_layout((layout_tokens * topk,), stride=(1,)),
            )

            num_blocks = finalize_num_blocks(
                total_tokens,
                self.rows,
                self.cluster_size,
                self.is_persistent,
                self.ar_controller_count,
            )
            self.kernel(mGemm2, mOut, mW, mExpW, mIdx, num_tokens, ar).launch(
                grid=[num_blocks, 1, 1],
                block=[cfg.num_threads * self.rows, 1, 1],
                cluster=[self.cluster_size, 1, 1],
                smem=cfg.smem_size_in_bytes(
                    self.topk_groups, self.rows, self.group_width
                ),
                stream=stream,
                use_pdl=self.use_pdl,
            )

        @cute.kernel
        def kernel(
            self,
            mGemm2: cute.Tensor,
            mOut: cute.Tensor,
            mW: cute.Tensor,
            mExpW: cute.Tensor,
            mIdx: cute.Tensor,
            num_tokens: Int32,
            ar=None,
        ):
            """Device kernel using tiled copies vectorized up to 128 bits."""
            total_tokens = self._token_count(num_tokens)
            cfg = self.cfg
            topk = self.topk
            hidden_dim = cfg.N
            threads_per_row = cfg.threads_per_row
            warps_per_row = cfg.warps_per_row

            tidx = cute.arch.thread_idx()[0]
            # Row of this thread (one token per row) and its index inside the row.
            thread_row = tidx // threads_per_row
            rtid = tidx % threads_per_row
            lane = tidx % 32
            warp = rtid // 32
            cta_rank = cute.arch.block_idx()[0] % self.cluster_size
            # The block owns epoch controller `worker`; its rows take consecutive tokens.
            worker = cute.arch.block_idx()[0] // self.cluster_size
            token_start = worker * self.rows + thread_row
            smem = utils.SmemAllocator()
            # DSMEM inbox: [expert group, source CTA, source warp, 4 expert sums].
            partials = smem.allocate_tensor(
                Float32,
                cute.make_layout(
                    (self.topk_groups * self.cluster_size * warps_per_row * 4,)
                ),
                byte_alignment=16,
            )
            # One transaction-completion barrier per expert group; no phase reuse.
            bars = smem.allocate_tensor(
                cutlass.Uint64, cute.make_layout((self.topk_groups,)), byte_alignment=8
            )
            # Single-CTA (cluster_size == 1) RMSNorm reduction: per-warp sums of squares.
            warp_sums = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.rows, warps_per_row, self.group_width)),
                byte_alignment=16,
            )

            # ---- Initialize mbarriers when cluster size > 1 ----
            if cutlass.const_expr(self.cluster_size > 1):
                # Each source warp sends four FP32 sums (16 bytes) to every CTA.
                for g in range(tidx, self.topk_groups, threads_per_row):
                    cute.arch.mbarrier_init(bars.iterator + g, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bars.iterator + g, self.cluster_size * warps_per_row * 16
                    )
                cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
                # All peer barriers must be initialized before any DSMEM stores.
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()

            token_end = token_start + 1
            token_stride = 1
            token_iterations = 1
            if cutlass.const_expr(self.is_persistent):
                token_end = total_tokens
                token_stride = self.ar_controller_count * self.rows
                token_iterations = (
                    token_end - token_start + token_stride - 1
                ) // token_stride
            elif cutlass.const_expr(self.rows > 1):
                # The last block's second row is empty when M is odd.
                token_iterations = Int32(1)
                if token_start >= total_tokens:
                    token_iterations = Int32(0)
            # Preserve the host-validated alignment for vectorized copies.
            offset = cute.assume(
                (cta_rank * threads_per_row + rtid) * cfg.vec_size, divby=cfg.vec_size
            )
            layout = cute.make_layout(
                (cfg.vec_size, cfg.num_iters),
                stride=(1, threads_per_row * self.cluster_size * cfg.vec_size),
            )
            reg_layout = cute.make_layout((cfg.vec_size, cfg.num_iters))
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cfg.dtype,
                num_bits_per_copy=cfg.vec_size * cfg.dtype.width,
            )
            norm = cute.make_rmem_tensor(reg_layout, cfg.dtype)
            # Read weights before PDL wait since weights are already fixed.
            cute.copy(atom, cute.make_tensor(mW.iterator + offset, layout), norm)
            if cutlass.const_expr(self.ar_world_size > 0):
                # Read the borrowed epoch after the PDL dependency completes.
                # u64 phase word as two u32 halves; the phase is bit 0 of the high one
                phase_word = cute.make_tensor(ar[1], cute.make_layout((2,)))
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                epoch = phase_word[1] & cutlass.Uint32(1)
            for token_iteration in cutlass.range(token_iterations):
                token_idx = token_start + token_iteration * token_stride
                # ---- PDL: wait for prior kernel to complete ----
                if cutlass.const_expr(self.use_pdl and self.ar_world_size == 0):
                    cute.arch.griddepcontrol_wait()

                acc = cute.make_rmem_tensor(reg_layout, Float32)
                acc.fill(0)
                input_frag = cute.make_rmem_tensor(
                    cute.make_layout((cfg.vec_size, cfg.num_iters, self.group_width)),
                    cfg.dtype,
                )
                scaled_frag = cute.make_rmem_tensor(
                    cute.make_layout((cfg.vec_size, cfg.num_iters, self.group_width)),
                    Float32,
                )
                sum_sq = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                expert_weights = cute.make_rmem_tensor(
                    cute.make_layout((self.group_width,)), Float32
                )
                permuted_idxs = cute.make_rmem_tensor(
                    cute.make_layout((self.group_width,)), Int32
                )
                lane_row = Int32(-1)
                lane_weight = Float32(0)
                remaining = cutlass.Uint32(0)

                # Extract metadata parallelly for the current token.
                if cutlass.const_expr(topk <= min(32, threads_per_row)):
                    if lane < topk:
                        lane_row = mIdx[token_idx * topk + lane]
                        lane_weight = Float32(mExpW[token_idx * topk + lane])
                    remaining = cute.arch.vote_ballot_sync(lane_row >= 0)
                next_expert = Int32(0)
                # Iterate over all group of topK
                for group in cutlass.range_constexpr(self.topk_groups):
                    sum_sq.fill(0)
                    num_valids = Int32(0)
                    # Find valid experts in the current group.
                    for e in cutlass.range_constexpr(self.group_width):
                        row = Int32(-1)
                        route = Float32(0)
                        if cutlass.const_expr(topk <= min(32, threads_per_row)):
                            source = (
                                _first_lane(remaining) if remaining != 0 else Int32(0)
                            )
                            permuted_idx = cute.arch.shuffle_sync(lane_row, source)
                            expert_weight = cute.arch.shuffle_sync(lane_weight, source)
                            if remaining != 0:
                                row = permuted_idx
                                route = expert_weight
                            remaining = remaining & (remaining - cutlass.Uint32(1))
                        else:
                            searching = True
                            while next_expert < topk and searching:
                                candidate = mIdx[token_idx * topk + next_expert]
                                if candidate >= 0:
                                    row = candidate
                                    route = Float32(
                                        mExpW[token_idx * topk + next_expert]
                                    )
                                    searching = False
                                next_expert += 1
                        permuted_idxs[e] = row
                        expert_weights[e] = route
                        if row >= 0:
                            num_valids += 1
                            input_offset = cute.assume(
                                Int64(row) * self.hidden_dim_padded + Int64(offset),
                                divby=cfg.vec_size,
                            )
                            cute.copy(
                                atom,
                                cute.make_tensor(
                                    mGemm2.iterator + input_offset, layout
                                ),
                                input_frag[None, None, e],
                            )
                    # Load the whole group before consuming any expert's values.
                    for e in cutlass.range_constexpr(self.group_width):
                        if permuted_idxs[e] >= 0:
                            sq = Float32(0)
                            for p in cutlass.range_constexpr(cfg.num_iters):
                                for v in cutlass.range_constexpr(cfg.vec_size):
                                    value = Float32(input_frag[v, p, e])
                                    if cutlass.const_expr(self.weight_first):
                                        value = value * Float32(norm[v, p])
                                    scaled_frag[v, p, e] = value
                                    sq = cute.fma(value, value, sq)
                            sum_sq[e] = sq
                    if num_valids > 0:
                        if cutlass.const_expr(self.cluster_size > 1):
                            # ---- Reduce within each warp, then publish to all CTAs ----
                            _joint(sum_sq, num_valids)
                            if lane < self.cluster_size:
                                dst = (
                                    partials.iterator
                                    + (
                                        group * self.cluster_size * warps_per_row
                                        + cta_rank * warps_per_row
                                        + warp
                                    )
                                    * 4
                                )
                                _store_dsmem(
                                    dst,
                                    bars.iterator + group,
                                    lane,
                                    sum_sq[0],
                                    sum_sq[1],
                                    sum_sq[2],
                                    sum_sq[3],
                                )
                            # ---- Wait for the inbox, then reduce all CTA/warp sums ----
                            _wait_cluster_tx(bars.iterator + group)
                            sum_sq.fill(0)
                            for slot in range(
                                lane, self.cluster_size * warps_per_row, 32
                            ):
                                for e in cutlass.range_constexpr(self.group_width):
                                    if e < num_valids:
                                        sum_sq[e] += partials[
                                            (
                                                group
                                                * self.cluster_size
                                                * warps_per_row
                                                + slot
                                            )
                                            * 4
                                            + e
                                        ]
                            _joint(sum_sq, num_valids)
                        else:
                            # ---- Single-CTA reduction through warp_sums, one sum per expert ----
                            for e in cutlass.range_constexpr(self.group_width):
                                s = _warp_sum(sum_sq[e], min(threads_per_row, 32))
                                if lane == 0:
                                    warp_sums[thread_row, warp, e] = s
                            if cutlass.const_expr(self.rows > 1):
                                cute.arch.barrier(
                                    barrier_id=1 + thread_row,
                                    number_of_threads=threads_per_row,
                                )
                            else:
                                cute.arch.barrier()
                            for e in cutlass.range_constexpr(self.group_width):
                                s = Float32(0)
                                if lane < warps_per_row:
                                    s = warp_sums[thread_row, lane, e]
                                sum_sq[e] = _warp_sum(s, min(threads_per_row, 32))
                            if cutlass.const_expr(self.rows > 1):
                                cute.arch.barrier(
                                    barrier_id=1 + thread_row,
                                    number_of_threads=threads_per_row,
                                )
                            else:
                                cute.arch.barrier()
                        # ---- Normalize each expert and accumulate router-weighted output ----
                        for e in cutlass.range_constexpr(self.group_width):
                            if permuted_idxs[e] >= 0:
                                inv = cute.math.rsqrt(
                                    sum_sq[e] / hidden_dim + Float32(self.eps),
                                    fastmath=True,
                                )
                                for p in cutlass.range_constexpr(cfg.num_iters):
                                    for v in cutlass.range_constexpr(cfg.vec_size):
                                        value = scaled_frag[v, p, e] * inv
                                        if cutlass.const_expr(not self.weight_first):
                                            value = value * Float32(norm[v, p])
                                        acc[v, p] = (
                                            acc[v, p] + expert_weights[e] * value
                                        )
                if cutlass.const_expr(self.ar_world_size > 0):
                    # Push finalized values to peer GPUs.
                    if cutlass.const_expr(self.ar_two_shot):
                        push_token_two_shot(
                            acc,
                            ar,
                            token_idx,
                            offset,
                            threads_per_row,
                            hidden_dim,
                            self.cluster_size,
                            epoch,
                        )
                    else:
                        push_token(
                            acc,
                            ar,
                            token_idx,
                            offset,
                            threads_per_row,
                            hidden_dim,
                            self.cluster_size,
                            epoch,
                            self.ar_multicast,
                        )
                else:
                    out = cute.make_rmem_tensor(reg_layout, cfg.dtype)
                    out.store(acc.load().to(cfg.dtype))
                    output_offset = cute.assume(
                        Int64(token_idx) * hidden_dim + Int64(offset),
                        divby=cfg.vec_size,
                    )
                    cute.copy(
                        atom,
                        out,
                        cute.make_tensor(mOut.iterator + output_offset, layout),
                    )

            # ---- PDL: Trigger next kernel here to increase overlap
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            # Reduce received values for each token.
            if cutlass.const_expr(self.ar_world_size > 0):
                if cutlass.const_expr(self.ar_two_shot):
                    # Every owner reduction of this worker before any gather: gathers
                    # wait on peers' reductions, which wait only on phase-1 pushes.
                    # The worker's (token, vector) items are spread over every thread of the block.
                    worker_first = worker * self.rows
                    worker_iterations = 1
                    if cutlass.const_expr(self.is_persistent):
                        worker_iterations = (
                            total_tokens - worker_first + token_stride - 1
                        ) // token_stride
                    block_thread = cta_rank * threads_per_row * self.rows + tidx
                    block_threads = threads_per_row * self.rows * self.cluster_size
                    reduce_slice_two_shot(
                        mOut,
                        ar,
                        worker_first,
                        token_stride,
                        worker_iterations * self.rows,
                        block_thread,
                        block_threads,
                        hidden_dim,
                        epoch,
                        self.ar_multicast,
                        self.rows,
                        total_tokens,
                    )
                    gather_slices_two_shot(
                        mOut,
                        ar,
                        worker_first,
                        token_stride,
                        worker_iterations * self.rows,
                        block_thread,
                        block_threads,
                        hidden_dim,
                        epoch,
                        self.ar_multicast,
                        self.rows,
                        total_tokens,
                    )
                else:
                    for token_iteration in cutlass.range(token_iterations):
                        token_idx = token_start + token_iteration * token_stride
                        reduce_token(
                            mOut,
                            ar,
                            token_idx,
                            rtid,
                            cta_rank,
                            threads_per_row,
                            hidden_dim,
                            self.cluster_size,
                            epoch,
                        )
            # Keep shared memory alive until peer DSMEM accesses finish.
            if cutlass.const_expr(self.cluster_size > 1):
                cute.arch.cluster_arrive_relaxed()
                cute.arch.cluster_wait()
            if cutlass.const_expr(self.ar_world_size > 0):
                # Every thread has read `epoch` before the commit: two rows sync only per
                # row, and a token with no local expert skips the RMSNorm barriers. With
                # cluster_size > 1 the cluster barrier above already orders the peer CTAs.
                cute.arch.barrier()
                # One participant per worker (the cluster's first CTA).
                if cta_rank == 0 and tidx == 0:
                    num_workers = cute.arch.grid_dim()[0] // self.cluster_size
                    increment = cutlass.Uint64(1)
                    if worker == 0:
                        increment = cutlass.Uint64(1 << 32) - cutlass.Uint64(
                            num_workers - 1
                        )
                    _commit_epoch(ar[1], increment)

    # =================================================================
    # Compilation cache
    # =================================================================

    _compile_cache: dict = {}

    def _get_compiled_kernel(
        dtype: type,
        num_tokens: int,
        hidden_dim: int,
        topk: int,
        hidden_dim_padded: int,
        stream: cuda.CUstream,
        threads_per_row=None,
        use_pdl=False,
        eps: float = 1e-8,
        weight_first: bool = True,
        expert_weights_dtype: type = cutlass.BFloat16,
        cluster_size: int = 1,
        ar_world_size: int = 0,
        ar_controller_count: int = 0,
        ar_multicast: bool = False,
        ar_two_shot: bool = False,
    ):
        if num_tokens <= 0:
            raise ValueError("Finalize requires a positive token count")
        if ar_world_size:
            if cluster_size > 1 and num_tokens * cluster_size > ar_controller_count:
                raise ValueError("Persistent finalize AR requires cluster_size=1")
        shape_key = (
            dtype,
            hidden_dim,
            topk,
            hidden_dim_padded,
            threads_per_row,
            use_pdl,
            eps,
            weight_first,
            expert_weights_dtype,
            cluster_size,
            ar_world_size,
            ar_controller_count,
            ar_multicast,
            ar_two_shot,
        )
        key = (*shape_key, num_tokens)
        compiled = _compile_cache.get(key)
        if compiled is not None:
            return compiled
        if ar_controller_count < 0 or (ar_controller_count and not ar_world_size):
            raise ValueError(
                "Controller count requires an AR workspace and must be nonnegative"
            )
        runtime_num_tokens = bool(ar_world_size) and (
            num_tokens <= RUNTIME_NUM_TOKENS_MAX
        )
        kernel_obj = MOEFinalizeRMSNormKernel(
            dtype,
            num_tokens,
            hidden_dim,
            topk,
            hidden_dim_padded,
            threads_per_row,
            use_pdl=use_pdl,
            eps=eps,
            weight_first=weight_first,
            cluster_size=cluster_size,
            ar_world_size=ar_world_size,
            ar_controller_count=ar_controller_count,
            ar_multicast=ar_multicast,
            ar_two_shot=ar_two_shot,
            runtime_num_tokens=runtime_num_tokens,
        )
        build_key = key
        if runtime_num_tokens:
            # Every M with this launch structure runs the same build.
            build_key = (
                *shape_key,
                (kernel_obj.rows, kernel_obj.group_width, kernel_obj.is_persistent),
            )
        compiled = _compile_cache.get(build_key)
        if compiled is None:
            compiled = cute.compile(
                kernel_obj,
                make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    expert_weights_dtype,
                    16,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    cutlass.Int32,
                    16,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
                Int32(1),  # num_tokens
                stream,
                make_ar_compile_args(ar_world_size),
                options="--enable-tvm-ffi",
            )
            _compile_cache[build_key] = compiled
        _compile_cache[key] = compiled
        return compiled
