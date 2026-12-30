"""SM120 paged GR decode with adaptive PV precision.

P16/D128 BF16 inputs with natural scaling use the optimized implementation.
Other supported inputs retain the general paged-decode fallback.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Float8E4M3FN,
    Float16,
    Float32,
    Int32,
    Int64,
    const_expr,
    range_constexpr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.memory import SmemAllocator
from quack import layout_utils

from sglang.kernels.ops.attention.gr_paged_decode_attention import (
    _CurrentKVStore,
    _lookup_compiled,
    _remember_compiled,
)

# The asynchronous copy primitive moved in newer CuTe releases.
try:
    _copy_async = cute.arch.cp_async_shared_global
except AttributeError:
    from cutlass.experimental.primitives import cp_async_shared_global as _copy_async

_LOG2_E = 1.4426950408889634
_SPLIT_WAVES = 1
# Empirical N64 context-work target; not a proven optimal split size.
_CONTEXT_TOKENS_PER_SPLIT = 1024


def _decode_sm120(
    inputs,
    *,
    page_size,
    scale,
    direct_current,
    mapped_current_rows,
    mapped_qo_rows,
    store_args,
    cache_key,
    _workspace,
):
    (
        q,
        key_pool,
        value_pool,
        context_pages,
        beam_pages,
        ancestor_columns,
        context_lens,
        history_lens,
        current_key,
        current_value,
        *_,
    ) = inputs
    batch, width, q_heads, dim = q.shape
    kv_heads = key_pool.shape[1]
    assert dim in (64, 128), "SM120 supports head dimensions 64 and 128"

    # Dispatch by input contract; the general path handles other supported inputs.
    if (
        page_size == 16
        and dim == 128
        and key_pool.shape[0] <= 2**31
        and scale == dim**-0.5
        and all(
            t.dtype == torch.bfloat16
            and t.stride(-1) == 1
            and t.data_ptr() % 16 == 0
            and all(
                stride > 0 and stride * t.element_size() % 16 == 0
                for stride in t.stride()[:-1]
            )
            for t in (q, key_pool, value_pool, current_key, current_value)
        )
        # The optimized gather kernels flatten each KV token as H * D.
        # TP head slices retain the full pool's token stride and must use
        # the general path, which supports those strided views.
        and all(
            t.stride(1) == dim and t.stride(0) == kv_heads * dim
            for t in (key_pool, value_pool)
        )
        and all(
            t.dtype == torch.int64
            for t in (context_pages, beam_pages, ancestor_columns)
        )
        and context_lens.dtype == torch.int32
        and history_lens.dtype == torch.int32
    ):
        return _run_decode(
            inputs,
            cache_key,
            store_args,
            direct_current,
            mapped_current_rows,
            mapped_qo_rows,
        )

    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    context_capacity = context_pages.shape[1] * page_size
    split_cap = min(16, max(1, context_capacity // 256))
    large_ctas = batch * q_heads * ((width + 63) // 64)
    large_need = (2 * sm_count + large_ctas - 1) // large_ctas
    tile_m = 32 if large_need > split_cap else 64
    tile_n = tile_m
    num_ctas = batch * q_heads * ((width + tile_m - 1) // tile_m)
    target_ctas = int(sm_count * (2 if tile_m == 32 else _SPLIT_WAVES))
    needed_splits = max(
        1,
        (target_ctas + num_ctas - 1) // num_ctas,
        (context_capacity + _CONTEXT_TOKENS_PER_SPLIT - 1) // _CONTEXT_TOKENS_PER_SPLIT,
    )
    # Preserve the original two-wave policy as an upper bound on splitting.
    parallelism_cap = max(1, (2 * sm_count + num_ctas - 1) // num_ctas)
    # Keep at least 256 context tokens per split at full capacity.
    num_splits = min(
        split_cap,
        1 << (needed_splits - 1).bit_length(),
        1 << (parallelism_cap - 1).bit_length(),
    )
    tma_kv = (
        page_size == 16
        and dim in (64, 128)
        and all(
            t.dtype == torch.bfloat16
            and t.data_ptr() % 16 == 0
            and t.stride(-1) == 1
            and all(0 < n <= 2**31 for n in t.shape)
            and all(
                0 < s * t.element_size() < 2**40 and s * t.element_size() % 16 == 0
                for s in t.stride()[:-1]
            )
            for t in (key_pool, value_pool)
        )
    )
    cache_key = (_FallbackDecode, cache_key, num_splits, tma_kv, tile_m, tile_n)
    compiled = _lookup_compiled(cache_key)
    with torch.cuda.device(q.device):
        capturing = torch.cuda.is_current_stream_capturing()
        out = torch.empty_like(q)
        partials = out
        if num_splits > 1:
            workspace = None if capturing else _workspace
            workspace_key = (cache_key, torch.cuda.current_stream().cuda_stream)
            partials = workspace.get(workspace_key) if workspace is not None else None
            if partials is None:
                partials = torch.empty(
                    (batch, width, q_heads, num_splits, dim + 2),
                    dtype=torch.float32,
                    device=q.device,
                )
                if workspace is not None:
                    workspace[workspace_key] = partials
        tensors = (*inputs, partials, out)
        if compiled is None:
            cute_tensors = [
                from_dlpack(
                    t.detach(),
                    assumed_align=16 if tma_kv and i in (1, 2) else t.element_size(),
                    use_32bit_stride=False,
                    enable_tvm_ffi=True,
                )
                for i, t in enumerate(tensors)
            ]

            kernel = _FallbackDecode(
                dim,
                q_heads // kv_heads,
                page_size,
                num_splits,
                tma_kv,
                direct_current,
                mapped_current_rows,
                mapped_qo_rows,
                _CurrentKVStore(*store_args) if store_args is not None else None,
                tile_m,
                tile_n,
            )

            compiled = cute.compile(
                kernel,
                *cute_tensors,
                cutlass.Float32(scale),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
        compiled = _remember_compiled(cache_key, compiled, capturing)
        compiled(*tensors, float(scale))

        return out


class _FallbackDecode:
    def __init__(
        self,
        head_dim,
        q_heads_per_kv_head,
        page_size,
        num_splits,
        tma_kv,
        direct_current,
        mapped_current_rows,
        mapped_qo_rows,
        store,
        tile_m=64,
        tile_n=64,
    ):
        self.store = store
        self.head_dim = head_dim
        self.q_heads_per_kv_head = q_heads_per_kv_head
        self.page_size = page_size
        self.num_splits = num_splits
        self.tma_kv = tma_kv
        self.direct_current = direct_current
        self.mapped_current_rows = mapped_current_rows
        self.mapped_qo_rows = mapped_qo_rows
        self.combine_group_bits = (num_splits - 1).bit_length()
        self.combine_group_size = 1 << self.combine_group_bits
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.num_threads = 2 * tile_m

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        key_pool: cute.Tensor,
        value_pool: cute.Tensor,
        context_pages: cute.Tensor,
        beam_pages: cute.Tensor,
        ancestor_columns: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        persist_current: cute.Tensor,
        row_indices: cute.Tensor,
        beam_widths: cute.Tensor,
        qo_row_indices: cute.Tensor,
        partials: cute.Tensor,
        out: cute.Tensor,
        scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.store is not None):
            self.store.launch(
                q,
                key_pool,
                value_pool,
                beam_pages,
                history_lens,
                current_key,
                current_value,
                persist_current,
                row_indices,
                beam_widths,
                stream,
            )

        # Explicit shared layouts: SW128 for D64/128; P stays in registers.
        kv_atom = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((8, 64), stride=(64, 1)),
        )
        sQ_layout = cute.tile_to_shape(
            kv_atom, (self.tile_m, self.head_dim), order=(0, 1)
        )
        sK_layout = cute.tile_to_shape(
            kv_atom, (self.tile_n, self.head_dim), order=(0, 1)
        )
        sV_layout = cute.tile_to_shape(
            kv_atom, (self.tile_n, self.head_dim), order=(0, 1)
        )
        tma_atom_k, tma_key = None, None
        tma_atom_v, tma_value = None, None
        if cutlass.const_expr(self.tma_kv):
            # Each SW128 box holds one physical page and 64 BF16 channels.
            tma_layout = cute.tile_to_shape(kv_atom, (16, 64), order=(0, 1))
            tma_atom_k, tma_key = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(
                    key_pool.iterator, cute.select(key_pool.layout, [0, 2, 1])
                ),
                tma_layout,
                (16, 64),
            )
            tma_atom_v, tma_value = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                cute.make_tensor(
                    value_pool.iterator, cute.select(value_pool.layout, [0, 2, 1])
                ),
                tma_layout,
                (16, 64),
            )
        # Each warp owns an independent M tile; a four-lane group owns each row.
        tiled_mma_qk = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (self.num_threads // 32, 1, 1),
            permutation_mnk=(self.tile_m, 16, 16),
        )
        tiled_mma_pv = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (self.num_threads // 32, 1, 1),
            permutation_mnk=(self.tile_m, 16, 16),
        )

        self.kernel(
            q,
            key_pool,
            value_pool,
            context_pages,
            beam_pages,
            ancestor_columns,
            context_lens,
            history_lens,
            current_key,
            current_value,
            row_indices,
            qo_row_indices,
            partials,
            out,
            scale,
            sQ_layout,
            sK_layout,
            sV_layout,
            tiled_mma_qk,
            tiled_mma_pv,
            tma_atom_k,
            tma_key,
            tma_atom_v,
            tma_value,
        ).launch(
            grid=(
                cute.ceil_div(q.shape[1], self.tile_m),
                q.shape[2],
                q.shape[0] * self.num_splits,
            ),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )
        if cutlass.const_expr(self.num_splits > 1):
            self.combine(partials, out, qo_row_indices).launch(
                grid=(cute.ceil_div(q.shape[1], 4), q.shape[2], q.shape[0]),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        key_pool: cute.Tensor,
        value_pool: cute.Tensor,
        context_pages: cute.Tensor,
        beam_pages: cute.Tensor,
        ancestor_columns: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
        partials: cute.Tensor,
        out: cute.Tensor,
        scale: cutlass.Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_k,
        tma_key,
        tma_atom_v,
        tma_value,
    ):
        allocator = SmemAllocator()

        sQ = allocator.allocate_tensor(
            cutlass.BFloat16,
            sQ_layout.outer,
            byte_alignment=1024,
            swizzle=sQ_layout.inner,
        )

        sK = allocator.allocate_tensor(
            cutlass.BFloat16,
            sK_layout.outer,
            byte_alignment=1024,
            swizzle=sK_layout.inner,
        )

        sV = allocator.allocate_tensor(
            cutlass.BFloat16,
            sV_layout.outer,
            byte_alignment=1024,
            swizzle=sV_layout.inner,
        )

        sVt = cute.make_tensor(
            sV.iterator,
            cute.select(sV.layout, mode=[1, 0]),
        )

        beam_tile, head, batch_split = cute.arch.block_idx()
        batch = batch_split // self.num_splits
        split = batch_split % self.num_splits
        thread_idx, _, _ = cute.arch.thread_idx()
        context_barrier = None
        if cutlass.const_expr(self.tma_kv):
            context_barrier = allocator.allocate_array(cutlass.Uint64, 1)
            if thread_idx < 32:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(context_barrier, 1)
                cpasync.prefetch_descriptor(tma_atom_k)
                cpasync.prefetch_descriptor(tma_atom_v)
            cute.arch.mbarrier_init_fence()

        beam_begin = beam_tile * self.tile_m
        kv_head = head // self.q_heads_per_kv_head

        context_len = context_lens[batch]
        history_len = history_lens[batch]

        for i in cutlass.range(
            self.tile_m * self.head_dim // self.num_threads, unroll_full=True
        ):
            linear = thread_idx + i * self.num_threads

            local_beam = linear // self.head_dim
            dim = linear % self.head_dim
            beam = beam_begin + local_beam

            q_value = cutlass.BFloat16(0.0)
            if beam < q.shape[1]:
                q_batch = batch
                q_beam = beam
                if cutlass.const_expr(self.mapped_qo_rows):
                    physical_row = cutlass.Int64(qo_row_indices[batch, beam])
                    q_batch = physical_row // q.shape[1]
                    q_beam = physical_row % q.shape[1]
                q_value = q[q_batch, q_beam, head, dim]

            sQ[local_beam, dim] = q_value

        cute.arch.sync_threads()

        # Warp MMA takes register operands. P stays resident; Q/K/V
        # register operands reuse K16 slice 0 on every reduction iteration.
        thr_mma_qk = tiled_mma_qk.get_slice(thread_idx)
        thr_mma_pv = tiled_mma_pv.get_slice(thread_idx)
        shared_q = thr_mma_qk.partition_A(sQ)
        shared_k = thr_mma_qk.partition_B(sK)
        shared_v = thr_mma_pv.partition_B(sVt)
        fragment_q = thr_mma_qk.make_fragment_A(shared_q)
        fragment_k = thr_mma_qk.make_fragment_B(shared_k)
        fragment_v = thr_mma_pv.make_fragment_B(shared_v)
        smem_atom_q = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
        )
        smem_atom_k = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16
        )
        smem_atom_v = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16
        )
        smem_copy_q = cute.make_tiled_copy_A(smem_atom_q, tiled_mma_qk).get_slice(
            thread_idx
        )
        smem_copy_k = cute.make_tiled_copy_B(smem_atom_k, tiled_mma_qk).get_slice(
            thread_idx
        )
        smem_copy_v = cute.make_tiled_copy_B(smem_atom_v, tiled_mma_pv).get_slice(
            thread_idx
        )
        shared_q_copy = smem_copy_q.partition_S(sQ)
        shared_k_copy = smem_copy_k.partition_S(sK)
        shared_v_copy = smem_copy_v.partition_S(sVt)
        fragment_q_copy = smem_copy_q.retile(fragment_q)
        fragment_k_copy = smem_copy_k.retile(fragment_k)
        fragment_v_copy = smem_copy_v.retile(fragment_v)

        score_coordinates = tiled_mma_qk.get_slice(thread_idx).partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        )
        output_coordinates = tiled_mma_pv.get_slice(thread_idx).partition_C(
            cute.make_identity_tensor((self.tile_m, self.head_dim))
        )
        scores = cute.make_rmem_tensor(score_coordinates.shape, cutlass.Float32)
        rP = cute.make_rmem_tensor(score_coordinates.shape, cutlass.BFloat16)
        p_mma = layout_utils.reshape_acc_to_frgA(rP)
        accum = cute.make_rmem_tensor(output_coordinates.shape, cutlass.Float32)
        accum.fill(0.0)
        scores_mn = layout_utils.reshape_acc_to_mn(scores)
        accum_mn = layout_utils.reshape_acc_to_mn(accum)
        score_coordinates_mn = layout_utils.reshape_acc_to_mn(score_coordinates)
        output_coordinates_mn = layout_utils.reshape_acc_to_mn(output_coordinates)

        num_rows = cute.size(accum_mn, mode=[0])
        num_score_columns = cute.size(scores_mn, mode=[1])
        num_output_columns = cute.size(accum_mn, mode=[1])
        row_max = cute.make_rmem_tensor((num_rows,), cutlass.Float32)
        row_sum = cute.make_rmem_tensor((num_rows,), cutlass.Float32)
        row_max.fill(-cutlass.Float32.inf)
        row_sum.fill(0.0)

        context_tiles = cute.ceil_div(context_len, self.tile_n)
        first_tile = context_tiles * split // self.num_splits
        last_tile = context_tiles * (split + 1) // self.num_splits
        tma_phase = cutlass.Int32(0)
        for context_tile in cutlass.range(first_tile, last_tile):
            context_begin = context_tile * self.tile_n
            tma_tile = cutlass.Boolean(False)
            if cutlass.const_expr(self.tma_kv):
                tma_tile = context_begin + self.tile_n <= context_len
                if tma_tile:
                    self.load_context_tma(
                        sK,
                        sV,
                        context_pages,
                        batch,
                        kv_head,
                        context_begin,
                        tma_atom_k,
                        tma_key,
                        tma_atom_v,
                        tma_value,
                        context_barrier,
                        tma_phase,
                    )
                    tma_phase ^= 1
            if not tma_tile:
                for i in cutlass.range(
                    self.tile_n * self.head_dim // self.num_threads, unroll_full=True
                ):
                    linear = thread_idx + i * self.num_threads
                    local_token = linear // self.head_dim
                    dim = linear % self.head_dim
                    token = context_begin + local_token
                    key_value = cutlass.BFloat16(0.0)
                    value_value = cutlass.BFloat16(0.0)
                    if token < context_len:
                        page = cutlass.Int64(
                            context_pages[batch, token // self.page_size]
                        )
                        slot = page * cutlass.Int64(self.page_size) + cutlass.Int64(
                            token % self.page_size
                        )
                        key_value = key_pool[slot, kv_head, dim]
                        value_value = value_pool[slot, kv_head, dim]
                    # A masked probability must never multiply NaN padding.
                    sK[local_token, dim] = key_value
                    sV[local_token, dim] = value_value
            cute.arch.sync_threads()

            scores.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(shared_q, mode=[2])):
                cute.copy(
                    smem_copy_q,
                    shared_q_copy[None, None, k],
                    fragment_q_copy[None, None, 0],
                )
                cute.copy(
                    smem_copy_k,
                    shared_k_copy[None, None, k],
                    fragment_k_copy[None, None, 0],
                )
                cute.gemm(
                    tiled_mma_qk,
                    scores,
                    fragment_q[None, None, 0],
                    fragment_k[None, None, 0],
                    scores,
                )

            for r in cutlass.range_constexpr(num_rows):
                local_beam = score_coordinates_mn[r, 0][0]
                beam = beam_begin + local_beam
                new_max = row_max[r]
                for c in cutlass.range_constexpr(num_score_columns):
                    token = context_begin + score_coordinates_mn[r, c][1]
                    score = -cutlass.Float32.inf
                    if beam < q.shape[1] and token < context_len:
                        score = scores_mn[r, c] * scale
                    scores_mn[r, c] = score
                    new_max = cute.arch.fmax(new_max, score)
                for i in cutlass.range_constexpr(2):
                    new_max = cute.arch.fmax(
                        new_max,
                        cute.arch.shuffle_sync_bfly(new_max, offset=1 << i),
                    )
                safe_max = new_max
                if new_max == -cutlass.Float32.inf:
                    safe_max = cutlass.Float32(0.0)
                old_weight = cute.math.exp2((row_max[r] - safe_max) * _LOG2_E)
                tile_sum = cutlass.Float32(0.0)
                for c in cutlass.range_constexpr(num_score_columns):
                    weight = cute.math.exp2((scores_mn[r, c] - safe_max) * _LOG2_E)
                    scores_mn[r, c] = weight
                    tile_sum += weight
                # Reduce only this tile; previous row_sum is already replicated.
                for i in cutlass.range_constexpr(2):
                    tile_sum += cute.arch.shuffle_sync_bfly(tile_sum, offset=1 << i)
                row_sum[r] = row_sum[r] * old_weight + tile_sum
                row_max[r] = new_max
                for c in cutlass.range_constexpr(num_output_columns):
                    accum_mn[r, c] = accum_mn[r, c] * old_weight

            rP.store(scores.load().to(cutlass.BFloat16))
            for k in cutlass.range_constexpr(cute.size(p_mma, mode=[2])):
                cute.copy(
                    smem_copy_v,
                    shared_v_copy[None, None, k],
                    fragment_v_copy[None, None, 0],
                )
                cute.gemm(
                    tiled_mma_pv,
                    accum,
                    p_mma[None, None, k],
                    fragment_v[None, None, 0],
                    accum,
                )
            # Preserve the FP32 softmax weight residual in a second BF16 MMA.
            rP.store(
                (
                    scores.load()
                    - scores.load().to(cutlass.BFloat16).to(cutlass.Float32)
                ).to(cutlass.BFloat16)
            )
            for k in cutlass.range_constexpr(cute.size(p_mma, mode=[2])):
                cute.copy(
                    smem_copy_v,
                    shared_v_copy[None, None, k],
                    fragment_v_copy[None, None, 0],
                )
                cute.gemm(
                    tiled_mma_pv,
                    accum,
                    p_mma[None, None, k],
                    fragment_v[None, None, 0],
                    accum,
                )
            # All shared-memory consumers finish before the next tile overwrites it.
            cute.arch.sync_threads()

        # Four threads share a beam row. Its short, private history stays SIMT.
        quad_lane = thread_idx % 4
        for history_step in cutlass.range(split, history_len, self.num_splits):
            read_current = cutlass.Boolean(False)
            if cutlass.const_expr(self.direct_current):
                read_current = history_step == history_len - 1
            for r in cutlass.range_constexpr(num_rows):
                local_beam = output_coordinates_mn[r, 0][0]
                beam = beam_begin + local_beam
                slot = cutlass.Int64(0)
                current_row = cutlass.Int64(0)
                score = cutlass.Float32(0.0)
                if beam < q.shape[1]:
                    # Only past steps follow ancestry. The new token belongs to this beam.
                    if cutlass.const_expr(self.direct_current):
                        if read_current:
                            current_row = cutlass.Int64(batch * q.shape[1] + beam)
                            if cutlass.const_expr(self.mapped_current_rows):
                                current_row = cutlass.Int64(row_indices[batch, beam])
                            for k in cutlass.range_constexpr(self.head_dim // 4):
                                dim = quad_lane + k * 4
                                key = current_key[current_row, kv_head, dim]
                                score += cutlass.Float32(
                                    sQ[local_beam, dim]
                                ) * cutlass.Float32(key)
                    if not read_current:
                        column = cutlass.Int64(
                            ancestor_columns[batch, beam, history_step]
                        )
                        page = cutlass.Int64(
                            beam_pages[batch, history_step, column // self.page_size]
                        )
                        slot = (
                            page * cutlass.Int64(self.page_size)
                            + column % self.page_size
                        )
                        for k in cutlass.range_constexpr(self.head_dim // 4):
                            dim = quad_lane + k * 4
                            score += cutlass.Float32(
                                sQ[local_beam, dim]
                            ) * cutlass.Float32(key_pool[slot, kv_head, dim])
                # Keep shuffles outside the tail-beam predicate.
                for i in cutlass.range_constexpr(2):
                    score += cute.arch.shuffle_sync_bfly(score, offset=1 << i)
                score *= scale
                if beam < q.shape[1]:
                    new_max = cute.arch.fmax(row_max[r], score)
                    old_weight = cute.math.exp2((row_max[r] - new_max) * _LOG2_E)
                    token_weight = cute.math.exp2((score - new_max) * _LOG2_E)
                    row_sum[r] = row_sum[r] * old_weight + token_weight
                    row_max[r] = new_max
                    for c in cutlass.range_constexpr(num_output_columns):
                        dim = output_coordinates_mn[r, c][1]
                        value = cutlass.Float32(0.0)
                        if cutlass.const_expr(self.direct_current):
                            if read_current:
                                value = cutlass.Float32(
                                    current_value[current_row, kv_head, dim]
                                )
                        if not read_current:
                            value = cutlass.Float32(value_pool[slot, kv_head, dim])
                        accum_mn[r, c] = (
                            accum_mn[r, c] * old_weight + token_weight * value
                        )

        for r in cutlass.range_constexpr(num_rows):
            beam = beam_begin + output_coordinates_mn[r, 0][0]
            if beam < q.shape[1]:
                if cutlass.const_expr(self.num_splits == 1):
                    out_batch = batch
                    out_beam = beam
                    if cutlass.const_expr(self.mapped_qo_rows):
                        physical_row = cutlass.Int64(qo_row_indices[batch, beam])
                        out_batch = physical_row // out.shape[1]
                        out_beam = physical_row % out.shape[1]
                    inv_sum = cutlass.Float32(0.0)
                    if row_sum[r] > 0.0:
                        inv_sum = cutlass.Float32(1.0) / row_sum[r]
                    for c in cutlass.range_constexpr(num_output_columns):
                        dim = output_coordinates_mn[r, c][1]
                        out[out_batch, out_beam, head, dim] = cutlass.BFloat16(
                            accum_mn[r, c] * inv_sum
                        )
                else:
                    if quad_lane == 0:
                        partials[batch, beam, head, split, 0] = row_max[r]
                        partials[batch, beam, head, split, 1] = row_sum[r]
                    for c in cutlass.range_constexpr(num_output_columns):
                        dim = output_coordinates_mn[r, c][1]
                        partials[batch, beam, head, split, dim + 2] = accum_mn[r, c]

    @cute.jit
    def load_context_tma(
        self,
        sK: cute.Tensor,
        sV: cute.Tensor,
        context_pages: cute.Tensor,
        batch: cutlass.Int32,
        kv_head: cutlass.Int32,
        context_begin: cutlass.Int32,
        tma_atom_k,
        tma_key,
        tma_atom_v,
        tma_value,
        context_barrier,
        phase: cutlass.Int32,
    ):
        thread_idx, _, _ = cute.arch.thread_idx()
        if thread_idx < 32:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    context_barrier, self.tile_n * self.head_dim * 2 * 2
                )
            for page_in_tile in cutlass.range_constexpr(self.tile_n // 16):
                physical_page = context_pages[batch, context_begin // 16 + page_in_tile]
                for half in cutlass.range_constexpr(self.head_dim // 64):
                    src_k = cute.local_tile(
                        tma_key[None, None, kv_head], (16, 64), (physical_page, half)
                    )
                    src_v = cute.local_tile(
                        tma_value[None, None, kv_head], (16, 64), (physical_page, half)
                    )
                    dst_k = cute.local_tile(sK, (16, 64), (page_in_tile, half))
                    dst_v = cute.local_tile(sV, (16, 64), (page_in_tile, half))
                    copy_k, coord_k = cpasync.tma_partition(
                        tma_atom_k,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(dst_k, 0, 2),
                        cute.group_modes(src_k, 0, 2),
                    )
                    copy_v, coord_v = cpasync.tma_partition(
                        tma_atom_v,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(dst_v, 0, 2),
                        cute.group_modes(src_v, 0, 2),
                    )
                    # The TMA copy atom elects its issuing lane itself.
                    cute.copy(tma_atom_k, coord_k, copy_k, tma_bar_ptr=context_barrier)
                    cute.copy(tma_atom_v, coord_v, copy_v, tma_bar_ptr=context_barrier)
        cute.arch.mbarrier_wait(context_barrier, phase)

    @cute.kernel
    def combine(
        self, partials: cute.Tensor, out: cute.Tensor, qo_row_indices: cute.Tensor
    ):
        # One warp merges one beam's unnormalized FP32 attention states.
        beam_tile, head, batch = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        beam = beam_tile * 4 + thread // 32
        lane = thread % 32
        lane_split = lane % self.combine_group_size
        if beam < out.shape[1]:
            out_batch = batch
            out_beam = beam
            if cutlass.const_expr(self.mapped_qo_rows):
                physical_row = cutlass.Int64(qo_row_indices[batch, beam])
                out_batch = physical_row // out.shape[1]
                out_beam = physical_row % out.shape[1]
            split_max = -cutlass.Float32.inf
            split_sum = cutlass.Float32(0.0)
            if lane_split < self.num_splits:
                split_max = partials[batch, beam, head, lane_split, 0]
                split_sum = partials[batch, beam, head, lane_split, 1]
            row_max = split_max
            for i in cutlass.range_constexpr(self.combine_group_bits):
                row_max = cute.arch.fmax(
                    row_max, cute.arch.shuffle_sync_bfly(row_max, offset=1 << i)
                )
            safe_max = row_max
            if row_max == -cutlass.Float32.inf:
                safe_max = cutlass.Float32(0.0)
            weight = cute.math.exp2((split_max - safe_max) * _LOG2_E)
            denominator = weight * split_sum
            for i in cutlass.range_constexpr(self.combine_group_bits):
                denominator += cute.arch.shuffle_sync_bfly(denominator, offset=1 << i)

            numerators = cute.make_rmem_tensor(
                (cute.ceil_div(self.head_dim, 32),), cutlass.Float32
            )
            numerators.fill(0.0)
            for split in cutlass.range_constexpr(self.num_splits):
                split_weight = cute.arch.shuffle_sync(
                    weight,
                    split,
                    mask_and_clamp=((32 - self.combine_group_size) << 8) | 31,
                )
                for i in cutlass.range_constexpr(cute.ceil_div(self.head_dim, 32)):
                    dim = lane + i * 32
                    if dim < self.head_dim:
                        numerators[i] += (
                            split_weight * partials[batch, beam, head, split, dim + 2]
                        )
            inv_sum = cutlass.Float32(0.0)
            if denominator > 0.0:
                inv_sum = cutlass.Float32(1.0) / denominator
            for i in cutlass.range_constexpr(cute.ceil_div(self.head_dim, 32)):
                dim = lane + i * 32
                if dim < self.head_dim:
                    out[out_batch, out_beam, head, dim] = cutlass.BFloat16(
                        numerators[i] * inv_sum
                    )


# -----------------------------------------------------------------------------
# Adaptive-precision implementation.
# -----------------------------------------------------------------------------


@dsl_user_op
def any_refinement(flag, *, loc=None, ip=None):
    # The m64 packed path has a single team and uses this vote to retire
    # the K stage as well as to decide on the correction consistently.
    pred = llvm.inline_asm(
        T.i32(),
        [Int32(flag).ir_value(loc=loc, ip=ip)],
        """{ .reg .pred a,b;
            setp.ne.s32 a, $1, 0;
            bar.red.or.pred b, 0, a;
            selp.u32 $0, 1, 0, b; }""",
        "=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(pred) != 0


@dsl_user_op
def f16pair_peak(x, y, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            "max.xorsign.abs.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bfmax2(a, b, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.bf16x2 $0,$1,$2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bfmin2(a, b, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "min.bf16x2 $0,$1,$2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def dot_add(a, b, c, *, loc=None, ip=None):
    # BF16 multiplicands and one FP32 rounding of the FP32 accumulator.
    lhs = BFloat16(a).bitcast(cutlass.Int16).ir_value(loc=loc, ip=ip)
    rhs = BFloat16(b).bitcast(cutlass.Int16).ir_value(loc=loc, ip=ip)
    val = Float32(c).ir_value(loc=loc, ip=ip)
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [lhs, rhs, val],
            "fma.rn.f32.bf16 $0, $1, $2, $3;",
            "=f,h,h,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rn_fma(a, b, c, *, loc=None, ip=None):
    vals = [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c)]
    return Float32(
        llvm.inline_asm(
            T.f32(),
            vals,
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rn_mul(a, b, *, loc=None, ip=None):
    vals = [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b)]
    return Float32(
        llvm.inline_asm(
            T.f32(),
            vals,
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rn_div(a, b, *, loc=None, ip=None):
    vals = [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b)]
    return Float32(
        llvm.inline_asm(
            T.f32(),
            vals,
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _run_decode(
    inputs, cache_key, store_args, direct_current, mapped_current_rows, mapped_qo_rows
):
    q, key_pool, _, context_pages, *_ = inputs
    b, w, h, d = q.shape
    hk = key_pool.shape[1]
    m, n = 64, 64
    cap = (context_pages.shape[1] * 16 + n - 1) // n
    # Only complete groups after the last full wave use a split reduction.
    groups = h * ((w + m - 1) // m)
    sm = torch.cuda.get_device_properties(q.device).multi_processor_count
    wave = max(1, 2 * sm // b)
    tail = groups % wave
    bulk = groups - tail
    waves = (tail * 2 + wave - 1) // wave
    blocks = min(tail * min(cap, 8), wave * waves)
    splits = (blocks + tail - 1) // tail if tail else 1
    short = tail * splits - blocks
    if splits <= 1:
        bulk, tail, splits, short = groups, 0, 1, 0
    teams = 2 if blocks % 2 == 0 else 1
    with torch.cuda.device(q.device):
        out = torch.empty((b, w, h, d), dtype=q.dtype, device=q.device)
        if tail == 0:
            partial = torch.empty((1, 1, 1, m, d), dtype=torch.float32, device=q.device)
            stats = torch.empty((1, 1, m, 1, 2), dtype=torch.float32, device=q.device)
        else:
            partial = torch.empty(
                (b, tail, splits, m, d), dtype=torch.float32, device=q.device
            )
            stats = torch.empty(
                (b, tail, m, splits, 2), dtype=torch.float32, device=q.device
            )
        # Values are gathered inside the invocation. The trailing 128
        # FP16 elements of each tile hold the four-token error bounds.
        workspace = out
        if bulk:
            workspace = torch.empty(
                (b, hk, cap, n * (d + 2)), dtype=torch.float16, device=q.device
            )
        flags = torch.empty(
            (b, groups, splits, 4, 2), dtype=torch.int32, device=q.device
        )
        ranges = torch.empty(
            (b, hk, 32) if bulk else (1, 1, 1), dtype=torch.int32, device=q.device
        )
        # Disjoint FP32 scratch for the repair workers served by the merge.
        subtiles = 2 if bulk == 0 else 1
        words = (d + 2 * 128 + 32) * 16 + 256 * 16
        rscratch = torch.empty(
            (b, groups * subtiles, words) if tail and not bulk else (1, 1, 4),
            dtype=torch.float32,
            device=q.device,
        )
        tensors = (*inputs, workspace, partial, stats, out, flags, ranges, rscratch)
        cache_key = (_Decode, cache_key, m, n, splits, short, bulk, tail, teams, sm)
        fn = _lookup_compiled(cache_key)
        if fn is None:
            args = [
                from_dlpack(
                    t.detach(),
                    assumed_align=16
                    if i < 3 or i in (8, 9) or i >= len(inputs)
                    else t.element_size(),
                    use_32bit_stride=False,
                    enable_tvm_ffi=True,
                )
                for i, t in enumerate(tensors)
            ]
            dec = _Decode(
                m,
                n,
                d,
                h // hk,
                splits,
                short,
                teams,
                bulk,
                tail,
                _CurrentKVStore(*store_args) if store_args is not None else None,
                direct_current,
                mapped_current_rows,
                mapped_qo_rows,
            )
            # Cap merge registers only as far as one resident wave of
            # merge blocks requires; the cold repair path may spill.
            dec.merge_occupancy = (
                min(8, max(2, (8 * tail * b + sm - 1) // sm)) if tail else 0
            )
            fn = cute.compile(
                dec,
                *args,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
        fn = _remember_compiled(cache_key, fn, torch.cuda.is_current_stream_capturing())
        fn(*tensors)
        return out


@cute.jit
def vec(ptr: cute.Pointer, size: cutlass.Constexpr):
    return cute.make_tensor(ptr, cute.make_layout(size))


@cute.jit
def transpose_two(x: cute.Tensor, lane: Int32):
    p = cute.recast_tensor(x, Int32)
    a = p[0]
    b = p[1]
    flip = lane % 2 != 0
    z = a if flip else b
    w = cute.arch.shuffle_sync_bfly(z, offset=1)
    p[0] = w if flip else a
    p[1] = b if flip else w


@cute.jit
def transpose_pairs(x: cute.Tensor, lane: Int32):
    # Across a quad, transpose a 4x4 matrix of BF16 pairs in two butterfly steps.
    p = cute.recast_tensor(x, Int32)
    for i in cutlass.range_constexpr(2):
        for j in cutlass.range_constexpr(4):
            if const_expr((j & (1 << i)) == 0):
                other = j + (1 << i)
                flip = (lane & (1 << i)) != 0
                a = p[j]
                b = p[other]
                send = a if flip else b
                recv = cute.arch.shuffle_sync_bfly(send, offset=1 << i)
                p[j] = recv if flip else a
                p[other] = b if flip else recv


@dsl_user_op
def team_barrier(team, *, loc=None, ip=None):
    # Non-aligned named barriers for the two independent 4-warp teams.
    llvm.inline_asm(
        None,
        [team.ir_value(loc=loc, ip=ip)],
        "barrier.cta.sync $0, 128;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def round_pair(x, y, *, loc=None, ip=None):
    # sub.f32.f16 takes the half argument first. Keep h - p, whose
    # magnitude equals |p - h|. Only the correction paths need p - h.
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 h, l;
            .reg .f16 a, b;
            .reg .f32 rx, ry;
            cvt.rn.f16x2.f32 h,$3,$2;
            mov.b32 {a,b},h;
            sub.rn.f32.f16 rx,a,$2;
            sub.rn.f32.f16 ry,b,$3;
            cvt.rn.f16x2.f32 l,ry,rx;
            mov.b32 $0,h;
            mov.b32 $1,l;
        }""",
        "=r,=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def sum4_absolute_pairs(a, b, c, d, *, loc=None, ip=None):
    value = llvm.inline_asm(
        T.i32(),
        [v.ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        """{
            .reg .b32 x0,x1,x2,x3;
            abs.f16x2 x0,$1;
            abs.f16x2 x1,$2;
            abs.f16x2 x2,$3;
            abs.f16x2 x3,$4;
            add.rn.f16x2 x0,x0,x1;
            add.rn.f16x2 x2,x2,x3;
            add.rn.f16x2 $0,x0,x2;
        }""",
        "=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(value)


@dsl_user_op
def half4_to_e4(a, b, *, loc=None, ip=None):
    out = llvm.inline_asm(
        T.i32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 x,y;
            cvt.rn.satfinite.e4m3x2.f16x2 x,$1;
            cvt.rn.satfinite.e4m3x2.f16x2 y,$2;
            mov.b32 $0,{x,y};
        }""",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def load_scale_matrix(ptr, *, loc=None, ip=None):
    # Row-major table [16 K positions, 8 output groups]. Each warp
    # needs the two transposed 8x8 fragments of the B matrix.
    addr = ptr.toint(loc=loc, ip=ip)
    pair = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0,$1}, [$2];",
        "=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), pair, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), pair, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def packed_min(a, b, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "min.f16x2 $0,$1,$2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def packed_max(a, b, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.f16x2 $0,$1,$2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def normalized_codes(a, b, inv, *, loc=None, ip=None):
    # At 12320 the FP32 spacing is 2^-10. Inside [-32,32) the
    # rounded result has fixed upper bits and its signed offset fits
    # in the low sixteen bits. The caller checks range before packing.
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip) for v in (a, b, inv)],
            """{
            .reg .f32 x,y;
            fma.rn.f32 x,$1,$3,0f46408000;
            fma.rn.f32 y,$2,$3,0f46408000;
            prmt.b32 $0,x,y,0x5410;
        }""",
            "=r,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def normalized_values(w, *, loc=None, ip=None):
    pair = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [w.ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 x,y;
            prmt.b32 x,$2,0x46400000,0x7610;
            prmt.b32 y,$2,0x46400000,0x7632;
            add.rn.f32 $0,x,0fC6408000;
            add.rn.f32 $1,y,0fC6408000;
        }""",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), pair, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), pair, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def load_codes(p, out, *, loc=None, ip=None):
    # Normalized partials start at multiples of sixteen bytes.
    addr = p.toint(loc=loc, ip=ip)
    data = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    for i in range(4):
        out[i] = Int32(llvm.extractvalue(T.i32(), data, [i], loc=loc, ip=ip))


@dsl_user_op
def load_partial8(p, out, *, loc=None, ip=None):
    # Internal allocator and FP32 row/lane offsets preserve 32B alignment.
    addr = p.toint(loc=loc, ip=ip)
    data = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7},[$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    for i in range(8):
        out[i] = Float32(llvm.extractvalue(T.f32(), data, [i], loc=loc, ip=ip))


@cute.jit
def read_partial(p, out, count: cutlass.Constexpr):
    if const_expr(count == 8):
        load_partial8(p, out)
    else:
        cute.autovec_copy(vec(p, count), out)


@dsl_user_op
def store_partial8(p, x, *, loc=None, ip=None):
    addr = p.toint(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [x[i].ir_value(loc=loc, ip=ip) for i in range(8)],
        "st.global.v8.b32 [$0],{$1,$2,$3,$4,$5,$6,$7,$8};",
        "l,f,f,f,f,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bulk_g2s(dst, src, nbytes, barrier, *, loc=None, ip=None):
    shared = dst.toint(loc=loc, ip=ip)
    global_addr = src.toint(loc=loc, ip=ip)
    token = barrier.toint(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [
            Int32(shared).ir_value(loc=loc, ip=ip),
            Int64(global_addr).ir_value(loc=loc, ip=ip),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            Int32(token).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0],[$1],$2,[$3];",
        "r,l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def scaled_halfpair(raw, *, loc=None, ip=None):
    # Use mixed BF16 multiplication and an FP32 destination for the
    # change of exponent. The 0x3e00 operand is exactly one eighth.
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [raw.ir_value(loc=loc, ip=ip)],
            """{
            .reg .b16 a,b,s;
            .reg .f32 x,y;
            mov.b32 {a,b},$1;
            mov.b16 s,0x3e00;
            fma.rn.f32.bf16 x,a,s,0f00000000;
            fma.rn.f32.bf16 y,b,s,0f00000000;
            cvt.rn.f16x2.f32 $0,y,x;
        }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class _Decode:
    def __init__(
        self,
        m,
        n,
        d,
        group,
        splits,
        short,
        teams,
        bulk,
        tail,
        store,
        direct_current,
        mapped_current_rows,
        mapped_qo_rows,
    ):
        self.store = store
        self.direct_current = direct_current
        self.mapped_current_rows = mapped_current_rows
        self.mapped_qo_rows = mapped_qo_rows
        self.bulk, self.tail = bulk, tail
        self.local_v = bulk == 0
        self.teams = teams
        self.m, self.n, self.d = m, n, d
        self.group, self.splits = group, splits
        self.threads = m * 2
        self.short = short
        self.fewer = short
        self.g = group
        self.bundle = 1
        self.subtiles = 2 if bulk == 0 else 1
        self.repair_span = m // self.subtiles
        self.warps = 4
        self.cache = 128
        self.nr = 16
        # E4M3 coverage of the residual alone is insufficient for amplified
        # values. Select ordered FP32 at considerably smaller magnitudes than
        # the overflow points of either packed data type.
        self.limit = 512.0
        # Intermediate magnitudes always receive the full FP16 low
        # product. The second rounding of the probability contributes
        # about 2^-22 times V in the normal range.
        self.extra_precision = 256.0
        # Additional cancellation guard in units of |V| times the largest
        # scaled score. A few FP32 ulps of score error can matter here.
        self.product_limit = 8192.0
        self.dot_scale = d**-0.5
        self.scale2 = d**-0.5 * 1.4426950408889634
        self.tile_size = n * d
        # Pack V with few resident blocks so that most SMs are free to start
        # the attention prologue (cold Q and first K page) under PDL.
        self.pack_y = 16 if bulk else 32
        self.pack_sub = 4
        # For D128 on low-reuse grids, stage some V sectors together
        # with K. This reduces the live footprint of V across QK.
        self.stage = 6 if self.local_v and d == 128 else 0
        self.smem_size = n * (2 * d + 8) + self.stage * self.threads * 8
        # Context weights carry 15 extra exponent bits. Shift V down
        # uniformly to leave room in FP16 and apply the same factor to
        # the normalization sum and to every private history weight.
        self.exp_shift = 15.0
        self.v_scale = 0.125
        self.history_shift = 12.0
        self.split_bits = (splits - 1).bit_length()
        # FP32 scratch per repair worker: Q rows, a score tile, token slots,
        # private slots and cached context scores of the first rdepth tokens.
        self.rdepth = 256
        self.merge_occupancy = 8

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        pages: cute.Tensor,
        beams: cute.Tensor,
        parents: cute.Tensor,
        cl: cute.Tensor,
        hl: cute.Tensor,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        persist_current: cute.Tensor,
        row_indices: cute.Tensor,
        beam_widths: cute.Tensor,
        qo_row_indices: cute.Tensor,
        packed: cute.Tensor,
        partial: cute.Tensor,
        stats: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        ranges: cute.Tensor,
        rscratch: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.store is not None):
            self.store.launch(
                q,
                k,
                v,
                beams,
                hl,
                current_key,
                current_value,
                persist_current,
                row_indices,
                beam_widths,
                stream,
            )

        if const_expr(not self.local_v):
            self.pack_v(v, pages, cl, packed, ranges).launch(
                grid=(v.shape[1], self.pack_y, q.shape[0]),
                block=(self.d * self.pack_sub, 1, 1),
                stream=stream,
            )
        mma16 = cute.make_tiled_mma(
            warp.MmaF16BF16Op(Float16, Float32, (16, 8, 16)),
            (self.m // 16, 1, 1),
            permutation_mnk=(self.m, 16, 16),
        )
        mma8 = cute.make_tiled_mma(
            warp.MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32)),
            (self.m // 16, 1, 1),
            permutation_mnk=(self.m, 16, 32),
        )
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.m // 16, 1, 1),
            permutation_mnk=(self.m, 16, 16),
        )
        smem_layout = cute.tile_to_shape(
            cute.make_layout((8, 64), stride=(64, 1)), (self.n, self.d), order=(0, 1)
        )
        teams = self.teams if const_expr(self.bulk % 2 == 0) else 1
        groups = self.bulk + self.tail * self.splits - self.short
        self.pair = (
            2 if const_expr(self.group % 2 == 0 and q.shape[1] % self.m == 0) else 1
        )
        self.tiles_x = cute.ceil_div(q.shape[1], self.m) * self.pair
        self.attend(
            current_key,
            current_value,
            row_indices,
            qo_row_indices,
            q,
            k,
            v,
            beams,
            parents,
            cl,
            hl,
            pages,
            packed,
            partial,
            stats,
            out,
            flags,
            mma,
            mma16,
            mma8,
            smem_layout,
            teams,
        ).launch(
            grid=(groups // teams, 1, q.shape[0]),
            block=(teams * self.threads, 1, 1),
            stream=stream,
            use_pdl=not self.local_v,
        )
        if const_expr(self.tail > 0 and self.local_v):
            # The merge grid also evaluates and serves all repair reports.
            self.merge(
                current_key,
                current_value,
                row_indices,
                qo_row_indices,
                partial,
                stats,
                out,
                q,
                k,
                v,
                pages,
                beams,
                parents,
                cl,
                hl,
                flags,
                ranges,
                rscratch,
            ).launch(
                grid=(self.m // 8, self.tail, q.shape[0]),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=True,
                **(
                    {
                        "min_blocks_per_mp": self.merge_occupancy,
                        "preferred_smem_carveout": 0,
                    }
                    if self.merge_occupancy
                    else {}
                ),
            )
        else:
            if const_expr(self.tail > 0):
                self.merge_only(qo_row_indices, partial, stats, out).launch(
                    grid=(self.m // 8, self.tail, q.shape[0]),
                    block=(128, 1, 1),
                    stream=stream,
                    use_pdl=True,
                    preferred_smem_carveout=0,
                )
            scratch = partial if const_expr(self.local_v) else packed
            self.precise(
                current_key,
                current_value,
                row_indices,
                qo_row_indices,
                q,
                k,
                v,
                pages,
                beams,
                parents,
                cl,
                hl,
                out,
                flags,
                scratch,
                ranges,
            ).launch(
                grid=(
                    self.tiles_x * self.subtiles,
                    q.shape[2] // self.pair,
                    q.shape[0],
                ),
                block=(128, 1, 1),
                stream=stream,
                use_pdl=(self.tail > 0),
            )

    @cute.kernel
    def pack_v(
        self,
        v: cute.Tensor,
        pages: cute.Tensor,
        cl: cute.Tensor,
        packed: cute.Tensor,
        ranges: cute.Tensor,
    ):
        kvh, first, batch = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        # The attention kernel may start now; it waits before reading `packed`.
        cute.arch.griddepcontrol_launch_dependents()
        thread_id = tid
        sub = tid // self.d
        tid = tid % self.d
        pos_bits = Int32(0)
        neg_bits = Int32(0)
        c = cl[batch]
        end = cute.ceil_div(c, self.n) * 2
        for block in cutlass.range(
            first * self.pack_sub + sub, end, self.pack_y * self.pack_sub
        ):
            tile = block // 2
            row = tid // (self.d // 8)
            col = tid % (self.d // 8)
            # Read four rows at a fixed D vector across two pages.
            # The 4*8 entries map to one pair of channel groups.
            raw = cute.make_rmem_tensor((8, 4), BFloat16)
            raw.fill(0.0)
            for i in cutlass.range_constexpr(2):
                pg = 2 * block + i
                if pg * 16 + row < c:
                    slot = Int32(pages[batch, pg]) * 16 + row
                    for half in cutlass.range_constexpr(2):
                        if pg * 16 + row + half * 8 < c:
                            off = (
                                (Int64(slot) + 8 * half) * v.shape[1] + kvh
                            ) * self.d + col * 8
                            src = v.iterator + cute.assume(off, divby=8)
                            cute.autovec_copy(vec(src, 8), raw[None, 2 * i + half])
            fp = cute.make_rmem_tensor((8, 4), Float32)
            fp.store(raw.load().to(Float32) * self.v_scale)
            values = cute.make_rmem_tensor((8, 4), Float16)
            values.store(fp.load().to(Float16))
            base = packed[batch, kvh, tile, None].iterator
            for j in cutlass.range_constexpr(4):
                local = (block % 2) * 32 + row + j * 8
                dst = (col // 8 * self.n + local) * 64 + ((col % 8) ^ (row % 8)) * 8
                cute.autovec_copy(
                    values[None, j], vec(base + cute.assume(dst, divby=8), 8)
                )
            halves = vec(cute.recast_ptr(values.iterator, dtype=Int32), 16)
            maxima = cute.make_rmem_tensor(4, Int32)
            minima = cute.make_rmem_tensor(4, Int32)
            for j in range_constexpr(4):
                maxima[j] = packed_max(
                    packed_max(halves[j], halves[4 + j]),
                    packed_max(halves[8 + j], halves[12 + j]),
                )
                minima[j] = packed_min(
                    packed_min(halves[j], halves[4 + j]),
                    packed_min(halves[8 + j], halves[12 + j]),
                )
            high = packed_max(
                packed_max(maxima[0], maxima[1]), packed_max(maxima[2], maxima[3])
            )
            low = packed_min(
                packed_min(minima[0], minima[1]), packed_min(minima[2], minima[3])
            )
            pos_bits = packed_max(pos_bits, high)
            neg_bits = packed_min(neg_bits, low)
            both = f16pair_peak(high, low) & 2147450879
            peak_bits = max(both >> 16, both & 65535)
            if const_expr(self.d == 128):
                peak_bits = max(
                    peak_bits, cute.arch.shuffle_sync_bfly(peak_bits, offset=1)
                )
            peak = cutlass.Int16(peak_bits).bitcast(Float16)
            if col % (self.d // 64) == 0:
                group = col // (self.d // 64)
                offset = (block % 2) * 64 + row * 8 + group
                packed[batch, kvh, tile, self.tile_size + offset] = Float16(peak)

        # Compress both signed extrema of all tiles read by this block
        # to one word. Every worker participates, including empty slices.
        pos_abs = pos_bits & 2147450879
        neg_abs = neg_bits & 2147450879
        pos_max = cute.arch.warp_redux_sync(max(pos_abs >> 16, pos_abs & 65535), "max")
        neg_max = cute.arch.warp_redux_sync(max(neg_abs >> 16, neg_abs & 65535), "max")
        alloc = SmemAllocator()
        words = alloc.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
        if thread_id % 32 == 0:
            words[thread_id // 32] = pos_max | (neg_max << 16)
        cute.arch.sync_threads()
        if thread_id < 32:
            w = Int32(0)
            if thread_id < self.pack_sub * self.d // 32:
                w = words[thread_id]
            hi = cute.arch.warp_redux_sync(w & 65535, "max")
            lo = cute.arch.warp_redux_sync(w >> 16, "max")
            if thread_id == 0:
                ranges[batch, kvh, first] = hi | (lo << 16)

    @cute.jit
    def load_page(self, pages: cute.Tensor, b: Int32, index: Int32, c: Int32):
        tid, _, _ = cute.arch.thread_idx()
        tid = tid % self.threads
        page_ix = index * (self.n // 16) + tid // 32
        page = Int32(0)
        if page_ix * 16 < c:
            page = Int32(pages[b, page_ix])
        return page

    @cute.jit
    def issue(
        self, pool: cute.Tensor, kvh: Int32, page: Int32, left: Int32, dst: cute.Pointer
    ):
        tid, _, _ = cute.arch.thread_idx()
        tid = tid % self.threads
        dvec = tid % (self.d // 8)
        y = (tid % 32) // (self.d // 8)
        # One warp handles the valid prefix of one physical page.
        # The swizzle acts on whole 16-byte vectors in each 64-channel panel.
        for j in cutlass.range_constexpr(self.d // 16):
            pos = y + j * (256 // self.d)
            row = (tid // 32) * 16 + pos
            ofs = ((Int64(page) * 16 + pos) * pool.shape[1] + kvh) * self.d + dvec * 8
            addr = (dvec // 8 * self.n + row) * 64 + ((dvec % 8) ^ (row % 8)) * 8
            num = Int32(16) if row < left else Int32(0)
            _copy_async(dst + addr, pool.iterator + ofs, 16, "cg", cp_size=num)

    @cute.jit
    def issue_v(
        self,
        pool: cute.Tensor,
        kvh: Int32,
        page: Int32,
        other: Int32,
        left: Int32,
        buf: cute.Pointer,
    ):
        tid = cute.arch.thread_idx()[0] % self.threads
        col = tid % 16
        y = tid % 64 // 16
        for jj in cutlass.range_constexpr(self.stage):
            j = jj % 4
            plane_row = y + (4 if jj < 4 else 0)
            pg = page if tid // 32 % 2 == j // 2 else other
            row = tid // 64 * 32 + j * 8 + plane_row
            slot = pg * 16 + plane_row + (j % 2) * 8
            off = (Int64(slot) * pool.shape[1] + kvh) * self.d + col * 8
            num = Int32(16) if row < left else Int32(0)
            dest = buf + self.tile_size * 2 + 512 + (tid + jj * self.threads) * 8
            _copy_async(dest, pool.iterator + off, 16, "cg", cp_size=num)

    @cute.jit
    def range_for_split(
        self, tiles: Int32, hist: Int32, s: Int32, ns: cutlass.Constexpr
    ):
        # Charge one context tile per active history split. Partition the
        # augmented work, then take out these charges to recover the true
        # context prefix. If tiles + hist < ns, extras cover all charges.
        each = (tiles + hist) // ns
        extra = tiles + hist - each * ns
        a = each * s + min(s, extra) - min(s, hist)
        b = each * (s + 1) + min(s + 1, extra) - min(s + 1, hist)
        return a, b

    @cute.jit
    def qo_row(
        self, indices: cute.Tensor, batch: Int32, beam: Int32, width: cutlass.Constexpr
    ):
        # Scratch, ancestor columns and pages use logical rows. Only Q and O
        # follow the flattened batch permutation, including in FP32 repair.
        if const_expr(self.mapped_qo_rows):
            row = Int64(indices[batch, beam])
            batch = row // width
            beam = row % width
        return batch, beam

    @cute.jit
    def history_slot(
        self,
        pages: cute.Tensor,
        parents: cute.Tensor,
        indices: cute.Tensor,
        batch: Int32,
        beam: Int32,
        step: Int32,
        steps: Int32,
        width: cutlass.Constexpr,
    ):
        # Nonnegative slots belong to the pool. Encode the direct row as
        # -1-row so FP32 repair can reuse the same address for both K and V.
        slot = Int32(0)
        read_current = cutlass.Boolean(False)
        if const_expr(self.direct_current):
            read_current = step == steps - 1
            if read_current:
                row = batch * width + beam
                if const_expr(self.mapped_current_rows):
                    row = Int32(indices[batch, beam])
                slot = -1 - row
        if not read_current:
            col = Int32(parents[batch, beam, step])
            slot = Int32(pages[batch, step, col // 16]) * 16 + col % 16
        return slot

    @cute.jit
    def history_ptr(
        self, pool: cute.Tensor, current: cute.Tensor, slot: Int32, head: Int32
    ):
        # Current K/V may be views into a fused projection with a padded stride.
        addr = Int64(0)
        if const_expr(self.direct_current):
            if slot < 0:
                addr = current[Int64(-1 - slot), head, None].iterator.toint()
            else:
                addr = pool[Int64(slot), head, None].iterator.toint()
        else:
            addr = pool[Int64(slot), head, None].iterator.toint()
        return cute.make_ptr(BFloat16, addr, cute.AddressSpace.gmem, assumed_align=16)

    @cute.jit
    def add_ancestry(
        self,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        full_history: Int32,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        beams: cute.Tensor,
        parents: cute.Tensor,
        qr: cute.Tensor,
        mx: cute.Tensor,
        den: cute.Tensor,
        o: cute.Tensor,
        magnitudes: cute.Tensor,
        batch: Int32,
        kvh: Int32,
        row0: Int32,
        tid: Int32,
        split: Int32,
        history: Int32,
        ns: Int32,
    ):
        lane = tid % 4
        paired = self.group % 2 == 0 and q.shape[1] % self.m == 0
        for step in cutlass.range(split, history, ns):
            for y in cutlass.range_constexpr(1 if const_expr(paired) else 2):
                row = row0 + y * 8
                hk = cute.make_rmem_tensor((8, self.d // 32), BFloat16)
                hv = cute.make_rmem_tensor((8, self.d // 32), BFloat16)
                hk.fill(0.0)
                hv.fill(0.0)
                if const_expr(q.shape[1] % self.m == 0) or row < q.shape[1]:
                    slot = self.history_slot(
                        beams,
                        parents,
                        row_indices,
                        batch,
                        row,
                        step,
                        full_history,
                        q.shape[1],
                    )
                    kp = self.history_ptr(k, current_key, slot, kvh)
                    vp = self.history_ptr(v, current_value, slot, kvh)
                    off = (lane % 2) * 8 + (lane // 2) * 4
                    for j in cutlass.range_constexpr(self.d // 16):
                        addr = cute.assume(off + j * 16, divby=4)
                        cute.autovec_copy(
                            vec(kp + addr, 4), vec(hk.iterator + 4 * j, 4)
                        )
                        cute.autovec_copy(
                            vec(vp + addr, 4), vec(hv.iterator + 4 * j, 4)
                        )
                hs = cute.make_tensor(
                    cute.recast_ptr(hv.iterator, dtype=Int32),
                    cute.make_layout(self.d // 8),
                )
                for kpair in range_constexpr(self.d // 8):
                    sub = kpair % 2
                    magnitudes[sub] = bfmax2(magnitudes[sub], hs[kpair])
                    magnitudes[2 + sub] = bfmin2(magnitudes[2 + sub], hs[kpair])
                for j in cutlass.range_constexpr(self.d // 16):
                    transpose_two(vec(hk.iterator + 4 * j, 4), tid)
                    transpose_two(vec(hv.iterator + 4 * j, 4), tid)
                for z in cutlass.range_constexpr(2 if const_expr(paired) else 1):
                    r = z if const_expr(paired) else y
                    tmp = cute.make_rmem_tensor(4, Float32)
                    tmp.fill(0.0)
                    for j in cutlass.range_constexpr(self.d // 4):
                        tmp[j % 4] = dot_add(
                            hk[j % 8, j // 8], qr[j % 8, j // 8, r], tmp[j % 4]
                        )
                    dot = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3])
                    dot += cute.arch.shuffle_sync_bfly(dot, offset=1)
                    dot += cute.arch.shuffle_sync_bfly(dot, offset=2)
                    lm = cute.arch.fmax(mx[r], dot)
                    f = cute.math.exp2((mx[r] - lm) * self.scale2, fastmath=True)
                    wt = cute.math.exp2(
                        (dot - lm) * self.scale2 + self.history_shift, fastmath=True
                    )
                    den[r] = den[r] * f + wt
                    mx[r] = lm
                    for j in cutlass.range_constexpr(self.d // 4):
                        o[j, r] = o[j, r] * f + Float32(hv[j % 8, j // 8]) * wt

    @cute.kernel
    def attend(
        self,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        beams: cute.Tensor,
        parents: cute.Tensor,
        cl: cute.Tensor,
        hl: cute.Tensor,
        pages: cute.Tensor,
        packed: cute.Tensor,
        partial: cute.Tensor,
        stats: cute.Tensor,
        out: cute.Tensor,
        flags: cute.Tensor,
        mma: cute.TiledMma,
        mma16: cute.TiledMma,
        mma8: cute.TiledMma,
        layout: cute.Layout,
        teams: cutlass.Constexpr,
    ):
        task, _, batch = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        rows = cute.ceil_div(q.shape[1], self.m)
        team = tid // self.threads
        tid = tid % self.threads
        groups = self.tail
        count = self.tail * self.splits - self.short
        large = self.short * (self.splits - 1)
        group, split, ns = task, Int32(0), Int32(1)
        owner = task * teams + team
        is_tail = task >= self.bulk // teams
        if is_tail:
            task = task - self.bulk // teams
            task = task + team * ((groups * self.splits - self.short) // teams)
            ns = Int32(self.splits)
            split = Int32(0)
            group = task
            if const_expr(
                large > 0 and large <= groups - self.short and count % 2 == 0
            ):
                if task < large:
                    ns = Int32(self.splits - 1)
                    group = task // (self.splits - 1)
                    split = task % (self.splits - 1)
                elif task >= count // 2 and task < count // 2 + large:
                    group = self.short + task - count // 2
                    split = Int32(0)
                else:
                    left = task - large
                    if task >= count // 2:
                        left = task - 2 * large
                    if left < large * (self.splits - 1):
                        group = self.short + left // (self.splits - 1)
                        split = Int32(1) + left % (self.splits - 1)
                    else:
                        left = left - large * (self.splits - 1)
                        group = self.short + large + left // self.splits
                        split = left % self.splits
            elif const_expr(self.splits > 1):
                if const_expr(self.short > 0):
                    if task < self.short * (self.splits - 1):
                        ns = Int32(self.splits - 1)
                        group = task // (self.splits - 1)
                        split = task % (self.splits - 1)
                    else:
                        group = (task + self.short) // self.splits
                        split = (task + self.short) % self.splits
                else:
                    group = task // self.splits
                    split = task % self.splits
            owner = group + self.bulk
        # On an even GQA ratio and full 64-row bands, the two
        # accumulator rows per quad belong to the same beam. Both
        # query heads can reuse the entire private key and value.
        paired = self.group % 2 == 0 and q.shape[1] % self.m == 0
        if const_expr(paired):
            h = (owner // (2 * rows)) * 2
            block = owner % (2 * rows)
            row0 = block * (self.m // 2) + tid // 4
        else:
            h = owner // rows
            block = owner % rows
            row0 = block * self.m + (tid // 32) * 16 + tid % 32 // 4
        kvh = h // self.group
        lane = tid % 4
        # Q is resident for the entire context loop. Each 32 columns maps
        # to four contiguous groups of eight items in the original query.
        rq = cute.make_rmem_tensor(((2, 2, 2), 1, self.d // 16), BFloat16)
        qr = cute.make_rmem_tensor((8, self.d // 32, 2), BFloat16)
        qr.fill(0.0)
        for r in cutlass.range_constexpr(2):
            row = row0 if const_expr(paired) else row0 + r * 8
            qh = h + r if const_expr(paired) else h
            if const_expr(q.shape[1] % self.m == 0) or row < q.shape[1]:
                physical_batch, physical_beam = self.qo_row(
                    qo_row_indices, batch, row, q.shape[1]
                )
                base = q[physical_batch, physical_beam, qh, None].iterator
                for j in cutlass.range_constexpr(self.d // 32):
                    cute.autovec_copy(
                        vec(base + cute.assume(j * 32 + lane * 8, divby=8), 8),
                        qr[None, j, r],
                    )

        c = cl[batch]
        history = hl[batch]
        tiles = cute.ceil_div(c, self.n)
        start = Int32(0)
        stop = tiles
        if is_tail:
            hh = min(history, Int32(self.splits))
            start, stop = self.range_for_split(tiles, hh, split, self.splits)
            if const_expr(self.short > 0):
                sh = min(history, Int32(self.splits - 1))
                if ns == self.splits - 1:
                    start, stop = self.range_for_split(
                        tiles, sh, split, self.splits - 1
                    )
                if const_expr(large <= groups - self.short and count % 2 == 0):
                    if group >= self.short and group < self.short + large:
                        partner = (group - self.short) % (self.splits - 1)
                        share = (tiles + sh) // (self.splits - 1)
                        remainder = tiles + sh - share * (self.splits - 1)
                        share += Int32(1) if partner < remainder else Int32(0)
                        target = cute.ceil_div((tiles + hh) * groups, count // 2)
                        charge = min(hh, Int32(1))
                        # a005 underfill tilt: the longer team of a pair runs alone after
                        # its partner leaves, so give the partner piece slightly less.
                        target -= (tiles + 24) // 48
                        if tiles < 32:
                            target -= Int32(1)
                        prefix = min(tiles, max(Int32(0), target - share - charge))
                        start = Int32(0)
                        stop = prefix
                        if split > 0:
                            lo, hi = self.range_for_split(
                                tiles - prefix, hh - charge, split - 1, self.splits - 1
                            )
                            start = lo + prefix
                            stop = hi + prefix

        alloc = SmemAllocator()
        buf = alloc.allocate_array(
            BFloat16, self.smem_size * teams, byte_alignment=1024
        )
        if const_expr(teams == 2):
            buf = buf + cute.assume(team * (self.smem_size), divby=512)
        if const_expr(pages.shape[1] <= 1028):
            page_capacity = cute.ceil_div(pages.shape[1], self.n // 16) * (self.n // 16)
            page_buffer = alloc.allocate_tensor(
                Int32, cute.make_layout(page_capacity * teams), byte_alignment=16
            )
            page_start = team * page_capacity
            # K0 uses its own page. The first K barrier also publishes
            # these page numbers for later K/V stages in the group.
            for ipage in cutlass.range(
                tid + self.n // 16, (stop - start) * (self.n // 16), self.threads
            ):
                pindex = start * (self.n // 16) + ipage
                phys = Int32(0)
                if pindex * 16 < c:
                    phys = Int32(pages[batch, pindex])
                page_buffer[page_start + ipage] = phys
        token = None
        other = Int32(0)
        page = Int32(0)
        fallback_slot = Int32(0)
        if const_expr(not self.local_v):
            token = alloc.allocate_array(cutlass.Uint64, teams) + team
            if tid == 0:
                cute.arch.mbarrier_init(token, 1)
            cute.arch.mbarrier_init_fence()
        if start < stop:
            if const_expr(self.local_v):
                fallback_slot = Int32(pages[batch, 0]) * 16
                pid = start * 4 + ((tid // 32) ^ 1)
                if pid * 16 < c:
                    other = Int32(pages[batch, pid])
            page = self.load_page(pages, batch, start, c)
            self.issue(k, kvh, page, c - start * self.n, buf)
            if const_expr(self.stage > 0):
                self.issue_v(v, kvh, page, other, c - start * self.n, buf)
        cute.arch.cp_async_commit_group()

        for r in cutlass.range_constexpr(2):
            for j in cutlass.range_constexpr(self.d // 32):
                transpose_pairs(qr[None, j, r], tid)
            for j in cutlass.range_constexpr(self.d // 4):
                rq[(j % 2, r, j // 2 % 2), 0, j // 4] = qr[j % 8, j // 8, r]

        tm = mma.get_slice(tid)
        ck = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
            ),
            mma,
        ).get_slice(tid)
        cv = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
            ),
            mma,
        ).get_slice(tid)
        sw = cute.make_swizzle(3, 4, 3)
        acc = cute.make_rmem_tensor(((2, 2), 1, self.d // 8), Float32)
        acc.fill(0.0)
        o = cute.make_tensor(
            acc.iterator, cute.make_layout(((2, self.d // 8), 2), stride=((1, 4), 2))
        )
        mx = cute.make_rmem_tensor(2, Float32)
        den = cute.make_rmem_tensor(2, Float32)
        mx.fill(-Float32.inf)
        den.fill(0.0)
        ceiling = cute.make_rmem_tensor(2, Float32)
        ceiling.fill(-Float32.inf)
        credit = cute.make_rmem_tensor(2, Float32)
        credit.fill(0.0)
        # Account for residual error in scaled numerator units.
        allowance = (
            Float32(0.0009 * self.v_scale)
            if is_tail
            else Float32(0.0012 * self.v_scale)
        )

        # Q and the first K page do not depend on the packing kernel.
        # The first read of the packed workspace follows this wait.
        magnitudes = cute.make_rmem_tensor((4,), Int32)
        magnitudes.fill(0)
        # Early history contributes to the same running state as the
        # context. Distribute the replicated mass across four lanes
        # and compensate for the V downscale used in the context loop.
        after_early = history if team == 1 else split
        self.add_ancestry(
            current_key,
            current_value,
            row_indices,
            history,
            q,
            k,
            v,
            beams,
            parents,
            qr,
            mx,
            den,
            o,
            magnitudes,
            batch,
            kvh,
            row0,
            tid,
            split,
            after_early,
            ns,
        )
        for r in range_constexpr(2):
            ceiling[r] = mx[r] - 16.0 / self.scale2
            credit[r] = den[r] * (allowance / self.v_scale)
            den[r] *= 0.25 / self.v_scale
        upper_bits = Int32(0)
        if const_expr(not self.local_v):
            cute.arch.griddepcontrol_wait()
        for pos in cutlass.range(stop - start):
            index = start + pos
            if const_expr(self.local_v):
                # Two warps cover two pages. Each lane reads groups of
                # four values 8 time steps apart across one D vector.
                raw = cute.make_rmem_tensor((8, 4, self.d // 64), BFloat16)
                raw.fill(0.0)
                col = tid % (self.d // 8)
                y = (tid % 64) // (self.d // 8)
                for j in cutlass.range_constexpr(4):
                    pg = page if tid // 32 % 2 == j // 2 else other
                    for p in cutlass.range_constexpr(self.d // 64):
                        row = y + p * (512 // self.d)
                        local = tid // 64 * 32 + j * 8 + row
                        # Masked positions have exactly zero probability. Direct
                        # their speculative loads to an occupied token, never to NaN padding.
                        slot = (
                            pg * 16 + row + (j % 2) * 8
                            if index * 64 + local < c
                            else fallback_slot
                        )
                        off = (Int64(slot) * v.shape[1] + kvh) * self.d + col * 8
                        src = v.iterator + cute.assume(off, divby=8)
                        if const_expr(
                            (p == 0 and j + 4 >= self.stage)
                            or (p == 1 and j >= self.stage)
                        ):
                            cute.autovec_copy(vec(src, 8), raw[None, j, p])
            cute.arch.cp_async_wait_group(0)
            if const_expr(not self.local_v):
                # Release generic reads of the preceding tile before the
                # issuing warp starts the next copy through the async proxy.
                cute.arch.fence_proxy("async.shared", space="cta")
            if const_expr(teams == 2):
                team_barrier(team + 1)
            else:
                cute.arch.sync_threads()
            if const_expr(not self.local_v):
                # Copy a complete SW128 payload and its contiguous limits.
                if tid < 32:
                    span = self.tile_size + 128
                    start_word = 0
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(token, 2 * span)
                        bulk_g2s(
                            buf + self.tile_size + start_word,
                            packed[batch, kvh, index, None].iterator + start_word,
                            2 * span,
                            token,
                        )
            page = Int32(0)
            other = Int32(0)
            if index + 1 < stop:
                if const_expr(pages.shape[1] <= 1028):
                    page = page_buffer[
                        page_start + (pos + 1) * (self.n // 16) + tid // 32
                    ]
                    if const_expr(self.local_v):
                        other = page_buffer[
                            page_start + (pos + 1) * 4 + ((tid // 32) ^ 1)
                        ]
                else:
                    page = self.load_page(pages, batch, index + 1, c)
                    if const_expr(self.local_v):
                        pid = (index + 1) * 4 + ((tid // 32) ^ 1)
                        if pid * 16 < c:
                            other = Int32(pages[batch, pid])
            ptr = buf
            sk = cute.make_tensor(cute.recast_ptr(ptr, sw, BFloat16), layout)
            svt = cute.make_tensor(
                cute.recast_ptr(ptr + self.n * self.d, sw, BFloat16),
                cute.select(layout, mode=[1, 0]),
            )
            rk = tm.make_fragment_B(tm.partition_B(sk))
            rv = tm.make_fragment_B(tm.partition_B(svt))
            src_k, dst_k = ck.partition_S(sk), ck.retile(rk)
            src_v, dst_v = cv.partition_S(svt), cv.retile(rv)
            score = cute.make_rmem_tensor(((2, 2), 1, self.n // 8), Float32)
            score.fill(0.0)
            sm = cute.make_tensor(
                score.iterator,
                cute.make_layout(((2, self.n // 8), 2), stride=((1, 4), 2)),
            )

            for j in cutlass.range_constexpr(self.d // 16):
                cute.copy(ck, src_k[None, None, j], dst_k[None, None, 0])
                cute.gemm(mma, score, rq[None, None, j], rk[None, None, 0], score)

            if index * self.n + self.n > c:
                for j in cutlass.range_constexpr(self.n // 4):
                    if index * self.n + (j // 2) * 8 + lane * 2 + j % 2 >= c:
                        sm[j, 0] = -Float32.inf
                        sm[j, 1] = -Float32.inf

            if const_expr(self.local_v):
                for jj in cutlass.range_constexpr(self.stage):
                    staged = (
                        buf
                        + self.tile_size * 2
                        + 512
                        + cute.assume((tid + jj * self.threads) * 8, divby=8)
                    )
                    cute.autovec_copy(vec(staged, 8), raw[None, jj % 4, 1 - jj // 4])
                raw_pairs = cute.recast_tensor(raw, Int32)
                peak_ptr = vec(
                    cute.recast_ptr(buf + self.tile_size * 2, dtype=Float16), 128
                )
                val_base = cute.recast_ptr(buf + self.tile_size, dtype=Int32)
                for p in cutlass.range_constexpr(self.d // 64):
                    row = y + p * (512 // self.d)
                    maxima = cute.make_rmem_tensor(4, Int32)
                    for j in cutlass.range_constexpr(4):
                        qv = cute.make_rmem_tensor(4, Int32)
                        for z in cutlass.range_constexpr(4):
                            qv[z] = scaled_halfpair(raw_pairs[z, j, p])
                        local = tid // 64 * 32 + j * 8 + row
                        dst = (col // 8 * self.n + local) * 32 + (
                            (col % 8) ^ (row % 8)
                        ) * 4
                        cute.autovec_copy(
                            qv, vec(val_base + cute.assume(dst, divby=4), 4)
                        )
                        maxima[j] = f16pair_peak(
                            f16pair_peak(qv[0], qv[1]), f16pair_peak(qv[2], qv[3])
                        )
                    # One magnitude chain: the sign of the result is unused.
                    merged = f16pair_peak(
                        f16pair_peak(maxima[0], maxima[1]),
                        f16pair_peak(maxima[2], maxima[3]),
                    )
                    upper_bits = f16pair_peak(upper_bits, merged)
                    vpeak = max((merged >> 16) & 32767, merged & 32767)
                    if const_expr(self.d == 128):
                        vpeak = max(vpeak, cute.arch.shuffle_sync_bfly(vpeak, offset=1))
                    if col % (self.d // 64) == 0:
                        g = col // (self.d // 64)
                        ix = (tid // 64) * 64 + row * 8 + g
                        peak_ptr[ix] = cutlass.Int16(vpeak).bitcast(Float16)
            # All score maxima stay in dot product units. The denominator
            # is distributed across four lanes until the end of the loop.
            for r in cutlass.range_constexpr(2):
                mm = cute.make_rmem_tensor(4, Float32)
                for j in cutlass.range_constexpr(4):
                    mm[j] = sm[j, r]
                for j in cutlass.range_constexpr(4, self.n // 4):
                    mm[j % 4] = cute.arch.fmax(mm[j % 4], sm[j, r])
                lm = cute.arch.fmax(
                    cute.arch.fmax(mm[0], mm[1]), cute.arch.fmax(mm[2], mm[3])
                )
                lm = cute.arch.fmax(lm, cute.arch.shuffle_sync_bfly(lm, offset=1))
                lm = cute.arch.fmax(lm, cute.arch.shuffle_sync_bfly(lm, offset=2))
                lm = cute.arch.fmax(lm, ceiling[r])
                ceiling[r] = cute.arch.fmax(ceiling[r], lm - (16.0 / self.scale2))
                factor = cute.math.exp2((mx[r] - lm) * self.scale2, fastmath=True)
                total = cute.make_rmem_tensor(4, Float32)
                total.fill(0.0)
                bias = lm * self.scale2 - self.exp_shift
                for j in cutlass.range_constexpr(self.n // 4):
                    wt = cute.math.exp2(sm[j, r] * self.scale2 - bias, fastmath=True)
                    sm[j, r] = wt
                    total[j % 4] += wt
                local_sum = (total[0] + total[1]) + (total[2] + total[3])
                den[r] = den[r] * factor + local_sum
                mass = local_sum + cute.arch.shuffle_sync_bfly(local_sum, offset=1)
                mass += cute.arch.shuffle_sync_bfly(mass, offset=2)
                credit[r] = credit[r] * factor + mass * allowance
                mx[r] = lm
                for j in cutlass.range_constexpr(self.d // 4):
                    o[j, r] *= factor

            # Eagerly issue the next K tile once every warp has finished
            # its QK reads. Commit in each dynamic path after the vote.
            team_barrier(team + 1)
            if index + 1 < stop:
                self.issue(k, kvh, page, c - (index + 1) * self.n, buf)
                if const_expr(self.stage > 0):
                    self.issue_v(v, kvh, page, other, c - (index + 1) * self.n, buf)
            hi = cute.make_rmem_tensor(score.shape, Float16)
            lo = cute.make_rmem_tensor(score.shape, Float16)
            hp = vec(cute.recast_ptr(hi.iterator, dtype=Int32), self.n // 4)
            lp = vec(cute.recast_ptr(lo.iterator, dtype=Int32), self.n // 4)
            sp = vec(score.iterator, self.n // 2)
            for j in cutlass.range_constexpr(self.n // 4):
                a, b = round_pair(sp[j * 2], sp[j * 2 + 1])
                hp[j] = a
                lp[j] = b
            p_layout = cute.make_layout(((2, 2, 2), 1, self.n // 16))
            pa = cute.make_tensor(hi.iterator, p_layout)
            pb = cute.make_tensor(lo.iterator, p_layout)
            rv16 = cute.make_tensor(
                cute.recast_ptr(rv.iterator, dtype=Float16), rv.layout
            )
            # Aggregate four residual magnitudes separated by 8
            # tokens per term, then bound all 8 output groups in
            # one m16n8k16 contraction.
            bound = cute.make_rmem_tensor(((2, 2), 1, 1), Float32)
            bound.fill(0.0)
            bits = cute.make_tensor(
                cute.recast_ptr(lo.iterator, dtype=Int32), cute.make_layout(self.n // 4)
            )
            if const_expr(not self.local_v):
                cute.arch.mbarrier_wait(token, pos % 2)
            limits = cute.recast_ptr(buf + self.tile_size * 2, dtype=Float16)
            mag = cute.make_rmem_tensor(4, Int32)
            for j in cutlass.range_constexpr(4):
                u = j // 2 * 8 + j % 2
                mag[j] = sum4_absolute_pairs(
                    bits[u], bits[u + 2], bits[u + 4], bits[u + 6]
                )
            am = cute.make_tensor(
                cute.recast_ptr(mag.iterator, dtype=Float16),
                cute.make_layout(((2, 2, 2), 1, 1)),
            )
            bm = cute.make_rmem_tensor(((2, 2), 1, 1), Float16)
            srcp = limits + cute.assume((tid % 16) * 8, divby=8)
            x, y = load_scale_matrix(srcp)
            raw_bounds = vec(cute.recast_ptr(bm.iterator, dtype=Int32), 2)
            raw_bounds[0] = x
            raw_bounds[1] = y
            cute.gemm(mma16, bound, am[None, None, 0], bm[None, None, 0], bound)
            bb = cute.make_tensor(
                cute.recast_ptr(bm.iterator, dtype=Int32), cute.make_layout(2)
            )
            vmax2 = packed_max(bb[0], bb[1])
            vmax_bits = cute.arch.warp_redux_sync(
                max(vmax2 >> 16, vmax2 & 65535), "max"
            )
            vmax = Float32(cutlass.Int16(vmax_bits).bitcast(Float16))
            force_half = vmax > self.extra_precision * self.v_scale
            hard = force_half
            extra = cute.make_rmem_tensor(2, Float32)
            cost = cute.make_rmem_tensor(2, Float32)
            need = force_half
            for r in cutlass.range_constexpr(2):
                cost[r] = (
                    cute.arch.fmax(bound[(0, r), 0, 0], bound[(1, r), 0, 0])
                    * (257.0 / 256.0)
                    + 1.0 / 4096.0
                )
                need = need | (cost[r] > credit[r])
                # The E4M3 correction is used only if its estimated
                # rounding cost fits into the remaining credit. Reserve
                # 1e-5 of the row mass for the underflow term of V8.
                # E4M3 normal relative errors are bounded by [-1/17,
                # 7/121] on binary16 and [-1/17,1/19] on scaled BF16.
                # Evaluate both signs of the product error. The largest
                # absolute product deviation is 33/289, under 0.115.
                # Add a separate subnormal and FP16 rounding margin.
                extra[r] = cost[r] * 0.116 + (vmax * 0.0662 + 0.0001)
                hard = hard | (extra[r] > credit[r])
            refine = Int32(cute.arch.vote_any_sync(need))
            use_half = cute.arch.vote_any_sync(hard)
            for r in cutlass.range_constexpr(2):
                debit = Float32(0.0) if use_half else extra[r]
                credit[r] -= cost[r] if refine == 0 else debit
            if refine != 0:
                if use_half:
                    for j in cutlass.range_constexpr(self.n // 4):
                        # Toggle both binary16 sign bits (0x80008000).
                        bits[j] = bits[j] ^ Int32(-2147450880)
                    cute.arch.cp_async_commit_group()
                    for j in cutlass.range_constexpr(self.n // 16):
                        cute.copy(cv, src_v[None, None, j], dst_v[None, None, 0])
                        cute.gemm(
                            mma16, acc, pa[None, None, j], rv16[None, None, 0], acc
                        )
                        cute.gemm(
                            mma16, acc, pb[None, None, j], rv16[None, None, 0], acc
                        )
                else:
                    cute.arch.cp_async_commit_group()
                    # Build the low product from the same live V registers.
                    # Pack neighboring token pairs 0,1 and 8,9 together.
                    hv = cute.recast_tensor(rv16, Int32)
                    v8 = cute.make_rmem_tensor(((4, 2), self.d // 8, 1), Float8E4M3FN)
                    lv = cute.recast_tensor(v8, Int32)
                    p8 = cute.make_rmem_tensor(((4, 2, 2), 1, 1), Float8E4M3FN)
                    p8w = cute.make_tensor(
                        cute.recast_ptr(p8.iterator, dtype=Int32), cute.make_layout(4)
                    )
                    for j in cutlass.range_constexpr(self.n // 32):
                        for halfk in cutlass.range_constexpr(2):
                            jj = 2 * j + halfk
                            for r in cutlass.range_constexpr(2):
                                # Round-to-nearest is sign-symmetric. Negate
                                # four E4M3 components at once (0x80808080).
                                p8w[2 * halfk + r] = half4_to_e4(
                                    bits[4 * jj + r], bits[4 * jj + 2 + r]
                                ) ^ Int32(-2139062144)
                            cute.copy(cv, src_v[None, None, jj], dst_v[None, None, 0])
                            cute.gemm(
                                mma16, acc, pa[None, None, jj], rv16[None, None, 0], acc
                            )
                            for qj in cutlass.range_constexpr(self.d // 8):
                                lv[halfk, qj, 0] = half4_to_e4(
                                    hv[0, qj, 0], hv[1, qj, 0]
                                )
                        cute.gemm(mma8, acc, p8[None, None, 0], v8[None, None, 0], acc)
            else:
                cute.arch.cp_async_commit_group()
                for j in cutlass.range_constexpr(self.n // 16):
                    cute.copy(cv, src_v[None, None, j], dst_v[None, None, 0])
                    cute.gemm(mma16, acc, pa[None, None, j], rv16[None, None, 0], acc)
        cute.arch.cp_async_wait_group(0)
        # Allow the split merge to begin dispatch only after the
        # context work, while the last private rows are finalized.
        if const_expr(self.tail > 0):
            cute.arch.griddepcontrol_launch_dependents()

        for r in cutlass.range_constexpr(2):
            t = den[r]
            t += cute.arch.shuffle_sync_bfly(t, offset=1)
            t += cute.arch.shuffle_sync_bfly(t, offset=2)
            den[r] = t * self.v_scale

        # Jointly normalize each active beam's ancestor tokens. Every step
        # belongs to exactly one split, including for short or empty splits.
        self.add_ancestry(
            current_key,
            current_value,
            row_indices,
            history,
            q,
            k,
            v,
            beams,
            parents,
            qr,
            mx,
            den,
            o,
            magnitudes,
            batch,
            kvh,
            row0,
            tid,
            after_early,
            history,
            ns,
        )

        positive = bfmax2(magnitudes[0], magnitudes[1]) & 2147450879
        negative = bfmin2(magnitudes[2], magnitudes[3]) & 2147450879
        hi_word = max(positive >> 16, positive & 65535)
        lo_word = max(negative >> 16, negative & 65535)
        if const_expr(self.local_v):
            # Unsigned context peak bounds both signs of every value.
            u16 = max((upper_bits >> 16) & 32767, upper_bits & 32767)
            l16 = u16
            ctxpos = Float32(cutlass.Int16(u16).bitcast(Float16)) * (1.0 / self.v_scale)
            ctxneg = Float32(cutlass.Int16(l16).bitcast(Float16)) * (1.0 / self.v_scale)
            hi_word = max(hi_word, ctxpos.bitcast(Int32) >> 16)
            lo_word = max(lo_word, ctxneg.bitcast(Int32) >> 16)
        hist_p = cute.arch.warp_redux_sync(hi_word, "max")
        hist_n = cute.arch.warp_redux_sync(lo_word, "max")
        # Recover the largest pre-scale dot in this split. The moving
        # origin cannot retreat farther than 16 binary exponents below
        # the largest context score. Include the ancestral scores too.
        peak_dot = Float32(0.0)
        for i in range_constexpr(2):
            p = cute.arch.fmax(mx[i], ceiling[i] + (16.0 / self.scale2))
            p = Float32(0.0) if p == -Float32.inf else abs(p)
            peak_dot = cute.arch.fmax(peak_dot, p)
        logits = cute.arch.warp_redux_sync(peak_dot.bitcast(Int32), "max")
        if tid % 32 == 0:
            peaks = cute.make_rmem_tensor((2,), Int32)
            peaks[0] = hist_p | (hist_n << 16)
            peaks[1] = logits
            cute.autovec_copy(peaks, flags[batch, owner, split, tid // 32, None])

        for r in cutlass.range_constexpr(2):
            row = row0 if const_expr(paired) else row0 + r * 8
            qh = h + r if const_expr(paired) else h
            local = (tid // 4) * 2 + r if const_expr(paired) else row % self.m
            if not is_tail:
                inv = cute.arch.rcp_approx(den[r]) if den[r] > 0.0 else Float32(0.0)
                for j in cutlass.range_constexpr(self.d // 32):
                    result = cute.make_rmem_tensor(8, Float32)
                    for z in cutlass.range_constexpr(8):
                        result[z] = o[8 * j + z, r] * inv
                    tmp_out = cute.make_rmem_tensor(8, BFloat16)
                    tmp_out.store(result.load().to(BFloat16))
                    transpose_pairs(tmp_out, tid)
                    if const_expr(q.shape[1] % self.m == 0) or row < q.shape[1]:
                        out_batch, out_beam = self.qo_row(
                            qo_row_indices, batch, row, out.shape[1]
                        )
                        output_store_ptr = out[out_batch, out_beam, qh, None].iterator
                        cute.autovec_copy(
                            tmp_out,
                            vec(
                                output_store_ptr
                                + cute.assume(lane * 8 + j * 32, divby=8),
                                8,
                            ),
                        )
            else:
                wide = cutlass.Boolean(True)
                fine = cutlass.Boolean(False)
                if const_expr(self.d == 128):
                    # Bound the absolute quantization error of this split
                    # after normalization by 1/2048, reserving small margin
                    # at each endpoint. Out-of-range rows stay FP32.
                    maxima = cute.make_rmem_tensor((4,), Float32)
                    maxima.fill(0.0)
                    for elem in range_constexpr(self.d // 4):
                        maxima[elem % 4] = cute.arch.fmax(
                            maxima[elem % 4], abs(o[elem, r])
                        )
                    limit = cute.arch.fmax(
                        cute.arch.fmax(maxima[0], maxima[1]),
                        cute.arch.fmax(maxima[2], maxima[3]),
                    )
                    limit = cute.arch.fmax(
                        limit, cute.arch.shuffle_sync_bfly(limit, offset=1)
                    )
                    limit = cute.arch.fmax(
                        limit, cute.arch.shuffle_sync_bfly(limit, offset=2)
                    )
                    # Positive metadata below one denotes a mass scaled by
                    # 2^-64. This is an exact power-of-two shift for [1,2^60).
                    usable = (den[r] >= 1.0) & (den[r] < 1152921504606846976.0)
                    wide = (limit > den[r] * 31.98) | ((den[r] != 0.0) & (not usable))
                    fine = (limit <= den[r] * 1.99875) & usable
                if const_expr(q.shape[1] % self.m == 0) or row < q.shape[1]:
                    partial_store_ptr = partial[
                        batch, group, split, local, None
                    ].iterator
                    if lane == 0:
                        pair = cute.make_rmem_tensor(2, Float32)
                        pair[0] = mx[r]
                        # A negative mass identifies an unnormalized FP32
                        # payload. A zero mass represents an empty split.
                        tagged_mass = den[r] * (2.0**-64) if fine else den[r]
                        pair[1] = -den[r] if wide else tagged_mass
                        cute.autovec_copy(pair, stats[batch, group, local, split, None])
                    if not wide:
                        inv = (
                            cute.arch.rcp_approx(den[r])
                            if den[r] > 0.0
                            else Float32(0.0)
                        )
                        if fine:
                            inv *= 16.0
                        for j in range_constexpr(self.d // 32):
                            compressed = cute.make_rmem_tensor((4,), Int32)
                            for z in range_constexpr(4):
                                compressed[z] = normalized_codes(
                                    o[8 * j + 2 * z, r], o[8 * j + 2 * z + 1, r], inv
                                )
                            ptr = cute.recast_ptr(
                                partial_store_ptr, dtype=Int32
                            ) + cute.assume(lane * 4 + j * 16, divby=4)
                            cute.autovec_copy(compressed, vec(ptr, 4))
                    else:
                        if const_expr(self.d == 128):
                            # Keep the per-lane MMA order. Merge transposes only
                            # once, after the final conversion to BF16.
                            for j in cutlass.range_constexpr(self.d // 32):
                                temp = cute.make_rmem_tensor(8, Float32)
                                for i in cutlass.range_constexpr(8):
                                    temp[i] = o[8 * j + i, r]
                                dest = partial_store_ptr + cute.assume(
                                    lane * 8 + j * 32, divby=8
                                )
                                store_partial8(dest, temp)
                        else:
                            for j in cutlass.range_constexpr(self.d // 8):
                                tmp_part = cute.make_rmem_tensor(2, Float32)
                                tmp_part[0] = o[2 * j, r]
                                tmp_part[1] = o[2 * j + 1, r]
                                cute.autovec_copy(
                                    tmp_part,
                                    vec(
                                        partial_store_ptr
                                        + cute.assume(lane * 2 + j * 8, divby=2),
                                        2,
                                    ),
                                )

    @cute.kernel
    def merge(
        self,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
        partial: cute.Tensor,
        stats: cute.Tensor,
        out: cute.Tensor,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        ctx: cute.Tensor,
        hist: cute.Tensor,
        anc: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        flags: cute.Tensor,
        ranges: cute.Tensor,
        rscratch: cute.Tensor,
    ):
        # The repair grid may read the completed attention flags while
        # this kernel merges. Wait before passing that dependency on.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tile, group, batch = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 16
        local = tile * 8 + tid // 16
        rows = cute.ceil_div(out.shape[1], self.m)
        owner = group + self.bulk
        if const_expr(self.group % 2 == 0 and out.shape[1] % self.m == 0):
            h = (owner // (2 * rows)) * 2 + (local % 2)
            row = (owner % (2 * rows)) * (self.m // 2) + local // 2
        elif const_expr(rows & (rows - 1) == 0):
            h = owner >> (rows.bit_length() - 1)
            row = (owner & (rows - 1)) * self.m + local
        else:
            h = owner // rows
            row = owner % rows * self.m + local
        store_row = row < out.shape[1]
        if const_expr(out.shape[1] % self.m != 0):
            if not store_row:
                row = row - local
                local = Int32(0)
        ns = Int32(self.splits)
        if const_expr(self.short > 0):
            if group < self.short:
                ns = Int32(self.splits - 1)
        sm = -Float32.inf
        sd = Float32(0.0)
        if lane < ns:
            pair = cute.make_rmem_tensor(2, Float32)
            cute.autovec_copy(stats[batch, group, local, lane, None], pair)
            sm = pair[0]
            sd = pair[1]
        # Load the repair reports of this tail group and of one bulk group
        # together with the partials. They are evaluated after the merge.
        linear = group * (self.m // 8) + tile
        tw0, tw1, tw2 = self.unit_load(flags, ranges, batch, owner)
        bw0, bw1, bw2 = Int32(0), Int32(0), Int32(0)
        if const_expr(self.bulk > 0):
            bw0, bw1, bw2 = self.unit_load(
                flags, ranges, batch, min(linear, self.bulk - 1)
            )
        # Load the 16-byte normalized representation independently of
        # metadata. FP32 rows also fill this prefix, which is discarded.
        vals = cute.make_rmem_tensor((self.d // 16, self.splits), Float32)
        pbase = partial[batch, group, 0, local, None].iterator
        p = pbase + cute.assume(lane * (self.d // 16), divby=self.d // 16)
        if const_expr(self.d == 128):
            codes = cute.make_rmem_tensor((4, self.splits), Int32)
            compact = cute.recast_ptr(pbase, dtype=Int32) + cute.assume(
                lane * 4, divby=4
            )
            for z in range_constexpr(self.splits):
                idx = min(Int32(z), ns - 1)
                load_codes(compact + idx * (self.m * self.d), codes[None, z])
            # Decode the compact prefix in parallel with the metadata.
            # For FP32 rows the first half is initialized but superseded
            # below by a wider load for that group of lanes.
            for z in range_constexpr(self.splits):
                for i in range_constexpr(4):
                    a, b = normalized_values(codes[i, z])
                    vals[2 * i, z] = a
                    vals[2 * i + 1, z] = b
            expanded = cute.arch.vote_ballot_sync(sd < 0.0)
            row_mask = expanded >> ((tid % 32 // 16) * 16)
            if expanded != 0:
                for z in range_constexpr(self.splits):
                    if ((row_mask >> z) & 1) != 0:
                        read_partial(
                            p + z * self.m * self.d, vals[None, z], self.d // 16
                        )
        else:
            for s in cutlass.range_constexpr(self.splits):
                if const_expr(s + 1 == self.splits and self.short > 0):
                    vals[None, s].fill(0.0)
                    if s < ns:
                        read_partial(
                            p + s * self.m * self.d, vals[None, s], self.d // 16
                        )
                else:
                    read_partial(p + s * self.m * self.d, vals[None, s], self.d // 16)
        lm = sm
        for j in cutlass.range_constexpr(self.split_bits):
            lm = cute.arch.fmax(lm, cute.arch.shuffle_sync_bfly(lm, offset=1 << j))
        lm = Float32(0.0) if lm == -Float32.inf else lm
        w = cute.math.exp2((sm - lm) * self.scale2, fastmath=True)
        mass = abs(sd)
        fine = (sd > 0.0) & (sd < 1.0)
        if fine:
            mass = sd * (2.0**64)
        total = w * mass
        if const_expr(self.d == 128):
            if sd >= 0.0:
                w = total * 0.0625 if fine else total
        for j in cutlass.range_constexpr(self.split_bits):
            total += cute.arch.shuffle_sync_bfly(total, offset=1 << j)
        total = cute.arch.shuffle_sync(total, offset=0, mask_and_clamp=0x101F)
        inv = cute.arch.rcp_approx(total) if total > 0.0 else Float32(0.0)
        acc = cute.make_rmem_tensor(self.d // 16, Float32)
        acc.fill(0.0)
        for s in cutlass.range_constexpr(self.splits):
            wt = cute.arch.shuffle_sync(w, offset=s, mask_and_clamp=0x101F)
            for j in cutlass.range_constexpr(self.d // 16):
                acc[j] += wt * vals[j, s]
        physical_batch, physical_beam = self.qo_row(
            qo_row_indices, batch, row, out.shape[1]
        )
        dst = out[physical_batch, physical_beam, h, None].iterator + cute.assume(
            lane * (self.d // 16), divby=self.d // 16
        )
        result = cute.make_rmem_tensor(self.d // 16, BFloat16)
        result.store((acc.load() * inv).to(BFloat16))
        if const_expr(self.d == 128):
            transpose_pairs(result, lane)
        flagged = self.unit_eval(tw0, tw1, tw2)
        if store_row & (flagged == 0):
            cute.autovec_copy(result, vec(dst, self.d // 16))
        # Cold path. A flagged tail group is not stored above; its rows are
        # replaced by the ordered FP32 result. Bulk rows were final before
        # this grid started. Each group has exactly one repair owner.
        stride = self.tail * (self.m // 8)
        extra = Int32(0)
        bulk_flag = Int32(0)
        if const_expr(self.bulk > 0):
            if linear < self.bulk:
                extra = (self.bulk - linear + stride - 1) // stride
                bulk_flag = self.unit_eval(bw0, bw1, bw2)
        for k in cutlass.range(extra + 1, unroll=1):
            want = Int32(0)
            unit = owner
            sub = tile
            if k == 0:
                if tile < self.subtiles:
                    want = flagged
            else:
                unit = linear + (k - 1) * stride
                sub = Int32(0)
                if k == 1:
                    want = bulk_flag
                else:
                    u0, u1, u2 = self.unit_load(flags, ranges, batch, unit)
                    want = self.unit_eval(u0, u1, u2)
            if want != 0:
                self.repair_unit(
                    current_key,
                    current_value,
                    row_indices,
                    qo_row_indices,
                    Q,
                    K,
                    V,
                    ctx,
                    hist,
                    anc,
                    context_lens,
                    history_lens,
                    out,
                    rscratch,
                    batch,
                    unit,
                    sub,
                )

    @cute.jit
    def unit_load(
        self, flags: cute.Tensor, ranges: cute.Tensor, b: Int32, group: Int32
    ):
        # Raw words of one repair report, read redundantly by every warp.
        tid, _, _ = cute.arch.thread_idx()
        wl = tid % 32
        head = group // self.tiles_x
        wc = Int32(0)
        if const_expr(not self.local_v):
            if wl < self.pack_y:
                wc = ranges[b, (head * self.pair) // self.g, wl]
        active = Int32(1)
        if group >= self.bulk:
            active = (
                Int32(self.splits - 1)
                if group < self.bulk + self.fewer
                else Int32(self.splits)
            )
        peaks = cute.make_rmem_tensor((2,), Int32)
        peaks.fill(0)
        if wl < active * 4:
            cute.autovec_copy(flags[b, group, wl // 4, wl % 4, None], peaks)
        return wc, peaks[0], peaks[1]

    @cute.jit
    def unit_eval(self, wc: Int32, p0: Int32, p1: Int32):
        # Conservative unsigned form of the precise test. With M >= U, L the
        # cancellation term 2LU/(U+L)*raw is at most M*raw.
        peak = cute.arch.fmax(
            ((p0 & 65535) << 16).bitcast(Float32), ((p0 >> 16) << 16).bitcast(Float32)
        )
        if const_expr(not self.local_v):
            cpos = Float32(cutlass.Int16(wc & 65535).bitcast(Float16))
            cneg = Float32(cutlass.Int16(wc >> 16).bitcast(Float16))
            peak = cute.arch.fmax(
                peak, cute.arch.fmax(cpos, cneg) * (1.0 / self.v_scale)
            )
        upper = cute.arch.warp_redux_sync(peak.bitcast(Int32), "max").bitcast(Float32)
        raw = cute.arch.warp_redux_sync(p1, "max").bitcast(Float32)
        hot = (
            (upper > self.limit)
            | (upper * raw > self.product_limit / self.dot_scale)
            | (raw > 2048.0 / self.dot_scale)
        )
        return Int32(cute.arch.vote_any_sync(hot))

    @cute.jit
    def ordered_tile(
        self,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        ctx: cute.Tensor,
        hist: cute.Tensor,
        anc: cute.Tensor,
        O: cute.Tensor,
        sq: cute.Tensor,
        st: cute.Tensor,
        si: cute.Tensor,
        hs: cute.Tensor,
        b: Int32,
        head: Int32,
        first: Int32,
        length: Int32,
        steps: Int32,
    ):
        # Share context loads among several query rows. The softmax remains
        # one warp per row. Store normalized FP32 weights in the score tile.
        tid, _, _ = cute.arch.thread_idx()
        lane, wid = tid % 32, tid // 32
        kh = (head * self.pair) // self.g
        width = self.d // 32
        d0 = lane * width
        slot = Int32(0)
        if tid < length:
            slot = Int32(ctx[b, tid // 16]) * 16 + (tid & 15)
        # Initialize even the unused tail of the slot vector. Unrolled
        # PV loads may fetch a whole four-word vector for the final token.
        si[tid, 0] = slot
        for qb in cutlass.range(
            first, min(first + self.repair_span, (Q.shape[1] * self.pair)), self.nr
        ):
            for r in range_constexpr(self.nr // self.warps):
                qr = wid + r * self.warps
                beam = min(qb + qr, (Q.shape[1] * self.pair) - 1)
                physical_batch, physical_beam = self.qo_row(
                    qo_row_indices, b, beam // self.pair, Q.shape[1]
                )
                qptr = Q.iterator + cute.assume(
                    Q.layout(
                        (
                            physical_batch,
                            physical_beam,
                            head * self.pair + beam % self.pair,
                            d0,
                        )
                    ),
                    divby=width,
                )
                qv = cute.make_rmem_tensor((width,), BFloat16)
                cute.autovec_copy(cute.make_tensor(qptr, (width,)), qv)
                for j in range_constexpr(width):
                    sq[d0 + j, qr] = Float32(qv[j])
            cute.arch.sync_threads()
            if tid < length:
                pos = tid
                dots = cute.make_rmem_tensor((self.nr,), Float32)
                dots.fill(0.0)
                for k0 in cutlass.range(0, self.d, 8, unroll=4):
                    kv = cute.make_rmem_tensor((8,), BFloat16)
                    kp = K.iterator + cute.assume(
                        K.layout((Int64(slot), kh, k0)), divby=8
                    )
                    cute.autovec_copy(cute.make_tensor(kp, (8,)), kv)
                    for j in range_constexpr(8):
                        for m4 in range_constexpr(self.nr // 4):
                            vq = cute.make_rmem_tensor((4,), Float32)
                            ptr = sq.iterator + cute.assume(
                                (k0 + j + m4 * self.d) * 4, divby=4
                            )
                            cute.autovec_copy(cute.make_tensor(ptr, (4,)), vq)
                            for r in range_constexpr(4):
                                dots[4 * m4 + r] = rn_fma(
                                    vq[r], kv[j], dots[4 * m4 + r]
                                )
                for m4 in range_constexpr(self.nr // 4):
                    result = cute.make_rmem_tensor((4,), Float32)
                    for r in range_constexpr(4):
                        result[r] = rn_mul(dots[m4 * 4 + r], self.dot_scale)
                    ptr = st.iterator + cute.assume(
                        (pos + m4 * self.cache) * 4, divby=4
                    )
                    cute.autovec_copy(result, cute.make_tensor(ptr, (4,)))
            cute.arch.sync_threads()
            dots = cute.make_rmem_tensor((4, 4), Float32)
            dots.fill(-Float32.inf)
            for t in range_constexpr(4):
                if lane + t * 32 < length:
                    ptr = st.iterator + cute.assume(
                        (lane + t * 32 + wid * self.cache) * 4, divby=4
                    )
                    cute.autovec_copy(vec(ptr, 4), dots[None, t])
            for step in cutlass.range(steps):
                for rr in range_constexpr(4 // self.pair):
                    local = wid * 4 + rr * self.pair
                    beam = min((qb + local) // self.pair, Q.shape[1] - 1)
                    address = self.history_slot(
                        hist, anc, row_indices, b, beam, step, steps, Q.shape[1]
                    )
                    key = cute.make_rmem_tensor((width,), BFloat16)
                    loc = self.history_ptr(K, current_key, address, kh) + cute.assume(
                        d0, divby=width
                    )
                    cute.autovec_copy(vec(loc, width), key)
                    for part in range_constexpr(self.pair):
                        m = rr * self.pair + part
                        dot = Float32(0.0)
                        for j in range_constexpr(width):
                            dot = rn_fma(sq[d0 + j, local + part], key[j], dot)
                        for j in range_constexpr(5):
                            dot += cute.arch.shuffle_sync_bfly(dot, offset=16 >> j)
                        if lane == 0:
                            hs[step, local + part] = address
                        for t in range_constexpr(4):
                            if lane + t * 32 == length + step:
                                dots[m, t] = rn_mul(dot, self.dot_scale)
            for m in range_constexpr(4):
                peak = cute.arch.fmax(
                    cute.arch.fmax(dots[m, 0], dots[m, 1]),
                    cute.arch.fmax(dots[m, 2], dots[m, 3]),
                )
                for j in range_constexpr(5):
                    peak = cute.arch.fmax(
                        peak, cute.arch.shuffle_sync_bfly(peak, offset=16 >> j)
                    )
                mass = Float32(0.0)
                for t in range_constexpr(4):
                    v = cute.exp(dots[m, t] - peak)
                    dots[m, t] = v
                    mass += v
                for j in range_constexpr(5):
                    mass += cute.arch.shuffle_sync_bfly(mass, offset=16 >> j)
                for t in range_constexpr(4):
                    dots[m, t] = rn_div(dots[m, t], mass)
            for t in range_constexpr(4):
                ptr = st.iterator + cute.assume(
                    (lane + 32 * t + wid * self.cache) * 4, divby=4
                )
                cute.autovec_copy(dots[None, t], vec(ptr, 4))
            cute.arch.sync_threads()
            if tid < self.d:
                sums = cute.make_rmem_tensor((self.nr,), Float32)
                ancestral = cute.make_rmem_tensor((self.nr,), Float32)
                sums.fill(0.0)
                ancestral.fill(0.0)
                for pos in cutlass.range(length, unroll=8):
                    value = Float32(V[Int64(si[pos, 0]), kh, tid])
                    for m4 in range_constexpr(self.nr // 4):
                        coeffs = cute.make_rmem_tensor((4,), Float32)
                        ptr = st.iterator + cute.assume(
                            (pos + m4 * self.cache) * 4, divby=4
                        )
                        cute.autovec_copy(cute.make_tensor(ptr, (4,)), coeffs)
                        for r in range_constexpr(4):
                            sums[m4 * 4 + r] = rn_fma(
                                coeffs[r], value, sums[m4 * 4 + r]
                            )
                for step in cutlass.range(steps):
                    for row in range_constexpr(self.nr):
                        ancestral[row] += rn_mul(
                            st[length + step, row],
                            vec(
                                self.history_ptr(V, current_value, hs[step, row], kh),
                                self.d,
                            )[tid],
                        )
                for row in range_constexpr(self.nr):
                    if qb + row < (Q.shape[1] * self.pair):
                        physical_batch, physical_beam = self.qo_row(
                            qo_row_indices, b, (qb + row) // self.pair, O.shape[1]
                        )
                        O[
                            physical_batch,
                            physical_beam,
                            head * self.pair + (qb + row) % self.pair,
                            tid,
                        ] = BFloat16(sums[row] + ancestral[row])
            cute.arch.sync_threads()

    @cute.kernel
    def precise(
        self,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        ctx: cute.Tensor,
        hist: cute.Tensor,
        anc: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        O: cute.Tensor,
        flags: cute.Tensor,
        workspace: cute.Tensor,
        ranges: cute.Tensor,
    ):
        qb, head, b = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        wid = tid // 32
        first_beam = qb * self.repair_span
        sm = SmemAllocator()
        sq = sm.allocate_tensor(
            Float32,
            cute.make_layout((self.d, (4, self.nr // 4)), stride=(4, (1, 4 * self.d))),
            byte_alignment=16,
        )
        scores = sm.allocate_tensor(
            Float32,
            cute.make_layout(
                (self.cache, (4, self.nr // 4)), stride=(4, (1, 4 * self.cache))
            ),
            byte_alignment=16,
        )
        slots = sm.allocate_tensor(
            Int32, cute.make_layout((self.cache, self.nr)), byte_alignment=16
        )
        hs = sm.allocate_tensor(
            Int32, cute.make_layout((32, self.nr)), byte_alignment=16
        )
        # Collect one context range per KV head and independent split
        # maxima for the live history and scores. Each 32-bit range word
        # holds two nonnegative magnitudes in scaled FP16 units.
        ctx_upper = Float32(0.0)
        ctx_lower = Float32(0.0)
        if const_expr(not self.local_v):
            wc = Int32(0)
            if (wid == 0) & (lane < self.pack_y):
                wc = ranges[b, (head * self.pair) // self.g, lane]
            pc = cute.arch.warp_redux_sync(wc & 65535, "max")
            nc = cute.arch.warp_redux_sync(wc >> 16, "max")
            ctx_upper = Float32(cutlass.Int16(pc).bitcast(Float16)) * (
                1.0 / self.v_scale
            )
            ctx_lower = Float32(cutlass.Int16(nc).bitcast(Float16)) * (
                1.0 / self.v_scale
            )
        local = qb // self.subtiles + wid
        group = head * self.tiles_x + local
        active = Int32(1)
        if group >= self.bulk:
            active = (
                Int32(self.splits - 1)
                if group < self.bulk + self.fewer
                else Int32(self.splits)
            )
        peaks = cute.make_rmem_tensor((2,), Int32)
        peaks.fill(0)
        # In the local path each warp observes a disjoint part of V.
        # Read all four reports even when a block repairs fewer rows.
        relevant = cutlass.Boolean(True)
        if const_expr(not self.local_v):
            relevant = (lane % 4) // (4 // self.subtiles) == (qb % self.subtiles)
        if (
            (wid < self.bundle)
            & (local < self.tiles_x)
            & (lane < active * 4)
            & relevant
        ):
            cute.autovec_copy(flags[b, group, lane // 4, lane % 4, None], peaks)
        history_hi = cute.arch.warp_redux_sync(peaks[0] & 65535, "max")
        history_lo = cute.arch.warp_redux_sync(peaks[0] >> 16, "max")
        max_logit = cute.arch.warp_redux_sync(peaks[1], "max")
        upper = cute.arch.fmax(ctx_upper, (history_hi << 16).bitcast(Float32))
        lower = cute.arch.fmax(ctx_lower, (history_lo << 16).bitcast(Float32))
        raw = max_logit.bitcast(Float32)
        # For a value X in [-lower,upper], the secant of |X| gives
        # E|X| <= |E X| + 2*lower*upper/(lower+upper). This bounds the
        # part vulnerable to cancellation, even when the single largest
        # magnitude dominates and the opposite sign is much smaller.
        risk = (2.0 * lower * upper) * raw
        budget = (upper + lower) * (self.product_limit / self.dot_scale)
        hot = (
            (cute.arch.fmax(upper, lower) > self.limit)
            | (risk > budget)
            | (raw > 2048.0 / self.dot_scale)
        )
        # The flags were produced by attend, which completed before
        # merge. Wait for all partial outputs before any FP32 replacements.
        need_repair = any_refinement(hot)
        if const_expr(self.tail > 0):
            cute.arch.griddepcontrol_wait()
        if need_repair:
            # Define the entire inactive area of every shared staging
            # array before vectorized loads and ragged block tails.
            zeros = cute.make_rmem_tensor((4,), Int32)
            zeros.fill(0)
            zscores = cute.make_rmem_tensor((4,), Float32)
            zscores.fill(0.0)
            for j in range_constexpr(self.cache * self.nr // 512):
                offset = cute.assume((tid + 128 * j) * 4, divby=4)
                cute.autovec_copy(zeros, vec(slots.iterator + offset, 4))
                cute.autovec_copy(zscores, vec(scores.iterator + offset, 4))
            cute.autovec_copy(
                zeros, vec(hs.iterator + cute.assume(tid * 4, divby=4), 4)
            )
            cute.arch.sync_threads()
            count_c, count_h = context_lens[b], history_lens[b]
            if ((count_c + count_h) <= self.cache) & (count_h <= 32):
                self.ordered_tile(
                    current_key,
                    current_value,
                    row_indices,
                    qo_row_indices,
                    Q,
                    K,
                    V,
                    ctx,
                    hist,
                    anc,
                    O,
                    sq,
                    scores,
                    slots,
                    hs,
                    b,
                    head,
                    first_beam,
                    count_c,
                    count_h,
                )
            else:
                # The previous kernels have finished reading packed V. Reuse
                # its storage as disjoint FP32 scratch for each active CTA
                # to avoid repeated dot products within this invocation.
                blocks_x = self.tiles_x * self.subtiles
                workers = blocks_x * (Q.shape[2] // self.pair)
                if const_expr(self.local_v):
                    # All partials have been read by merge at this point.
                    capacity = (
                        workspace.shape[1]
                        * workspace.shape[2]
                        * workspace.shape[3]
                        * workspace.shape[4]
                    )
                    mem = workspace[b, 0, 0, 0, None].iterator
                else:
                    capacity = (
                        workspace.shape[1]
                        * workspace.shape[2]
                        * workspace.shape[3]
                        // 2
                    )
                    mem = cute.recast_ptr(
                        workspace[b, 0, 0, None].iterator, dtype=Float32
                    )
                depth = capacity // (workers * self.nr * self.cache) * self.cache
                temp = mem + cute.assume(
                    (head * blocks_x + qb) * (depth * self.nr), divby=4
                )
                self.repair_rows(
                    Q,
                    K,
                    V,
                    ctx,
                    hist,
                    anc,
                    O,
                    sq,
                    scores,
                    slots,
                    temp,
                    depth,
                    b,
                    head,
                    first_beam,
                    count_c,
                    count_h,
                    current_key,
                    current_value,
                    row_indices,
                    qo_row_indices,
                )

    @cute.jit
    def repair_unit(
        self,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        ctx: cute.Tensor,
        hist: cute.Tensor,
        anc: cute.Tensor,
        context_lens: cute.Tensor,
        history_lens: cute.Tensor,
        O: cute.Tensor,
        rscratch: cute.Tensor,
        b: Int32,
        unit: Int32,
        sub: Int32,
    ):
        # Ordered FP32 replacement of one repair span. The staging arrays
        # of the separate precise grid live in disjoint global scratch.
        tid, _, _ = cute.arch.thread_idx()
        head = unit // self.tiles_x
        qb = (unit % self.tiles_x) * self.subtiles + sub
        first_beam = qb * self.repair_span
        rbase = rscratch[b, unit * self.subtiles + sub, None].iterator
        sq = cute.make_tensor(
            rbase,
            cute.make_layout((self.d, (4, self.nr // 4)), stride=(4, (1, 4 * self.d))),
        )
        scores = cute.make_tensor(
            rbase + self.d * self.nr,
            cute.make_layout(
                (self.cache, (4, self.nr // 4)), stride=(4, (1, 4 * self.cache))
            ),
        )
        slots = cute.make_tensor(
            cute.recast_ptr(rbase + (self.d + self.cache) * self.nr, dtype=Int32),
            cute.make_layout((self.cache, self.nr)),
        )
        hs = cute.make_tensor(
            cute.recast_ptr(rbase + (self.d + 2 * self.cache) * self.nr, dtype=Int32),
            cute.make_layout((32, self.nr)),
        )
        temp = rbase + (self.d + 2 * self.cache + 32) * self.nr
        # Define the entire inactive area of every shared staging
        # array before vectorized loads and ragged block tails.
        zeros = cute.make_rmem_tensor((4,), Int32)
        zeros.fill(0)
        zscores = cute.make_rmem_tensor((4,), Float32)
        zscores.fill(0.0)
        for j in range_constexpr(self.cache * self.nr // 512):
            offset = cute.assume((tid + 128 * j) * 4, divby=4)
            cute.autovec_copy(zeros, vec(slots.iterator + offset, 4))
            cute.autovec_copy(zscores, vec(scores.iterator + offset, 4))
        cute.autovec_copy(zeros, vec(hs.iterator + cute.assume(tid * 4, divby=4), 4))
        cute.arch.sync_threads()
        count_c, count_h = context_lens[b], history_lens[b]
        if ((count_c + count_h) <= self.cache) & (count_h <= 32):
            self.ordered_tile(
                current_key,
                current_value,
                row_indices,
                qo_row_indices,
                Q,
                K,
                V,
                ctx,
                hist,
                anc,
                O,
                sq,
                scores,
                slots,
                hs,
                b,
                head,
                first_beam,
                count_c,
                count_h,
            )
        else:
            # Cached context scores live in this worker's own scratch.
            depth = self.rdepth
            self.repair_rows(
                Q,
                K,
                V,
                ctx,
                hist,
                anc,
                O,
                sq,
                scores,
                slots,
                temp,
                depth,
                b,
                head,
                first_beam,
                count_c,
                count_h,
                current_key,
                current_value,
                row_indices,
                qo_row_indices,
            )

    @cute.jit
    def repair_rows(
        self,
        Q: cute.Tensor,
        K: cute.Tensor,
        V: cute.Tensor,
        ctx: cute.Tensor,
        hist: cute.Tensor,
        anc: cute.Tensor,
        O: cute.Tensor,
        sq: cute.Tensor,
        scores: cute.Tensor,
        slots: cute.Tensor,
        temp: cute.Pointer,
        depth: cutlass.Constexpr,
        b: Int32,
        head: Int32,
        first_beam: Int32,
        length: Int32,
        steps: Int32,
        current_key: cute.Tensor,
        current_value: cute.Tensor,
        row_indices: cute.Tensor,
        qo_row_indices: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, wid = tid % 32, tid // 32
        kh = (head * self.pair) // self.g
        total = length + steps
        width = self.d // 32
        d0 = lane * width
        extent = length
        if length > 5 * 32:
            groups = max(3, (length + 32) // 64)
            extent = cute.ceil_div(length, groups * 4) * 4
            if length >= 1024:
                extent = 96 * cute.ceil_div(length, 48 * 96)

        # Reuse each context K and V for several beam rows in this CTA.
        # K dots use ordered FP32 FMAs. Only the prefix reductions for
        # softmax and the private history dots use shuffle trees.
        for qb in cutlass.range(
            first_beam,
            min((Q.shape[1] * self.pair), first_beam + self.repair_span),
            self.nr,
        ):
            for i in range_constexpr(self.nr // self.warps):
                qr = wid + i * self.warps
                query_row = min(qb + qr, (Q.shape[1] * self.pair) - 1)
                qreg = cute.make_rmem_tensor((width,), BFloat16)
                physical_batch, physical_beam = self.qo_row(
                    qo_row_indices, b, query_row // self.pair, Q.shape[1]
                )
                qaddr = Q.iterator + cute.assume(
                    Q.layout(
                        (
                            physical_batch,
                            physical_beam,
                            head * self.pair + query_row % self.pair,
                            d0,
                        )
                    ),
                    divby=width,
                )
                cute.autovec_copy(cute.make_tensor(qaddr, (width,)), qreg)
                for j in range_constexpr(width):
                    sq[d0 + j, qr] = Float32(qreg[j])
            cute.arch.sync_threads()
            mass = cute.make_rmem_tensor((self.nr // self.warps,), Float32)
            peak = cute.make_rmem_tensor((self.nr // self.warps,), Float32)
            sums = cute.make_rmem_tensor((self.nr,), Float32)
            chain = cute.make_rmem_tensor((self.nr,), Float32)
            ancestral = cute.make_rmem_tensor((self.nr,), Float32)
            peak.fill(-Float32.inf)
            mass.fill(0.0)
            sums.fill(0.0)
            chain.fill(0.0)
            ancestral.fill(0.0)
            stop = extent
            for phase in cutlass.range(3, unroll=1):
                for base in cutlass.range(0, total, self.cache, unroll=1):
                    size = min(self.cache, total - base)
                    boundary = max(0, min(size, length - base))
                    if (phase == 0) | (base >= depth):
                        for t in cutlass.range(tid, boundary, 128):
                            pos = base + t
                            token = Int32(ctx[b, pos // 16]) * 16 + pos % 16
                            slots[t, 0] = token
                            dots = cute.make_rmem_tensor((self.nr,), Float32)
                            dots.fill(0.0)
                            for k0 in cutlass.range(0, self.d, 8, unroll=4):
                                kv = cute.make_rmem_tensor((8,), BFloat16)
                                kp = K.iterator + cute.assume(
                                    K.layout((Int64(token), kh, k0)), divby=8
                                )
                                cute.autovec_copy(cute.make_tensor(kp, (8,)), kv)
                                for j in range_constexpr(8):
                                    for m4 in range_constexpr(self.nr // 4):
                                        vq = cute.make_rmem_tensor((4,), Float32)
                                        ptr = sq.iterator + cute.assume(
                                            (k0 + j + m4 * self.d) * 4, divby=4
                                        )
                                        cute.autovec_copy(
                                            cute.make_tensor(ptr, (4,)), vq
                                        )
                                        for r in range_constexpr(4):
                                            dots[4 * m4 + r] = rn_fma(
                                                vq[r], kv[j], dots[4 * m4 + r]
                                            )
                            for m4 in range_constexpr(self.nr // 4):
                                result = cute.make_rmem_tensor((4,), Float32)
                                for r in range_constexpr(4):
                                    result[r] = rn_mul(dots[m4 * 4 + r], self.dot_scale)
                                ptr = scores.iterator + cute.assume(
                                    (t + m4 * self.cache) * 4, divby=4
                                )
                                cute.autovec_copy(result, cute.make_tensor(ptr, (4,)))
                                if base < depth:
                                    dst = temp + cute.assume(
                                        (pos + m4 * depth) * 4, divby=4
                                    )
                                    cute.autovec_copy(result, vec(dst, 4))
                    else:
                        for t in cutlass.range(tid, boundary, 128):
                            pos = base + t
                            slots[t, 0] = Int32(ctx[b, pos // 16]) * 16 + pos % 16
                            for m4 in range_constexpr(self.nr // 4):
                                src = temp + cute.assume(
                                    (pos + m4 * depth) * 4, divby=4
                                )
                                ptr = scores.iterator + cute.assume(
                                    (t + m4 * self.cache) * 4, divby=4
                                )
                                tmp = cute.make_rmem_tensor((4,), Float32)
                                cute.autovec_copy(vec(src, 4), tmp)
                                cute.autovec_copy(tmp, vec(ptr, 4))
                    for t in cutlass.range(boundary, size):
                        step = base + t - length
                        for rr in range_constexpr(self.nr // self.warps):
                            m = wid + rr * self.warps
                            row = min(qb + m, (Q.shape[1] * self.pair) - 1)
                            addr = self.history_slot(
                                hist,
                                anc,
                                row_indices,
                                b,
                                row // self.pair,
                                step,
                                steps,
                                Q.shape[1],
                            )
                            private_k = cute.make_rmem_tensor((width,), BFloat16)
                            hp = self.history_ptr(
                                K, current_key, addr, kh
                            ) + cute.assume(d0, divby=width)
                            cute.autovec_copy(cute.make_tensor(hp, (width,)), private_k)
                            dot = Float32(0.0)
                            for j in range_constexpr(width):
                                dot = rn_fma(sq[d0 + j, m], private_k[j], dot)
                            for j in range_constexpr(5):
                                dot += cute.arch.shuffle_sync_bfly(dot, offset=16 >> j)
                            if lane == 0:
                                scores[t, m] = rn_mul(dot, self.dot_scale)
                                slots[t, m] = addr
                    cute.arch.sync_threads()
                    for t in cutlass.range(lane, size, 32, unroll=1):
                        ptr = scores.iterator + cute.assume(
                            (t + wid * self.cache) * 4, divby=4
                        )
                        quad = cute.make_rmem_tensor((4,), Float32)
                        cute.autovec_copy(vec(ptr, 4), quad)
                        if phase == 0:
                            for rr in range_constexpr(4):
                                peak[rr] = cute.arch.fmax(peak[rr], quad[rr])
                        else:
                            for rr in range_constexpr(4):
                                quad[rr] = cute.exp(quad[rr] - peak[rr])
                            if phase == 1:
                                for rr in range_constexpr(4):
                                    mass[rr] += quad[rr]
                            else:
                                for rr in range_constexpr(4):
                                    quad[rr] = rn_div(quad[rr], mass[rr])
                                cute.autovec_copy(quad, vec(ptr, 4))
                    if phase == 2:
                        cute.arch.sync_threads()
                        if tid < self.d:
                            begin = Int32(0)
                            while begin < boundary:
                                end = min(boundary, stop - base)
                                for j in cutlass.range(begin, end, unroll=8):
                                    value = Float32(V[Int64(slots[j, 0]), kh, tid])
                                    for m4 in range_constexpr(self.nr // 4):
                                        coeffs = cute.make_rmem_tensor((4,), Float32)
                                        ptr = scores.iterator + cute.assume(
                                            (j + m4 * self.cache) * 4, divby=4
                                        )
                                        cute.autovec_copy(
                                            cute.make_tensor(ptr, (4,)), coeffs
                                        )
                                        for r in range_constexpr(4):
                                            chain[m4 * 4 + r] = rn_fma(
                                                coeffs[r], value, chain[m4 * 4 + r]
                                            )
                                if (base + end == stop) | (base + end == length):
                                    for m in range_constexpr(self.nr):
                                        sums[m] += chain[m]
                                        chain[m] = Float32(0.0)
                                    stop += extent
                                begin = end
                            for j in cutlass.range(boundary, size):
                                for m in range_constexpr(self.nr):
                                    ancestral[m] += rn_mul(
                                        scores[j, m],
                                        vec(
                                            self.history_ptr(
                                                V, current_value, slots[j, m], kh
                                            ),
                                            self.d,
                                        )[tid],
                                    )
                    cute.arch.sync_threads()
                if phase == 0:
                    for j in range_constexpr(5):
                        for r in range_constexpr(self.nr // self.warps):
                            peak[r] = cute.arch.fmax(
                                peak[r],
                                cute.arch.shuffle_sync_bfly(peak[r], offset=16 >> j),
                            )
                if phase == 1:
                    for j in range_constexpr(5):
                        for r in range_constexpr(self.nr // self.warps):
                            mass[r] += cute.arch.shuffle_sync_bfly(
                                mass[r], offset=16 >> j
                            )
            if tid < self.d:
                for m in range_constexpr(self.nr):
                    if qb + m < (Q.shape[1] * self.pair):
                        physical_batch, physical_beam = self.qo_row(
                            qo_row_indices, b, (qb + m) // self.pair, O.shape[1]
                        )
                        O[
                            physical_batch,
                            physical_beam,
                            head * self.pair + (qb + m) % self.pair,
                            tid,
                        ] = BFloat16(sums[m] + ancestral[m])
            cute.arch.sync_threads()

    @cute.kernel
    def merge_only(
        self,
        qo_row_indices: cute.Tensor,
        partial: cute.Tensor,
        stats: cute.Tensor,
        out: cute.Tensor,
    ):
        # The repair grid may read the completed attention flags while
        # this kernel merges. Wait before passing that dependency on.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tile, group, batch = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 16
        local = tile * 8 + tid // 16
        rows = cute.ceil_div(out.shape[1], self.m)
        owner = group + self.bulk
        if const_expr(self.group % 2 == 0 and out.shape[1] % self.m == 0):
            h = (owner // (2 * rows)) * 2 + (local % 2)
            row = (owner % (2 * rows)) * (self.m // 2) + local // 2
        elif const_expr(rows & (rows - 1) == 0):
            h = owner >> (rows.bit_length() - 1)
            row = (owner & (rows - 1)) * self.m + local
        else:
            h = owner // rows
            row = owner % rows * self.m + local
        store_row = row < out.shape[1]
        if const_expr(out.shape[1] % self.m != 0):
            if not store_row:
                row = row - local
                local = Int32(0)
        ns = Int32(self.splits)
        if const_expr(self.short > 0):
            if group < self.short:
                ns = Int32(self.splits - 1)
        sm = -Float32.inf
        sd = Float32(0.0)
        if lane < ns:
            pair = cute.make_rmem_tensor(2, Float32)
            cute.autovec_copy(stats[batch, group, local, lane, None], pair)
            sm = pair[0]
            sd = pair[1]
        # Load the 16-byte normalized representation independently of
        # metadata. FP32 rows also fill this prefix, which is discarded.
        vals = cute.make_rmem_tensor((self.d // 16, self.splits), Float32)
        pbase = partial[batch, group, 0, local, None].iterator
        p = pbase + cute.assume(lane * (self.d // 16), divby=self.d // 16)
        if const_expr(self.d == 128):
            codes = cute.make_rmem_tensor((4, self.splits), Int32)
            compact = cute.recast_ptr(pbase, dtype=Int32) + cute.assume(
                lane * 4, divby=4
            )
            for z in range_constexpr(self.splits):
                idx = min(Int32(z), ns - 1)
                load_codes(compact + idx * (self.m * self.d), codes[None, z])
            # Decode the compact prefix in parallel with the metadata.
            # For FP32 rows the first half is initialized but superseded
            # below by a wider load for that group of lanes.
            for z in range_constexpr(self.splits):
                for i in range_constexpr(4):
                    a, b = normalized_values(codes[i, z])
                    vals[2 * i, z] = a
                    vals[2 * i + 1, z] = b
            expanded = cute.arch.vote_ballot_sync(sd < 0.0)
            row_mask = expanded >> ((tid % 32 // 16) * 16)
            if expanded != 0:
                for z in range_constexpr(self.splits):
                    if ((row_mask >> z) & 1) != 0:
                        read_partial(
                            p + z * self.m * self.d, vals[None, z], self.d // 16
                        )
        else:
            for s in cutlass.range_constexpr(self.splits):
                if const_expr(s + 1 == self.splits and self.short > 0):
                    vals[None, s].fill(0.0)
                    if s < ns:
                        read_partial(
                            p + s * self.m * self.d, vals[None, s], self.d // 16
                        )
                else:
                    read_partial(p + s * self.m * self.d, vals[None, s], self.d // 16)
        lm = sm
        for j in cutlass.range_constexpr(self.split_bits):
            lm = cute.arch.fmax(lm, cute.arch.shuffle_sync_bfly(lm, offset=1 << j))
        lm = Float32(0.0) if lm == -Float32.inf else lm
        w = cute.math.exp2((sm - lm) * self.scale2, fastmath=True)
        mass = abs(sd)
        fine = (sd > 0.0) & (sd < 1.0)
        if fine:
            mass = sd * (2.0**64)
        total = w * mass
        if const_expr(self.d == 128):
            if sd >= 0.0:
                w = total * 0.0625 if fine else total
        for j in cutlass.range_constexpr(self.split_bits):
            total += cute.arch.shuffle_sync_bfly(total, offset=1 << j)
        total = cute.arch.shuffle_sync(total, offset=0, mask_and_clamp=0x101F)
        inv = cute.arch.rcp_approx(total) if total > 0.0 else Float32(0.0)
        acc = cute.make_rmem_tensor(self.d // 16, Float32)
        acc.fill(0.0)
        for s in cutlass.range_constexpr(self.splits):
            wt = cute.arch.shuffle_sync(w, offset=s, mask_and_clamp=0x101F)
            for j in cutlass.range_constexpr(self.d // 16):
                acc[j] += wt * vals[j, s]
        physical_batch, physical_beam = self.qo_row(
            qo_row_indices, batch, row, out.shape[1]
        )
        dst = out[physical_batch, physical_beam, h, None].iterator + cute.assume(
            lane * (self.d // 16), divby=self.d // 16
        )
        result = cute.make_rmem_tensor(self.d // 16, BFloat16)
        result.store((acc.load() * inv).to(BFloat16))
        if const_expr(self.d == 128):
            transpose_pairs(result, lane)
        if store_row:
            cute.autovec_copy(result, vec(dst, self.d // 16))
