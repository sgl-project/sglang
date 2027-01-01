# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map single-replica expert IDs and combine load updates within each CTA."""

from functools import cache

import torch


@cache
def _has_cutedsl() -> bool:
    try:
        import cutlass.cute  # noqa: F401

        return True
    except ImportError:
        return False


@cache
def _compile_cute_map_record(
    num_experts: int, has_dispatch: bool, dispatch_is_i64: bool, write_out: bool
):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    ITEMS = 4
    disp_dtype = Int64 if dispatch_is_i64 else Int32

    def _scalar_i32(addr: Int64) -> Int32:
        return cute.make_tensor(
            cute.make_ptr(Int32, addr, cute.AddressSpace.gmem), cute.make_layout(1)
        )[0]

    @cute.kernel
    def route(
        load: cute.Tensor,
        ids: cute.Tensor,
        dispatch: cute.Tensor,
        out: cute.Tensor,
        limit_ptr: Int64,
        n: Int32,
        top_k: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        numel = n * top_k
        base = bid * (ITEMS * num_experts) + tid
        mapped = cute.make_rmem_tensor((ITEMS,), Int32)
        valid_mask = cute.make_rmem_tensor((ITEMS,), Int32)
        for i in cutlass.range_constexpr(ITEMS):
            pos = base + i * num_experts
            in_bounds = pos < numel
            logical = ids[pos] if in_bounds else Int32(-1)
            valid_log = (logical >= Int32(0)) & (logical < Int32(num_experts))
            if cutlass.const_expr(has_dispatch):
                raw = Int32(dispatch[logical if valid_log else Int32(0)])
                phys = raw if valid_log else logical
            else:
                phys = logical
            mapped[i] = phys
            valid_mask[i] = (
                Int32(1)
                if (valid_log & (phys >= Int32(0)) & (phys < Int32(num_experts)))
                else Int32(0)
            )
            if cutlass.const_expr(write_out):
                if in_bounds:
                    out[pos] = phys

        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout(num_experts), 16)
        hist[tid] = Int32(0)
        valid_rows = n
        if limit_ptr != Int64(0):
            r = _scalar_i32(limit_ptr)
            r = r if r > Int32(0) else Int32(0)
            valid_rows = r if r < n else n
        valid_end = valid_rows * top_k
        cute.arch.sync_threads()

        for i in cutlass.range_constexpr(ITEMS):
            pos = base + i * num_experts
            if (pos < valid_end) & (valid_mask[i] != Int32(0)):
                cute.arch.atomic_add(
                    hist.iterator + mapped[i],
                    Int32(1),
                    sem="relaxed",
                    scope="cta",
                )

        cute.arch.sync_threads()
        count = hist[tid]
        if count != Int32(0):
            cute.arch.atomic_add(load.iterator + tid, count, sem="relaxed", scope="gpu")

    @cute.jit
    def entry(
        load: cute.Tensor,
        ids: cute.Tensor,
        dispatch: cute.Tensor,
        out: cute.Tensor,
        limit_ptr: Int64,
        n: Int32,
        top_k: Int32,
        stream,
    ):
        route(load, ids, dispatch, out, limit_ptr, n, top_k).launch(
            grid=((n * top_k + ITEMS * num_experts - 1) // (ITEMS * num_experts), 1, 1),
            block=(num_experts, 1, 1),
            stream=stream,
        )

    flat = cute.runtime.make_fake_tensor(
        Int32, (cute.sym_int(),), stride=(1,), assumed_align=4
    )
    disp_align = 8 if dispatch_is_i64 else 4
    return cute.compile(
        entry,
        cute.runtime.make_fake_tensor(
            Int32, (num_experts,), stride=(1,), assumed_align=4
        ),
        flat,
        cute.runtime.make_fake_tensor(
            disp_dtype, (num_experts,), stride=(1,), assumed_align=disp_align
        ),
        flat,
        Int64(0),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def try_cute_map_record(
    topk_ids: torch.Tensor,
    load_buffer: torch.Tensor,
    dispatch: torch.Tensor | None,
    output: torch.Tensor | None,
    num_token_non_padded: torch.Tensor | None,
) -> bool:
    num_experts = load_buffer.numel()
    if (
        topk_ids.dtype != torch.int32
        or topk_ids.ndim != 2
        or topk_ids.numel() == 0
        or load_buffer.dtype != torch.int32
        or load_buffer.shape not in ((256,), (384,))
        or not load_buffer.is_contiguous()
        or load_buffer.device != topk_ids.device
        or (
            dispatch is not None
            and (
                dispatch.shape != (num_experts,)
                or dispatch.dtype not in (torch.int32, torch.int64)
                or not dispatch.is_contiguous()
                or dispatch.device != topk_ids.device
            )
        )
        or (
            num_token_non_padded is not None
            and (
                num_token_non_padded.dtype != torch.int32
                or num_token_non_padded.numel() != 1
                or num_token_non_padded.device != topk_ids.device
            )
        )
        or not _has_cutedsl()
    ):
        return False

    n, top_k = topk_ids.shape
    has_dispatch = dispatch is not None
    dispatch_is_i64 = has_dispatch and dispatch.dtype == torch.int64
    disp_arg = dispatch if has_dispatch else load_buffer
    ids = topk_ids.view(-1)
    _compile_cute_map_record(
        num_experts, has_dispatch, dispatch_is_i64, output is not None
    )(
        load_buffer,
        ids,
        disp_arg,
        output.view(-1) if output is not None else ids,
        0 if num_token_non_padded is None else num_token_non_padded.data_ptr(),
        n,
        top_k,
    )
    return True
