"""CuTe DSL single-replica EPLB router with CTA shared-memory histograms.

Adapted from vllm-project/vllm#75288 (eplb_cute.py). Accumulates per-expert
token counts in CTA shared memory and flushes each non-zero bin once per CTA
to global memory, reducing global atomic contention on standalone routing paths.
"""

from __future__ import annotations

from functools import cache
from typing import Optional

import torch


@cache
def _cute_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        if torch.cuda.get_device_capability()[0] < 9:
            return False
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401

        return True
    except Exception:
        return False


def _elem(dtype, addr):
    import cutlass.cute as cute

    return cute.make_tensor(
        cute.make_ptr(dtype, addr, cute.AddressSpace.gmem), cute.make_layout(1)
    )


@cache
def _compile_kernel(num_experts: int, top_k: int, dispatch_bytes: int, write_out: bool):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    threads, span = 128, 512
    map_dtype = Int32 if dispatch_bytes == 4 else Int64

    @cute.kernel
    def route(
        load: cute.Tensor,
        ids: Int64,
        mapping: Int64,
        out: Int64,
        limit: Int64,
        n: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout(num_experts), 16)
        valid_rows = _elem(Int32, limit)[0] if limit != Int64(0) else n
        for j in cutlass.range_constexpr(num_experts // threads):
            hist[tid + j * threads] = Int32(0)
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(2):
            pos = bid * span + (tid + j * threads) * 2
            for lane in cutlass.range_constexpr(2):
                cur = pos + lane
                token = cur // top_k
                if token < n:
                    off = Int64(cur) * Int64(4)
                    logical = _elem(Int32, ids + off)[0]
                    valid_logical = (logical >= Int32(0)) & (
                        logical < Int32(num_experts)
                    )
                    phys = Int32(-1)
                    if valid_logical:
                        if dispatch_bytes > 0:
                            phys = Int32(
                                _elem(
                                    map_dtype,
                                    mapping + Int64(logical) * Int64(dispatch_bytes),
                                )[0]
                            )
                        else:
                            phys = logical
                    if write_out:
                        _elem(Int32, out + off)[0] = phys if valid_logical else logical
                    if (
                        valid_logical
                        & (token < valid_rows)
                        & (phys >= Int32(0))
                        & (phys < Int32(num_experts))
                    ):
                        cute.arch.atomic_add(
                            hist.iterator + phys,
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(num_experts // threads):
            idx = tid + j * threads
            count = hist[idx]
            if count != Int32(0):
                cute.arch.atomic_add(
                    load.iterator + idx, count, sem="relaxed", scope="gpu"
                )

    @cute.jit
    def entry(
        load: cute.Tensor,
        ids: Int64,
        mapping: Int64,
        out: Int64,
        limit: Int64,
        n: Int32,
        stream,
    ):
        route(load, ids, mapping, out, limit, n).launch(
            grid=((n * top_k + span - 1) // span, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return cute.compile(
        entry,
        cute.runtime.make_fake_tensor(
            Int32, (num_experts,), stride=(1,), assumed_align=4
        ),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def can_use_cute_router(
    topk_ids: torch.Tensor,
    dispatch: Optional[torch.Tensor],
    load_buffer: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> bool:
    if not _cute_available():
        return False
    if not (
        topk_ids.is_cuda
        and topk_ids.ndim == 2
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
        and load_buffer.is_cuda
        and load_buffer.ndim == 1
        and load_buffer.dtype == torch.int32
        and load_buffer.is_contiguous()
    ):
        return False
    num_experts = load_buffer.numel()
    if num_experts not in (128, 256, 384, 512):
        return False
    if topk_ids.shape[1] < 1 or topk_ids.shape[0] == 0:
        return False
    if dispatch is not None and not (
        dispatch.is_cuda
        and dispatch.ndim == 1
        and dispatch.numel() == num_experts
        and dispatch.dtype in (torch.int32, torch.int64)
        and dispatch.is_contiguous()
    ):
        return False
    if num_token_non_padded is not None and not (
        num_token_non_padded.is_cuda and num_token_non_padded.dtype == torch.int32
    ):
        return False
    return True


def map_and_record_cute(
    topk_ids: torch.Tensor,
    dispatch: Optional[torch.Tensor],
    output: Optional[torch.Tensor],
    load_buffer: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> None:
    n, top_k = topk_ids.shape
    num_experts = load_buffer.numel()
    dispatch_bytes = 0 if dispatch is None else dispatch.element_size()
    write_out = output is not None
    kernel = _compile_kernel(num_experts, top_k, dispatch_bytes, write_out)
    kernel(
        load_buffer,
        topk_ids.data_ptr(),
        0 if dispatch is None else dispatch.data_ptr(),
        0 if output is None else output.data_ptr(),
        0 if num_token_non_padded is None else num_token_non_padded.data_ptr(),
        n,
    )
