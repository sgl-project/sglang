"""D-side kernels for the TRT NVFP4 MLA row (layout: nvfp4_mla_row360_layout.py; 368 B stride).

rope_quantize_write: ONE launch per layer: q RoPE + FP8 q_out [T, H, 576] (the instructions of
FlashInfer mla_rope_quantize_fp8 / mla_kv_half), and the K row (k_nope + RoPE'd k_pe rounded to BF16)
quantized into kv_rows[loc] by formal's core quantizer. Rows with loc == reserved_skip_index are skipped.
No allocation, no host sync.
dedup_gather: FP8 compact scratch for trtllm-gen sparse MLA. rows_per_req > 1: per-request union of
the rows' LOGICAL top-k picks, then a gather over the union list (pair count on device);
rows_per_req == 1: plain per-pair gather. remap [R, K] = scratch row of each pick (-1 invalid), the
block table to pass instead of the physical page table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module(use_pdl: bool) -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The NVFP4 TRT-row D kernels require SM10x")
    args = make_cpp_args(use_pdl)
    return load_jit(
        "nvfp4_trtrow_d_ug_wgen_sm10x",  # union v3 + mode + W 6/7/8 fixed instances (new name: never load a stale build)
        *args,
        cuda_files=[
            "dsa/nvfp4_trtrow_d_writer.cuh",
            "dsa/nvfp4_trtrow_d_dedup.cuh",
        ],
        cuda_wrappers=[
            ("write", f"nvfp4_trtrow_d::WriterKernel<{args}>::run"),
            ("dedup_gather", "nvfp4_trtrow_d::DedupGatherKernel::run"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def _rows_2d(kv_rows: torch.Tensor) -> torch.Tensor:
    return kv_rows.view(kv_rows.shape[0], kv_rows.shape[-1])


def scratch_rows(num_reqs: int, rows_per_req: int, topk: int, max_seq_len: int) -> int:
    """Scratch / ulist rows dedup_gather needs for this batch shape (its RuntimeCheck bound)."""
    if rows_per_req == 1:
        return num_reqs * topk
    return num_reqs * min(rows_per_req * topk, max_seq_len)


def rope_quantize_write(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    q_out: torch.Tensor,
    kv_rows: torch.Tensor,
    kv_quant_scale: torch.Tensor,
    quant_scale_q: float = 1.0,
    reserved_skip_index: int = 0,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
) -> None:
    """q_nope [T, H, 512] / q_pe [T, H, 64] BF16 -> q_out [T, H, 576] FP8; k_nope [T, (1,) 512] +
    k_pe [T, (1,) 64] BF16 (before RoPE) -> the rows of slots ``loc`` (``kv_rows`` [slots, (1,) stride]
    uint8, one layer). ``cos_sin_cache`` [P, 64] FP32 (GPT-J interleaved); ``kv_quant_scale`` [1] FP32
    device tensor (global quant scale, 448 * 6 / amax)."""
    n = loc.shape[0]
    rows = _rows_2d(kv_rows)
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    _module(is_arch_support_pdl()).write(
        q_nope,
        q_pe,
        k_nope.view(n, -1),
        k_pe.view(n, -1),
        cos_sin_cache,
        positions,
        loc,
        q_out,
        rows,
        kv_quant_scale,
        quant_scale_q,
        reserved_skip_index,
        page_size,
        page_stride_bytes,
    )


def _rows_expand(t: torch.Tensor, rep: int, num_rows: int) -> torch.Tensor:
    """One entry per top-k row: repeat each entry rep times, then cut or extend (with the last entry) to num_rows.
    Extended rows only occur for metadata-padded rows, whose picks are all -1."""
    t = t.repeat_interleave(rep) if rep > 1 else t
    if t.shape[0] >= num_rows:
        return t[:num_rows].contiguous()
    return torch.cat([t, t[-1:].expand(num_rows - t.shape[0])])


def dedup_gather(
    kv_rows: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    ulist: torch.Tensor,
    remap: torch.Tensor,
    counters: torch.Tensor,
    output: torch.Tensor,
    global_scale: torch.Tensor,
    rows_per_req: int,
    max_seq_len: int,
    parity: int,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
    stats: torch.Tensor | None = None,
    mode: int = 0,
) -> None:
    """``topk_indices`` [R, K] int32 LOGICAL positions (R = num_reqs * rows_per_req, a request's rows
    contiguous); ``seq_lens`` int32 KV length per row [R] or per request [num_reqs];
    ``req_pool_indices`` [num_reqs]; ``max_seq_len`` <= req_to_token width bounds the bitmap.
    Writes ``remap`` [R, K] and the FP8 rows ``output`` [>= scratch_rows(...), (1,) 576].
    ``counters`` [2] int32 starts zeroed; consecutive calls on it must alternate ``parity``.
    ``stats`` (optional int64 [4], device, accumulated in place, graph-safe): [0] += unique rows,
    [1] += valid picks (so f = [0] / [1]), [2] += union launches, [3] += requests; W == 1 adds valid
    pairs to [0] and [1] only. ``mode`` 0: union + gather; 1: gather only over the union already in ``ulist`` /
    ``counters[parity]`` (same picks as that union); 2: union only."""
    rows = _rows_2d(kv_rows)
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    num_rows = topk_indices.shape[0]
    if num_rows != req_pool_indices.shape[0] * rows_per_req:
        # Eager decode under DP (verify rpr > 1 and draft decode rpr 1): the top-k rows are trimmed to the live rows while
        # req_pool_indices keeps the padded batch. Gather per row instead (no dedup): same picks, same FP8 rows.
        req_pool_indices = _rows_expand(req_pool_indices, rows_per_req, num_rows)
        if seq_lens.shape[0] != num_rows:
            per_req = (
                seq_lens.shape[0] * rows_per_req >= num_rows
                and seq_lens.shape[0] < num_rows
            )
            seq_lens = _rows_expand(seq_lens, rows_per_req if per_req else 1, num_rows)
        rows_per_req, mode, parity, stats = 1, 0, parity, None
    _module(is_arch_support_pdl()).dedup_gather(
        rows,
        topk_indices,
        seq_lens,
        req_to_token,
        req_pool_indices,
        ulist,
        remap,
        counters,
        output.view(output.shape[0], output.shape[-1]),
        global_scale,
        rows_per_req,
        max_seq_len,
        parity,
        page_size,
        page_stride_bytes,
        stats,
        mode,
    )
