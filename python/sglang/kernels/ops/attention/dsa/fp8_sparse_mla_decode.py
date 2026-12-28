"""FP8 sparse MLA decode for DSA with trtllm-gen's FP8 P quantization, split
into partials, a merge, and a merge fused with the W_UV projection; the
numerics are described in ``jit/csrc/dsa/fp8_sparse_mla_decode.cuh``.

Coverage: nope-only latent 512, v_head_dim 256, FP8 E4M3 Q and KV, 8 or 16
heads per rank, up to 2176 top-k columns, SM100/SM103. Other implementations
of this attention contract: FlashInfer's trtllm-gen sparse MLA decode (the
DSA trtllm route's default, bitwise different, same error level) and the
Triton/FlashMLA sparse paths of other DSA backends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_CUDA_FILE = "dsa/fp8_sparse_mla_decode.cuh"


@cache_once
def _jit_decode_splits_module(heads: int, tokens: int, bulk_kv_gather: bool) -> Module:
    args = make_cpp_args(heads, tokens, bulk_kv_gather)
    return load_jit(
        "fp8_sparse_mla_decode_splits",
        *args,
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[("run", f"Fp8SparseMlaDecodeSplits<{args}>::run")],
    )


@cache_once
def _jit_merge_module() -> Module:
    return load_jit(
        "fp8_sparse_mla_merge",
        cuda_files=[_CUDA_FILE],
        cuda_wrappers=[
            ("merge", "Fp8SparseMlaMerge::merge"),
            ("merge_w_uv_cluster", "Fp8SparseMlaMerge::merge_w_uv_cluster"),
            ("merge_w_uv_per_row", "Fp8SparseMlaMerge::merge_w_uv_per_row"),
        ],
    )


def fp8_sparse_mla_decode_splits(
    q: torch.Tensor,
    kv: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    partial: torch.Tensor,
    stats: torch.Tensor,
    *,
    scale_log2: float,
    tokens_per_split: int,
    bulk_kv_gather: bool,
) -> None:
    """Write the unnormalized split partials of one sparse MLA decode call.

    ``q``: [rows, heads * 512] uint8 view of the FP8 E4M3 absorbed query.
    ``kv``: [slots * 512] uint8 view of the FP8 E4M3 latent cache.
    ``page_table``: [rows, cols] int32 top-k slots, -1 = none; ``lengths``:
    [>= rows] int32 valid columns per row. ``partial`` / ``stats``: flat FP32,
    at least rows * splits * heads * 512 and rows * splits * heads * 2 values,
    with splits = ceil(cols / tokens_per_split) (128 or 256).
    ``scale_log2``: softmax scale times log2(e). ``bulk_kv_gather`` loads each
    KV row with one bulk copy; the result is bitwise equal either way.
    """
    heads = q.shape[1] // 512
    module = _jit_decode_splits_module(heads, tokens_per_split, bulk_kv_gather)
    module.run(q, kv, page_table, lengths, partial, stats, scale_log2)


def fp8_sparse_mla_merge(
    partial: torch.Tensor,
    stats: torch.Tensor,
    out: torch.Tensor,
    *,
    splits: int,
    scale_log2: float,
) -> None:
    """Merge the split partials into ``out``: [rows, heads * 512] bf16."""
    _jit_merge_module().merge(partial, stats, out, splits, scale_log2)


def fp8_sparse_mla_merge_w_uv(
    partial: torch.Tensor,
    stats: torch.Tensor,
    w_uv: torch.Tensor,
    out: torch.Tensor,
    *,
    splits: int,
    scale_log2: float,
    per_row: bool,
) -> None:
    """Merge the split partials and project them by ``w_uv`` ([heads, 512, 256]
    bf16, v- or d-contiguous) into ``out``: [rows, heads * 256] bf16. The merged
    latent is rounded to bf16 first, as the unfused bmm reads it. ``per_row``
    selects one CTA per (v slice, head, row) instead of an 8-CTA cluster per
    head (rows <= 32); both forms are bitwise equal."""
    module = _jit_merge_module()
    if per_row:
        module.merge_w_uv_per_row(partial, stats, w_uv, out, splits, scale_log2)
    else:
        module.merge_w_uv_cluster(partial, stats, w_uv, out, splits, scale_log2)
