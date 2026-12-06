"""Inkling 2 block attention residual (normalize_values) fused with its RMSNorm on SM90.

Covers hidden 2304 (Mini) and 4608 (Small), 0 to 8 completed blocks, one query (with an
optional addend) or three (q, k, v of a global layer). SM12x has its own kernel in
inkling2_norm_ctrl_sm120.
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

MAX_BLOCKS = 8
# CTAs per row (a thread block cluster above 1), the fastest on 1x H100 of 1, 2, 3 and 6 for 4608
# and of 1 and 3 for 2304 (2 and 6 do not divide its rows into whole warps).
CLUSTER = {2304: 1, 4608: 2}
HIDDEN_SIZES = tuple(CLUSTER)


@cache_once
def _module(hidden: int):
    args = make_cpp_args(hidden, CLUSTER[hidden])
    return load_jit(
        "inkling2_attn_res_norm_sm90",
        *args,
        cuda_files=["inkling2/attn_res_norm_sm90.cuh"],
        cuda_wrappers=[
            ("attn_res_norm", f"inkling2_attn_res_norm_sm90::attn_res_norm<{args}>")
        ],
    )


def _rows_ok(x, partial) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.device == partial.device
        and x.shape == partial.shape
    )


def _weights_ok(x, partial, dtype) -> bool:
    return (
        x.is_cuda
        and x.dtype == dtype
        and x.device == partial.device
        and x.ndim in (1, 2)
        and x.shape[-1] == partial.shape[-1]
    )


def can_use_attn_res_norm_sm90(
    blocks,
    partial,
    queries,
    norm_w,
    *,
    normalize_values,
    pre_weight=None,
    addend=None,
) -> bool:
    if (
        not normalize_values
        or pre_weight is not None
        or norm_w is None
        or partial.ndim != 2
        or partial.shape[1] not in HIDDEN_SIZES
        or not _rows_ok(partial, partial)
        or len(blocks) > MAX_BLOCKS
        or not all(_rows_ok(b, partial) for b in blocks)
        or (addend is not None and not _rows_ok(addend, partial))
        or not _weights_ok(queries, partial, torch.float32)
        or not _weights_ok(norm_w, partial, torch.bfloat16)
        or not current_arch().is_sm(9, 0)
        or is_batch_invariant_mode_enabled()
    ):
        return False
    num_q = 1 if queries.ndim == 1 else queries.shape[0]
    num_w = 1 if norm_w.ndim == 1 else norm_w.shape[0]
    return num_q == num_w and (num_q == 1 or (num_q == 3 and addend is None))


def attn_res_norm_sm90(
    blocks, partial, addend, scaled_queries, norm_w, *, eps=1e-6, norm_eps=1e-6
) -> torch.Tensor:
    """[num_q, tokens, hidden] BF16: RMSNorm(attn_res(blocks, partial + addend, q)) per query."""
    queries = scaled_queries.view(-1, partial.shape[1]).contiguous()
    weights = norm_w.view(-1, partial.shape[1]).contiguous()
    partial = partial.contiguous()
    out = partial.new_empty((queries.shape[0], *partial.shape))
    slots = [b.contiguous() for b in blocks] + [None] * (MAX_BLOCKS - len(blocks))
    _module(partial.shape[1]).attn_res_norm(
        *slots,
        partial,
        addend.contiguous() if addend is not None else None,
        queries,
        weights,
        out,
        float(eps),
        float(norm_eps),
    )
    return out
