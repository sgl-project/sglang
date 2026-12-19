"""Separate HC gate preparation and combine, with optional next-branch norm.

Supports four branches of 2048 or 2560 BF16 values (both per-branch and shared
norm weights) for decode/verify batches up to 32 rows. Gate partials belong to
each invocation, so overlapping sublayers never reuse them.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args


@cache_once
def _jit_module(hidden_size: int):
    args = make_cpp_args(hidden_size)
    return load_jit(
        "hc_combine_decode",
        *args,
        cuda_files=["elementwise/hc_combine_decode.cuh"],
        cuda_wrappers=[
            ("gate", f"HcCombineDecode<{hidden_size}>::gate"),
            ("apply", f"HcCombineDecode<{hidden_size}>::apply"),
            ("apply_norm_pb_p2", f"HcCombineNormDecode<{hidden_size}, true, 2>::run"),
            ("apply_norm_pb_p1", f"HcCombineNormDecode<{hidden_size}, true, 1>::run"),
            ("apply_norm_sh_p2", f"HcCombineNormDecode<{hidden_size}, false, 2>::run"),
            ("apply_norm_sh_p1", f"HcCombineNormDecode<{hidden_size}, false, 1>::run"),
        ],
    )


def hc_combine_gate(normed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hidden_size = normed.shape[-1] // 4
    partials = torch.empty(
        (normed.shape[0], 8, 4), device=normed.device, dtype=torch.float32
    )
    _jit_module(hidden_size).gate(normed, weight, partials)
    return partials


def hc_combine_apply(
    block: torch.Tensor, residual: torch.Tensor, partials: torch.Tensor
) -> torch.Tensor:
    hidden_size = block.shape[-1]
    combined = torch.empty_like(residual)
    _jit_module(hidden_size).apply(block, residual, partials, combined)
    return combined


def hc_combine_apply_norm(
    block: torch.Tensor,
    residual: torch.Tensor,
    partials: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_size = block.shape[-1]
    per_branch_norm = weight.shape[0] == residual.shape[-1]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    mod = _jit_module(hidden_size)
    if per_branch_norm:
        fn = mod.apply_norm_pb_p2 if block.shape[0] <= 4 else mod.apply_norm_pb_p1
    else:
        fn = mod.apply_norm_sh_p2 if block.shape[0] <= 4 else mod.apply_norm_sh_p1
    fn(block, residual, partials, weight, combined, normalized, eps)
    return combined, normalized
