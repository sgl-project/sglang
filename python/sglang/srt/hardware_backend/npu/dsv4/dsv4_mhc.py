"""A3 DSV4.1 residual mixing after a sublayer."""

from __future__ import annotations

from functools import cache

import torch


@cache
def _is_ascend_a3() -> bool:
    from torch_npu.npu._backends import get_soc_version

    return get_soc_version() // 10 == 25


def post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    hidden = x.shape[-1]
    if (
        residual.shape[1] == 4
        and 0 < hidden <= 100_000
        and hidden % 128 == 0
        and x.dtype == residual.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and post_mix.dtype == comb.dtype == torch.float32
        and _is_ascend_a3()
    ):
        from sgl_kernel_npu.operators.hyper_conn import mhc_post_dpskv4

        return mhc_post_dpskv4(x, residual, post_mix, comb)
    return post_torch(x, residual, post_mix, comb)


def post_torch(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Accumulate residual mixing and the sublayer output in FP32."""
    return (
        torch.bmm(comb.float().transpose(1, 2), residual.float())
        + post_mix.float().unsqueeze(-1) * x.float().unsqueeze(1)
    ).to(x.dtype)
