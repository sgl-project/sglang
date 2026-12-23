"""Eligibility for rank-local expert paging with tensor parallelism."""

import torch


def supports_ascend_tp2(
    *,
    device: str,
    tp: int,
    moe_tp: int,
    ep: int,
    pp: int,
    dp: int,
    eager: bool,
    unquantized: bool,
    dtype: torch.dtype,
    slots: int | None,
    spec: bool,
    disk: bool,
    ascend: bool,
) -> bool:
    # The runner contract separately enforces ND weights. Auto-sizing, disk
    # tiers and draft models have different residency lifetimes.
    return (
        device == "npu"
        and ascend
        and tp == moe_tp == 2
        and ep == pp == dp == 1
        and eager
        and unquantized
        and dtype == torch.bfloat16
        and slots is not None
        and slots > 0
        and not spec
        and not disk
    )
