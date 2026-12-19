"""SM103a mHC post-combine-norm decode kernel."""

from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import get_device_core_count
from sglang.srt.utils.custom_op import register_custom_op

_num_sms = cache_once(get_device_core_count)


@cache_once
def _module():
    return load_jit(
        "mhc_post_combine_norm_sm103",
        cuda_files=["deepseek_v4/mhc_post_combine_norm_sm103.cuh"],
        cuda_wrappers=[
            ("run_decode", "MhcPostCombineNormSm103::run_decode"),
        ],
        cuda_arch_policy="specific",
    )


@register_custom_op(
    mutates_args=[
        "updated",
        "normalized",
        "q",
        "sf",
        "moe_x",
        "moe_sf",
        "moe_shared_sf",
    ]
)
def _mhc_post_combine_norm_decode_sm103(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    updated: torch.Tensor,
    normalized: Optional[torch.Tensor],
    q: Optional[torch.Tensor],
    sf: Optional[torch.Tensor],
    eps: float,
    quant: bool,
    prefetch_residual: bool,
    num_sms: int,
    moe_x: Optional[torch.Tensor] = None,
    moe_sf: Optional[torch.Tensor] = None,
    moe_shared_sf: Optional[torch.Tensor] = None,
    moe_shared_block_m: int = 0,
) -> None:
    _module().run_decode(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        updated,
        normalized,
        q,
        sf,
        moe_x,
        moe_sf,
        moe_shared_sf,
        moe_shared_block_m,
        eps,
        quant,
        prefetch_residual,
        num_sms,
    )


def mhc_post_combine_norm_decode_sm103(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    quant: bool = False,
    moe_input: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    residual_ready_before_pdl: bool = False,
    skip_output: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """SM103a fused mHC post + combine + RMSNorm (+ optional MXFP8 / MegaMoE quant)."""
    m = x.shape[0]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    if quant:
        q: Optional[torch.Tensor] = torch.empty(
            (m, 5120), dtype=torch.float8_e4m3fn, device=x.device
        )
        sf: Optional[torch.Tensor] = torch.empty(
            ((m + 127) // 128) * 128 * 160,
            dtype=torch.uint8,
            device=x.device,
        )
    else:
        q = None
        sf = None

    omit_bf16 = skip_output and quant and moe_input is None
    _mhc_post_combine_norm_decode_sm103(
        x,
        residual,
        post,
        comb,
        pre,
        weight,
        updated,
        None if omit_bf16 else normalized,
        q,
        sf,
        eps,
        quant,
        residual_ready_before_pdl,
        _num_sms(x.device.index),
        *(() if moe_input is None else moe_input),
    )
    return updated, normalized, q, sf
