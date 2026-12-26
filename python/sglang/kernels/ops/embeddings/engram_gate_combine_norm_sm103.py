"""SM103a fused Engram gate + mHC combine + RMSNorm (+ optional MXFP8 quant)."""

from typing import Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.utils.custom_op import register_custom_op


@cache_once
def _module():
    return load_jit(
        "engram_gate_combine_norm_sm103",
        cuda_files=["deepseek_v4/engram_gate_combine_norm_sm103.cuh"],
        cuda_wrappers=[
            ("run", "EngramGateCombineNormSm103::run"),
        ],
        cuda_arch_policy="specific",
    )


def supports_engram_gate_combine_norm_sm103() -> bool:
    cuda = current_arch().cuda
    return (
        cuda is not None
        and cuda.sm_version in (100, 103)
        and envs.SGLANG_OPT_SM103_ENGRAM_GATE_FUSED.get()
        and not is_batch_invariant_mode_enabled()
    )


def can_use_engram_gate_combine_norm_sm103(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_basis: Optional[torch.Tensor],
    input_ids: Optional[torch.Tensor] = None,
) -> bool:
    return (
        gate_basis is None
        and supports_engram_gate_combine_norm_sm103()
        and (
            input_ids is None
            or (
                input_ids.is_cuda
                and input_ids.ndim == 1
                and input_ids.shape[0] == x.shape[0]
                and input_ids.is_contiguous()
                and input_ids.dtype in (torch.int32, torch.int64)
            )
        )
        and x.is_cuda
        and x.ndim == 3
        and x.shape[1] == 4
        and x.shape[2] == 5120
        and x.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and pre.dtype == torch.float32
        and q_weight.dtype == k_weight.dtype
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and x.is_contiguous()
        and kv.is_contiguous()
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and pre.is_contiguous()
        and norm_weight.is_contiguous()
        and (
            (
                x.data_ptr()
                | kv.data_ptr()
                | q_weight.data_ptr()
                | k_weight.data_ptr()
                | pre.data_ptr()
                | norm_weight.data_ptr()
            )
            & 15
        )
        == 0
    )


@register_custom_op(mutates_args=["residual_out", "output", "q", "sf"])
def _engram_gate_combine_norm_sm103(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    ids: Optional[torch.Tensor],
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    residual_out: torch.Tensor,
    output: Optional[torch.Tensor],
    q: Optional[torch.Tensor],
    sf: Optional[torch.Tensor],
    image_token_id: int,
    gate_eps: float,
    clamp_value: float,
    norm_eps: float,
    quant: bool,
) -> None:
    _module().run(
        x,
        kv,
        q_weight,
        k_weight,
        ids,
        pre,
        norm_weight,
        residual_out,
        output,
        q,
        sf,
        image_token_id,
        gate_eps,
        clamp_value,
        norm_eps,
        quant,
    )


def engram_gate_combine_norm_sm103(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    gate_eps: float,
    clamp_value: float,
    norm_eps: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
    quant: bool = False,
    skip_output: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    m = x.shape[0]
    residual_out = torch.empty_like(x)
    normalized = torch.empty((m, 5120), dtype=torch.bfloat16, device=x.device)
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

    write_output = not (skip_output and quant)
    _engram_gate_combine_norm_sm103(
        x,
        kv,
        q_weight,
        k_weight,
        input_ids,
        pre,
        norm_weight,
        residual_out,
        normalized if write_output else None,
        q,
        sf,
        0 if image_token_id is None else int(image_token_id),
        gate_eps,
        clamp_value,
        norm_eps,
        quant,
    )
    return residual_out, normalized, q, sf
