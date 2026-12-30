"""Ascend mHC pre-mix and residual mixing kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35

if TYPE_CHECKING:
    from sglang.srt.layers.moe.mega_moe import MegaMoeInput
    from sglang.srt.models.deepseek_v4_mhc import HcSubLayer


def bind_mega_moe_input(layer) -> Callable[[torch.Tensor], MegaMoeInput | None] | None:
    """Bind the target model only. The workspace itself is resolved per batch."""
    cfg = layer.hc_cfg
    if (
        not envs.SGLANG_NPU_DEEPGEMM_MHC_DIRECT.get()
        or cfg.cp_prefill
        or cfg.mult != 4
        or cfg.sinkhorn_iters < 1
    ):
        return None
    experts = layer.mlp.experts
    if experts.is_draft:
        return None
    provider = experts.dispatcher.fused_experts
    return provider.bind_mhc_input() if provider is not None else None


def try_draft_premix(x, pre):
    # The 910 draft does not use the Triton mhc_combine kernel.
    if is_npu_arch22():
        return (pre.unsqueeze(-1) * x.float()).sum(dim=1).to(x.dtype)
    return None


def pre_with_stats(hc: HcSubLayer, x: torch.Tensor, previous_pre):
    """Apply the previous pre-mix, predict this sublayer's coefficients."""
    cfg = hc.cfg
    if x.shape[0] == 0:
        return x[:, 0, :], (
            x.new_empty((0, cfg.mult), dtype=torch.float32),
            x.new_empty((0, cfg.mult), dtype=torch.float32),
            x.new_empty((0, cfg.mult, cfg.mult), dtype=torch.float32),
        )

    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4

    if previous_pre is None:
        # With no preceding sublayer the fused ABI needs the stream-0 selector.
        previous_pre = x.new_zeros((x.shape[0], cfg.mult), dtype=torch.float32)
        previous_pre[:, 0] = 1.0
    mixed, post_mix, comb, pre = mhc_pre_dpskv4(
        x,
        hc.fn,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.eps,
        cfg.rms_eps,
        pre_mix=previous_pre,
        return_pre=True,
    )
    return mixed, (pre, post_mix, comb)


def post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    *,
    pre_from_prev: bool = True,
) -> torch.Tensor:
    if pre_from_prev and is_npu_arch35():
        # V4.1 on 950 uses the CANN (hRes, comb, hOut, hPost) signature.
        return torch.ops.cann_ops_transformer.mhc_post(residual, comb, x, post_mix)

    # Only the V4.1 non-arch35 path needs the MhcPost input guard.
    hidden = x.shape[-1]
    if not pre_from_prev or (
        residual.shape[1] == 4
        and 0 < hidden <= 100_000
        and hidden % 128 == 0
        and x.dtype == residual.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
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
