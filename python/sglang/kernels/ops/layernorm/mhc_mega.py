"""DeepGEMM Mega-mHC wrapper for CUDA prefill; Ascend delegates to sgl-kernel-npu.

Credit: DeepSeek's DeepGEMM project provides the fused Mega mHC kernel.
https://github.com/deepseek-ai/DeepGEMM
"""

from functools import cache
from importlib import import_module
from typing import Callable, Optional

import torch


@cache
def get_mega_mhc_kernel(device: torch.device) -> Optional[Callable]:
    # ROCm tensors also report "cuda" but use AITER instead of DeepGEMM.
    if device.type != "cuda" or torch.version.cuda is None:
        return None
    try:
        deep_gemm = import_module("deep_gemm")
        kernel = deep_gemm.mega_mhc
        return kernel if callable(kernel) else None
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None


def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    y_fp8=None,
    y_gemm_sf=None,
    moe_input=None,
):
    """Update the residual, collapse with carried pre, and compute next stats.

    The collapse uses ``pre`` from the preceding sublayer, not the new pre
    produced from the updated residual. Preserve this DSv4.1 shifted ordering.
    Used by the opt-in SM10x prefill path; Ascend calls the registered
    ``sgl_kernel_npu.operators.hyper_conn.mhc_mega_boundary`` operator.
    Before CUDA graph capture, warm up on the capture stream to initialize
    DeepGEMM's per-stream barriers.

    ``y_fp8`` / ``y_gemm_sf`` also receive the normed rows as a DeepGEMM MXFP8 pair.
    """
    if x.device.type == "npu":
        if y_fp8 is not None or y_gemm_sf is not None or moe_input is not None:
            raise ValueError(
                "DeepGEMM-Ascend Mega-mHC does not support optional outputs"
            )
        from sgl_kernel_npu.operators.hyper_conn import (
            mhc_mega_boundary as npu_mhc_mega_boundary,
        )

        return npu_mhc_mega_boundary(
            x,
            residual,
            pre,
            post,
            comb,
            fn,
            scale,
            base,
            weight,
            rms_eps,
            hc_eps,
            norm_eps,
            sinkhorn_iters,
            impl="auto",
        )

    kernel = get_mega_mhc_kernel(x.device)
    if kernel is None:
        raise RuntimeError(f"DeepGEMM Mega-mHC is unavailable on {x.device}")

    rows, hidden = x.shape
    hc = residual.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_pre = torch.empty((rows, hc, 1), device=x.device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty_like(comb)
    y_routed_sf = y_shared_sf = None
    shared_sf_block_m = 0
    if moe_input is not None:
        assert y_fp8 is None
        y_fp8, y_routed_sf, y_shared_sf, shared_sf_block_m = moe_input
    kernel(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=hc,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        y_routed_sf=y_routed_sf,
        y_shared_sf=y_shared_sf,
        shared_sf_block_m=shared_sf_block_m,
    )
    return updated, normalized, (next_pre.squeeze(-1), next_post.squeeze(-1), next_comb)
