"""gfx950 DeepSeek-V4 attention projection GEMMs, bound once after weight loading.

- ``SGLANG_HIP_DSV4_WQKV_A_GEMM``: binds ``wqkv_a_gemm`` to the fused wqkv_a weight, which
  ``aiter_w8a8_block_fp8_linear`` calls before its stock quant + GEMM chain.

Kernels are warmed here, before graph capture. A layer outside the checked shapes keeps
the stock path.
"""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.gemm import dsv4_wqkv_a_gfx950 as wqkv_a
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def _is_bpreshuffled_fp8(linear, n: int, k: int) -> bool:
    w = linear.weight
    return (
        getattr(linear, "aiter_bpreshuffled", False)
        and w.dtype == torch.float8_e4m3fn
        and tuple(w.shape) == (n, k)
        and w.is_contiguous()
        and linear.weight_scale_inv.dtype == torch.float32
        and tuple(linear.weight_scale_inv.shape) == (n // 128, k // 128)
    )


def _bind_wqkv_a(attn) -> bool:
    if not (
        attn.fuse_wqa_wkv and _is_bpreshuffled_fp8(attn.wqkv_a, wqkv_a.N, wqkv_a.K)
    ):
        return False
    attn.wqkv_a.weight._attn_proj_gemm = wqkv_a.wqkv_a_gemm
    return True


def prepare_attn_proj_gemms(attn_layers) -> None:
    """Call from precompile_kernels_after_loading with every MQALayer; flag off is a no-op."""
    if not attn_layers or not envs.SGLANG_HIP_DSV4_WQKV_A_GEMM.get():
        return
    n_wqkv_a = sum(_bind_wqkv_a(attn) for attn in attn_layers)
    compiled = 0
    if n_wqkv_a:
        device = attn_layers[0].wqkv_a.weight.device
        compiled = wqkv_a.warmup_wqkv_a(device)
        torch.cuda.synchronize(device)
    logger.info(
        "DSv4 gfx950 attention projections: wqkv_a %d of %d layers; %d kernels warmed",
        n_wqkv_a,
        len(attn_layers),
        compiled,
    )
