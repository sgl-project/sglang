"""gfx950 DeepSeek-V4 attention projection GEMMs, bound once after weight loading.

- ``SGLANG_HIP_DSV4_WQKV_A_GEMM``: binds ``wqkv_a_gemm`` to the fused wqkv_a weight, which
  ``aiter_w8a8_block_fp8_linear`` calls before its stock quant + GEMM chain.
- ``SGLANG_HIP_DSV4_O_PROJ_GEMM``: shuffles every eligible fp8 ``wo_a`` weight in place
  (no persistent copy; 4 MiB scratch per 1024 rows) and sets ``attn.wo_a_preshuffled``,
  which routes ``_project_wo_a`` to the FlyDSL BMM; binds ``wo_b_gemm`` to ``wo_b``.
  ``MQALayer._project_wo_a`` and the decode-attention-TP group slice are the only readers
  of a shuffled weight; online weight updates and weight export are rejected.

Both warm their kernels here, before graph capture. A layer outside the checked
shapes keeps the stock path.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch

from sglang.kernels.ops.gemm import dsv4_o_proj_gfx950 as o_proj
from sglang.kernels.ops.gemm import dsv4_wqkv_a_gfx950 as wqkv_a
from sglang.srt.environ import envs
from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx
from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
    is_wo_a_fp8_fused_invrope_supported,
)

logger = logging.getLogger(__name__)

shuffle_wo_a_ = o_proj.shuffle_wo_a_


def _decode_tp_size() -> Optional[int]:
    ctx = get_cp_decode_attn_tp_ctx()
    return ctx.decode_tp_size if ctx.is_enabled else None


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


def _wo_b_ks(attn, decode_tp: Optional[int]) -> List[int]:
    """K of every wo_b shape this layer runs (full, and the decode-attention-TP slice)."""
    k = attn.wo_b.weight.shape[1]
    ks = [k] if decode_tp is None else [k, k // decode_tp]
    if not all(x in o_proj.WO_B_TILES for x in ks):
        return []
    if not _is_bpreshuffled_fp8(attn.wo_b, o_proj.WO_B_N, k):
        return []
    # an fp32 scale that is not a power of two has no lossless e8m0 copy
    if o_proj.e8m0_weight_scale(attn.wo_b.weight_scale_inv.data) is None:
        return []
    attn.wo_b.weight._attn_proj_gemm = o_proj.wo_b_gemm
    return ks


def _wo_a_groups(attn, decode_tp: Optional[int]) -> List[int]:
    """Shuffle wo_a in place when every group count it runs has a FlyDSL tile."""
    from sglang.srt.models.deepseek_v4 import MQALayer

    g = attn.n_local_groups
    groups = [g] if decode_tp is None else [g, g // decode_tp]
    w = attn.wo_a.weight
    if not (
        # an override of _project_wo_a may read the weight row-major
        type(attn)._project_wo_a is MQALayer._project_wo_a
        and attn.wo_a_fp8
        and attn.wo_a_fp8_block128
        and not attn.use_mega_attention
        and not getattr(attn.wo_a, "aiter_bpreshuffled", False)
        and all(x in o_proj.WO_A_TILES for x in groups)
        and w.dtype == torch.float8_e4m3fn
        and tuple(w.shape) == (g * attn.o_lora_rank, 4096)
        and attn.o_lora_rank == 1024
        and w.is_contiguous()
    ):
        return []
    if not attn.wo_a_preshuffled:
        shuffle_wo_a_(w.data)
        attn.wo_a_preshuffled = True
        # Loaders and exporters see wo_a.weight as the row-major checkpoint tensor.
        attn.wo_a._derived_weight_cache_error = (
            "Online weight updates are not supported with SGLANG_HIP_DSV4_O_PROJ_GEMM: "
            "wo_a is shuffled in place at load. Unset it and restart to update weights."
        )
        attn.wo_a._weight_export_error = (
            "Weight export is not supported with SGLANG_HIP_DSV4_O_PROJ_GEMM: "
            "wo_a is shuffled in place at load. Unset it and restart to export weights."
        )
    return groups


def prepare_attn_proj_gemms(attn_layers) -> None:
    """Call from precompile_kernels_after_loading (post_load_weights has converted the
    wo_a scales by then) with every MQALayer; flags off is a no-op."""
    use_wqkv_a = envs.SGLANG_HIP_DSV4_WQKV_A_GEMM.get()
    use_o_proj = envs.SGLANG_HIP_DSV4_O_PROJ_GEMM.get() and (
        is_wo_a_fp8_fused_invrope_supported()
    )
    if not attn_layers or not (use_wqkv_a or use_o_proj):
        return
    device = attn_layers[0].wo_b.weight.device
    decode_tp = _decode_tp_size()
    n_wqkv_a = n_wo_a = n_wo_b = 0
    groups, ks = set(), set()
    for attn in attn_layers:
        if use_wqkv_a:
            n_wqkv_a += _bind_wqkv_a(attn)
        if use_o_proj:
            layer_groups = _wo_a_groups(attn, decode_tp)
            layer_ks = _wo_b_ks(attn, decode_tp)
            n_wo_a += bool(layer_groups)
            n_wo_b += bool(layer_ks)
            groups.update(layer_groups)
            ks.update(layer_ks)
    compiled = 0
    if n_wqkv_a:
        compiled += wqkv_a.warmup_wqkv_a(device)
    if groups or ks:
        compiled += o_proj.warmup_o_proj(
            device, wo_a_groups=tuple(sorted(groups)), wo_b_ks=tuple(sorted(ks))
        )
    torch.cuda.synchronize(device)
    logger.info(
        "DSv4 gfx950 attention projections: wqkv_a %d, wo_a %d (shuffled), wo_b %d "
        "of %d layers; %d kernels warmed",
        n_wqkv_a,
        n_wo_a,
        n_wo_b,
        len(attn_layers),
        compiled,
    )
