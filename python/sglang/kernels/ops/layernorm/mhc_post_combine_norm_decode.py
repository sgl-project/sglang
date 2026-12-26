"""Decode/verify mHC post + next combine + RMSNorm, optionally emitting MXFP8.

One launch replaces ``mhc_post_split_h`` + ``hc_combine_norm`` (+ ``mxfp8_quantize``).
The post matches ``mhc_post_split_h`` bitwise; the MXFP8 pair uses FlashInfer's
128x4 scale swizzle with the UE8M0 conversion of ``mxfp8_epilogue``.
"""

from functools import partial
from typing import Callable, Iterator, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_core_count
from sglang.srt.utils.custom_op import register_custom_op

MAX_ROWS = 2048
SPLIT4_MAX_ROWS = 128
SPLIT2_MAX_ROWS = 640

_SINGLE_CTA_THREADS = (640, 320, 160)
_SPLIT2 = (160, 2)
_SPLIT4 = (160, 4)
_SPLIT5_QUANT = (128, 5)


@cache_once
def _module(threads: int, split: int):
    return load_jit(
        "mhc_post_combine_norm_decode",
        str(threads),
        str(split),
        cuda_files=["deepseek_v4/mhc_post_combine_norm_decode.cuh"],
        cuda_wrappers=[
            ("run", f"MhcPostCombineNormDecode<{threads}, {split}>::run"),
            (
                "max_active_ctas",
                f"MhcPostCombineNormDecode<{threads}, {split}>::max_active_ctas",
            ),
        ],
    )


_num_sms = cache_once(get_device_core_count)


@cache_once
def _has_clusters(device_index: int) -> bool:
    """Whether the row can be split over a thread-block cluster (SM90+)."""
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@cache_once
def _rows_per_wave(device_index: int, threads: int, quant: bool) -> int:
    with torch.cuda.device(device_index):
        ctas = int(_module(threads, 1).max_active_ctas(quant))
    return _num_sms(device_index) * ctas


def _pick_config(m: int, device: torch.device, quant: bool) -> Tuple[int, int]:
    """(threads, CTAs per row): split rows over a cluster while the grid is small,
    else the thread count that needs the fewest waves. Without clusters (SM80)
    every row takes one CTA."""
    if _has_clusters(device.index):
        if m <= SPLIT4_MAX_ROWS:
            return _SPLIT5_QUANT if quant else _SPLIT4
        if _num_sms(device.index) < m <= SPLIT2_MAX_ROWS:
            return _SPLIT2
    threads = min(
        _SINGLE_CTA_THREADS,
        key=lambda threads: -(-m // _rows_per_wave(device.index, threads, quant)),
    )
    return threads, 1


def decode_module_builders() -> Iterator[Callable]:
    # Occupancy queries load every single-CTA candidate, even the ones that lose.
    for threads in _SINGLE_CTA_THREADS:
        yield partial(_module, threads, 1)
    if current_arch().is_sm_at_least(9):
        for config in (_SPLIT2, _SPLIT4, _SPLIT5_QUANT):
            yield partial(_module, *config)
    if supports_early_pdl_mhc_post() and envs.SGLANG_OPT_USE_EARLY_PDL_MHC_POST.get():
        from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
            _module as sm103_module,
        )

        yield sm103_module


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
def _mhc_post_combine_norm_decode(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    updated: torch.Tensor,
    normalized: torch.Tensor,
    q: torch.Tensor,
    sf: torch.Tensor,
    eps: float,
    quant: bool,
    threads: int,
    split: int,
    moe_x: Optional[torch.Tensor] = None,
    moe_sf: Optional[torch.Tensor] = None,
    moe_shared_sf: Optional[torch.Tensor] = None,
    moe_shared_block_m: int = 0,
) -> None:
    _module(threads, split).run(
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
        eps,
        quant,
        moe_x,
        moe_sf,
        moe_shared_sf,
        moe_shared_block_m,
    )


def supports_early_pdl_mhc_post() -> bool:
    cuda = current_arch().cuda
    return cuda is not None and cuda.sm_version in (100, 103)


def mhc_post_combine_norm_decode(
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
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return ``(updated_residual, normed_rows, q, sf)``; ``q``/``sf`` are None
    unless ``quant``. ``moe_input`` is ``MegaMoeInput.views()``: the normed rows
    are also quantized into the MegaMoE buffer, as mega_moe_pre_dispatch would."""
    if (
        supports_early_pdl_mhc_post()
        and envs.SGLANG_OPT_USE_EARLY_PDL_MHC_POST.get()
        and not is_batch_invariant_mode_enabled()
        and x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[0] <= 640
        and x.shape[1] == 5120
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
        and post.is_contiguous()
        and comb.is_contiguous()
        and pre.is_contiguous()
        and (
            (
                x.data_ptr()
                | residual.data_ptr()
                | weight.data_ptr()
                | post.data_ptr()
                | comb.data_ptr()
                | pre.data_ptr()
            )
            & 15
        )
        == 0
    ):
        from sglang.kernels.ops.layernorm.mhc_post_combine_norm_sm103 import (
            mhc_post_combine_norm_decode_sm103,
        )

        return mhc_post_combine_norm_decode_sm103(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            eps,
            quant=quant,
            moe_input=moe_input,
            residual_ready_before_pdl=residual_ready_before_pdl,
        )

    m = x.shape[0]
    updated, normalized = torch.empty_like(residual), torch.empty_like(x)
    if quant:
        q = torch.empty((m, 5120), dtype=torch.float8_e4m3fn, device=x.device)
        sf = torch.empty(
            (m + 127) // 128 * 128 * 160, dtype=torch.uint8, device=x.device
        )
    else:
        q = sf = x.new_empty(0)
    _mhc_post_combine_norm_decode(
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
        eps,
        quant,
        *_pick_config(m, x.device, quant),
        *(() if moe_input is None else moe_input),
    )
    if not quant:
        return updated, normalized, None, None
    return updated, normalized, q, sf
