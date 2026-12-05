"""SM100/SM103 (Blackwell) tcgen05 + TMA + TMEM + PDL HyperConnection kernels.

Covers both decode (M >= 1) and full prefill (M = 16640+) without materializing
the ``[M, HC * H]`` up-projection intermediate in HBM.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_VALID_SPLIT_KS = (20, 16, 10, 8, 5, 4, 2, 1)
_DOWN_PAD_ROWS = 384
_DOWN_CTA_M = 64
_DOWN_SPLITK_MAX_M = 4096
_MAX_K_CHUNKS = 5
_MAX_LOWRANK = _MAX_K_CHUNKS * 64


def _select_down_split_k(m: int, k_tiles: int, sm_count: int = 148) -> int:
    if m > _DOWN_SPLITK_MAX_M:
        return 1
    if m > 1024:
        return 4 if k_tiles % 4 == 0 else 1
    grid_m = (m + _DOWN_CTA_M - 1) // _DOWN_CTA_M
    # Decode split-K launches 3 N-tiles per (m_tile, split) at 2 CTAs/SM.
    max_ctas = sm_count * 2
    for sk in _VALID_SPLIT_KS:
        if k_tiles % sk == 0 and grid_m * 3 * sk <= max_ctas:
            return sk
    return 1


def _is_sm100_or_sm103() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


@cache_once
def _jit_hc_mix_sm100_module(k_chunks: int) -> Module:
    if not _is_sm100_or_sm103():
        raise RuntimeError("hc_mix_sm100 requires NVIDIA Blackwell (SM100/SM103)")
    if not (1 <= k_chunks <= _MAX_K_CHUNKS):
        raise ValueError(
            f"hc_mix_sm100 requires 1 <= k_chunks <= {_MAX_K_CHUNKS} "
            f"(lowrank in [64, {_MAX_LOWRANK}]), got k_chunks={k_chunks}"
        )
    use_pdl = is_arch_support_pdl()
    down_args = make_cpp_args(use_pdl)
    up_args = make_cpp_args(k_chunks, use_pdl)
    return load_jit(
        "hc_mix_sm100",
        k_chunks,
        use_pdl,
        cuda_files=["gemm/hc_mix_sm100.cuh"],
        cuda_wrappers=[
            (
                "hc_down_silu",
                f"hc_sm100::HcDownSiluSm100Kernel<{down_args}>::run",
            ),
            (
                "hc_up_gate_mix",
                f"hc_sm100::HcUpGateMixSm100Kernel<{up_args}>::run",
            ),
        ],
        extra_cuda_cflags=["--use_fast_math"],
    )


def pack_hc_down_inject_weight(
    w_down: torch.Tensor,
    w_inject: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pack ``[w_down (R, K); w_inject (HC, K); zero-pad]`` into ``[384, K]`` bf16.

    When ``out`` is provided with matching shape, dtype, device, and contiguous
    layout, refreshes it in place so its ``data_ptr()`` stays stable for
    captured CUDA graphs.
    """
    if w_down.ndim != 2:
        raise ValueError(f"w_down must be 2D, got shape {tuple(w_down.shape)}")
    lowrank, k = w_down.shape
    hc = 0
    if w_inject is not None:
        if w_inject.ndim != 2 or w_inject.shape[1] != k:
            raise ValueError(
                f"w_inject must have shape (HC, {k}), got {tuple(w_inject.shape)}"
            )
        hc = w_inject.shape[0]
    if lowrank + hc > _DOWN_PAD_ROWS:
        raise ValueError(
            f"lowrank ({lowrank}) + hc_count ({hc}) exceeds {_DOWN_PAD_ROWS}"
        )
    can_reuse_out = (
        out is not None
        and out.shape == (_DOWN_PAD_ROWS, k)
        and out.dtype == w_down.dtype
        and out.device == w_down.device
        and out.is_contiguous()
        and (not out.is_inference() or torch.is_inference_mode_enabled())
    )
    if can_reuse_out:
        packed = out
    else:
        packed = torch.empty(
            (_DOWN_PAD_ROWS, k), dtype=w_down.dtype, device=w_down.device
        )
    packed[:lowrank].copy_(w_down.detach())
    if w_inject is not None:
        packed[lowrank : lowrank + hc].copy_(w_inject.detach())
    tail = lowrank + hc
    if tail < _DOWN_PAD_ROWS:
        packed[tail:].zero_()
    return packed


def pack_hc_up_interleaved_weight(
    w_up: torch.Tensor,
    hc_count: int = 4,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Interleave ``[HC * H, R]`` into ``[H, HC, R]`` -> ``[HC * H, R]`` contiguous.

    When ``out`` is provided with matching shape, dtype, device, and contiguous
    layout, refreshes it in place so its ``data_ptr()`` stays stable for
    captured CUDA graphs.
    """
    if w_up.ndim != 2:
        raise ValueError(f"w_up must be 2D, got shape {tuple(w_up.shape)}")
    k, lowrank = w_up.shape
    if hc_count <= 0 or k % hc_count != 0:
        raise ValueError(
            f"w_up rows ({k}) must be divisible by positive hc_count ({hc_count})"
        )
    hidden_size = k // hc_count
    interleaved = w_up.detach().reshape(hc_count, hidden_size, lowrank).transpose(0, 1)
    can_reuse_out = (
        out is not None
        and out.shape == (k, lowrank)
        and out.dtype == w_up.dtype
        and out.device == w_up.device
        and out.is_contiguous()
        and (not out.is_inference() or torch.is_inference_mode_enabled())
    )
    if can_reuse_out:
        out.view(hidden_size, hc_count, lowrank).copy_(interleaved)
        return out
    return interleaved.contiguous().view(k, lowrank)


def hc_mix_sm100_weights_supported(
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: Optional[torch.Tensor],
    hc_count: int,
    hidden_size: int,
) -> bool:
    """Whether Blackwell tcgen05 fused HC mix supports these weights and arch."""
    if not _is_sm100_or_sm103() or is_batch_invariant_mode_enabled():
        return False
    if hc_count != 4 or hidden_size <= 0 or hidden_size % 512 != 0:
        return False
    if not (w_down.is_cuda and w_up.is_cuda) or w_down.device != w_up.device:
        return False
    if w_down.dtype != torch.bfloat16 or w_up.dtype != torch.bfloat16:
        return False
    if w_down.ndim != 2 or w_up.ndim != 2:
        return False
    lowrank = w_down.shape[0]
    if (
        lowrank <= 0
        or lowrank % 64 != 0
        or lowrank > _MAX_LOWRANK
        or lowrank + hc_count > _DOWN_PAD_ROWS
    ):
        return False
    k = hc_count * hidden_size
    if w_down.shape != (lowrank, k) or w_up.shape != (k, lowrank):
        return False
    if w_inject is not None:
        if (
            not w_inject.is_cuda
            or w_inject.device != w_down.device
            or w_inject.dtype != torch.bfloat16
            or w_inject.ndim != 2
            or w_inject.shape != (hc_count, k)
        ):
            return False
    return True


def hc_mix_sm100_supported(
    x_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    w_inject: Optional[torch.Tensor] = None,
) -> bool:
    """Whether Blackwell tcgen05 fused HC mix supports this call."""
    if not hc_mix_sm100_weights_supported(
        w_down, w_up, w_inject, hc_count, hidden_size
    ):
        return False
    if (
        not x_normed.is_cuda
        or x_normed.device != w_down.device
        or x_normed.dtype != torch.bfloat16
        or x_normed.ndim != 2
        or not x_normed.is_contiguous()
    ):
        return False
    if x_normed.shape[1] != hc_count * hidden_size:
        return False
    if x_normed.data_ptr() % 16 != 0:
        return False
    return True


def hc_mix_sm100(
    x_normed: torch.Tensor,
    w_down_packed: torch.Tensor,
    w_up_interleaved: torch.Tensor,
    *,
    lowrank: int,
    hc_count: int = 4,
    hidden_size: int = 2560,
    compute_inject_logits: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run Blackwell tcgen05 PDL-chained ``hc_down_silu`` + ``hc_up_gate_mix``.

    Returns ``(mixed_out [M, H], inject_logits [M, HC] fp32 or None)``.
    """
    if lowrank <= 0 or lowrank % 64 != 0 or lowrank > _MAX_LOWRANK:
        raise ValueError(
            f"lowrank must be a positive multiple of 64 <= {_MAX_LOWRANK}, "
            f"got {lowrank}"
        )
    m, k = x_normed.shape
    device = x_normed.device
    out = torch.empty((m, hidden_size), dtype=torch.bfloat16, device=device)
    if m == 0:
        inject = (
            torch.empty((0, hc_count), dtype=torch.float32, device=device)
            if compute_inject_logits
            else None
        )
        return out, inject

    if hc_count != 4:
        raise ValueError(f"hc_mix_sm100 requires hc_count=4, got {hc_count}")
    if hidden_size <= 0 or hidden_size % 512 != 0:
        raise ValueError(
            "hc_mix_sm100 requires positive hidden_size divisible by 512, "
            f"got {hidden_size}"
        )
    k_chunks = lowrank // 64
    module = _jit_hc_mix_sm100_module(k_chunks)

    lowrank_buf = torch.empty((m, lowrank), dtype=torch.bfloat16, device=device)
    inject_buf = (
        torch.empty((m, hc_count), dtype=torch.float32, device=device)
        if compute_inject_logits
        else torch.empty((0,), dtype=torch.float32, device=device)
    )

    sm_count = current_arch().num_sms
    k_tiles = k // 64
    split_k = _select_down_split_k(m, k_tiles, sm_count)
    partials = (
        torch.empty((split_k * m * _DOWN_PAD_ROWS,), dtype=torch.float32, device=device)
        if split_k > 1
        else torch.empty((0,), dtype=torch.float32, device=device)
    )

    module.hc_down_silu(
        x_normed,
        w_down_packed,
        lowrank_buf,
        inject_buf,
        partials,
        lowrank,
        hc_count,
        split_k,
    )

    module.hc_up_gate_mix(
        lowrank_buf,
        w_up_interleaved,
        x_normed,
        out,
        sm_count,
    )
    return out, (inject_buf if compute_inject_logits else None)


__all__ = [
    "hc_mix_sm100",
    "hc_mix_sm100_supported",
    "hc_mix_sm100_weights_supported",
    "pack_hc_down_inject_weight",
    "pack_hc_up_interleaved_weight",
]
