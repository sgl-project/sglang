"""Fused split-precision BF16-MMA MoE router for IQuest-Q1 (SM80+).

Computes FP32-precision router logits from BF16 activations and FP32 router
weights decomposed into hi + lo BF16 pairs, then selects top-8 experts and
applies normalized softmax in a PDL-chained warp-level kernel.
See ``sglang/kernels/jit/csrc/iquest/router.cuh``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

ROUTER_NUM_EXPERTS = 256
ROUTER_TOPK = 8
ROUTER_WARPS = 4
ROUTER_MAX_TOKENS = 16384
_MAX_COLS_PER_SPLIT = 256


def resolve_router_split_k(hidden_size: int) -> Optional[int]:
    """Return a valid K-split count for ``hidden_size``, or ``None`` if unsupported."""
    for split in (12, 16, 8, 4):
        if (
            hidden_size % (split * 16) == 0
            and hidden_size // split <= _MAX_COLS_PER_SPLIT
        ):
            return split
    return None


def _chunks(num_tokens: int) -> int:
    if num_tokens <= 8:
        return 1
    if num_tokens <= 16:
        return 2
    return 4 if num_tokens <= 256 else 8


@lru_cache(maxsize=None)
def _module_mma(
    k: int,
    n: int,
    split: int,
    warps: int,
    chunks: int,
    rows_per_cta: int,
    pdl: bool,
):
    args = make_cpp_args(k, n, split, warps, chunks, rows_per_cta, pdl)
    return load_jit(
        "iquest_router_mma",
        *args,
        cuda_files=["iquest/router.cuh"],
        cuda_wrappers=[("run", f"IQuestRouterMma<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def split_router_weights(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompose FP32 weights ``w`` into ``(hi, lo)`` BF16 halves with ``w ~= hi + lo``."""
    w_fp32 = w.float()
    hi = w_fp32.to(torch.bfloat16)
    lo = (w_fp32 - hi.to(torch.float32)).to(torch.bfloat16)
    return hi, lo


def router_weight_image(
    w: torch.Tensor, split: int, warps: int = ROUTER_WARPS
) -> torch.Tensor:
    """Pack FP32 router weights ``[N, K]`` into the m16n8k16 A-fragment image."""
    n, k = w.shape
    assert n == ROUTER_NUM_EXPERTS, f"Expected {ROUTER_NUM_EXPERTS} experts, got {n}"
    assert n % (16 * warps) == 0 and k % (split * 16) == 0
    hi, lo = split_router_weights(w)
    blocks = n // (16 * warps)
    packs = k // split // 16

    def pack_half(m: torch.Tensor) -> torch.Tensor:
        v = m.reshape(blocks, warps, 2, 8, split, packs, 2, 4, 2)
        # (split, block, pack, warp, row & 7, (k >> 1) & 3, k >> 3, row >> 3, k & 1)
        return v.permute(4, 0, 5, 1, 3, 7, 6, 2, 8)

    both = torch.stack((pack_half(hi), pack_half(lo)), dim=3)
    return both.contiguous().reshape(-1).clone()


def can_use_iquest_router_mma(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    split: Optional[int] = None,
) -> bool:
    """Return whether the SM80+ split-precision BF16-MMA router covers this call."""
    if not (
        hidden_states.is_cuda
        and gate_weight.device == hidden_states.device
        and hidden_states.ndim == 2
        and gate_weight.ndim == 2
        and hidden_states.dtype == torch.bfloat16
        and gate_weight.dtype == torch.float32
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and hidden_states.shape[0] <= ROUTER_MAX_TOKENS
        and gate_weight.shape[0] == ROUTER_NUM_EXPERTS
        and gate_weight.shape[1] == hidden_states.shape[1]
    ):
        return False
    resolved_split = (
        split if split is not None else resolve_router_split_k(hidden_states.shape[1])
    )
    if resolved_split is None:
        return False
    cuda = current_arch().cuda
    return cuda is not None and cuda.is_sm_at_least(8)


def iquest_router_mma(
    x: torch.Tensor,
    w_img: torch.Tensor,
    split: Optional[int] = None,
    warps: int = ROUTER_WARPS,
    chunks: int = 0,
    rows_per_cta: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Route ``x`` (BF16 ``[T, K]``) with packed ``w_img`` -> ``(weights, ids)``.

    Returns FP32 normalized ``weights [T, 8]`` and int32 ``ids [T, 8]`` sorted
    by descending logit (lowest expert id breaks ties).
    """
    num_tokens, k = x.shape
    resolved_split = split if split is not None else resolve_router_split_k(k)
    assert resolved_split is not None, f"Unsupported hidden_size={k}"

    ids = torch.empty((num_tokens, ROUTER_TOPK), dtype=torch.int32, device=x.device)
    weights = torch.empty(
        (num_tokens, ROUTER_TOPK), dtype=torch.float32, device=x.device
    )
    if num_tokens == 0:
        return weights, ids

    resolved_chunks = chunks or _chunks(num_tokens)
    resolved_rows_per_cta = rows_per_cta or (8 if num_tokens >= 8 else num_tokens)
    partials = torch.empty(
        (resolved_split, num_tokens, ROUTER_NUM_EXPERTS),
        dtype=torch.float32,
        device=x.device,
    )
    _module_mma(
        k,
        ROUTER_NUM_EXPERTS,
        resolved_split,
        warps,
        resolved_chunks,
        resolved_rows_per_cta,
        is_arch_support_pdl(),
    ).run(x, w_img, partials, ids, weights)
    return weights, ids
