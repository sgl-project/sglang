# SPDX-License-Identifier: Apache-2.0
"""JIT loader and runtime dispatch helpers for native gfx950 MAGI-2 routing kernels."""

from __future__ import annotations

import contextlib
import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.diffusion.common.platform import is_gfx950_device

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SUPPORTED_ROUTER_EXPERTS = frozenset((32, 64, 128, 256))
_MAX_HIST_EXPERTS = 512
_HIP_MAX_WORK_ITEMS = (1 << 32) - 1
_ROUTER_THREADS = 256
_HIST_THREADS = 256
_MT2_THRESHOLD = 98304
_HIST_BLOCK512_THRESHOLD = 4096
_INT32_MAX = (1 << 31) - 1
_NO_GUARD = contextlib.nullcontext()


def device_context(device: torch.device) -> contextlib.AbstractContextManager:
    """Switch HIP current device only when ``device`` differs from the active ordinal."""
    if device.type != "cuda":
        return _NO_GUARD
    idx = device.index
    if idx is None or idx == torch.cuda.current_device():
        return _NO_GUARD
    return torch.cuda.device(idx)


def is_gfx950(device: torch.device | None = None) -> bool:
    return not torch.compiler.is_compiling() and is_gfx950_device(device)


@functools.lru_cache(maxsize=1)
def _module_or_none() -> Optional[Module]:
    # Lazy imports keep sglang.kernels.ops metadata-only on CPU/import.
    from sglang.kernels.jit.utils import load_jit
    from sglang.srt.environ import envs

    def _build() -> Module:
        return load_jit(
            "diffusion_magi2_route_gfx950",
            cuda_files=["diffusion/magi2_route_gfx950.cuh"],
            cuda_wrappers=[
                ("magi2_route_gfx950", "Magi2RouteGfx950Kernel::run"),
                ("magi2_expert_ranks_gfx950", "Magi2ExpertRanksGfx950Kernel::run"),
            ],
            extra_cuda_cflags=["-O3"],
        )

    if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
        return _build()
    try:
        return _build()
    except Exception as e:  # noqa: BLE001 - build failure falls back to Triton
        logger.warning(
            "gfx950 native MAGI-2 router unavailable, falling back to Triton: %s",
            e,
        )
        return None


def _aligned16(*tensors: torch.Tensor) -> bool:
    return all((t.data_ptr() & 15) == 0 for t in tensors)


def _router_grid_ok(num_tokens: int, heads: int, experts: int) -> bool:
    block_tokens = 128 if (experts == 256 and num_tokens >= _MT2_THRESHOLD) else 64
    blocks = heads * ((num_tokens + block_tokens - 1) // block_tokens)
    return blocks * _ROUTER_THREADS <= _HIP_MAX_WORK_ITEMS


def _hist_grid_ok(num_tokens: int, heads: int) -> bool:
    if num_tokens > _INT32_MAX // 8:
        return False
    block_tokens = 512 if num_tokens >= _HIST_BLOCK512_THRESHOLD else 256
    blocks = heads * ((num_tokens + block_tokens - 1) // block_tokens)
    return blocks * _HIST_THREADS <= _HIP_MAX_WORK_ITEMS


def can_use_magi2_route_gfx950(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
) -> bool:
    """Check eligibility and module availability before allocating native scratch."""
    if not (
        top_k == 8
        and tokens.is_cuda
        and is_gfx950(tokens.device)
        and tokens.ndim == 3
        and tokens.dtype == torch.bfloat16
        and gate3.dtype == torch.bfloat16
        and expert_bias.dtype == torch.float32
        and tokens.is_contiguous()
        and gate3.is_contiguous()
        and expert_bias.is_contiguous()
        and gate3.device == tokens.device
        and expert_bias.device == tokens.device
    ):
        return False
    num_tokens, heads, dim = tokens.shape
    if heads <= 0 or dim <= 0 or dim % 32 != 0:
        return False
    if gate3.ndim != 3 or gate3.shape[0] != 3 or gate3.shape[2] != dim:
        return False
    if gate3.shape[1] % heads != 0:
        return False
    experts = gate3.shape[1] // heads
    if experts not in _SUPPORTED_ROUTER_EXPERTS:
        return False
    if heads * experts > _INT32_MAX:
        return False
    if expert_bias.numel() != heads * experts:
        return False
    if not _router_grid_ok(num_tokens, heads, experts):
        return False
    if not _aligned16(tokens, gate3, expert_bias):
        return False
    with device_context(tokens.device):
        return _module_or_none() is not None


def try_magi2_route_gfx950(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    ids_out: torch.Tensor,
    w_out: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float,
    *,
    token_major: bool,
) -> bool:
    """Launch the fused gfx950 BF16x3 router into preallocated contiguous outputs."""
    if not (
        can_use_magi2_route_gfx950(tokens, gate3, expert_bias, top_k)
        and ids_out.dtype == torch.int32
        and w_out.dtype == torch.float32
        and ids_out.is_contiguous()
        and w_out.is_contiguous()
        and ids_out.device == tokens.device
        and w_out.device == tokens.device
        and _aligned16(ids_out, w_out)
    ):
        return False
    with device_context(tokens.device):
        mod = _module_or_none()
        if mod is None:
            return False
        mod.magi2_route_gfx950(
            tokens,
            gate3,
            expert_bias.view(-1),
            ids_out,
            w_out,
            float(route_scale),
            float(norm_eps),
            bool(route_norm),
            bool(token_major),
        )
    return True


def try_magi2_expert_ranks_gfx950(
    ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    heads: int,
    experts: int,
    *,
    token_major: bool,
) -> bool:
    """Launch the zero-sort gfx950 LDS histogram into preallocated contiguous outputs."""
    if not (
        ids.is_cuda
        and is_gfx950(ids.device)
        and ids.dtype == torch.int32
        and ranks.dtype == torch.int32
        and counts.dtype == torch.int32
        and ids.is_contiguous()
        and ranks.is_contiguous()
        and counts.is_contiguous()
        and ranks.device == ids.device
        and counts.device == ids.device
        and ranks.shape == ids.shape
        and ids.shape[-1] == 8
        and heads >= 1
        and 1 <= experts <= _MAX_HIST_EXPERTS
        and heads * experts <= _INT32_MAX
        and _aligned16(ids, ranks)
    ):
        return False
    if token_major:
        if (
            ids.ndim != 2
            or ids.shape[0] % heads != 0
            or counts.numel() != heads * experts
        ):
            return False
        num_tokens = ids.shape[0] // heads
        counts_arg = counts.view(-1)
    else:
        if ids.ndim != 3 or ids.shape[0] != heads or counts.shape != (heads, experts):
            return False
        num_tokens = ids.shape[1]
        counts_arg = counts
    if not _hist_grid_ok(num_tokens, heads):
        return False
    with device_context(ids.device):
        mod = _module_or_none()
        if mod is None:
            return False
        mod.magi2_expert_ranks_gfx950(
            ids,
            ranks,
            counts_arg,
            int(heads),
            int(experts),
            bool(token_major),
        )
    return True
