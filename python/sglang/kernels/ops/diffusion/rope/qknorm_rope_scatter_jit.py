# SPDX-License-Identifier: Apache-2.0
"""Batched multi-block out-of-place QK-RMSNorm + RoPE scatter kernel (NVIDIA CUDA).

Collapses per-(group, peer) Ulysses head-block fills into 1-2 persistent CUDA
launches using a cached per-head destination table while preserving bit-exact
output parity with ``fused_qknorm_rope_out_of_place``.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_SUPPORTED_CACHE_DTYPES = (*_SUPPORTED_DTYPES, torch.float32)
_MAX_TABLE_CACHE = 64

_TABLE_CACHE: OrderedDict[tuple, torch.Tensor] = OrderedDict()


@cache_once
def _jit_qknorm_rope_scatter_module(
    head_dim: int,
    rope_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype,
    round_norm_before_rope: bool,
    cache_has_full_width: bool = False,
) -> Module:
    args = make_cpp_args(
        head_dim,
        rope_dim,
        is_neox,
        is_arch_support_pdl(),
        dtype,
        cache_dtype,
        round_norm_before_rope,
        cache_has_full_width,
    )
    return load_jit(
        "qknorm_rope_scatter",
        *args,
        cuda_files=["diffusion/qknorm_rope_scatter.cuh"],
        cuda_wrappers=[
            ("qknorm_rope_scatter", f"QKNormRopeScatterKernel<{args}>::run")
        ],
    )


@torch.compiler.assume_constant_result
@cache_once
def can_use_fused_qknorm_rope_scatter(
    head_dim: int,
    rope_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype = torch.float32,
    round_norm_before_rope: bool = False,
    cache_has_full_width: bool = False,
) -> bool:
    """Whether the NVIDIA CUDA half-warp scatter kernel covers this config."""
    if current_arch().cuda is None or torch.version.hip is not None:
        return False
    if dtype not in _SUPPORTED_DTYPES or cache_dtype not in _SUPPORTED_CACHE_DTYPES:
        return False
    # Half-warp scatter covers head_dim == 128 configs matching kUseHalfWarp.
    if head_dim != 128 or rope_dim <= 0 or rope_dim > head_dim:
        return False
    if is_neox:
        if not round_norm_before_rope or (rope_dim % 16) != 0:
            return False
    elif (rope_dim % 8) != 0:
        return False
    if round_norm_before_rope and cache_dtype not in (dtype, torch.float32):
        return False
    try:
        _jit_qknorm_rope_scatter_module(
            head_dim,
            rope_dim,
            is_neox,
            dtype,
            cache_dtype,
            round_norm_before_rope,
            cache_has_full_width,
        )
        return True
    except Exception as exc:
        logger.warning("Failed to load JIT fused QKNorm+RoPE scatter kernel: %s", exc)
        return False


def build_qknorm_rope_scatter_table(
    blocks: Sequence[tuple[int, int, torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Build or fetch a cached ``int64[num_entries, 3]`` scatter table on ``device``.

    Each element of ``blocks`` is ``(head_start, head_count, q_dst, k_dst)`` where
    ``q_dst`` and ``k_dst`` have shape ``[num_tokens, head_count, head_dim]``.
    Returns ``None`` if any destination fails alignment/stride checks or if a cache
    miss occurs while CUDA graph stream capture is active.
    """
    if not blocks:
        return None
    key_parts: list[tuple[int, int, int, int, int, int, int, int]] = []
    for head_start, head_count, q_dst, k_dst in blocks:
        if (
            head_count <= 0
            or q_dst.device != device
            or k_dst.device != device
            or q_dst.stride(-1) != 1
            or k_dst.stride(-1) != 1
        ):
            return None
        esz = q_dst.element_size()
        if k_dst.element_size() != esz:
            return None
        q_ptr = q_dst.data_ptr()
        k_ptr = k_dst.data_ptr()
        q_tok = q_dst.stride(0) * esz
        k_tok = k_dst.stride(0) * esz
        q_hd = q_dst.stride(1) * esz
        k_hd = k_dst.stride(1) * esz
        # Half-warp stores 16-byte AlignedVector<Packed, 4>.
        if (
            (q_ptr & 15) != 0
            or (k_ptr & 15) != 0
            or (q_tok & 15) != 0
            or (k_tok & 15) != 0
            or (q_hd & 15) != 0
            or (k_hd & 15) != 0
        ):
            return None
        key_parts.append(
            (int(head_start), int(head_count), q_ptr, q_tok, q_hd, k_ptr, k_tok, k_hd)
        )

    cache_key = (device.index, tuple(key_parts))
    cached = _TABLE_CACHE.get(cache_key)
    if cached is not None:
        _TABLE_CACHE.move_to_end(cache_key)
        return cached

    if torch.cuda.is_current_stream_capturing():
        return None

    rows: list[list[int]] = []
    for head_start, head_count, q_ptr, q_tok, q_hd, k_ptr, k_tok, k_hd in key_parts:
        for h in range(head_count):
            rows.append([head_start + h, q_ptr + h * q_hd, q_tok])
        for h in range(head_count):
            rows.append([-(head_start + h) - 1, k_ptr + h * k_hd, k_tok])

    table = torch.tensor(rows, dtype=torch.int64, device=device)
    _TABLE_CACHE[cache_key] = table
    if len(_TABLE_CACHE) > _MAX_TABLE_CACHE:
        _TABLE_CACHE.popitem(last=False)
    return table


@register_custom_op(mutates_args=[])
def fused_qknorm_rope_scatter(
    q: torch.Tensor,
    k: torch.Tensor,
    head_table: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    eps: float = 1e-6,
    head_dim: int = 0,
    rope_dim: int = 0,
    round_norm_before_rope: bool = False,
    cache_has_full_width: bool = False,
) -> None:
    """Apply QK-RMSNorm + RoPE from ``q``/``k`` and scatter into destinations in ``head_table``."""
    head_dim = head_dim or q.size(-1)
    if not rope_dim:
        cache_width = cos_sin_cache.size(-1)
        rope_dim = cache_width // 2 if cache_has_full_width else cache_width
    module = _jit_qknorm_rope_scatter_module(
        head_dim,
        rope_dim,
        is_neox,
        q.dtype,
        cos_sin_cache.dtype,
        round_norm_before_rope,
        cache_has_full_width,
    )
    module.qknorm_rope_scatter(
        q, k, head_table, q_weight, k_weight, cos_sin_cache, positions, eps
    )
