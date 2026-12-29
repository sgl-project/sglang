"""FastVideo's native Blackwell block-sparse VSA forward (64-token tiles).

A CTA owns two adjacent query tiles, so the tile count must be even. Requires
sm_100a or sm_103a, bf16, head_dim 128 and contiguous [B, H, S, D].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 128


@cache_once
def _module() -> Module:
    arch = current_arch()
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3)):
        raise RuntimeError("vsa_block_sparse_sm100 requires sm_100a or sm_103a")
    return load_jit(
        "vsa_block_sparse_sm100",
        cuda_files=["diffusion/vsa_block_sparse_sm100.cuh"],
        cuda_wrappers=[("vsa_block_sparse_sm100", "VsaBlockSparseSm100Kernel::run")],
        cuda_arch_policy="specific",
    )


def can_use_vsa_block_sparse_sm100(
    device_index: int, dtype: torch.dtype, head_dim: int
) -> bool:
    if dtype != torch.bfloat16 or head_dim != _HEAD_DIM:
        return False
    arch = current_arch()
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3)):
        return False
    _module()
    return True


@register_custom_op(mutates_args=["out"])
def vsa_block_sparse_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_idx: torch.Tensor,
    q2k_num: torch.Tensor,
    block_sizes: torch.Tensor,
    out: torch.Tensor,
    sm_scale: float,
) -> None:
    """``out[b, h, i*64:(i+1)*64]`` = attention of query tile ``i`` over its
    ``q2k_num`` listed key tiles, keys past each tile's ``block_sizes`` masked."""
    _module().vsa_block_sparse_sm100(
        q, k, v, q2k_idx, q2k_num, block_sizes, out, sm_scale
    )
