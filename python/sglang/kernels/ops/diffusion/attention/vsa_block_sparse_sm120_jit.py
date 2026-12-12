# SPDX-License-Identifier: Apache-2.0
"""ClusterVSA forward for SM120 and H3's 64-token KV index lists.

Contiguous BF16 Q/K/V and output have shape [B, H, N * 64, 128] and require
16-byte alignment. The kernel accumulates in FP32, rounds probabilities to
BF16 for the value product and zeros padded queries and fully masked rows.
Tests compare (B, H, N) = (2, 3, 7) and (1, 2, 193) against masked FP32
attention with atol=rtol=0.02 and check the zero rows exactly.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)


@cache_once
def _module() -> Module:
    return load_jit(
        "vsa_block_sparse_sm120",
        cuda_files=["diffusion/vsa_block_sparse_sm120.cuh"],
        cuda_wrappers=[("vsa_block_sparse_sm120", "VsaBlockSparseSm120Kernel::run")],
    )


@cache_once
def can_use_vsa_block_sparse_sm120(
    device_index: int, dtype: torch.dtype, head_dim: int
) -> bool:
    if torch.version.hip is not None or dtype != torch.bfloat16 or head_dim != 128:
        return False
    if torch.cuda.get_device_capability(device_index) != (12, 0):
        return False
    try:
        _module()
    except Exception as e:
        logger.warning("Could not load SM120 ClusterVSA, using Triton: %s", e)
        return False
    return True


@register_custom_op(mutates_args=["out"])
def vsa_block_sparse_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q2k_idx: torch.Tensor,
    q2k_num: torch.Tensor,
    block_sizes: torch.Tensor,
    out: torch.Tensor,
    num_prefix_blocks: int,
) -> None:
    """Attend to the first q2k_num entries of each row, ignoring padded tokens.

    The flattened index lists have one row per (batch, head, query block).
    H3 puts dense prefix queries first, counted in physical 64-token blocks.
    """
    _module().vsa_block_sparse_sm120(
        q, k, v, q2k_idx, q2k_num, block_sizes, out, num_prefix_blocks
    )
