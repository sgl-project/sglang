# SPDX-License-Identifier: Apache-2.0
"""Direct production wrapper for corrected P2 FlyDSL draft prefix Stage 1 (BS=1..128, gamma in (3,7))."""
import copy
import logging
import os
import torch
from sglang.kernels.ops.attention.m31_prefix import NeonWindowedVerifyMLA, VARIANTS

_ENABLE = os.getenv("M31_V1_DRAFT_PREFIX", "1") != "0"
_SPLIT1 = os.getenv("M31_V17_DRAFT_PREFIX_SPLIT1", "1") != "0"
_LOGGED = set()
logger = logging.getLogger(__name__)


def can_run(op, bs, q, k, v, qo_indptr, kv_indptr, kv_indices,
            k_scale, v_scale, sliding_window_size):
    if not _ENABLE:
        return False
    return bool(
        op.l_ext in (3, 7) and op.l_pad in (4, 8)
        and op.block_h in (8, 16) and op.block_n == 32
        and op.h_q == op.kv_group_num == 16 and op.head_dim == op.v_head_dim == 128
        and k.dtype == v.dtype == torch.float8_e4m3fn and q.dtype == torch.bfloat16
        and q.shape == (bs * op.l_ext, 16, 128)
        and qo_indptr.dtype == torch.int64 and kv_indptr.dtype == torch.int32
        and kv_indices.dtype == torch.int64
        and sliding_window_size == 4095
        and k_scale == 1.0 and v_scale == 1.0
        and not op.has_kv_heads
    )


def try_run_prefix(op, bs, num_splits, q, k, v, qo_indptr, kv_indptr, kv_indices,
                   sm_scale, k_scale, v_scale, sliding_window_size):
    if not can_run(op, bs, q, k, v, qo_indptr, kv_indptr, kv_indices,
                   k_scale, v_scale, sliding_window_size):
        return False
    other = copy.copy(op)
    other.cfg = VARIANTS["prefix16"]
    other.block_h, other.n_head_blocks, other.num_warps, other.prefix_num_stages = 16, 1, 8, 2
    NeonWindowedVerifyMLA._run_prefix_kernel(
        other, bs, num_splits, q, k, v, qo_indptr, kv_indptr, kv_indices,
        sm_scale, k_scale, v_scale, sliding_window_size=sliding_window_size,
    )
    if (bs, op.l_ext, num_splits) not in _LOGGED:
        _LOGGED.add((bs, op.l_ext, num_splits))
        logger.info("M31_V1_DRAFT_PREFIX active bs=%d l_ext=%d splits=%d", bs, op.l_ext, num_splits)
    return True
