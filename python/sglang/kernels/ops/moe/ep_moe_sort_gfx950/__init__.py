"""Fuse gfx950 expert-parallel sorting, MoE buffer clearing and optional FP8 quantization."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from functools import cache

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    hip_version,
    hipcc_path,
)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ep_moe_sort.hip")
NLOC_MAX = 64  # local experts
NMASK_MAX = 512  # expert_mask entries
MAX_PAIRS = 2048  # tokens * topk
THREADS = 512  # block size, SORT_THREADS in ep_moe_sort.hip
logger = logging.getLogger(__name__)


class SortArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in (
                "ids",
                "wts",
                "emask",
                "sorted_ids",
                "sorted_w",
                "sorted_eids",
                "num_valid",
                "moe_buf",
                "x",
                "xq",
                "xs",
                "dp_counts",
            )
        ]
        + [
            (n, ctypes.c_int32)
            for n in (
                "tok",
                "topk",
                "nmask",
                "bm",
                "dim",
                "zero_blocks",
                "dp_max_len",
                "pad_",
            )
        ]
        + [("buf_vec16", ctypes.c_int64)]
    )


assert ctypes.sizeof(SortArgs) == 136  # static_assert in ep_moe_sort.hip


@cache
def _kernel():
    hip = current_arch().hip
    if (
        hip is None
        or hip.gcn_arch != "gfx950"
        or hip_version() < (7, 2, 0)
        or not os.path.exists(hipcc_path())
    ):
        return None
    try:
        return HipKernel(
            build_gfx950_module(_SRC, "sglang_ep_moe_sort_"), "ep_moe_sort"
        )
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        logger.warning(
            "EP sort build failed, keeping AITER sort: %s", detail.strip()[-400:]
        )
        return None


def _local_count(expert_mask):
    # The static layer mask owns the count. A reload can reuse its storage address.
    count = getattr(expert_mask, "_sglang_ep_local_count", None)
    if count is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        count = int(expert_mask.sum().item())
        expert_mask._sglang_ep_local_count = count
    return count


def ep_moe_sort_supported(topk_ids, topk_weights, expert_mask, block_size) -> bool:
    if expert_mask is None:
        return False
    if (
        topk_ids.dim() != 2
        or topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
        or topk_weights.dtype != torch.float32
        or not topk_weights.is_contiguous()
        or topk_weights.shape != topk_ids.shape
        or expert_mask.dtype != torch.int32
        or expert_mask.dim() != 1
        or not expert_mask.is_contiguous()
        or expert_mask.numel() > NMASK_MAX
        or not 1 <= topk_ids.numel() <= MAX_PAIRS
        or topk_ids.shape[1] > 255
        or not 16 <= int(block_size) <= 256
    ):
        return False
    n = _local_count(expert_mask)
    return n is not None and n <= NLOC_MAX and _kernel() is not None


def ep_moe_sort(
    topk_ids,
    topk_weights,
    expert_mask,
    block_size,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    x=None,
    dp_pad=None,
):
    """Fill aiter's sorting outputs and zero moe_buf in one launch. With x (bf16 [tok, dim], dim % 128 == 0) also
    return its per-1x128 e4m3 quant as aiter's per_1x128 quant with transpose_scale=True makes it: (xq [tok, dim],
    scale [tok, dim / 128] whose storage holds [dim / 128][tok]). dp_pad = (counts [dp ranks] int32 on the device,
    max_len): drop the pairs of dp-attention MAX_LEN pad rows, as mask_dp_pad_moe_topk_ids would. Check
    ep_moe_sort_supported() first."""
    tok, topk = topk_ids.shape
    nbytes = moe_buf.numel() * moe_buf.element_size()
    assert nbytes % 16 == 0 and moe_buf.is_contiguous()
    zero_blocks = min((nbytes // 16 + 4 * THREADS - 1) // (4 * THREADS), 64)
    xq = xs = None
    quant_blocks = dim = 0
    if x is not None:
        dim = x.shape[1]
        xq = torch.empty(tok, dim, dtype=torch.float8_e4m3fn, device=x.device)
        xs = torch.empty(tok, dim // 128, dtype=torch.float32, device=x.device)
        groups_per_block = THREADS // 16  # 16 lanes per 128-value group
        quant_blocks = (tok * (dim // 128) + groups_per_block - 1) // groups_per_block
    args = SortArgs(
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        expert_mask.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_weights.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        moe_buf.data_ptr(),
        0 if x is None else x.data_ptr(),
        0 if xq is None else xq.data_ptr(),
        0 if xs is None else xs.data_ptr(),
        0 if dp_pad is None else dp_pad[0].data_ptr(),
        tok,
        topk,
        expert_mask.numel(),
        int(block_size),
        dim,
        zero_blocks,
        0 if dp_pad is None else int(dp_pad[1]),
        0,
        nbytes // 16,
    )
    _kernel().launch(
        1 + zero_blocks + quant_blocks,
        args,
        torch.cuda.current_stream().cuda_stream,
        block=THREADS,
    )
    return None if x is None else (xq, xs)
