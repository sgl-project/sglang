# SPDX-License-Identifier: Apache-2.0
"""LingBot Base SM90 top-4 routing over 32 experts.

Match PyTorch CUDA tie ordering and BF16 weights for FP32 logits.
Checked on 51 and 204 tokens, including ties at the selection boundary.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.kernels.jit.utils import device_guard
from sglang.kernels.ops.diffusion.common.lingbot_vla_cuda import require_sm90


@triton.jit
def _select_four(Logits, Bias, Ids, Weights, scale):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    logits = tl.load(Logits + row * 32 + lane)
    p = tl.div_rn(tl.full((32,), 1.0, tl.float32), 1.0 + libdevice.exp(-logits))
    key = p + tl.load(Bias + lane).to(tl.float32)
    # ATen CUDA topk gathers strictly larger values first, then ties in input order.
    sorted_keys = tl.sort(key, descending=True)
    cutoff = tl.max(tl.where(lane == 3, sorted_keys, -float("inf")), 0)
    above = (key > cutoff).to(tl.int32)
    same = (key == cutoff).to(tl.int32)
    rank = tl.where(
        above != 0, tl.cumsum(above, 0), tl.sum(above, 0) + tl.cumsum(same, 0)
    )
    ids = tl.full((32,), 0, tl.int32)
    for j in tl.static_range(4):
        ix = tl.sum(tl.where((rank == j + 1) & (key >= cutoff), lane, 0), 0)
        ids = tl.where(lane == j, ix, ids)
    # The final four entries are sorted by a padded warp network, including ties.
    value = tl.where(lane < 4, tl.gather(key, ids, 0), -float("inf"))
    for stage in tl.static_range(1, 6):
        for step in tl.static_range(stage):
            stride = 1 << (stage - step - 1)
            peer = tl.gather(value, lane ^ stride, 0)
            other = tl.gather(ids, lane ^ stride, 0)
            cmp = tl.where((lane & stride) != 0, peer > value, value > peer)
            swap = cmp != ((lane & (1 << stage)) == 0)
            value = tl.where(swap, peer, value)
            ids = tl.where(swap, other, ids)
    score = tl.gather(p, ids, 0)
    pair = score + tl.gather(score, lane ^ 1, 0)
    total = pair + tl.gather(pair, lane ^ 2, 0)
    tl.store(Ids + row * 4 + lane, ids, lane < 4)
    tl.store(
        Weights + row * 4 + lane, tl.div_rn(score, total + 1.0e-20) * scale, lane < 4
    )


def lingbot_vla_sm90_router(
    logits: torch.Tensor, bias: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select four experts from contiguous [tokens,32] FP32 gate logits."""
    require_sm90(logits)
    if (
        logits.ndim != 2
        or logits.shape[1] != 32
        or logits.dtype != torch.float32
        or not logits.is_contiguous()
        or bias.shape != (32,)
        or bias.dtype not in (torch.float32, torch.bfloat16)
        or bias.device != logits.device
        or not bias.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 logits and 32 correction biases")
    ids = logits.new_empty((len(logits), 4), dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.bfloat16)
    if len(logits):
        with device_guard(logits):
            _select_four[(len(logits),)](
                logits, bias, ids, weights, float(scale), num_warps=1
            )
    return ids, weights
