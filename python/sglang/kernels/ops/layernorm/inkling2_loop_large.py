"""Prefill loop-controller inputs without T-sized FP32 temporaries (SM12x)."""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.layernorm.inkling2_norm_ctrl_sm120 import (
    NORM_CTRL_GATE_RANK,
    NORM_CTRL_HIDDEN_SIZE,
    NORM_CTRL_LOOP_MAX_TOKENS,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

LOOP_LARGE_CHUNK = 256
LOOP_LARGE_MAX_TOKENS = 1 << 20
# cat BF16 [nq, C, 2D] + mix FP32 [nq, C, D] + down partials + mix weights.
_SCRATCH_BYTES_PER_STREAM_TOKEN = (
    8 * NORM_CTRL_HIDDEN_SIZE + 4 * 5 * NORM_CTRL_GATE_RANK + 64
)


def _require_sm12x() -> None:
    if not current_arch().is_sm(12):
        raise RuntimeError("inkling2_loop_large requires NVIDIA SM12x")


@cache_once
def _module():
    _require_sm12x()
    return load_jit(
        "inkling2_loop_large_sm120",
        cuda_files=["inkling2/loop_large_sm120.cuh"],
        cuda_wrappers=[
            (
                "loop_large_ctrl_rmsnorm",
                "inkling2_norm_ctrl_sm120::loop_large_ctrl_rmsnorm",
            )
        ],
    )


def _blocks_ok(blocks, partial) -> bool:
    return all(
        b.is_cuda
        and b.dtype == torch.bfloat16
        and b.device == partial.device
        and b.shape == partial.shape
        for b in blocks
    )


def can_use_loop_large_sm120(
    blocks,
    partial,
    prev_blocks,
    dest_q,
    cross_q,
    ctrl_weights,
    norm_w,
    gate_rank,
    *,
    normalize_values,
    addend=None,
):
    if (
        not normalize_values
        or ctrl_weights is None
        or norm_w is None
        or dest_q is None
        or cross_q is None
        or not partial.is_cuda
        or partial.dtype != torch.bfloat16
        or partial.ndim != 2
        or not (NORM_CTRL_LOOP_MAX_TOKENS < partial.shape[0] <= LOOP_LARGE_MAX_TOKENS)
        or partial.shape[1] != NORM_CTRL_HIDDEN_SIZE
        or gate_rank != NORM_CTRL_GATE_RANK
        or not (1 <= len(blocks) <= 4)
        or len(prev_blocks) != 2
        or not _blocks_ok(blocks, partial)
        or not _blocks_ok(prev_blocks, partial)
        or (
            addend is not None
            and (
                not addend.is_cuda
                or addend.dtype != torch.bfloat16
                or addend.device != partial.device
                or addend.shape != partial.shape
            )
        )
        or not dest_q.is_cuda
        or dest_q.dtype != torch.float32
        or dest_q.device != partial.device
        or dest_q.ndim not in (1, 2)
        or dest_q.shape[-1] != NORM_CTRL_HIDDEN_SIZE
        or not cross_q.is_cuda
        or cross_q.dtype != torch.float32
        or cross_q.device != partial.device
        or cross_q.ndim != 2
        or cross_q.shape[-1] != NORM_CTRL_HIDDEN_SIZE
        or not (1 <= cross_q.shape[0] <= 3)
        or not norm_w.is_cuda
        or norm_w.dtype != torch.bfloat16
        or norm_w.device != partial.device
        or norm_w.ndim not in (1, 2)
        or norm_w.shape[-1] != NORM_CTRL_HIDDEN_SIZE
        or not all(
            w.is_cuda and w.dtype == torch.bfloat16 and w.device == partial.device
            for w in ctrl_weights
        )
        or not current_arch().is_sm(12)
        or is_batch_invariant_mode_enabled()
    ):
        return False
    nq = cross_q.shape[0]
    nd = 1 if dest_q.ndim == 1 else dest_q.shape[0]
    nn = 1 if norm_w.ndim == 1 else norm_w.shape[0]
    down, gain, forget = ctrl_weights
    return (
        nd in (1, nq)
        and nn in (1, nq)
        and down.shape[0] == gain.shape[0] == forget.shape[0] == nq
        and down.shape[1:] == (NORM_CTRL_GATE_RANK, 2 * NORM_CTRL_HIDDEN_SIZE)
        and gain.shape[1:] == (NORM_CTRL_HIDDEN_SIZE, NORM_CTRL_GATE_RANK)
        and forget.shape == gain.shape
    )


def loop_large_ctrl_rmsnorm(
    blocks,
    partial,
    addend,
    dest_q,
    prev_blocks,
    cross_q,
    weights,
    norm_w,
    *,
    eps=1e-6,
    norm_eps=1e-6,
    chunk=None,
):
    """BF16 [streams, T, width] RMSNorm(controller(attn_res(blocks..., partial+addend),
    attn_res(prev_blocks))) computed chunk by chunk."""
    down, gain, forget = weights
    dest_q = dest_q.unsqueeze(0) if dest_q.ndim == 1 else dest_q
    dest_q = dest_q.contiguous()
    cross_q = cross_q.contiguous()
    norm_w = norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w
    norm_w = norm_w.contiguous()
    nq = cross_q.shape[0]
    tokens, width = partial.shape
    chunk = min(chunk or LOOP_LARGE_CHUNK, -(-tokens // 32) * 32)
    if chunk % 32:
        chunk = -(-chunk // 32) * 32
    blocks_c = [x.contiguous() for x in blocks] + [None] * (4 - len(blocks))
    prev0, prev1 = prev_blocks[0].contiguous(), prev_blocks[1].contiguous()
    down, gain, forget = down.contiguous(), gain.contiguous(), forget.contiguous()
    partial_c = partial.contiguous()
    addend_c = addend.contiguous() if addend is not None else None
    dev = partial_c.device
    scratch = torch.empty(
        nq * chunk * _SCRATCH_BYTES_PER_STREAM_TOKEN + 256,
        dtype=torch.uint8,
        device=dev,
    )
    off = -scratch.data_ptr() % 256
    out = torch.empty((nq, tokens, width), dtype=torch.bfloat16, device=dev)
    if tokens:
        _module().loop_large_ctrl_rmsnorm(
            *blocks_c,
            partial_c,
            addend_c,
            dest_q,
            prev0,
            prev1,
            cross_q,
            down,
            gain,
            forget,
            norm_w,
            scratch[off:],
            out,
            chunk,
            float(eps),
            float(norm_eps),
        )
    return out
