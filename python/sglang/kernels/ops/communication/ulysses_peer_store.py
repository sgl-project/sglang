# SPDX-License-Identifier: Apache-2.0
"""Two-rank Ulysses: fuse the layout change with stores to both receivers."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def load_ulysses_peer_fence():
    return load_jit(
        "ulysses_peer_fence_hip",
        cuda_files=["distributed/ulysses_peer_fence_hip.cuh"],
        cuda_wrappers=[
            ("ticks_per_ms", "ulysses_peer::ticks_per_ms"),
            ("fence", "ulysses_peer::fence"),
        ],
    )


@triton.jit
def _ulysses_push_qkv(
    q,
    k,
    v,
    dst0,
    dst1,
    qs,
    qh,
    ks,
    kh,
    vs,
    vh,
    n,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Adjacent workgroups target opposite ranks. Each sender owns disjoint rows.
    pid = tl.program_id(0)
    dest = pid % 2
    i = (pid // 2) * BLOCK + tl.arange(0, BLOCK)
    row = (i // (H * D)).to(tl.int64)
    head = (i // D) % H + dest * H
    d = i % D
    qv = tl.load(q + row * qs + head * qh + d, i < n)
    kv = tl.load(k + row * ks + head * kh + d, i < n)
    vv = tl.load(v + row * vs + head * vh + d, i < n)
    dst = tl.where(dest == 0, dst0, dst1)
    offset = (i // D) * (3 * D) + d
    tl.store(dst + offset, qv, i < n)
    tl.store(dst + offset + D, kv, i < n)
    tl.store(dst + offset + 2 * D, vv, i < n)


@triton.jit
def _ulysses_push_output(
    x, dst0, dst1, rank, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    dest = pid % 2
    i = (pid // 2) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + dest * n + i, i < n)
    # Interleave the senders' head shards in the receiver's final row layout.
    j = (i // WIDTH * 2 + rank) * WIDTH + i % WIDTH
    dst = tl.where(dest == 0, dst0, dst1)
    tl.store(dst + j, value, i < n)


def ulysses_push_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dst0: torch.Tensor,
    dst1: torch.Tensor,
) -> None:
    """Pack [1, S, 2H, D] inputs into the sender's [S, H, 3D] slot on each rank."""
    n = q.numel() // 2
    block = 512
    _ulysses_push_qkv[(2 * triton.cdiv(n, block),)](
        q,
        k,
        v,
        dst0,
        dst1,
        *q.stride()[1:3],
        *k.stride()[1:3],
        *v.stride()[1:3],
        n,
        q.shape[2] // 2,
        q.shape[3],
        block,
    )


def ulysses_push_output(
    x: torch.Tensor, dst0: torch.Tensor, dst1: torch.Tensor, rank: int
) -> None:
    """Scatter contiguous [1, 2S, H, D] into rank's heads of each [1, S, 2H, D]."""
    n = x.numel() // 2
    block = 512
    _ulysses_push_output[(2 * triton.cdiv(n, block),)](
        x,
        dst0,
        dst1,
        rank,
        n,
        x.shape[2] * x.shape[3],
        block,
    )
