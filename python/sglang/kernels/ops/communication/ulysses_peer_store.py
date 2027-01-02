# SPDX-License-Identifier: Apache-2.0
"""Fuse Ulysses relayout with direct stores to each rank's mapped receive slots."""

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
    ptrs,
    rank,
    qs,
    qh,
    ks,
    kh,
    vs,
    vh,
    n,
    WORLD: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    dest = pid % WORLD
    i = (pid // WORLD) * BLOCK + tl.arange(0, BLOCK)
    row = (i // (H * D)).to(tl.int64)
    head = (i // D) % H + dest * H
    d = i % D
    qv = tl.load(q + row * qs + head * qh + d, i < n)
    kv = tl.load(k + row * ks + head * kh + d, i < n)
    vv = tl.load(v + row * vs + head * vh + d, i < n)
    dst = tl.load(ptrs + dest).to(tl.pointer_type(tl.bfloat16))
    dst += rank * n.to(tl.int64) * 3
    offset = (i // D) * (3 * D) + d
    tl.store(dst + offset, qv, i < n)
    tl.store(dst + offset + D, kv, i < n)
    tl.store(dst + offset + 2 * D, vv, i < n)


@triton.jit
def _ulysses_push_output(
    x,
    ptrs,
    rank,
    n,
    WORLD: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    dest = pid % WORLD
    i = (pid // WORLD) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + dest * n + i, i < n)
    # Interleave the senders' head shards in the receiver's final row layout.
    j = (i // WIDTH * WORLD + rank) * WIDTH + i % WIDTH
    dst = tl.load(ptrs + dest).to(tl.pointer_type(tl.bfloat16))
    tl.store(dst + j, value, i < n)


def ulysses_push_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ptrs: torch.Tensor,
    rank: int,
) -> None:
    """Pack [1, S, world*H, D] into one [S, H, 3D] slot per destination."""
    world = ptrs.numel()
    n = q.numel() // world
    block = 512
    _ulysses_push_qkv[(world * triton.cdiv(n, block),)](
        q,
        k,
        v,
        ptrs,
        rank,
        *q.stride()[1:3],
        *k.stride()[1:3],
        *v.stride()[1:3],
        n,
        world,
        q.shape[2] // world,
        q.shape[3],
        block,
    )


def ulysses_push_output(x: torch.Tensor, ptrs: torch.Tensor, rank: int) -> None:
    """Scatter [1, world*S, H, D] into each receiver's [1, S, world*H, D]."""
    world = ptrs.numel()
    n = x.numel() // world
    block = 512
    _ulysses_push_output[(world * triton.cdiv(n, block),)](
        x,
        ptrs,
        rank,
        n,
        world,
        x.shape[2] * x.shape[3],
        block,
    )
