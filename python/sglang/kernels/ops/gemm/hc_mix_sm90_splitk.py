"""HC low-rank mix on SM90 for 33 to 256 rows: speculative verify and decode batches.

``out[m, j] = mean_g(sigmoid(silu(x @ down.T / 4) @ up.T)[m, g, j] * x[m, g, j])`` for four
2048-wide branches of rank 256, in three launches:

- ``_mix_down``: FP32 partials of ``x @ down.T``, one per slice of the 8192 columns
- ``_mix_activate``: adds the slices, then scale and SiLU
- ``_mix_up``: the up projection, sigmoid gate and branch mean, so the [rows, 8192] gate stays in registers

A row rounds the same way in every batch. The columns are cut into 32 chunks whatever the slice
count, and the chunk dots are added pairwise in one fixed tree; a program that owns 2**n
neighbouring chunks computes one subtree of it.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_HIDDEN, _RANK, _WIDTH, _CHUNK = 2048, 256, 8192, 256
_MIN_ROWS, _MAX_ROWS = 33, 256


@triton.jit
def _mix_down(
    x,
    x_desc,
    down,
    down_desc,
    parts,
    rows,
    SLICES: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    piece = tl.program_id(2)
    count: tl.constexpr = 32 // SLICES
    m = m0 + tl.arange(0, BM)
    n = n0 + tl.arange(0, BN)
    keep = m[:, None] < rows
    acc = tl.zeros((BM, BN), tl.float32)
    one = tl.zeros((BM, BN), tl.float32)
    for c in range(0, count):
        k0 = (piece * count + c) * 256
        k = k0 + tl.arange(0, 256)
        if x_desc is not None:
            a = x_desc.load([m0, k0])
        else:
            a = tl.load(x + m[:, None] * 8192 + k[None, :], mask=keep, other=0.0)
        if down_desc is not None:
            b = down_desc.load([n0, k0])
        else:
            b = tl.load(down + n[:, None] * 8192 + k[None, :])
        p = tl.dot(a, tl.trans(b))
        # The second use of `p` stops the compiler from folding this add into the dot,
        # which would accumulate chunk c on top of chunk c - 1.
        acc = tl.where((c & 1) == 1, acc + (one + p), acc)
        one = p
    tl.store(parts + (piece * rows + m[:, None]) * 256 + n[None, :], acc, mask=keep)


@triton.jit
def _mix_activate(parts, hidden, total, SLICES: tl.constexpr, B: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(0) * B + tl.arange(0, B)
    s = tl.arange(0, SLICES)
    v = tl.load(
        parts + s[:, None] * total + i[None, :], mask=i[None, :] < total, other=0.0
    )
    # Sums of exactly two terms: the order cannot depend on the tile layout.
    if SLICES == 16:
        v = tl.sum(tl.reshape(v, (8, 2, B)), axis=1)
    v = tl.sum(tl.reshape(v, (4, 2, B)), axis=1)
    v = tl.sum(tl.reshape(v, (2, 2, B)), axis=1)
    v = tl.sum(v, axis=0) * 0.25
    tl.store(hidden + i, (v * tl.sigmoid(v)).to(tl.bfloat16), mask=i < total)


@triton.jit
def _mix_up(
    hidden,
    up,
    up_desc,
    x,
    out,
    rows,
    BM: tl.constexpr,
    BJ: tl.constexpr,
    LOOP: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    j0 = tl.program_id(1) * BJ
    j = j0 + tl.arange(0, BJ)
    keep = m[:, None] < rows
    if LOOP:
        # One branch at a time in a narrow tile, added pairwise like the wide tile below.
        a = tl.load(
            hidden + m[:, None] * 256 + tl.arange(0, 256)[None, :], mask=keep, other=0.0
        )
        acc = tl.zeros((BM, BJ), tl.float32)
        last = tl.zeros((BM, BJ), tl.float32)
        for g in range(0, 4):
            if up_desc is not None:
                b = up_desc.load([g * 2048 + j0, 0])
            else:
                b = tl.load(
                    up + (g * 2048 + j[:, None]) * 256 + tl.arange(0, 256)[None, :]
                )
            gate = tl.sigmoid(tl.dot(a, tl.trans(b)))
            v = tl.load(
                x + m[:, None] * 8192 + g * 2048 + j[None, :], mask=keep, other=0.0
            )
            cur = gate * v.to(tl.float32)
            acc = tl.where((g & 1) == 1, acc + (last + cur), acc)
            last = cur
        mixed = acc * 0.25
    else:
        g = tl.arange(0, 4)
        n = tl.reshape(g[:, None] * 2048 + j[None, :], (4 * BJ,))
        r = tl.arange(0, 256)
        a = tl.load(hidden + m[:, None] * 256 + r[None, :], mask=keep, other=0.0)
        b = tl.load(up + n[:, None] * 256 + r[None, :])
        acc = tl.dot(a, tl.trans(b))
        v = tl.load(x + m[:, None] * 8192 + n[None, :], mask=keep, other=0.0)
        v = tl.sigmoid(acc) * v.to(tl.float32)
        v = tl.sum(tl.reshape(v, (BM, 2, 2, BJ)), axis=2)
        mixed = tl.sum(v, axis=1) * 0.25
    tl.store(out + m[:, None] * 2048 + j[None, :], mixed.to(tl.bfloat16), mask=keep)


class _Down(NamedTuple):
    slices: int  # 8 or 16
    bm: int
    bn: int
    warps: int
    stages: int
    tma: bool = False


class _Up(NamedTuple):
    bm: int
    bj: int
    loop: bool  # one branch at a time instead of all four in one tile
    warps: int
    stages: int
    tma: bool = False


# (most rows, down, up): the fastest tiles measured on one H200.
_TILES = (
    (64, _Down(16, 64, 32, 4, 3, tma=True), _Up(16, 16, False, 4, 1)),
    (128, _Down(16, 64, 64, 4, 3, tma=True), _Up(64, 32, False, 8, 1)),
    (_MAX_ROWS, _Down(8, 64, 64, 4, 3, tma=True), _Up(64, 32, True, 4, 3, tma=True)),
)


def _tiles(rows: int) -> tuple[_Down, _Up]:
    return next((down, up) for most, down, up in _TILES if rows <= most)


def _descriptor(t: torch.Tensor, block: list[int]):
    # Imported here because the Triton 3.2 that MUSA pins has no such module.
    from triton.tools.tensor_descriptor import TensorDescriptor

    return TensorDescriptor.from_tensor(t, block)


def _launch_down(x: torch.Tensor, down: torch.Tensor, c: _Down) -> torch.Tensor:
    """FP32 partials [slices, rows, 256]."""
    rows = x.shape[0]
    parts = x.new_empty((c.slices, rows, _RANK), dtype=torch.float32)
    _mix_down[(triton.cdiv(rows, c.bm), _RANK // c.bn, c.slices)](
        None if c.tma else x,
        _descriptor(x, [c.bm, _CHUNK]) if c.tma else None,
        None if c.tma else down,
        _descriptor(down, [c.bn, _CHUNK]) if c.tma else None,
        parts,
        rows,
        SLICES=c.slices,
        BM=c.bm,
        BN=c.bn,
        num_warps=c.warps,
        num_stages=c.stages,
        launch_pdl=True,
    )
    return parts


def _launch_activate(parts: torch.Tensor) -> torch.Tensor:
    """BF16 activated low-rank rows [rows, 256]."""
    slices, rows, rank = parts.shape
    hidden = parts.new_empty((rows, rank), dtype=torch.bfloat16)
    total = rows * rank
    _mix_activate[(triton.cdiv(total, 512),)](
        parts,
        hidden,
        total,
        SLICES=slices,
        B=512,
        num_warps=4,
        launch_pdl=True,
    )
    return hidden


def _launch_up(
    hidden: torch.Tensor, up: torch.Tensor, x: torch.Tensor, c: _Up
) -> torch.Tensor:
    rows = x.shape[0]
    out = x.new_empty((rows, _HIDDEN))
    _mix_up[(triton.cdiv(rows, c.bm), _HIDDEN // c.bj)](
        hidden,
        None if c.tma else up,
        _descriptor(up, [c.bj, _RANK]) if c.tma else None,
        x,
        out,
        rows,
        BM=c.bm,
        BJ=c.bj,
        LOOP=c.loop,
        num_warps=c.warps,
        num_stages=c.stages,
        # Fusion would pick different multiply-adds in the two layouts and change bits.
        enable_fp_fusion=False,
        launch_pdl=True,
    )
    return out


def _mix(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor, d: _Down, u: _Up
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    parts = _launch_down(x, down, d)
    hidden = _launch_activate(parts)
    return _launch_up(hidden, up, x, u), hidden, parts


@replay_launches
def _mix_eager(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # A replayed launch rebinds tensors but not the address in a TMA descriptor, so load through
    # pointers here; it can only rebind scratch that is returned.
    d, u = _tiles(x.shape[0])
    return _mix(x, down, up, d._replace(tma=False), u._replace(tma=False))


def can_use_hc_mix_sm90_splitk(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> bool:
    """Whether the operands of a four-branch mix fit this kernel; the caller matches their dtypes."""
    return (
        _MIN_ROWS <= x.shape[0] <= _MAX_ROWS
        and x.dtype == torch.bfloat16
        and x.shape[1] == _WIDTH
        and down.shape == (_RANK, _WIDTH)
        and up.shape == (_WIDTH, _RANK)
        and current_arch().is_sm(9, 0)
        and not torch.compiler.is_compiling()
    )


def hc_mix_sm90_splitk(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return _mix(x, down, up, *_tiles(x.shape[0]))[0]
    return _mix_eager(x, down, up)[0]
