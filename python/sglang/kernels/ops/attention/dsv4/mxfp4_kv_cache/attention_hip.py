"""HIP gfx950 kernels for the DeepSeek-V4.1 native MXFP4 KV rows.

QK reads the packed E2M1 payload and UE8M0 block-32 scales directly; PV
transposes the 4-bit V in LDS and decodes it with the exact per-key scale.
Prefill and decode are separate kernels in ``deepseek_v4/mxfp4_attention.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

from ..utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        make_name("mxfp4_attention"),
        cuda_files=["deepseek_v4/mxfp4_attention.cuh"],
        cuda_wrappers=[
            ("prefill", "DSV41MXFP4AttentionKernel::prefill"),
            ("decode", "DSV41MXFP4AttentionKernel::decode"),
        ],
    )


# Short prefill chunks with a compressed stream (e.g. a 128-token continuation
# after a prefix-cache hit) split the sparse window until the row x head-tile
# grid reaches this many programs; full 4096-row chunks never split.
_PREFILL_SPLIT_TARGET = 1024
# Decode with a compressed stream splits the window to this many programs.
# Measured on gfx950 decode captures; re-tune when the kernel changes.
_DECODE_SPLIT_TARGET = 384
# SWA-only decode splits only windows of 3+ tiles (the 192-key DSPARK verify
# window), down to one tile per program; a 2-tile window measured slower split.
_DECODE_SWA_SPLIT_TARGET = 192


def _splits(n, h, nk, ne, target):
    tiles = (nk + 63) // 64 + (ne + 63) // 64
    progs = n * ((h + 15) // 16)
    return max(1, min(tiles, -(-target // progs)))


def prefill_splits(n, h, nk, ne):
    if not ne or n * ((h + 15) // 16) >= _PREFILL_SPLIT_TARGET:
        return 1
    return _splits(n, h, nk, ne, _PREFILL_SPLIT_TARGET)


def decode_splits(n, h, nk, ne):
    if ne:
        return _splits(n, h, nk, ne, _DECODE_SPLIT_TARGET)
    tiles = (nk + 63) // 64
    if tiles < 3:
        return 1
    return max(1, min(tiles, _DECODE_SWA_SPLIT_TARGET // (n * ((h + 15) // 16))))


def _run(
    fn,
    *,
    nsplit,
    q,
    cache,
    indices,
    lengths,
    sink,
    extra_cache,
    extra_indices,
    extra_lengths,
    softmax_scale,
    active_rows,
    live_locations,
    live_rows,
    inv_rope,
    out,
):
    has_extra = extra_cache is not None
    if not has_extra:
        extra_cache, extra_indices, extra_lengths = cache, indices, lengths
    freqs, positions = inv_rope if inv_rope is not None else (None, None)
    part = stat = None
    if nsplit > 1:
        rows = q.shape[0] * nsplit * q.shape[1]
        part = torch.empty((rows, 512), device=q.device, dtype=torch.float32)
        stat = torch.empty((rows, 2), device=q.device, dtype=torch.float32)
    fn(
        q,
        cache.raw,
        indices,
        lengths,
        extra_cache.raw,
        extra_indices,
        extra_lengths,
        has_extra,
        sink,
        active_rows.reshape(-1) if active_rows is not None else None,
        live_locations,
        int(live_rows),
        freqs,
        positions,
        out,
        float(softmax_scale),
        nsplit,
        part,
        stat,
    )
    return out


def hip_prefill(q, cache, indices, extra_cache, extra_indices, **kwargs):
    ne = extra_indices.shape[1] if extra_cache is not None else 0
    return _run(
        _module().prefill,
        nsplit=prefill_splits(q.shape[0], q.shape[1], indices.shape[1], ne),
        q=q,
        cache=cache,
        indices=indices,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        **kwargs,
    )


def hip_decode(q, cache, indices, extra_cache, extra_indices, **kwargs):
    ne = extra_indices.shape[1] if extra_cache is not None else 0
    return _run(
        _module().decode,
        nsplit=decode_splits(q.shape[0], q.shape[1], indices.shape[1], ne),
        q=q,
        cache=cache,
        indices=indices,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        **kwargs,
    )
