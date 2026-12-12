"""Shared pieces of the fused split-K projections of ROCm Muse Spark (gfx950): one launch that computes a small-M
``x @ W.T`` as split-K partials and runs the consumer's epilogue in the program that finishes each tile.

* ``triton_splitk_partial``: one program's split-K partial with ``_dense_partial``'s ``tl.dot`` loop (same bits).
* ``use_tlx_loop``: whether the fused kernels compile the TLX main loop (``tlx_splitk.tlx_splitk_partial``, direct-to-LDS
  loads) or ``triton_splitk_partial``, from ``SGLANG_USE_TLX_SPLITK_LOOP``. Both give the same bits, so the switch is a
  pure A/B of the two loops.
* Handoff between the programs of a tile: partials are stored write-through (``.wt``); each thread waits for its
  stores (``wait_stores``) before the workgroup barrier and the tile's ticket, a device-scope atomic, which the hardware
  performs past every XCD's L2; the program that finishes the tile reads the partials with ``.cv``. No L2 writeback or
  invalidate is needed (an agent-scope ``buffer_wbl2`` per thread made the kernel 5x slower).
* ``tile_counters``: the zeroed int32 tickets, one buffer per (device, stream), which the kernels reset after use.
"""

import functools

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils.tlx_runtime import tlx_missing
from sglang.srt.environ import envs


@triton.jit
def triton_splitk_partial(
    X,
    W,
    rows,
    cols,
    k0,
    M: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    KT: tl.constexpr,
    CACHE: tl.constexpr,
):
    """FP32 ``[BM, BN]`` partial of ``X [M, K] @ W[N, K].T`` over ``KT`` K tiles from ``k0`` (``_dense_partial``'s
    loop; ``num_stages`` software-pipelines it)."""
    k = k0 + tl.arange(0, BK)
    ap = X + rows[:, None] * K + k[None, :]
    bp = W + cols[None, :] * K + k[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(KT):
        a = tl.load(ap, rows[:, None] < M, other=0)
        b = tl.load(bp, cache_modifier=CACHE)
        acc = tl.dot(a, b, acc)
        ap += BK
        bp += BK
    return acc


@triton.jit
def wait_stores(anchor):
    """``s_waitcnt vmcnt(0)``: this thread's (write-through) stores have completed, so they are visible past L2."""
    return tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)",
        "=v,v,~{memory}",
        [anchor],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@functools.cache
def tlx_available() -> bool:
    try:
        from sglang.kernels.ops.gemm import tlx_splitk  # noqa: F401
    except ImportError as e:
        if not tlx_missing(e):
            raise
        return False
    return True


def use_tlx_loop() -> bool:
    """``SGLANG_USE_TLX_SPLITK_LOOP``, unless this Triton has no TLX."""
    return envs.SGLANG_USE_TLX_SPLITK_LOOP.get() and tlx_available()


def lds_bases(bm: int, bn: int, bk: int):
    """The TLX loop's LDS layout bases (hashable constexprs); placeholders for the Triton loop."""
    if not tlx_available():
        return (), ()
    from sglang.kernels.ops.gemm.tlx_splitk import lds_bases as bases

    return bases(bm, bn, bk)


@functools.cache
def fused_splitk_supported(device_index: int) -> bool:
    """gfx950 only: the handoff relies on gfx9 ``s_waitcnt vmcnt`` and its sc0 / sc1 write-through semantics. At least
    32 CUs, so the few programs that wait in the router front always leave room for the programs they wait for."""
    props = torch.cuda.get_device_properties(device_index)
    return "gfx950" in props.gcnArchName and props.multi_processor_count >= 32


def fused_splitk_enabled(x: torch.Tensor) -> bool:
    return (
        envs.SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK.get()
        and x.is_cuda
        and torch.version.hip is not None
        and fused_splitk_supported(
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
    )


_counters: dict = {}


def tile_counters(device: torch.device, count: int) -> torch.Tensor:
    """At least ``count`` zeroed int32 tickets for launches on the current stream of ``device``. The kernels leave
    them zeroed, so graph replays reuse them; a separate buffer per stream keeps concurrent streams apart."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    buf = _counters.get(key)
    if buf is None or buf.numel() < count:
        buf = torch.zeros(max(count, 256), device=device, dtype=torch.int32)
        _counters[key] = buf
    return buf
