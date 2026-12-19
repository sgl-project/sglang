"""GLM-5.3 native MXFP4 KV-cache sparse MLA attention, HIP kernels for gfx950.

The kernels read the 400-byte ``mxfp4_ds_mla`` rows directly through three strided
views: packed E2M1 payload, E8M0 block32 scales and the BF16 RoPE. Q is quantized
to two residual e4m3 terms inside the kernel, so no query workspace, no cache-wide
dequant workspace and no FP8 mirror exist.

Prefill and decode use separate kernels (see
``kernels/jit/csrc/dsa_gfx950/mxfp4_sparse_mla.cuh``). The
caller states the role: ``role="decode"`` (target decode and NextN draft decode,
which pass a flat index stream plus indptr) only ever launches decode kernels and
``role="prefill"`` (prefill, target verify and draft extend) only ever launches
prefill kernels.

* ``KERNEL_PREFILL`` (0): prefill. Unsplit chunks run ``glm53_mx_prefill_long``
  (single K/V buffer, 4 blocks/CU); small prefill batches run the 4-wave split-K
  ``glm53_mx_prefill`` (LDS-DMA double buffer) with a separate merge kernel.
* ``KERNEL_DECODE`` (1): decode kernel, one query per block and the
  query's key blocks split over ``splits`` blocks; every split trims to its
  last valid 64-key block.

``select_glm53_mxfp4_hip_plan`` picks (kernel, splits) per query count. The
table comes from MI350X/MI355X measurements at topk 2048 with 16 local heads.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.mxfp4_glm53_validate import (
    require_gfx950_rocm,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

KERNEL_PREFILL = 0
KERNEL_DECODE = 1


# Blocks resident per split-kernel wave on MI355: 2 blocks/CU x 256 CUs.
_RESIDENT_BLOCKS = 512
# Split partial rows owned by one workspace (query x split).
_SPLIT_ROWS = 2048


@cache_once
def _module() -> Module:
    return load_jit(
        "dsa_gfx950_mxfp4_sparse_mla",
        cuda_files=["dsa_gfx950/mxfp4_sparse_mla.cuh"],
        cuda_wrappers=[("attention", "GLM53MXFP4SparseMLAKernel::run")],
        extra_cuda_cflags=["-O3"],
    )


def _choose_split(n: int, topk: int) -> int:
    nb = topk // 64
    s = 1
    while n * s < 384 and s * 2 <= min(16, nb) and nb % (s * 2) == 0:
        s *= 2
    return s


def select_glm53_mxfp4_hip_plan(
    num_queries: int, topk: int, role: str = "prefill"
) -> tuple[int, int]:
    """Return (kernel, splits) for ``num_queries`` rows of ``topk`` indices.

    ``role`` is ``"decode"`` or ``"prefill"``; the split counts are shared, the
    kernel is the one that belongs to the role.
    """
    if role not in ("decode", "prefill"):
        raise ValueError(f"unknown GLM-5.3 MXFP4 attention role {role!r}")
    if num_queries <= 0:
        raise ValueError("num_queries must be positive")
    if topk < 64 or topk > 2048 or topk % 64:
        raise ValueError("topk must be a multiple of 64 in [64, 2048]")
    kernel, splits = _select_splits(int(num_queries), topk)
    if role == "decode" and splits > 1:
        return KERNEL_DECODE, splits
    if role == "decode":
        # Unsplit decode rows (very large decode batches) still run a decode kernel.
        return KERNEL_DECODE, 1
    return KERNEL_PREFILL, splits


def _select_splits(n: int, topk: int) -> tuple[int, int]:
    nb = topk // 64
    if nb != 32:
        return KERNEL_PREFILL, _choose_split(n, topk)
    # MI355X sweep over splits {4..32} at topk=2048: split-16 is best for
    # n <= 16, split-8 for 16 < n <= 64. Past 64 rows split-8 spills into a
    # second resident wave (n72: 576 blocks > 512), so n <= 255 takes the
    # one-wave 512 // n below (n72 -> split-7).
    if n <= 16:
        return KERNEL_PREFILL, 16
    if n <= 64:
        return KERNEL_PREFILL, 8
    if 170 < n < 200:
        return KERNEL_PREFILL, 4
    if n <= 255:
        return KERNEL_PREFILL, max(1, min(16, _RESIDENT_BLOCKS // n))
    best, best_s = None, 1
    for s in (1, 2, 3, 4):
        if s > 1 and n * s > _SPLIT_ROWS:
            break
        cost = -(-n * s // _RESIDENT_BLOCKS) * (nb / s + 2.0)
        if best is None or cost < best:
            best, best_s = cost, s
    return KERNEL_PREFILL, best_s


class GLM53MXFP4HipWorkspace:
    """Caller-owned split partials and statistics.

    Allocate before graph capture. Every call writes only its active prefix,
    so captured replays reuse the same addresses.
    """

    def __init__(self, *, device, split_rows: int = _SPLIT_ROWS):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "allocate the GLM-5.3 MXFP4 HIP workspace before capture"
            )
        self.device = device
        self.partials = torch.empty(
            (split_rows, 16, 512), dtype=torch.bfloat16, device=device
        )
        self.statistics = torch.empty(
            (split_rows, 16, 2), dtype=torch.float32, device=device
        )
        self.no_sink = torch.empty((0,), dtype=torch.float32, device=device)

    @property
    def allocated_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size() for t in (self.partials, self.statistics)
        )


def _check(q, q_rope, payload, scales, rope, indices, out, sink):
    if q.ndim != 3 or q.shape[1:] != (16, 512) or q.dtype != torch.bfloat16:
        raise ValueError("GLM-5.3 MXFP4 HIP attention needs BF16 [N,16,512] query")
    n = q.shape[0]
    if q_rope.shape != (n, 16, 64) or q_rope.dtype != torch.bfloat16:
        raise ValueError("GLM-5.3 MXFP4 HIP attention needs BF16 [N,16,64] rope query")
    if out.shape != (n, 16, 512) or out.dtype != torch.bfloat16:
        raise ValueError("GLM-5.3 MXFP4 HIP attention needs BF16 [N,16,512] output")
    if (
        payload.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or payload.ndim != 2
        or payload.shape[0] <= 0
        or payload.shape[1] != 256
        or scales.shape != (payload.shape[0], 16)
        or rope.shape != (payload.shape[0], 64)
        or rope.dtype != torch.bfloat16
    ):
        raise ValueError("invalid packed GLM-5.3 MXFP4 KV layout")
    if indices.dtype != torch.int32 or indices.ndim != 2 or indices.shape[0] != n:
        raise ValueError("GLM-5.3 MXFP4 HIP attention needs int32 [N, topk] indices")
    if indices.shape[1] < 64 or indices.shape[1] % 64 or indices.shape[1] > 2048:
        raise ValueError("topk must be a multiple of 64 in [64, 2048]")
    if (
        any(t.stride(-1) != 1 for t in (q, q_rope, out, payload, scales, rope, indices))
        or payload.stride(0) % 16
        or scales.stride(0) % 16
        or rope.stride(0) % 8
        or q.stride(1) % 8
        or q.stride(0) % 8
        or q_rope.stride(0) % 8
        or q_rope.stride(1) % 8
        or out.stride(1) % 8
        or out.stride(0) % 8
    ):
        raise ValueError("GLM-5.3 MXFP4 HIP attention needs 16-byte aligned rows")
    if sink is not None and (
        sink.shape != (16,) or sink.dtype != torch.float32 or sink.stride(-1) != 1
    ):
        raise ValueError("attention sink must be contiguous float32 [16]")
    tensors = (q, q_rope, out, payload, scales, rope, indices) + (
        (sink,) if sink is not None else ()
    )
    if any(t.device != q.device for t in tensors):
        raise ValueError("operands must share one device")


def glm53_mxfp4_hip_attention(
    q: torch.Tensor,
    q_rope: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    rope: torch.Tensor,
    indices: torch.Tensor,
    *,
    out: torch.Tensor,
    softmax_scale: float,
    workspace: GLM53MXFP4HipWorkspace,
    sink: torch.Tensor | None = None,
    plan: tuple[int, int] | None = None,
    role: str = "prefill",
) -> torch.Tensor:
    """Sparse MLA attention over a packed MXFP4 NoPE cache plus BF16 RoPE cache.

    ``indices`` holds physical slot ids, ``-1`` (or any id outside the cache)
    marks padding. Rows with no valid key produce zeros (or the sink-only
    result when ``sink`` is set).
    """
    _check(q, q_rope, payload, scales, rope, indices, out, sink)
    n, topk = q.shape[0], indices.shape[1]
    if n == 0:
        return out
    if role not in ("decode", "prefill"):
        raise ValueError(f"unknown GLM-5.3 MXFP4 attention role {role!r}")
    if not math.isfinite(float(softmax_scale)) or float(softmax_scale) <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    kernel, splits = (
        plan if plan is not None else select_glm53_mxfp4_hip_plan(n, topk, role)
    )
    if (
        kernel not in (KERNEL_PREFILL, KERNEL_DECODE)
        or splits < 1
        or (kernel == KERNEL_DECODE) != (role == "decode")
    ):
        raise ValueError(f"plan {(kernel, splits)} does not serve role {role!r}")
    splits = max(1, min(splits, topk // 64))
    if splits > 1 and workspace.partials.shape[0] < n * splits:
        splits = max(1, workspace.partials.shape[0] // n)
    if workspace.device != q.device:
        raise ValueError("workspace and query must share one device")
    require_gfx950_rocm(q.device, phase=role)
    _module().attention(
        q,
        q_rope,
        payload,
        scales,
        rope,
        indices,
        sink if sink is not None else workspace.no_sink,
        out,
        float(softmax_scale),
        int(kernel),
        int(splits),
        workspace.partials,
        workspace.statistics,
    )
    return out


_WORKSPACES: dict = {}


def glm53_hip_workspace(device) -> GLM53MXFP4HipWorkspace:
    """Shared per-device scratch for the HIP kernels; allocate before graph capture."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    ws = _WORKSPACES.get(device)
    if ws is None:
        ws = GLM53MXFP4HipWorkspace(device=device)
        _WORKSPACES[device] = ws
    return ws


def glm53_mxfp4_sparse_mla(
    q: torch.Tensor,
    q_rope: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    rope: torch.Tensor,
    indices: torch.Tensor,
    *,
    out: torch.Tensor,
    softmax_scale: float,
    role: str,
    sink: torch.Tensor | None = None,
    plan: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Serving entry point for TP4 (16 local heads) and TP2 (32 local heads).

    The kernels are written for 16-head groups, so 32 heads run as two strided
    16-head halves that write their outputs in place.
    """
    if q.ndim != 3 or q.shape[1] not in (16, 32):
        raise ValueError(
            "GLM-5.3 MXFP4 sparse MLA requires BF16 [N, 16 or 32, 512] query"
        )
    ws = glm53_hip_workspace(q.device)
    kernel, splits = (
        plan
        if plan is not None
        else select_glm53_mxfp4_hip_plan(
            q.shape[0], indices.shape[1], role
        )
    )
    if q.shape[1] == 16:
        return glm53_mxfp4_hip_attention(
            q,
            q_rope,
            payload,
            scales,
            rope,
            indices,
            out=out,
            softmax_scale=softmax_scale,
            workspace=ws,
            sink=sink,
            role=role,
            plan=(kernel, splits),
        )
    for h0 in (0, 16):
        glm53_mxfp4_hip_attention(
            q[:, h0 : h0 + 16],
            q_rope[:, h0 : h0 + 16],
            payload,
            scales,
            rope,
            indices,
            out=out[:, h0 : h0 + 16],
            softmax_scale=softmax_scale,
            workspace=ws,
            sink=None if sink is None else sink[h0 : h0 + 16].contiguous(),
            role=role,
            plan=(kernel, splits),
        )
    return out
