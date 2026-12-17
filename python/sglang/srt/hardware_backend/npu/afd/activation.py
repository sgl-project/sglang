"""A3 per-row W8A8 SwiGLU with V4 clipping and round-to-nearest via floor."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _clipped_quant(
    X,
    Counts,
    Q,
    S,
    Limit,
    R: tl.constexpr,
    W: tl.constexpr,
    E: tl.constexpr,
    EC: tl.constexpr,
):
    # One vector core owns a sequence of complete rows. Counts and the
    # gate/up intermediates stay on device, even when replaying an NPU graph.
    core = tl.program_id(0)
    cores = tl.num_programs(0)
    e = tl.arange(0, EC)
    sizes = tl.load(Counts + e, mask=e < E, other=0).to(tl.int32)
    n = tl.minimum(tl.sum(sizes, 0), R)
    col = tl.arange(0, W)
    for i in range(core, n, cores):
        row = X + 2 * i * W + col
        gate = tl.minimum(tl.load(row).to(tl.float32), Limit)
        up = tl.maximum(tl.minimum(tl.load(row + W).to(tl.float32), Limit), -Limit)
        y = (gate / (1.0 + tl.exp(-gate))) * up
        # torch-npu implements division by the scalar 127 as FP32
        # reciprocal multiplication. A vector divide here changes
        # scale rounding and can move INT8 values across a half-step.
        scale = tl.maximum(tl.max(tl.abs(y), 0) * (1.0 / 127.0), 1e-30)
        q = tl.floor(y / scale + 0.5)
        tl.store(Q + i * W + col, tl.maximum(-128.0, tl.minimum(127.0, q)).to(tl.int8))
        tl.store(S + i, scale)
    # The projection leaves padded rows uninitialized. Clear them in
    # contiguous blocks rather than repeating one store per row.
    block: tl.constexpr = 8
    offsets = tl.arange(0, block * W)
    scales = tl.arange(0, block)
    for i in range(n + core * block, R, cores * block):
        tl.store(Q + i * W + offsets, 0, mask=offsets < (R - i) * W)
        tl.store(S + i + scales, 1e-30, mask=scales < R - i)


@lru_cache(maxsize=8)
def _report_layout(rows, experts):
    print(f"AFD fused W8A8 SwiGLU: capacity={rows}, experts={experts}", flush=True)


def clipped_swiglu_quant(x, limit, counts):
    from sglang.srt.hardware_backend.npu.moe.activation import _clipped_swiglu_quant

    # Only the contiguous Flash W8A8 projection is qualified. Other models
    # and layouts retain the same implementation as native SGLang.
    if (
        x.ndim != 2
        or x.shape[1] != 4096
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or counts.ndim != 1
        or not 0 < counts.numel() <= 256
        or not counts.is_contiguous()
        or counts.dtype not in (torch.int32, torch.int64)
    ):
        return _clipped_swiglu_quant(x, limit, counts)
    rows, width2 = x.shape
    width = width2 // 2
    out = torch.empty((rows, width), device=x.device, dtype=torch.int8)
    scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    if rows:
        _report_layout(rows, counts.numel())
        cores = torch.npu.get_device_properties(x.device).vector_core_num
        _clipped_quant[(min(cores, rows),)](
            x,
            counts,
            out,
            scale,
            float(limit),
            rows,
            width,
            counts.numel(),
            triton.next_power_of_2(counts.numel()),
        )
    return out, scale
