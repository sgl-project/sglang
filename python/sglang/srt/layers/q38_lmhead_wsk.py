"""Warp split-K lm_head for decode rows (SGLANG_Q38_LMHEAD_WSK=1, default off).

For rows <= SGLANG_Q38_LMHEAD_WSK_MAX_ROWS the lm_head GEMM runs as one CuTe DSL warp split-K kernel
(dense_bf16_gemm_warp_splitk: K split across the CTA's warps, reduced in smem, FP32 accumulate, one BF16 rounding)
instead of cuBLAS split-K + its reduce launch. Same dtype, different K order (Q2).

SGLANG_Q38_LMHEAD_WSK_LD=1 also copies the target lm_head weight into one K39 VMM range (first half on LD 0, rest on
LD 1) at load and splits every lm_head GEMM at a 256-aligned N0 into two launches on the per-LD green streams, each
writing its column slice of one logits buffer: warp split-K for decode rows, torch.mm above them (an unsplit GEMM on
LD-placed memory streams one die at a time, so a placed weight never takes it).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_LMHEAD_WSK", "0") == "1"
DIE_LOCAL = ENABLED and os.environ.get("SGLANG_Q38_LMHEAD_WSK_LD", "0") == "1"
MAX_ROWS = int(os.environ.get("SGLANG_Q38_LMHEAD_WSK_MAX_ROWS", "8"))
_TACTIC = tuple(int(v) for v in os.environ.get("SGLANG_Q38_LMHEAD_WSK_TACTIC", "32,8,128,4,2").split(","))
_PDL = os.environ.get("SGLANG_Q38_LMHEAD_WSK_PDL", "1") == "1"
_split: dict[int, int] = {}  # data_ptr of a placed weight -> N0
_keep: list = []
_logged: set = set()


def place_model(model) -> bool:
    lm_head = getattr(model, "lm_head", None)
    w = getattr(lm_head, "weight", None)
    if w is None or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous():
        logger.warning("Q38_LMHEAD_WSK die-local: not placed (no contiguous bf16 CUDA lm_head.weight)")
        return False
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    mod = K._module()
    t = w.data
    v, h = t.shape
    n = t.numel() * t.element_size()
    base, c0, c1, o0, o1, gran = mod.ld_alloc2(n)
    if (o0, o1) != (0, 1):
        raise RuntimeError(f"Q38_LMHEAD_WSK die-local: LD ordinals {o0}/{o1}")
    dst = mod.from_ptr(base, n).view(t.dtype).view(v, h)
    dst.copy_(t)
    torch.cuda.synchronize()
    _keep.append((base, dst))
    w.data = dst
    n0 = (c0 // (h * t.element_size())) // 256 * 256
    _split[w.data_ptr()] = n0
    torch.cuda.empty_cache()
    K.streams()
    logger.info("Q38_LMHEAD_WSK die-local: %d x %d, rows [0, %d) on LD 0, %d on LD 1", v, h, n0, v - n0)
    return True


@functools.cache
def _compiled(device_index: int, m: int, n: int, ldc: int, k: int, pdl: bool):
    """The warp split-K kernel compiled for a [m, n] output with row stride ldc (a column slice when ldc > n)."""
    from cutlass.cute import experimental as cute_ext

    from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as W

    tactic = W.WarpSplitKTactic(*_TACTIC)
    W.validate_tactic(tactic, m, n, k)
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        out = torch.empty((m, ldc), device=device, dtype=torch.bfloat16)[:, :n]
        args = (
            W._from_dlpack(torch.empty((n, k), device=device, dtype=torch.bfloat16)),
            W._from_dlpack(torch.empty((m, k), device=device, dtype=torch.bfloat16)),
            W._from_dlpack(torch.empty((n,), device=device, dtype=torch.bfloat16)),
            W._from_dlpack(out),
        )
        import cuda.bindings.driver as _cuda

        stream = _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        return cute_ext.compile(W.CpAsyncWarpSplitKKernel(tactic, pdl, False), *args, stream)


def _run(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    import cuda.bindings.driver as _cuda

    from sglang.kernels.ops.gemm import dense_bf16_gemm_warp_splitk as W

    c = _compiled(x.device.index, x.shape[0], w.shape[0], out.stride(0), x.shape[1], _PDL)
    c(W._from_dlpack(w), W._from_dlpack(x), W._from_dlpack(out[0]), W._from_dlpack(out),
      _cuda.CUstream(torch.cuda.current_stream().cuda_stream))


def matmul(hidden_states: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    m = hidden_states.shape[0]
    n0 = _split.get(weight.data_ptr())
    if hidden_states.dim() != 2 or m == 0 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return None
    small = m <= MAX_ROWS
    if n0 is None and not small:
        return None
    x = hidden_states.to(weight.dtype).contiguous()
    v = weight.shape[0]
    out = torch.empty(m, v, dtype=weight.dtype, device=weight.device)
    key = (m, n0 is not None)
    if key not in _logged and not torch.cuda.is_current_stream_capturing():
        _logged.add(key)
        logger.info("Q38_LMHEAD_WSK_ENGAGED rows=%d vocab=%d die_local=%s kernel=%s tactic=%s pdl=%s", m, v,
                    n0 is not None, "wsk" if small else "torch.mm", _TACTIC, _PDL)
    if n0 is None:
        _run(x, weight, out)
        return out
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    s0, s1 = K.streams()
    cur = torch.cuda.current_stream()
    s0.wait_stream(cur)
    s1.wait_stream(cur)
    with torch.cuda.stream(s0):
        if small:
            _run(x, weight[:n0], out[:, :n0])
        else:
            torch.mm(x, weight[:n0].T, out=out[:, :n0])
    with torch.cuda.stream(s1):
        if small:
            _run(x, weight[n0:], out[:, n0:])
        else:
            torch.mm(x, weight[n0:].T, out=out[:, n0:])
    cur.wait_stream(s0)
    cur.wait_stream(s1)
    return out
