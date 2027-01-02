"""gfx950 FP8 block-scale MoE down GEMM for prefill batches (GLM-5.3-Flash FP8: hidden 4096, per-rank intermediate 512 at TP4 or 256 at TP8, top-8 plus the fused shared expert).

aiter's CK down kernel adds every (row, expert) result into the output with atomics. Here aiter still sorts the routes,
runs gate/up and quantizes the intermediate (`fused_moe_prepare_stage2`), and two HIP kernels (source `down_prefill.hip`
next to this file, compiled with hipcc at first use) replace the down stage:
  down_gemm   : FP8 MFMA over aiter's sorted 64-row blocks; each result is written once to a scratch row.
  down_reduce : sums the scratch rows of each token into the bf16 output.
Operands are consumed in aiter's layouts (shuffled FP8 weights, fp32 128x128 tile scales, the sorted ids of its routing).

On by default; SGLANG_ROCM_MOE_DOWN_PREFILL=0 turns it off. Batches below MIN_TOK or above MAX_TOK tokens, other shapes,
and any build, load or operand mismatch keep aiter's down stage.

Memory: the scratch buffer holds one bf16 row of 4096 per sorted route slot (aiter's worst-case block count x 64).
It is allocated at the first dispatched batch, grows on demand and is kept for the life of the process; at MAX_TOK
tokens with 289 experts it is 165,952 rows = 1.36 GB per rank, outside --mem-fraction-static.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    hip_version,
    hipcc_path,
)
from sglang.srt.environ import envs

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "down_prefill.hip")
DIM, SLOTS, BLOCK_M = 4096, 9, 64
# Per-rank intermediate size -> smallest dispatched batch. Below it aiter's CK down kernel is as fast or faster
# (the crossover is between 2,048 and 4,096 tokens at 512 and between 3,072 and 4,096 at 256).
MIN_TOK_BY_INTER = {512: 4096, 256: 4096}
# Largest measured batch; it also bounds the scratch buffer (see the module docstring).
MAX_TOK = 16384
# fused_moe keyword arguments that fused_moe_prepare_stage2 also takes; `output` becomes the down stage's destination
_PREPARE_KWARGS = frozenset(
    {"swiglu_limit", "gate_mode", "moe_sorting_dispatch_policy", "dtype", "output"}
)

_kernels: dict = {}
_available = None
_disabled_reason = None
_ws: dict = {}
logger = logging.getLogger(__name__)


class DownPrefillUnavailable(RuntimeError):
    pass


class Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in (
            "a2",
            "a2s",
            "w2",
            "w2s",
            "sid",
            "swt",
            "seid",
            "nvalid",
            "C",
            "pos",
            "out",
        )
    ] + [(n, ctypes.c_int32) for n in ("M", "topk", "nblk", "pad")]


assert ctypes.sizeof(Args) == 104, ctypes.sizeof(
    Args
)  # must match static_assert(sizeof(Args) == 104) in down_prefill.hip


def _aiter_splits_stage2() -> bool:
    try:
        from aiter.fused_moe import (  # noqa: F401
            fused_moe_prepare_stage2,
            fused_moe_run_stage2,
        )
    except ImportError:
        return False
    return True


def down_prefill_enabled() -> bool:
    """True unless SGLANG_ROCM_MOE_DOWN_PREFILL=0, when the device is exactly gfx950 on ROCm >= 7.2 (the kernel
    uses the scaled FP8 MFMA 16x16x128), hipcc is present, aiter exposes its down stage separately
    (fused_moe_prepare_stage2), and no failure has disabled the kernel in this process."""
    global _available
    if not envs.SGLANG_ROCM_MOE_DOWN_PREFILL.get():
        return False
    if _available is None:
        hip = current_arch().hip
        arch = hip.gcn_arch if hip is not None else ""
        _available = (
            arch == "gfx950"
            and hip_version() >= (7, 2, 0)
            and os.path.exists(hipcc_path())
            and _aiter_splits_stage2()
        )
    return _available and _disabled_reason is None


def _disable(reason):
    global _disabled_reason
    _disabled_reason = reason
    logger.warning(
        "moe down_prefill: disabling the gfx950 prefill down GEMM, aiter's down stage stays in use: %s",
        reason,
    )
    raise DownPrefillUnavailable(reason)


def _get_kernels():
    if not _kernels:
        try:
            mod = build_gfx950_module(_SRC, "sglang_moe_down_prefill_")
        except (OSError, subprocess.CalledProcessError) as e:
            detail = getattr(e, "stderr", None) or str(e)
            _disable(f"hipcc failed: {detail.strip()[-400:]}")
        except RuntimeError as e:
            _disable(str(e))
        try:
            for inter in MIN_TOK_BY_INTER:
                _kernels[inter] = HipKernel(mod, f"down_gemm_i{inter}")
            _kernels["reduce"] = HipKernel(mod, f"down_reduce_s{SLOTS}")
        except RuntimeError as e:
            _kernels.clear()
            _disable(str(e))
        logger.info("moe down_prefill: gfx950 prefill down GEMM kernels active")
    return _kernels


def _workspace(device, rows: int, routes: int):
    """Scratch [rows, DIM] bf16 and pos [routes] int32, grown on demand and shared by every call: calls are
    stream-ordered (MoE runs on the forward stream) and prefill batches of this size are never graph-captured."""
    ws = _ws.get(device)
    if ws is None or ws[0].shape[0] < rows or ws[1].shape[0] < routes:
        _ws.pop(device, None)
        ws = (
            torch.empty(rows, DIM, dtype=torch.bfloat16, device=device),
            torch.empty(routes, dtype=torch.int32, device=device),
        )
        _ws[device] = ws
    return ws


def down_prefill_supported(
    hidden_states,
    w13,
    w2,
    topk_ids,
    w2_scale,
    expert_mask,
    doweight_stage1,
    has_bias,
    has_pad,
    extra: dict,
) -> bool:
    """Shape gate, checked before aiter runs anything. There is no model-name check: any model with this shape and
    aiter's shuffled block-scale FP8 layout takes the kernel, every other one keeps aiter's fused_moe."""
    if not down_prefill_enabled():
        return False
    inter = w2.shape[-1] if w2.dim() == 3 else 0
    if inter not in MIN_TOK_BY_INTER:
        return False
    if (
        hidden_states.dim() != 2
        or not MIN_TOK_BY_INTER[inter] <= hidden_states.shape[0] <= MAX_TOK
        or hidden_states.shape[1] != DIM
        or hidden_states.dtype != torch.bfloat16
        or topk_ids.dim() != 2
        or topk_ids.shape[1] != SLOTS
    ):
        return False
    if (
        w2.dtype != torch.float8_e4m3fn
        or w13.dtype != torch.float8_e4m3fn
        or w2.dim() != 3
        or w2.shape[1] != DIM
        or not getattr(w2, "is_shuffled", False)
        or not w2.is_contiguous()
        or getattr(w2_scale, "shape", None) != (w2.shape[0], DIM // 128, inter // 128)
        or w2_scale.dtype != torch.float32
        or not w2_scale.is_contiguous()
    ):
        return False
    if expert_mask is not None or doweight_stage1 or has_bias or has_pad:
        return False
    if not set(extra) <= _PREPARE_KWARGS:
        return False
    return not torch.cuda.is_current_stream_capturing()


def _down_operands(inputs, tok: int, inter: int):
    """aiter's stage-2 operands when they have the layout the kernel reads, else None."""
    try:
        _w1, _w2, sid, seid, nvalid, moe_out, topk = inputs._args
        swt = inputs._kwargs.get("sorted_weights")
        block_m = inputs._kwargs.get("block_m")
    except (AttributeError, TypeError, ValueError):
        return None
    a2, a2s = inputs.a2, inputs.a2_scale
    if (
        topk != SLOTS
        or block_m != BLOCK_M
        or a2s is None
        or swt is None
        or a2.dtype != torch.float8_e4m3fn
        or a2.numel() != tok * SLOTS * inter
        or a2s.dtype != torch.float32
        or a2s.numel() != tok * SLOTS * (inter // 128)
        or sid.dtype != torch.int32
        or seid.dtype != torch.int32
        or nvalid.dtype != torch.int32
        or swt.dtype != torch.float32
        or sid.numel() < seid.numel() * BLOCK_M
        or swt.numel() < seid.numel() * BLOCK_M
        or not all(t.is_contiguous() for t in (a2, a2s, sid, seid, swt, nvalid))
    ):
        return None
    return a2, a2s, sid, swt, seid, nvalid, moe_out


def fused_moe_down_prefill(
    hidden_states,
    w13,
    w2,
    topk_weights,
    topk_ids,
    quant_type,
    activation,
    w13_scale,
    w2_scale,
    a1_scale,
    a2_scale,
    extra: dict,
) -> Optional[torch.Tensor]:
    """aiter's sorting, gate/up and intermediate quantization, then this module's down stage. Returns the bf16
    [tokens, 4096] output; falls back to aiter's own down stage when its operands do not have the expected layout.
    Call only after down_prefill_supported()."""
    from aiter.fused_moe import fused_moe_prepare_stage2, fused_moe_run_stage2

    kk = _get_kernels()
    kwargs = dict(extra)
    out = kwargs.pop("output", None)
    inputs = fused_moe_prepare_stage2(
        hidden_states,
        w13,
        w2,
        topk_weights,
        topk_ids,
        quant_type=quant_type,
        activation=activation,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
        a1_scale=a1_scale,
        a2_scale=a2_scale,
        **kwargs,
    )
    tok = hidden_states.shape[0]
    inter = w2.shape[-1]
    ops = _down_operands(inputs, tok, inter)
    if ops is None:
        return fused_moe_run_stage2(inputs, out=out)
    a2, a2s, sid, swt, seid, nvalid, moe_out = ops
    if out is None:
        out = moe_out
    if (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (tok, DIM)
        or not out.is_contiguous()
    ):
        return fused_moe_run_stage2(inputs, out=out)
    nblk = seid.numel()
    scratch, pos = _workspace(hidden_states.device, nblk * BLOCK_M, tok * SLOTS)
    # down_gemm records the scratch row of every routed (token, slot); a slot with expert id -1 (a DP padding
    # row) is skipped by aiter's sort and must not be read
    pos[: tok * SLOTS].fill_(-1)
    args = Args(
        a2.data_ptr(),
        a2s.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        sid.data_ptr(),
        swt.data_ptr(),
        seid.data_ptr(),
        nvalid.data_ptr(),
        scratch.data_ptr(),
        pos.data_ptr(),
        out.data_ptr(),
        tok,
        SLOTS,
        nblk,
        0,
    )
    stream = torch.cuda.current_stream().cuda_stream
    try:
        # (4 blocks of 64 sorted rows, quarter of the columns) per workgroup, then one workgroup per token
        kk[inter].launch(((nblk + 3) // 4) * 4, args, stream)
        kk["reduce"].launch(tok, args, stream)
    except RuntimeError as e:
        _disable(f"kernel launch failed: {e}")
    return out
