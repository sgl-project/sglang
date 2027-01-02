"""gfx950 FP8 block-scale MoE down GEMM for prefill batches (GLM-5.3-Flash FP8: hidden 4096, per-rank intermediate 512 at TP4 or 256 at TP8, top-8 plus the fused shared expert).

aiter's CK down kernel adds every (row, expert) result into the output with atomics. Here aiter still sorts the routes,
runs gate/up and quantizes the intermediate (`fused_moe_prepare_stage2`), and two HIP kernels (source `down_prefill.hip`
next to this file, compiled with hipcc) replace the down stage:
  down_gemm   : FP8 MFMA over aiter's sorted 64-row blocks; each result is written once to a scratch row.
  down_reduce : sums the scratch rows of each token into the bf16 output.
Operands are consumed in aiter's layouts (shuffled FP8 weights, fp32 128x128 tile scales, the sorted ids of its routing).

At intermediate 512, up_prefill_gfx950 runs gate/up and the quantization in place of aiter, and down_few_gfx950 or
down_tile_gfx950 the down stage. The two launches are then the fall-back, for a toolchain that cannot build those and
for more than 512 experts.

On by default; SGLANG_ROCM_MOE_DOWN_PREFILL=0 turns all of it off. Batches below MIN_TOK or above MAX_TOK tokens, other
shapes, models without a SiLU clamp, and any build, load or operand mismatch keep aiter's stages.

Memory: the scratch buffer holds one bf16 row of 4096 per sorted route slot (aiter's worst-case block count x 64).
It is allocated for the server's largest prefill batch at the first dispatched one and is kept for the life of the
process; for MAX_TOK tokens and 289 experts it is 165,952 rows = 1.36 GB per rank, outside --mem-fraction-static. If it
grew with the batches, every smaller buffer would stay in PyTorch's cache.
"""

from __future__ import annotations

import ctypes
import logging
import math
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
from sglang.kernels.ops.moe.down_few_gfx950 import down_few
from sglang.kernels.ops.moe.down_few_gfx950 import load as load_down_few
from sglang.kernels.ops.moe.down_tile_gfx950 import MAX_EXPERTS, down_tile
from sglang.kernels.ops.moe.down_tile_gfx950 import load as load_down_tile
from sglang.kernels.ops.moe.up_prefill_gfx950 import INTER as UP_INTER
from sglang.kernels.ops.moe.up_prefill_gfx950 import load as load_up_prefill
from sglang.kernels.ops.moe.up_prefill_gfx950 import up_prefill
from sglang.srt.environ import envs

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "down_prefill.hip")
DIM, SLOTS, BLOCK_M = 4096, 9, 64
# Per-rank intermediate size -> smallest dispatched batch. Below it aiter's CK down kernel is as fast or faster
# (the crossover is between 2,048 and 4,096 tokens at 512 and between 3,072 and 4,096 at 256).
MIN_TOK_BY_INTER = {512: 4096, 256: 4096}
# The same with the gate/up stage of up_prefill_gfx950: level with aiter at 512 tokens, faster above.
MIN_TOK_WITH_UP = 512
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


def _workspace(device, blocks: int, max_blocks: int):
    """Scratch [rows, DIM] bf16 and pos [rows] int32, for the rows of so many sorted blocks. Every eager call shares the
    buffers for max_blocks: calls are stream-ordered (MoE runs on the forward stream). A graph keeps the addresses of
    its capture, so it gets its own."""

    def allocate(rows):
        return (
            torch.empty(rows, DIM, dtype=torch.bfloat16, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
        )

    if torch.cuda.is_current_stream_capturing():
        return allocate(blocks * BLOCK_M)
    ws = _ws.get(device)
    if ws is None or ws[0].shape[0] < blocks * BLOCK_M:
        ws = _ws[device] = None  # frees the smaller buffers first
        ws = _ws[device] = allocate(max_blocks * BLOCK_M)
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
    """Shape gate, checked before aiter runs anything. There is no model-name check: any model with this shape, a SiLU
    clamp and aiter's shuffled block-scale FP8 layout takes the kernel, every other one keeps aiter's fused_moe. The
    caller makes sure that the last slot is the fused shared expert, which down_tile_gfx950 relies on."""
    if not down_prefill_enabled():
        return False
    inter = w2.shape[-1] if w2.dim() == 3 else 0
    if inter not in MIN_TOK_BY_INTER:
        return False
    min_tok = MIN_TOK_WITH_UP if inter == UP_INTER else MIN_TOK_BY_INTER[inter]
    if (
        hidden_states.dim() != 2
        or not min_tok <= hidden_states.shape[0] <= MAX_TOK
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
    if not extra.get("swiglu_limit"):
        # aiter runs experts without the clamp in one stage: fused_moe_prepare_stage2 raises a RuntimeError
        return False
    # at 256 a captured graph would hold the scratch buffer of the two launches, 0.45 GB for 4,096 tokens
    return inter == UP_INTER or not torch.cuda.is_current_stream_capturing()


def build_kernels(w13, w2, w2_scale, slots: int, swiglu_limit: Optional[float]) -> None:
    """Builds the kernels that a layer with these weights, routes per token and clamp dispatches to. Called when its
    weights are loaded, so that no prompt waits for their build."""
    x = torch.empty(MAX_TOK, DIM, dtype=torch.bfloat16, device="meta")
    ids = torch.empty(MAX_TOK, SLOTS, dtype=torch.int32, device="meta")
    extra = {"swiglu_limit": swiglu_limit}
    if slots != SLOTS or not down_prefill_supported(
        x, w13, w2, ids, w2_scale, None, False, False, False, extra
    ):
        return
    if w2.shape[-1] == UP_INTER and w2.shape[0] <= MAX_EXPERTS:
        load_up_prefill()
        load_down_few()
        if load_down_tile() is not None:
            return
    try:
        _get_kernels()
    except DownPrefillUnavailable:
        pass  # aiter keeps the down stage; the reason is in the log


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
    max_tokens: int = MAX_TOK,
) -> Optional[torch.Tensor]:
    """Sorting, gate/up and intermediate quantization by up_prefill_gfx950 or, where that does not take the call, by
    aiter, then the down stage. Returns the bf16 [tokens, 4096] output; falls back to aiter's own down stage when its
    operands do not have the expected layout. None for batches below MIN_TOK_BY_INTER without up_prefill_gfx950, which
    aiter's fused_moe computes faster. Call only after down_prefill_supported(). ``max_tokens``: the caller's largest
    prefill batch, which sizes the scratch memory; 0 if it is not known."""
    from aiter.fused_moe import fused_moe_prepare_stage2, fused_moe_run_stage2

    kwargs = dict(extra)
    out = kwargs.pop("output", None)
    tok = hidden_states.shape[0]
    inter = w2.shape[-1]
    if inter == UP_INTER:
        ops = up_prefill(
            hidden_states,
            w13,
            w13_scale,
            a1_scale,
            topk_weights,
            topk_ids,
            activation,
            kwargs,
        )
        if ops is not None:
            if out is None:
                out = hidden_states.new_empty(hidden_states.shape)
            return _down_stage(*ops, w2, w2_scale, out, max_tokens)
    if tok < MIN_TOK_BY_INTER[inter]:
        return None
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
    ops = _down_operands(inputs, tok, inter)
    if ops is None:
        logger.warning_once(
            "moe down_prefill: aiter keeps its down stage, whose operands are laid out differently"
        )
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
    return _down_stage(a2, a2s, sid, swt, seid, nvalid, w2, w2_scale, out, max_tokens)


def _down_stage(a2, a2s, sid, swt, seid, nvalid, w2, w2_scale, out, max_tokens: int):
    """Fills ``out``: at intermediate 512 in down_few_gfx950 or down_tile_gfx950, else in the two launches."""
    tok, inter, nblk = out.shape[0], w2.shape[-1], seid.numel()
    # The eager calls share scratch memory for the sorted blocks of the largest batch. One above max_tokens, such as the
    # verify step of many requests, takes it for MAX_TOK.
    largest = min(max_tokens, MAX_TOK) if tok <= max_tokens else MAX_TOK
    max_blocks = nblk + math.ceil((largest - tok) * SLOTS / BLOCK_M)
    operands = (a2, a2s, w2, w2_scale, sid, swt, seid, nvalid, out)
    if inter == UP_INTER and (down_few(*operands) or down_tile(*operands, max_blocks)):
        return out
    kk = _get_kernels()
    scratch, pos = _workspace(out.device, nblk, max_blocks)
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
