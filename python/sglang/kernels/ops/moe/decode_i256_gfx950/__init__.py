"""gfx950 FP8 block-scale MoE decode gate/up GEMM for per-rank intermediate 256 (GLM-5.3-Flash FP8 at TP8: hidden
4096, intermediate 256, top-8 plus the fused shared expert).

At per-rank intermediate 256, aiter's CK 2-stage gate/up kernel tiles N=128 (only 2 blocks per active expert, leaving
most of gfx950's 256 CUs idle at small batches and jumping sharply at every multiple of 128 distinct experts). Here
aiter still sorts the routes (block_m=16), quantizes stage-1 and stage-2 activations, and runs its non-temporal CK
down GEMM, while a software-pipelined 32-column HIP gate/up kernel (`decode_i256.hip`, compiled with hipcc at first
use) replaces stage 1:
  gate_up_p32_ks4 (M<=10 and M>=45) / gate_up_p32_ks2 (11<=M<=44): 8 blocks per active expert (32 gate + 32 up cols
  per workgroup), grid capped at min(nblk, M * topk) * 8 to avoid launching empty workgroups past the pigeonhole bound.

On by default; SGLANG_ROCM_MOE_DECODE_I256=0 turns it off. Batches above MAX_TOK tokens, other shapes, deterministic
mode, and any build, load, or operand mismatch keep aiter's fused_moe.

Memory: one static per-device workspace of [MAX_TOK * 9, 256] bf16 (~0.9 MB per GPU), allocated once eagerly so
CUDA-graph captures reuse fixed device pointers without extra memory per graph bucket.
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
from sglang.srt.environ import envs

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "decode_i256.hip")
DIM, INTER, SLOTS, BLOCK_M = 4096, 256, 9, 16
NBLK_N = INTER // 32  # 8 blocks per expert (32 gate + 32 up cols per block)
MIN_TOK = 1
# Largest CUDA-graph-validated batch where pipelined 32-col gate/up beats aiter's CK stage 1 (1.01x-1.37x across 1..192).
MAX_TOK = 192

_STAGE2_KERNEL = (
    "moe_ck2stages_gemm2_256x16x128x256_1x4_"
    "MulABScaleExpertWeightA8W8blkscale_v1_Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16"
)

_ALLOWED_EXTRA_KEYS = frozenset(
    {"swiglu_limit", "gate_mode", "moe_sorting_dispatch_policy", "dtype", "output"}
)

_kernels: dict = {}
_available = None
_disabled_reason = None
_ws: dict = {}
logger = logging.getLogger(__name__)


class DecodeI256Unavailable(RuntimeError):
    pass


class G1Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in ("a1", "a1s", "w1", "w1s", "sid", "seid", "nvalid", "out")
        ]
        + [(n, ctypes.c_int32) for n in ("M", "topk", "nblk")]
        + [("limit", ctypes.c_float)]
    )


assert ctypes.sizeof(G1Args) == 80, ctypes.sizeof(G1Args)


def decode_i256_enabled() -> bool:
    """True unless SGLANG_ROCM_MOE_DECODE_I256=0, when the device is gfx950 on ROCm >= 7.2, hipcc is present,
    and no failure has disabled the kernel in this process."""
    global _available
    if not envs.SGLANG_ROCM_MOE_DECODE_I256.get():
        return False
    if _available is None:
        hip = current_arch().hip
        arch = hip.gcn_arch if hip is not None else ""
        _available = (
            arch == "gfx950"
            and hip_version() >= (7, 2, 0)
            and os.path.exists(hipcc_path())
        )
    return _available and _disabled_reason is None


def _disable(reason: str):
    global _disabled_reason
    _disabled_reason = reason
    logger.warning(
        "moe decode_i256: disabling the gfx950 decode MoE kernels, aiter stays in use: %s",
        reason,
    )
    raise DecodeI256Unavailable(reason)


def _get_kernels():
    if not _kernels:
        try:
            mod = build_gfx950_module(_SRC, "sglang_moe_decode_i256_")
        except (OSError, subprocess.CalledProcessError) as e:
            detail = getattr(e, "stderr", None) or str(e)
            _disable(f"hipcc failed: {detail.strip()[-400:]}")
        except RuntimeError as e:
            _disable(str(e))
        try:
            for name in ("gate_up_p32_ks2", "gate_up_p32_ks4"):
                _kernels[name] = HipKernel(mod, name)
        except RuntimeError as e:
            _kernels.clear()
            _disable(str(e))
        logger.info("moe decode_i256: gfx950 decode MoE kernels active")
    return _kernels


def _workspace(device, routes: int):
    ws = _ws.get(device)
    if ws is not None and ws.shape[0] >= routes:
        return ws[:routes]
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(routes, INTER, dtype=torch.bfloat16, device=device)
    ws = torch.empty(MAX_TOK * SLOTS, INTER, dtype=torch.bfloat16, device=device)
    _ws[device] = ws
    return ws[:routes]


def _is_separated_gate_mode(gate_mode) -> bool:
    if gate_mode is None:
        return True
    if isinstance(gate_mode, str):
        return gate_mode.lower() == "separated"
    try:
        from aiter.ops.flydsl.moe_common import GateMode

        return gate_mode == GateMode.SEPARATED or gate_mode == GateMode.SEPARATED.value
    except ImportError:
        return False


def decode_i256_supported(
    hidden_states,
    w13,
    w2,
    topk_weights,
    topk_ids,
    w13_scale,
    w2_scale,
    a1_scale,
    a2_scale,
    expert_mask,
    doweight_stage1,
    has_bias,
    has_pad,
    num_local_tokens,
    quant_type,
    activation,
    extra: dict,
) -> bool:
    """Shape and contract gate checked before running aiter. Any mismatch keeps aiter's fused_moe."""
    if not decode_i256_enabled():
        return False
    import aiter

    if (
        quant_type not in (aiter.QuantType.per_1x128, aiter.QuantType.per_128x128)
        or activation != aiter.ActivationType.Silu
        or a1_scale is not None
        or a2_scale is not None
        or expert_mask is not None
        or doweight_stage1
        or has_bias
        or has_pad
        or num_local_tokens is not None
    ):
        return False
    if (
        hidden_states.dim() != 2
        or not MIN_TOK <= hidden_states.shape[0] <= MAX_TOK
        or hidden_states.shape[1] != DIM
        or hidden_states.dtype != torch.bfloat16
    ):
        return False
    tok = hidden_states.shape[0]
    if (
        topk_ids.dim() != 2
        or tuple(topk_ids.shape) != (tok, SLOTS)
        or topk_ids.dtype != torch.int32
        or topk_weights.dim() != 2
        or tuple(topk_weights.shape) != (tok, SLOTS)
        or topk_weights.dtype != torch.float32
    ):
        return False
    fp8, f32 = torch.float8_e4m3fn, torch.float32
    if (
        w13.dim() != 3
        or w2.dim() != 3
        or w13.dtype != fp8
        or w2.dtype != fp8
        or w13.shape[0] != w2.shape[0]
        or tuple(w13.shape[1:]) != (2 * INTER, DIM)
        or tuple(w2.shape[1:]) != (DIM, INTER)
        or not getattr(w13, "is_shuffled", False)
        or not getattr(w2, "is_shuffled", False)
        or not w13.is_contiguous()
        or not w2.is_contiguous()
    ):
        return False
    num_experts = w2.shape[0]
    if (
        getattr(w13_scale, "shape", None) != (num_experts, 2 * INTER // 128, DIM // 128)
        or w13_scale.dtype != f32
        or not w13_scale.is_contiguous()
        or getattr(w2_scale, "shape", None) != (num_experts, DIM // 128, INTER // 128)
        or w2_scale.dtype != f32
        or not w2_scale.is_contiguous()
    ):
        return False
    if not set(extra) <= _ALLOWED_EXTRA_KEYS:
        return False
    if not _is_separated_gate_mode(extra.get("gate_mode")):
        return False
    out_dtype = extra.get("dtype")
    if out_dtype is not None and out_dtype != torch.bfloat16:
        return False
    out = extra.get("output")
    if out is not None and (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (tok, DIM)
        or not out.is_contiguous()
    ):
        return False
    return True


def fused_moe_decode_i256(
    hidden_states,
    w13,
    w2,
    topk_weights,
    topk_ids,
    w13_scale,
    w2_scale,
    extra: dict,
) -> Optional[torch.Tensor]:
    """Run aiter's sorting and activation quant, this module's pipelined 32-col gate/up GEMM, and aiter's
    non-temporal CK down GEMM. Call only after decode_i256_supported()."""
    import aiter
    from aiter import ActivationType, QuantType, dtypes, get_hip_quant
    from aiter.fused_moe import moe_sorting

    kk = _get_kernels()
    tok = hidden_states.shape[0]
    num_experts = w2.shape[0]
    dispatch_policy = extra.get("moe_sorting_dispatch_policy", 0)
    limit = extra.get("swiglu_limit")
    limit_f = float(limit) if limit is not None and float(limit) > 0.0 else math.inf

    hidden_states = hidden_states.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()

    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = moe_sorting(
        topk_ids,
        topk_weights,
        num_experts,
        DIM,
        torch.bfloat16,
        BLOCK_M,
        dispatch_policy=dispatch_policy,
    )
    qfn = get_hip_quant(QuantType.per_1x128)
    a1, a1_scale = qfn(hidden_states, quant_dtype=dtypes.fp8)

    custom_out = extra.get("output")
    out = custom_out if custom_out is not None else moe_buf

    if (
        a1.dtype != torch.float8_e4m3fn
        or tuple(a1.shape) != (tok, DIM)
        or a1_scale.dtype != torch.float32
        or a1_scale.numel() != tok * (DIM // 128)
        or sorted_ids.dtype != torch.int32
        or sorted_expert_ids.dtype != torch.int32
        or num_valid_ids.dtype != torch.int32
        or sorted_weights.dtype != torch.float32
        or not all(
            t.is_contiguous()
            for t in (
                a1,
                a1_scale,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                out,
            )
        )
    ):
        return None

    # moe_sorting already zeroes moe_buf; a caller-provided output buffer must be zeroed for CK stage 2's atomics.
    if custom_out is not None:
        out.zero_()

    # Static upper bound on non-empty expert blocks: each valid block holds >= 1 of the tok * SLOTS routed slots.
    max_blks = min(sorted_expert_ids.numel(), tok * SLOTS)
    a2 = _workspace(hidden_states.device, tok * SLOTS)
    g1_args = G1Args(
        a1.data_ptr(),
        a1_scale.data_ptr(),
        w13.data_ptr(),
        w13_scale.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        a2.data_ptr(),
        tok,
        SLOTS,
        max_blks,
        limit_f,
    )

    stream = torch.cuda.current_stream().cuda_stream
    # Static CUDA-graph-measured dispatch (gfx950 MI355X, E=289, topk=9):
    #   M <= 10 or M >= 45 : gate_up_p32_ks4 (4-wave split-K)
    #   11 <= M <= 44      : gate_up_p32_ks2 (2-wave split-K)
    try:
        if tok <= 10 or tok >= 45:
            kk["gate_up_p32_ks4"].launch(max_blks * NBLK_N, g1_args, stream, block=256)
        else:
            kk["gate_up_p32_ks2"].launch(max_blks * NBLK_N, g1_args, stream, block=128)
    except RuntimeError as e:
        _disable(f"kernel launch failed: {e}")

    a2_q, a2_scale = qfn(a2, quant_dtype=dtypes.fp8)
    aiter.ck_moe_stage2_fwd(
        a2_q.view(tok, SLOTS, INTER),
        w13,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        out,
        SLOTS,
        kernelName=_STAGE2_KERNEL,
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        block_m=BLOCK_M,
        sorted_weights=sorted_weights,
        quant_type=QuantType.per_1x128,
        activation=ActivationType.Silu,
        use_non_temporal_load=True,
    )
    return out
