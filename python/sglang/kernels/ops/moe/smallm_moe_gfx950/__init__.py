"""gfx950 small-M MXFP4/FP8 fused-MoE kernel for the ROCm aiter MoE path (Qwen3.5-397B-A17B TP4 shape: hidden 4096, per-rank
intermediate 256; also GLM-5 / GlmLoop block-FP8 at TP8: hidden 6144, per-rank intermediate 256, top-8 + fused shared expert).

Two HIP kernels (source `smallm_moe.hip` next to this file, compiled with hipcc at first use) replace
aiter.fused_moe for small token counts:
  p1  : gate/up GEMM + silu*up per (expert, column slice) with expert dedup, bf16 activations, fp4->bf16 dequant
        in registers, MFMA 16x16x32 bf16; writes h[tok][slot][inter] (bf16).
  p2  : down GEMM per (token, 64-row slice): the token's h rows staged in LDS, all 11 experts' w2 tiles in flight
        up front, fp32 dot products (v_dot2_f32_bf16), one bf16 store per output element (no atomics).
At hidden 6144 (FP8) p1 is split into p1p blocks of 16 gate OR 16 up rows (98 KB of weights each, which spread
evenly over the 256 CUs), writing bf16 gate|up rows; p2 applies silu(g) * up while staging h. This replaces aiter's
7-launch chain (quant, sort, memset, CK stage1, act_and_mul, quant, CK stage2) with 2 launches.
Weights/scales are consumed in aiter's production layouts (shuffle_weight(layout=(16,16)) and e8m0_shuffle), so
the checkpoint-loading path is untouched. Activations are NOT quantized (production quantizes them to MXFP4).

On by default; SGLANG_ROCM_SMALLM_MOE=0 turns it off. Any build/load failure disables it for the process
(aiter path is used).
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import NamedTuple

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
_SRC = os.path.join(_DIR, "smallm_moe.hip")
MAX_TOK = 64  # kernel list capacity (tokens per expert) and workspace size


class _KernelSet(NamedTuple):
    p1: str
    p2: dict  # slots -> p2 kernel
    # dispatch cap in tokens: the crossover vs aiter (flydsl for MXFP4, per_128x128 asm/CK
    # for FP8). TODO: MXFP4 TP2 (intermediate 512) crosses over lower and is not dispatched
    cap: int
    # p1p: one block per 16 gate OR up rows; p2 applies silu(g) * u
    p1_gu_split: bool = False


# (fp8, hidden, inter) -> kernels
_KERNEL_SETS = {
    (False, 4096, 256): _KernelSet(
        "smallm_p1_i256_c16", {10: "smallm_p2_i256_s10", 11: "smallm_p2_i256_s11"}, 40
    ),
    (False, 4096, 512): _KernelSet(
        "smallm_p1_i512_c16", {8: "smallm_p2_i512_s8", 9: "smallm_p2_i512_s9"}, 16
    ),
    (True, 4096, 256): _KernelSet(
        "smallm_f8_p1_i256_c16",
        {10: "smallm_f8_p2_i256_s10", 11: "smallm_f8_p2_i256_s11"},
        20,
    ),
    (True, 4096, 128): _KernelSet(
        "smallm_f8_p1_i128_c16",
        {10: "smallm_f8_p2_i128_s10", 11: "smallm_f8_p2_i128_s11"},
        48,
    ),
    # GLM-5 (GlmLoop) at TP8: hidden 6144, top-8 + the fused shared expert
    (True, 6144, 256): _KernelSet(
        "smallm_f8_p1p_d6144_i256", {9: "smallm_f8_p2gu_d6144_i256_s9"}, 14, True
    ),
}

_kernels: dict = {}
_available = None
_disabled_reason = None
_ws: dict = {}
logger = logging.getLogger(__name__)


class SmallMMoeUnavailable(RuntimeError):
    pass


class Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in (
            "x",
            "w1",
            "s1",
            "w2",
            "s2",
            "ids",
            "wts",
            "hbuf",
            "ctrl",
            "out",
            "acc",
        )
    ] + [
        ("tok", ctypes.c_int32),
        ("slots", ctypes.c_int32),
        ("E", ctypes.c_int32),
        ("swiglu_limit", ctypes.c_float),
    ]


assert ctypes.sizeof(Args) == 104, ctypes.sizeof(
    Args
)  # must match static_assert(sizeof(Args) == 104) in smallm_moe.hip


def smallm_moe_enabled() -> bool:
    """True unless SGLANG_ROCM_SMALLM_MOE=0, when the device is exactly gfx950 on ROCm >= 7.2 (the kernel uses
    v_cvt_scalef32_pk_bf16_fp4 / v_dot2_f32_bf16 and needs that toolchain), hipcc is present, and no build/load
    failure has disabled the kernel in this process. Numerics differ slightly from the aiter path (bf16 activations
    instead of MXFP4 a4w4); GSM8K matches within run-to-run noise.

    For hidden size 4096, MXFP4 covers per-rank intermediate 256 with 10 or 11 topk slots
    (Qwen3.5-397B-A17B at TP4) and intermediate 512 with 8 or 9 slots (GLM-5.3-Flash at TP4), top-k plus the
    optional fused shared expert. FP8 block-scale covers Qwen3.5-397B-A17B at TP4/TP8 (intermediate 256 / 128,
    10 or 11 slots). GLM LoopLM at TP8 uses block FP8 with hidden size 6144, intermediate 256 and 9 slots. There is no model-name check;
    smallm_moe_supported() enforces the shape, and every other model or parallel layout keeps aiter fused_moe."""
    global _available
    if not envs.SGLANG_ROCM_SMALLM_MOE.get():
        return False
    if _available is None:
        hip = current_arch().hip
        arch = hip.gcn_arch if hip is not None else ""
        _available = (
            arch == "gfx950"
            and hip_version() >= (7, 2, 0)
            and os.path.exists(hipcc_path())
        )
        if not _available:
            logger.info(
                "smallm_moe not enabled (arch=%r, hip=%s, hipcc=%s); aiter fused_moe stays in use",
                arch,
                hip_version(),
                os.path.exists(hipcc_path()),
            )
    return _available and _disabled_reason is None


def _disable(reason):
    global _disabled_reason
    _disabled_reason = reason
    logger.warning(
        "smallm_moe: disabling the gfx950 small-M MoE kernel, falling back to aiter fused_moe: %s",
        reason,
    )
    raise SmallMMoeUnavailable(reason)


def _get_kernels(key):
    kk = _kernels.get(key)
    if kk is None:
        if "_mod" not in _kernels:
            try:
                _kernels["_mod"] = build_gfx950_module(_SRC, "sglang_smallm_moe_")
            except (OSError, subprocess.CalledProcessError) as e:
                detail = getattr(e, "stderr", None) or str(e)
                _disable(f"hipcc failed: {detail.strip()[-400:]}")
            except RuntimeError as e:
                _disable(str(e))
            logger.info("smallm_moe: gfx950 small-M MoE kernels active")
        mod = _kernels["_mod"]
        try:
            kset = _KERNEL_SETS[key]
            kk = {
                "p1": HipKernel(mod, kset.p1),
                "p2": {sl: HipKernel(mod, name) for sl, name in kset.p2.items()},
                "p1_blocks_per_slot": (2 if kset.p1_gu_split else 1) * key[2] // 16,
            }
        except RuntimeError as e:
            _disable(str(e))
        _kernels[key] = kk
    return kk


def _workspace(device, slots: int, inter: int, dim: int):
    # One buffer set per shape, shared by every call and captured graph: calls must be
    # stream-ordered. MoE runs on the forward stream (the DeepSeek/GLM dual-stream path
    # moves only the dense shared expert to alt_stream), so p1 of one call never
    # overlaps p2 of another.
    key = (device, slots, inter, dim)
    ws = _ws.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never allocate under graph capture (the captured tensors would be garbage)
        ws = (
            # h [pair][inter], or p1p's gate|up rows [pair][2 * inter]
            torch.zeros(
                MAX_TOK * slots * 2 * inter, dtype=torch.bfloat16, device=device
            ),
            torch.zeros(MAX_TOK * dim, dtype=torch.float32, device=device),
            torch.zeros(1024, dtype=torch.int32, device=device),
        )
        _ws[key] = ws
    return ws


def smallm_moe_supported(
    hidden_states,
    w13,
    w2,
    topk_ids,
    expert_mask,
    doweight_stage1,
    activation_is_silu,
    has_bias,
    a1_scale,
    w13_scale=None,
    w2_scale=None,
) -> bool:
    if not smallm_moe_enabled():
        return False
    tok = hidden_states.shape[0]
    if tok < 1 or hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2:
        return False
    dim = hidden_states.shape[1]
    if (
        w13.dim() != 3
        or w2.dim() != 3
        or w13.element_size() != 1
        or w2.element_size() != 1
    ):
        return False
    fp8 = w13.dtype == torch.float8_e4m3fn
    inter = w2.shape[2] * (1 if fp8 else 2)
    kset = _KERNEL_SETS.get((fp8, dim, inter))
    if (
        kset is None
        or w13.shape[1] != 2 * inter
        or w13.shape[2] != (dim if fp8 else dim // 2)
        or w2.shape[1] != dim
    ):
        return False
    if tok > min(MAX_TOK, kset.cap):
        return False
    # FP8 is block-scale only: per-tensor/per-channel FP8 scales have other shapes
    if fp8 and (
        not getattr(w13, "is_shuffled", False)
        or not getattr(w2, "is_shuffled", False)
        or getattr(w13_scale, "shape", None)
        != (w13.shape[0], 2 * inter // 128, dim // 128)
        or getattr(w2_scale, "shape", None) != (w13.shape[0], dim // 128, inter // 128)
        or w13_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or not w13_scale.is_contiguous()
        or not w2_scale.is_contiguous()
    ):
        return False
    # 704 = MAX_TOK (64) * 11 slots: the kernels stage the whole topk_ids table in a
    # fixed-size LDS array (MAX_NSLOT in smallm_moe.hip); larger tables would overrun it.
    if topk_ids.shape[1] not in kset.p2 or tok * topk_ids.shape[1] > MAX_TOK * 11:
        return False
    if (
        expert_mask is not None
        or doweight_stage1
        or not activation_is_silu
        or has_bias
        or a1_scale is not None
    ):
        return False
    return True


def smallm_moe_fwd(
    hidden_states,
    w13,
    w2,
    topk_weights,
    topk_ids,
    w13_scale,
    w2_scale,
    swiglu_limit: float = 0.0,
):
    """out[tok, dim] (bf16) = sum_j w_tj * down_e(silu(gate_e(x_t)) * up_e(x_t)); e = topk_ids[t, j].
    swiglu_limit > 0 clamps as aiter does: gate = min(gate, L), up = clamp(up, -L, L).
    w13/w2: fp4x2 [E, 2*inter, 2048] / [E, 4096, inter/2] in aiter shuffle_weight((16,16)) layout;
    w13_scale/w2_scale: e8m0 in e8m0_shuffle layout. Returns None if the workspace cannot be allocated (capture).
    FP8 block-scale: e4m3fn [E, 2*inter, dim] / [E, dim, inter], fp32 [E, 2*inter/128, dim/128] / [E, dim/128, inter/128]
    (dim 4096, or 6144 for GLM-5). Only shapes in _KERNEL_SETS are compiled; check smallm_moe_supported() first."""
    tok, slots = topk_ids.shape
    E, dim = w13.shape[0], hidden_states.shape[1]
    fp8 = w13.dtype == torch.float8_e4m3fn
    inter = w2.shape[2] * (1 if fp8 else 2)
    ws = _workspace(hidden_states.device, slots, inter, dim)
    if ws is None:
        return None
    kk = _get_kernels((fp8, dim, inter))
    hbuf, acc, cnt = ws
    ids = (
        topk_ids
        if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    wts = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    out = torch.empty(tok, dim, dtype=torch.bfloat16, device=hidden_states.device)
    args = Args(
        x.data_ptr(),
        w13.data_ptr(),
        w13_scale.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        ids.data_ptr(),
        wts.data_ptr(),
        hbuf.data_ptr(),
        cnt.data_ptr(),
        out.data_ptr(),
        acc.data_ptr(),
        tok,
        slots,
        E,
        float(swiglu_limit or 0.0),
    )
    stream = torch.cuda.current_stream().cuda_stream
    try:
        kk["p1"].launch(
            tok * slots * kk["p1_blocks_per_slot"], args, stream
        )  # (expert-slot, 16-column slice) blocks
        kk["p2"][slots].launch(
            tok * (dim // 64), args, stream
        )  # (token, 64-row slice) blocks
    except RuntimeError as e:
        if torch.cuda.is_current_stream_capturing():
            raise  # a failed launch inside capture cannot be undone; surface it
        _disable(f"kernel launch failed: {e}")
    return out
