"""gfx950 FP8 block-scale MoE gate/up GEMM for decode-sized batches (GLM-5.3-Flash FP8 at TP4: hidden 4096, per-rank intermediate 512, top-8 plus the fused shared expert).

aiter's CK gate/up kernel (`ck_moe_stage1`) costs a step more at every multiple of 64 distinct experts in the batch.
Here aiter still sorts the routes, quantizes the activations and runs the down stage, and one HIP kernel (source
`gate_up.hip` next to this file, compiled with hipcc at first use) replaces its gate/up stage: one wave per block of
16 sorted rows of one expert and 16 gate plus 16 up columns, with a cost linear in the number of expert blocks.
Operands are consumed in aiter's layouts (FP8 activations with a scale per 128 columns, shuffled FP8 weights with
fp32 128x128 tile scales, the sorted ids of its routing), and the output is aiter's [tokens, slots, 512] bf16.

`install()` rebinds `aiter.fused_moe.ck_moe_stage1` to a wrapper that takes the calls of this shape and hands every
other one to aiter unchanged, so every caller of aiter's `fused_moe` gets it. On by default;
SGLANG_ROCM_MOE_GATE_UP=0 turns it off. Other shapes, row counts outside MIN_ROWS..MAX_ROWS, and any build, load or
operand mismatch keep aiter's gate/up stage.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import subprocess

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
_SRC = os.path.join(_DIR, "gate_up.hip")
DIM, INTER, SLOTS, BLOCK_M = 4096, 512, 9, 16
NSTRIP = INTER // 16
# Rows (tokens) of a call that take the kernel; measured against aiter's CK kernels inside this range.
MIN_ROWS = 6
MAX_ROWS = 96

_kernels: dict = {}
_available = None
_disabled_reason = None
_installed = False
logger = logging.getLogger(__name__)


class Args(ctypes.Structure):
    _pack_ = 1
    _fields_ = (
        [
            (n, ctypes.c_void_p)
            for n in ("a1", "a1s", "w1", "w1s", "sid", "seid", "nvalid", "out")
        ]
        + [(n, ctypes.c_int32) for n in ("M", "topk", "nblk")]
        + [("limit", ctypes.c_float)]
    )


assert ctypes.sizeof(Args) == 80, ctypes.sizeof(
    Args
)  # must match static_assert(sizeof(Args) == 80) in gate_up.hip


def gate_up_enabled() -> bool:
    """True unless SGLANG_ROCM_MOE_GATE_UP=0, when the device is exactly gfx950 on ROCm >= 7.2 (the kernel uses the
    scaled FP8 MFMA 16x16x128), hipcc is present, and no failure has disabled the kernel in this process."""
    global _available
    if not envs.SGLANG_ROCM_MOE_GATE_UP.get():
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


def _disable(reason):
    global _disabled_reason
    _disabled_reason = reason
    logger.warning(
        "moe gate_up: disabling the gfx950 gate/up GEMM, aiter's gate/up stage stays in use: %s",
        reason,
    )


def _get_kernel():
    """The compiled kernel, or None after a build or load failure (which disables the kernel for the process)."""
    if "gemm" not in _kernels:
        try:
            mod = build_gfx950_module(_SRC, "sglang_moe_gate_up_")
            _kernels["gemm"] = HipKernel(mod, "gate_up_gemm")
        except (OSError, subprocess.CalledProcessError) as e:
            detail = getattr(e, "stderr", None) or str(e)
            _disable(f"hipcc failed: {detail.strip()[-400:]}")
            return None
        except RuntimeError as e:
            _disable(str(e))
            return None
        logger.info("moe gate_up: gfx950 gate/up GEMM kernel active")
    return _kernels["gemm"]


def gate_up_supported(
    hidden_states,
    w1,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    block_m,
    a1_scale,
    w1_scale,
    sorted_weights,
    quant_type,
    activation,
) -> bool:
    """Operand gate of one stage-1 call. There is no model-name check: any call with this shape and aiter's
    block-scale FP8 layout takes the kernel, every other one keeps aiter's `ck_moe_stage1`."""
    if not gate_up_enabled():
        return False
    import aiter

    if (
        quant_type != aiter.QuantType.per_1x128
        or activation != aiter.ActivationType.Silu
        or sorted_weights is not None
        or topk != SLOTS
        or block_m != BLOCK_M
    ):
        return False
    fp8, f32, i32 = torch.float8_e4m3fn, torch.float32, torch.int32
    if (
        getattr(hidden_states, "dtype", None) != fp8
        or hidden_states.dim() != 2
        or hidden_states.shape[1] != DIM
        or not MIN_ROWS <= hidden_states.shape[0] <= MAX_ROWS
    ):
        return False
    rows = hidden_states.shape[0]
    if (
        getattr(w1, "dtype", None) != fp8
        or w1.dim() != 3
        or tuple(w1.shape[1:]) != (2 * INTER, DIM)
        or not getattr(w1, "is_shuffled", False)
        or getattr(w1_scale, "dtype", None) != f32
        or tuple(w1_scale.shape) != (w1.shape[0], 2 * INTER // 128, DIM // 128)
        or getattr(a1_scale, "dtype", None) != f32
        or a1_scale.numel() != rows * (DIM // 128)
    ):
        return False
    if (
        getattr(out, "dtype", None) != torch.bfloat16
        or out.numel() != rows * SLOTS * INTER
        or sorted_token_ids.dtype != i32
        or sorted_expert_ids.dtype != i32
        or num_valid_ids.dtype != i32
        # The kernel, like aiter's, reads sorted ids only inside the valid blocks (num_valid_ids[0] rows, a
        # multiple of the block), so the buffer need not hold a full block per entry of sorted_expert_ids:
        # SGLang's small-batch sort allocates it a few rows short of that.
        or sorted_token_ids.numel() < rows * SLOTS
    ):
        return False
    return all(
        t.is_contiguous()
        for t in (
            hidden_states,
            w1,
            w1_scale,
            a1_scale,
            out,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
        )
    )


def gate_up(
    hidden_states,
    w1,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    a1_scale,
    w1_scale,
    limit: float,
) -> bool:
    """out[token, slot, 512] (bf16) = silu(min(gate, limit)) * clamp(up, -limit, limit) of every sorted route, as
    aiter's `ck_moe_stage1` writes it. Returns False, with nothing launched, when the kernel is not available.
    Call only after gate_up_supported()."""
    kernel = _get_kernel()
    if kernel is None:
        return False
    nblk = sorted_expert_ids.numel()
    args = Args(
        hidden_states.data_ptr(),
        a1_scale.data_ptr(),
        w1.data_ptr(),
        w1_scale.data_ptr(),
        sorted_token_ids.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        out.data_ptr(),
        hidden_states.shape[0],
        SLOTS,
        nblk,
        limit,
    )
    try:
        # one single-wave workgroup per (block of 16 sorted rows, strip of 16 gate and 16 up columns)
        kernel.launch(
            nblk * NSTRIP, args, torch.cuda.current_stream().cuda_stream, block=64
        )
    except RuntimeError as e:
        if torch.cuda.is_current_stream_capturing():
            raise  # a failed launch inside capture cannot be undone; surface it
        _disable(f"kernel launch failed: {e}")
        return False
    return True


def install() -> bool:
    """Route aiter's CK gate/up stage through this module. Idempotent. Returns whether the wrapper is installed.

    aiter binds `ck_moe_stage1` into its cached per-shape configs and compares the bound function with the module
    global to decide whether to pass the SwiGLU clamp, so the global is rebound and its caches are cleared together."""
    global _installed
    if _installed:
        return True
    if not gate_up_enabled():
        return False
    try:
        import aiter.fused_moe as fm

        stage1 = fm.ck_moe_stage1
        normalize_limit = fm.normalize_swiglu_limit
        fm.get_2stage_cfgs.cache_clear
    except (ImportError, AttributeError) as e:
        _disable(f"aiter does not expose its gate/up stage as expected: {e}")
        return False

    def ck_moe_stage1(
        hidden_states,
        w1,
        w2,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        out,
        topk,
        block_m,
        a1_scale,
        w1_scale,
        *args,
        **kwargs,
    ):
        if (
            not args
            and _disabled_reason is None
            and gate_up_supported(
                hidden_states,
                w1,
                sorted_token_ids,
                sorted_expert_ids,
                num_valid_ids,
                out,
                topk,
                block_m,
                a1_scale,
                w1_scale,
                kwargs.get("sorted_weights"),
                kwargs.get("quant_type"),
                kwargs.get("activation"),
            )
        ):
            limit = kwargs.get("swiglu_limit")
            limit = normalize_limit(limit) if limit else None
            if gate_up(
                hidden_states,
                w1,
                sorted_token_ids,
                sorted_expert_ids,
                num_valid_ids,
                out,
                a1_scale,
                w1_scale,
                math.inf if limit is None else float(limit),
            ):
                return out
        return stage1(
            hidden_states,
            w1,
            w2,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            out,
            topk,
            block_m,
            a1_scale,
            w1_scale,
            *args,
            **kwargs,
        )

    ck_moe_stage1.__wrapped__ = stage1
    fm.ck_moe_stage1 = ck_moe_stage1
    for cached in vars(
        fm
    ).values():  # every cached config that may hold the old function
        clear = getattr(cached, "cache_clear", None)
        if callable(clear):
            clear()
    _installed = True
    logger.info(
        "moe gate_up: aiter's CK gate/up stage goes through the gfx950 gate/up GEMM for %d to %d rows",
        MIN_ROWS,
        MAX_ROWS,
    )
    return True
