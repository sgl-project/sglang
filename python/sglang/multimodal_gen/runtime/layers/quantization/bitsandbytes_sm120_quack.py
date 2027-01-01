# SPDX-License-Identifier: Apache-2.0
"""SM120 QuACK CuTe-DSL BF16 persistent GEMM and fused SwiGLU for 4-bit bitsandbytes weights.

Keeps weights 100% resident in 4-bit NF4/FP4 storage (zero extra weight VRAM)
by dequantizing each layer directly into a single reusable per-device BF16
scratch buffer via ``torch.ops.bitsandbytes.dequantize_4bit.out`` and
dispatching SM120 QuACK persistent GEMM / fused SwiGLU (``gemm_gated_out`` with
``concat_layout="B"``).
"""

from __future__ import annotations

from functools import cache
from typing import Any

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
    BitsAndBytesLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)

# Shapes whose CuTe-DSL / QuACK kernels have already JIT-compiled eagerly.
# Cold shapes are bypassed during active CUDA graph capture so JIT never runs
# inside stream capture.
_WARMED_SHAPES: set[tuple[str, int, int, int]] = set()
_DEQUANT_SCRATCH: dict[int, torch.Tensor] = {}
_CAPTURED_DEVICES: set[int] = set()
_RETIRED_SCRATCH: list[torch.Tensor] = []


@cache
def _sm120_quack_gemm_interface() -> Any | None:
    try:
        import quack.gemm_interface as quack_gemm_interface

        return quack_gemm_interface
    except Exception:
        return None


@cache
def _bnb_dequant_ops() -> tuple[Any, Any] | None:
    try:
        import bitsandbytes as _bnb  # noqa: F401
        from bitsandbytes.functional import dequantize_blockwise

        dequant_out = torch.ops.bitsandbytes.dequantize_4bit.out
        return dequant_out, dequantize_blockwise
    except Exception:
        return None


@cache
def _is_sm120_188sm_device(device_index: int) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor) == (12, 0) and props.multi_processor_count == 188


def is_sm120_bnb_quack_supported(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return (
        _is_sm120_188sm_device(idx)
        and _sm120_quack_gemm_interface() is not None
        and _bnb_dequant_ops() is not None
    )


def _extract_single_shard_bnb_4bit(
    mod: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, Any, int, int] | None:
    """Return ``(w_shard, quant_state, n, k)`` for a biasless single-GPU 4-bit layer."""
    if mod._forward_hooks or mod._forward_pre_hooks:
        return None
    if getattr(mod, "bias", None) is not None:
        return None
    if getattr(mod, "tp_size", 1) != 1:
        return None
    if not isinstance(getattr(mod, "quant_method", None), BitsAndBytesLinearMethod):
        return None

    w = getattr(mod, "weight", None)
    if (
        w is None
        or not w.is_cuda
        or w.device != x.device
        or getattr(w, "_sglang_layerwise_offloaded", False)
    ):
        return None
    quant_states = getattr(w, "bnb_quant_state", None)
    offsets = getattr(w, "bnb_shard_offsets", None)
    if not isinstance(quant_states, dict) or len(quant_states) != 1 or offsets is None:
        return None
    qs = quant_states.get(0)
    if qs is None or qs.shape is None or len(qs.shape) != 2:
        return None
    if qs.quant_type not in ("nf4", "fp4"):
        return None
    if qs.nested and getattr(qs, "state2", None) is None:
        return None

    start = int(offsets[0])
    stop = int(offsets[1])
    w_shard = w if start == 0 and stop >= w.shape[0] else w[start:stop]
    n, k = int(qs.shape[0]), int(qs.shape[1])
    return w_shard, qs, n, k


def _get_dequant_scratch(
    device: torch.device, needed_elems: int, *, capturing: bool
) -> torch.Tensor | None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _DEQUANT_SCRATCH.get(idx)
    if buf is not None and buf.numel() >= needed_elems:
        if capturing:
            _CAPTURED_DEVICES.add(idx)
        return buf
    if capturing:
        return None
    if buf is not None and idx in _CAPTURED_DEVICES:
        # Keep previously captured scratch storage alive so existing CUDA graphs
        # never observe a freed pointer if a larger shape arrives later.
        _RETIRED_SCRATCH.append(buf)
    buf = torch.empty(needed_elems, device=device, dtype=torch.bfloat16)
    _DEQUANT_SCRATCH[idx] = buf
    return buf


def _dequantize_4bit_into_bf16(
    w_shard: torch.Tensor, quant_state: Any, dst_2d: torch.Tensor
) -> None:
    ops = _bnb_dequant_ops()
    assert ops is not None
    dequant_out, dequantize_blockwise = ops
    absmax = quant_state.absmax
    if quant_state.nested:
        absmax = dequantize_blockwise(absmax, quant_state.state2)
        absmax = absmax.add_(quant_state.offset)
        if absmax.dtype != torch.float32:
            absmax = absmax.float()
    dequant_out(
        w_shard,
        absmax,
        quant_state.blocksize,
        quant_state.quant_type,
        quant_state.shape,
        torch.bfloat16,
        out=dst_2d,
    )


def _should_use_sm120_bnb_quack_linear(role: str, m: int, n: int, k: int) -> bool:
    """Empirically gated SM120 188-SM dispatch predicates for 4-bit + QuACK GEMM.

    Only routes shapes where ``dequantize_4bit.out + quack.gemm`` strictly beats
    zero-copy ``bitsandbytes.matmul_4bit`` on RTX PRO 6000 (SM120).
    """
    if role == "qkv" and n == 13824 and k == 4608:
        return (256 <= m <= 1536) or (4096 <= m <= 5120) or (8192 <= m <= 32768)
    if role == "o" and n == 4608 and k == 4608:
        return (
            (256 <= m <= 768)
            or (4096 <= m <= 4160)
            or (4352 <= m <= 4608)
            or (9472 <= m <= 9728)
        )
    if role == "w2" and n == 4608 and k == 12288:
        return (4096 <= m <= 4160) or (9472 <= m <= 9728)
    return False


def _input_ready(x: torch.Tensor) -> bool:
    if (
        torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or x.ndim < 2
        or (torch.is_grad_enabled() and x.requires_grad)
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") is not torch.bfloat16
        )
        or not request_allows_lossless()
        or not is_sm120_bnb_quack_supported(x.device)
    ):
        return False
    return True


def try_sm120_bnb_quack_linear(
    mod: nn.Module, x: torch.Tensor, role: str
) -> torch.Tensor | None:
    """Execute a biasless 4-bit bitsandbytes linear via SM120 QuACK when faster."""
    if not _input_ready(x):
        return None

    extracted = _extract_single_shard_bnb_4bit(mod, x)
    if extracted is None:
        return None
    w_shard, qs, n, k = extracted

    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, xk = x_2d.shape
    if xk != k or not _should_use_sm120_bnb_quack_linear(role, m, n, k):
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    key = ("linear", m, n, k)
    if key not in _WARMED_SHAPES and capturing:
        return None

    qgi = _sm120_quack_gemm_interface()
    if qgi is None:
        return None

    scratch = _get_dequant_scratch(x.device, n * k, capturing=capturing)
    if scratch is None:
        return None
    w_bf16 = scratch[: n * k].view(n, k)
    _dequantize_4bit_into_bf16(w_shard, qs, w_bf16)

    out_2d = qgi.gemm(x_2d, w_bf16.t())
    _WARMED_SHAPES.add(key)
    return out_2d.view(*x.shape[:-1], n)


def try_sm120_bnb_quack_swiglu(
    w1_mod: nn.Module, w3_mod: nn.Module, x: torch.Tensor
) -> torch.Tensor | None:
    """Fuse ``silu(w1(x)) * w3(x)`` for 4-bit bitsandbytes weights via SM120 QuACK.

    Dequantizes ``w1`` and ``w3`` into a single reusable ``[2*H, K]`` BF16
    scratch view (zero extra weight VRAM) and runs one fused
    ``quack.gemm_gated_out(..., activation="swiglu", concat_layout="B")``.
    """
    if not _input_ready(x):
        return None

    ext1 = _extract_single_shard_bnb_4bit(w1_mod, x)
    ext3 = _extract_single_shard_bnb_4bit(w3_mod, x)
    if ext1 is None or ext3 is None:
        return None
    w1_shard, qs1, n1, k1 = ext1
    w3_shard, qs3, n3, k3 = ext3
    if n1 != n3 or k1 != k3:
        return None

    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m, xk = x_2d.shape
    n_total = 2 * n1
    if xk != k1 or m < 64 or m > 32768 or n_total % 256 != 0 or k1 % 128 != 0:
        return None

    capturing = torch.cuda.is_current_stream_capturing()
    key = ("swiglu", m, n_total, k1)
    if key not in _WARMED_SHAPES and capturing:
        return None

    qgi = _sm120_quack_gemm_interface()
    if qgi is None:
        return None

    needed = n_total * k1
    scratch = _get_dequant_scratch(x.device, needed, capturing=capturing)
    if scratch is None:
        return None
    w13_bf16 = scratch[:needed].view(n_total, k1)
    _dequantize_4bit_into_bf16(w1_shard, qs1, w13_bf16[:n1])
    _dequantize_4bit_into_bf16(w3_shard, qs3, w13_bf16[n1:])

    out_2d = torch.empty((m, n1), device=x.device, dtype=torch.bfloat16)
    qgi.gemm_gated_out(
        x_2d,
        w13_bf16.t(),
        None,
        out_2d,
        activation="swiglu",
        concat_layout="B",
    )
    _WARMED_SHAPES.add(key)
    return out_2d.view(*x.shape[:-1], n1)
