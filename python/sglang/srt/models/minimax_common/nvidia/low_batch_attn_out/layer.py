# SPDX-License-Identifier: Apache-2.0
"""Binds the low-latency o_proj to a ``MiniMaxM3Attention`` layer.

``SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ=1`` runs o_proj of the 1-32 row calls of a
TP4 or TP8 MiniMax-M3.1 layer through the low-latency MXFP8 GEMM; any other
layer, backend or row count keeps the layer's own linear method. With the
switch on, the MSA-v1 Q8KV4 decode attention writes o_proj's MXFP8 input
itself at those row counts, so no quantize kernel runs in between.
``SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ_COMPARE=1`` also runs the stock o_proj on
eager (non-captured) calls and logs the output error.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

MAX_ROWS = 32
# Attention DP ranks (o_proj K = 8192) also take 33-64 rows: one 64-row tile runs
# in about 9 us against about 26 us for a quantize plus the stock GEMM.
WIDE_Q_SIZE = 8192
WIDE_MAX_ROWS = 64
HIDDEN = 6144
# 16 query heads x 128 per TP4 rank, 8 per TP8 rank, all 64 under attention DP.
Q_SIZES = (2048, 1024, 8192)
_compare_calls = 0
_announced = False


def enabled() -> bool:
    """Whether the switch is on. Off in the batch-invariant and deterministic
    modes: the fixed tactics change split-K with the row count, and the
    attention's MXFP8 output only feeds this o_proj. Callers read it once at
    init."""
    if not envs.SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ.get():
        return False
    from sglang.srt.layers.quantization.mxfp8_input import (
        batch_invariant_or_deterministic,
    )

    return not batch_invariant_or_deterministic()


def serves(rows: int, q_size: int = 0) -> bool:
    """Whether a call of ``rows`` rows into an o_proj of input width ``q_size``
    is in the low-latency o_proj's range."""
    return 0 < rows <= (WIDE_MAX_ROWS if q_size == WIDE_Q_SIZE else MAX_ROWS)


def dense_backend_fits() -> bool:
    """Whether this is an SM100 device with MXFP8 linears loaded for a GEMM
    backend that keeps the weight K-major with 128x4 swizzled scales
    (flashinfer_cutlass, the default of aggregated MiniMax-M3.1 servers, or
    flashinfer_cutedsl, the default of decode servers). The attention writes
    MXFP8 only for such an o_proj."""
    from sglang.srt.layers.quantization.fp8_utils import (
        resolve_mxfp8_dense_gemm_backend,
    )

    if not get_platform().is_sm100:
        return False
    try:
        backend = resolve_mxfp8_dense_gemm_backend()
    except RuntimeError:
        return False
    return backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl()


class LowBatchOProj(NamedTuple):
    weight: torch.Tensor  # [HIDDEN, q_size] E4M3, K-major
    weight_scale: torch.Tensor  # 128x4 swizzled UE8M0

    def run(self, x: Union[torch.Tensor, Mxfp8SwizzledInput]) -> torch.Tensor:
        """o_proj's BF16 output [rows, HIDDEN] of the attention output ``x``:
        BF16 [rows, q_size], or already MXFP8 as ``Mxfp8SwizzledInput``."""
        from .o_proj import o_proj_gemm

        if isinstance(x, Mxfp8SwizzledInput):
            act, act_scale = x
        else:
            from flashinfer import mxfp8_quantize

            act, act_scale = mxfp8_quantize(
                x.reshape(-1, self.weight.shape[1]),
                is_sf_swizzled_layout=True,
                alignment=32,
                enable_pdl=True,
            )
        out = torch.empty(act.shape[0], HIDDEN, dtype=torch.bfloat16, device=act.device)
        o_proj_gemm(self.weight, self.weight_scale, act, act_scale, out)
        return out


def _unsupported_reason(o_proj) -> Optional[str]:
    if not get_platform().is_sm100:
        return "the low-latency MXFP8 GEMM needs an SM100 device"
    if getattr(o_proj, "bias", None) is not None:
        return "o_proj has a bias"
    weight = getattr(o_proj, "weight", None)
    scale = getattr(o_proj, "weight_scale_inv_swizzled", None)
    if weight is None or scale is None:
        return (
            "o_proj is not an MXFP8 linear on the flashinfer_cutlass or "
            "flashinfer_cutedsl GEMM backend (--fp8-gemm-backend)"
        )
    if weight.dtype != torch.float8_e4m3fn or tuple(weight.shape) not in {
        (HIDDEN, q_size) for q_size in Q_SIZES
    }:
        return f"o_proj weight {tuple(weight.shape)} {weight.dtype} (TP4, TP8 or attention DP only)"
    if not weight.is_contiguous() or weight.data_ptr() % 16:
        return "o_proj weight is not contiguous and 16-byte aligned"
    if scale.numel() != HIDDEN * weight.shape[1] // 32 or scale.data_ptr() % 32:
        return f"o_proj scale has {scale.numel()} bytes"
    return None


def get_low_batch_o_proj(attn) -> Optional[LowBatchOProj]:
    """The layer's low-latency o_proj, built on first use; None when the
    layer does not fit (logged once per layer). Build it outside graph capture:
    the first call compiles the three tiles."""
    built = getattr(attn, "_low_batch_o_proj", False)
    if built is not False:
        return built
    reason = _unsupported_reason(attn.o_proj)
    if reason is not None:
        logger.warning(
            "MiniMax-M3 low-batch o_proj off for layer %s: %s",
            attn.attn.layer_id,
            reason,
        )
        attn._low_batch_o_proj = None
        return None
    from .o_proj import compile_all

    weight = attn.o_proj.weight.data
    compile_all(weight.device.index, weight.shape[1])
    attn._low_batch_o_proj = LowBatchOProj(
        weight, attn.o_proj.weight_scale_inv_swizzled.data.view(torch.uint8)
    )
    # The low-batch sparse attention prefetches these into L2 past eight rows.
    attn.attn.low_batch_o_proj_weights = tuple(attn._low_batch_o_proj)
    return attn._low_batch_o_proj


def announce(attn, rows: int, prequantized: bool) -> None:
    """Log once per process that the low-latency o_proj took a call."""
    global _announced
    if _announced:
        return
    _announced = True
    logger.info(
        "MiniMax-M3 low-batch o_proj runs on the low-latency MXFP8 GEMM "
        "(first: layer %s, %d rows, input %s)",
        attn.attn.layer_id,
        rows,
        "MXFP8 from the attention" if prequantized else "BF16, quantized here",
    )


def dequant_mxfp8(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP32 value of MXFP8 ``data`` [rows <= 128, columns] with UE8M0
    ``scale`` in the 128x4 swizzled layout of one 128-row tile."""
    rows, columns = data.shape
    row = torch.arange(rows, device=data.device)[:, None]
    block = torch.arange(columns // 32, device=data.device)[None, :]
    at = (block // 4) * 512 + (row % 32) * 16 + (row // 32) * 4 + block % 4
    code = scale.view(torch.uint8).flatten()[at].float()
    factor = torch.where(code > 0, torch.exp2(code - 127.0), torch.zeros_like(code))
    return (data.float().view(rows, -1, 32) * factor[:, :, None]).view(rows, columns)


def as_bf16(x: Union[torch.Tensor, Mxfp8SwizzledInput]) -> torch.Tensor:
    """The attention output as the stock linear takes it: BF16, dequantized
    when the attention wrote it as ``Mxfp8SwizzledInput``."""
    if isinstance(x, Mxfp8SwizzledInput):
        return dequant_mxfp8(*x).to(torch.bfloat16)
    return x


def log_compare(attn, rows: int, out: torch.Tensor, ref: torch.Tensor) -> None:
    """Log the low-latency o_proj against the stock one (eager calls only)."""
    global _compare_calls
    _compare_calls += 1
    if _compare_calls > 400 and _compare_calls % 100:
        return
    a, b = out.float(), ref.float()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
    logger.info(
        "m3_lowbatch_oproj compare layer=%s rows=%d cos=%.6f max_abs=%.4g ref_max=%.4g",
        attn.attn.layer_id,
        rows,
        cos.item(),
        (a - b).abs().max().item(),
        b.abs().max().item(),
    )
