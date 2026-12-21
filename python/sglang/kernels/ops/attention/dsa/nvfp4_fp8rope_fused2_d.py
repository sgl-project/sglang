"""K2 split (K role on 2 warps/token, 2 lanes per NoPE block): fused single-quantization D writer: q RoPE + FP8 q_out [T,H,576] and the K record in ONE launch, mirroring nvfp4_trtrow_d.rope_quantize_write (same arguments and call site). The K part writes the 352 B
nvfp4.fp8rope record straight from the BF16 k_nope and the RoPE'd BF16 k_pe: exactly one quantization (no E4M3 -> BF16 -> record double rounding). q_out is bit-identical to rope_quantize_write's by construction.
kv_rows: uint8 [slots, 352] (one layer's record pool); kv_quant_scale is accepted for call-site compatibility and ignored (the record has no global scale)."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# SGLANG_DSA_D_WRITER_EARLY_TRIGGER=1: PDL trigger at kernel entry (before the wait) instead of after the loads.
_EARLY_TRIGGER = os.environ.get("SGLANG_DSA_D_WRITER_EARLY_TRIGGER", "0") == "1"


@cache_once
def _module(use_pdl: bool, early_trigger: bool = False) -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The fp8rope fused D writer requires SM10x")
    # Off: the same template arguments (and module) as before the knob existed.
    args = make_cpp_args(use_pdl, True) if early_trigger else make_cpp_args(use_pdl)
    if early_trigger:
        logging.getLogger(__name__).info(
            "SGLANG_DSA_D_WRITER_EARLY_TRIGGER engaged pdl=%d", int(use_pdl)
        )
    return load_jit(
        "nvfp4_fp8rope_fused2_d_sm10x",
        *args,
        cuda_files=[
            "dsa/nvfp4_fp8rope_core.cuh",
            "dsa/nvfp4_fp8rope_fused2_d_writer.cuh",
        ],
        cuda_wrappers=[
            ("write", f"nvfp4_fp8rope_fused_d::WriterKernel<{args}>::run"),
            ("write_debug", f"nvfp4_fp8rope_fused_d::WriterKernel<{args}>::run_debug"),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def rope_quantize_write_record(
    q_nope,
    q_pe,
    k_nope,
    k_pe,
    cos_sin_cache,
    positions,
    loc,
    q_out,
    kv_rows,
    kv_quant_scale=None,
    quant_scale_q: float = 1.0,
    reserved_skip_index: int = 0,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
    debug_pe: torch.Tensor | None = None,
) -> None:
    n = loc.shape[0]
    rows = kv_rows.view(kv_rows.shape[0], kv_rows.shape[-1])
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    if kv_quant_scale is None:
        kv_quant_scale = torch.ones(1, dtype=torch.float32, device=loc.device)
    m = _module(is_arch_support_pdl(), _EARLY_TRIGGER)
    a = (
        q_nope,
        q_pe,
        k_nope.view(n, -1),
        k_pe.view(n, -1),
        cos_sin_cache,
        positions,
        loc,
        q_out,
        rows,
        kv_quant_scale,
        quant_scale_q,
        reserved_skip_index,
        page_size,
        page_stride_bytes,
    )
    if debug_pe is None:
        m.write(*a)
    else:
        m.write_debug(*a, debug_pe)
