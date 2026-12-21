"""Large-M (P prefill) variant of K2 (nvfp4_fp8rope_fused2_d.rope_quantize_write_record): same arguments, same q and
352 B record bytes; each Q warp handles `heads_per_warp` heads of one token with all loads issued before any store
(Rhea, H=64: 4 heads/warp is 43 us at 4864 tokens vs K2's 79 us). kv_quant_scale is accepted and ignored."""

from __future__ import annotations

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

HEADS_PER_WARP = 4


@cache_once
def _module(use_pdl: bool, heads_per_warp: int) -> Module:
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("The fp8rope fused P writer requires SM10x")
    args = make_cpp_args(use_pdl, heads_per_warp)
    return load_jit(
        f"nvfp4_fp8rope_fused2_p_sm10x_h{heads_per_warp}",
        *args,
        cuda_files=[
            "dsa/nvfp4_fp8rope_core.cuh",
            "dsa/nvfp4_fp8rope_fused2_p_writer.cuh",
        ],
        cuda_wrappers=[("write", f"nvfp4_fp8rope_fused_p::WriterKernel<{args}>::run")],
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
    kv_quant_scale,
    quant_scale_q: float = 1.0,
    reserved_skip_index: int = 0,
    page_size: int = 1,
    page_stride_bytes: int | None = None,
    heads_per_warp: int = HEADS_PER_WARP,
) -> None:
    n = loc.shape[0]
    rows = kv_rows.view(kv_rows.shape[0], kv_rows.shape[-1])
    if page_stride_bytes is None:
        page_stride_bytes = page_size * rows.stride(0)
    _module(is_arch_support_pdl(), heads_per_warp).write(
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
