"""JIT-compiled Mamba KV cache transfer kernel.

Provides ``transfer_kv_mamba_pf_lf`` (load: page_first -> layer_first)
and ``transfer_kv_mamba_lf_pf`` (backup: layer_first -> page_first).

Uses the shared ``load_jit`` + ``cache_once`` infrastructure from
``sglang.kernels.jit.utils`` — the same mechanism used by ``hicache.py``
for MHA/MLA staged write-back kernels.  This ensures consistent
content-addressed caching, CUDA arch detection, and multi-worker
JIT compilation behavior across all JIT kernels.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)


@cache_once
def _jit_transfer_mamba_module() -> Module:
    return load_jit(
        "transfer_mamba",
        cuda_files=["kvcacheio/transfer_mamba.cuh"],
        cuda_wrappers=[
            ("transfer_kv_mamba_pf_lf", "&TransferMambaKernel::run_pf_lf"),
            ("transfer_kv_mamba_lf_pf", "&TransferMambaKernel::run_lf_pf"),
            (
                "transfer_kv_mamba_pf_lf_bf16_to_fp32",
                "&TransferMambaKernel::run_pf_lf_bf16_to_fp32",
            ),
            (
                "transfer_kv_mamba_lf_pf_fp32_to_bf16",
                "&TransferMambaKernel::run_lf_pf_fp32_to_bf16",
            ),
            (
                "transfer_kv_mamba_pf_lf_dequant_int8",
                "&TransferMambaKernel::run_pf_lf_dequant_int8",
            ),
            (
                "transfer_kv_mamba_lf_pf_quant_int8",
                "&TransferMambaKernel::run_lf_pf_quant_int8",
            ),
        ],
    )


@debug_kernel_api
def transfer_kv_mamba_pf_lf(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    item_size: int,
    src_layout_dim: int,
    num_warps_per_item: int = 32,
):
    module = _jit_transfer_mamba_module()
    module.transfer_kv_mamba_pf_lf(
        src,
        dst,
        src_indices,
        dst_indices,
        layer_id,
        item_size,
        src_layout_dim,
    )


@debug_kernel_api
def transfer_kv_mamba_lf_pf(
    src_ptrs: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    item_size: int,
    dst_layout_dim: int,
    num_layers: int,
    num_warps_per_item: int = 32,
):
    module = _jit_transfer_mamba_module()
    module.transfer_kv_mamba_lf_pf(
        src_ptrs,
        dst,
        src_indices,
        dst_indices,
        item_size,
        dst_layout_dim,
        num_layers,
    )


@debug_kernel_api
def transfer_kv_mamba_pf_lf_bf16_to_fp32(
    src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    num_elems: int,
    src_layout_dim: int,
):
    module = _jit_transfer_mamba_module()
    module.transfer_kv_mamba_pf_lf_bf16_to_fp32(
        src,
        dst,
        src_indices,
        dst_indices,
        layer_id,
        num_elems,
        src_layout_dim,
    )


@debug_kernel_api
def transfer_kv_mamba_lf_pf_fp32_to_bf16(
    src_ptrs: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    num_elems: int,
    dst_layout_dim: int,
    num_layers: int,
):
    module = _jit_transfer_mamba_module()
    module.transfer_kv_mamba_lf_pf_fp32_to_bf16(
        src_ptrs,
        dst,
        src_indices,
        dst_indices,
        num_elems,
        dst_layout_dim,
        num_layers,
    )


@debug_kernel_api
def transfer_kv_mamba_pf_lf_dequant_int8(
    src: torch.Tensor,
    scale_src: torch.Tensor,
    dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    num_heads: int,
    head_v_dim: int,
    head_k_dim: int,
    data_layout_elems: int,
    scale_layout_elems: int,
):
    module = _jit_transfer_mamba_module()
    module.transfer_kv_mamba_pf_lf_dequant_int8(
        src,
        scale_src,
        dst,
        src_indices,
        dst_indices,
        layer_id,
        num_heads,
        head_v_dim,
        head_k_dim,
        data_layout_elems,
        scale_layout_elems,
    )


@debug_kernel_api
def transfer_kv_mamba_lf_pf_quant_int8(
    src_ptrs: torch.Tensor,
    dst: torch.Tensor,
    scale_dst: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    num_heads: int,
    head_v_dim: int,
    head_k_dim: int,
    data_layout_elems: int,
    scale_layout_elems: int,
    num_layers: int,
):
    module = _jit_transfer_mamba_module()
    module.transfer_kv_mamba_lf_pf_quant_int8(
        src_ptrs,
        dst,
        scale_dst,
        src_indices,
        dst_indices,
        num_heads,
        head_v_dim,
        head_k_dim,
        data_layout_elems,
        scale_layout_elems,
        num_layers,
    )
