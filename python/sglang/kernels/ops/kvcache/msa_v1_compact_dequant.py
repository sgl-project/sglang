"""Native compact NVFP4-to-FP8 gather/dequant for MSA-v1 decode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_dequant_module() -> Module:
    if not current_arch().is_sm(10):
        raise RuntimeError(
            f"MSA-v1 compact NVFP4 dequant requires CUDA SM10x, got {current_arch()}"
        )
    return load_jit(
        "msa_v1_compact_nvfp4_dequant",
        cuda_files=["minimax/msa_v1/attn/dequant.cuh"],
        cuda_wrappers=[
            (
                "gather_dequant_pair",
                "msa_v1::attn::compact_q8k8::dequant::gather_dequant_pair",
            ),
            (
                "full_page_dequant",
                "msa_v1::attn::compact_q8k8::dequant::full_page_dequant",
            ),
        ],
        cuda_arch_policy="specific",
    )


def gather_dequant_nvfp4_topk_pages_pair(
    packed_k: torch.Tensor,
    packed_v: torch.Tensor,
    scale_k: torch.Tensor,
    scale_v: torch.Tensor,
    global_scale: torch.Tensor,
    page_table: torch.Tensor,
    topk_qht: torch.Tensor,
    query_seq_lens: torch.Tensor,
    output_k: torch.Tensor,
    output_v: torch.Tensor,
    *,
    q_len_per_req: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather K/V TopK pages and dequantize both caches in one CUDA launch."""
    _jit_dequant_module().gather_dequant_pair(
        packed_k,
        packed_v,
        scale_k,
        scale_v,
        global_scale,
        page_table,
        topk_qht,
        query_seq_lens,
        output_k,
        output_v,
        q_len_per_req,
    )
    return output_k, output_v


def dequant_nvfp4_page_table(
    packed_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    global_scale: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Dequantize active index pages into a physical-page-aligned FP8 mirror."""
    _jit_dequant_module().full_page_dequant(
        packed_cache,
        scale_cache,
        global_scale,
        page_table,
        seq_lens,
        out,
    )
    return out


__all__ = [
    "dequant_nvfp4_page_table",
    "gather_dequant_nvfp4_topk_pages_pair",
]
