"""ROCm index-K store of the FP4 indexer into the split FlyDSL layout (payload and scale buffers)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_gfx1250_supported

from .utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_index_k_split_module(
    head_dim: int, rope_dim: int, page_size: int, ratio: int, page8: bool
) -> Module:
    # gfx1250 stores the natural layout its OPUS MQA-logits kernels read
    natural = is_gfx1250_supported()
    args = make_cpp_args(
        head_dim, rope_dim, page_size, ratio, page8, natural, is_arch_support_pdl()
    )
    return load_jit(
        make_name("index_k_rope_pack_split"),
        *args,
        cuda_files=["deepseek_v4/fp4_indexer_rope_hip.cuh"],
        cuda_wrappers=[("index_k_split", f"FlashIndexKSplitKernel<{args}>::run")],
    )


def index_k_norm_rope_pack_store_split(
    input: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    payload: torch.Tensor,
    scale: torch.Tensor,
    *,
    ratio: int,
    page8: bool = False,
) -> None:
    """`fp4_indexer_rope.index_k_norm_rope_pack_store` into the split
    FlyDSL K layout (payload [npages, 1, 4, page_size, 16], scale [npages, 1, 4,
    page_size] uint8), with page8 each page as eight row-group 8-slot pages; the bytes
    equal store_fp4_index_k_cache_split's."""
    head_dim = input.shape[-1]
    page_size = payload.shape[3]
    assert payload.shape[1:] == (1, 4, page_size, 16), payload.shape
    assert scale.shape[1:] == (1, 4, page_size), scale.shape
    _jit_index_k_split_module(
        head_dim, freqs_cis.shape[-1], page_size, ratio, page8
    ).index_k_split(
        input,
        norm_weight,
        freqs_cis,
        positions,
        loc,
        payload.view(torch.uint8),
        scale,
        float(eps),
    )
