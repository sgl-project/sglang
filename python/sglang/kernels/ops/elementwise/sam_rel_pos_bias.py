"""SAM relative-position bias kernel wrapper."""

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


@cache_once
def _jit_sam_rel_pos_bias_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "sam_rel_pos_bias",
        *args,
        cuda_files=["elementwise/sam_rel_pos_bias.cuh"],
        cuda_wrappers=[("sam_rel_pos_bias", f"sam_rel_pos_bias<{args}>")],
    )


def sam_rel_pos_bias(rel_h: torch.Tensor, rel_w: torch.Tensor) -> torch.Tensor:
    """Materialize decomposed SAM relative-position bias.

    ``rel_h`` is ``[B, H, Q, KH, 1]`` and ``rel_w`` ``[B, H, Q, 1, KW]``, both
    bf16 on CUDA with ``KW % 8 == 0`` and ``rel_w`` contiguous along ``KW``;
    returns ``[B, H, Q, KH * KW]``.
    """
    module = _jit_sam_rel_pos_bias_module()
    batch, heads, queries, key_height, _ = rel_h.shape
    key_width = rel_w.shape[-1]
    output = torch.empty(
        batch,
        heads,
        queries,
        key_height * key_width,
        dtype=rel_h.dtype,
        device=rel_h.device,
    )
    module.sam_rel_pos_bias(output, rel_h, rel_w)
    return output
