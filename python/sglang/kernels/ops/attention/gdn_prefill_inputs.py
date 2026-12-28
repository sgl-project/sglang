"""Gated DeltaNet prefill inputs: causal conv, SiLU, Q/K L2 norm, and gates in one launch."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 128


class GdnPrefillInputs(NamedTuple):
    q: torch.Tensor  # [T, HK, 128] BF16, unit L2 norm
    k: torch.Tensor  # [T, HK, 128] BF16, unit L2 norm
    v: torch.Tensor  # [T, HV, 128] BF16
    alpha: torch.Tensor  # [T, HV] FP32, state decay of each row
    beta: torch.Tensor  # [T, HV] FP32


@cache_once
def _jit_gdn_prefill_inputs_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "gdn_prefill_inputs",
        *args,
        cuda_files=["attention/gdn_prefill_inputs.cuh"],
        cuda_wrappers=[("gdn_prefill_inputs", f"gdn_prefill_inputs<{args}>")],
    )


def gdn_prefill_inputs(
    proj: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    length: torch.Tensor,
    conv_tail: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
) -> GdnPrefillInputs:
    """Prepare one sequence for a gated delta rule prefill.

    `proj` is the packed BF16 projection [T, q | k | v | z | b | a] with 128-wide
    heads and T a multiple of 16, `conv_weight` the FP32 depthwise weight [C, 4], and `length` a device
    int32 [1] with the number of valid rows. `conv_tail` [C, 3] receives the last
    three valid rows of q | k | v before the convolution, zero-filled on the left.
    """
    rows = proj.shape[0]
    q = proj.new_empty((rows, num_k_heads, _HEAD_DIM))
    k = torch.empty_like(q)
    v = proj.new_empty((rows, num_v_heads, _HEAD_DIM))
    alpha = proj.new_empty((rows, num_v_heads), dtype=torch.float32)
    beta = torch.empty_like(alpha)
    _jit_gdn_prefill_inputs_module().gdn_prefill_inputs(
        proj,
        conv_weight,
        A_log,
        dt_bias,
        length,
        q,
        k,
        v,
        alpha,
        beta,
        conv_tail,
    )
    return GdnPrefillInputs(q=q, k=k, v=v, alpha=alpha, beta=beta)
