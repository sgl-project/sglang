# SPDX-License-Identifier: Apache-2.0
"""One gated delta rule step for a single token with 128-wide heads."""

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

# Four warps per block put one warp on each of the four schedulers of an SM.
_WARPS = 4


@cache_once
def _jit_gdn_decode_step_module() -> Module:
    args = make_cpp_args(_WARPS, is_arch_support_pdl())
    return load_jit(
        "gdn_decode_step",
        *args,
        cuda_files=["attention/gdn_decode_step.cuh"],
        cuda_wrappers=[("run", f"GdnDecodeStepKernel<{args}>::run")],
    )


def gdn_decode_step(
    proj: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advances state[1, HV, 128, 128] in place from proj [q, k, v, z, b, a] and gates its FP32 output o by z.

    Returns BF16 o * norm_weight * silu(z) [1, HV * 128] and the FP32 partial sums of o^2 [HV, 16]. The output RMSNorm
    is complete once each head is scaled by rsqrt(sum / 128 + eps), which bf16_stream_gemv does.
    """
    heads = A_log.shape[0]
    out = torch.empty((1, heads * 128), dtype=proj.dtype, device=proj.device)
    squares = torch.empty((heads, 16), dtype=torch.float32, device=proj.device)
    _jit_gdn_decode_step_module().run(
        proj, A_log, dt_bias, norm_weight, state, out, squares, num_k_heads
    )
    return out, squares
