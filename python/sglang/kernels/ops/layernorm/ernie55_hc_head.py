# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SM90+ cluster-based ERNIE 5.5 mHC hc_head collapse kernel."""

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

_HC_HEAD_HIDDEN = 4096
_HC_HEAD_MULT = 4
_CLUSTER_CTAS = 8


@cache_once
def _jit_hc_head_cluster_module(
    cluster_size: int, use_pdl: bool, eps_outside_sqrt: bool
) -> Module:
    args = make_cpp_args(cluster_size, use_pdl, eps_outside_sqrt)
    return load_jit(
        "ernie55_hc_head_cluster",
        *args,
        cuda_files=["ernie55/hc_head_cluster.cuh"],
        cuda_wrappers=[("run", f"sglang::ernie55::HcHeadClusterKernel<{args}>::run")],
    )


def can_use_hc_head_cluster(x: torch.Tensor, max_tokens: int) -> bool:
    """Whether ``x`` matches the SM90+ cluster hc_head fast path."""
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[1] == _HC_HEAD_MULT
        and x.shape[2] == _HC_HEAD_HIDDEN
        and 1 <= x.shape[0] <= max_tokens
    ):
        return False
    return is_arch_support_pdl()


def fused_hc_head_cluster(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    eps_outside_sqrt: bool = True,
) -> torch.Tensor:
    """Cluster-parallel mHC hc_head collapse for ``[T, 4, 4096]`` bf16 input."""
    x_contig = x.contiguous()
    y = torch.empty(
        (x_contig.shape[0], _HC_HEAD_HIDDEN),
        dtype=x_contig.dtype,
        device=x_contig.device,
    )
    _jit_hc_head_cluster_module(
        _CLUSTER_CTAS, is_arch_support_pdl(), bool(eps_outside_sqrt)
    ).run(
        x_contig,
        hc_fn.contiguous(),
        hc_scale.contiguous().reshape(1),
        hc_base.contiguous(),
        y,
        float(norm_eps),
        float(hc_eps),
    )
    return y
