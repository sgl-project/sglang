# Copyright 2023-2026 SGLang Team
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
"""Fused SwiGLU (SiLU + mul) + per-row dynamic FP8 E4M3 quantization for dense MLPs."""

from __future__ import annotations

from typing import Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


@cache_once
def _jit_silu_per_token_fp8_module():
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "silu_and_mul_per_token_quant_fp8",
        *args,
        cuda_files=["gemm/silu_and_mul_per_token_quant_fp8.cuh"],
        cuda_wrappers=[
            ("run", f"silu_and_mul_per_token_quant_fp8::Kernel<{args}>::run")
        ],
    )


@cache_once
def _supports_cluster4() -> bool:
    arch = current_arch()
    if arch.cuda is None or not arch.cuda.supports_cluster:
        return False
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    try:
        return get_max_active_clusters(cluster_size=4, occupancy=1) > 0
    except (NoSchedulableClustersError, RuntimeError):
        return False


def silu_and_mul_per_token_quant_fp8(
    gate_up: torch.Tensor,
    *,
    ctas_per_row: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse BF16-rounded SwiGLU(gate_up) with per-token dynamic FP8 E4M3 quantization.

    Args:
        gate_up: [M, 2*K] contiguous BF16 CUDA tensor with K % 8 == 0.
        ctas_per_row: Optional override (1, 2, or 4); auto-selects 4-CTA cluster for
            small decode batches (M <= 64) on cluster-capable GPUs, 1-CTA register-cached
            otherwise.

    Returns:
        (output_q [M, K] float8_e4m3fn, output_s [M, 1] float32)
    """
    m, two_k = gate_up.shape
    k = two_k // 2
    output_q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=gate_up.device)
    output_s = torch.empty((m, 1), dtype=torch.float32, device=gate_up.device)
    if m == 0 or k == 0:
        return output_q, output_s

    if ctas_per_row is None:
        # 4-CTA cooperative cluster hides row-wide amax latency and raises SM occupancy
        # on small decode batches (M <= 64) for wide MLPs (e.g. K=28672).
        if m <= 64 and k >= 8192 and _supports_cluster4():
            ctas_per_row = 4
        else:
            ctas_per_row = 1

    _jit_silu_per_token_fp8_module().run(gate_up, output_q, output_s, int(ctas_per_row))
    return output_q, output_s
