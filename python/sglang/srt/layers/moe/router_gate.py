# Copyright 2026 SGLang Team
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
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.gemm.bf16_fp32 import (
    linear_bf16_fp32,
    mark_hpc_bf16xfp32_gemm_enabled,
)
from sglang.kernels.ops.gemm.tiny_gemm import (
    tiny_gemm_bf16,
    tiny_router_gemm_max_tokens,
)
from sglang.srt.environ import envs
from sglang.srt.layers.amx_utils import PackWeightMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_gfx95_supported,
    is_npu,
    use_intel_amx_backend,
)

_is_cpu = is_cpu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_npu = is_npu()
_is_gfx95_supported = is_gfx95_supported()

if _is_gfx95_supported:
    from sglang.kernels.ops.gemm.router_gemv import router_gemv, router_gemv_supported


# H200 minimum token counts for the opt-in HPC-Ops GEMM by (hidden size, experts).
_HPC_MIN_M = {(4096, 256): 8, (6144, 768): 64, (3072, 384): 128}


def _is_deterministic_inference() -> bool:
    return (
        get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
    )


class RouterGate(nn.Module):
    """Shared MoE router projection that produces FP32 router logits."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        params_dtype: torch.dtype | None = None,
        has_correction_bias: bool = False,
    ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=params_dtype)
        )
        set_weight_attrs(self.weight, {"input_dim": 1, "output_dim": 0})
        self.e_score_correction_bias = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if has_correction_bias
            else None
        )
        self.quant_method = (
            PackWeightMethod(weight_names=["weight"])
            if _is_cpu and _is_cpu_amx_available and self.weight.dtype == torch.bfloat16
            else None
        )
        self.tiny_router_gemm_max_tokens = tiny_router_gemm_max_tokens(
            num_experts=num_experts,
            hidden_size=hidden_size,
            weight_dtype=self.weight.dtype,
        )
        self.hpc_kernel_min_m = None
        if (
            self.weight.dtype == torch.float32
            and envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() == "hpc"
        ):
            self.hpc_kernel_min_m = _HPC_MIN_M.get((hidden_size, num_experts))
            if self.hpc_kernel_min_m is not None:
                mark_hpc_bf16xfp32_gemm_enabled()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim == 2:
            return self._forward_2d(hidden_states)
        logits = self._forward_2d(hidden_states.reshape(-1, hidden_states.shape[-1]))
        return logits.view(*hidden_states.shape[:-1], self.weight.shape[0])

    def _forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.dtype == torch.float32:
            if self.hpc_kernel_min_m is not None and not _is_deterministic_inference():
                return linear_bf16_fp32(
                    x, self.weight, hpc_kernel_min_m=self.hpc_kernel_min_m
                )
            return F.linear(x.float(), self.weight)

        if use_intel_amx_backend(self):
            return torch.ops.sgl_kernel.weight_packed_linear(
                x, self.weight, None, True, torch.float32
            )
        if _is_npu:
            return F.linear(x.to(self.weight.dtype), self.weight).float()
        if not (x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16):
            return F.linear(x.float(), self.weight.float())

        if _is_deterministic_inference():
            return torch.mm(x, self.weight.t(), out_dtype=torch.float32)
        if 0 < x.shape[0] <= self.tiny_router_gemm_max_tokens:
            return tiny_gemm_bf16(x, self.weight, out_dtype=torch.float32)
        if (
            _is_gfx95_supported
            and x.shape[0] > 0
            and router_gemv_supported(x, self.weight)
        ):
            return router_gemv(x, self.weight)
        return linear_bf16_fp32(x, self.weight)
