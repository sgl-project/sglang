# Copyright 2023-2024 SGLang Team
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
"""Fused operators for activation layers."""

import logging
import math
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from sglang.kernels.arch import current_arch
from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.distributed import divide
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import get_exec, get_parallel, publish_role
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cuda,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_xpu,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import dynamic_import

_is_cuda = is_cuda()
_is_musa = is_musa()
_is_npu = is_npu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_hip = is_hip()
_is_xpu = is_xpu()
_use_aiter = use_aiter()


# The jit act-and-mul kernel requires the per-rank hidden size to be a
# multiple of the vector width (kMaxVecBytes/dtype: 32B on SM100+, else 16B --
# RuntimeCheck "hidden size must be divisible by vector size" in
# kernels/jit/csrc/elementwise/activation.cuh). Shapes the JIT kernel cannot
# take go to sgl_kernel when that path's 16-byte vectorization requirements
# hold (e.g. DeepSeek-V2-Lite dense 10944/8 = 1368 at tp8, 1368 % 16 != 0);
# otherwise the native PyTorch implementation is used.
_jit_act_max_vec_bytes: Optional[int] = None
_ACT_AND_MUL_ALIGN_BYTES = 16


def _jit_act_supported(out: torch.Tensor) -> bool:
    global _jit_act_max_vec_bytes
    if _jit_act_max_vec_bytes is None:
        _jit_act_max_vec_bytes = current_arch().cuda.max_vec_bytes
    return out.shape[-1] % (_jit_act_max_vec_bytes // out.dtype.itemsize) == 0


def _act_and_mul_kernel_ready(input: torch.Tensor, out: torch.Tensor) -> bool:
    # Both the JIT and sgl_kernel act-and-mul kernels issue vector loads over
    # packed rows. JIT TensorMatcher requires contiguous tensors; sgl_kernel
    # CUDA checks 16-byte input/output pointer alignment
    # (csrc/elementwise/activation.cu).
    return (
        input.is_contiguous()
        and out.is_contiguous()
        and input.data_ptr() % _ACT_AND_MUL_ALIGN_BYTES == 0
        and out.data_ptr() % _ACT_AND_MUL_ALIGN_BYTES == 0
    )


def _sgl_kernel_act_supported(input: torch.Tensor, out: torch.Tensor) -> bool:
    # sgl_kernel Python wrappers raise ValueError unless the full input row is
    # a multiple of 16 bytes (sgl_kernel/elementwise.py). Vectorized 16-byte
    # stores also require every output row to be 16-byte aligned: an aligned
    # base pointer is not enough when out.shape[-1] * itemsize % 16 != 0
    # (e.g. bf16/fp16 d=1364, fp32 d=2050). Checking the output row is the
    # stronger condition and keeps every input row aligned as well.
    return (
        _act_and_mul_kernel_ready(input, out)
        and input.shape[-1] * input.element_size() % _ACT_AND_MUL_ALIGN_BYTES == 0
        and out.shape[-1] * out.element_size() % _ACT_AND_MUL_ALIGN_BYTES == 0
    )


def _native_act_and_mul(act_fn, input: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    d = input.shape[-1] // 2
    out.copy_(act_fn(input[..., :d]) * input[..., d:])
    return out


if _is_cuda:
    from sgl_kernel import gelu_and_mul as _sgl_gelu_and_mul
    from sgl_kernel import gelu_tanh_and_mul as _sgl_gelu_tanh_and_mul
    from sgl_kernel import silu_and_mul as _sgl_silu_and_mul

    from sglang.kernels.ops.activation.activation import (
        gelu_and_mul as _jit_gelu_and_mul,
    )
    from sglang.kernels.ops.activation.activation import (
        gelu_tanh_and_mul as _jit_gelu_tanh_and_mul,
    )
    from sglang.kernels.ops.activation.activation import (
        relu2,
    )
    from sglang.kernels.ops.activation.activation import (
        silu_and_mul as _jit_silu_and_mul,
    )

    def _act_and_mul(
        jit_fn, sgl_fn, act_fn, input: torch.Tensor, out=None
    ) -> torch.Tensor:
        if out is None:
            out = input.new_empty(*input.shape[:-1], input.shape[-1] // 2)
        if _act_and_mul_kernel_ready(input, out) and _jit_act_supported(out):
            jit_fn(input, out)
        elif _sgl_kernel_act_supported(input, out):
            sgl_fn(input, out)
        else:
            _native_act_and_mul(act_fn, input, out)
        return out

    def silu_and_mul(input: torch.Tensor, out=None) -> torch.Tensor:
        return _act_and_mul(_jit_silu_and_mul, _sgl_silu_and_mul, F.silu, input, out)

    def gelu_and_mul(input: torch.Tensor, out=None) -> torch.Tensor:
        return _act_and_mul(
            _jit_gelu_and_mul,
            _sgl_gelu_and_mul,
            partial(F.gelu, approximate="none"),
            input,
            out,
        )

    def gelu_tanh_and_mul(input: torch.Tensor, out=None) -> torch.Tensor:
        return _act_and_mul(
            _jit_gelu_tanh_and_mul,
            _sgl_gelu_tanh_and_mul,
            partial(F.gelu, approximate="tanh"),
            input,
            out,
        )

elif _is_xpu:
    from sgl_kernel import gelu_and_mul, gelu_tanh_and_mul, silu_and_mul
elif _is_hip:
    from sgl_kernel import gelu_and_mul, gelu_quick, gelu_tanh_and_mul, silu_and_mul
elif _is_musa:
    from sglang.srt.utils.patch_torch import register_fake_if_exists

    @register_fake_if_exists("aten::_fused_swiglu_forward")
    def _(x):
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        return torch.empty(output_shape, dtype=x.dtype, device=x.device)


if _use_aiter:
    from aiter import silu_and_mul as _aiter_silu_and_mul


if _is_npu:
    from sgl_kernel_npu.operators import activation as npu_activation_ops

if is_mlu():
    import torch_mlu_ops

logger = logging.getLogger(__name__)


class SiluAndMul(BaseFusedOp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (
            publish_role() is not None
            and get_exec().deterministic.rl_on_policy_target is not None
        ):
            self._forward_method = self.forward_native
        elif _use_aiter and envs.SGLANG_OPT_USE_AITER_SILU_MUL.get():
            self._forward_method = self.forward_aiter

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        silu_and_mul(x, out)
        return out

    def forward_aiter(self, x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        _aiter_silu_and_mul(out, x, limit)
        return out

    def forward_cpu(self, x: torch.Tensor) -> torch.Tensor:
        if _is_cpu_amx_available:
            out = torch.ops.sgl_kernel.silu_and_mul_cpu(x)
            return out
        else:
            return self.forward_native(x)

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        out = npu_activation_ops.swiglu(x)
        return out

    def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        silu_and_mul(x, out)
        return out

    def forward_musa(self, x: torch.Tensor) -> torch.Tensor:
        if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE):
            return self.forward_native(x)

        if not hasattr(self, "_musa_swish_glu"):
            # XXX (MUSA): nn.SwishGLU seems to have better performance than silu_and_mul on MUSA, we can switch to it for now. We can consider implementing a silu_and_mul kernel for MUSA in the future if needed.
            self._musa_swish_glu = nn.SwishGLU()
        return self._musa_swish_glu(x)

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.numel() > 0
            and x.is_contiguous()
            and x.shape[-1] % 2 == 0
            and x.dtype in (torch.float16, torch.bfloat16)
        ):
            return torch_mlu_ops.active(input=x, act_mode="silu", is_gated=True)
        return self.forward_native(x)


class SituAndMul(BaseFusedOp):
    """SituGLU activation used by Kimi K3.

    Computes beta * tanh(gate / beta) * sigmoid(gate) * up.
    When linear_beta is set, up is softly clipped:
        up = linear_beta * tanh(up / linear_beta).
    """

    def __init__(self, beta: float = 1.0, linear_beta: float | None = None):
        super().__init__()
        self.beta = float(beta)
        self.linear_beta = None if linear_beta is None else float(linear_beta)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        gate = x[..., :d].float()
        up = x[..., d:].float()
        gate = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        if self.linear_beta is not None:
            up = self.linear_beta * torch.tanh(up / self.linear_beta)
        return (gate * up).to(x.dtype)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.activation import situ_and_mul

        return situ_and_mul(x, None, self.beta, self.linear_beta)

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        from sgl_kernel_npu.operators.activation import situ_and_mul

        return situ_and_mul(x)

    def forward_cpu(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x)

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.numel() > 0
            and x.is_contiguous()
            and x.shape[-1] % 2 == 0
            and x.dtype in (torch.float16, torch.bfloat16)
        ):
            return torch_mlu_ops.active(
                input=x,
                act_mode="situ",
                is_gated=True,
                active_coef=self.beta,
                linear_beta=self.linear_beta,
            )
        else:
            return self.forward_native(x)


class GeluAndMul(BaseFusedOp):
    def __init__(self, approximate="tanh"):
        super().__init__()
        self.approximate = approximate

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        if self.approximate == "tanh":
            gelu_tanh_and_mul(x, out)
        elif self.approximate == "none":
            gelu_and_mul(x, out)
        else:
            raise RuntimeError("GeluAndMul only support tanh or none")
        return out

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return F.gelu(x[..., :d], approximate=self.approximate) * x[..., d:]

    def forward_cpu(self, x: torch.Tensor) -> torch.Tensor:
        if _is_cpu_amx_available and self.approximate == "tanh":
            return torch.ops.sgl_kernel.gelu_tanh_and_mul_cpu(x)
        elif _is_cpu_amx_available and self.approximate == "none":
            return torch.ops.sgl_kernel.gelu_and_mul_cpu(x)
        else:
            return self.forward_native(x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)

    def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        if envs.SGLANG_NPU_FORWARD_NATIVE_GELUTANH.get():
            return self.forward_native(x)
        y_npu, gelu_npu = npu_activation_ops.geglu(
            x,
            dim=-1,
            approximate=1 if self.approximate == "tanh" else 0,
            activate_left=True,
        )
        return y_npu

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.numel() > 0
            and x.is_contiguous()
            and x.shape[-1] % 2 == 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.approximate in ("none", "tanh")
            and (x.dtype != torch.float32 or self.approximate != "none")
        ):
            return torch_mlu_ops.active(
                input=x,
                act_mode="gelu",
                is_gated=True,
                gelu_approximate=self.approximate,
            )
        else:
            return self.forward_native(x)


class NewGELU(BaseFusedOp):
    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the CUDA kernel for NewGELU in sgl-kernel
        return self.forward_native(x)

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.numel() > 0
            and x.is_contiguous()
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            return torch_mlu_ops.active(
                input=x,
                act_mode="gelu",
                is_gated=False,
                gelu_approximate="tanh",
            )
        else:
            return self.forward_native(x)


class ReLU2(BaseFusedOp):
    """
    Applies the squared Rectified Linear Unit function.
    y = max(0, x)^2
    """

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(x)
        return x * x

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return relu2(x)

    def forward_hip(self, x: torch.Tensor) -> torch.Tensor:
        # The JIT relu2 kernel is CUDA-only and not imported on ROCm.
        return self.forward_native(x)


class QuickGELU(BaseFusedOp):
    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x)

    def forward_hip(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        gelu_quick(x, out)
        return out

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        return npu_activation_ops.fast_gelu(x)

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.numel() > 0
            and x.is_contiguous()
            and x.dtype in (torch.float16, torch.bfloat16)
        ):
            return torch_mlu_ops.active(input=x, act_mode="quick_gelu", is_gated=False)
        else:
            return self.forward_native(x)


class XIELU(BaseFusedOp):
    """
    Applies the xIELU activation function introduced in https://arxiv.org/abs/2411.13010
    If the user has installed the nickjbrowning/XIELU, we import xIELU CUDA
    Otherwise, we emit a single warning and use xIELU Python
    """

    def __init__(
        self,
        alpha_p_init: float = 0.8,
        alpha_n_init: float = 0.8,
        beta: float = 0.5,
        eps: float = -1e-6,
        dtype: torch.dtype = torch.bfloat16,
        with_vector_loads: bool = False,
    ):
        super().__init__()
        self.alpha_p = nn.Parameter(
            torch.log(torch.exp(torch.tensor(alpha_p_init, dtype=dtype)) - 1).unsqueeze(
                0
            )
        )
        self.alpha_n = nn.Parameter(
            torch.log(
                torch.exp(torch.tensor(alpha_n_init - beta, dtype=dtype)) - 1
            ).unsqueeze(0)
        )
        self.register_buffer("beta", torch.tensor(beta, dtype=dtype))
        self.register_buffer("eps", torch.tensor(eps, dtype=dtype))
        self.with_vector_loads = with_vector_loads
        # Temporary until xIELU CUDA fully implemented
        self._beta_scalar = torch.tensor(beta, dtype=dtype, device="cpu").item()
        self._eps_scalar = torch.tensor(eps, dtype=dtype, device="cpu").item()

        self._xielu_cuda_obj = None
        try:
            import xielu.ops  # noqa: F401

            self._xielu_cuda_obj = torch.classes.xielu.XIELU()
            msg = "Using experimental xIELU CUDA."
            try:
                from torch._dynamo import allow_in_graph

                self._xielu_cuda_fn = allow_in_graph(self._xielu_cuda)
                msg += " Enabled torch._dynamo for xIELU CUDA."
            except Exception as err:
                msg += (
                    f" Could not enable torch._dynamo for xIELU ({err}) - "
                    "this may result in slower performance."
                )
                self._xielu_cuda_fn = self._xielu_cuda
            logger.warning_once(msg)
        except Exception:
            pass

    def _xielu_python(self, x: torch.Tensor) -> torch.Tensor:
        alpha_p = nn.functional.softplus(self.alpha_p)
        alpha_n = self.beta + nn.functional.softplus(self.alpha_n)
        return torch.where(
            x > 0,
            alpha_p * x * x + self.beta * x,
            (torch.expm1(torch.min(x, self.eps)) - x) * alpha_n + self.beta * x,
        )

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._xielu_python(x)

    def _xielu_cuda(self, x: torch.Tensor) -> torch.Tensor:
        """Firewall function to prevent torch.compile from seeing .item()"""
        assert self._xielu_cuda_obj is not None, "XIELU CUDA object must not be None"
        original_shape = x.shape
        # CUDA kernel expects 3D tensors, reshape if needed
        while x.dim() < 3:
            x = x.unsqueeze(0)
        if x.dim() > 3:
            x = x.view(-1, 1, x.size(-1))
        if original_shape != x.shape:
            logger.warning_once(
                "Warning: xIELU input tensor expects 3 dimensions"
                " but got (shape: %s). Reshaping to (shape: %s).\n"
                "Note: For SGLang this may be expected if sending"
                "[B*S,D] instead of [B,S,D].",
                original_shape,
                x.shape,
            )
        result = self._xielu_cuda_obj.forward(
            x,
            self.alpha_p,
            self.alpha_n,
            # Temporary until xIELU CUDA fully implemented -> self.{beta,eps}.item()
            self._beta_scalar,
            self._eps_scalar,
            self.with_vector_loads,
        )
        return result.view(original_shape)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self._xielu_cuda_obj is not None and input.is_cuda:
            if not torch._dynamo.is_compiling():
                return self._xielu_cuda_fn(input)
            else:
                logger.warning_once(
                    "torch._dynamo is compiling, using Python version of xIELU."
                )
        return self._xielu_python(input)


class ScaledActivation(nn.Module):
    """An activation function with post-scale parameters.

    This is used for some quantization methods like AWQ.
    """

    def __init__(
        self,
        act_module: nn.Module,
        intermediate_size: int,
        input_is_parallel: bool = True,
        params_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.act = act_module
        self.input_is_parallel = input_is_parallel
        if input_is_parallel:
            self.tp_rank = get_parallel().tp_rank
            tp_size = get_parallel().tp_size
            intermediate_size_per_partition = divide(intermediate_size, tp_size)
        else:
            intermediate_size_per_partition = intermediate_size
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.scales = nn.Parameter(
            torch.empty(intermediate_size_per_partition, dtype=params_dtype)
        )
        set_weight_attrs(self.scales, {"weight_loader": self.weight_loader})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x) / self.scales

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        if self.input_is_parallel:
            shard_size = param_data.shape[0]
            start_idx = self.tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)


_ACTIVATION_REGISTRY = {
    "gelu": nn.GELU(),
    "gelu_pytorch_tanh": nn.GELU(approximate="tanh"),
    "gelu_new": NewGELU(),
    "relu2": ReLU2(),
    "xielu": XIELU(),
}


def get_act_fn(
    act_fn_name: str,
    quant_config: Optional[QuantizationConfig] = None,
    intermediate_size: Optional[int] = None,
    input_is_parallel: bool = True,
    params_dtype: Optional[torch.dtype] = None,
) -> nn.Module:
    """Get an activation function by name."""
    act_fn_name = act_fn_name.lower()
    if act_fn_name not in _ACTIVATION_REGISTRY:
        raise ValueError(f"Activation function {act_fn_name!r} is not supported.")

    act_fn = _ACTIVATION_REGISTRY[act_fn_name]
    if quant_config is not None and act_fn_name in quant_config.get_scaled_act_names():
        if intermediate_size is None:
            raise ValueError(
                "intermediate_size must be specified for scaled activation functions."
            )
        return ScaledActivation(
            act_fn, intermediate_size, input_is_parallel, params_dtype
        )
    return act_fn


def get_cross_encoder_activation_function(config: PretrainedConfig):
    if (
        hasattr(config, "sbert_ce_default_activation_function")
        and config.sbert_ce_default_activation_function is not None
    ):
        function_name = config.sbert_ce_default_activation_function
        assert function_name.startswith("torch.nn.modules."), (
            "Loading of activation functions is restricted to "
            "torch.nn.modules for security reasons"
        )
        return dynamic_import(function_name)()
    else:
        # adapt bge-reranker
        return nn.Identity()
