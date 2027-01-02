# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/layernorm.py
"""Custom normalization layers."""

import functools
import weakref
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT,
    can_use_fused_inplace_qknorm_rope,
    can_use_fused_scale_residual_norm_scale_shift_triton,
    fuse_scale_shift_kernel,
    fused_inplace_qknorm_rope,
    fused_scale_residual_norm_scale_shift_triton,
    triton_one_pass_rms_norm,
)
from sglang.kernels.ops.diffusion.modulate.scale_shift_triton import (
    expand_scale_shift_cpu_param,
)
from sglang.kernels.ops.layernorm.norm import (
    can_use_fused_inplace_qknorm,
    fused_inplace_qknorm,
    is_supported_rmsnorm_hidden_size,
)
from sglang.kernels.ops.layernorm.norm import rmsnorm as jit_rmsnorm
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    RotaryEmbedding,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import rope_positions
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.platforms.aiter import USE_AITER
from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var
from sglang.srt.utils.custom_op import register_custom_op

# An opaque op to torch.compile, as srt.models.utils registers it: a bare JIT
# launch graph-breaks every layer that normalizes q/k.
fused_inplace_qknorm = register_custom_op(fused_inplace_qknorm, mutates_args=["q", "k"])

_is_cuda = current_platform.is_cuda()
_is_rocm = current_platform.is_rocm()
_is_npu = current_platform.is_npu()
_is_musa = current_platform.is_musa()
_is_cpu = current_platform.is_cpu()
_is_xpu = current_platform.is_xpu()
_use_rocm_flydsl = envs.SGLANG_USE_ROCM_FLYDSL
# SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT=true is set on the serve command line by whoever
# wants the FP32-compute Triton LayerNorm + scale/shift on ROCm Wan. It is off by
# default because its output differs from the default norm at BF16 rounding, and a
# 40-step Wan2.2 run has not matched the default path yet.
_use_rocm_triton_norm = _is_rocm and envs.SGLANG_ROCM_TRITON_NORM_SCALE_SHIFT
if _use_rocm_triton_norm:
    from sglang.kernels.ops.diffusion.norm.rocm_norm_scale_shift_triton import (
        rocm_norm_scale_shift,
    )

if _is_cuda or _is_xpu:
    from sgl_kernel import fused_add_rmsnorm, rmsnorm

can_use_fused_inplace_qknorm_rope_npu = None
fused_inplace_qknorm_rope_npu = None
if _is_npu:
    from sgl_kernel_npu.operators import norm as npu_norm_ops
    from sgl_kernel_npu.operators.norm import fused_rmsnorm_without_weight

    try:
        from sglang.kernels.ops.diffusion import (
            can_use_fused_inplace_qknorm_rope_npu,
            fused_inplace_qknorm_rope_npu,
        )
    except ImportError:  # pragma: no cover
        pass

if _is_musa:
    from sgl_kernel import fused_add_rmsnorm

if USE_AITER:
    from aiter import rmsnorm2d_fwd as rms_norm
    from aiter import rmsnorm2d_fwd_with_add as fused_add_rms_norm


def _aiter_rmsnorm_reads_strided_rows(x_2d: torch.Tensor) -> bool:
    # aiter's HIP rmsnorm reads input.stride(0) and moves rows in 16-byte vectors;
    # it serves 2-byte dtypes with hidden <= 8192 and hidden % 8 == 0 (opus does the rest).
    hidden = x_2d.shape[-1]
    return (
        x_2d.stride(-1) == 1
        and hidden <= 8192
        and hidden % 8 == 0
        and x_2d.stride(0) % 8 == 0
        and x_2d.stride(0) < 2**31
        and x_2d.data_ptr() % 16 == 0
    )


if _is_xpu:
    from sgl_kernel import fused_inplace_qknorm_rope

    from sglang.kernels.ops.diffusion import (
        can_use_fused_scale_residual_norm_scale_shift_sycl,
        fused_scale_residual_norm_scale_shift_sycl,
    )

if not _is_cpu:
    from sglang.kernels.ops.diffusion import norm_infer, rms_norm_fn

_QK_NORM_ROPE_DICT: dict[tuple[int, bool], RotaryEmbedding] = {}


@functools.lru_cache(maxsize=None)
def _has_sgl_kernel_op(name: str) -> bool:
    try:
        import sgl_kernel  # noqa: F401
    except ImportError:
        available = False
    else:
        available = hasattr(torch.ops.sgl_kernel, name)
    if not available:
        from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

        init_logger(__name__).warning(
            "torch.ops.sgl_kernel.%s is missing from this sgl-kernel build. "
            "This layer will use the native path. On a GPU host, platform "
            "detection may have fallen back to CPU.",
            name,
        )
    return available


# Copied and adapted from sglang
@CustomOp.register("rms_norm")
class RMSNorm(CustomOp):
    """Root mean square normalization.

    Computes x -> w * x / sqrt(E[x^2] + eps) where w is the learned weight.
    Refer to https://arxiv.org/abs/1910.07467
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float32,
        var_hidden_size: Optional[int] = None,
        cast_x_before_out_mul: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.hidden_size = hidden_size
        self.cast_x_before_out_mul = cast_x_before_out_mul
        self.variance_size_override = (
            None if var_hidden_size == hidden_size else var_hidden_size
        )
        if get_bool_env_var("SGLANG_ENABLE_DETERMINISTIC_INFERENCE"):
            self._forward_method = self.forward_native
        elif USE_AITER:
            self._forward_method = self.forward_aiter

    def forward_triton(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
        return rms_norm_fn(
            x, self.weight, bias=None, residual=residual, eps=self.variance_epsilon
        )

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        shape = x.shape
        if self.cast_x_before_out_mul:
            if residual is not None or self.variance_size_override is not None:
                return self.forward_native(x, residual)
            x_2d = x.contiguous().reshape(-1, shape[-1])
            if (
                x_2d.dtype in (torch.float16, torch.bfloat16)
                and self.weight.dtype == x_2d.dtype
                and is_supported_rmsnorm_hidden_size(x_2d.shape[-1])
            ):
                out = torch.empty_like(x_2d)
                jit_rmsnorm(
                    x_2d,
                    self.weight.data,
                    out,
                    self.variance_epsilon,
                    cast_x_before_out_mul=True,
                )
                return out.view(shape)
            return self.forward_native(x)

        # The small-head kernel can consume a view of a packed QKV projection.
        # Flattening the token and head axes here would first copy all those rows.
        if (
            residual is None
            and self.variance_size_override is None
            and x.dtype != torch.float32
            and shape[-1] <= 128
        ):
            return triton_one_pass_rms_norm(x, self.weight.data, self.variance_epsilon)

        x = x.reshape(-1, shape[-1])
        if residual is not None:
            residual_shape = residual.shape
            residual = residual.view(-1, shape[-1])

        if x.dtype == torch.float:
            if residual is None and self.variance_size_override is None:
                return self.forward_native(x).view(shape)
            out = self.forward_triton(x, residual)
            if residual is not None:
                return out[0].view(shape), out[1].view(residual_shape)
            out = out.view(shape)
            return out
        elif self.variance_size_override is not None:
            return self.forward_native(x, residual)
        elif residual is not None:
            fused_add_rmsnorm(x, residual, self.weight.data, self.variance_epsilon)
            return x.view(shape), residual.view(residual_shape)
        else:
            out = rmsnorm(x, self.weight.data, self.variance_epsilon)
        out = out.view(shape)

        return out

    def forward_native(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if not x.is_contiguous():
            x = x.contiguous()
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        if residual is not None:
            x = x + residual.to(torch.float32)
            residual = x.to(orig_dtype)

        hidden_size = x.shape[-1]
        if hidden_size != self.hidden_size:
            raise ValueError(
                "Expected hidden_size to be "
                f"{self.hidden_size}, but found: {hidden_size}"
            )

        if self.variance_size_override is None:
            x_var = x
        else:
            if hidden_size < self.variance_size_override:
                raise ValueError(
                    "Expected hidden_size to be at least "
                    f"{self.variance_size_override}, but found: {hidden_size}"
                )

            x_var = x[..., : self.variance_size_override]

        if x.device.type == "mps" and self.variance_size_override is None:
            weight = self.weight.to(dtype=torch.float32)
            x = F.rms_norm(
                x,
                (self.hidden_size,),
                weight,
                self.variance_epsilon,
            ).to(orig_dtype)
            if residual is None:
                return x
            return x, residual

        variance = x_var.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        if self.cast_x_before_out_mul:
            x = self.weight * x.to(orig_dtype)
        else:
            weight = self.weight
            if x.device.type == "mps" and weight.dtype != x.dtype:
                weight = weight.to(dtype=x.dtype)
            x = (x * weight).to(orig_dtype)
        if residual is None:
            return x
        else:
            return x, residual

    def forward_cpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.forward_native(x, residual)

    def forward_npu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        weight = self.weight.data
        # aclnnRmsNorm rejects FP32 activations paired with BF16/FP16 weights
        # (e.g., MiniMax-H3 Image VAE ViT decoder with FP32 norm and BF16 weights).
        if x.dtype == torch.float32 and weight.dtype != torch.float32:
            weight = weight.to(torch.float32)
        if residual is not None:
            out, _, residual_out = npu_norm_ops.add_rms_norm(
                residual, x, weight, self.variance_epsilon
            )
            return out, residual_out
        return npu_norm_ops.rms_norm(x, weight, self.variance_epsilon)[0]

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # ROCm builds of sgl-kernel do not expose rmsnorm custom ops yet.
        return self.forward_native(x, residual)

    def forward_aiter(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Fall back to the native fp32 path for cases aiter cannot serve:
        #   - fp32 input  (CK kernel is templated on fp16/bf16 only;
        #                  out.dtype check rejects fp32 with "not support output type: float")
        if (
            x.dtype not in (torch.float16, torch.bfloat16)
            or self.variance_size_override is not None
        ):
            return self.forward_native(x, residual)

        weight = self._get_weight(x.dtype)

        shape = x.shape
        x_2d = x.reshape(
            -1, shape[-1]
        )  # (bs, seq_len, hidden_size) -> (bs*seq_len, hidden_size)
        if residual is not None or not _aiter_rmsnorm_reads_strided_rows(x_2d):
            x_2d = x_2d.contiguous()

        if residual is not None:
            residual_shape = residual.shape
            residual_2d = residual.reshape(-1, shape[-1])
            if not residual_2d.is_contiguous():
                residual_2d = residual_2d.contiguous()
            output = torch.empty_like(x_2d)
            residual_out = torch.empty_like(x_2d)
            fused_add_rms_norm(
                output,
                x_2d,
                residual_2d,
                residual_out,
                weight,
                self.variance_epsilon,
            )
            return output.view(shape), residual_out.view(residual_shape)
        return rms_norm(x_2d, weight, self.variance_epsilon).view(shape)

    def _get_weight(self, dtype: torch.dtype) -> torch.Tensor:
        """Return weight matched to *dtype*.

        MUSA kernels require input and weight to share the same dtype,
        unlike CUDA kernels which may handle mixed dtypes internally.
        """
        weight = self.weight.data
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        return weight

    def forward_musa(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        if residual is not None:
            residual_shape = residual.shape
            residual = residual.view(-1, shape[-1])

        if self.variance_size_override is not None:
            return self.forward_native(x, residual)
        elif residual is not None:
            # fused_add_rmsnorm requires contiguous inputs.
            if not x.is_contiguous():
                x = x.contiguous()
            if not residual.is_contiguous():
                residual = residual.contiguous()
            weight = self._get_weight(x.dtype)
            fused_add_rmsnorm(x, residual, weight, self.variance_epsilon)
            return x.view(shape), residual.view(residual_shape)
        else:
            weight = self._get_weight(x.dtype)
            out = F.rms_norm(x, (self.hidden_size,), weight, self.variance_epsilon)
            if out.dtype != x.dtype:
                out = out.to(x.dtype)
        out = out.view(shape)
        return out

    def forward_xpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        if residual is not None:
            residual_shape = residual.shape
            residual = residual.view(-1, shape[-1])

        if self.variance_size_override is not None:
            return self.forward_native(x, residual)
        elif residual is not None:
            fused_add_rmsnorm(x, residual, self.weight.data, self.variance_epsilon)
            return x.view(shape), residual.view(residual_shape)
        else:
            out = rmsnorm(x, self.weight.data, self.variance_epsilon)
        out = out.view(shape)
        return out

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, eps={self.variance_epsilon}"


@CustomOp.register("rms_norm_no_weight")
class RMSNormNoWeight(CustomOp):
    def forward_native(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        return F.rms_norm(x, normalized_shape=(x.shape[-1],), eps=eps)

    def forward_cuda(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        # Torch 2.12+ runs rms_norm in fp32 under CUDA autocast. This operator
        # historically preserved the activation dtype, and callers rely on
        # that contract for both memory use and downstream kernel selection.
        with torch.autocast(device_type="cuda", enabled=False):
            return self.forward_native(x, eps=eps)

    def forward_npu(self, x: torch.Tensor, eps: float) -> torch.Tensor:
        # fused_rmsnorm_without_weight serves 3-D [B, L, C]; callers also feed
        # other ranks (1-D, 2-D, 4-D). Normalization runs over the last dim, so
        # reshaping to [N, 1, C] and back is equivalent.
        if x.dim() != 3:
            shape = x.shape
            return fused_rmsnorm_without_weight(
                x.reshape(-1, 1, shape[-1]), eps
            ).reshape(shape)
        return fused_rmsnorm_without_weight(x, eps)


class BoundRMSNormNoWeight(RMSNormNoWeight):
    """RMSNormNoWeight with eps bound at construction; called as ``norm(x)``."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_method(x, self.eps)


# Copied and adapted from sglang
@CustomOp.register("layer_norm")
class LayerNorm(CustomOp):
    def __init__(
        self,
        hidden_size: int,
        eps=1e-5,
        bias: bool = True,
        elementwise_affine=True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.eps = eps
        factory_kwargs = {"device": device, "dtype": dtype}
        self.hidden_size = hidden_size
        if elementwise_affine:
            self.weight = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
            self.bias = (
                torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
                if bias
                else None
            )
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward_triton(self, x: torch.Tensor):
        # Fast inference kernel without residual/dropout branches
        return norm_infer(
            x.view(-1, self.hidden_size),
            self.weight,
            self.bias,
            eps=self.eps,
            is_rms_norm=False,
        ).view(x.shape)

    def forward_cuda(
        self,
        x: torch.Tensor,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        shape = x.shape
        x = x.view(-1, self.hidden_size)
        return self.forward_triton(x).view(shape)

    @torch.compile(
        backend="inductor",
        disable=current_platform.is_npu() or current_platform.is_rocm(),
    )
    def forward_native(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        input_dtype = x.dtype
        mean = x.mean(-1, keepdim=True)
        variance = (x - mean).pow(2).mean(-1, keepdim=True)
        x = (x - mean) * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            x = self.weight * x
        # if no affine, this is a no-op
        if self.bias is not None:
            x = x + self.bias
        return x.to(input_dtype)

    def forward_cpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.forward_native(x, residual)

    def forward_musa(self, x: torch.Tensor):
        return F.layer_norm(x, (self.hidden_size,), self.weight, self.bias, self.eps)

    def extra_repr(self) -> str:
        s = f"hidden_size={self.hidden_size}"
        s += f", eps={self.eps}"
        return s


# adapted from Diffusers: https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/normalization.py
# NOTE(will): Needed to match behavior of diffusers and wan2.1 even while using
# FSDP's MixedPrecisionPolicy
@CustomOp.register("fp32_layer_norm")
class FP32LayerNorm(CustomOp, nn.LayerNorm):
    def __init__(
        self,
        normalized_shape,
        eps=1e-5,
        elementwise_affine=True,
        bias=True,
        device=None,
        dtype=None,
    ):
        nn.LayerNorm.__init__(
            self,
            normalized_shape=normalized_shape,
            eps=eps,
            elementwise_affine=elementwise_affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self._forward_method = self.dispatch_forward()

    def _cached_fp32_param(
        self, attr: str, param: torch.Tensor | None, device: torch.device
    ) -> torch.Tensor | None:
        if param is None:
            return None

        # Keep autograd semantics identical to the old path. The diffusion
        # runtime enters here for inference, where grad is disabled.
        if torch.is_grad_enabled():
            return param.float().to(device=device)

        # Inference tensors do not track a version counter and can be mutated
        # in place under inference_mode, so caching them is never sound.
        if param.is_inference():
            return param.detach().to(device=device, dtype=torch.float32)

        key = (
            param.data_ptr(),
            param._version,
            param.device,
            device,
            param.dtype,
        )
        cache = self.__dict__.get(attr)
        if cache is not None and cache[0] == key and cache[2]() is param:
            return cache[1]

        fp32_param = param.detach().to(device=device, dtype=torch.float32)
        self.__dict__[attr] = (key, fp32_param, weakref.ref(param))
        return fp32_param

    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse=recurse)
        # .to()/.cuda() replace param.data in place; the allocator may reuse a
        # freed address with version 0, which the (data_ptr, version) key
        # alone cannot distinguish from the cached entry.
        self.__dict__.pop("_weight_fp32_cache", None)
        self.__dict__.pop("_bias_fp32_cache", None)
        return out

    def forward_native(self, inputs: torch.Tensor) -> torch.Tensor:
        origin_dtype = inputs.dtype
        device = inputs.device
        weight = self._cached_fp32_param("_weight_fp32_cache", self.weight, device)
        bias = self._cached_fp32_param("_bias_fp32_cache", self.bias, device)
        return F.layer_norm(
            inputs.float(),
            self.normalized_shape,
            weight,
            bias,
            self.eps,
        ).to(origin_dtype)

    def forward_cuda(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_native(inputs)

    def forward_npu(self, inputs: torch.Tensor) -> torch.Tensor:
        # TODO Explicitly cast input data to fp32 type with the quality parameter set to "exact"
        if inputs.dtype != torch.bfloat16:
            return self.forward_native(inputs)

        device = inputs.device
        weight = self._cached_fp32_param("_weight_fp32_cache", self.weight, device)
        bias = self._cached_fp32_param("_bias_fp32_cache", self.bias, device)

        # CANN accepts BF16 activations with FP32 affine parameters. Disable
        # autocast to avoid allocating an FP32 copy of the input.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            return F.layer_norm(
                inputs,
                self.normalized_shape,
                weight,
                bias,
                self.eps,
            )

    def forward_xpu(self, inputs: torch.Tensor) -> torch.Tensor:
        def matches_input(param: torch.Tensor | None) -> bool:
            return param is None or (
                param.dtype == inputs.dtype and param.device == inputs.device
            )

        if not (matches_input(self.weight) and matches_input(self.bias)):
            return self.forward_native(inputs)
        return F.layer_norm(
            inputs,
            self.normalized_shape,
            self.weight,
            self.bias,
            self.eps,
        )


################################################################################
# Fused norm kernel
################################################################################
def _ensure_contiguous(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return tensor.contiguous() if tensor is not None else None


def _is_scalar_or_hidden_modulation(tensor: torch.Tensor, hidden_size: int) -> bool:
    return tensor.numel() in (1, hidden_size)


def _can_use_npu_fused_scale_shift(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> bool:
    hidden_size = x.shape[-1]
    return _is_scalar_or_hidden_modulation(scale, hidden_size) and (
        _is_scalar_or_hidden_modulation(shift, hidden_size)
        or tuple(shift.shape) == tuple(x.shape)
    )


def _try_npu_fused_scale_shift(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor | None:
    if not _can_use_npu_fused_scale_shift(x, shift, scale):
        return None

    from sgl_kernel_npu.operators.elementwise import fused_scale_shift

    scale = scale.reshape(-1)
    if tuple(shift.shape) != tuple(x.shape):
        shift = shift.reshape(-1)

    return fused_scale_shift(x, scale.contiguous(), shift.contiguous())


def _expand_npu_modulation(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Per-frame [B, F, 1, C] modulation has to broadcast to [B, L, C], the way
    # fuse_scale_shift_kernel does it; a plain multiply gives [B, F, L, C] and
    # applies every frame's modulation to every token.
    if shift.dim() == 4:
        shift = expand_scale_shift_cpu_param(shift, x)
    if scale.dim() == 4:
        scale = expand_scale_shift_cpu_param(scale, x)
    return shift, scale


class _ScaleResidualNormScaleShift(CustomOp):
    """
    Fused kernel that combines:
    1. residual_out = residual + gate * x
    2. normed = layernorm(residual_out) or rmsnorm(residual_out)
    3. out = normed * (1 + scale) + shift
    compute_dtype is always fp32 for higher precision.
    """

    norm_type: str

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        dtype: torch.dtype = torch.float32,
        prefix: str = "",
        rocm_flydsl_high_only: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.dtype = dtype
        if rocm_flydsl_high_only:
            WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.mark(self, hidden_size)
        if self.norm_type == "rms":
            self.norm = RMSNorm(hidden_size, eps=eps, dtype=dtype)
        elif self.norm_type == "layer":
            self.norm = FP32LayerNorm(
                hidden_size, elementwise_affine=elementwise_affine, eps=eps, dtype=dtype
            )
        else:
            raise NotImplementedError(f"Norm type {self.norm_type} not implemented")

    def forward_cuda(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor | int,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual.numel() == 0 or x.numel() == 0:
            return self.forward_native(residual, x, gate, shift, scale)

        if x.shape[-1] % 256 != 0 or x.shape[-1] > 8192:
            import warnings

            warnings.warn(
                "FusedScaleResidualNormScaleShift cuda not available, using native fallback",
                stacklevel=2,
            )
            return self.forward_native(residual, x, gate, shift, scale)

        from sglang.kernels.ops.diffusion import fused_scale_residual_norm_scale_shift

        if isinstance(gate, int) and gate != 1:
            raise ValueError(
                f"Only gate value of 1 is supported for int type, but got {gate}"
            )

        return fused_scale_residual_norm_scale_shift(
            residual.contiguous(),
            x.contiguous(),
            gate.contiguous() if isinstance(gate, torch.Tensor) else None,
            _ensure_contiguous(getattr(self.norm, "weight", None)),
            _ensure_contiguous(getattr(self.norm, "bias", None)),
            scale.contiguous(),
            shift.contiguous(),
            self.norm_type,
            self.eps,
        )

    def forward_hip(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor | int,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not _use_rocm_flydsl or (
            WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.metadata(self) is not None
            and not WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.is_enabled(self)
        ):
            if _use_rocm_triton_norm and self.norm_type == "layer":
                fused = rocm_norm_scale_shift(
                    x,
                    getattr(self.norm, "weight", None),
                    getattr(self.norm, "bias", None),
                    scale,
                    shift,
                    self.eps,
                    residual=residual,
                    gate=gate,
                )
                if fused is not None:
                    return fused
            return self.forward_native(residual, x, gate, shift, scale)

        try:
            from sglang.kernels.ops.diffusion import (
                flydsl_fused_residual_norm_scale_shift,
                flydsl_norm_supports,
            )
        except ImportError:
            return self.forward_native(residual, x, gate, shift, scale)

        if not flydsl_norm_supports(x.shape[-1]):
            return self.forward_native(residual, x, gate, shift, scale)

        return flydsl_fused_residual_norm_scale_shift(
            residual.contiguous(),
            x.contiguous(),
            gate.contiguous() if isinstance(gate, torch.Tensor) else None,
            _ensure_contiguous(getattr(self.norm, "weight", None)),
            _ensure_contiguous(getattr(self.norm, "bias", None)),
            scale.contiguous(),
            shift.contiguous(),
            self.norm_type,
            self.eps,
        )

    def forward_musa(self, *args, **kwargs):
        # MUSA does not support CUDA/CUTLASS-based fused kernels yet,
        # so we fall back to the native PyTorch implementation.
        return self.forward_native(*args, **kwargs)

    def forward_xpu(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor | int,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.norm_type == "layer":
            weight = self.norm.weight
            bias = self.norm.bias
            if can_use_fused_scale_residual_norm_scale_shift_sycl(
                residual=residual,
                x=x,
                gate=gate,
                shift=shift,
                scale=scale,
                weight=weight,
                bias=bias,
            ):
                return fused_scale_residual_norm_scale_shift_sycl(
                    residual=residual,
                    x=x,
                    gate=gate,
                    shift=shift,
                    scale=scale,
                    weight=weight,
                    bias=bias,
                    eps=self.eps,
                )
            if can_use_fused_scale_residual_norm_scale_shift_triton(
                residual=residual,
                x=x,
                gate=gate,
                shift=shift,
                scale=scale,
                weight=weight,
                bias=bias,
            ):
                return fused_scale_residual_norm_scale_shift_triton(
                    residual=residual,
                    x=x,
                    gate=gate,
                    shift=shift,
                    scale=scale,
                    weight=weight,
                    bias=bias,
                    eps=self.eps,
                )
        return self.forward_native(residual, x, gate, shift, scale)

    @torch.compile(disable=current_platform.is_npu() or current_platform.is_rocm())
    def forward_native(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor | int,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x.shape: [batch_size, seq_len, inner_dim]
        if isinstance(gate, int):
            # used by cross-attention, should be 1
            assert gate == 1
            residual_output = residual + x
        elif isinstance(gate, torch.Tensor):
            if gate.dim() == 4:
                # gate.shape: [batch_size, num_frames, 1, inner_dim]
                num_frames = gate.shape[1]
                frame_seqlen = x.shape[1] // num_frames
                residual_output = residual + (
                    x.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * gate
                ).flatten(1, 2)
            else:
                # gate.shape: [batch_size, 1, inner_dim]
                residual_output = residual + x * gate
        else:
            raise ValueError(f"Gate type {type(gate)} not supported")
        normalized = self.norm(residual_output)
        modulated = fuse_scale_shift_kernel(normalized, scale, shift)
        return modulated, residual_output

    def forward_npu(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor | int,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x.shape: [batch_size, seq_len, inner_dim]
        if isinstance(gate, int):
            # used by cross-attention, should be 1
            assert gate == 1
            residual_output = residual + x
        elif isinstance(gate, torch.Tensor):
            if gate.dim() == 4:
                # gate.shape: [batch_size, num_frames, 1, inner_dim]
                num_frames = gate.shape[1]
                frame_seqlen = x.shape[1] // num_frames
                residual_output = residual + (
                    x.unflatten(dim=1, sizes=(num_frames, frame_seqlen)) * gate
                ).flatten(1, 2)
            else:
                # gate.shape: [batch_size, 1, inner_dim]
                residual_output = residual + x * gate
        else:
            raise ValueError(f"Gate type {type(gate)} not supported")
        normalized = self.norm(residual_output)
        modulated = _try_npu_fused_scale_shift(normalized, shift, scale)
        if modulated is None:
            shift, scale = _expand_npu_modulation(normalized, shift, scale)
            modulated = normalized * (1 + scale) + shift
        return modulated, residual_output

    def forward_cpu(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        gate: torch.Tensor | int,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(gate, torch.Tensor):
            gate_tensor = gate
        elif gate == 1:
            gate_tensor = None
        else:
            return self.forward_native(residual, x, gate, shift, scale)

        if not _has_sgl_kernel_op("fused_scale_residual_norm_scale_shift_cpu"):
            modulated, residual_output = self.forward_native(
                residual, x, gate, shift, scale
            )
            return modulated.to(x.dtype), residual_output.to(x.dtype)

        weight = getattr(self.norm, "weight", None)
        bias = getattr(self.norm, "bias", None)

        scale = expand_scale_shift_cpu_param(scale, x)
        shift = expand_scale_shift_cpu_param(shift, x)

        if gate_tensor is not None:
            gate_tensor = expand_scale_shift_cpu_param(gate_tensor, x)

        return torch.ops.sgl_kernel.fused_scale_residual_norm_scale_shift_cpu(
            residual,
            x,
            gate_tensor,
            _ensure_contiguous(weight),
            _ensure_contiguous(bias),
            scale,
            shift,
            self.norm_type,
            self.eps,
        )


class ScaleResidualLayerNormScaleShift(_ScaleResidualNormScaleShift):
    norm_type = "layer"


class _NormScaleShift(CustomOp):
    """
    Fused kernel that combines:
    1. normed = layernorm(x) or rmsnorm(x)
    2. out = normed * (1 + scale) + shift
    compute_dtype is always fp32 for higher precision.
    """

    norm_type: str

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        dtype: torch.dtype = torch.float32,
        prefix: str = "",
        rocm_flydsl_high_only: bool = False,
    ):
        super().__init__()
        self.eps = eps
        if rocm_flydsl_high_only:
            WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.mark(self, hidden_size)
        if self.norm_type == "rms":
            self.norm = RMSNorm(hidden_size, eps=eps, dtype=dtype)
        elif self.norm_type == "layer":
            self.norm = FP32LayerNorm(
                hidden_size, elementwise_affine=elementwise_affine, eps=eps, dtype=dtype
            )
        else:
            raise NotImplementedError(f"Norm type {self.norm_type} not implemented")

    def forward_cuda(
        self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        if x.shape[-1] % 256 != 0 or x.shape[-1] > 8192:
            import warnings

            warnings.warn(
                "FusedNormScaleShift cuda not available, using native fallback",
                stacklevel=2,
            )
            return self.forward_native(x, shift, scale)

        from sglang.kernels.ops.diffusion import fused_norm_scale_shift

        return fused_norm_scale_shift(
            x.contiguous(),
            _ensure_contiguous(getattr(self.norm, "weight", None)),
            _ensure_contiguous(getattr(self.norm, "bias", None)),
            scale.contiguous(),
            shift.contiguous(),
            self.norm_type,
            self.eps,
        )

    def forward_hip(
        self,
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        if not _use_rocm_flydsl or (
            WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.metadata(self) is not None
            and not WAN_ROCM_FLYDSL_NORM_SCALE_SHIFT.is_enabled(self)
        ):
            if _use_rocm_triton_norm and self.norm_type == "layer":
                fused = rocm_norm_scale_shift(
                    x,
                    getattr(self.norm, "weight", None),
                    getattr(self.norm, "bias", None),
                    scale,
                    shift,
                    self.eps,
                )
                if fused is not None:
                    return fused[0]
            return self.forward_native(x, shift, scale)

        try:
            from sglang.kernels.ops.diffusion import (
                flydsl_norm_scale_shift,
                flydsl_norm_supports,
            )
        except ImportError:
            return self.forward_native(x, shift, scale)

        if not flydsl_norm_supports(x.shape[-1]):
            return self.forward_native(x, shift, scale)

        result = flydsl_norm_scale_shift(
            x.contiguous(),
            _ensure_contiguous(getattr(self.norm, "weight", None)),
            _ensure_contiguous(getattr(self.norm, "bias", None)),
            scale.contiguous(),
            shift.contiguous(),
            self.norm_type,
            self.eps,
        )
        return result.to(x.dtype)

    def forward_musa(self, *args, **kwargs):
        # MUSA does not support CUDA/CUTLASS-based fused kernels yet,
        # so we fall back to the native PyTorch implementation.
        return self.forward_native(*args, **kwargs)

    def forward_xpu(
        self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.norm(x)
        if scale.dim() == 4:
            # scale/shift: [batch_size, num_frames, 1, inner_dim]
            num_frames = scale.shape[1]
            frame_seqlen = normalized.shape[1] // num_frames
            modulated = (
                normalized.unflatten(1, (num_frames, frame_seqlen)) * (1 + scale)
                + shift
            ).flatten(1, 2)
        else:
            modulated = normalized * (1 + scale) + shift
        return modulated.to(x.dtype)

    @torch.compile(disable=current_platform.is_npu() or current_platform.is_rocm())
    def forward_native(
        self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.norm(x)
        modulated = fuse_scale_shift_kernel(normalized, scale, shift)
        return modulated.to(x.dtype)

    def forward_npu(
        self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.norm(x)
        modulated = _try_npu_fused_scale_shift(normalized, shift, scale)
        if modulated is not None:
            return modulated.to(x.dtype)

        shift, scale = _expand_npu_modulation(normalized, shift, scale)
        return (normalized * (1 + scale) + shift).to(x.dtype)

    def forward_cpu(
        self,
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        if not _has_sgl_kernel_op("fused_norm_scale_shift_cpu"):
            return self.forward_native(x, shift, scale)

        weight = getattr(self.norm, "weight", None)
        bias = getattr(self.norm, "bias", None)

        scale = expand_scale_shift_cpu_param(scale, x)
        shift = expand_scale_shift_cpu_param(shift, x)

        return torch.ops.sgl_kernel.fused_norm_scale_shift_cpu(
            x,
            _ensure_contiguous(weight),
            _ensure_contiguous(bias),
            scale,
            shift,
            self.norm_type,
            self.eps,
        )


class LayerNormScaleShift(_NormScaleShift):
    norm_type = "layer"


class RMSNormScaleShift(_NormScaleShift):
    norm_type = "rms"


def apply_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: "RMSNorm",
    k_norm: "RMSNorm",
    head_dim: int,
    allow_inplace: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply QK normalization for query and key tensors.

    Uses JIT fused inplace kernel when available, falls back to standard RMSNorm.
    """

    batch_size = q.size(0)
    q_eps = q_norm.variance_epsilon
    k_eps = k_norm.variance_epsilon
    # Only try fused path on CUDA/ROCm and when it won't introduce implicit copies.
    # The in-place kernel needs a real view (no copy), so it also requires contiguity.
    if (
        (_is_cuda or _is_rocm)
        and allow_inplace
        and (q_eps == k_eps)
        and q.dtype in (torch.float16, torch.bfloat16)
        and q_norm.weight.dtype == q.dtype
        and k_norm.weight.dtype == k.dtype
        and q.is_contiguous()
        and k.is_contiguous()
        and can_use_fused_inplace_qknorm(head_dim, q.dtype)
    ):
        fused_inplace_qknorm(
            q=q.view(batch_size, -1, head_dim),
            k=k.view(batch_size, -1, head_dim),
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            head_dim=head_dim,
            eps=q_eps,
        )
        return q, k

    q_shape = q.shape
    k_shape = k.shape
    # reshape (not view) so a non-contiguous q/k (e.g. a chunked qkv view) is handled.
    q_out = q_norm(q.reshape(-1, head_dim)).view(q_shape)
    k_out = k_norm(k.reshape(-1, head_dim)).view(k_shape)
    return q_out, k_out


def apply_qk_norm_with_optional_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: "RMSNorm",
    k_norm: "RMSNorm",
    head_dim: int,
    cos_sin_cache: Optional[torch.Tensor] = None,
    freqs_complex: Optional[torch.Tensor] = None,
    *,
    is_neox: bool = False,
    positions: Optional[torch.Tensor] = None,
    position_offset: int = 0,
    allow_inplace: bool = True,
    allow_strided_qk: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply QK RMSNorm and optionally RoPE when a cos/sin cache is provided."""

    if cos_sin_cache is None:
        return apply_qk_norm(
            q=q,
            k=k,
            q_norm=q_norm,
            k_norm=k_norm,
            head_dim=head_dim,
            allow_inplace=allow_inplace,
        )

    return apply_qk_norm_rope(
        q=q,
        k=k,
        q_norm=q_norm,
        k_norm=k_norm,
        head_dim=head_dim,
        cos_sin_cache=cos_sin_cache,
        freqs_complex=freqs_complex,
        is_neox=is_neox,
        positions=positions,
        position_offset=position_offset,
        allow_inplace=allow_inplace,
        allow_strided_qk=allow_strided_qk,
    )


def apply_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: "RMSNorm",
    k_norm: "RMSNorm",
    head_dim: int,
    cos_sin_cache: torch.Tensor,
    *,
    freqs_complex: Optional[torch.Tensor] = None,
    is_neox: bool = False,
    positions: Optional[torch.Tensor] = None,
    position_offset: int = 0,
    allow_inplace: bool = True,
    allow_strided_qk: bool = False,
    round_norm_before_rope: bool = False,
    cache_has_full_width: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply QK RMSNorm followed by RoPE, fusing supported CUDA/ROCm/XPU/NPU shapes.

    Strided packed-QKV views require an explicit opt-in because selecting the fused
    kernel changes the numerical path for models that historically used the fallback.
    ``cache_has_full_width`` describes ``[full cos, full sin]`` cache rows and
    requires a fused CUDA/NPU path; the ordinary cache stores half-width cos/sin.
    """

    if q.dim() != 4 or k.dim() != 4:
        raise ValueError(
            f"apply_qk_norm_rope expects 4D q/k tensors, got q:{tuple(q.shape)} k:{tuple(k.shape)}"
        )
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(
            "apply_qk_norm_rope expects q/k to share batch, sequence, and head size, "
            f"got {q.shape} vs {k.shape}"
        )
    if not (isinstance(cos_sin_cache, torch.Tensor) and cos_sin_cache.dim() == 2):
        raise ValueError("cos_sin_cache must be a 2D torch.Tensor")
    if k.device != q.device or cos_sin_cache.device != q.device:
        raise ValueError(
            "q, k, and cos_sin_cache must be on the same device, "
            f"got q={q.device}, k={k.device}, cos_sin_cache={cos_sin_cache.device}"
        )

    batch_size, seq_len, _, _ = q.shape
    q_eps = q_norm.variance_epsilon
    k_eps = k_norm.variance_epsilon
    cache_width = cos_sin_cache.size(-1)
    if cache_has_full_width and cache_width % 2:
        raise ValueError(
            f"full-width cos/sin cache must have even width, got {cache_width}"
        )
    rope_dim = cache_width // 2 if cache_has_full_width else cache_width
    if rope_dim % 2 != 0 or rope_dim > head_dim:
        raise ValueError(
            f"cos_sin_cache width must be even and <= head_dim, got {rope_dim} vs {head_dim}"
        )
    fused_enabled = envs.SGLANG_ENABLE_FUSED_QKNORM_ROPE
    q_has_supported_layout = q.is_contiguous()
    k_has_supported_layout = k.is_contiguous()
    if allow_strided_qk:
        q_has_supported_layout = (
            q.stride(-1) == 1
            and q.stride(-2) == k.stride(-2)
            and q.stride(0) == seq_len * q.stride(1)
        )
        k_has_supported_layout = k.stride(-1) == 1 and k.stride(
            0
        ) == seq_len * k.stride(1)

    if positions is None:
        positions = rope_positions(position_offset, seq_len, batch_size, q.device)
    else:
        if positions.dim() != 1 or positions.numel() != batch_size * seq_len:
            raise ValueError(
                f"positions must be 1D of length {batch_size * seq_len}, got shape={tuple(positions.shape)}"
            )
        positions = positions.to(device=q.device, dtype=torch.long)

    if (
        fused_enabled
        and (_is_cuda or _is_rocm)
        and allow_inplace
        and (q_eps == k_eps)
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and q_norm.weight.dtype == q.dtype
        and k_norm.weight.dtype == k.dtype
        and q_has_supported_layout
        and k_has_supported_layout
        and can_use_fused_inplace_qknorm_rope(
            head_dim=head_dim,
            rope_dim=rope_dim,
            is_neox=is_neox,
            dtype=q.dtype,
            cache_dtype=cos_sin_cache.dtype,
            round_norm_before_rope=round_norm_before_rope,
            cache_has_full_width=cache_has_full_width,
        )
    ):
        fused_inplace_qknorm_rope(
            q=q.view(-1, q.shape[-2], head_dim),
            k=k.view(-1, k.shape[-2], head_dim),
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            is_neox=is_neox,
            eps=q_eps,
            head_dim=head_dim,
            rope_dim=rope_dim,
            round_norm_before_rope=round_norm_before_rope,
            cache_has_full_width=cache_has_full_width,
        )
        return q, k

    if (
        fused_enabled
        and _is_npu
        and can_use_fused_inplace_qknorm_rope_npu is not None
        and fused_inplace_qknorm_rope_npu is not None
        and allow_inplace
        and (q_eps == k_eps)
        and type(q_norm) is RMSNorm
        and type(k_norm) is RMSNorm
        and not q_norm.cast_x_before_out_mul
        and not k_norm.cast_x_before_out_mul
        and q_norm.variance_size_override is None
        and k_norm.variance_size_override is None
        and q_has_supported_layout
        and k_has_supported_layout
        and can_use_fused_inplace_qknorm_rope_npu(
            q=q,
            k=k,
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            is_neox=is_neox,
            head_dim=head_dim,
            rope_dim=rope_dim,
            allow_strided_qk=allow_strided_qk,
            round_norm_before_rope=round_norm_before_rope,
            cache_has_full_width=cache_has_full_width,
        )
    ):
        fused_inplace_qknorm_rope_npu(
            q=q,
            k=k,
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            is_neox=is_neox,
            eps=q_eps,
            head_dim=head_dim,
            rope_dim=rope_dim,
            allow_strided_qk=allow_strided_qk,
            round_norm_before_rope=round_norm_before_rope,
            cache_has_full_width=cache_has_full_width,
        )
        return q, k

    if cache_has_full_width:
        raise RuntimeError("full-width cos/sin cache requires fused QKNorm+RoPE")

    if (
        _is_xpu
        and allow_inplace
        and (q_eps == k_eps)
        and q.dtype in (torch.float16, torch.bfloat16)
        and q_norm.weight.dtype == q.dtype
        and k_norm.weight.dtype == k.dtype
        and head_dim in (64, 128, 256)
        and rope_dim in (32, 64, 128, 256)
    ):
        fused_inplace_qknorm_rope(
            q=q,
            k=k,
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            is_neox=is_neox,
            eps=q_eps,
            head_dim=head_dim,
            rope_dim=rope_dim,
        )
        return q, k

    q, k = apply_qk_norm(
        q=q,
        k=k,
        q_norm=q_norm,
        k_norm=k_norm,
        head_dim=head_dim,
        allow_inplace=allow_inplace,
    )

    rope_key = (head_dim, is_neox)
    rotary_emb = _QK_NORM_ROPE_DICT.get(rope_key)
    if rotary_emb is None:
        rotary_emb = RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=head_dim,
            use_precomputed_cache=False,
            is_neox_style=is_neox,
        )
        _QK_NORM_ROPE_DICT[rope_key] = rotary_emb
    return rotary_emb(
        query=q,
        key=k,
        positions=positions,
        complex_freqs=(
            freqs_complex.unsqueeze(-2) if freqs_complex is not None else None
        ),
        cos_sin_cache=cos_sin_cache,
    )


def tensor_parallel_rms_norm(x: torch.Tensor, norm: "RMSNorm") -> torch.Tensor:
    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    src_dtype = x.dtype
    weight = norm.weight.tensor_split(tp_size)[tp_rank].float()
    x_fp32 = x.float()
    if _is_npu:
        from sgl_kernel_npu.operators.norm import fused_rsqrt_mul, fused_variance

        variance = fused_variance(x_fp32)
    else:
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)

    variance = get_tp_group().all_reduce(
        variance, op=torch._C._distributed_c10d.ReduceOp.AVG
    )

    if _is_npu:
        output = fused_rsqrt_mul(x_fp32, variance, weight, norm.variance_epsilon)
    else:
        output = x_fp32 * torch.rsqrt(variance + norm.variance_epsilon) * weight
    return output.to(dtype=src_dtype)
