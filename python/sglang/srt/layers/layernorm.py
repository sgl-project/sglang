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
"""Fused operators for normalization layers."""

import logging
from functools import lru_cache
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.batch_invariant_ops import (
    fused_add_rms_norm_batch_invariant,
    is_batch_invariant_mode_enabled,
    rms_norm_batch_invariant,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cuda,
    is_flashinfer_available,
    is_gfx95_supported,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_sm100_supported,
    is_xpu,
)
from sglang.srt.utils.aiter import use_aiter, use_aiter_bpreshuffle_gfx95

_is_cuda = is_cuda()
_is_flashinfer_available = is_flashinfer_available()
_is_hip = is_hip()
_is_musa = is_musa()
_is_npu = is_npu()
_is_mlu = is_mlu()
_use_aiter = use_aiter()
_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
_is_cpu_amx_available = cpu_has_amx_support()
_is_xpu = is_xpu()
_flashinfer_layernorm_available = False
_flashinfer_rmsnorm_quant_available = False

if _is_cuda or _is_xpu or _is_musa:
    if _is_flashinfer_available:
        try:
            import flashinfer.norm

            from sglang.srt.utils.custom_op import register_custom_op

            def _layernorm_fake_impl(
                input: torch.Tensor,
                gamma: torch.Tensor,
                beta: torch.Tensor,
                eps: float = 1e-6,
            ) -> torch.Tensor:
                return torch.empty_like(input)

            @register_custom_op(fake_impl=_layernorm_fake_impl)
            def layernorm(
                input: torch.Tensor,
                gamma: torch.Tensor,
                beta: torch.Tensor,
                eps: float = 1e-6,
            ) -> torch.Tensor:
                # FlashInfer's CUDA LayerNorm assumes contiguous row storage.
                return flashinfer.norm.layernorm(input.contiguous(), gamma, beta, eps)

            _flashinfer_layernorm_available = True
        except (ImportError, AttributeError):
            _flashinfer_layernorm_available = False

        try:
            from flashinfer.norm import (
                fused_add_rmsnorm_quant as _flashinfer_fused_add_rmsnorm_quant,
            )
            from flashinfer.norm import rmsnorm_quant as _flashinfer_rmsnorm_quant

            _flashinfer_rmsnorm_quant_available = True
        except (ImportError, AttributeError):
            _flashinfer_rmsnorm_quant_available = False
    else:
        _flashinfer_layernorm_available = False
        _flashinfer_rmsnorm_quant_available = False

    from sgl_kernel import (
        fused_add_rmsnorm,
        gemma_fused_add_rmsnorm,
        gemma_rmsnorm,
        rmsnorm,
    )
_has_aiter_layer_norm = False
_has_vllm_rms_norm = False
_has_rocm_triton_gemma_rms_norm = False
if _use_aiter:
    import aiter as _aiter
    from aiter import layernorm2d_fwd as layer_norm
    from aiter import rmsnorm2d_fwd as rms_norm
    from aiter import rmsnorm2d_fwd_with_add as fused_add_rms_norm

    _has_aiter_layer_norm = True  # aiter provides the layer_norm functions
    _has_vllm_rms_norm = True  # aiter provides the rms_norm functions
elif _is_hip:
    try:
        from vllm._custom_ops import fused_add_rms_norm, rms_norm

        _has_vllm_rms_norm = True
    except ImportError:
        # Fallback: vllm not available, will use forward_native
        _has_vllm_rms_norm = False

if _is_hip:
    try:
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
            gemma_fused_add_rmsnorm as rocm_triton_gemma_fused_add_rmsnorm,
        )
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
            gemma_rmsnorm as rocm_triton_gemma_rmsnorm,
        )

        _has_rocm_triton_gemma_rms_norm = True
    except ImportError:
        _has_rocm_triton_gemma_rms_norm = False

if _is_cuda:
    from sglang.kernels.ops.layernorm.norm import (
        fused_add_rmsnorm as _jit_fused_add_rmsnorm,
    )
    from sglang.kernels.ops.layernorm.norm import (
        fused_add_rmsnorm_quant as _jit_fused_add_rmsnorm_quant,
    )
    from sglang.kernels.ops.layernorm.norm import (
        is_supported_rmsnorm_hidden_size as _is_supported_jit_rmsnorm_hidden_size,
    )
    from sglang.kernels.ops.layernorm.norm import rmsnorm as _jit_rmsnorm
    from sglang.kernels.ops.layernorm.norm import rmsnorm_quant as _jit_rmsnorm_quant

    # The JIT rmsnorm family is tuned on SM100 (B200 / B300); other archs keep flashinfer.
    _JIT_RMSNORM_DTYPES = (torch.bfloat16, torch.float16)

    def _jit_rmsnorm_family_available(hidden_size: int) -> bool:
        return is_sm100_supported() and _is_supported_jit_rmsnorm_hidden_size(
            hidden_size
        )

    try:
        import flashinfer.norm as _flashinfer_norm

        if not hasattr(_flashinfer_norm, "_USE_CUDA_NORM"):
            _flashinfer_norm = None
    except ImportError:
        _flashinfer_norm = None

    _UNSET = object()
    _fast_gemma_fused_add_rmsnorm_by_device: dict[
        Optional[int], Optional[Callable]
    ] = {}
    _fast_gemma_rmsnorm_by_device: dict[Optional[int], Optional[Callable]] = {}

    def _resolve_fast_gemma_fused_add_rmsnorm(
        device: torch.device,
    ) -> Optional[Callable]:
        try:
            from flashinfer.norm import _use_cuda_norm
            from flashinfer.norm.kernels.fused_add_rmsnorm import (
                fused_add_rmsnorm_cute,
            )
            from flashinfer.utils import device_support_pdl

            if _use_cuda_norm(device):
                return None
        except (ImportError, AttributeError):
            return None
        enable_pdl = device_support_pdl(device)

        def launch(x, residual, weight, eps):
            fused_add_rmsnorm_cute(
                x, residual, weight, eps, weight_bias=1.0, enable_pdl=enable_pdl
            )

        return launch

    def _resolve_fast_gemma_rmsnorm(
        device: torch.device,
    ) -> Optional[Callable]:
        try:
            from flashinfer.norm import _use_cuda_norm
            from flashinfer.norm.kernels.rmsnorm import rmsnorm_cute
            from flashinfer.utils import device_support_pdl

            if _use_cuda_norm(device):
                return None
        except (ImportError, AttributeError):
            return None
        enable_pdl = device_support_pdl(device)

        def launch(x, weight, eps):
            out = torch.empty_like(x)
            rmsnorm_cute(x, weight, out, eps, weight_bias=1.0, enable_pdl=enable_pdl)
            return out

        return launch

    def _gemma_fused_add_rmsnorm(x, residual, weight, eps):
        index = x.device.index
        launch = _fast_gemma_fused_add_rmsnorm_by_device.get(index, _UNSET)
        if launch is _UNSET:
            launch = _resolve_fast_gemma_fused_add_rmsnorm(x.device)
            _fast_gemma_fused_add_rmsnorm_by_device[index] = launch
        if launch is not None and x.numel() > 0 and not torch.compiler.is_compiling():
            return launch(x, residual, weight, eps)
        return gemma_fused_add_rmsnorm(x, residual, weight, eps)

    def _gemma_rmsnorm(x, weight, eps):
        index = x.device.index
        launch = _fast_gemma_rmsnorm_by_device.get(index, _UNSET)
        if launch is _UNSET:
            launch = _resolve_fast_gemma_rmsnorm(x.device)
            _fast_gemma_rmsnorm_by_device[index] = launch
        if launch is not None and x.numel() > 0 and not torch.compiler.is_compiling():
            return launch(x, weight, eps)
        return gemma_rmsnorm(x, weight, eps)

else:
    _flashinfer_norm = None

    def _jit_rmsnorm_family_available(hidden_size: int) -> bool:
        return False


logger = logging.getLogger(__name__)


if _is_npu:
    import torch_npu
    from sgl_kernel_npu.operators import norm as npu_norm_ops

    try:
        from sgl_kernel_npu.operators.norm import gemma_rmsnorm as npu_gemma_rms_norm
    except ImportError:
        # sgl-kernel-npu wheels built before the target-specific Gemma provider
        # landed expose only the torch_npu operator, which is exactly what that
        # provider binds to on A2/A3 — so those deployments keep working
        # unchanged. On Ascend 950 the operator is unregistered and the first Gemma
        # forward fails loudly, same as before this indirection existed.
        npu_gemma_rms_norm = torch_npu.npu_gemma_rms_norm

if _is_mlu:
    import torch_mlu_ops


@lru_cache(maxsize=1)
def _get_aiter_per_group_quant():
    """Resolve aiter's per-1x128 HIP quant functor + FP8 dtype on first use.

    Memoized locally (rather than cached as module-level globals) so this
    aiter-specific state stays out of layernorm.py's shared namespace and is
    handed to callers as explicit values instead of being read implicitly.
    """
    return _aiter.get_hip_quant(_aiter.QuantType.per_1x128), _aiter.dtypes.fp8


def _forward_with_allreduce_fusion(
    norm_module,
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    post_residual_addition: Optional[torch.Tensor],
    weight: torch.Tensor,
    use_attn_tp_group: bool = True,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Shared allreduce-fused RMSNorm logic usable by any norm."""
    if residual is not None:
        from sglang.srt.distributed import (
            attention_tensor_model_parallel_all_reduce,
            tensor_model_parallel_all_reduce,
            tensor_model_parallel_fused_allreduce_rmsnorm,
        )
        from sglang.srt.layers.flashinfer_comm_fusion import (
            flashinfer_allreduce_residual_rmsnorm,
        )
        from sglang.srt.layers.moe.utils import deferred_post_experts_all_reduce

        if use_attn_tp_group:
            world_size = get_parallel().attn_tp_size
        else:
            if get_parallel().moe_ep_size > 1:
                world_size = get_parallel().moe_ep_size
            else:
                world_size = get_parallel().moe_tp_size

        if world_size > 1:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition

            # Prefer AITER fused AR+RMSNorm when enabled on AMD.
            if _use_aiter:
                fused_result = tensor_model_parallel_fused_allreduce_rmsnorm(
                    x, residual, weight, norm_module.variance_epsilon
                )
                if fused_result is not None:
                    return fused_result
            else:
                fused_result = flashinfer_allreduce_residual_rmsnorm(
                    input_tensor=x,
                    residual=residual,
                    weight=weight,
                    eps=norm_module.variance_epsilon,
                    max_token_num=max(x.shape[0], 2048),
                    use_attn_tp_group=use_attn_tp_group,
                )
                if fused_result[0] is not None:
                    return fused_result
                # The kernel declined: all-reduce over the group its workspace
                # is built on, then add and norm into a new residual tensor, as
                # the kernel does.
                if use_attn_tp_group:
                    x = attention_tensor_model_parallel_all_reduce(x)
                else:
                    x = deferred_post_experts_all_reduce(x)
                if post_residual_addition is None:
                    residual = residual.clone()
                return norm_module.forward(x, residual, None)

            # For AITER route, preserve correctness when fused path is unavailable.
            if _use_aiter and get_exec().comm.enable_aiter_allreduce_fusion:
                x = tensor_model_parallel_all_reduce(x)
                return norm_module.forward(x, residual, None)

    return norm_module.forward(x, residual, post_residual_addition)


def _try_gluon_tp_ar_norm_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    world_size: int,
    group_size: int,
    keep_bf16: bool,
):
    """Run the in-tree Gluon TP all-reduce+norm+quant kernel, or return None.

    The rendezvous state (IPC staging buffer, synchronization rows, peer pointer
    tables) belongs to the TP group, which creates it once and shares the
    verdict across ranks. Returns the same tuple shapes as the aiter path so
    the caller is agnostic to which backend ran.
    """
    # Gate before importing: this runs on every backend that reaches the fused
    # quant path, and only gfx950 with aiter can serve it. Probing first would
    # load the backend and query the device on CUDA and on other AMD parts.
    if not (_use_aiter and is_gfx95_supported()):
        return None
    try:
        from sglang.srt.distributed.device_communicators import (
            gluon_tp_ar_norm_quant as _gluon_ar,
        )
    except ImportError:
        return None

    if not _gluon_ar.is_supported(x, residual, weight, eps, world_size, group_size):
        return None

    # Collective on first use and all-or-nothing: None here means every rank of
    # the group got None, so they all take the aiter chain together.
    state = get_parallel().tp_group.gluon_tp_ar_state(x.device)
    if state is None:
        return None

    fp8_out, scale_out, residual_out, bf16_out = (
        _gluon_ar.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
            state, x, residual, weight
        )
    )
    if keep_bf16:
        return (bf16_out, fp8_out, scale_out), residual_out
    return (fp8_out, scale_out), residual_out


def _forward_with_allreduce_fusion_quant_per_group(
    norm_module,
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    group_size: int = 128,
    use_attn_tp_group: bool = True,
    keep_bf16: bool = False,
):
    """Fused AR + RMSNorm + per-group FP8 quant with graceful staged fallback.

    The single-kernel quantized backend dispatch is ROCm + aiter on gfx942 and gfx95.
    Other HIP/aiter runs can still use the 2-kernel fallback below to preserve
    the existing tuple handoff behavior.

    The helper returns one of:

    * ``((fp8, scale), residual)``                       when keep_bf16=False
    * ``((bf16, fp8, scale), residual)``                 when keep_bf16=True
    * ``None``                                           when no fusion is possible

    Fallback chain (best → worst):

    1. Fully-fused AR+RMSNorm+per-group-quant  (aiter single kernel).
    2. Fused AR+RMSNorm followed by a separate per-1x128 quant
       (two kernels, still saves the 3-kernel unfused baseline path).
    3. ``None`` so the caller can run the generic unfused path.

    ``keep_bf16`` is required for GDN-style layers that have one FP8 projection
    (``in_proj_qkvz``) **and** one bf16 projection (``in_proj_ba``) on the
    same normed output; without the bf16 we would have to dequantize which is
    lossy. Standard attention layers (single FP8 ``qkv_proj``) use
    ``keep_bf16=False``.
    """
    if residual is None or not _use_aiter:
        return None

    from sglang.srt.distributed import (
        tensor_model_parallel_fused_allreduce_rmsnorm,
        tensor_model_parallel_fused_allreduce_rmsnorm_quant_per_group,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        materialize_bpreshuffle_fp8_scale,
    )

    use_bpreshuffle = _use_aiter_bpreshuffle_gfx95
    if use_attn_tp_group:
        world_size = get_parallel().attn_tp_size
    else:
        if get_parallel().moe_ep_size > 1:
            world_size = get_parallel().moe_ep_size
        else:
            world_size = get_parallel().moe_tp_size
    if world_size <= 1:
        return None

    # Preferred backend on gfx950/TP4: a single Gluon kernel that performs the
    # all-reduce itself over HIP IPC, so there is no separate collective launch.
    # is_supported() is strict (arch, TP size, hidden size, M and eps);
    # anything else drops through to the aiter chain. ROCm >= 7.2 is
    # supported: the scale is relaid out for the bpreshuffle GEMM.
    fused = _try_gluon_tp_ar_norm_quant(
        x,
        residual,
        weight,
        norm_module.variance_epsilon,
        world_size,
        group_size,
        keep_bf16,
    )
    if fused is not None:
        return fused

    # ``transpose_scale=use_bpreshuffle`` asks the fused kernel to emit the
    # per-group scale directly in the column-major layout the gfx95 bpreshuffle
    # GEMM consumes (identical to ``materialize_bpreshuffle_fp8_scale``), so the
    # fused-success paths below need no post-kernel transpose. The separate
    # per-group-quant fallbacks still materialize: ``per_1x128_quant``'s own
    # ``transpose_scale`` byte-shuffles the scale into a *different* arrangement,
    # not the column-major layout this GEMM expects.
    if not keep_bf16:
        result = tensor_model_parallel_fused_allreduce_rmsnorm_quant_per_group(
            x,
            residual,
            weight,
            norm_module.variance_epsilon,
            group_size,
            transpose_scale=use_bpreshuffle,
        )
        if result is not None:
            fp8_out, residual_out, scale_out = result
            return (fp8_out, scale_out), residual_out

        # Fallback: fused AR+RMSNorm then separate per-group quant.
        fused_result = tensor_model_parallel_fused_allreduce_rmsnorm(
            x, residual, weight, norm_module.variance_epsilon
        )
        if fused_result is None:
            return None
        bf16_out, residual_out = fused_result
        per_1x128_quant, fp8_dtype = _get_aiter_per_group_quant()
        fp8_out, scale_out = per_1x128_quant(
            bf16_out,
            quant_dtype=fp8_dtype,
            transpose_scale=False,
        )
        if use_bpreshuffle:
            scale_out = materialize_bpreshuffle_fp8_scale(scale_out)
        return (fp8_out, scale_out), residual_out

    # keep_bf16=True: GDN path — need both an unquantized bf16 normed output
    # (for in_proj_ba) AND (fp8, scale) (for in_proj_qkvz). Preferred path:
    # use the fully-fused AR+RMSNorm+per-group-quant kernel with the optional
    # bf16 side-output, so we avoid the separate per-group quant launch
    # entirely. Fallback: fused AR+RMSNorm + separate per-group quant.
    result = tensor_model_parallel_fused_allreduce_rmsnorm_quant_per_group(
        x,
        residual,
        weight,
        norm_module.variance_epsilon,
        group_size,
        emit_bf16=True,
        transpose_scale=use_bpreshuffle,
    )
    if result is not None and len(result) == 4:
        fp8_out, residual_out, scale_out, bf16_out = result
        return (bf16_out, fp8_out, scale_out), residual_out

    fused_result = tensor_model_parallel_fused_allreduce_rmsnorm(
        x, residual, weight, norm_module.variance_epsilon
    )
    if fused_result is None:
        return None
    bf16_out, residual_out = fused_result
    per_1x128_quant, fp8_dtype = _get_aiter_per_group_quant()
    fp8_out, scale_out = per_1x128_quant(
        bf16_out,
        quant_dtype=fp8_dtype,
        transpose_scale=False,
    )
    if use_bpreshuffle:
        scale_out = materialize_bpreshuffle_fp8_scale(scale_out)
    return (bf16_out, fp8_out, scale_out), residual_out


def _fp8_static_input_scale(linear) -> Optional[torch.Tensor]:
    """Return the per-tensor static FP8 activation scale of ``linear`` if it is
    an FP8 linear using static per-tensor activation scaling that can consume a
    pre-quantized ``(fp8, scale)`` input; otherwise ``None``.

    Recognizes both the native ``Fp8LinearMethod`` (non block/mxfp8/marlin) and
    the compressed-tensors W8A8-FP8 scheme with a static per-tensor input scale
    (e.g. RedHatAI ``*-FP8`` checkpoints). The flashinfer fused kernel only
    supports per-tensor quant, hence the ``numel() == 1`` requirement.
    """
    if linear is None:
        return None
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return None
    if not _is_static_per_tensor_fp8_linear(quant_method, linear):
        return None
    input_scale = getattr(linear, "input_scale", None)
    if input_scale is None or input_scale.numel() != 1:
        return None
    return input_scale


def _is_static_per_tensor_fp8_linear(quant_method, linear) -> bool:
    try:
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    except ImportError:
        Fp8LinearMethod = ()
    if isinstance(quant_method, Fp8LinearMethod):
        return not (
            getattr(quant_method, "block_quant", False)
            or getattr(quant_method, "use_mxfp8", False)
            or getattr(quant_method, "use_marlin", False)
        )
    try:
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsLinearMethod,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            CompressedTensorsW8A8Fp8,
        )
    except ImportError:
        return False
    if isinstance(quant_method, CompressedTensorsLinearMethod):
        scheme = getattr(linear, "scheme", None)
        return isinstance(scheme, CompressedTensorsW8A8Fp8) and getattr(
            scheme, "is_static_input_scheme", False
        )
    return False


class RMSNorm(BaseFusedOp):
    # Explicit opt-in: implementations must honor use_attn_tp_group=False.
    supports_non_attn_tp_allreduce = True

    # The projection that consumes this norm's output; see fuse_input_quant().
    _quant_linear: Optional[nn.Module] = None

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        var_hidden_size: Optional[int] = None,
        cast_x_before_out_mul: bool = False,
        fp32_residual: bool = False,
        has_weight: bool = True,
        weight_dtype: Optional = None,
        override_orig_dtype: Optional = None,
        x_pad_to_multiple: int = 0,
        force_native: bool = False,
    ) -> None:
        super().__init__()
        self.has_weight = has_weight
        self.cast_x_before_out_mul = cast_x_before_out_mul
        self.fp32_residual = fp32_residual
        self.override_orig_dtype = override_orig_dtype
        if self.has_weight:
            self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        else:
            self.weight = torch.ones(hidden_size, dtype=weight_dtype)
        self.variance_epsilon = eps
        self.hidden_size = hidden_size
        self.variance_size_override = (
            None if var_hidden_size == hidden_size else var_hidden_size
        )
        # Static gate of the JIT rmsnorm family (arch + hidden size); dtype is checked per call.
        self.use_jit_rmsnorm = _jit_rmsnorm_family_available(hidden_size)
        # When > 0, fuse a zero-pad of the last dim out to a multiple of
        # this value into the rmsnorm kernel via aiter's
        # `fused_add_rmsnorm_pad` Triton kernel. The padded output has
        # shape (M, ceil(N/x_pad_to_multiple)*x_pad_to_multiple); the
        # residual_out stays at the original (M, N) shape.

        if _use_aiter:
            self.x_pad_to_multiple = x_pad_to_multiple
            self._fused_pad_kernel = None

            if x_pad_to_multiple > 0:
                try:
                    from aiter.ops.triton.fused_add_rmsnorm_pad import (
                        fused_add_rmsnorm_pad as _fused_add_rmsnorm_pad,
                    )

                    self._fused_pad_kernel = _fused_add_rmsnorm_pad
                except ImportError:
                    self._fused_pad_kernel = None
            self._forward_method = self.forward_aiter
        if force_native:
            self._forward_method = self.forward_native

    def _batch_invariant_add_rms_norm(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_residual_addition: Optional[torch.Tensor],
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The residual path of batch-invariant mode as one kernel, with the same
        float32 math as forward_native. None where forward_native must be used."""
        if (
            self.cast_x_before_out_mul
            or self.variance_size_override is not None
            or getattr(self, "x_pad_to_multiple", 0) > 0
            or get_exec().deterministic.rl_on_policy_target == "fsdp"
        ):
            return None
        orig_dtype = self.override_orig_dtype or x.dtype
        return fused_add_rms_norm_batch_invariant(
            x,
            residual,
            self.weight.data,
            self.variance_epsilon,
            addend=post_residual_addition,
            out_dtype=orig_dtype,
            residual_dtype=torch.float32 if self.fp32_residual else orig_dtype,
        )

    def fuse_input_quant(self, linear: nn.Module) -> None:
        """Fuse the static per-tensor FP8 input quantization of ``linear``, the
        projection that consumes this norm's output, whenever forward_cuda can.
        The projection stays out of this module's children."""
        self.__dict__["_quant_linear"] = linear

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if quant_linear is None:
            quant_linear = self._quant_linear
        if x.numel() == 0:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                return x, residual
            return x
        if self.variance_size_override is not None:
            return self.forward_native(x, residual, post_residual_addition)
        if is_batch_invariant_mode_enabled():
            if residual is not None:
                fused = self._batch_invariant_add_rms_norm(
                    x, residual, post_residual_addition
                )
                if fused is not None:
                    return fused
            if (
                residual is not None
                or self.cast_x_before_out_mul
                or get_exec().deterministic.rl_on_policy_target == "fsdp"
            ):
                return self.forward_native(x, residual, post_residual_addition)
            original_shape = x.shape
            needs_reshape = x.dim() != 2
            if needs_reshape:
                x = x.contiguous().reshape(-1, original_shape[-1])
            out = rms_norm_batch_invariant(
                x,
                self.weight.data,
                self.variance_epsilon,
            )
            if needs_reshape:
                out = out.reshape(original_shape)
            return out
        # Fuse the downstream FP8 static per-tensor activation quant into the
        # norm when supported. Placed after the empty / variance-override /
        # batch-invariant guards above (all incompatible with the fused kernel)
        # and gated on not-HF-cast, so it only runs on the standard RMSNorm path.
        if (
            quant_linear is not None
            and not self.cast_x_before_out_mul
            and (_flashinfer_rmsnorm_quant_available or self.use_jit_rmsnorm)
        ):
            scale = _fp8_static_input_scale(quant_linear)
            if scale is not None:
                return self.forward_with_per_tensor_quant_fusion(
                    x, scale, residual, post_residual_addition
                )

        # CUDA RMSNorm kernels require 2D inputs. Flatten token dimensions for
        # the kernel call and restore each returned tensor to its input shape.
        original_shape = x.shape
        residual_shape = residual.shape if residual is not None else original_shape
        needs_reshape = x.dim() != 2
        if needs_reshape:
            x = x.contiguous().reshape(-1, original_shape[-1])
            if residual is not None:
                residual = residual.contiguous().reshape(-1, residual_shape[-1])
            if post_residual_addition is not None:
                post_residual_addition = post_residual_addition.contiguous().reshape(
                    -1, post_residual_addition.shape[-1]
                )

        if self.cast_x_before_out_mul and residual is None:
            # HF semantics: the activation is rounded to its dtype before the weight multiply.
            if (
                x.dtype in _JIT_RMSNORM_DTYPES
                and self.weight.data.dtype == x.dtype
                and _is_supported_jit_rmsnorm_hidden_size(x.shape[-1])
            ):
                out = torch.empty_like(x)
                _jit_rmsnorm(
                    x,
                    self.weight.data,
                    out,
                    self.variance_epsilon,
                    cast_x_before_out_mul=True,
                )
            else:
                out = self.forward_native(x, None, None)
            result = out
        elif residual is not None:
            if self.cast_x_before_out_mul:
                if (
                    x.dtype in (torch.float16, torch.bfloat16)
                    and self.weight.data.dtype == x.dtype
                    and (
                        post_residual_addition is None
                        or post_residual_addition.dtype == x.dtype
                    )
                    and _is_supported_jit_rmsnorm_hidden_size(x.shape[-1])
                ):
                    if post_residual_addition is not None:
                        residual = residual + post_residual_addition
                    _jit_fused_add_rmsnorm(
                        x,
                        residual,
                        self.weight.data,
                        self.variance_epsilon,
                        cast_x_before_out_mul=self.cast_x_before_out_mul,
                    )
                    result = x, residual
                else:
                    result = self.forward_native(x, residual, post_residual_addition)
            else:
                # TODO: Ideally we want to have (hidden_states+residual)+post_residual_addition.
                # but right now we can only have hidden_states+(residual+post_residual_addition).
                # (hidden_states+residual)+post_residual_addition != hidden_states+(residual+post_residual_addition),
                # we probably need to add another parameter to fused_add_rmsnorm
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                if (
                    self.use_jit_rmsnorm
                    and x.dtype in _JIT_RMSNORM_DTYPES
                    and x.dtype == self.weight.dtype
                ):
                    _jit_fused_add_rmsnorm(
                        x, residual, self.weight.data, self.variance_epsilon
                    )
                else:
                    fused_add_rmsnorm(
                        x, residual, self.weight.data, self.variance_epsilon
                    )
                result = x, residual
        elif (
            self.use_jit_rmsnorm
            and x.dtype in _JIT_RMSNORM_DTYPES
            and x.dtype == self.weight.dtype
        ):
            result = torch.empty_like(x)
            _jit_rmsnorm(x, self.weight.data, result, self.variance_epsilon)
        else:
            result = rmsnorm(x, self.weight.data, self.variance_epsilon)

        if needs_reshape:
            if residual is not None:
                return result[0].reshape(original_shape), result[1].reshape(
                    residual_shape
                )
            return result.reshape(original_shape)
        return result

    def forward_npu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            out, _, residual_out = npu_norm_ops.add_rms_norm(
                residual, x, self.weight.data, self.variance_epsilon
            )
            return out, residual_out
        return npu_norm_ops.rms_norm(x, self.weight.data, self.variance_epsilon)[0]

    def forward_mlu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # TODO: Add and validate deterministic RMSNorm support on MLU.
        if (
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            or is_batch_invariant_mode_enabled()
        ):
            raise NotImplementedError(
                "Deterministic inference is not supported for MLU RMSNorm yet."
            )
        # Fall back for options, dtypes, and layouts unsupported by the fused kernel.
        if (
            self.variance_size_override is not None
            or self.fp32_residual
            or self.cast_x_before_out_mul
            or self.override_orig_dtype is not None
            or self.weight.dtype != x.dtype
            or (residual is not None and residual.dtype != x.dtype)
            or (
                residual is not None
                and post_residual_addition is not None
                and post_residual_addition.dtype != x.dtype
            )
            or x.stride(-1) != 1
            or (residual is not None and residual.stride(-1) != 1)
        ):
            return self.forward_native(
                x, residual, post_residual_addition, quant_linear
            )
        if x.numel() == 0:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                return x, residual
            return x
        # The MLU kernel requires at least two dimensions and flattenable
        # leading strides. reshape also handles noncontiguous leading dimensions.
        original_shape = x.shape
        x = x.reshape(-1, original_shape[-1])
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            residual = residual.reshape(-1, original_shape[-1])
            out, residual_out = torch_mlu_ops.fused_rms_norm(
                x,
                residual,
                self.weight.data,
                None,
                None,
                self.variance_epsilon,
                True,
            )
            return out.reshape(original_shape), residual_out.reshape(original_shape)
        out = torch_mlu_ops.fused_rms_norm(
            x,
            None,
            self.weight.data,
            None,
            None,
            self.variance_epsilon,
            False,
        )
        return out.reshape(original_shape)

    def forward_aiter(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Fix dsv4 dp attenton issue
        # the symptom is torch.AcceleratorError: HIP error: invalid configuration argument
        if x.shape[0] == 0:
            if residual is not None:
                return x, residual
            return x
        if not x.is_cuda:
            # AITER kernels dereference activations as GPU pointers; a CPU
            # input (e.g. unit tests building modules on CPU) aborts the
            # process with HSA_STATUS_ERROR_MEMORY_FAULT instead of raising.
            return self.forward_native(x, residual, post_residual_addition)
        if self.weight.data.dtype != x.dtype:
            # AITER's ROCm rmsnorm2d_fwd requires weight/activation dtypes to match;
            # FP32 weight + BF16 activation yields finite-but-corrupted output on gfx950.
            return self.forward_native(x, residual, post_residual_addition)
        if is_batch_invariant_mode_enabled():
            if residual is not None:
                fused = self._batch_invariant_add_rms_norm(
                    x, residual, post_residual_addition
                )
                if fused is not None:
                    return fused
            if (
                residual is not None
                or self.cast_x_before_out_mul
                or get_exec().deterministic.rl_on_policy_target == "fsdp"
                or (self._fused_pad_kernel is not None and self.x_pad_to_multiple > 0)
            ):
                return self.forward_native(x, residual, post_residual_addition)
            original_shape = x.shape
            needs_reshape = x.dim() != 2
            if needs_reshape:
                x = x.contiguous().reshape(-1, original_shape[-1])
            out = rms_norm_batch_invariant(
                x,
                self.weight.data,
                self.variance_epsilon,
            )
            if needs_reshape:
                out = out.reshape(original_shape)
            return out

        # AITER's RMSNorm kernels require 2D contiguous inputs.
        original_shape = x.shape
        residual_shape = residual.shape if residual is not None else original_shape
        needs_reshape = x.dim() != 2
        if needs_reshape:
            x = x.contiguous().reshape(-1, original_shape[-1])
            if residual is not None:
                residual = residual.contiguous().reshape(-1, residual_shape[-1])
            if post_residual_addition is not None:
                post_residual_addition = post_residual_addition.contiguous().reshape(
                    -1, post_residual_addition.shape[-1]
                )
        else:
            if not x.is_contiguous():
                x = x.contiguous()
            if residual is not None and not residual.is_contiguous():
                residual = residual.contiguous()

        # Fused (add +) rmsnorm + zero-pad path. Triggered when caller
        # constructed RMSNorm with x_pad_to_multiple > 0. Output last
        # dim is padded up; residual_out stays at original width. Used
        # by callers (e.g. GPT-OSS MXFP4 MoE) whose immediate consumer
        # needs a padded hidden_size — folding the pad in here removes a
        # separate launch.
        if self._fused_pad_kernel is not None and self.x_pad_to_multiple > 0:
            if post_residual_addition is not None and residual is not None:
                residual = residual + post_residual_addition
            result = self._fused_pad_kernel(
                x,
                self.weight.data,
                self.variance_epsilon,
                residual,
                self.x_pad_to_multiple,
            )
            if needs_reshape and residual is not None:
                output, residual_out = result
                output_shape = (*original_shape[:-1], output.shape[-1])
                return output.reshape(output_shape), residual_out.reshape(
                    residual_shape
                )
            return result
        if residual is not None:
            residual_out = torch.empty_like(x)
            output = torch.empty_like(x)
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            fused_add_rms_norm(
                output,
                x,
                residual,
                residual_out,
                self.weight.data,
                self.variance_epsilon,
            )
            if needs_reshape:
                return output.reshape(original_shape), residual_out.reshape(
                    residual_shape
                )
            return output, residual_out
        output = rms_norm(x, self.weight.data, self.variance_epsilon)
        if needs_reshape:
            output = output.reshape(original_shape)
        return output

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Fallback to native implementation if vllm is not available
        if not _has_vllm_rms_norm:
            return self.forward_native(x, residual, post_residual_addition)

        if is_batch_invariant_mode_enabled():
            if residual is not None:
                fused = self._batch_invariant_add_rms_norm(
                    x, residual, post_residual_addition
                )
                if fused is not None:
                    return fused
            if (
                residual is not None
                or self.cast_x_before_out_mul
                or get_exec().deterministic.rl_on_policy_target == "fsdp"
            ):
                return self.forward_native(x, residual, post_residual_addition)
            return rms_norm_batch_invariant(
                x,
                self.weight.data,
                self.variance_epsilon,
            )

        if not x.is_contiguous():
            # NOTE: Remove this if aiter kernel supports discontinuous input
            x = x.contiguous()
        if residual is not None:
            out = torch.empty_like(x)
            residual_out = torch.empty_like(x)
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            fused_add_rms_norm(
                out, x, residual_out, residual, self.weight.data, self.variance_epsilon
            )
            return out, residual_out
        out = torch.empty_like(x)
        rms_norm(out, x, self.weight.data, self.variance_epsilon)
        return out

    def forward_musa(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE):
            return self.forward_native(x, residual, post_residual_addition)

        if not x.is_contiguous():
            x = x.contiguous()

        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            fused_add_rmsnorm(x, residual, self.weight.data, self.variance_epsilon)
            return x, residual

        out = nn.functional.rms_norm(
            x, (self.hidden_size,), self.weight.data, self.variance_epsilon
        )
        return out

    def forward_native(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if not x.is_contiguous():
            x = x.contiguous()
        orig_dtype = self.override_orig_dtype or x.dtype
        x = x.to(torch.float32)
        if residual is not None:
            x = x + residual.to(torch.float32)
            if post_residual_addition is not None:
                x = x + post_residual_addition.to(torch.float32)
            if self.fp32_residual:
                residual = x.clone()
            else:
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

        variance = x_var.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)

        if self.cast_x_before_out_mul:
            x = self.weight * x.to(orig_dtype)
        else:
            x = (x * self.weight).to(orig_dtype)

        if residual is None:
            return x
        else:
            return x, residual

    def forward_cpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if _is_cpu_amx_available:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                torch.ops.sgl_kernel.fused_add_rmsnorm_cpu(
                    x, residual, self.weight.data, self.variance_epsilon
                )
                return x, residual
            return torch.ops.sgl_kernel.rmsnorm_cpu(
                x, self.weight.data, self.variance_epsilon
            )
        else:
            return self.forward_native(x, residual, post_residual_addition)

    def forward_xpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_linear: Optional[nn.Module] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.variance_size_override is not None:
            return self.forward_native(x, residual, post_residual_addition)
        if is_batch_invariant_mode_enabled():
            if residual is not None:
                fused = self._batch_invariant_add_rms_norm(
                    x, residual, post_residual_addition
                )
                if fused is not None:
                    return fused
            if (
                residual is not None
                or get_exec().deterministic.rl_on_policy_target == "fsdp"
            ):
                return self.forward_native(x, residual, post_residual_addition)
            return rms_norm_batch_invariant(
                x,
                self.weight.data,
                self.variance_epsilon,
            )
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            fused_add_rmsnorm(x, residual, self.weight.data, self.variance_epsilon)
            return x, residual
        out = rmsnorm(x, self.weight.data, self.variance_epsilon)
        return out

    def forward_with_allreduce_fusion(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        use_attn_tp_group: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward with allreduce fusion, prioritizing flashinfer fused operations."""
        return _forward_with_allreduce_fusion(
            self, x, residual, post_residual_addition, self.weight, use_attn_tp_group
        )

    def forward_with_allreduce_fusion_quant_per_group(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        group_size: int = 128,
        use_attn_tp_group: bool = True,
        keep_bf16: bool = False,
    ):
        """Fused AR + RMSNorm + per-group FP8 quant (ROCm/aiter path).

        Returns ``((fp8, scale), residual)`` when ``keep_bf16=False``;
        ``((bf16, fp8, scale), residual)`` when ``keep_bf16=True``;
        or ``None`` when no fused path is available (caller must fall back to
        the standard fused AR+RMSNorm + separate quant path).
        """
        return _forward_with_allreduce_fusion_quant_per_group(
            self, x, residual, self.weight, group_size, use_attn_tp_group, keep_bf16
        )

    def forward_with_per_tensor_quant_fusion(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.dtype],
        Tuple[Tuple[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor],
    ]:
        """Fused RMSNorm + static per-tensor FP8 quantization.

        The normed activation is quantized to ``fp8_dtype`` using the per-tensor
        reciprocal ``scale`` (same convention as ``static_quant_fp8``:
        ``q = normed / scale``), so a downstream FP8 linear carrying a matching
        static ``input_scale`` can skip its own activation quant.

        The quantized activation is emitted as a ``(fp8_out, scale, orig_dtype)``
        tuple; ``orig_dtype`` (the un-quantized activation dtype) is carried so
        the downstream FP8 GEMM produces its output in the model's dtype rather
        than defaulting to bf16.

        Return contract mirrors ``forward``:
        * no residual -> ``(fp8_out, scale, orig_dtype)``
        * w/ residual -> ``((fp8_out, scale, orig_dtype), residual_out)``
        """
        orig_dtype = x.dtype
        needs_reshape = x.dim() != 2
        if needs_reshape:
            original_shape = x.shape
            x = x.contiguous().reshape(-1, original_shape[-1])
        elif not x.is_contiguous():
            x = x.contiguous()

        out = torch.empty_like(x, dtype=fp8_dtype)
        use_jit = (
            self.use_jit_rmsnorm
            and fp8_dtype == torch.float8_e4m3fn
            and x.dtype in _JIT_RMSNORM_DTYPES
            and x.dtype == self.weight.dtype
        )
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            if residual.dim() != 2:
                residual = residual.contiguous().reshape(-1, residual.shape[-1])
            elif not residual.is_contiguous():
                residual = residual.contiguous()
            # In-place: residual += x, then out = quant(rmsnorm(residual) * w).
            if use_jit:
                _jit_fused_add_rmsnorm_quant(
                    x, residual, self.weight.data, scale, out, self.variance_epsilon
                )
            else:
                _flashinfer_fused_add_rmsnorm_quant(
                    out, x, residual, self.weight.data, scale, self.variance_epsilon
                )
            if needs_reshape:
                out = out.reshape(original_shape)
                residual = residual.reshape(original_shape)
            return (out, scale, orig_dtype), residual

        if use_jit:
            _jit_rmsnorm_quant(x, self.weight.data, scale, out, self.variance_epsilon)
        else:
            _flashinfer_rmsnorm_quant(
                out, x, self.weight.data, scale, self.variance_epsilon
            )
        if needs_reshape:
            out = out.reshape(original_shape)
        return out, scale, orig_dtype


def exact_rms_norm(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    """``norm`` through torch's rms_norm, which, unlike the fused kernel, matches
    a trainer that uses it bit for bit."""
    return F.rms_norm(x, (x.shape[-1],), norm.weight, norm.variance_epsilon)


class LayerNorm(BaseFusedOp):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        bias: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        self.elementwise_affine = elementwise_affine
        self.use_bias = bias
        self.dtype = dtype

        self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=self.dtype))
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=self.dtype))

    def forward_cuda(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if (
            _flashinfer_layernorm_available
            and x.dtype == torch.bfloat16
            and self.dtype == torch.float32
        ):
            return layernorm(x, self.weight, self.bias, self.variance_epsilon)
        else:
            return self.forward_native(x)

    def forward_native(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        weight = self.weight if self.elementwise_affine else None
        bias = self.bias if self.use_bias else None
        orig_dtype = x.dtype
        x = x.to(self.dtype)
        return F.layer_norm(
            x,
            (self.hidden_size,),
            weight=weight,
            bias=bias,
            eps=self.variance_epsilon,
        ).to(orig_dtype)

    def forward_hip(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if (
            _has_aiter_layer_norm
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.dtype == self.dtype
        ):
            orig_shape = x.shape
            x = x.reshape(-1, self.hidden_size)
            return layer_norm(x, self.weight, self.bias, self.variance_epsilon).view(
                orig_shape
            )
        else:
            return self.forward_native(x)

    def forward_npu(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_native(x)

    def forward_cpu(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if _is_cpu_amx_available:
            bias_data = self.bias.data if self.use_bias else None
            return torch.ops.sgl_kernel.layernorm_cpu(
                x, self.weight.data, bias_data, self.variance_epsilon
            )
        else:
            return self.forward_native(x)

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight if self.elementwise_affine else None
        bias = self.bias if self.use_bias else None
        if (
            x.numel() > 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.dtype == self.dtype
            and x.stride(-1) == 1
            and (weight is None or weight.dtype == x.dtype)
            and (bias is None or bias.dtype == x.dtype)
        ):
            output = torch_mlu_ops.fused_layer_norm(
                x=x.reshape(-1, self.hidden_size),
                residual=None,
                gamma=weight,
                beta=bias,
                bias=None,
                eps=self.variance_epsilon,
                store_output_before_norm=False,
            )
            return output.reshape(x.shape)
        else:
            return self.forward_native(x)


class GemmaRMSNorm(BaseFusedOp):
    supports_non_attn_tp_allreduce = True

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.register_buffer(
            "gemma_weight", torch.ones_like(self.weight), persistent=False
        )
        # (Chen-0210) Gemma weight = standard_weight + 1. Precompute once.
        # If TRTLLM allreduce fusion ever provides gemma-style norm
        # natively, this can be removed.
        self.weight.weight_loader = self._weight_loader

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)
        self.refresh_gemma_weight()

    def refresh_gemma_weight(self) -> None:
        # Keep storage stable for CUDA graphs or fused paths that capture this buffer.
        # CPU offload may move the parameter to host while the buffer stays on device.
        self.gemma_weight.copy_(self.weight.data).add_(1.0)

    def plain_cuda_norm(self) -> Optional[Callable]:
        """Direct launcher for GemmaRMSNorm.forward_cuda on 2D FP16/BF16 tensors."""
        from torch.nn.modules import module as nn_module

        from sglang.kernels import fused_op
        from sglang.kernels.kernel_api_logging import _KERNEL_API_LOG_LEVEL

        if (
            not _is_cuda
            or type(self) is not GemmaRMSNorm
            or _KERNEL_API_LOG_LEVEL != 0
            or fused_op.get_fused_op_backend() is not None
            or self.is_torch_compile
        ):
            return None
        method = self._forward_method or self._resolve_forward_method()
        if getattr(method, "__func__", None) is not GemmaRMSNorm.forward_cuda:
            return None

        def run(
            x: torch.Tensor,
            residual: Optional[torch.Tensor] = None,
            post_residual_addition: Optional[torch.Tensor] = _UNSET,
        ):
            if (
                (
                    post_residual_addition is not _UNSET
                    and post_residual_addition is not None
                )
                or self._forward_pre_hooks
                or self._forward_hooks
                or nn_module._global_forward_pre_hooks
                or nn_module._global_forward_hooks
                or fused_op._trace_enabled
                or fused_op.get_fused_op_backend() is not None
                or self.is_torch_compile
                or torch.compiler.is_compiling()
                or x.dtype not in _JIT_RMSNORM_DTYPES
                or x.dim() != 2
                or x.numel() == 0
            ):
                if post_residual_addition is not _UNSET:
                    return self(x, residual, post_residual_addition)
                if residual is not None:
                    return self(x, residual)
                return self(x)
            if residual is None:
                if _flashinfer_norm is None or _flashinfer_norm._USE_CUDA_NORM:
                    return gemma_rmsnorm(x, self.weight.data, self.variance_epsilon)
                return _gemma_rmsnorm(x, self.weight.data, self.variance_epsilon)
            if _flashinfer_norm is None or _flashinfer_norm._USE_CUDA_NORM:
                gemma_fused_add_rmsnorm(
                    x, residual, self.weight.data, self.variance_epsilon
                )
            else:
                _gemma_fused_add_rmsnorm(
                    x, residual, self.weight.data, self.variance_epsilon
                )
            return x, residual

        return run

    def _forward_impl(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        needs_reshape = x.dim() != 2 and residual is None
        if needs_reshape:
            original_shape = x.shape
            x = x.contiguous().reshape(-1, original_shape[-1])
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            if _flashinfer_norm is None or _flashinfer_norm._USE_CUDA_NORM:
                gemma_fused_add_rmsnorm(
                    x, residual, self.weight.data, self.variance_epsilon
                )
            else:
                _gemma_fused_add_rmsnorm(
                    x, residual, self.weight.data, self.variance_epsilon
                )
            return x, residual
        if _flashinfer_norm is None or _flashinfer_norm._USE_CUDA_NORM:
            out = gemma_rmsnorm(x, self.weight.data, self.variance_epsilon)
        else:
            out = _gemma_rmsnorm(x, self.weight.data, self.variance_epsilon)
        if needs_reshape:
            out = out.reshape(original_shape)
        return out

    def forward_native(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        orig_dtype = x.dtype
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            x = x + residual
            residual = x

        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        x = x * (1.0 + self.weight.float())
        x = x.to(orig_dtype)
        return x if residual is None else (x, residual)

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self._forward_impl(x, residual, post_residual_addition)

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if _use_aiter and _has_rocm_triton_gemma_rms_norm:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                return rocm_triton_gemma_fused_add_rmsnorm(
                    x, residual, self.weight.data, self.variance_epsilon
                )
            return rocm_triton_gemma_rmsnorm(x, self.weight.data, self.variance_epsilon)

        if not _has_vllm_rms_norm:
            if _has_rocm_triton_gemma_rms_norm and x.dim() == 2:
                # one kernel instead of forward_native's op chain, same rounding points
                if residual is not None:
                    if post_residual_addition is not None:
                        residual = residual + post_residual_addition
                    return rocm_triton_gemma_fused_add_rmsnorm(
                        x,
                        residual,
                        self.weight.data,
                        self.variance_epsilon,
                        round_sum=True,
                    )
                return rocm_triton_gemma_rmsnorm(
                    x, self.weight.data, self.variance_epsilon
                )
            return self.forward_native(x, residual, post_residual_addition)

        if _use_aiter:
            # AITER's ROCm rmsnorm2d_fwd has the same dtype requirement here;
            # keep Gemma RMSNorm on native torch math for correctness.
            return self.forward_native(x, residual, post_residual_addition)
        else:
            w = self.gemma_weight
            # vllm API: rms_norm(out, input, weight, eps) -> None (in-place)
            #           fused_add_rms_norm(out, input, residual_out, residual, weight, eps)
            if not x.is_contiguous():
                x = x.contiguous()
            if residual is not None:
                out = torch.empty_like(x)
                residual_out = torch.empty_like(x)
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                fused_add_rms_norm(
                    out, x, residual_out, residual, w, self.variance_epsilon
                )
                return out, residual_out
            out = torch.empty_like(x)
            rms_norm(out, x, w, self.variance_epsilon)
            return out

    def forward_cpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if _is_cpu_amx_available:
            if residual is not None:
                if post_residual_addition is not None:
                    residual = residual + post_residual_addition
                torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_cpu(
                    x, residual, self.weight.data, self.variance_epsilon
                )
                return x, residual
            return torch.ops.sgl_kernel.gemma_rmsnorm_cpu(
                x, self.weight.data, self.variance_epsilon
            )
        return self.forward_native(x, residual, post_residual_addition)

    def forward_npu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if envs.SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM.get():
            return self.forward_native(x, residual)
        if residual is not None:
            if post_residual_addition is not None:
                residual = residual + post_residual_addition
            norm_out, _, residual = npu_norm_ops.add_rms_norm(
                residual, x, self.gemma_weight.to(x.dtype), self.variance_epsilon
            )
            return norm_out, residual

        x, _ = npu_gemma_rms_norm(x, self.weight, self.variance_epsilon)
        return x

    def forward_xpu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self._forward_impl(x, residual, post_residual_addition)

    def forward_musa(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # sgl_kernel's gemma norm ops are built for MUSA (see the import gate
        # above); opt into the CUDA-path implementation explicitly.
        return self._forward_impl(x, residual, post_residual_addition)

    def forward_mlu(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if (
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            or is_batch_invariant_mode_enabled()
        ):
            raise NotImplementedError(
                "Deterministic inference is not supported for MLU RMSNorm yet."
            )
        if (
            x.numel() > 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.stride(-1) == 1
            and self.weight.dtype == x.dtype
            and (
                residual is None
                or (residual.dtype == x.dtype and residual.stride(-1) == 1)
            )
            and (
                residual is None
                or post_residual_addition is None
                or post_residual_addition.dtype == x.dtype
            )
        ):
            if residual is not None and post_residual_addition is not None:
                residual = residual + post_residual_addition
            shape = x.shape
            result = torch_mlu_ops.fused_rms_norm(
                x=x.reshape(-1, shape[-1]),
                residual=(
                    residual.reshape(-1, shape[-1]) if residual is not None else None
                ),
                gamma=self.weight,
                beta=None,
                bias=None,
                eps=self.variance_epsilon,
                store_output_before_norm=residual is not None,
                gamma_add_coef=1.0,
            )
            if residual is None:
                return result.reshape(shape)
            output, residual_out = result
            return output.reshape(shape), residual_out.reshape(shape)
        else:
            return self.forward_native(x, residual, post_residual_addition)

    def forward_with_allreduce_fusion(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        use_attn_tp_group: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward with allreduce fusion; uses 1 + weight for fused kernels."""
        return _forward_with_allreduce_fusion(
            self,
            x,
            residual,
            post_residual_addition,
            self.gemma_weight,
            use_attn_tp_group=use_attn_tp_group,
        )

    def forward_with_allreduce_fusion_quant_per_group(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        group_size: int = 128,
        use_attn_tp_group: bool = True,
        keep_bf16: bool = False,
    ):
        """Fused AR + RMSNorm + per-group FP8 quant (Gemma-style: weight + 1)."""
        return _forward_with_allreduce_fusion_quant_per_group(
            self,
            x,
            residual,
            self.gemma_weight,
            group_size,
            use_attn_tp_group,
            keep_bf16,
        )


class Gemma3RMSNorm(BaseFusedOp):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        # Re-dispatch

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward_native(self, x, residual: Optional[torch.Tensor] = None):
        if residual is not None:
            residual = x + residual
            x = residual
        output = self._norm(x.float())
        # Llama does x.to(float16) * w whilst Gemma3 is (x * w).to(float16)
        # See https://github.com/huggingface/transformers/pull/29402
        output = output * (1.0 + self.weight.float())
        output = output.type_as(x)
        return output if residual is None else (output, residual)

    def forward_cpu(self, x, residual: Optional[torch.Tensor] = None):
        if residual is not None:
            return self.forward_native(x, residual)
        if _is_cpu_amx_available and x.stride(-1) == 1:
            return torch.ops.sgl_kernel.gemma3_rmsnorm_cpu(x, self.weight, self.eps)
        return self.forward_native(x)

    def forward_cuda(self, x, residual: Optional[torch.Tensor] = None):
        if residual is not None:
            # The decoder residual is token-major and contiguous. The fused
            # kernel updates both tensors in place: x becomes the normalized
            # output and residual becomes x + residual for the next layer.
            gemma_fused_add_rmsnorm(x, residual, self.weight.data, self.eps)
            return x, residual
        if x.dim() == 2:
            return gemma_rmsnorm(x, self.weight.data, self.eps)
        if x.numel() == 0:
            return x
        # q_norm and k_norm get [tokens, heads, head_dim]. The norm reduces over
        # the last dim only, so flatten the leading dims for the fused kernel.
        flat = x.contiguous().view(-1, x.shape[-1])
        return gemma_rmsnorm(flat, self.weight.data, self.eps).view(x.shape)

    def forward_xpu(self, x, residual: Optional[torch.Tensor] = None):
        if residual is not None and x.dim() == 2:
            # The decoder residual is token-major and contiguous. The fused
            # kernel updates both tensors in place: x becomes the normalized
            # output and residual becomes x + residual for the next layer.
            gemma_fused_add_rmsnorm(x, residual, self.weight.data, self.eps)
            return x, residual
        # The XPU kernel flattens leading dims internally, so 2D/3D/4D inputs go
        # through directly without a Python-side reshape. It handles
        # non-contiguous batch/row strides but requires a contiguous last dim,
        # which a permuted hidden state may not have.
        elif residual is None and x.dim() in (2, 3, 4):
            if x.stride(-1) != 1:
                x = x.contiguous()
            return gemma_rmsnorm(x, self.weight.data, self.eps)
        return self.forward_native(x, residual)

    def forward_musa(self, x, residual: Optional[torch.Tensor] = None):
        # sgl_kernel's gemma norm ops are built for MUSA; follow the CUDA path.
        return self.forward_cuda(x, residual)

    def forward_hip(self, x, residual: Optional[torch.Tensor] = None):
        # sgl_kernel's gemma_rmsnorm/gemma_fused_add_rmsnorm are not available on
        # ROCm; delegate to the pure-PyTorch implementation.
        return self.forward_native(x, residual)

    def forward_npu(self, x, residual: Optional[torch.Tensor] = None):
        if envs.SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM.get():
            return self.forward_native(x, residual)
        if residual is not None:
            return self.forward_native(x, residual)
        output, _ = npu_gemma_rms_norm(x, self.weight, self.eps)
        return output

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"

    def forward_mlu(
        self, x: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if (
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            or is_batch_invariant_mode_enabled()
        ):
            raise NotImplementedError(
                "Deterministic inference is not supported for MLU RMSNorm yet."
            )
        if (
            x.numel() > 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.stride(-1) == 1
            and self.weight.dtype == x.dtype
            and (
                residual is None
                or (residual.dtype == x.dtype and residual.stride(-1) == 1)
            )
        ):
            shape = x.shape
            result = torch_mlu_ops.fused_rms_norm(
                x=x.reshape(-1, shape[-1]),
                residual=(
                    residual.reshape(-1, shape[-1]) if residual is not None else None
                ),
                gamma=self.weight,
                beta=None,
                bias=None,
                eps=self.eps,
                store_output_before_norm=residual is not None,
                gamma_add_coef=1.0,
            )
            if residual is None:
                return result.reshape(shape)
            output, residual_out = result
            return output.reshape(shape), residual_out.reshape(shape)
        else:
            return self.forward_native(x, residual)


class Gemma4RMSNorm(BaseFusedOp):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        scale_shift: float = 0.0,
        with_scale: bool = True,
    ):
        super().__init__()
        self.with_scale = with_scale

        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_buffer("weight", torch.ones(dim), persistent=False)

        self.eps = eps
        self.scale_shift = scale_shift

    def __repr__(self):
        dim = self.weight.shape[0]
        return (
            f"{self.__class__.__name__}(dim={dim}, eps={self.eps}, "
            f"with_scale={self.with_scale}, scale_shift={self.scale_shift})"
        )

    def _norm(self, x):
        mean_squared = x.pow(2).mean(-1, keepdim=True) + self.eps
        return x * torch.pow(mean_squared, -0.5)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        normed_output = self._norm(x.float())
        if self.with_scale:
            normed_output = normed_output * (self.weight.float() + self.scale_shift)
        return normed_output.type_as(x)

    def forward_cpu(self, x: torch.Tensor) -> torch.Tensor:
        if _is_cpu_amx_available:
            # the kernel needs a last-dim-contiguous input; the audio conformer
            # normalizes its depthwise conv output, which arrives permuted
            if x.stride(-1) != 1:
                x = x.contiguous()
            return torch.ops.sgl_kernel.gemma4_rmsnorm_cpu(
                x, self.weight.data, self.eps, self.scale_shift, self.with_scale
            )
        return self.forward_native(x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        needs_reshape = x.dim() != 2
        if needs_reshape:
            original_shape = x.shape
            x = x.contiguous().reshape(-1, original_shape[-1])
        if self.with_scale and self.scale_shift == 1.0:
            # gemma_rmsnorm: norm(x) * (1 + weight)
            out = gemma_rmsnorm(x, self.weight.data, self.eps)
        else:
            # rmsnorm: norm(x) * weight
            # with_scale=False → weight is ones → norm(x) * 1 = norm(x)
            # scale_shift=0.0 → standard RMSNorm without +1 shift
            out = rmsnorm(x, self.weight.data, self.eps)

        if needs_reshape:
            out = out.reshape(original_shape)
        return out

    def forward_xpu(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        if self.with_scale and self.scale_shift == 1.0:
            out = gemma_rmsnorm(x, self.weight.data, self.eps)
        else:
            out = rmsnorm(x, self.weight.data, self.eps)
        return out

    def forward_musa(self, x: torch.Tensor) -> torch.Tensor:
        # sgl_kernel's gemma norm ops are built for MUSA; follow the CUDA path.
        return self.forward_cuda(x)

    def forward_hip(self, x: torch.Tensor) -> torch.Tensor:
        # sgl_kernel's gemma_rmsnorm is not available on ROCm;
        # delegate to the pure-PyTorch implementation.
        return self.forward_native(x)

    def forward_mlu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            or is_batch_invariant_mode_enabled()
        ):
            raise NotImplementedError(
                "Deterministic inference is not supported for MLU RMSNorm yet."
            )
        gamma = self.weight if self.with_scale else None
        if (
            x.numel() > 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.stride(-1) == 1
            and (gamma is None or gamma.dtype == x.dtype)
        ):
            output = torch_mlu_ops.fused_rms_norm(
                x=x.reshape(-1, x.shape[-1]),
                residual=None,
                gamma=gamma,
                beta=None,
                bias=None,
                eps=self.eps,
                store_output_before_norm=False,
                gamma_add_coef=self.scale_shift if self.with_scale else 0.0,
            )
            return output.reshape(x.shape)
        else:
            return self.forward_native(x)
