"""Dense activation/quantization fusion: the block-FP8 DeepGEMM path on CUDA, and
on gfx95 the aiter bpreshuffle block-FP8 path and per-tensor FP8 down projections."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.gemm.fused_a_gemm import fp8_small_m_max_tokens
from sglang.srt.layers import layernorm_sp
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_lora,
    get_parallel,
    get_platform,
)
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.linear import RowParallelLinear

_is_hip = is_hip()


def aiter_takes_fp8_group_input(linear) -> bool:
    """Whether ``linear`` runs aiter's bpreshuffle block-FP8 GEMM, so it can take
    a pre-quantized ``(fp8, 1x128 group scale)`` input. Valid only after weight
    loading, which is where the bpreshuffle is applied."""
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    method = getattr(linear, "quant_method", None)
    weight = getattr(linear, "weight", None)
    return (
        getattr(linear, "aiter_bpreshuffled", False)
        and type(method) is Fp8LinearMethod
        and not (method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8)
        and getattr(weight, "_ptpc_weight", None) is None
        and getattr(weight, "_mxscale_w_scale", None) is None
        and not hasattr(linear, "base_layer")
    )


def aiter_prefers_bf16_input(linear, num_tokens: int) -> bool:
    """Whether ``linear`` runs ``num_tokens`` rows faster on the gfx950 small-M
    GEMM, which quantizes its bf16 input itself, than on a pre-quantized input;
    a producer then keeps its output in bf16."""
    from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as smallm

    n, k = linear.weight.shape
    return linear.bias is None and smallm.prefers_bf16_input(num_tokens, n, k)


def deepgemm_takes_fp8_group_input(linear) -> bool:
    """Whether ``linear`` runs Blackwell DeepGEMM [128, 128] UE8M0 block-FP8
    and can consume a pre-quantized ``(fp8, packed_int32_ue8m0_scale)`` tuple
    directly from a fused RMSNorm+quant producer."""
    if not (is_cuda() and get_platform().is_sm100):
        return False

    from sglang.kernels.ops.layernorm.rmsnorm_fp8_group_quant import (
        is_supported_rmsnorm_fp8_group_quant_hidden_size,
    )
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import (
        _deepgemm_block_fp8_supported,
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    method = getattr(linear, "quant_method", None)
    weight = getattr(linear, "weight", None)
    weight_scale = getattr(linear, "weight_scale_inv", None)
    if not (
        type(method) is Fp8LinearMethod
        and method.weight_block_size == [128, 128]
        and method.quant_config.activation_scheme == "dynamic"
        and not (method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8)
        and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and weight is not None
        and weight.ndim == 2
        and weight_scale is not None
        and weight_scale.dtype == torch.int32
        and is_supported_rmsnorm_fp8_group_quant_hidden_size(weight.shape[1])
        and not hasattr(linear, "base_layer")
    ):
        return False
    backend = method.w8a8_block_fp8_linear
    if isinstance(backend, partial):
        if backend.args or set(backend.keywords) - {"act_scale_ue8m0"}:
            return False
        backend = backend.func
    return backend is deepgemm_w8a8_block_fp8_linear_with_fallback and (
        _deepgemm_block_fp8_supported(
            weight.shape, method.weight_block_size, torch.bfloat16
        )
    )


def cutlass_takes_fp8_group_input(linear) -> bool:
    """Whether ``linear`` runs SM120 CUTLASS [128, 128] FP32-scale block-FP8
    and can consume a pre-quantized ``(fp8, col_major_fp32_scale)`` tuple."""
    if not (is_cuda() and get_platform().is_sm120):
        return False

    from sglang.kernels.ops.layernorm.rmsnorm_fp8_group_quant import (
        is_supported_rmsnorm_fp8_group_quant_hidden_size,
    )
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import (
        cutlass_w8a8_block_fp8_linear_with_fallback,
    )

    method = getattr(linear, "quant_method", None)
    weight = getattr(linear, "weight", None)
    weight_scale = getattr(linear, "weight_scale_inv", None)
    if not (
        type(method) is Fp8LinearMethod
        and method.weight_block_size == [128, 128]
        and method.quant_config.activation_scheme == "dynamic"
        and not (method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8)
        and weight is not None
        and weight.ndim == 2
        and weight.shape[0] % 128 == 0
        and weight.shape[1] % 128 == 0
        and weight_scale is not None
        and weight_scale.dtype == torch.float32
        and is_supported_rmsnorm_fp8_group_quant_hidden_size(weight.shape[1])
        and not hasattr(linear, "base_layer")
    ):
        return False
    backend = method.w8a8_block_fp8_linear
    if isinstance(backend, partial):
        if backend.args or backend.keywords:
            return False
        backend = backend.func
    return backend is cutlass_w8a8_block_fp8_linear_with_fallback


def cuda_block_fp8_norm_quant_format(linear) -> str:
    """Return the fused RMSNorm+1x128 FP8 quant format ``linear`` accepts on CUDA."""
    from sglang.srt.layers.linear import LinearBase

    if not isinstance(linear, LinearBase) or linear.params_dtype != torch.bfloat16:
        return ""
    if deepgemm_takes_fp8_group_input(linear):
        return "fp8_ue8m0"
    if cutlass_takes_fp8_group_input(linear):
        return "fp8_cutlass"
    return ""


def boundary_checks_sp_entry(boundary) -> bool:
    """Whether ``boundary`` enters the layer stack with a SEQUENCE_PARALLEL path."""
    from sglang.srt.layers.layer_boundary.contracts import BatchVariant

    plan = getattr(boundary, "plan", None)
    return bool(
        plan is not None
        and plan.enters_stack
        and BatchVariant.SEQUENCE_PARALLEL in plan.paths
    )


def norm_read_uses_sp(
    checks_sp_entry: bool,
    forward_mode: ForwardMode,
    num_tokens: int,
) -> bool:
    """Whether LayerNorm SP applies to this layer's norm read.

    Only the first boundary entering the layer stack with a SEQUENCE_PARALLEL
    path needs ``layernorm_sp.runs_sp`` before ``StageBoundary._select`` writes
    ``sp_active`` on EXTEND; all subsequent layers and non-SP/decode forwards
    reuse ``get_forward().sp_active``.
    """
    if checks_sp_entry:
        return forward_mode == ForwardMode.EXTEND and layernorm_sp.runs_sp(
            forward_mode, num_tokens
        )
    return bool(get_forward().sp_active)


def deepgemm_prefers_bf16_input(linear, num_tokens: int) -> bool:
    """Whether ``linear`` should keep a BF16 input instead of pre-quantizing:
    sequence-parallel column projections all-gather BF16 first, and small-M
    W8A16 projections bypass FP8 activation quantization within the shape's
    small-M token budget."""
    if get_forward().sp_active:
        return True
    return bool(
        getattr(linear, "small_m_w8a16", False)
        and linear.bias is None
        and 1 <= num_tokens <= fp8_small_m_max_tokens(linear)
    )


def resolve_deepgemm_norm_quant_formats(
    layer,
    forward_batch,
    positions: torch.Tensor | None,
) -> tuple[str, str]:
    """Resolve ``(attn_quant_format, ffn_quant_format)`` for a dense decoder
    layer targeting Blackwell DeepGEMM [128, 128] UE8M0 block-FP8."""
    cache = getattr(layer, "_quant_formats_cache", ("", ""))
    if cache == ("", ""):
        return "", ""
    if not (
        forward_batch.forward_mode.is_decode() or forward_batch.forward_mode.is_extend()
    ):
        return "", ""

    norms = (
        getattr(layer, "input_layernorm", None),
        getattr(layer, "post_attention_layernorm", None),
    )
    linears = (
        getattr(layer.self_attn, "qkv_proj", None),
        getattr(layer.mlp, "gate_up_proj", None),
    )
    boundaries = (layer.attn_boundary, layer.ffn_boundary)
    if cache is None:
        from sglang.srt.layers.layer_boundary.residual.add_norm import (
            NORM_QUANT_READOUT,
            NormQuantReadout,
        )

        cache = tuple(
            cuda_block_fp8_norm_quant_format(linear)
            if norm is not None
            and linear is not None
            and isinstance(
                getattr(getattr(boundary, "plan", None), "read", NORM_QUANT_READOUT),
                NormQuantReadout,
            )
            else ""
            for norm, boundary, linear in zip(norms, boundaries, linears)
        )
        layer._quant_formats_cache = cache
        layer._checks_sp_entry = boundary_checks_sp_entry(layer.attn_boundary)
    if not any(cache) or not fp8_group_quant_fusion_allowed():
        return "", ""
    num_tokens = positions.shape[-1] if positions is not None else 0
    if norm_read_uses_sp(
        getattr(layer, "_checks_sp_entry", False),
        forward_batch.forward_mode,
        num_tokens,
    ):
        return "", ""
    return tuple(
        (
            quant
            if quant
            and boundary.reads_quantized(forward_batch)
            and not deepgemm_prefers_bf16_input(linear, num_tokens)
            else ""
        )
        for quant, boundary, linear in zip(cache, boundaries, linears)
    )


def fp8_group_quant_fusion_allowed() -> bool:
    """Whether this forward may hand an aiter bpreshuffle block-FP8 linear an
    input its producer already quantized, as the fused norm reads and the fused
    SiLU-and-mul do. The producers share this gate so they turn off together."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    deterministic = get_exec().deterministic
    return not (
        torch.compiler.is_compiling()
        or deterministic.enable_deterministic_inference
        or deterministic.rl_on_policy_target is not None
        or is_batch_invariant_mode_enabled()
        or get_lora().enable_lora
    )


class DenseSiluAndMulQuant:
    """Keep the normal activation unless down_proj can consume our FP8 tuple."""

    def __init__(self, down_proj: RowParallelLinear) -> None:
        self.enabled = False
        self.down_proj = down_proj
        self.quant_method = down_proj.quant_method
        self.aiter = use_aiter()
        # Resolved on the first decode: the bpreshuffle happens at weight load.
        self.aiter_enabled = None
        # ROCm: whether down_proj's weights turned out per-tensor, without a
        # static input scale; known only once they have loaded.
        self._per_tensor = None
        self._scale_ue8m0 = True
        if _is_hip:
            self.enabled = self._rocm_candidate(down_proj)
            return
        platform = get_platform() if is_cuda() else None
        if platform is None or not (platform.is_sm100 or platform.is_sm120):
            return

        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.layers.quantization.fp8_utils import (
            _deepgemm_block_fp8_supported,
            cutlass_w8a8_block_fp8_linear_with_fallback,
            deepgemm_w8a8_block_fp8_linear_with_fallback,
        )

        method = self.quant_method
        if not (
            type(down_proj) is RowParallelLinear
            and type(method) is Fp8LinearMethod
            and method.weight_block_size == [128, 128]
            and method.quant_config.activation_scheme == "dynamic"
            and not (method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8)
            and down_proj.input_is_parallel
        ):
            return
        backend = method.w8a8_block_fp8_linear
        if isinstance(backend, partial):
            if backend.args or set(backend.keywords) - {"act_scale_ue8m0"}:
                return
            backend = backend.func
        # The supported loader preserves matrix geometry, not tensor identity/device.
        self.weight_shape = (down_proj.output_size, down_proj.input_size_per_partition)
        if platform.is_sm100:
            self.enabled = (
                deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
                and backend is deepgemm_w8a8_block_fp8_linear_with_fallback
                and _deepgemm_block_fp8_supported(
                    self.weight_shape, method.weight_block_size, torch.bfloat16
                )
            )
        elif platform.is_sm120:
            self._scale_ue8m0 = False
            self.enabled = (
                backend is cutlass_w8a8_block_fp8_linear_with_fallback
                and self.weight_shape[0] % 128 == 0
                and self.weight_shape[1] % 128 == 0
            )

    def _rocm_candidate(self, down_proj: RowParallelLinear) -> bool:
        from sglang.srt.layers.linear import RowParallelLinear
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

        method = self.quant_method
        return (
            use_aiter()
            and is_gfx95_supported()
            and get_parallel().tp_size == 1
            and type(down_proj) is RowParallelLinear
            and type(method) is Fp8LinearMethod
            and method.weight_block_size is None
            and method.quant_config.activation_scheme == "dynamic"
            and not method.use_marlin
            and down_proj.input_is_parallel
        )

    def _forward_decode_rocm(
        self,
        x: torch.Tensor,
        act_fn: SiluAndMul,
        down_proj: RowParallelLinear,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.dtype]:
        from sglang.kernels.ops.quantization.aiter_fp8_quant_triton import (
            SILU_AND_MUL_FP8_PER_TENSOR_MAX_ROWS,
            silu_and_mul_fp8_per_tensor,
        )
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.layers.activation import SiluAndMul

        if self._per_tensor is None:
            # Then apply_fp8_linear quantizes act_fn's output dynamically per tensor.
            weight_scale = getattr(down_proj, "weight_scale", None)
            self._per_tensor = (
                weight_scale is not None
                and weight_scale.numel() == 1
                and getattr(down_proj, "input_scale", None) is None
                and not self.quant_method.use_per_token_if_dynamic
            )
        deterministic = get_exec().deterministic
        if (
            not self._per_tensor
            or down_proj is not self.down_proj
            or down_proj.quant_method is not self.quant_method
            or type(act_fn) is not SiluAndMul
            or (act_fn._forward_method or act_fn._resolve_forward_method())
            != act_fn.forward_cuda
            or act_fn.is_torch_compile
            or get_fused_op_backend() is not None
            or deterministic.enable_deterministic_inference
            or deterministic.rl_on_policy_target is not None
            or is_batch_invariant_mode_enabled()
            or get_lora().enable_lora
            or get_forward().sp_active
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not 0 < x.shape[0] <= SILU_AND_MUL_FP8_PER_TENSOR_MAX_ROWS
            or x.stride(1) != 1
            or x.shape[1] != 2 * down_proj.input_size_per_partition
        ):
            return act_fn(x)
        q, scale = silu_and_mul_fp8_per_tensor(x)
        return q, scale, x.dtype

    def forward(
        self,
        x: torch.Tensor,
        act_fn: SiluAndMul,
        down_proj: RowParallelLinear,
        *,
        is_decode: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Try fused activation+FP8 quantization; fall back to ``act_fn(x)``."""
        if (
            act_fn._forward_hooks
            or act_fn._forward_pre_hooks
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
        ):
            return act_fn(x)
        # On ROCm, enabled marks a per-tensor down_proj; the aiter group-quant
        # path is for block-FP8 ones, so the two never apply to the same layer.
        if self.aiter and not self.enabled:
            if not is_decode:
                return act_fn(x)
            return self._forward_decode_aiter(x, act_fn, down_proj)
        if not self.enabled or torch.compiler.is_compiling():
            return act_fn(x)
        if _is_hip:
            if not is_decode:
                return act_fn(x)
            return self._forward_decode_rocm(x, act_fn, down_proj)

        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.layers.activation import SiluAndMul

        deterministic = get_exec().deterministic
        if (
            down_proj is not self.down_proj
            or down_proj.quant_method is not self.quant_method
            or down_proj.weight.shape != self.weight_shape
            or type(act_fn) is not SiluAndMul
            or (act_fn._forward_method or act_fn._resolve_forward_method())
            != act_fn.forward_cuda
            or act_fn.is_torch_compile
            or get_fused_op_backend() is not None
            or deterministic.enable_deterministic_inference
            or deterministic.rl_on_policy_target is not None
            or is_batch_invariant_mode_enabled()
            or get_lora().enable_lora
            or get_forward().sp_active
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.ndim != 2
            or x.shape[0] == 0
            or (not self._scale_ue8m0 and x.shape[0] > 256)
            or (
                getattr(down_proj, "small_m_w8a16", False)
                and down_proj.bias is None
                and x.shape[0] <= fp8_small_m_max_tokens(down_proj)
            )
            or not x.is_contiguous()
            or x.data_ptr() % 32 != 0
            or x.stride(0) % 16 != 0
            or x.device != down_proj.weight.device
            or x.shape[1] != 2 * self.weight_shape[1]
        ):
            return act_fn(x)

        from sglang.kernels.ops.quantization.per_token_group_quant import (
            per_token_group_quant,
        )

        if not self._scale_ue8m0:
            m = x.shape[0]
            k = self.weight_shape[1]
            output_q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
            output_s = torch.empty(
                (k // 128, m), device=x.device, dtype=torch.float32
            ).transpose(0, 1)
            return per_token_group_quant(
                x,
                output_q=output_q,
                output_s=output_s,
                group_size=128,
                scale_ue8m0=False,
                fuse_silu_and_mul=True,
                silu_and_mul_mode="dense",
            )

        return per_token_group_quant(
            x,
            group_size=128,
            scale_ue8m0=True,
            column_major_scales=True,
            fuse_silu_and_mul=True,
            silu_and_mul_mode="dense",
        )

    def forward_decode(
        self,
        x: torch.Tensor,
        act_fn: SiluAndMul,
        down_proj: RowParallelLinear,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Try fusion for decode; retained for decode-only callers and tests."""
        return self.forward(x, act_fn, down_proj, is_decode=True)

    def _forward_decode_aiter(
        self,
        x: torch.Tensor,
        act_fn: SiluAndMul,
        down_proj: RowParallelLinear,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.quantization.fp8_utils import (
            emit_transposed_bpreshuffle_scale,
            view_aiter_fused_rms_transposed_fp8_scale,
        )

        if self.aiter_enabled is None:
            self.aiter_enabled = bool(
                aiter_takes_fp8_group_input(self.down_proj)
                and self.down_proj.input_size_per_partition % 128 == 0
            )
        if (
            not self.aiter_enabled
            or down_proj is not self.down_proj
            or type(act_fn) is not SiluAndMul
            or act_fn.is_torch_compile
            or not fp8_group_quant_fusion_allowed()
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[0] == 0
            or x.stride(1) != 1
            or x.shape[1] != 2 * down_proj.input_size_per_partition
            or aiter_prefers_bf16_input(down_proj, x.shape[0])
        ):
            return act_fn(x)

        from sglang.kernels.ops.activation.silu_mul_fp8_group_quant import (
            silu_mul_fp8_group_quant,
        )

        transpose = emit_transposed_bpreshuffle_scale(
            x.shape[0], on_bpreshuffle_gfx95=True
        )
        q, scale = silu_mul_fp8_group_quant(x, transpose_scale=transpose)
        if transpose:
            scale = view_aiter_fused_rms_transposed_fp8_scale(scale)
        return q, scale
