"""ModelOpt FP8 quantization support for diffusion models.

Handles checkpoints produced by NVIDIA Model Optimizer (ModelOpt) with
``quant_algo: "FP8"`` and ``quant_method: "modelopt"``.

Per quantized linear layer the checkpoint contains:
    .weight         float8_e4m3fn  [out, in]   FP8 quantized weight
    .weight_scale   float32        scalar       per-tensor weight scale
    .input_scale    float32        scalar       per-tensor static activation scale
    .bias           bfloat16       [out]        bias (unquantized)
    ._amax          (ignored)                   calibration artifact

Layers listed in the ``ignore`` field of the quantization config remain in
bfloat16 and use the standard unquantized linear method.
"""

from __future__ import annotations

import fnmatch
import logging
from typing import Any, Dict, List, Optional

import torch
from torch.distributed.tensor import DTensor, distribute_tensor

from sglang.kernels.ops.quantization.fp8_kernel import (
    scaled_fp8_quant,
    static_quant_fp8,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.models.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    apply_fp8_linear_bmm_flashinfer,
    cutlass_fp8_supported,
    flashinfer_per_tensor_fp8_supported,
)
from sglang.srt.layers.quantization.utils import convert_to_channelwise
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

# On Blackwell SM100 (B200), sgl_kernel.fp8_scaled_mm (CUTLASS) wins for small
# text batches (M <= 256), while cuBLASLt torch._scaled_mm with fused bias
# beats it by 13-37% across all diffusion shapes for M >= 384 with identical
# FP64-oracle RMS error.
_SM100_CUBLASLT_MIN_M = 384
_SM100_CAP_CACHE: dict[int, bool] = {}


def _is_sm100_cuda_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    dev_idx = 0 if device.index is None else int(device.index)
    cached = _SM100_CAP_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    try:
        res = torch.cuda.get_device_capability(dev_idx) == (10, 0)
    except Exception:
        res = False
    _SM100_CAP_CACHE[dev_idx] = res
    return res


def try_sm100_per_tensor_fp8_linear(
    *,
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    uniform_weight_scale: bool = False,
    pre_quant_output_dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """Dispatch large-M per-tensor FP8 GEMMs to cuBLASLt torch._scaled_mm on SM100."""
    if (
        not input.is_cuda
        or not _is_sm100_cuda_device(input.device)
        or weight.dtype != torch.float8_e4m3fn
        or input_scale is None
        or input_scale.numel() != 1
        or weight.shape[0] % 16 != 0
        or weight.shape[1] % 16 != 0
    ):
        return None

    if weight_scale.numel() == 1:
        scalar_w_scale = weight_scale.view(1)
    elif uniform_weight_scale and weight_scale.numel() > 0:
        scalar_w_scale = weight_scale.view(-1)[:1]
    else:
        return None

    input_2d = input.view(-1, input.shape[-1])
    if input_2d.shape[0] < _SM100_CUBLASLT_MIN_M:
        return None

    if is_batch_invariant_mode_enabled():
        return None

    if input_2d.dtype == torch.float8_e4m3fn:
        output_dtype = pre_quant_output_dtype or (
            bias.dtype if bias is not None else torch.bfloat16
        )
        qinput = input_2d if input_2d.is_contiguous() else input_2d.contiguous()
        x_scale = input_scale.view(1)
    elif input_2d.dtype in (torch.bfloat16, torch.float16):
        output_dtype = input_2d.dtype
        src = input_2d if input_2d.is_contiguous() else input_2d.contiguous()
        qinput, x_scale = static_quant_fp8(src, input_scale, repeat_scale=False)
        x_scale = x_scale.view(1)
    else:
        return None

    if output_dtype not in (torch.bfloat16, torch.float16):
        return None
    if bias is not None and (not bias.is_cuda or bias.dtype != output_dtype):
        return None

    out = torch._scaled_mm(
        qinput,
        weight,
        scale_a=x_scale,
        scale_b=scalar_w_scale,
        out_dtype=output_dtype,
        bias=bias,
        use_fast_accum=True,
    )
    return out.view(*input.shape[:-1], weight.shape[1])


def _can_use_pertensor_fp8_bmm(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    logical_widths: List[int],
) -> bool:
    n, k = weight.shape
    if (
        not get_platform().is_sm120
        or not flashinfer_per_tensor_fp8_supported()
        or weight.dtype != torch.float8_e4m3fn
        or k % 16 != 0
        or n % 16 != 0
    ):
        return False
    w, a = (
        (s.full_tensor() if isinstance(s, DTensor) else s).reshape(-1)
        for s in (weight_scale, input_scale)
    )
    return bool(
        w.numel() in (1, len(logical_widths))
        and a.numel() > 0
        and (torch.isfinite(w) & (w > 0) & (w == w[0])).all()
        and (torch.isfinite(a) & (a > 0)).all()
    )


@register_custom_op(
    op_name="diffusion_static_quant_fp8",
    mutates_args=[],
    fake_impl=lambda x, input_scale: x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
)
def _diffusion_static_quant_fp8(
    x: torch.Tensor,
    input_scale: torch.Tensor,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
    # Align inside the custom_op boundary so torch.compile handles misaligned slices.
    if x.data_ptr() % 16 != 0:
        x = x.clone()
    return scaled_fp8_quant(x, input_scale)[0]


def _apply_pertensor_fp8_bmm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Unwrap BasevLLMParameter subclasses so custom_op takes its eager fast path.
    unwrap = not torch.compiler.is_compiling() and not torch.is_grad_enabled()
    weight = layer.weight.data if unwrap else layer.weight
    weight_scale = layer.weight_scale.data if unwrap else layer.weight_scale
    input_scale = layer.input_scale.data if unwrap else layer.input_scale
    if weight_scale.ndim:
        weight_scale = weight_scale.reshape(-1)[0]
    output_dtype = (
        getattr(layer, "params_dtype", None)
        or getattr(layer, "orig_dtype", None)
        or torch.bfloat16
    )
    if (
        x.dtype in (torch.bfloat16, torch.float16)
        and x.is_cuda
        and not is_batch_invariant_mode_enabled()
    ):
        output_dtype = x.dtype
        x = _diffusion_static_quant_fp8(x.view(-1, x.shape[-1]), input_scale).view(
            x.shape
        )
    return apply_fp8_linear_bmm_flashinfer(
        input=x,
        weight=weight,
        weight_scale=weight_scale,
        input_scale=input_scale,
        bias=bias,
        pre_quant_output_dtype=output_dtype,
    )


class ModelOptFp8Config(QuantizationConfig):
    """Config for ModelOpt static per-tensor FP8 quantization."""

    def __init__(
        self,
        is_checkpoint_fp8_serialized: bool = True,
        ignore: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.ignore = ignore or []

    # -- QuantizationConfig interface ----------------------------------------

    @classmethod
    def get_name(cls) -> str:
        return "modelopt"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(
        cls,
        config: Dict[str, Any],
        ignore_remap: Optional[Dict[str, str]] = None,
    ) -> ModelOptFp8Config:
        quant_algo = config.get("quant_algo")
        if quant_algo is None:
            raise ValueError(
                "ModelOptFp8Config requires 'quant_algo' in the quantization config."
            )
        if "FP8" not in quant_algo:
            raise ValueError(
                f"ModelOptFp8Config only supports FP8, got quant_algo={quant_algo!r}."
            )
        ignore = config.get("ignore", [])
        if ignore_remap and ignore:
            ignore = [ignore_remap.get(pattern, pattern) for pattern in ignore]
        return cls(is_checkpoint_fp8_serialized=True, ignore=ignore)

    def _is_layer_ignored(self, prefix: str) -> bool:
        """Check whether *prefix* matches any pattern in the ignore list.

        ModelOpt ignore patterns are matched against the full prefix as a glob
        (e.g. ``"norm_out*"`` matches ``"norm_out.linear"``) **and** against the
        first path component (e.g. ``"proj_out"`` matches only the top-level
        ``proj_out``, not ``single_transformer_blocks.0.proj_out``).
        """
        first_component = prefix.split(".")[0]
        for pattern in self.ignore:
            if fnmatch.fnmatch(prefix, pattern):
                return True
            if fnmatch.fnmatch(first_component, pattern):
                return True
        return False

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.multimodal_gen.runtime.layers.linear import LinearBase

        if isinstance(layer, LinearBase):
            if self._is_layer_ignored(prefix):
                return UnquantizedLinearMethod()
            return ModelOptFp8LinearMethod(self)
        return None


class ModelOptFp8LinearMethod(LinearMethodBase):
    """Linear method for ModelOpt static per-tensor FP8 quantization.

    Uses ``torch._scaled_mm`` (or CUTLASS FP8 GEMM when available) for
    the FP8 matrix multiply - the same kernels used by the LLM runtime.
    """

    def __init__(self, quant_config: ModelOptFp8Config):
        self.quant_config = quant_config
        self.cutlass_fp8_supported = cutlass_fp8_supported()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        for scale_name in ("weight_scale", "input_scale"):
            scale = PerTensorScaleParameter(
                data=torch.full(
                    (len(output_partition_sizes),),
                    torch.finfo(torch.float32).min,
                    dtype=torch.float32,
                ),
                weight_loader=weight_loader,
            )
            layer.register_parameter(scale_name, scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        scales = layer.weight_scale.data
        if isinstance(scales, DTensor):
            scales = scales.full_tensor()
        scales = scales.reshape(-1)

        if scales.numel() not in (1, len(layer.logical_widths)):
            raise ValueError(
                f"Expected 1 or {len(layer.logical_widths)} FP8 weight_scale "
                f"entries, got {scales.numel()}."
            )
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            if bool((scales == torch.finfo(torch.float32).min).any()):
                raise ValueError("Missing FP8 weight_scale for one or more shards.")
            raise ValueError("FP8 weight_scale values must be finite and positive.")

        has_shard_scales = scales.numel() == len(layer.logical_widths) > 1
        layer.use_flashinfer_bmm = _can_use_pertensor_fp8_bmm(
            weight, scales, layer.input_scale, layer.logical_widths
        )
        if self.cutlass_fp8_supported:
            # CUTLASS accepts per-channel scales; keep each shard's bytes and scale.
            weight_scale = convert_to_channelwise(
                scales if has_shard_scales else scales[0], layer.logical_widths
            )
        else:
            weight_scale = scales.max()
            if has_shard_scales and bool((scales != weight_scale).any()):
                # Requantize in fp32 so CPU-phase loading needs no CUDA kernels.
                scale_ratio = convert_to_channelwise(
                    scales / weight_scale, layer.logical_widths
                )
                if isinstance(weight, DTensor):
                    scale_ratio = distribute_tensor(
                        scale_ratio, weight.device_mesh, weight.placements
                    )
                weight = weight.to(torch.float32).mul_(scale_ratio).to(weight.dtype)

        if layer.use_flashinfer_bmm and not weight.is_contiguous():
            weight = weight.contiguous()

        # Transpose weight to [in, out] column-major layout for
        # apply_fp8_linear / CUTLASS fp8_scaled_mm. Do not call .contiguous();
        # the kernel requires column-major stride.
        layer.weight = torch.nn.Parameter(weight.t(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
        layer._sm100_uniform_weight_scale = not (
            self.cutlass_fp8_supported and has_shard_scales
        )
        layer.input_scale = torch.nn.Parameter(
            layer.input_scale.max(), requires_grad=False
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x.contiguous()
        if layer.use_flashinfer_bmm and request_allows_lossless():
            return _apply_pertensor_fp8_bmm(layer, x, bias)

        sm100_out = try_sm100_per_tensor_fp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            input_scale=layer.input_scale,
            bias=bias,
            uniform_weight_scale=layer._sm100_uniform_weight_scale,
        )
        if sm100_out is not None:
            return sm100_out
        return apply_fp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            input_scale=layer.input_scale,
            bias=bias,
            cutlass_fp8_supported=self.cutlass_fp8_supported,
            pre_quant_output_dtype=getattr(layer, "params_dtype", None),
        )
