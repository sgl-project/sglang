from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, List, Optional, Union

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.kernels.ops.gemm.fp8_gfx1250 import (
    gfx1250_fp8_scaled_mm,
    gfx1250_fp8_scaled_mm_supported,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    is_fp8_fnuz,
    per_token_group_quant_fp8,
)
from sglang.kernels.ops.quantization.per_token_quant_fp8_gfx1250 import (
    per_token_quant_fp8_gfx1250,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_tensor_model_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.fp8 import (
    _apply_pertensor_fp8_bmm,
    _can_use_pertensor_fp8_bmm,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.models.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.platforms.aiter import (
    USE_AITER,
    USE_AITER_GFX95,
)
from sglang.multimodal_gen.runtime.utils.common import (
    cpu_has_amx_support,
    get_bool_env_var,
    use_intel_amx_backend,
)
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.layers.amx_utils import _amx_process_weight_after_loading
from sglang.srt.layers.quantization.fp8 import Fp8Config as SRTFp8Config
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    can_auto_enable_marlin_fp8,
    cutlass_fp8_supported,
    dispatch_w8a8_block_fp8_linear,
    input_to_float8,
    normalize_e4m3fn_to_e4m3fnuz,
    requant_weight_ue8m0_inplace,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    prepare_fp8_layer_for_marlin,
)
from sglang.srt.layers.quantization.utils import (
    convert_to_channelwise,
    is_layer_skipped,
    requantize_with_max_scale,
)
from sglang.srt.utils.device import is_gfx1250_supported

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
        RowwiseFp8Config,
    )
    from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config

_is_hip = current_platform.is_hip()
_is_cuda = current_platform.is_cuda()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = current_platform.is_cpu()
_is_fp8_fnuz = is_fp8_fnuz()
_use_hip_int4 = get_bool_env_var("SGLANG_INT4_WEIGHT") and _is_hip

if USE_AITER or _use_hip_int4:
    pass


logger = logging.getLogger(__name__)


def online_fp8_takes_prequant(method: Fp8LinearMethod, layer: Module) -> bool:
    """Whether ``layer`` runs dynamic per-token x per-channel FP8 GEMM so a
    prequantized ``(fp8, scale[, output_dtype])`` tuple can be handed into
    ``Fp8LinearMethod.apply`` instead of re-quantizing activations."""
    if (
        not _is_cuda
        and getattr(method, "use_gfx950_ptpc_fp8", False)
        and not method.block_quant
        and not method.per_channel_serialized
        and not method.quant_config.is_checkpoint_fp8_serialized
        and layer.input_scale is None
    ):
        return True
    return (
        _is_cuda
        and method.cutlass_fp8_supported
        and not method.block_quant
        and not method.use_marlin
        and not method.per_channel_serialized
        and not method.use_gfx1250_triton_fp8
        and not method.quant_config.is_checkpoint_fp8_serialized
        and layer.input_scale is None
    )


_GFX950_FLY8W_FN = None
_GFX950_FLY8W_CHECKED = False


def _get_gfx950_fly8w_fn():
    """Lazily load AITer FlyDSL 8-wave preshuffled FP8 GEMM on AMD gfx950."""
    global _GFX950_FLY8W_FN, _GFX950_FLY8W_CHECKED
    if not _GFX950_FLY8W_CHECKED:
        _GFX950_FLY8W_CHECKED = True
        if (
            not _is_cuda
            and USE_AITER_GFX95
            and os.getenv("SGLANG_ROCM_FLYDSL_FP8_GEMM", "1") != "0"
        ):
            try:
                from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave import (
                    flydsl_8wave_gemm_a8,
                )

                _GFX950_FLY8W_FN = flydsl_8wave_gemm_a8
            except Exception:
                _GFX950_FLY8W_FN = None
    return _GFX950_FLY8W_FN


def _gfx950_fly8w_eligible(M: int, N: int, K: int, out_dtype: torch.dtype) -> bool:
    return (
        out_dtype == torch.bfloat16
        and M >= 128
        and K >= 256
        and K % 128 == 0
        and N % 256 == 0
        and M * N * 2 < (1 << 31)
    )


def _gfx950_fly8w_gemm(
    qx_2d: torch.Tensor,
    sx_2d: torch.Tensor,
    qw_shuf: torch.Tensor,
    sw_1d: torch.Tensor,
    out_dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if _is_cuda:
        return None
    fn = _get_gfx950_fly8w_fn()
    if fn is None or qx_2d.device.type != "cuda":
        return None
    M, K = qx_2d.shape
    N = qw_shuf.shape[0]
    if not _gfx950_fly8w_eligible(M, N, K, out_dtype):
        return None
    if out is None:
        out = torch.empty((M, N), dtype=out_dtype, device=qx_2d.device)
    wpe = 2 if (N >= 13824 or (M >= 16384 and K <= 5120)) else 1
    return fn(
        qx_2d, qw_shuf, sx_2d, sw_1d, out, 256, 256, waves_per_eu=wpe, xcd_swizzle=8
    )


def _get_gfx950_fly8w_cache(
    layer: Module,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    cache = getattr(layer, "_gfx950_fly8w_cache", False)
    if cache is not False:
        return cache
    fn = _get_gfx950_fly8w_fn()
    w = getattr(layer, "weight", None)
    ws = getattr(layer, "weight_scale", None)
    if (
        _is_cuda
        or fn is None
        or w is None
        or ws is None
        or w.dtype != torch.float8_e4m3fn
        or w.device.type != "cuda"
        or w.ndim != 2
    ):
        layer._gfx950_fly8w_cache = None
        return None
    K, N = w.shape
    if K < 256 or K % 128 != 0 or N % 256 != 0:
        layer._gfx950_fly8w_cache = None
        return None
    try:
        from aiter.ops.shuffle import shuffle_weight

        qw_nk = w.data.t().contiguous()
        qw_shuf = shuffle_weight(qw_nk, layout=(16, 16))
        sw_1d = ws.data.reshape(-1).contiguous()
        layer._gfx950_fly8w_cache = (qw_shuf, sw_1d)
    except Exception:
        layer._gfx950_fly8w_cache = None
    return layer._gfx950_fly8w_cache


def _apply_gfx950_ptpc_fp8_prequant(
    *,
    qinput: torch.Tensor,
    x_scale: torch.Tensor,
    out_dtype: torch.dtype,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    fly8w_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Rowwise per-token x per-channel FP8 GEMM on AMD gfx950 via FlyDSL 8-wave or torch._scaled_mm.

    ``weight`` is column-major ``[K, N]`` float8_e4m3fn (view of contiguous ``[N, K]``),
    ``weight_scale`` is contiguous ``[1, N]`` float32, ``x_scale`` is ``[M, 1]`` float32.
    """
    orig_lead = qinput.shape[:-1]
    K, N = weight.shape
    q2d = qinput.reshape(-1, K)
    if not q2d.is_contiguous():
        q2d = q2d.contiguous()
    s2d = x_scale.reshape(-1, 1)
    if not s2d.is_contiguous():
        s2d = s2d.contiguous()
    M = q2d.shape[0]
    if M == 0:
        return qinput.new_empty((*orig_lead, N), dtype=out_dtype)
    if q2d.device.type != "cuda" or K % 16 != 0 or N % 16 != 0:
        # CPU or rare unaligned shape fallback via dequantized linear
        x_deq = (q2d.float() * s2d).to(out_dtype)
        w_deq = (weight.t().float() * weight_scale.t()).to(out_dtype)
        b_in = (
            bias.to(out_dtype)
            if (bias is not None and bias.dtype != out_dtype)
            else bias
        )
        return F.linear(x_deq, w_deq, b_in).view(*orig_lead, N)
    if bias is None and fly8w_cache is not None:
        fly_out = _gfx950_fly8w_gemm(
            q2d, s2d, fly8w_cache[0], fly8w_cache[1], out_dtype
        )
        if fly_out is not None:
            return fly_out.view(*orig_lead, N)
    b_in = None
    if bias is not None:
        b_in = bias.to(out_dtype) if bias.dtype != out_dtype else bias
    out = torch._scaled_mm(
        q2d,
        weight,
        scale_a=s2d,
        scale_b=weight_scale,
        bias=b_in,
        out_dtype=out_dtype,
    )
    return out.view(*orig_lead, N)


def _apply_gfx950_ptpc_fp8(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    fly8w_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Dynamic per-token FP8 quant (aiter.per_token_quant_hip) + FlyDSL 8-wave / _scaled_mm."""
    import aiter

    orig_lead = x.shape[:-1]
    out_dtype = x.dtype
    K, N = weight.shape
    x_2d = x.reshape(-1, K)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    if M == 0:
        return x.new_empty((*orig_lead, N), dtype=out_dtype)
    if x_2d.device.type != "cuda" or K % 16 != 0 or N % 16 != 0:
        w_deq = (weight.t().float() * weight_scale.t()).to(out_dtype)
        b_in = (
            bias.to(out_dtype)
            if (bias is not None and bias.dtype != out_dtype)
            else bias
        )
        return F.linear(x_2d, w_deq, b_in).view(*orig_lead, N)
    qx, x_scale = aiter.per_token_quant_hip(x_2d, quant_dtype=torch.float8_e4m3fn)
    if bias is None and fly8w_cache is not None:
        fly_out = _gfx950_fly8w_gemm(
            qx, x_scale, fly8w_cache[0], fly8w_cache[1], out_dtype
        )
        if fly_out is not None:
            return fly_out.view(*orig_lead, N)
    b_in = None
    if bias is not None:
        b_in = bias.to(out_dtype) if bias.dtype != out_dtype else bias
    out = torch._scaled_mm(
        qx,
        weight,
        scale_a=x_scale,
        scale_b=weight_scale,
        bias=b_in,
        out_dtype=out_dtype,
    )
    return out.view(*orig_lead, N)


def _apply_gfx1250_triton_fp8(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Per-token FP8 linear through the gfx1250 Triton tile.

    ``weight`` is ``[K, N]`` float8_e4m3fn and ``weight_scale`` holds one scale
    per output channel. Returns ``None`` when the tile does not cover the shape,
    leaving the caller on its existing path.
    """
    x_2d = x.view(-1, x.shape[-1])
    K, N = weight.shape
    if not gfx1250_fp8_scaled_mm_supported(M=x_2d.shape[0], N=N, K=K):
        return None
    qx, x_scale = per_token_quant_fp8_gfx1250(x_2d)
    output = gfx1250_fp8_scaled_mm(
        qx, weight, x_scale, weight_scale, out_dtype=x.dtype, bias=bias
    )
    return output.view(*x.shape[:-1], weight.shape[1])


def validate_fp8_block_device(device):
    """Serialized e4m3fn block GEMM requires NVIDIA SM89+ tensor cores."""
    device = torch.device(device)
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device) < (8, 9)
    ):
        raise RuntimeError("Block FP8 requires an NVIDIA CUDA GPU with SM89 or newer")


def _quantize_block_fp8_activation(x, block_size=(128, 128), scale_min=1e-4):
    """Share an activation scale over token/channel blocks, padding final tokens."""
    m, k = x.shape
    block_m, block_k = block_size
    if k % block_k:
        raise ValueError("FP8 activation channels must align to the block size")
    if (
        _is_cuda
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and (block_m, block_k) == (128, 128)
        and x.numel() > 0
        and torch.cuda.get_device_capability(x.device) >= (9, 0)
    ):
        from sglang.kernels.ops.diffusion import quantize_block_fp8_activation

        return quantize_block_fp8_activation(x, scale_min)
    blocks = (
        F.pad(x, (0, 0, 0, (-m) % block_m))
        .float()
        .reshape(-1, block_m, k // block_k, block_k)
    )
    scales = blocks.abs().amax(dim=(1, 3)).clamp_min(scale_min) / 448.0
    quantized = (blocks / scales[:, None, :, None]).to(torch.float8_e4m3fn)
    return (
        quantized.reshape(-1, k)[:m].contiguous(),
        scales.repeat_interleave(block_m, dim=0)[:m].contiguous(),
    )


class Fp8Config(SRTFp8Config, QuantizationConfig):
    """Config class for FP8.

    No-arg ``Fp8Config()`` selects online (post-load) weight quantization:
    ``is_checkpoint_fp8_serialized=False`` with ``activation_scheme="dynamic"``.
    ``activation_block_size`` opts serialized block weights into shared scales
    over multiple tokens/channels, using the Triton block GEMM without repacking.
    """

    @property
    def quantize_weights_on_load(self) -> bool:
        return not self.is_checkpoint_fp8_serialized

    def __init__(
        self,
        *args,
        activation_block_size: tuple[int, int] | None = None,
        activation_scale_min: float = 1e-4,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if activation_block_size is not None:
            if (
                len(activation_block_size) != 2
                or any(size <= 0 for size in activation_block_size)
                or self.weight_block_size is None
                or activation_block_size[1] != self.weight_block_size[1]
                or activation_scale_min <= 0
            ):
                raise ValueError(
                    "FP8 activation blocks must match the weight channel blocks"
                )
        self.activation_block_size = activation_block_size
        self.activation_scale_min = activation_scale_min

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix,
                self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            if self.activation_block_size is not None:
                return BlockActivationFp8LinearMethod(self)
            return Fp8LinearMethod(self)
        return None


class Fp8LinearMethod(LinearMethodBase):
    """Linear method for FP8.
    Supports loading FP8 checkpoints with per-tensor, per-output-channel, or
    block-wise weight scales and dynamic/static activation scales.

    Also supports loading quantized FP16/BF16 model checkpoints with dynamic
    activation scaling. The weight scaling factor will be initialized after
    the model weights are loaded.

    Limitation:
    Only supports the float8_e4m3fn data type due to the limitation of
       torch._scaled_mm (https://github.com/pytorch/pytorch/blob/2e48b39603411a41c5025efbe52f89560b827825/aten/src/ATen/native/cuda/Blas.cpp#L854-L856)

    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config: Union[Fp8Config, RowwiseFp8Config, W4AFp8Config]):
        self.quant_config = quant_config
        self.cutlass_fp8_supported = cutlass_fp8_supported()
        self.per_channel_serialized = (
            getattr(quant_config, "weight_qscheme", None) == "per_channel"
            and quant_config.is_checkpoint_fp8_serialized
        )

        # For GPUs that lack FP8 hardware support, we can leverage the Marlin
        # kernel for fast weight-only FP8 quantization
        self.use_marlin = False
        if _is_cuda:
            force_marlin = get_bool_env_var("SGLANG_FORCE_FP8_MARLIN")
            auto_enable = can_auto_enable_marlin_fp8()
            self.use_marlin = force_marlin or auto_enable
        if self.per_channel_serialized:
            self.use_marlin = False

        self.block_quant = self.quant_config.weight_block_size is not None

        # gfx1250 has no tuned hipBLASLt FP8 kernel, so the library GEMM this
        # method would otherwise dispatch to is slower than the BF16 path it
        # replaces; route to the Triton tile instead.
        self.use_gfx1250_triton_fp8 = (
            not self.block_quant
            and not self.quant_config.is_checkpoint_fp8_serialized
            and is_gfx1250_supported()
        )
        # On AMD CDNA 4 (gfx950 / MI350X / MI355X), online FP8 runs static
        # per-output-channel weights + dynamic per-token activations via
        # aiter.per_token_quant_hip + rowwise torch._scaled_mm (1.5-1.85x faster
        # than BF16 and preserving per-channel accuracy for DiT checkpoints).
        self.use_gfx950_ptpc_fp8 = (
            USE_AITER_GFX95
            and not self.block_quant
            and not self.quant_config.is_checkpoint_fp8_serialized
        )

        self.w8a8_block_fp8_linear = dispatch_w8a8_block_fp8_linear()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        if self.block_quant:
            tp_size = get_tensor_model_parallel_world_size()
            block_n, block_k = (
                self.quant_config.weight_block_size[0],
                self.quant_config.weight_block_size[1],
            )
            # Required by row parallel
            if tp_size > 1 and input_size // input_size_per_partition == tp_size:
                if input_size_per_partition % block_k != 0:
                    raise ValueError(
                        f"Weight input_size_per_partition = "
                        f"{input_size_per_partition} is not divisible by "
                        f"weight quantization block_k = {block_k}."
                    )
            # Required by column parallel or enabling merged weights
            if (
                tp_size > 1 and output_size // output_size_per_partition == tp_size
            ) or len(output_partition_sizes) > 1:
                for output_partition_size in output_partition_sizes:
                    if output_partition_size % block_n != 0:
                        raise ValueError(
                            f"Weight output_partition_size = "
                            f"{output_partition_size} is not divisible by "
                            f"weight quantization block_n = {block_n}."
                        )

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        # WEIGHT
        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_fp8_serialized
            else params_dtype
        )

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=weight_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # If checkpoint is serialized fp8, load them.
        # Otherwise, wait until process_weights_after_loading.
        if self.quant_config.is_checkpoint_fp8_serialized:
            # WEIGHT SCALE
            if self.block_quant:
                if hasattr(self.quant_config, "activation_scheme"):
                    assert self.quant_config.activation_scheme == "dynamic"
                elif hasattr(self.quant_config, "linear_activation_scheme"):
                    assert self.quant_config.linear_activation_scheme == "dynamic"
                scale = BlockQuantScaleParameter(
                    data=torch.empty(
                        (output_size_per_partition + block_n - 1) // block_n,
                        (input_size_per_partition + block_k - 1) // block_k,
                        dtype=torch.float32,
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                )
                scale.format_ue8m0 = False
                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale_inv", scale)
            elif self.per_channel_serialized:
                scale = ChannelQuantScaleParameter(
                    data=torch.empty(output_size_per_partition, dtype=torch.float32),
                    output_dim=0,
                    weight_loader=weight_loader,
                )
                set_weight_attrs(scale, {"missing_param_init": "error"})
                layer.register_parameter("weight_scale", scale)
            else:
                scale = PerTensorScaleParameter(
                    data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                    weight_loader=weight_loader,
                )
                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale", scale)

            # INPUT ACTIVATION SCALE
            # has_input_scale is RowwiseFp8Config-only, not on QuantizationConfig.
            has_input_scale = hasattr(
                self.quant_config, "has_input_scale"
            ) and self.quant_config.has_input_scale(layer.prefix)
            if self.per_channel_serialized and has_input_scale:
                scale = BasevLLMParameter(
                    data=torch.empty(1, dtype=torch.float32),
                    weight_loader=weight_loader,
                )
                set_weight_attrs(scale, {"missing_param_init": "error"})
                layer.register_parameter("input_scale", scale)
            elif (
                hasattr(self.quant_config, "activation_scheme")
                and self.quant_config.activation_scheme == "static"
            ) or (
                hasattr(self.quant_config, "linear_activation_scheme")
                and self.quant_config.linear_activation_scheme == "static"
            ):
                scale = PerTensorScaleParameter(
                    data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                    weight_loader=weight_loader,
                )

                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("input_scale", scale)
            else:
                layer.register_parameter("input_scale", None)

    def process_weights_after_loading(self, layer: Module) -> None:
        layer.use_flashinfer_bmm = False
        if self.per_channel_serialized:
            # Rowwise FP8 checkpoints store weights in the conventional
            # (out_features, in_features) layout, while apply_fp8_linear expects
            # its column-major transposed view.
            layer.weight.data = layer.weight.data.t()
            return

        if self.block_quant:
            # If ROCm, normalize the weights and scales to e4m3fnuz
            if _is_fp8_fnuz:
                # activation_scheme: dynamic
                weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                    weight=layer.weight,
                    weight_scale=layer.weight_scale_inv,
                    input_scale=None,
                )
                layer.input_scale = None
            elif _is_cpu:
                assert _is_cpu_amx_available, (
                    "Fp8LinearMethod on CPU requires that CPU has AMX support"
                )
                _amx_process_weight_after_loading(layer, ["weight"])
                layer.weight_scale_inv = torch.nn.Parameter(
                    layer.weight_scale_inv.data, requires_grad=False
                )
                return
            else:
                # For fp8 linear weights run with deepgemm, the weights and scales need be requantized to ue8m0
                from sglang.srt.layers.quantization.fp8_utils import (
                    deepgemm_w8a8_block_fp8_linear_with_fallback,
                )
                from sglang.srt.model_loader.utils import (
                    should_deepgemm_weight_requant_ue8m0,
                )

                if (
                    should_deepgemm_weight_requant_ue8m0(
                        weight_block_size=getattr(
                            self.quant_config, "weight_block_size", None
                        ),
                    )
                    and (
                        self.w8a8_block_fp8_linear
                        is deepgemm_w8a8_block_fp8_linear_with_fallback
                    )
                    and (not layer.weight_scale_inv.format_ue8m0)
                ):
                    requant_weight_ue8m0_inplace(
                        layer.weight,
                        layer.weight_scale_inv,
                        self.quant_config.weight_block_size,
                    )
                    layer.weight_scale_inv.format_ue8m0 = True
                weight, weight_scale = layer.weight.data, layer.weight_scale_inv.data

            layer.weight.data = weight.data
            layer.weight_scale_inv.data = weight_scale.data
        else:
            layer.weight = Parameter(layer.weight.data, requires_grad=False)

            # If checkpoint not serialized fp8, quantize the weights.
            if not self.quant_config.is_checkpoint_fp8_serialized:
                if self.use_gfx950_ptpc_fp8:
                    w_contig = layer.weight.data.contiguous()
                    if w_contig.device.type == "cuda":
                        import aiter

                        qweight, weight_scale = aiter.per_token_quant_hip(
                            w_contig,
                            quant_dtype=torch.float8_e4m3fn,
                        )
                    else:
                        w_fp32 = w_contig.float()
                        amax = w_fp32.abs().amax(dim=-1, keepdim=True)
                        weight_scale = (amax / 448.0).clamp(min=1e-12)
                        qweight = (
                            (w_fp32 / weight_scale)
                            .clamp(-448.0, 448.0)
                            .to(torch.float8_e4m3fn)
                        )
                    weight_scale = weight_scale.t().contiguous()
                elif self.use_gfx1250_triton_fp8:
                    # The gfx1250 tile dequantizes with one scale per output
                    # channel; a per-tensor scale would lose the per-channel
                    # range that keeps a BF16 checkpoint usable at FP8.
                    qweight, weight_scale = per_token_group_quant_fp8(
                        layer.weight, layer.weight.shape[-1]
                    )
                    weight_scale = weight_scale.t().contiguous()
                elif self.cutlass_fp8_supported or self.use_marlin:
                    # apply per-channel quantization default as
                    # cutlass sgl-kernel and marlin only support per-channel scale
                    qweight, weight_scale = per_token_group_quant_fp8(
                        layer.weight, layer.weight.shape[-1]
                    )
                    weight_scale = weight_scale.t().contiguous()
                else:
                    # per-tensor quantization
                    qweight, weight_scale = input_to_float8(layer.weight)

                # Update the layer with the new values. The gfx1250 tile wants
                # [K, N] contiguous along N rather than the usual transposed
                # view of a [N, K] weight; at these shapes that is worth
                # 1.05-1.33x, paid once here as a transpose at load.
                qweight_kn = qweight.t()
                if self.use_gfx1250_triton_fp8:
                    qweight_kn = qweight_kn.contiguous()
                layer.weight = Parameter(qweight_kn, requires_grad=False)
                layer.weight_scale = Parameter(weight_scale, requires_grad=False)
                layer.input_scale = None

            # If checkpoint is fp8, handle that there are N scales for N
            # shards in a fused module
            else:
                layer.weight_scale = Parameter(
                    layer.weight_scale.data, requires_grad=False
                )
                is_static_activation = layer.input_scale is not None
                if is_static_activation:
                    layer.input_scale = Parameter(
                        layer.input_scale.data, requires_grad=False
                    )

                weight = layer.weight
                if is_static_activation and not self.use_marlin and not _is_fp8_fnuz:
                    layer.use_flashinfer_bmm = _can_use_pertensor_fp8_bmm(
                        weight,
                        layer.weight_scale,
                        layer.input_scale,
                        layer.logical_widths,
                    )

                # cutlass sgl-kernel and marlin only support per-channel scale
                if self.cutlass_fp8_supported or self.use_marlin:
                    weight_scale = convert_to_channelwise(
                        layer.weight_scale, layer.logical_widths
                    )
                else:
                    # Dequant -> Quant with max scale so we can run per tensor.
                    weight_scale = layer.weight_scale
                    # If ROCm, normalize the weights and scales to e4m3fnuz
                    if _is_fp8_fnuz:
                        weight, weight_scale, input_scale = (
                            normalize_e4m3fn_to_e4m3fnuz(
                                weight=weight,
                                weight_scale=weight_scale,
                                input_scale=layer.input_scale,
                            )
                        )
                        if input_scale is not None:
                            layer.input_scale = Parameter(
                                input_scale, requires_grad=False
                            )

                    weight_scale, weight = requantize_with_max_scale(
                        weight=weight,
                        weight_scale=weight_scale,
                        logical_widths=layer.logical_widths,
                    )

                if layer.use_flashinfer_bmm and not weight.is_contiguous():
                    weight = weight.contiguous()
                # Update layer with new values.
                layer.weight = Parameter(weight.t(), requires_grad=False)
                layer.weight_scale = Parameter(weight_scale, requires_grad=False)
                if is_static_activation:
                    layer.input_scale = Parameter(
                        layer.input_scale.max(), requires_grad=False
                    )

        if self.use_marlin:
            if self.block_quant:
                layer.weight_block_size = self.quant_config.weight_block_size
            prepare_fp8_layer_for_marlin(layer, not self.block_quant)
            # Activations not quantized for marlin.
            del layer.input_scale

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | tuple,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, tuple) and not self.block_quant:
            # (fp8, per-row scale[, output_dtype]) from a producer that fused or
            # shared sglang_per_token_quant_fp8 (online_fp8_takes_prequant).
            if len(x) == 3:
                qinput, x_scale, pre_quant_output_dtype = x
            elif len(x) == 2:
                qinput, x_scale = x
                pre_quant_output_dtype = (
                    bias.dtype
                    if bias is not None
                    and bias.dtype in (torch.bfloat16, torch.float16)
                    else torch.bfloat16
                )
            else:
                raise ValueError(
                    f"Expected prequantized FP8 tuple of length 2 or 3, got {len(x)}"
                )
            if not qinput.is_contiguous():
                qinput = qinput.contiguous()
            if not _is_cuda and self.use_gfx950_ptpc_fp8:
                return _apply_gfx950_ptpc_fp8_prequant(
                    qinput=qinput,
                    x_scale=x_scale,
                    out_dtype=pre_quant_output_dtype,
                    weight=layer.weight,
                    weight_scale=layer.weight_scale,
                    bias=bias,
                    fly8w_cache=_get_gfx950_fly8w_cache(layer) if bias is None else None,
                )
            return apply_fp8_linear(
                input=qinput,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                input_scale=x_scale,
                bias=bias,
                cutlass_fp8_supported=self.cutlass_fp8_supported,
                use_per_token_if_dynamic=self.per_channel_serialized,
                pre_quant_output_dtype=pre_quant_output_dtype,
            )

        # The activation quantization kernels assert on row-major input, and
        # diffusion backbones routinely pass a permuted view. Normalising at the
        # producer instead would also move the unquantized path's output, by
        # changing which GEMM kernel it picks. No-op when already contiguous.
        if not isinstance(x, tuple) and not x.is_contiguous():
            x = x.contiguous()

        if not _is_cuda and self.use_gfx950_ptpc_fp8:
            return _apply_gfx950_ptpc_fp8(
                x=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                bias=bias,
                fly8w_cache=_get_gfx950_fly8w_cache(layer) if bias is None else None,
            )

        if self.use_gfx1250_triton_fp8:
            output = _apply_gfx1250_triton_fp8(
                x=x, weight=layer.weight, weight_scale=layer.weight_scale, bias=bias
            )
            if output is not None:
                return output

        if self.per_channel_serialized:
            input_scale = layer.input_scale
            if input_scale is not None:
                input_scale = input_scale.float().clamp(min=1e-8)
            return apply_fp8_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                input_scale=input_scale,
                bias=bias,
                cutlass_fp8_supported=self.cutlass_fp8_supported,
                use_per_token_if_dynamic=True,
            )

        if self.use_marlin:
            return apply_fp8_marlin_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=bias,
            )

        if self.block_quant:
            if use_intel_amx_backend(layer):
                return torch.ops.sgl_kernel.fp8_scaled_mm_cpu(
                    x,
                    layer.weight,
                    layer.weight_scale_inv,
                    self.quant_config.weight_block_size,
                    bias,
                    x.dtype,
                    True,  # is_vnni
                )

            if isinstance(x, tuple):
                return self.w8a8_block_fp8_linear(
                    input=x[0],
                    weight=layer.weight,
                    block_size=self.quant_config.weight_block_size,
                    weight_scale=layer.weight_scale_inv,
                    input_scale=x[1],
                    bias=bias,
                )

            return self.w8a8_block_fp8_linear(
                input=x,
                weight=layer.weight,
                block_size=self.quant_config.weight_block_size,
                weight_scale=layer.weight_scale_inv,
                input_scale=None,
                bias=bias,
            )

        if layer.use_flashinfer_bmm and request_allows_lossless():
            return _apply_pertensor_fp8_bmm(layer, x, bias)

        return apply_fp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            input_scale=layer.input_scale,
            bias=bias,
            cutlass_fp8_supported=self.cutlass_fp8_supported,
            use_per_token_if_dynamic=False,
            pre_quant_output_dtype=layer.orig_dtype,
        )


class BlockActivationFp8LinearMethod(Fp8LinearMethod):
    """Serialized block weights with activation scales shared across tokens."""

    def __init__(self, quant_config: Fp8Config):
        self.quant_config = quant_config
        self.activation_block_size = quant_config.activation_block_size
        self.block_quant = True
        self.per_channel_serialized = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        block_n, block_k = self.quant_config.weight_block_size
        if input_size_per_partition % block_k or sum(output_partition_sizes) % block_n:
            raise ValueError(
                "Serialized FP8 dimensions must align to the weight block size"
            )
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        scales = layer.weight_scale_inv
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError("FP8 scales must be finite and positive")

    def prepare_input(self, layer, x):
        if layer.training or torch.is_grad_enabled():
            raise RuntimeError("Block FP8 requires eval and no_grad inference")
        if x.shape[-1] != layer.input_size_per_partition:
            raise ValueError("Block FP8 input dimension does not match the weight")
        validate_fp8_block_device(x.device)
        if x.dtype != layer.orig_dtype:
            if (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != layer.orig_dtype
            ):
                raise TypeError(
                    f"Block FP8 requires {layer.orig_dtype} input or matching CUDA autocast"
                )
            x = x.to(layer.orig_dtype)
        if x.numel() == 0:
            return None
        return _quantize_block_fp8_activation(
            x.reshape(-1, layer.input_size_per_partition),
            self.activation_block_size,
            self.quant_config.activation_scale_min,
        )

    def apply(self, layer, x, bias=None):
        return self.apply_prepared(layer, x, self.prepare_input(layer, x), bias)

    def apply_prepared(self, layer, x, prepared, bias=None):
        from sglang.kernels import KernelBackend, get_kernel

        if prepared is None:
            return x.new_empty(
                (*x.shape[:-1], layer.output_size_per_partition), dtype=layer.orig_dtype
            )
        quantized, scales = prepared
        output = get_kernel("gemm.w8a8_block_fp8_matmul_triton", KernelBackend.TRITON)(
            quantized,
            layer.weight,
            scales,
            layer.weight_scale_inv,
            self.quant_config.weight_block_size,
            output_dtype=layer.orig_dtype,
        )
        if bias is not None:
            output = output + bias
        return output.reshape(*x.shape[:-1], layer.output_size_per_partition)
