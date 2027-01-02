"""ModelSlim MXFP4 scheme for pre-quantized weight inference on NPU.

Loads weights pre-quantized by msmodelslim and runs MXFP4 dual-level
matmul at inference via npu_dual_level_quant_matmul.

Checkpoint tensor formats (verified from msmodelslim export):
  weight:           [out, in]           float8_e4m3fn  (FP4 data in fp8 container)
  weight_scale:     [out, in/32]        uint8          (L1 block scales, e8m0+127)
  weight_dual_scale:[out, in/512, 1]    float32        (L0 coarse scales)
  mul_scale:        [in]                float32        (smooth quant activation scale)
"""

from typing import List, Optional

import torch

from sglang.multimodal_gen.runtime.models.parameter import (
    GroupQuantScaleParameter,
    ModelWeightParameter,
    RowvLLMParameter,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimLinearScheme

_is_npu = current_platform.is_npu()

if _is_npu:
    import torch_npu
    from sgl_kernel_npu.operators import data_move as npu_data_move_ops
    from sgl_kernel_npu.operators import matmul as npu_matmul_ops
    from sgl_kernel_npu.operators import quant as npu_quant_ops


class _MulScaleParameter(RowvLLMParameter):
    """Smooth-quant activation scale, indexed by the layer's input dim.

    Row-parallel layers shard the input dim, so each rank takes its slice
    (inherited ``load_row_parallel_weight``, input_dim=0). Column-parallel,
    merged and QKV layers keep the full input dim on every rank, so the whole
    vector is copied.
    """

    def _load_replicated(self, loaded_weight: torch.Tensor, **kwargs) -> None:
        assert self.data.shape == loaded_weight.shape
        self.data.copy_(loaded_weight)

    load_column_parallel_weight = _load_replicated
    load_merged_column_weight = _load_replicated
    load_qkv_weight = _load_replicated


MXFP4_BLOCK_SIZE = 32
# One coarse L0 scale covers 16 fine L1 scales of 32 elements each.
MXFP4_DUAL_LEVEL_RATIO = 16
MXFP4_PACK_FACTOR = 2


class ModelSlimMXFP4Scheme(ModelSlimLinearScheme):
    def __init__(
        self,
        quant_config: dict,
        prefix: str,
        quant_type: str,
    ):
        self.quant_config = quant_config
        self.prefix = prefix
        self.quant_type = quant_type

        self.is_dual_scale = quant_type == "W4A4_MXFP4_DUALSCALE"
        self.dual_scale_key = prefix + ".weight_dual_scale"
        self.mul_scale_key = prefix + ".mul_scale"
        self.legacy_mul_scale_key = prefix + ".div.mul_scale"
        self.has_mul_scale = (
            self.legacy_mul_scale_key in quant_config
            or self.mul_scale_key in quant_config
        )
        self.single_level_kernel = None
        if not self.is_dual_scale:
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                NPUSingleLevelMXFP4OfflineLinearMethod,
            )

            self.single_level_kernel = NPUSingleLevelMXFP4OfflineLinearMethod()
        elif self.dual_scale_key not in self.quant_config:
            raise ValueError(
                f"Dual-level MXFP4 checkpoint is missing '{self.dual_scale_key}'."
            )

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
        weight_loader = extra_weight_attrs.get("weight_loader")
        output_size_per_partition = sum(output_partition_sizes)

        # Dual-scale exports store one FP4 value per FP8 element until post-load
        # packing. Single-scale exports already store two FP4 values per byte.
        weight_width = input_size_per_partition
        weight_dtype = torch.float8_e4m3fn
        if not self.is_dual_scale:
            weight_width //= MXFP4_PACK_FACTOR
            weight_dtype = torch.uint8
        weight = ModelWeightParameter(
            data=torch.empty(
                (output_size_per_partition, weight_width), dtype=weight_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        # L1 block scale: uint8 [out, in/32], e8m0 scale with +127 offset.
        scale_dim = input_size_per_partition // MXFP4_BLOCK_SIZE
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                (output_size_per_partition, scale_dim),
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)
        if self.is_dual_scale:
            # L0 (coarse) scale for dual-level quantization matmul.
            # Each L0 block covers MXFP4_DUAL_LEVEL_RATIO L1 blocks = 16 * 32 = 512 elements.
            dual_scale_dim = scale_dim // MXFP4_DUAL_LEVEL_RATIO  # in/32 / 16 = in/512
            weight_dual_scale = GroupQuantScaleParameter(
                data=torch.empty(
                    (output_size_per_partition, dual_scale_dim, 1),
                    dtype=torch.float32,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
            weight_dual_scale.missing_param_init = "error"
            layer.register_parameter("weight_dual_scale", weight_dual_scale)

        if self.has_mul_scale:
            # Smooth quant activation scale (mul_scale) from NonFusionSmoothQuantWrapper.
            # msmodelslim exports this as `<prefix>.div.mul_scale` with shape [in].
            # After repack, it becomes `<prefix>.mul_scale`.
            # This is CRITICAL: the offline-quantized weights were calibrated with
            # x * mul_scale applied to the activation. Omitting it causes mosaic output.
            mul_scale = _MulScaleParameter(
                data=torch.empty(
                    (input_size_per_partition,),
                    dtype=torch.float32,
                ),
                input_dim=0,
                weight_loader=weight_loader,
            )
            mul_scale.missing_param_init = "error"
            layer.register_parameter("mul_scale", mul_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        if not self.is_dual_scale:
            self.single_level_kernel.process_weights_after_loading(layer)
            if self.has_mul_scale:
                mul_scale = layer.mul_scale.data
                if not mul_scale.is_npu:
                    mul_scale = mul_scale.to(f"npu:{torch.npu.current_device()}")
                layer.mul_scale = torch.nn.Parameter(mul_scale, requires_grad=False)
                layer.use_mul_scale = not torch.all(mul_scale == 1.0).item()
            else:
                layer.use_mul_scale = False
            return

        # Cast weight from fp8 container to FP4 packed format
        weight = layer.weight.data
        if not weight.is_npu:
            weight = weight.to(f"npu:{torch.npu.current_device()}")
        weight = npu_data_move_ops.dtype_cast(weight, torch_npu.float4_e2m1fn_x2)
        # npu_dual_level_quant_matmul requires x2 in FRACTAL_NZ format (format 29).
        weight = npu_data_move_ops.format_cast(
            weight.view(torch.int8), 29, customize_dtype=torch.int8
        )
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)

        # Reshape weight_scale: [out, in/32] -> [out, in/64, 2]
        # The dual-level matmul API expects L1 scales in this 3D format
        weight_scale = layer.weight_scale.data
        if not weight_scale.is_npu:
            weight_scale = weight_scale.to(f"npu:{torch.npu.current_device()}")
        weight_scale = weight_scale.reshape(weight_scale.shape[0], -1, 2)
        layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)

        if self.is_dual_scale:
            # Transform weight_dual_scale: [out, in/512, 1] -> [in/512, out]
            weight_dual_scale = layer.weight_dual_scale.data
            if not weight_dual_scale.is_npu:
                weight_dual_scale = weight_dual_scale.to(
                    f"npu:{torch.npu.current_device()}"
                )
            weight_dual_scale = (
                weight_dual_scale.squeeze(-1).transpose(0, 1).contiguous()
            )
            layer.weight_dual_scale = torch.nn.Parameter(
                weight_dual_scale, requires_grad=False
            )

        if self.has_mul_scale:
            # Move mul_scale to NPU if present and not already there
            mul_scale = layer.mul_scale.data
            if not mul_scale.is_npu:
                mul_scale = mul_scale.to(f"npu:{torch.npu.current_device()}")
            layer.mul_scale = torch.nn.Parameter(mul_scale, requires_grad=False)
            layer.use_mul_scale = not torch.all(mul_scale == 1.0).item()
        else:
            layer.use_mul_scale = False

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.is_dual_scale:
            if getattr(layer, "use_mul_scale", False):
                x = x * layer.mul_scale.to(x.dtype)
            return self.single_level_kernel.apply(layer, x, bias)

        original_dtype = x.dtype
        if original_dtype not in (torch.float16, torch.bfloat16):
            x = x.to(torch.bfloat16)
            original_dtype = torch.bfloat16

        # Flatten to 2D for npu_dynamic_dual_level_mx_quant
        input_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])

        # Apply smooth quant scale before activation quantization.
        # The offline-quantized weights were calibrated under x * mul_scale,
        # so we MUST apply it here for scale alignment.
        if getattr(layer, "use_mul_scale", False):
            x_2d = x_2d * layer.mul_scale.to(x_2d.dtype)

        # Dual-level MXFP4 activation quantization
        x1, l0_scale, l1_scale = npu_quant_ops.dynamic_dual_level_mx_quant(
            x_2d, smooth_scale=None
        )

        # Dual-level MXFP4 matmul
        output = npu_matmul_ops.dual_level_quant_matmul(
            x1,
            layer.weight,
            l0_scale,
            layer.weight_dual_scale,
            l1_scale,
            layer.weight_scale,
            bias=bias.to(torch.float32) if bias is not None else None,
            output_dtype=original_dtype,
        )

        # Restore original shape
        output_shape = list(input_shape[:-1]) + [output.shape[-1]]
        return output.reshape(output_shape)
