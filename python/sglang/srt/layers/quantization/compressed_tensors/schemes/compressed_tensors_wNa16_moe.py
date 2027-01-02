from __future__ import annotations

import enum
import logging
from enum import Enum
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from compressed_tensors import CompressionFormat

from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
    gptq_marlin_moe_repack,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUWNA16Int4MoEMethod,
)
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    get_moe_runner_backend,
    route_dropped_experts_to_local,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    WNA16_SUPPORTED_BITS,
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_make_workspace,
    marlin_moe_permute_scales,
    moe_awq_to_marlin_zero_points,
)
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import round_up
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from compressed_tensors.quantization import QuantizationArgs

    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

__all__ = [
    "CompressedTensorsWNA16MoE",
    "CompressedTensorsWNA16TritonMoE",
    "CompressedTensorsWNA16DeepGemmMoE",
    "NPUCompressedTensorsW4A16Int4DynamicMoE",
]


_use_aiter = use_aiter()

if _use_aiter:
    pass


logger = logging.getLogger(__name__)

# compressed-tensors keeps the actorder string as written, so its alias-aware
# enum equality never runs here; map the aliases to the forms compared below.
_ACTORDER_ALIASES = {"weight": "static", "dynamic": "group"}


def _normalize_actorder(actorder: str | None) -> str | None:
    if actorder is None:
        return None
    return _ACTORDER_ALIASES.get(actorder, actorder)


class GPTQMarlinState(Enum):
    REPACK = enum.auto()
    READY = enum.auto()


class CompressedTensorsWNA16MoE(CompressedTensorsMoEScheme):
    def __init__(
        self,
        quant_config: CompressedTensorsConfig,
        weight_quant: QuantizationArgs,
        num_gpu_experts: int = -1,
        scheme_format: str | None = None,
    ):
        self.quant_config = quant_config
        # Per-layer scheme already resolved by get_moe_scheme(); reuse it directly
        # (mixed-precision MoE has no "Linear" config group to fall back on).
        config = weight_quant
        self.num_bits = config.num_bits
        self.packed_factor = 32 // config.num_bits
        self.strategy = config.strategy
        self.group_size = config.group_size
        self.actorder = _normalize_actorder(config.actorder)
        self.sym = config.symmetric

        effective_format = scheme_format or self.quant_config.quant_format
        allowed_formats = (
            (CompressionFormat.pack_quantized.value,)
            if scheme_format is not None
            else (CompressionFormat.pack_quantized.value, "mixed-precision")
        )
        if not (
            effective_format in allowed_formats
            and self.num_bits in WNA16_SUPPORTED_BITS
        ):
            raise ValueError(
                "For Fused MoE layers, only "
                f"{CompressionFormat.pack_quantized.value} "
                "is supported for the following bits: "
                f"{WNA16_SUPPORTED_BITS}"
            )
        self.num_gpu_experts = num_gpu_experts

    @classmethod
    def get_min_capability(cls) -> int:
        # ampere and up
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Will transpose the loaded weight along the
        # intermediate and hidden dim sizes. Will
        # shard for TP along the transposed dims
        extra_weight_attrs.update(
            {"is_transposed": True, "quant_method": self.strategy}
        )
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size // self.packed_factor,
                2 * intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition // self.packed_factor,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # In the case where we have actorder/g_idx,
        # we do not partition the w2 scales
        load_full_w2 = (
            self.actorder is not None
            and self.actorder != "static"
            and self.group_size != -1
        )

        if load_full_w2:
            w2_scales_size = intermediate_size_per_partition * layer.moe_tp_size
        else:
            w2_scales_size = intermediate_size_per_partition

        self.is_k_full = (not self.actorder) or layer.moe_tp_size == 1

        if self.strategy == "channel":
            num_groups_w2 = num_groups_w13 = 1
            self.group_size = -1
        else:
            if (
                not load_full_w2
                and intermediate_size_per_partition % self.group_size != 0
            ):
                # Each rank narrows whole scale groups, so a shard that starts
                # or ends mid-group would pair its K range with the wrong scales.
                raise ValueError(
                    "Compressed-tensors WNA16 MoE needs the per-rank intermediate "
                    f"size ({intermediate_size_per_partition}) to be divisible by "
                    f"group_size ({self.group_size}). Use a tensor parallel size "
                    "that keeps whole groups per rank, or enable expert parallelism."
                )
            num_groups_w2 = w2_scales_size // self.group_size
            num_groups_w13 = hidden_size // self.group_size

        w13_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                num_groups_w13,
                2 * intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_scale)
        set_weight_attrs(w13_scale, extra_weight_attrs)

        w2_scale = torch.nn.Parameter(
            torch.ones(num_experts, num_groups_w2, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_scale)
        set_weight_attrs(w2_scale, extra_weight_attrs)
        set_weight_attrs(w2_scale, {"load_full_w2": load_full_w2})

        w2_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)
        w13_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )

        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        # add zero param
        if not self.sym:
            w13_qzeros = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    num_groups_w13,
                    2 * intermediate_size_per_partition // self.packed_factor,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_zero_point", w13_qzeros)
            set_weight_attrs(w13_qzeros, extra_weight_attrs)

            w2_qzeros = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    num_groups_w2,
                    hidden_size // self.packed_factor,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_zero_point", w2_qzeros)
            set_weight_attrs(w2_qzeros, extra_weight_attrs)
            set_weight_attrs(w2_qzeros, {"load_full_w2": load_full_w2})

        w13_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_g_idx", w13_g_idx)
        set_weight_attrs(w13_g_idx, extra_weight_attrs)

        w2_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_g_idx", w2_g_idx)
        set_weight_attrs(w2_g_idx, extra_weight_attrs)

        w13_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_g_idx_sort_indices", w13_g_idx_sort_indices)
        set_weight_attrs(w13_g_idx_sort_indices, extra_weight_attrs)

        w2_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_g_idx_sort_indices", w2_g_idx_sort_indices)
        set_weight_attrs(w2_g_idx_sort_indices, extra_weight_attrs)

        layer.a13_scale = None
        layer.a2_scale = None
        layer.marlin_state = GPTQMarlinState.REPACK

        if not hasattr(layer, "_original_shapes"):
            layer._original_shapes = {}

        # Force record: these are the target GPTQ shapes for rollback.
        layer._original_shapes["w13_weight_packed"] = tuple(w13_weight.shape)
        layer._original_shapes["w2_weight_packed"] = tuple(w2_weight.shape)

        # Also record the shapes of the scales.
        layer._original_shapes["w2_weight_scale"] = tuple(w2_scale.shape)
        layer._original_shapes["w13_weight_scale"] = tuple(w13_scale.shape)

        if not self.sym:
            layer._original_shapes["w13_weight_zero_point"] = w13_qzeros.shape
            layer._original_shapes["w2_weight_zero_point"] = tuple(w2_qzeros.shape)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:

        # Skip if the layer is already converted to Marlin format to prevent double-packing.
        if getattr(layer, "is_marlin_converted", False):
            return

        if not hasattr(layer, "_original_shapes"):
            layer._original_shapes = {}

        def replace_tensor(name, new_t):
            target_attr = getattr(layer, name)

            # Only save if the key doesn't exist to prevent overwriting with Marlin shapes.
            if name not in layer._original_shapes:
                # This is a safety check; `create_weights` usually handles this already.
                layer._original_shapes[name] = tuple(target_attr.shape)

            # It is important to use resize_() here since it ensures
            # the same buffer is reused
            target_attr.resize_(new_t.shape)
            target_attr.copy_(new_t)
            del new_t

        num_experts = layer.w13_weight_g_idx.shape[0]
        device = layer.w13_weight_g_idx.device

        self._pad_intermediate_for_marlin(layer)

        # when running models with grouped act order,
        # resort to g_idx values provided in checkpoint
        if self.actorder == "group":
            w13_g_idx_sort_indices = torch.empty_like(layer.w13_weight_g_idx)
            w2_g_idx_sort_indices = torch.empty_like(layer.w2_weight_g_idx)
            w13_sorted_g_idx = torch.empty_like(layer.w13_weight_g_idx)
            w2_sorted_g_idx = torch.empty_like(layer.w2_weight_g_idx)

            for e in range(num_experts):
                w13_g_idx_sort_indices[e] = torch.argsort(layer.w13_weight_g_idx[e]).to(
                    torch.int32
                )
                w2_g_idx_sort_indices[e] = torch.argsort(layer.w2_weight_g_idx[e]).to(
                    torch.int32
                )
                w13_sorted_g_idx[e] = layer.w13_weight_g_idx[e][
                    w13_g_idx_sort_indices[e]
                ]
                w2_sorted_g_idx[e] = layer.w2_weight_g_idx[e][w2_g_idx_sort_indices[e]]

            replace_parameter(layer, "w13_weight_g_idx", w13_sorted_g_idx)
            replace_parameter(layer, "w2_weight_g_idx", w2_sorted_g_idx)
            replace_parameter(layer, "w13_g_idx_sort_indices", w13_g_idx_sort_indices)
            replace_parameter(layer, "w2_g_idx_sort_indices", w2_g_idx_sort_indices)

        else:
            layer.w13_weight_g_idx = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w2_weight_g_idx = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w13_g_idx_sort_indices = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w2_g_idx_sort_indices = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )

        marlin_w13_qweight = gptq_marlin_moe_repack(
            layer.w13_weight_packed,
            layer.w13_g_idx_sort_indices,
            layer.w13_weight_packed.shape[1] * self.packed_factor,
            layer.w13_weight_packed.shape[2],
            self.num_bits,
        )
        replace_tensor("w13_weight_packed", marlin_w13_qweight)
        marlin_w2_qweight = gptq_marlin_moe_repack(
            layer.w2_weight_packed,
            layer.w2_g_idx_sort_indices,
            layer.w2_weight_packed.shape[1] * self.packed_factor,
            layer.w2_weight_packed.shape[2],
            self.num_bits,
        )
        replace_tensor("w2_weight_packed", marlin_w2_qweight)
        # Repack scales
        # w13 K is hidden_size (same formula as w2 below); the packed weight's
        # shape[2] is the *output* dim and must never be used as size_k here.
        marlin_w13_scales = marlin_moe_permute_scales(
            layer.w13_weight_scale,
            layer.w13_weight_scale.shape[1]
            * (self.group_size if self.group_size != -1 else self.packed_factor),
            layer.w13_weight_scale.shape[2],
            self.group_size,
        )
        replace_tensor("w13_weight_scale", marlin_w13_scales)

        marlin_w2_scales = marlin_moe_permute_scales(
            layer.w2_weight_scale,
            layer.w2_weight_scale.shape[1]
            * (self.group_size if self.group_size != -1 else self.packed_factor),
            layer.w2_weight_scale.shape[2],
            self.group_size,
        )
        replace_tensor("w2_weight_scale", marlin_w2_scales)

        # Repack zero
        if not self.sym:
            marlin_w13_zp = moe_awq_to_marlin_zero_points(
                layer.w13_weight_zero_point,
                size_k=layer.w13_weight_zero_point.shape[1],
                size_n=layer.w13_weight_zero_point.shape[2] * self.packed_factor,
                num_bits=self.num_bits,
            )
            replace_tensor("w13_weight_zero_point", marlin_w13_zp)

            marlin_w2_zp = moe_awq_to_marlin_zero_points(
                layer.w2_weight_zero_point,
                size_k=layer.w2_weight_zero_point.shape[1],
                size_n=layer.w2_weight_zero_point.shape[2] * self.packed_factor,
                num_bits=self.num_bits,
            )
            replace_tensor("w2_weight_zero_point", marlin_w2_zp)

        layer.workspace = marlin_make_workspace(layer.w13_weight_packed.device, 4)
        layer.is_marlin_converted = True

    def _pad_intermediate_for_marlin(self, layer: torch.nn.Module) -> None:
        packed_factor = self.packed_factor
        hidden_size = layer.w13_weight_packed.shape[1] * packed_factor
        intermediate = layer.w13_weight_packed.shape[2] // 2
        is_gated = getattr(getattr(layer, "moe_runner_config", None), "is_gated", True)
        if (
            not is_gated
            or hidden_size % 128 != 0
            or intermediate % 64 == 0
            or (self.group_size > 0 and intermediate % self.group_size != 0)
        ):
            return
        padding = round_up(intermediate, 64) - intermediate
        if self.group_size > 0 and padding % self.group_size != 0:
            return
        extra_groups = padding // self.group_size if self.group_size > 0 else 0

        def replace_padded(name, padded):
            param = getattr(layer, name)
            if name not in layer._original_shapes:
                layer._original_shapes[name] = tuple(param.shape)
            param.resize_(padded.shape)
            param.copy_(padded)

        def pad_halves(t, pad):
            halves = t.unflatten(-1, (2, -1))
            return F.pad(halves, (0, pad)).flatten(-2)

        replace_padded(
            "w13_weight_packed", pad_halves(layer.w13_weight_packed.data, padding)
        )
        replace_padded(
            "w2_weight_packed",
            F.pad(layer.w2_weight_packed.data, (0, 0, 0, padding // packed_factor)),
        )
        # A packed 0 is not a zero weight (-8 in int4), so the padded w13 scales must be 0.
        replace_padded(
            "w13_weight_scale", pad_halves(layer.w13_weight_scale.data, padding)
        )
        replace_padded(
            "w2_weight_scale",
            F.pad(layer.w2_weight_scale.data, (0, 0, 0, extra_groups)),
        )

        if not self.sym:
            replace_padded(
                "w13_weight_zero_point",
                pad_halves(layer.w13_weight_zero_point.data, padding // packed_factor),
            )
            replace_padded(
                "w2_weight_zero_point",
                F.pad(layer.w2_weight_zero_point.data, (0, 0, 0, extra_groups)),
            )

        if self.actorder == "group":
            num_experts = layer.w2_weight_g_idx.shape[0]
            device = layer.w2_weight_g_idx.device
            base_groups = layer.w2_weight_scale.shape[1] - extra_groups
            layer._original_shapes.setdefault(
                "w2_g_idx_sort_indices", tuple(layer.w2_g_idx_sort_indices.shape)
            )
            if self.group_size > 0:
                group_idx = (
                    base_groups
                    + torch.arange(padding, device=device, dtype=torch.int32)
                    // self.group_size
                )
            else:
                group_idx = torch.zeros(padding, device=device, dtype=torch.int32)
            replace_padded(
                "w2_weight_g_idx",
                torch.cat(
                    (
                        layer.w2_weight_g_idx.data,
                        group_idx.unsqueeze(0).expand(num_experts, -1),
                    ),
                    dim=1,
                ),
            )

    def restore_weights_before_loading(self, layer: torch.nn.Module):
        """Forcibly resize parameters back to their original shapes (e.g., GPTQ format) before loading weights."""

        if not hasattr(layer, "_original_shapes"):
            return

        for name, orig_shape in layer._original_shapes.items():
            param = getattr(layer, name, None)

            if param is not None and param.shape != orig_shape:
                param.resize_(orig_shape)

        layer.is_marlin_converted = False

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def get_marlin_quant_info(self, layer):
        from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        return MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight_packed,
            w2_qweight=layer.w2_weight_packed,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=getattr(layer, "w13_g_idx_sort_indices", None),
            w2_g_idx_sort_indices=getattr(layer, "w2_g_idx_sort_indices", None),
            weight_bits=self.num_bits,
            w13_g_idx=getattr(layer, "w13_weight_g_idx", None),
            w2_g_idx=getattr(layer, "w2_weight_g_idx", None),
            is_k_full=self.is_k_full,
            w13_qzeros=layer.w13_weight_zero_point if not self.sym else None,
            w2_qzeros=layer.w2_weight_zero_point if not self.sym else None,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            fused_marlin_moe,
        )
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        activation = self.moe_runner_config.activation
        assert self.moe_runner_config.is_gated and activation in (
            "silu",
            "gelu",
            "gelu_tanh",
        ), f"Only gated SiLU and GELU activations are supported, got {activation}."

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        topk_weights, topk_ids, router_logits = topk_output

        # Get expert_map for EP support
        expert_map = None
        global_num_experts = -1
        if hasattr(layer, "dispatcher") and hasattr(
            layer.dispatcher, "local_expert_mapping"
        ):
            expert_map = layer.dispatcher.local_expert_mapping
            if expert_map is not None:
                global_num_experts = self.moe_runner_config.num_experts

        output = fused_marlin_moe(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            router_logits,
            topk_weights,
            topk_ids,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            g_idx1=layer.w13_weight_g_idx,
            g_idx2=layer.w2_weight_g_idx,
            sort_indices1=layer.w13_g_idx_sort_indices,
            sort_indices2=layer.w2_g_idx_sort_indices,
            w1_zeros=layer.w13_weight_zero_point if not self.sym else None,
            w2_zeros=layer.w2_weight_zero_point if not self.sym else None,
            num_bits=self.num_bits,
            is_k_full=self.is_k_full,
            routed_scaling_factor=self.moe_runner_config.routed_scaling_factor,
            clamp_limit=self.moe_runner_config.swiglu_limit,
            activation=activation,
            workspace=layer.workspace,
            apply_router_weight_on_input=(
                self.moe_runner_config.apply_router_weight_on_input
            ),
        )
        return StandardCombineInput(hidden_states=output)


class CompressedTensorsWNA16TritonMoE(CompressedTensorsWNA16MoE):
    """W4A16 MoE method using Triton kernels instead of Marlin.

    Inherits weight creation from CompressedTensorsWNA16MoE but converts
    weights to the uint8-packed format expected by the Triton fused MoE kernel
    instead of the Marlin-specific format.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "is_triton_converted", False):
            return

        # Convert w13 weights: [E, K//8, N] int32 -> [E, N, K//2] uint8
        w13 = layer.w13_weight_packed.data
        w13 = w13.transpose(1, 2).contiguous().view(torch.uint8)
        layer.w13_weight_packed = torch.nn.Parameter(w13, requires_grad=False)

        # Convert w2 weights: [E, K//8, N] int32 -> [E, N, K//2] uint8
        w2 = layer.w2_weight_packed.data
        w2 = w2.transpose(1, 2).contiguous().view(torch.uint8)
        layer.w2_weight_packed = torch.nn.Parameter(w2, requires_grad=False)

        # Convert w13 scales: [E, K//group_size, N] -> [E, N, K//group_size]
        w13_scale = layer.w13_weight_scale.data
        w13_scale = w13_scale.transpose(1, 2).contiguous()
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale, requires_grad=False)

        # Convert w2 scales: [E, K//group_size, N] -> [E, N, K//group_size]
        w2_scale = layer.w2_weight_scale.data
        w2_scale = w2_scale.transpose(1, 2).contiguous()
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)

        layer.is_triton_converted = True

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)

    def get_triton_quant_info(self, layer):
        from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            use_int4_w4a16=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            block_shape=[0, self.group_size],
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)


class CompressedTensorsWNA16DeepGemmMoE(CompressedTensorsWNA16MoE):
    """W4A16 MoE implementation backed by SAIL DeepGEMM kernels."""

    def __init__(
        self,
        quant_config: CompressedTensorsConfig,
        weight_quant: QuantizationArgs,
        num_gpu_experts: int = -1,
        scheme_format: str | None = None,
    ):
        super().__init__(quant_config, weight_quant, num_gpu_experts, scheme_format)
        # ``get_deep_gemm_quant_info`` forwards only the packed weights and
        # scales -- no zero points, g_idx or sort indices -- so anything but a
        # symmetric, non-act-order checkpoint would quietly compute the wrong
        # product. The scheme selector already filters these out; this is the
        # backstop for a direct construction.
        if not self.sym or self.actorder:
            raise ValueError(
                "SAIL DeepGEMM W4A16 MoE only supports symmetric INT4 with no "
                "act-order."
            )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.DEEP_GEMM, moe_runner_config)

    def get_deep_gemm_quant_info(self, layer):
        from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

        return DeepGemmMoeQuantInfo(
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            use_int4_w4a16=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            block_shape=[0, self.group_size],
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        assert self.moe_runner_config.activation in (
            "silu",
            "situ",
        ), "SAIL W4A16 DeepGEMM MoE only supports SiLU and SiTU."

        quant_info = self.get_deep_gemm_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)


class XPUCompressedTensorsWNA16MoE(CompressedTensorsWNA16TritonMoE):
    """W4A16 MoE method using sgl-kernel-xpu's native INT4 grouped GEMM.

    Shares the Triton scheme's packed layout, [E, N, K//2] uint8 weights and
    [E, N, K//group_size] scales, and only changes the nibble encoding: the
    native kernel reads a nibble as signed INT4 when no zero-point is given,
    whereas compressed-tensors stores symmetric codes with a +8 offset.
    """

    @staticmethod
    def is_device_supported() -> bool:
        from sgl_kernel.utils import is_xe2_arch

        return is_xe2_arch()

    @staticmethod
    def supports_runner_config(moe_runner_config: MoeRunnerConfig) -> bool:
        return (
            moe_runner_config.is_gated
            and moe_runner_config.activation in ("silu", "gelu")
            and moe_runner_config.gemm1_alpha is None
            and moe_runner_config.gemm1_beta is None
            and moe_runner_config.gemm1_clamp_limit is None
            and moe_runner_config.swiglu_limit is None
            and not moe_runner_config.no_combine
            and not (
                moe_runner_config.apply_router_weight_on_input
                and moe_runner_config.top_k > 1
            )
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "is_xpu_int4_converted", False):
            return

        super().process_weights_after_loading(layer)
        if not self.supports_runner_config(self.moe_runner_config):
            logger.info_once(
                "Using the Triton WNA16 MoE runner for a layer whose runner options "
                "changed after scheme selection"
            )
            self.runner = MoeRunner(MoeRunnerBackend.TRITON, self.moe_runner_config)
            return

        # Flipping each nibble's top bit maps code + 8 to the same value in
        # two's complement, so no zero-point tensor has to be kept.
        layer.w13_weight_packed.data.bitwise_xor_(0x88)
        layer.w2_weight_packed.data.bitwise_xor_(0x88)
        layer.is_xpu_int4_converted = True

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "is_xpu_int4_converted", False):
            layer.w13_weight_packed.data.bitwise_xor_(0x88)
            layer.w2_weight_packed.data.bitwise_xor_(0x88)
            layer.is_xpu_int4_converted = False
        super().restore_weights_before_loading(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def get_triton_quant_info(self, layer: torch.nn.Module):
        if self.runner is not None:
            return super().get_triton_quant_info(layer)
        raise NotImplementedError(
            "XPUCompressedTensorsWNA16MoE stores signed INT4 weights for "
            "sgl-kernel-xpu, which the Triton MoE kernels cannot read. Use "
            "--moe-runner-backend triton for Triton-based MoE paths such as MoE LoRA."
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sgl_kernel import fused_experts

        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        if self.runner is not None:
            return super().apply_weights(layer, dispatch_output)

        moe_runner_config = self.moe_runner_config
        x = dispatch_output.hidden_states
        if x.shape[0] == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))
        x = x.contiguous()
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        if moe_runner_config.apply_router_weight_on_input:
            x = x * topk_weights.to(x.dtype)
            topk_weights = torch.ones_like(topk_weights)
        # after the reset to 1, so dropped slots still end at weight 0
        topk_weights, topk_ids = route_dropped_experts_to_local(
            topk_weights=topk_weights, topk_ids=topk_ids
        )

        output = fused_experts(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            topk_weights,
            topk_ids,
            use_int4_w4a16=True,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            activation=moe_runner_config.activation,
            routed_scaling_factor=moe_runner_config.routed_scaling_factor,
        )
        return StandardCombineInput(hidden_states=output)


class NPUCompressedTensorsW4A16Int4DynamicMoE(CompressedTensorsMoEScheme):
    def __init__(self, quantization_config) -> None:
        self.pack_factor = 8  # weight dtype is int4,  but use int32 to create
        target = (
            "MoEGMM" if "MoEGMM" in quantization_config.target_scheme_map else "Linear"
        )
        if target in quantization_config.target_scheme_map:
            self.group_size = quantization_config.target_scheme_map[target][
                "weights"
            ].group_size
        else:
            self.group_size = 128

        self.w13_kernel = NPUWNA16Int4MoEMethod()
        self.w2_kernel = NPUWNA16Int4MoEMethod()

    # TODO: See if we can merge this method's logic
    # with CompressedTensorsWNA16MoE. Need more models and tests.
    # @OrangeRedeng @TamirBaydasov
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        self.num_experts = num_experts
        if (
            extra_weight_attrs.get(
                "moe_intermediate_size", intermediate_size_per_partition
            )
            // intermediate_size_per_partition
            > 1
        ):
            quant_method = FusedMoeWeightScaleSupported.GROUP.value
        else:
            quant_method = FusedMoeWeightScaleSupported.CHANNEL.value
        extra_weight_attrs.update({"quant_method": quant_method})
        # weight
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # scale
        weight_scale_dtype = torch.bfloat16
        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        # offset
        w13_weight_offset = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_offset", w13_weight_offset)
        set_weight_attrs(w13_weight_offset, extra_weight_attrs)

        w2_weight_offset = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_offset", w2_weight_offset)
        set_weight_attrs(w2_weight_offset, extra_weight_attrs)

        w13_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        w2_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.w13_kernel.process_weights_after_loading(layer, "w13")
        self.w2_kernel.process_weights_after_loading(layer, "w2")

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.w13_kernel = self.w13_kernel
        layer.w2_kernel = self.w2_kernel
        moe_runner_config.layer = layer
        self.moe_runner_config = moe_runner_config
        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        self.runner = MoeRunner(backend, moe_runner_config)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        quant_info = AscendQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
            w13_weight_offset=layer.w13_weight_offset,
            w2_weight_offset=layer.w2_weight_offset,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
            w13_scale_bias=getattr(layer, "w13_scale_bias", None),
            w2_scale_bias=getattr(layer, "w2_scale_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)
