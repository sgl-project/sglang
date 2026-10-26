from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch.nn import Module

from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import log_info_on_rank0, round_up

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import RoutingMethodType

logger = logging.getLogger(__name__)


def build_marlin_moe_quant_info(
    layer: Module, weight_bits: int = 4, quant_type_id: Optional[int] = None
) -> MarlinMoeQuantInfo:
    """Build Marlin quant_info for MXFP4, MXFP8 or block FP8 MoE experts.

    Single source for the runner inputs shared by the marlin path of
    ``Mxfp4MoEMethod.apply`` and :class:`Mxfp4MarlinMoEMethod`, including
    the dispatcher's EP mapping (global -> local expert ids) when EP is on.
    """
    expert_map = getattr(layer.dispatcher, "local_expert_mapping", None)
    global_num_experts = layer.dispatcher.num_experts if expert_map is not None else -1
    return MarlinMoeQuantInfo(
        w13_qweight=layer.w13_weight,
        w2_qweight=layer.w2_weight,
        w13_scales=layer.w13_weight_scale,
        w2_scales=layer.w2_weight_scale,
        w13_g_idx_sort_indices=None,
        w2_g_idx_sort_indices=None,
        weight_bits=weight_bits,
        quant_type_id=quant_type_id,
        is_k_full=True,
        w13_bias=getattr(layer, "w13_weight_bias", None),
        w2_bias=getattr(layer, "w2_weight_bias", None),
        expert_map=expert_map,
        global_num_experts=global_num_experts,
    )


class Mxfp4MarlinMoEMethod:
    """MXFP4 (E8M0 scales) MoE quantization method using the Marlin backend."""

    fuse_routed_scaling_factor_in_topk = True
    # The loader writes the scales as *_weight_scale_inv (as for Fp8MoEMethod); Marlin keeps
    # the repacked scales as *_weight_scale.
    _LOADER_TO_RUNTIME_NAMES = {
        "w13_weight": "w13_weight",
        "w13_weight_scale_inv": "w13_weight_scale",
        "w2_weight": "w2_weight",
        "w2_weight_scale_inv": "w2_weight_scale",
    }

    def __init__(self, fp8_method, prefix: str):
        self._fp8 = fp8_method
        self.prefix = prefix

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.layers.moe.moe_runner import MoeRunner

        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_lora_marlin():
            # lora_marlin: the LoRA MoE runner owns the forward of these tiles.
            self._moe_runner_backend = moe_runner_backend
            self.runner = None
            return
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        if self.runner is None:
            return self._moe_runner_backend
        return self.runner.runner_backend

    def get_moe_routing_method_type(
        self, layer: Module, requested_method: RoutingMethodType | None
    ) -> RoutingMethodType | None:
        return requested_method

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import (
            FusedMoeWeightScaleSupported,
        )

        layer._dsv4_mxfp4_backend = None  # set in process_weights_after_loading
        fp4_block_k = 32
        # Hopper repacking pads the loaded gate/up halves and down columns to
        # the required tile sizes. Keep their logical widths until then: early
        # padding to 128 turns a TP8 width of 288 into 384 instead of 320.
        if not get_platform().is_sm90:
            intermediate_size_per_partition = round_up(
                intermediate_size_per_partition, 128
            )
        hidden_size = round_up(hidden_size, 256)
        self.hidden_pad = hidden_size - layer.hidden_size

        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # Store loader scales in E8M0; uint8 127 encodes 1.0.
        def _e8m0_ones(*shape: int) -> torch.Tensor:
            return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)

        w13_weight_scale = torch.nn.Parameter(
            _e8m0_ones(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // fp4_block_k,
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            _e8m0_ones(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // fp4_block_k,
            ),
            requires_grad=False,
        )
        w13_weight_scale.format_ue8m0 = False
        w2_weight_scale.format_ue8m0 = False
        scale_attrs = dict(extra_weight_attrs)
        scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.BLOCK.value
        layer.register_parameter("w13_weight_scale_inv", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, scale_attrs)
        layer.register_parameter("w2_weight_scale_inv", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, scale_attrs)

        layer._mxfp4_marlin_scale_attrs = scale_attrs
        layer._mxfp4_marlin_checkpoint_parameter_specs = {
            name: (tuple(getattr(layer, name).shape), getattr(layer, name).dtype)
            for name in self._LOADER_TO_RUNTIME_NAMES
        }
        layer._mxfp4_marlin_runtime_parameter_specs = None
        layer._mxfp4_marlin_reload_in_place = False

    def restore_weights_before_loading(self, layer: Module) -> None:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            _view_tensor_storage,
        )

        # A weight update loads the checkpoint layout into the Marlin storage and repacks it there:
        # CUDA graphs and the memory saver hold these parameters' addresses.
        runtime_specs = layer._mxfp4_marlin_runtime_parameter_specs
        if runtime_specs is None:
            raise RuntimeError(
                f"MXFP4 Marlin weights of {self.prefix} were never post-processed."
            )
        for loader_name, runtime_name in self._LOADER_TO_RUNTIME_NAMES.items():
            shape, dtype = layer._mxfp4_marlin_checkpoint_parameter_specs[loader_name]
            param = getattr(layer, runtime_name)
            current_spec = (tuple(param.shape), param.dtype)
            if current_spec not in ((shape, dtype), runtime_specs[runtime_name]):
                raise ValueError(
                    f"Unexpected MXFP4 Marlin parameter state for {runtime_name}: "
                    f"shape={param.shape}, dtype={param.dtype}."
                )
            # the loader fills only the unpadded slice, so the padding must start at zero
            param.data = _view_tensor_storage(param.data, shape, dtype)
            param.data.zero_()
            if loader_name != runtime_name:
                # the loader looks the scales up by their checkpoint name
                alias = torch.nn.Parameter(param.data, requires_grad=False)
                set_weight_attrs(alias, layer._mxfp4_marlin_scale_attrs)
                alias.format_ue8m0 = False
                layer.register_parameter(loader_name, alias)
        layer._mxfp4_marlin_reload_in_place = True

    def process_weights_after_loading(self, layer: Module) -> None:
        from sglang.srt.layers.quantization.marlin_utils import (
            check_moe_marlin_supports_layer,
        )
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            deinterleave_moe_mxfp4_w13_for_marlin,
            prepare_moe_mxfp4_layer_for_marlin,
        )

        # Let the FP8 base method handle ROCm normalization, etc.
        self._fp8.process_weights_after_loading(layer)

        if getattr(layer, "_mega_moe_weights_built", False):
            return

        platform = get_platform()
        if get_moe_runner_backend().is_lora_marlin():
            if not (platform.is_sm90 or platform.is_sm100 or platform.is_sm120):
                raise RuntimeError("MXFP4 Marlin requires SM90, SM100 or SM120.")
        elif not platform.is_sm90 and not platform.is_sm120:
            raise RuntimeError("MXFP4 Marlin requires SM90 or SM120.")

        if not check_moe_marlin_supports_layer(
            layer,
            32,
            allow_tile_padding=True,
            has_w13_bias=getattr(layer, "w13_weight_bias", None) is not None,
        ):
            raise RuntimeError(
                "Current MXFP4 MoE layer does not satisfy Marlin constraints."
            )

        # NOTE: the Marlin MoE runner consumes w13 in the checkpoint's
        # native ``[w1; w3]`` order -- see ``silu_and_mul`` in
        # fused_marlin_moe.py which expects ``gate = intermediate[:, :N]``
        # (first half) and ``up = intermediate[:, N:]`` (second half).
        # Unlike the flashinfer trtllm_fp4 kernel (which wants [w3, w1]),
        # we must *not* call ``reorder_w1w3_to_w3w1`` here.

        reuse_parameter_storage = layer._mxfp4_marlin_reload_in_place
        if reuse_parameter_storage:
            # the repack works on the runtime names, which share storage with these aliases
            for loader_name, runtime_name in self._LOADER_TO_RUNTIME_NAMES.items():
                if loader_name != runtime_name:
                    delattr(layer, loader_name)

        log_info_on_rank0(
            logger,
            f"Preparing MXFP4 experts for Marlin backend (layer: {self.prefix})...",
        )
        if layer.moe_runner_config.gemm1_alpha is not None:
            deinterleave_moe_mxfp4_w13_for_marlin(
                layer, reuse_parameter_storage=reuse_parameter_storage
            )
        prepare_moe_mxfp4_layer_for_marlin(
            layer, reuse_parameter_storage=reuse_parameter_storage
        )

        runtime_specs = {
            name: (tuple(getattr(layer, name).shape), getattr(layer, name).dtype)
            for name in self._LOADER_TO_RUNTIME_NAMES.values()
        }
        if reuse_parameter_storage:
            if runtime_specs != layer._mxfp4_marlin_runtime_parameter_specs:
                raise ValueError(
                    "MXFP4 Marlin in-place reload changed the runtime layout: "
                    f"{runtime_specs} vs {layer._mxfp4_marlin_runtime_parameter_specs}."
                )
        else:
            layer._mxfp4_marlin_runtime_parameter_specs = runtime_specs
            # SM90 allocates the logical intermediate width and the repack pads it,
            # so reloads view the padded runtime storage in checkpoint layout; the
            # loader fills each gate/up half and leaves its trailing padding zero.
            for loader_name, runtime_name in self._LOADER_TO_RUNTIME_NAMES.items():
                experts, size_k, size_n = getattr(layer, runtime_name).shape
                shape = (
                    (experts, size_n // 2, size_k * 8)
                    if loader_name.endswith("_weight")
                    else (experts, size_n, size_k)
                )
                dtype = layer._mxfp4_marlin_checkpoint_parameter_specs[loader_name][1]
                layer._mxfp4_marlin_checkpoint_parameter_specs[loader_name] = (
                    shape,
                    dtype,
                )
        layer._mxfp4_marlin_reload_in_place = False
        layer._dsv4_mxfp4_backend = "marlin"

    def apply(
        self,
        layer: Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker

        topk_output = dispatch_output.topk_output
        if not TopKOutputChecker.format_is_standard(topk_output):
            raise ValueError(f"Unsupported topk output format: {topk_output.format}")
        hidden_states = dispatch_output.hidden_states
        target_hidden_size = layer.w13_weight.shape[1] * 16
        if hidden_states.shape[-1] == target_hidden_size:
            hidden_states_padded = hidden_states
        else:
            hidden_states_padded = torch.nn.functional.pad(
                hidden_states,
                (0, target_hidden_size - hidden_states.shape[-1]),
                mode="constant",
                value=0.0,
            )

        quant_info = build_marlin_moe_quant_info(layer)
        runner_output = self.runner.run(
            dispatch_output._replace(hidden_states=hidden_states_padded),
            quant_info=quant_info,
        )

        return StandardCombineInput(hidden_states=runner_output.hidden_states)

    def get_marlin_quant_info(self, layer: Module) -> MarlinMoeQuantInfo:
        return build_marlin_moe_quant_info(layer)
