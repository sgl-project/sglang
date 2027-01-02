# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/moe_wna16.py
from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

import torch

from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.quantization.awq import AWQConfig
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.gptq import GPTQConfig, GPTQMarlinConfig
from sglang.srt.layers.quantization.gptq.gptq import (
    fused_moe_expert_counts,
    unquantized_moe_runner_flags,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.srt.utils import get_device_capability, is_xpu

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.model_loader.auto_loader import WeightsMapper


class MoeWNA16Config(QuantizationConfig):
    """Config class for MOE WNA16 (W8A16/W4A16) quantization."""

    def __init__(
        self,
        linear_quant_method: str,
        weight_bits: int,
        group_size: int,
        has_zp: bool,
        lm_head_quantized: bool,
        modules_to_not_convert: Optional[List[str]],
        full_config: Dict[str, Any],
    ) -> None:
        super().__init__()
        self.weight_bits = weight_bits
        self.group_size = group_size
        self.has_zp = has_zp
        self.bit8_pack_factor = 8 // self.weight_bits
        self.lm_head_quantized = lm_head_quantized
        self.linear_quant_method = linear_quant_method
        self.full_config = full_config
        self.use_marlin = False
        self._gptq_config: Optional[GPTQConfig | GPTQMarlinConfig] = None
        # Avoid circular import

        if self.linear_quant_method == "gptq":
            self.use_marlin = GPTQMarlinConfig.is_gptq_marlin_compatible(full_config)
            gptq_cfg_dict = dict(full_config)
            gptq_cfg_dict.setdefault("bits", self.weight_bits)
            gptq_cfg_dict.setdefault("group_size", self.group_size)
            gptq_cfg_dict.setdefault("desc_act", False)
            gptq_cfg_dict.setdefault("sym", not self.has_zp)
            gptq_cfg_dict.setdefault("lm_head", self.lm_head_quantized)
            cfg_cls = GPTQMarlinConfig if self.use_marlin else GPTQConfig
            self._gptq_config = cfg_cls.from_config(gptq_cfg_dict)
            if self._gptq_config.packed_modules_mapping:
                self.packed_modules_mapping = self._gptq_config.packed_modules_mapping
        elif self.linear_quant_method == "awq":
            capability_tuple = get_device_capability()
            device_capability = (
                -1
                if all(capability is None for capability in capability_tuple)
                else capability_tuple[0] * 10 + capability_tuple[1]
            )
            awq_min_capability = AWQConfig.get_min_capability()
            if not is_xpu() and device_capability < awq_min_capability:
                raise ValueError(
                    "The quantization method moe_wna16 + awq is not supported "
                    "for the current GPU. "
                    f"Minimum capability: {awq_min_capability}. "
                    f"Current capability: {device_capability}."
                )
        else:
            raise ValueError("moe_wna16 only support gptq and awq.")

        if modules_to_not_convert is None:
            self.modules_to_not_convert = []
        else:
            self.modules_to_not_convert = modules_to_not_convert

    @classmethod
    def get_name(cls) -> str:
        return "moe_wna16"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["quantize_config.json"]

    def get_scaled_act_names(self) -> List[str]:
        raise NotImplementedError

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> MoeWNA16Config:
        quant_method = cls.get_from_keys(config, ["quant_method"])
        weight_bits = cls.get_from_keys(config, ["bits"])
        group_size = cls.get_from_keys(config, ["group_size"])
        lm_head_quantized = cls.get_from_keys_or(config, ["lm_head"], default=False)
        if quant_method == "gptq":
            has_zp = not cls.get_from_keys(config, ["sym"])
            modules_to_not_convert = []
        elif quant_method == "awq":
            has_zp = cls.get_from_keys(config, ["zero_point"])
            modules_to_not_convert = cls.get_from_keys_or(
                config, ["modules_to_not_convert"], None
            )
        else:
            raise ValueError("moe_wna16 only support gptq and awq.")

        return cls(
            quant_method,
            weight_bits,
            group_size,
            has_zp,
            lm_head_quantized,
            modules_to_not_convert,
            config,
        )

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> Optional[str]:
        if user_quant == "moe_wna16" and cls.is_moe_wna16_compatible(hf_quant_cfg):
            return cls.get_name()
        return None

    @classmethod
    def is_moe_wna16_compatible(cls, quant_config: Dict[str, Any]):
        # Extract data from quant config.
        quant_method = quant_config.get("quant_method", "").lower()
        num_bits = quant_config.get("bits")
        desc_act = quant_config.get("desc_act")

        capability_tuple = get_device_capability()
        device_capability = (
            -1
            if all(capability is None for capability in capability_tuple)
            else capability_tuple[0] * 10 + capability_tuple[1]
        )
        # Avoid circular import
        awq_min_capability = AWQConfig.get_min_capability()

        gptq_compatible = quant_method == "gptq" and not desc_act and num_bits in [4, 8]
        awq_compatible = (
            quant_method == "awq"
            and num_bits == 4
            and device_capability >= awq_min_capability
        )

        return gptq_compatible or awq_compatible

    @property
    def uses_checkpoint_tensor_manifest(self) -> bool:
        return self._gptq_config is not None

    def _get_gptq_config(self) -> Optional[GPTQConfig | GPTQMarlinConfig]:
        if self._gptq_config is None:
            return None
        if self.packed_modules_mapping:
            self._gptq_config.packed_modules_mapping = self.packed_modules_mapping
        return self._gptq_config

    def set_checkpoint_tensor_names(
        self, tensor_names: Optional[Iterable[str]]
    ) -> None:
        if self._gptq_config is not None:
            self._gptq_config.set_checkpoint_tensor_names(tensor_names)

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper) -> None:
        if self._gptq_config is not None:
            self._gptq_config.apply_weight_name_mapper(hf_to_sglang_mapper)

    def update_packed_modules_mapping(self, mapping: Dict[str, List[str]]) -> None:
        super().update_packed_modules_mapping(mapping)
        if self._gptq_config is not None:
            self._gptq_config.packed_modules_mapping = mapping

    def is_linear_unquantized(self, prefix: str) -> bool:
        gptq_config = self._get_gptq_config()
        if gptq_config is not None:
            return gptq_config.is_linear_unquantized(prefix)
        return super().is_linear_unquantized(prefix)

    def is_fused_moe_unquantized(
        self,
        prefix: str,
        num_experts: int = 1,
        num_fused_shared_experts: int = 0,
    ) -> bool:
        gptq_config = self._get_gptq_config()
        return gptq_config is not None and gptq_config.is_fused_moe_unquantized(
            prefix, num_experts, num_fused_shared_experts
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        # avoid circular import
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        if is_layer_skipped_quant(prefix, self.modules_to_not_convert):
            if isinstance(layer, FusedMoE):
                return UnquantizedFusedMoEMethod()
            return UnquantizedLinearMethod()
        elif isinstance(layer, LinearBase):
            if self.linear_quant_method == "gptq":
                return self._get_gptq_config().get_quant_method(layer, prefix)
            elif self.linear_quant_method == "awq":
                awq_config = AWQConfig.from_config(self.full_config)
                # Keep the mapping models update at init (Gemma 4 K=V layers).
                if self.packed_modules_mapping:
                    awq_config.update_packed_modules_mapping(
                        {
                            **awq_config.packed_modules_mapping,
                            **self.packed_modules_mapping,
                        }
                    )
                return awq_config.get_quant_method(layer, prefix)
            else:
                raise ValueError("moe_wna16 only support gptq and awq.")
        elif isinstance(layer, FusedMoE):
            # AWQ keeps its own exclusions; there is no GPTQ config to probe.
            if self._gptq_config is not None:
                num_routed, num_shared = fused_moe_expert_counts(layer)
                if self.is_fused_moe_unquantized(prefix, num_routed, num_shared):
                    return UnquantizedFusedMoEMethod(
                        *unquantized_moe_runner_flags(layer)
                    )
            return MoeWNA16Method(self)
        return None


def is_layer_skipped_quant(prefix: str, modules_to_not_convert: List[str]):
    return any(module_name in prefix for module_name in modules_to_not_convert)


@functools.cache
def _xpu_int4_moe_kernel_supported() -> bool:
    from sgl_kernel import is_xe2_arch

    try:
        return is_xe2_arch()
    except RuntimeError:
        return False


def _local_expert_ids(layer, expert_id: int) -> List[int]:
    """This rank's slots for checkpoint expert ``expert_id``, as the layer maps it.

    The qzeros are written here rather than through the layer's weight loader,
    so they need the same expert placement: EPLB's physical replicas, then the
    expert-parallel slice this rank stores.
    """
    metadata = get_global_expert_location_metadata()
    if metadata is None or not layer.uses_expert_location:
        physical = [expert_id]
    else:
        physical = metadata.logical_to_all_physical(layer.layer_id, expert_id)
        if expert_id < metadata.num_logical_experts:
            physical = layer._local_routed_expert_ids(physical)
    local = (layer._map_global_expert_id_to_local_expert_id(p) for p in physical)
    return [i for i in local if 0 <= i < layer.num_local_experts]


class MoeWNA16Method(FusedMoEMethodBase):
    """Linear method for MOE WNA16 (W8A16/W4A16) quantization.

    Args:
        quant_config: The MOE WNA16 (W8A16/W4A16) quantization config.
    """

    def __init__(self, quant_config: MoeWNA16Config):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        layer.quant_config = self.quant_config
        bit8_pack_factor = self.quant_config.bit8_pack_factor
        group_size = self.quant_config.group_size
        group_size_div_factor = 1

        # make intermediate_size and hidden_size diviable by group_size
        # we reduce the group size to ensure that
        # and we would repeat the loaded_weight later
        while intermediate_size_per_partition % group_size or hidden_size % group_size:
            group_size = group_size // 2
            group_size_div_factor *= 2
            assert group_size >= 32
        layer.group_size = group_size
        layer.group_size_div_factor = group_size_div_factor

        strategy = FusedMoeWeightScaleSupported.GROUP.value
        extra_weight_attrs.update({"quant_method": strategy, "is_transposed": False})

        assert "weight_loader" in extra_weight_attrs
        weight_loader = extra_weight_attrs["weight_loader"]
        wrapped_weight_loader = MoeWNA16Method.get_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = wrapped_weight_loader

        # Fused gate_up_proj (column parallel)
        w13_qweight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // bit8_pack_factor,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_qweight", w13_qweight)
        set_weight_attrs(w13_qweight, extra_weight_attrs)

        # down_proj (row parallel)
        w2_qweight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // bit8_pack_factor,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_qweight", w2_qweight)
        set_weight_attrs(w2_qweight, extra_weight_attrs)

        w13_scales = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // group_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_scales", w13_scales)
        set_weight_attrs(w13_scales, extra_weight_attrs)

        w2_scales = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // group_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_scales", w2_scales)
        set_weight_attrs(w2_scales, extra_weight_attrs)

        if self.quant_config.has_zp:
            w13_qzeros = torch.nn.Parameter(
                torch.zeros(
                    num_experts,
                    2 * intermediate_size_per_partition // bit8_pack_factor,
                    hidden_size // group_size,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_qzeros", w13_qzeros)
            set_weight_attrs(w13_qzeros, extra_weight_attrs)

            w2_qzeros = torch.nn.Parameter(
                torch.zeros(
                    num_experts,
                    hidden_size // bit8_pack_factor,
                    intermediate_size_per_partition // group_size,
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_qzeros", w2_qzeros)
            set_weight_attrs(w2_qzeros, extra_weight_attrs)

        if self.quant_config.linear_quant_method == "gptq":
            # some param are unused, but we need to init them in order to
            # load weights
            invalid_param_keys = ["w13_g_idx", "w2_g_idx"]
            if not self.quant_config.has_zp:
                invalid_param_keys += ["w13_qzeros", "w2_qzeros"]
            for key in invalid_param_keys:
                param = torch.nn.Parameter(
                    torch.empty((0,), dtype=torch.int32), requires_grad=False
                )
                layer.register_parameter(key, param)
                set_weight_attrs(param, extra_weight_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)

    def _use_xpu_int4_kernel(self, layer: torch.nn.Module) -> bool:
        config = self.moe_runner_config
        return (
            is_xpu()
            and self.quant_config.weight_bits == 4
            and layer.group_size in (32, 64, 128, 256)
            and not get_moe_runner_backend().is_triton()
            and config.is_gated
            and not config.apply_router_weight_on_input
            and not config.no_combine
            and config.gemm1_alpha is None
            and config.gemm1_beta is None
            and config.gemm1_clamp_limit is None
            and config.swiglu_limit is None
            and (config.top_k or 0) <= 16
            and not get_lora().enable_lora
            and not get_lora().lora_paths
            and not get_exec().moe.enable_paged_experts
            and not get_exec().moe.enable_eplb
            and _xpu_int4_moe_kernel_supported()
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not is_xpu():
            return
        if not hasattr(layer, "_xpu_int4_native"):
            layer._xpu_int4_native = self._use_xpu_int4_kernel(layer)
        if not layer._xpu_int4_native:
            return
        if self.quant_config.has_zp:
            for name, scales in (("w13", layer.w13_scales), ("w2", layer.w2_scales)):
                qzeros = getattr(layer, f"{name}_qzeros")
                zeros = torch.stack([qzeros & 0xF, qzeros >> 4], dim=2)
                zeros = zeros.reshape(scales.shape).to(scales.dtype)
                buffer = getattr(layer, f"{name}_xpu_zp", None)
                if buffer is None:
                    layer.register_buffer(f"{name}_xpu_zp", zeros)
                else:
                    buffer.copy_(zeros)
        elif not getattr(layer, "_xpu_int4_repacked", False):
            layer.w13_qweight.data ^= 0x88
            layer.w2_qweight.data ^= 0x88
            layer._xpu_int4_repacked = True

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_xpu_int4_repacked", False):
            layer.w13_qweight.data ^= 0x88
            layer.w2_qweight.data ^= 0x88
            layer._xpu_int4_repacked = False

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        if getattr(layer, "_xpu_int4_repacked", False):
            raise RuntimeError(
                "MoE int4 weights are repacked for the XPU native kernel and "
                "cannot run on the Triton kernel"
            )
        weight_bits = self.quant_config.weight_bits
        has_zp = self.quant_config.has_zp
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_qweight,
            w2_weight=layer.w2_qweight,
            use_int4_w4a16=weight_bits == 4,
            use_int8_w8a16=weight_bits == 8,
            w13_scale=layer.w13_scales,
            w2_scale=layer.w2_scales,
            w13_zp=layer.w13_qzeros if has_zp else None,
            w2_zp=layer.w2_qzeros if has_zp else None,
            block_shape=[0, layer.group_size],
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        if getattr(layer, "_xpu_int4_native", False):
            from sgl_kernel import fused_experts

            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

            if dispatch_output.hidden_states.shape[0] == 0:
                return StandardCombineInput(
                    hidden_states=torch.empty_like(dispatch_output.hidden_states)
                )
            from sglang.srt.layers.moe.utils import route_dropped_experts_to_local

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights, topk_ids=topk_ids
            )
            has_zp = self.quant_config.has_zp
            output = fused_experts(
                dispatch_output.hidden_states.contiguous(),
                layer.w13_qweight,
                layer.w2_qweight,
                topk_weights,
                topk_ids,
                use_int4_w4a16=True,
                w1_scale=layer.w13_scales,
                w2_scale=layer.w2_scales,
                w1_zp=layer.w13_xpu_zp if has_zp else None,
                w2_zp=layer.w2_xpu_zp if has_zp else None,
                routed_scaling_factor=self.moe_runner_config.routed_scaling_factor,
            )
            return StandardCombineInput(hidden_states=output)

        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)

    @staticmethod
    def get_weight_loader(layer, weight_loader):

        def convert_awq_tensor(tensor, tensor_type):
            # convert awq qweight/qzeros to a standard format (assume int4)
            # qweight: (k, n // pack_factor_bit32) -> (n, k // pack_factor_bit8)
            # qzeros: (k // group_size, n // pack_factor_bit32) ->
            #         (n // pack_factor_bit8, k // group_size)
            # pack_factor_bit32 = 32 // weight_bits
            # pack_factor_bit8 = 8 // weight_bits

            # 0. suppose origin shape (a, b), dtype int32
            # 1. convert to uint8, shape (a, b) -> (a, 4 * b)
            size0 = tensor.size(0)
            tensor = tensor.view(torch.uint8)

            # 2. unpack to uint4 (only when weight_bits == 4)
            #    shape (a, 4 * b) -> (a, 4 * b, 2)
            shifter = torch.tensor([0, 4], dtype=torch.uint8, device=tensor.device)
            tensor = (tensor[:, :, None] >> shifter) & 0xF

            # 3. change order, see
            # https://github.com/casper-hansen/AutoAWQ/blob/v0.2.8/awq/utils/quant_utils.py
            # shape -> (a, 4 * b * pack_factor_bit8)
            reverse_awq_pack_order = [0, 4, 1, 5, 2, 6, 3, 7]
            tensor = tensor.view(-1, 8)[:, reverse_awq_pack_order]
            tensor = tensor.view(size0, -1)

            # 4. transpose, shape -> (4 * b * pack_factor_bit8, a)
            tensor = tensor.T.contiguous()

            # 5. repack (only when weight_bits == 4)
            # qweight shape -> (4 * b * pack_factor_bit8, a // pack_factor_bit8)
            # qzeros shape -> (4 * b, a)

            if tensor_type == "qweight":
                tensor = tensor[:, 1::2] * 16 + tensor[:, ::2]
            elif tensor_type == "qzeros":
                tensor = tensor[1::2, :] * 16 + tensor[::2, :]
            return tensor

        def convert_gptq_int4_qzeros(tensor, offset):
            tensor = tensor.view(torch.uint8)
            shifter = torch.tensor([0, 4], dtype=torch.uint8, device=tensor.device)
            tensor = (tensor[:, :, None] >> shifter) & 0xF
            tensor = (tensor + offset) & 0xF
            tensor = tensor[:, :, 0] + tensor[:, :, 1] * 16
            return tensor

        def moe_wna16_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
        ):
            if "g_idx" in weight_name:
                return
            if not layer.quant_config.has_zp and "qzeros" in weight_name:
                return

            tp_group = get_parallel().tp_group
            device = tp_group.device
            # The qzeros are split into moe_tp_size shards, one per MoE-TP rank.
            moe_tp_rank = layer.moe_tp_rank
            loaded_weight = loaded_weight.to(device)
            shard_size = layer.intermediate_size_per_partition

            # convert gptq and awq weight to a standard format
            if layer.quant_config.linear_quant_method == "awq":
                assert layer.quant_config.weight_bits == 4
                if "weight" in weight_name:
                    loaded_weight = convert_awq_tensor(loaded_weight, "qweight")
                elif "zeros" in weight_name:
                    loaded_weight = convert_awq_tensor(loaded_weight, "qzeros")
                else:
                    loaded_weight = loaded_weight.T
            elif layer.quant_config.linear_quant_method == "gptq":
                assert layer.quant_config.weight_bits in [4, 8]
                if "weight" in weight_name:
                    loaded_weight = loaded_weight.T.contiguous().view(torch.uint8)
                elif "zeros" in weight_name:
                    # add 1 to gptq qzeros to align with awq
                    loaded_weight = loaded_weight.view(torch.uint8)
                    full_config = getattr(layer.quant_config, "full_config", None) or {}
                    offset = int(full_config.get("checkpoint_format") != "gptq_v2")
                    if layer.quant_config.weight_bits == 4:
                        loaded_weight = convert_gptq_int4_qzeros(
                            loaded_weight, offset
                        ).T
                    else:
                        loaded_weight = loaded_weight.T + offset
                else:
                    loaded_weight = loaded_weight.T

            # repeat the qzeros/scales to fit new group size
            if (
                layer.group_size_div_factor > 1
                and "qzeros" in weight_name
                or "scales" in weight_name
            ):
                loaded_weight = loaded_weight.repeat_interleave(
                    layer.group_size_div_factor, 1
                )

            if "w13_qzeros" in weight_name:
                tensor = loaded_weight.view(
                    layer.moe_tp_size, -1, loaded_weight.size(1)
                )[moe_tp_rank]
                rows = shard_size * layer.quant_config.weight_bits // 8
                for local_expert_id in _local_expert_ids(layer, expert_id):
                    if shard_id == "w1":
                        param.data[local_expert_id, :rows] = tensor
                    else:
                        param.data[local_expert_id, rows:] = tensor
            elif "w2_qzeros" in weight_name:
                tensor = loaded_weight.view(
                    loaded_weight.size(0), layer.moe_tp_size, -1
                )[:, moe_tp_rank]
                for local_expert_id in _local_expert_ids(layer, expert_id):
                    param.data[local_expert_id] = tensor
            else:
                if "qweight" in weight_name and getattr(
                    layer, "_xpu_int4_repacked", False
                ):
                    loaded_weight = loaded_weight ^ 0x88
                weight_loader(param, loaded_weight, weight_name, shard_id, expert_id)

        return moe_wna16_weight_loader
