from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import torch
from torch.nn.parameter import Parameter

from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.parameter import ChannelQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import register_w8a8_moe_weights
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_host_cpu_arm64,
    is_sail,
    use_intel_amx_backend,
)
from sglang.srt.utils.patch_torch import register_fake_if_exists

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

_is_cuda = is_cuda()
_is_sail = is_sail()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_cpu_arm64 = is_host_cpu_arm64()

if _is_cuda:
    from sgl_kernel import int8_scaled_mm

    @register_fake_if_exists("sgl_kernel::int8_scaled_mm")
    def _int8_scaled_mm_abstract(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias=None,
    ):
        M = mat_a.shape[-2]
        N = mat_b.shape[-1]
        return mat_a.new_empty((M, N), dtype=out_dtype)


logger = logging.getLogger(__name__)

_ONLINE_INT8_UPDATE_UNSUPPORTED_ERROR = (
    "Online weight updates are not supported with online INT8 quantization: "
    "reloading BF16 weights into quantized layers would leave the INT8 weight "
    "bytes and their channel scales inconsistent. Restart the engine with the "
    "new checkpoint."
)


def quantize_weight_to_int8_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D dense weight to symmetric per-output-channel INT8.

    Returns ``(weight_int8, scale)``: ``weight_int8`` is the transposed
    ``(input, output)`` int8 view that CUTLASS ``int8_scaled_mm`` consumes as
    its column-major B operand, and ``scale`` is fp32 of shape ``(output, 1)``.
    Zero output channels get a finite scale floor so they stay zero, not NaN.
    """
    weight_fp32 = weight.float()
    amax = weight_fp32.abs().amax(dim=1, keepdim=True)
    scale = (amax / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
    weight_int8 = torch.round(weight_fp32 / scale).clamp_(-127, 127).to(torch.int8).t()
    return weight_int8, scale


class W8A8Int8Config(QuantizationConfig):
    """Config class for W8A8 Quantization.

    - Weight: static, per-channel, symmetric
    - Activation: dynamic, per-token, symmetric
    """

    def __init__(self, quant_config: Dict[str, Any] = {}):
        super().__init__()
        self.quant_description = quant_config
        self.is_dynamic = quant_config.get("is_dynamic", False)
        ignore = cast(List[str], quant_config.get("ignore", []))
        self.ignore = ignore if ignore is not None else []
        packed_modules_mapping = quant_config.get("packed_modules_mapping", {})
        self.packed_modules_mapping = (
            packed_modules_mapping if packed_modules_mapping is not None else {}
        )

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_name(self) -> str:
        return "w8a8_int8"

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        filenames = []
        return filenames

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> W8A8Int8Config:
        return cls(config)

    def can_fuse_shared_expert(self) -> bool:
        if not _is_sail or not self.ignore:
            return True
        from sglang.srt.runtime_context import process_model_config

        # NextN can have its own exclusions beyond the last target layer.
        config = process_model_config().hf_text_config
        depth = config.num_hidden_layers + (
            getattr(config, "num_nextn_predict_layers", None) or 0
        )
        return not any(
            should_ignore_layer(
                f"model.layers.{i}.mlp.shared_experts{suffix}", ignore=self.ignore
            )
            for i in range(depth)
            for suffix in ("", ".gate_proj", ".up_proj", ".gate_up_proj", ".down_proj")
        )

    def apply_weight_name_mapper(self, hf_to_sglang_mapper):
        if _is_sail:
            from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import (
                remap_exclusions,
            )

            remap_exclusions(self, hf_to_sglang_mapper)

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if should_ignore_layer(
            prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            return UnquantizedLinearMethod()
        if isinstance(layer, LinearBase):
            return W8A8Int8LinearMethod(self)
        elif isinstance(layer, FusedMoE):
            if _is_sail:
                from sglang.srt.hardware_backend.sail.quantization.moe import (
                    make_int8_moe_method,
                )

                return make_int8_moe_method(self)
            return W8A8Int8MoEMethod(self)
        return None

    def get_scaled_act_names(self) -> List[str]:
        return []


class W8A8Int8OnlineConfig(W8A8Int8Config):
    """Online W8A8 INT8 for dense linears of a BF16 checkpoint.

    Weights are loaded in the checkpoint dtype and quantized once after
    loading to symmetric per-output-channel INT8; activations use the existing
    dynamic per-token INT8 path with CUTLASS ``int8_scaled_mm``. This gives
    pre-SM89 GPUs (where checkpoint FP8 has no tensor-core path) an INT8
    tensor-core dense path without an offline quantization step. MoE expert
    layers are rejected.
    """

    @classmethod
    def get_name(cls) -> str:
        return "w8a8_int8_online"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16]

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if not _is_cuda:
                raise ValueError(
                    "w8a8_int8_online requires a CUDA device with the "
                    "sgl_kernel int8_scaled_mm kernel."
                )
            return W8A8Int8OnlineLinearMethod(self)
        if isinstance(layer, FusedMoE):
            raise ValueError(
                "w8a8_int8_online only quantizes dense linear layers; "
                "routed-expert layers are not supported."
            )
        return None


class W8A8Int8LinearMethod(LinearMethodBase):
    def __init__(self, quantization_config: W8A8Int8Config):
        self.quantization_config = quantization_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu:
            if _is_cpu_amx_available:
                _amx_process_weight_after_loading(layer, ["weight"])
            elif _is_cpu_arm64:
                layer.weight = Parameter(layer.weight.data, requires_grad=False)
            else:
                assert False, "W8A8Int8LinearMethod on CPU only works on AMX or Arm64"
        else:
            layer.weight = Parameter(layer.weight.t(), requires_grad=False)
        layer.weight_scale = Parameter(layer.weight_scale.data, requires_grad=False)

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

        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes), input_size_per_partition, dtype=torch.int8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ChannelQuantScaleParameter(
            data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        if use_intel_amx_backend(layer) or _is_cpu_arm64:
            return torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
                x,
                layer.weight,
                layer.weight_scale,
                bias,
                x.dtype,
                True,  # is_vnni
            )
        x_q, x_scale = per_token_quant_int8(x)

        x_q_2d = x_q.view(-1, x_q.shape[-1])
        x_scale_2d = x_scale.view(-1, x_scale.shape[-1])
        output_shape = [*x_q.shape[:-1], layer.weight.shape[1]]

        if (
            _is_sail
            and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
            and envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
            and bias is None
        ):
            from sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops import (
                gemm_nt_i8i8bf16,
            )

            out = torch.empty(
                (x_q_2d.shape[0], layer.weight.shape[1]),
                dtype=torch.bfloat16,
                device=x_q.device,
            )
            gemm_nt_i8i8bf16(
                x_q_2d, x_scale_2d, layer.weight.t(), layer.weight_scale, out
            )
            return out.to(x.dtype).view(output_shape)

        output = int8_scaled_mm(
            x_q_2d,
            layer.weight,
            x_scale_2d,
            layer.weight_scale,
            out_dtype=x.dtype,
            bias=bias,
        )

        return output.view(output_shape)


class W8A8Int8OnlineLinearMethod(W8A8Int8LinearMethod):
    """Load the checkpoint dtype, then quantize the dense weight to INT8.

    The parameter layout after ``process_weights_after_loading`` matches
    ``W8A8Int8LinearMethod`` so ``apply`` is reused unchanged.
    """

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
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        if weight.dtype == torch.int8:
            return
        weight_int8, weight_scale = quantize_weight_to_int8_per_channel(weight)
        layer.weight = Parameter(weight_int8, requires_grad=False)
        layer.weight_scale = Parameter(weight_scale, requires_grad=False)
        layer._derived_weight_cache_error = _ONLINE_INT8_UPDATE_UNSUPPORTED_ERROR


class W8A8Int8MoEMethod(FusedMoEMethodBase):
    """MoE method for INT8.
    Supports loading INT8 checkpoints with static weight scale and
    dynamic/static activation scale.
    Also supports loading quantized FP16/BF16 model checkpoints with dynamic
    activation scaling. The weight scaling factor will be initialized after
    the model weights are loaded.
    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config: W8A8Int8Config):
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
        # WEIGHTS
        register_w8a8_moe_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            torch.int8,
            extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
        else:
            layer.w13_weight = Parameter(layer.w13_weight, requires_grad=False)
            layer.w2_weight = Parameter(layer.w2_weight, requires_grad=False)
        layer.w13_weight_scale = Parameter(
            layer.w13_weight_scale.data, requires_grad=False
        )
        layer.w2_weight_scale = Parameter(
            layer.w2_weight_scale.data, requires_grad=False
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        # Other platforms keep the existing Triton INT8 path; SAIL DeepEP must use
        # a compatible runner, and the SAIL package owns that choice.
        moe_runner_backend = MoeRunnerBackend.TRITON
        if _is_sail:
            from sglang.srt.hardware_backend.sail.quantization.int8_moe_runner import (
                select_int8_moe_runner_backend,
            )

            moe_runner_backend = select_int8_moe_runner_backend()
        self.runner = MoeRunner(moe_runner_backend, moe_runner_config)

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            use_int8_w8a8=True,
            per_channel_quant=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> torch.Tensor:
        from sglang.srt.layers.moe.token_dispatcher import (
            DispatchOutputChecker,
            StandardCombineInput,
        )

        x = dispatch_output.hidden_states
        # SAIL's DeepEP INT8 dispatch carries the routing tensors on the dispatch
        # output itself instead of a TopKOutput.
        if _is_sail and DispatchOutputChecker.format_is_deepep(dispatch_output):
            topk_output = (dispatch_output.topk_weights, dispatch_output.topk_ids)
        else:
            topk_output = dispatch_output.topk_output

        if use_intel_amx_backend(layer) or _is_cpu_arm64:
            from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

            topk_weights, topk_ids, _ = topk_output
            topk_ids = topk_ids.int()
            x, topk_weights = apply_topk_weights_cpu(
                self.moe_runner_config.apply_router_weight_on_input, topk_weights, x
            )
            output = torch.ops.sgl_kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                False,  # inplace See [Note] inplace should be False in fused_experts.
                CPUQuantMethod.INT8_W8A8,
                layer.w13_weight_scale,  # w1_scale
                layer.w2_weight_scale,  # w2_scale
                None,  # w1_zp
                None,  # w2_zp
                None,  # block_size
                None,  # w1 bias
                None,  # w3 bias
                None,  # alpha
                None,  # limit
                True,  # is_vnni
                self.moe_runner_config.activation,  # activation
            )
            return StandardCombineInput(hidden_states=output)

        if self.runner.runner_backend.is_deep_gemm():
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            quant_info = DeepGemmMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                use_int8=True,
                per_channel_quant=True,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                block_shape=None,
            )
        else:
            quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)
