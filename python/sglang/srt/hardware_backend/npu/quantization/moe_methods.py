from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, npu_format_cast
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

import logging

from sglang.srt.hardware_backend.npu.moe import standard_dispatch as ascend_dispatch
from sglang.srt.hardware_backend.npu.moe.matmul import (
    GroupedMatmul,
    GroupedMatmulSwigluQuant,
)
from sglang.srt.hardware_backend.npu.moe.mega_moe import (
    prepare_mega_moe_arch22_weights,
    release_mega_moe_stacked_weight,
)
from sglang.srt.hardware_backend.npu.moe.quant import HiddenStatesDynamicQuant
from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
    _get_float4_e2m1fn_x2_dtype,
    _require_e8m0_dtype,
)
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    prepare_mxfp4_moe_weight,
    prepare_w4a8_mxfp_weight,
)
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators import activation as npu_activation_ops
    from sgl_kernel_npu.operators import quant as npu_quant_ops

logger = logging.getLogger(__name__)


_DEFAULT_DYNAMIC_QUANT = object()


def _pair_pack_mxfp_act_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack MXFP activation scales from ``[M, K/32]`` to Ascend 950 GMM layout."""
    if scale.ndim != 2:
        return scale
    if scale.shape[-1] % 2 != 0:
        raise ValueError(f"Invalid MXFP per-token scale shape: {tuple(scale.shape)}")
    return scale.reshape(scale.shape[0], scale.shape[1] // 2, 2)


def w4a8_mxfp_gmm(
    *,
    input: torch.Tensor,
    input_scale: Optional[torch.Tensor],
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_list_type: int,
    group_list: torch.Tensor,
    output_dtype: torch.dtype,
    scale_alg=None,
    dynamic_quant_kwargs: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Run the shared Ascend 950 FP4-weight × FP8-activation grouped matmul."""
    group_list = group_list.to(torch.int64)
    if input_scale is None:
        if dynamic_quant_kwargs is None:
            dynamic_quant_kwargs = {
                "axis": 1,
                "round_mode": "rint",
                "dst_type": torch.float8_e4m3fn,
                "block_size": 32,
                "scale_alg": scale_alg,
            }
        x, x_scale = npu_quant_ops.dynamic_mx_quant(input, **dynamic_quant_kwargs)
    else:
        x, x_scale = input, input_scale

    return torch.ops.npu.npu_grouped_matmul(
        [x],
        [weight],
        scale=None,
        antiquant_scale=[weight_scale],
        scale_dtype=None,
        per_token_scale=[_pair_pack_mxfp_act_scale(x_scale)],
        split_item=2,
        group_type=0,
        group_list=group_list,
        group_list_type=group_list_type,
        output_dtype=output_dtype,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=_get_float4_e2m1fn_x2_dtype(),
        per_token_scale_dtype=_require_e8m0_dtype(),
    )[0]


# DEPRECATED METHOD
# TODO: Remove in future realeses
def fused_moe_npu(
    x,
    w1,
    w2,
    topk_output,
    moe_runner_config,
):
    logger.warning_once(
        f"The fused_moe_npu method deprecated and will be removed in future releases"
    )
    topk_weights, topk_ids, _ = topk_output
    original_dtype = x.dtype
    num_tokens = x.shape[0]
    topk_weights = topk_weights.to(x.dtype)
    topk_ids = topk_ids.to(torch.int32)
    num_experts = w1.shape[0]
    top_k = topk_weights.shape[-1]
    row_idx_len = num_tokens * top_k
    row_idx = (
        torch.arange(0, row_idx_len, dtype=torch.int32, device=topk_weights.device)
        .view(top_k, -1)
        .permute(1, 0)
        .contiguous()
    )

    hidden_states, expanded_row_idx, expanded_expert_idx = (
        torch.ops.npu.npu_moe_init_routing(
            x, row_idx=row_idx, expert_idx=topk_ids, active_num=num_tokens
        )
    )

    expert_tokens = torch.ops.npu.npu_moe_compute_expert_tokens(
        expanded_expert_idx, num_experts
    )

    expert_tokens = expert_tokens.to(torch.int64)

    # gmm1: gate_up_proj
    hidden_states = torch.ops.npu.npu_grouped_matmul(
        x=[hidden_states],
        weight=[w1.permute(0, 2, 1)],
        bias=None,
        split_item=2,
        group_list_type=0,
        group_type=0,
        group_list=expert_tokens,
        output_dtype=original_dtype,
    )[0]

    # act_fn:
    if moe_runner_config.activation == "silu":
        hidden_states = npu_activation_ops.swiglu(hidden_states)
    else:
        from sglang.srt.layers.activation import GeluAndMul

        hidden_states = GeluAndMul()(hidden_states)

    # gmm2: down_proj
    hidden_states = torch.ops.npu.npu_grouped_matmul(
        x=[hidden_states],
        weight=[w2.permute(0, 2, 1)],
        bias=None,
        split_item=2,
        group_list_type=0,
        group_type=0,
        group_list=expert_tokens,
        output_dtype=original_dtype,
    )[0]

    final_hidden_states = torch.ops.npu.npu_moe_finalize_routing(
        hidden_states,
        skip1=None,
        skip2=None,
        bias=None,
        scales=topk_weights,
        expanded_src_to_dst_row=expanded_row_idx,
        export_for_source_row=topk_ids,
    )
    return final_hidden_states


class _NPUMoEMethodBase(FusedMoEMethodBase):
    """Base class for NPU MoE methods with common helpers."""

    def __init__(
        self,
        quant_config: Optional["QuantizationConfig"] = None,
    ):
        super().__init__()
        self.quant_config = quant_config

    def restore_weights_before_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        """No-op for quantized kernels.

        Only ``NPUUnquantMoEMethod`` needs to restore the ND format tag;
        quantized variants (W4A8, W4A4, Int8, etc.) either re-quantize from
        BF16 on every reload or do not use FRACTAL_NZ, so there is nothing
        to undo here.
        """
        return

    @staticmethod
    def _set_moe_dispatch_dtype(layer: torch.nn.Module, dtype) -> None:
        """Record the dtype each path must hand to the Ascend grouped matmuls.

        The no-A2A path keeps it on the layer: ``npu_moe_init_routing_v2``'s
        ``quant_mode`` is chosen there, because the Ascend routing is no longer
        a dispatcher of its own. Transport dispatchers that pick their own wire
        format from the same value (DeepEP, Ascend Ops, PPLX, MORI) still get it
        through ``set_quant_config``, which is the interface they had before the
        routing moved out.
        """
        ascend_dispatch.set_dispatch_dtype(layer, dtype)
        dispatcher = getattr(layer, "dispatcher", None)
        if dispatcher is not None and hasattr(dispatcher, "set_quant_config"):
            dispatcher.set_quant_config({"dispatcher_output_dtype": dtype})

    @staticmethod
    def _validate_weight_prefix(layer: torch.nn.Module, weight_prefix: str) -> None:
        """Ensure the required attributes exist on the layer for the given prefix."""
        required = [f"{weight_prefix}_weight"]
        for attr in required:
            if not hasattr(layer, attr):
                raise AttributeError(
                    f"Layer {layer} is missing required attribute '{attr}' for "
                    f"weight_prefix='{weight_prefix}'"
                )

    @staticmethod
    def _get_bias_args(
        quant_info: "AscendQuantInfo", weight_prefix: str
    ) -> Dict[str, Any]:
        bias = getattr(quant_info, f"{weight_prefix}_scale_bias", None)
        if bias is None:
            bias = getattr(quant_info, f"{weight_prefix}_weight_bias", None)
        return {"bias": [bias]} if bias is not None else {}

    @staticmethod
    def _quantize_weight_online(
        weight: torch.Tensor, fp4_dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize FP16/BF16 experts; activation policies remain independent."""
        if weight.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"Online MXFP4 loading requires FP16/BF16 weights, got {weight.dtype}."
            )
        if not weight.is_npu:
            weight = weight.to(f"npu:{torch.npu.current_device()}")
        return npu_quant_ops.dynamic_mx_quant(
            weight,
            dst_type=fp4_dtype,
            round_mode="rint",
            scale_alg=2,
            dst_type_max=7.25,
        )

    def _fused_gmm1_swiglu_mx(
        self,
        quant_info,
        hidden_states,
        expert_tokens,
        pertoken_scale,
        group_list_type,
        *,
        weight_dtype,
        act_dtype,
        x_dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer(hidden_states)
        e8m0_dtype = _require_e8m0_dtype()
        return self.fused_matmul.forward(
            quant_info,
            "w13",
            hidden_states,
            expert_tokens.to(torch.int64),
            group_list_type=group_list_type,
            transposed=True,
            weight_scale=[quant_info.w13_weight_scale],
            x_scale=pertoken_scale,
            dequant_mode=2,
            quant_mode=2,
            dequant_dtype=torch.float32,
            quant_dtype=act_dtype,
            x_dtype=x_dtype,
            weight_dtype=weight_dtype,
            weight_scale_dtype=e8m0_dtype,
            x_scale_dtype=e8m0_dtype,
        )


# ---------------------------------------------------------------------------
#  NPUW4A8MXFP4MoEMethod
# ---------------------------------------------------------------------------
class NPUW4A8MXFP4MoEMethod(_NPUMoEMethodBase):
    """Shared W4A8 MXFP kernels for online and ModelSlim MoE weights."""

    # Dispatch wire format required by the W4A8 MXFP GMMs: low-latency
    # dispatch quantizes activations to MXFP8 (E8M0 block scales); normal
    # dispatch stays BF16 because Ascend 950 MXFP8 normal dispatch is intranode-only,
    # which also preserves multi-node prefill when ``deepep-mode=auto``.
    DISPATCHER_QUANT_CONFIG = {
        "normal_dispatcher_output_dtype": "bf16",
        "low_latency_dispatcher_output_dtype": "mxfp8",
    }

    def __init__(
        self,
        dynamic_quant_kwargs=_DEFAULT_DYNAMIC_QUANT,
        *,
        weight_prefix: Optional[str] = None,
    ):
        super().__init__(quant_config=None)
        self.dynamic_quant_kwargs = dynamic_quant_kwargs
        # Fused gmm1 (matmul + swiglu + requant in one aclnn kernel). The v2 op
        # accepts FP4 weights via weight_scale/weight_dtype — verified on Ascend 950
        # (llm/probe_mxfp4_gmm_swiglu_quant.py: same numerics as the unfused
        # chain modulo the output fp8 requant, which the unfused chain also
        # applies before gmm2).
        self.use_fused_gmm1 = weight_prefix != "w2"
        self.fused_matmul = GroupedMatmulSwigluQuant() if self.use_fused_gmm1 else None
        self.hidden_states_quantizer = HiddenStatesDynamicQuant(
            quant_dtype=torch.float8_e4m3fn
        )

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        weight = getattr(layer, f"{weight_prefix}_weight")
        if weight.dtype in (torch.float16, torch.bfloat16):
            fp4_dtype = _get_float4_e2m1fn_x2_dtype()
            if fp4_dtype is None:
                raise RuntimeError("NPU W4A8 MXFP MoE requires float4 support.")
            packed, block_scale = self._quantize_weight_online(weight.data, fp4_dtype)
            # Normalize online [E, N, K/64, 2] scales to the checkpoint layout.
            if block_scale.dim() == 4:
                block_scale = block_scale.flatten(-2)
            weight = Parameter(packed, requires_grad=False)
            layer.register_parameter(f"{weight_prefix}_weight", weight)
            layer.register_parameter(
                f"{weight_prefix}_weight_scale",
                Parameter(block_scale, requires_grad=False),
            )

        weight_scale = getattr(layer, f"{weight_prefix}_weight_scale")
        weight.data, weight_scale.data = prepare_w4a8_mxfp_weight(
            weight.data, weight_scale.data
        )
        if weight_prefix == "w13" and hasattr(layer, "dispatcher"):
            layer.dispatcher.set_quant_config(dict(self.DISPATCHER_QUANT_CONFIG))

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type: int,
    ) -> torch.Tensor:
        if pertoken_scale is not None:
            pertoken_scale = pertoken_scale.reshape(
                hidden_states.shape[0], hidden_states.shape[1] // 64, 2
            )

        dynamic_quant_kwargs = self.dynamic_quant_kwargs
        if dynamic_quant_kwargs is _DEFAULT_DYNAMIC_QUANT:
            dynamic_quant_kwargs = {"dst_type": torch.float8_e4m3fn}

        return w4a8_mxfp_gmm(
            input=hidden_states,
            input_scale=pertoken_scale,
            weight=getattr(quant_info, f"{weight_prefix}_weight"),
            weight_scale=getattr(quant_info, f"{weight_prefix}_weight_scale"),
            group_list_type=group_list_type,
            group_list=expert_tokens,
            output_dtype=output_dtype,
            dynamic_quant_kwargs=dynamic_quant_kwargs,
        )

    def apply_fused_gmm1_swiglu(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        group_list_type,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """gmm1 + swiglu + requant in one kernel (fused MXFP4 path).

        Mirrors NPUMXFP8MoEMethod.apply_fused_gmm1_swiglu but passes the FP4
        weight dtype and the e8m0 weight_scale. Returns (e4m3 activations,
        e8m0 block scale) ready for the w2 gmm.

        The dispatcher hands over BF16 (see process_weights_after_loading), so
        pertoken_scale is normally None and the activation quant happens here.
        """
        fp4_dtype = _get_float4_e2m1fn_x2_dtype()
        if fp4_dtype is None:
            raise RuntimeError("NPU W4A8 MXFP MoE requires float4 support.")
        if pertoken_scale is not None:
            # Incoming MXFP8 scales may be flat or already pair-split.
            pertoken_scale = pertoken_scale.reshape(
                hidden_states.shape[0], hidden_states.shape[1] // 64, 2
            )
        return self._fused_gmm1_swiglu_mx(
            quant_info,
            hidden_states,
            expert_tokens,
            pertoken_scale,
            group_list_type,
            weight_dtype=fp4_dtype,
            act_dtype=torch.float8_e4m3fn,
            x_dtype=None,
        )


# ---------------------------------------------------------------------------
#  NPUW4A4MXFP4MoEMethod
# ---------------------------------------------------------------------------
class NPUW4A4MXFP4MoEMethod(_NPUMoEMethodBase):
    """Online and ModelSlim W4A4 MoE with single-level FP4 weights/activations.

    BF16/FP16 expert weights are quantized after loading; packed offline weights
    retain the existing layout-only preparation path.
    """

    def __init__(
        self, weight_prefix: Optional[str] = None, use_fused_gmm1: bool = False
    ):
        super().__init__(quant_config=None)
        self.matmul = GroupedMatmul()
        fp4_dtype = _get_float4_e2m1fn_x2_dtype()
        if fp4_dtype is None:
            raise RuntimeError("NPU W4A4 MXFP4 MoE requires float4 support.")
        self.hidden_states_quantizer = HiddenStatesDynamicQuant(
            quant_dtype=fp4_dtype,
            use_mx_quant=True,
        )
        self.use_fused_gmm1 = use_fused_gmm1 and weight_prefix != "w2"
        self.fused_matmul = GroupedMatmulSwigluQuant() if self.use_fused_gmm1 else None

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        # Only the ascend_ops dispatcher selects the MegaMoE weight layout.
        from sglang.srt.layers.moe.utils import AscendOpsConfig

        config = getattr(
            getattr(layer, "dispatcher", None), "moe_ascend_ops_config", None
        )
        fused = isinstance(config, AscendOpsConfig) and config.uses_fused_op
        customize_dtype = None
        if fused:
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            if (
                not is_npu_arch35()
                or config.prefill != "fused_op"
                or config.decode != "fused_op"
                or layer.moe_tp_size != 1
            ):
                raise ValueError(
                    "W4A4 MegaMoE requires Arch35, MoE TP=1, and fused_op "
                    "in both phases because its W2 layout differs from ordinary GMM"
                )
            if type(layer.w13_kernel) is not type(layer.w2_kernel):
                raise ValueError(
                    "Arch35 W4A4 MegaMoE requires homogeneous W13/W2 formats"
                )
            if any(
                getattr(layer, f"{weight_prefix}_{suffix}", None) is not None
                for suffix in (
                    "bias",
                    "weight_bias",
                    "scale_bias",
                    "weight_offset",
                    "weight_scale_second",
                )
            ):
                raise ValueError("W4A4 MegaMoE requires unbiased MXFP4 expert weights")
            if type(self.hidden_states_quantizer.quant_dtype) is not int:
                raise RuntimeError("W4A4 MegaMoE requires the torch_npu FP4 enum")
            # CANN consumes packed NZ for W13 and unpacked NZ for W2.
            if weight_prefix == "w2":
                customize_dtype = torch.float8_e4m3fn

        weight = getattr(layer, f"{weight_prefix}_weight")
        if weight.dtype != torch.uint8:
            # Only packed uint8 is an offline checkpoint, not arbitrary dtypes.
            packed, block_scale = self._quantize_weight_online(
                weight.data, self.hidden_states_quantizer.quant_dtype
            )
            if block_scale.dim() == 4:
                block_scale = block_scale.flatten(-2)
            weight = Parameter(packed, requires_grad=False)
            layer.register_parameter(f"{weight_prefix}_weight", weight)
            layer.register_parameter(
                f"{weight_prefix}_weight_scale",
                Parameter(block_scale, requires_grad=False),
            )

        weight_scale = getattr(layer, f"{weight_prefix}_weight_scale")
        prepared_weight, prepared_scale = prepare_mxfp4_moe_weight(
            weight.data, weight_scale.data, customize_dtype=customize_dtype
        )
        if fused:
            import torch_npu

            weight_format = torch_npu.get_npu_format(prepared_weight)
            expected_formats = (29, 50, 51) if weight_prefix == "w2" else (29,)
            if (
                int(getattr(weight_format, "value", weight_format))
                not in expected_formats
            ):
                raise RuntimeError(
                    f"W4A4 MegaMoE {weight_prefix} requires NZ format "
                    f"{expected_formats}, got {weight_format}"
                )
        weight.data, weight_scale.data = prepared_weight, prepared_scale

        # There is no FP4 dispatch path, including under DeepEP low latency.
        # Keep BF16 dispatch and quantize immediately before each GMM.
        if weight_prefix == "w13":
            self._set_moe_dispatch_dtype(layer, "bf16")

    def apply_fused_gmm1_swiglu(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        group_list_type,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return FP4 activations and paired block scales ready for GMM2."""
        fp4_dtype = self.hidden_states_quantizer.quant_dtype
        return self._fused_gmm1_swiglu_mx(
            quant_info,
            hidden_states,
            expert_tokens,
            pertoken_scale,
            group_list_type,
            weight_dtype=fp4_dtype,
            act_dtype=fp4_dtype,
            x_dtype=fp4_dtype,
        )

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type: int,
    ) -> torch.Tensor:
        fp4_dtype = self.hidden_states_quantizer.quant_dtype
        e8m0_dtype = _require_e8m0_dtype()

        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer(hidden_states)
        elif pertoken_scale.dim() == 2:
            # Fused GMM1 already returns the paired form; do not reshape it.
            pertoken_scale = pertoken_scale.reshape(
                hidden_states.shape[0], hidden_states.shape[1] // 32, 2
            )

        scale_args: Dict[str, Any] = {
            "scale": [getattr(quant_info, f"{weight_prefix}_weight_scale", None)],
            "scale_dtype": e8m0_dtype,
            "per_token_scale": [pertoken_scale],
            "per_token_scale_dtype": e8m0_dtype,
            "x_dtype": fp4_dtype,
            "weight_dtype": fp4_dtype,
        }
        scale_args.update(self._get_bias_args(quant_info, weight_prefix))
        return self.matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens.to(torch.int64),
            output_dtype,
            group_list_type=group_list_type,
            transposed=True,
            **scale_args,
        )


# ---------------------------------------------------------------------------
#  NPUW4A4Int4DynamicMoEMethod
# ---------------------------------------------------------------------------
class NPUW4A4Int4MoEMethod(_NPUMoEMethodBase):
    """W4A4 dynamic MoE – weights are int4, activations are int4."""

    def __init__(self):
        super().__init__(quant_config=None)
        self.matmul = GroupedMatmul()
        self.hidden_states_quantizer = HiddenStatesDynamicQuant(
            quant_dtype=torch.quint4x2
        )

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        # Process scale
        scale: torch.Tensor = getattr(layer, f"{weight_prefix}_weight_scale")
        scale_np = scale.data.cpu().contiguous().numpy()
        scale_np.dtype = np.uint32
        scale_uint64_tensor = torch.from_numpy(scale_np.astype(np.int64)).npu()
        processed_scale = torch.nn.Parameter(
            scale_uint64_tensor.squeeze(-1), requires_grad=False
        )
        setattr(layer, f"{weight_prefix}_weight_scale", processed_scale)

        # Process offset
        offset: Optional[torch.Tensor] = getattr(
            layer, f"{weight_prefix}_weight_offset", None
        )
        if offset is not None:
            processed_offset = torch.nn.Parameter(
                offset.data.squeeze(-1), requires_grad=False
            )
            setattr(layer, f"{weight_prefix}_weight_offset", processed_offset)

        # Process weight
        weight: torch.Tensor = getattr(layer, f"{weight_prefix}_weight")
        if not envs.SGLANG_NPU_W4A4_NEW_PACKING.get():
            weight.data = self._w4a4_pack_int4(weight.data)
        weight.data = weight.data.transpose(-2, -1).contiguous()
        weight.data = npu_format_cast(weight.data)
        weight.data = self._pack_to_int32(weight.data)

        # Set DeepEP dispatcher output dtype
        if weight_prefix == "w13":
            self._set_moe_dispatch_dtype(layer, "bf16")

    def _pack_int4(self, weight) -> torch.Tensor:
        """
        Pack int4 weight to int8 weight
        @param weight: torch.Tensor, int4 weight
        @return: torch.Tensor, int8 weight
        """
        weight = weight.to(torch.int8)
        e = 0  # number of experts
        if len(weight.shape) == 2:
            k, n = weight.shape
        elif len(weight.shape) == 3:
            e, k, n = weight.shape
        n_new = n // 2 + n % 2

        if n_new != n // 2:
            raise AssertionError("n dimension should be even")

        weight = weight.reshape(-1, 2)
        weight0 = weight[:, :1]
        weight1 = weight[:, 1:]

        weight1_4 = torch.bitwise_left_shift(weight1, 4)
        weight2_4 = weight0 & 0b00001111

        weight_add = torch.bitwise_or(weight1_4, weight2_4)
        if e == 0:
            weight_res = weight_add.reshape(k, n_new)
        else:
            weight_res = weight_add.reshape(e, k, n_new)
        return weight_res

    def _w4a4_pack_int4(self, save_quant_weight):
        """
        Pack int4 weight to int8 weight
        @param save_quant_weight: torch.Tensor, int4 weight
        @return: torch.Tensor, int8 weight
        """
        weight = save_quant_weight.transpose(-1, -2).contiguous()
        packed_weight_tensor = self._pack_int4(weight)
        packed_weight_tensor = packed_weight_tensor.transpose(-1, -2).contiguous()
        return packed_weight_tensor

    def _pack_to_int32(self, weight: torch.Tensor):
        # pack 4 int8(int4*2) to int32
        return weight.contiguous().view(torch.int32)

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: torch.Tensor,
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type,
    ) -> torch.Tensor:
        scale = getattr(quant_info, f"{weight_prefix}_weight_scale", None)
        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer.__call__(
                hidden_states
            )
        scale_args: Dict[str, Any] = {
            "scale": [scale],
            "per_token_scale": [pertoken_scale],
        }
        scale_args.update(self._get_bias_args(quant_info, weight_prefix))
        return self.matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens,
            output_dtype,
            group_list_type=group_list_type,
            transposed=True,
            **scale_args,
        )


class _NPUInt8MoEMethod(_NPUMoEMethodBase):
    def apply_fused_int8_gmm1_swiglu(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: Optional[torch.Tensor],
        pertoken_scale: Optional[torch.Tensor],
        group_list_type: int,
        swiglu_limit: float,
        fused_op: Callable,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Return requantized activations and scales, or None for an empty rank."""
        w4a8 = isinstance(self, NPUW4A8Int8MoEMethod)
        device = hidden_states.device
        if hidden_states.ndim != 2:
            raise RuntimeError(
                "grouped_matmul_swiglu_quant requires a 2D activation "
                f"tensor, got shape {tuple(hidden_states.shape)}"
            )
        if (
            expert_tokens is None
            or expert_tokens.ndim != 1
            or expert_tokens.device != device
            or expert_tokens.dtype != torch.int64
            or group_list_type not in (0, 1)
        ):
            raise RuntimeError(
                "grouped_matmul_swiglu_quant requires a 1D INT64 expert group list "
                f"on {device} and group_list_type 0 or 1, got {group_list_type=}"
            )

        weight = quant_info.w13_weight
        weight_scale = quant_info.w13_weight_scale
        if (
            weight.dtype != (torch.int32 if w4a8 else torch.int8)
            or weight.ndim != 3
            or weight.device != device
            or weight.storage_offset() != 0
            or not weight.is_contiguous()
            or weight_scale is None
            or weight_scale.device != device
        ):
            raise RuntimeError(
                "grouped_matmul_swiglu_quant requires contiguous 3D weights with "
                f"zero storage offset and matching scales on {device}. Expected "
                f"{'packed INT32' if w4a8 else 'INT8'} weights, got "
                f"{weight.dtype} {tuple(weight.shape)} on {weight.device}, "
                f"offset={weight.storage_offset()}, contiguous={weight.is_contiguous()}, "
                f"scale device={weight_scale.device if weight_scale is not None else None}"
            )

        experts, k, n = weight.shape
        if w4a8:
            n *= 8  # Eight INT4 weights per INT32.
        if (
            k != hidden_states.shape[1]
            or not 0 < k < (20000 if w4a8 else 65536)
            or k % (64 if w4a8 else 16) != 0
            or not 0 < n <= 10240
            or n % (64 if w4a8 else 32) != 0
            or not 0 < expert_tokens.numel() <= experts
        ):
            raise RuntimeError(
                "Unsupported grouped_matmul_swiglu_quant dimensions or alignment: "
                f"{k=}, {n=}, input width={hidden_states.shape[1]}, {experts=}, "
                f"group list length={expert_tokens.numel()}"
            )

        weight_format = torch.ops.npu.get_npu_format(weight)
        if weight_format != NPUACLFormat.ACL_FORMAT_FRACTAL_NZ:
            raise RuntimeError(
                "grouped_matmul_swiglu_quant requires FRACTAL_NZ weights, "
                f"got NPU format {weight_format}"
            )

        if quant_info.w13_weight_bias is not None:
            raise RuntimeError(
                "grouped_matmul_swiglu_quant does not support w13_weight_bias"
            )
        compensation = quant_info.w13_scale_bias
        fused_kwargs = {}
        if w4a8:
            if (
                compensation is None
                or weight_scale.dtype != torch.int64
                or weight_scale.ndim not in (2, 3)
                or weight_scale.shape[0] != experts
                or weight_scale.shape[-1] != n
            ):
                raise RuntimeError(
                    "W4A8 grouped_matmul_swiglu_quant requires w13_scale_bias and "
                    f"INT64 scales shaped [{experts}, {n}] or [{experts}, groups, {n}]. "
                    f"Got w13_scale_bias present={compensation is not None}, "
                    f"scales={weight_scale.dtype} {tuple(weight_scale.shape)}"
                )
            num_scale_groups = weight_scale.shape[1] if weight_scale.ndim == 3 else 1
            if (
                num_scale_groups == 0
                or k % (64 * num_scale_groups) != 0
                or compensation.shape != (experts, n)
                or compensation.dtype != torch.float32
                or compensation.device != device
            ):
                raise RuntimeError(
                    "W4A8 grouped_matmul_swiglu_quant requires K divisible by "
                    "64 * scale groups and FP32 compensation shaped [experts, N] "
                    f"on {device}. Got {k=}, groups={num_scale_groups}, "
                    f"compensation={compensation.dtype} {tuple(compensation.shape)} "
                    f"on {compensation.device}"
                )
            fused_kwargs["weight_assist_matrix"] = compensation
        elif (
            compensation is not None
            or weight_scale.shape != (experts, n)
            or weight_scale.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            raise RuntimeError(
                "W8A8 grouped_matmul_swiglu_quant requires FP16/BF16/FP32 "
                f"per-channel scales shaped [{experts}, {n}] and no compensation. "
                f"Got scales={weight_scale.dtype} {tuple(weight_scale.shape)}, "
                f"w13_scale_bias present={compensation is not None}"
            )

        rows = hidden_states.shape[0]
        if pertoken_scale is None:
            if hidden_states.dtype not in (torch.float16, torch.bfloat16):
                raise RuntimeError(
                    "grouped_matmul_swiglu_quant requires FP16/BF16 activations "
                    f"when per-token scales are absent, got {hidden_states.dtype}"
                )
        else:
            if (
                hidden_states.dtype != torch.int8
                or pertoken_scale.dtype != torch.float32
                or pertoken_scale.device != device
                or pertoken_scale.shape not in ((rows,), (rows, 1))
            ):
                raise RuntimeError(
                    "grouped_matmul_swiglu_quant requires INT8 activations with "
                    f"FP32 per-token scales shaped [{rows}] or [{rows}, 1] on "
                    f"{device}. Got {hidden_states.dtype} activations and "
                    f"{pertoken_scale.dtype} {tuple(pertoken_scale.shape)} scales "
                    f"on {pertoken_scale.device}"
                )
            if pertoken_scale.ndim == 2:
                pertoken_scale = pertoken_scale.squeeze(-1)

        if rows == 0:
            return None

        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer(hidden_states)

        group_list = expert_tokens.cumsum(0) if group_list_type == 1 else expert_tokens
        return fused_op(
            hidden_states,
            weight,
            weight_scale,
            pertoken_scale,
            group_list,
            swiglu_limit,
            **fused_kwargs,
        )


# ---------------------------------------------------------------------------
#  NPUW8A8Int8MoEMethod
# ---------------------------------------------------------------------------
class NPUW8A8Int8MoEMethod(_NPUInt8MoEMethod):
    """W8A8 MoE – weights are int8, activations in int8."""

    def __init__(self):
        super().__init__(quant_config=None)
        self.matmul = GroupedMatmul()
        self.hidden_states_quantizer = HiddenStatesDynamicQuant(quant_dtype=torch.int8)

    @staticmethod
    def maybe_process_fuseep_weights(layer: torch.nn.Module) -> bool:
        """Apply the FuseEP weight layout if --moe-a2a-backend is ascend_fuseep.

        Returns True when the FuseEP layout was (or has already been) applied,
        so that the caller can skip its own ``process_weights_after_loading`` body.
        """
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_ascend_fuseep():
            return False

        # Guard against double processing when called for multiple prefixes.
        if getattr(layer, "_fuseep_weights_processed", False):
            return True

        from sglang.srt.hardware_backend.npu.moe.fuseep import process_fuseep_weights

        for prefix in ("w13", "w2"):
            process_fuseep_weights(layer, prefix)
        layer._fuseep_weights_processed = True
        return True

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        # If the FuseEP weight layout is used, process weights via
        # maybe_apply_fuseep_weights and skip the rest of this method.
        if self.maybe_process_fuseep_weights(layer):
            return

        self._validate_weight_prefix(layer, weight_prefix)

        # Process scale
        scale: torch.Tensor = getattr(layer, f"{weight_prefix}_weight_scale")
        processed_scale = torch.nn.Parameter(
            scale.data.squeeze(-1).to(dtype=torch.bfloat16), requires_grad=False
        )
        setattr(layer, f"{weight_prefix}_weight_scale", processed_scale)

        # Process offset
        offset: Optional[torch.Tensor] = getattr(
            layer, f"{weight_prefix}_weight_offset", None
        )
        if offset is not None:
            processed_offset = torch.nn.Parameter(
                offset.data.squeeze(-1), requires_grad=False
            )
            setattr(layer, f"{weight_prefix}_weight_offset", processed_offset)

        # Process weight
        weight: torch.Tensor = getattr(layer, f"{weight_prefix}_weight")
        weight.data = weight.data.transpose(1, 2).contiguous()
        config = getattr(
            getattr(layer, "dispatcher", None), "moe_ascend_ops_config", None
        )
        # The stacked weight is dead only when both phases run the fused op;
        # allgather/alltoallv prefill and low_latency decode consume it.
        if (
            prepare_mega_moe_arch22_weights(layer, weight_prefix, weight.data)
            and config is not None
            and config.prefill == "fused_op"
            and config.decode == "fused_op"
        ):
            release_mega_moe_stacked_weight(layer, weight_prefix)
        else:
            weight.data = npu_format_cast(weight.data)

        # Set dispatcher output dtype
        if weight_prefix == "w13":
            self._set_moe_dispatch_dtype(layer, "int8")

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: torch.Tensor,
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type,
    ) -> torch.Tensor:
        scale = getattr(quant_info, f"{weight_prefix}_weight_scale", None)
        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer.__call__(
                hidden_states
            )
        scale_args: Dict[str, Any] = {
            "scale": [scale],
            "per_token_scale": [pertoken_scale],
        }
        scale_args.update(self._get_bias_args(quant_info, weight_prefix))
        return self.matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens,
            output_dtype,
            group_list_type=group_list_type,
            transposed=True,
            **scale_args,
        )


# ---------------------------------------------------------------------------
#  NPUW4A8Int8MoEMethod
# ---------------------------------------------------------------------------
class NPUW4A8Int8MoEMethod(_NPUInt8MoEMethod):
    """W4A8 MoE – weights are int4, activations quantized to int8."""

    def __init__(
        self,
        quant_config: Optional["QuantizationConfig"] = None,
        is_per_channel_weight: bool = False,
        activation_use_clip: bool = False,
    ):
        super().__init__(quant_config)
        self.is_per_channel_weight = is_per_channel_weight
        self.activation_use_clip = activation_use_clip
        self.matmul = GroupedMatmul()
        self.hidden_states_quantizer = HiddenStatesDynamicQuant(quant_dtype=torch.int8)

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        # Process scale (and bias if needed)
        scale = getattr(layer, f"{weight_prefix}_weight_scale")
        scale_second = getattr(layer, f"{weight_prefix}_weight_scale_second", None)
        bias = getattr(layer, f"{weight_prefix}_bias", None)

        if not self.activation_use_clip:
            # Process scale according to per-channel or per-group
            processed_scale = self._process_scale(
                getattr(layer, f"{weight_prefix}_weight"),
                scale,
                scale_second,
                self.is_per_channel_weight,
            )
            setattr(
                layer,
                f"{weight_prefix}_weight_scale",
                torch.nn.Parameter(processed_scale.squeeze(-1), requires_grad=False),
            )
            if scale_second is not None:
                delattr(layer, f"{weight_prefix}_weight_scale_second")
                delattr(layer, f"{weight_prefix}_weight_offset_second")
            self._update_bias(layer, weight_prefix)
        else:
            # With clip: simple squeeze + unsqueeze
            processed_scale = scale.data.squeeze(-1).unsqueeze(1).contiguous()
            setattr(
                layer,
                f"{weight_prefix}_weight_scale",
                torch.nn.Parameter(processed_scale, requires_grad=False),
            )
            if bias is not None:
                setattr(
                    layer,
                    f"{weight_prefix}_scale_bias",
                    torch.nn.Parameter(
                        bias.data.contiguous(),
                        requires_grad=False,
                    ),
                )

        # Process weight
        weight = getattr(layer, f"{weight_prefix}_weight")
        if prepare_mega_moe_arch22_weights(
            layer, weight_prefix, weight.data.transpose(1, 2), packed_int4=True
        ):
            # fused_op owns the per-expert list; the grouped-matmul copy is dead.
            release_mega_moe_stacked_weight(layer, weight_prefix)
        else:
            weight.data = weight.data.transpose(1, 2).contiguous()
            weight.data = npu_format_cast(weight.data)
            weight.data = self._pack_to_int32(weight.data)

        # Set dispatcher output dtype
        if weight_prefix == "w13":
            self._set_moe_dispatch_dtype(layer, "int8")

    @staticmethod
    def _update_bias(
        layer: torch.nn.Module,
        weight_prefix: str,
    ) -> None:
        scale_bias_name = f"{weight_prefix}_scale_bias"
        if hasattr(layer, scale_bias_name):
            scale_bias = getattr(layer, scale_bias_name)
            bias = scale_bias.data
            if weight_prefix == "w2":
                # The loader copies all checkpoint compensation segments, but
                # w2 is sharded along K. Sum only the matching MoE TP partition.
                tp_size = layer.moe_tp_size
                num_segments = bias.shape[-1]
                assert num_segments % tp_size == 0, (
                    f"w2 scale_bias has {num_segments} segments, which must be "
                    f"divisible by MoE TP size {tp_size}"
                )
                shard_size = num_segments // tp_size
                bias = bias.narrow(2, layer.moe_tp_rank * shard_size, shard_size)
            scale_bias.data = bias.transpose(1, 2).contiguous().sum(dim=1)

    def _process_scale(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        per_group_scale: Optional[torch.Tensor],
        is_per_channel: bool,
    ) -> torch.Tensor:
        scale = scale.transpose(1, 2).contiguous()
        if is_per_channel:
            scale_np = scale.cpu().contiguous().numpy()
            scale_np.dtype = np.uint32
            scale_uint64_tensor = torch.from_numpy(scale_np.astype(np.int64)).npu()
            return scale_uint64_tensor

        # Per‑group: multiply channel and group scales, then pack into uint64
        per_group_scale = per_group_scale.transpose(1, 2).contiguous()
        group_num, k, n = weight.shape
        n = n * 2  # packed weight halves the column dimension
        per_group_scale = per_group_scale.reshape(group_num, -1, n)
        group_num, quantgroup_num, n = per_group_scale.shape

        scale_fp32 = (scale * per_group_scale).to(torch.float16).to(torch.float32)
        scale_fp32_np = scale_fp32.cpu().numpy()
        scale_fp32_np.dtype = np.uint32
        sscale_uint64 = np.zeros((group_num, quantgroup_num, n * 2), dtype=np.uint32)
        sscale_uint64[..., ::2] = scale_fp32_np
        sscale_uint64_tensor = (
            torch.from_numpy(sscale_uint64.view(np.int64).copy())
            .reshape(group_num, quantgroup_num, n)
            .npu()
        )
        return sscale_uint64_tensor

    def _pack_to_int32(self, weight: torch.Tensor) -> torch.Tensor:
        # pack 4 int8 (representing 8 int4) into int32
        assert weight.shape[-1] % 4 == 0, (
            f"Last dimension of weight must be divisible by 4 for int8→int32 packing, "
            f"got shape {weight.shape}"
        )
        return weight.view(torch.int32).contiguous()

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: torch.Tensor,
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type,
    ) -> torch.Tensor:
        scale = getattr(quant_info, f"{weight_prefix}_weight_scale", None)
        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer.__call__(
                hidden_states
            )
        scale_args: Dict[str, Any] = {
            "scale": [scale],
            "per_token_scale": [pertoken_scale],
        }
        scale_args.update(self._get_bias_args(quant_info, weight_prefix))

        return self.matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens,
            output_dtype,
            group_list_type=group_list_type,
            transposed=True,
            **scale_args,
        )


# ---------------------------------------------------------------------------
#  NPUWNA16Int4MoEMethod
# ---------------------------------------------------------------------------
class NPUWNA16Int4MoEMethod(_NPUMoEMethodBase):
    """W4A16 MoE – weights are int4, activations stay in BF16."""

    def __init__(self):
        super().__init__(quant_config=None)
        self.matmul = GroupedMatmul()

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        # Process scale
        scale = getattr(layer, f"{weight_prefix}_weight_scale")  # shape [E, N, 1]
        scale = scale.data.transpose(-1, -2).contiguous()  # [E, N, 1] -> [E, 1, N]
        setattr(
            layer,
            f"{weight_prefix}_weight_scale",
            torch.nn.Parameter(scale, requires_grad=False),
        )

        # Process offset
        offset = getattr(layer, f"{weight_prefix}_weight_offset", None)
        if offset is not None:
            offset = offset.data.transpose(-1, -2).contiguous()
            setattr(
                layer,
                f"{weight_prefix}_weight_offset",
                torch.nn.Parameter(offset, requires_grad=False),
            )

        # Process weight: unpack, transpose, repack
        weight: torch.Tensor = getattr(layer, f"{weight_prefix}_weight")
        unpacked_weight = (
            self._unpack_from_int32(weight.data.flatten(0, 1), 4)
            .view(weight.shape[0], weight.shape[1], -1)
            .transpose(1, 2)
            .int()
        )
        weight.data = self._pack_to_int32(unpacked_weight)

        # Set dispatcher output dtype
        if weight_prefix == "w13":
            self._set_moe_dispatch_dtype(layer, "bf16")

    def _pack_to_int32(self, weight: torch.Tensor) -> torch.Tensor:
        assert weight.dim() == 3
        if weight.dtype == torch.int32:
            assert weight.shape[-1] % 8 == 0, (
                f"Last dimension of int32 weight must be divisible by 8 for int4 packing, "
                f"got {weight.shape}"
            )
            new_weight = torch.ops.npu.npu_convert_weight_to_int4pack(
                weight.flatten(0, 1)
            )
            new_weight = new_weight.view(weight.shape[0], weight.shape[1], -1)
        elif weight.dtype == torch.int8:
            assert weight.shape[-1] % 4 == 0, (
                f"Last dimension of int8 weight must be divisible by 4 for int32 packing, "
                f"got {weight.shape}"
            )
            new_weight = weight.contiguous().view(torch.int32)
        else:
            raise ValueError(f"Unsupported weight dtype for packing: {weight.dtype}")
        return new_weight.contiguous()

    def _unpack_from_int32(
        self,
        value: torch.Tensor,
        num_bits: int,
        shape: Optional[torch.Size] = None,
        packed_dim: int = 1,
    ) -> torch.Tensor:
        """
        Unpacks a tensor of packed int32 weights into individual int8s,
        maintaining the original bit range.
        """
        if value.dtype is not torch.int32:
            raise ValueError(
                f"Expected {torch.int32} but got {value.dtype}, Aborting unpack."
            )
        if num_bits > 8:
            raise ValueError("Unpacking is only supported for less than 8 bits")

        pack_factor = 32 // num_bits
        mask = (1 << num_bits) - 1

        if packed_dim == 1:
            unpacked = torch.zeros(
                (value.shape[0], value.shape[1] * pack_factor),
                device=value.device,
                dtype=torch.int32,
            )
            for i in range(pack_factor):
                unpacked[:, i::pack_factor] = (value >> (num_bits * i)) & mask
            if shape is not None:
                original_row_size = int(shape[1])
                unpacked = unpacked[:, :original_row_size]
        else:
            unpacked = torch.zeros(
                (value.shape[0] * pack_factor, value.shape[1]),
                device=value.device,
                dtype=torch.int32,
            )
            for i in range(pack_factor):
                unpacked[i::pack_factor, :] = (value >> (num_bits * i)) & mask
            if shape is not None:
                original_row_size = int(shape[0])
                unpacked = unpacked[:original_row_size, :]

        offset = pow(2, num_bits) // 2
        unpacked = (unpacked - offset).to(torch.int8)
        return unpacked

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: torch.Tensor,  # not used, but kept for interface consistency
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type,
    ) -> torch.Tensor:
        scale = getattr(quant_info, f"{weight_prefix}_weight_scale", None)
        offset = getattr(quant_info, f"{weight_prefix}_weight_offset", None)
        scale_args: Dict[str, Any] = {
            "antiquant_scale": [scale],
            "antiquant_offset": [offset] if offset is not None else [],
        }
        scale_args.update(self._get_bias_args(quant_info, weight_prefix))
        return self.matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens,
            output_dtype,
            group_list_type=group_list_type,
            transposed=True,
            **scale_args,
        )


# ---------------------------------------------------------------------------
#  NPUWUnquantMoEMethod
# ---------------------------------------------------------------------------
class NPUUnquantMoEMethod(_NPUMoEMethodBase):
    """Unquant MoE – all computations in BF16, no quantization."""

    def __init__(self):
        super().__init__(quant_config=None)
        self.matmul = GroupedMatmul()

    def restore_weights_before_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        # In-place weight reloads (e.g. RL weight updates from frameworks
        # such as slime) write ND-linear bytes into the existing w13/w2
        # storage. If that storage is currently tagged FRACTAL_NZ (set by
        # process_weights_after_loading), restore the tag to ND first:
        # MoE kernels would otherwise interpret the new bytes with the NZ
        # layout and every expert weight would be corrupted. The post-update
        # process_weights_after_loading re-packs the weights to NZ again.
        #
        # We assign weight.data directly instead of copy_(): copying an ND
        # tensor into FRACTAL_NZ storage is either a no-op or raises
        # RuntimeError(ERR01007) on Ascend 950.  Since
        # process_weights_after_loading reallocates weight.data anyway,
        # the data_ptr change is expected.  ACLGraph callers must treat
        # update_weights_from_tensor / end_weight_update as a graph-
        # invalidation boundary (the subsequent process_weights_after_loading
        # also reallocates, so the graph would need recapture regardless).
        weight = getattr(layer, f"{weight_prefix}_weight", None)
        if weight is not None and weight.numel() > 0:
            weight.data = npu_format_cast(
                weight.data, NPUACLFormat.ACL_FORMAT_ND
            )

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        weight: torch.Tensor = getattr(layer, f"{weight_prefix}_weight")
        if prepare_mega_moe_arch22_weights(
            layer, weight_prefix, weight.data.transpose(1, 2)
        ):
            # fused_op owns the per-expert list; the grouped-matmul copy is dead.
            release_mega_moe_stacked_weight(layer, weight_prefix)
        else:
            weight.data = npu_format_cast(weight)

        if weight_prefix == "w13":
            self._set_moe_dispatch_dtype(layer, "bf16")

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: torch.Tensor,  # ignored
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type,
    ) -> torch.Tensor:
        return self.matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens,
            output_dtype,
            group_list_type=group_list_type,
            transposed=False,
            **self._get_bias_args(quant_info, weight_prefix),
        )


# ---------------------------------------------------------------------------
#  NPUMXFP8MoEMethod
# ---------------------------------------------------------------------------
class NPUMXFP8MoEMethod(_NPUMoEMethodBase):
    """MXFP8 MoE on Ascend 950 NPU – float8_e4m3fn weights with e8m0 block scales.

    Serves both the online config path (``--quantization mxfp8``, weights
    quantised at load time) and the offline ModelSlim ``W8A8_MXFP8`` scheme
    (weights already quantised); ``process_weights_after_loading`` tells the two
    apart by weight dtype.

    Plain SwiGLU uses ``apply_fused_gmm1_swiglu`` for w13. A positive
    ``swiglu_limit`` uses an unfused w13 GEMM and the existing grouped clipped
    SwiGLU + MXFP8 quantization before w2.

    Where the activation quant happens depends on the transport. The no-A2A
    routing can emit E4M3 activations and E8M0 scales directly. DeepEP may
    provide BF16 or MXFP8 according to the owning adapter's dispatch policy;
    gmm1 quantizes only when no activation scales were supplied.
    """

    def __init__(self, weight_prefix: str):
        super().__init__(quant_config=None)
        if weight_prefix == "w13":
            self.matmul = GroupedMatmulSwigluQuant()
            self.unfused_matmul = GroupedMatmul()
            self.hidden_states_quantizer = HiddenStatesDynamicQuant(
                quant_dtype=torch.float8_e4m3fn
            )
        else:
            self.matmul = GroupedMatmul()
            self.hidden_states_quantizer = None

    @staticmethod
    def _quantize_weight_online(
        weight: torch.Tensor, weight_prefix: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantise BF16/FP16 expert weights ``[E, N, K]`` to MXFP8 at load time.

        Returns the e4m3 payload ``[E, N, K]`` and its e8m0 block scale
        ``[E, N, K//64, 2]`` (block_size=32, already pair-split by the op).
        """
        if weight.dtype not in (torch.float16, torch.bfloat16):
            logger.warning(
                "NPUMXFP8MoEMethod: %s_weight dtype %s is not float16/bfloat16; "
                "casting to bfloat16 before MXFP8 quantisation.",
                weight_prefix,
                weight.dtype,
            )
            weight = weight.to(torch.bfloat16)
        # cpu offload may have moved the weight back to host memory.
        if not weight.is_npu:
            weight = weight.to(f"npu:{torch.npu.current_device()}")
        return npu_quant_ops.dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn)

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)

        weight: torch.Tensor = getattr(layer, f"{weight_prefix}_weight").data
        if weight.dtype == torch.float8_e4m3fn:
            # Offline (ModelSlim) path: the checkpoint already holds e4m3 weights
            # and {prefix}_weight_scale holds uint8 block scales [E, N, K//32].
            # Only re-layout: split the flat scale axis into pairs to match what
            # npu_dynamic_mx_quant produces online.
            scale: torch.Tensor = getattr(layer, f"{weight_prefix}_weight_scale").data
            scale = scale.reshape(scale.shape[0], -1, scale.shape[-1] // 2, 2)
        else:
            weight, scale = self._quantize_weight_online(weight, weight_prefix)

        # FRACTAL_NZ before the transpose, never after. gmm1 asserts that weight
        # and weight_scale carry the SAME transpose flag (CheckMXTranspose: "the
        # transposition of weightScale/weight should be equal"), and the cast
        # yields a physically retiled — hence non-transposed — tensor. Casting
        # the [E, K, N] view would therefore leave the weight at false against a
        # true scale and fail outright, which is why this cannot copy the int8
        # MoE methods above (they transpose first, but carry no MX scale to keep
        # in sync). Same order as the dense W4A8 path in linear_method_npu.py.
        #
        # Ascend 950 measurement, Qwen3-30B-A3B shapes, 128 experts (see
        # llm/probe_mxfp8_moe_nz.py): +1.4% decode, +3.8% prefill against a 0.2-
        # 0.3% noise floor, bit-identical outputs. Set
        # SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT to fall back to plain ND.
        weight = npu_format_cast(weight)

        # Both paths hand the grouped matmul weight [E, K, N] and scale
        # [E, K//64, N, 2] as strided transpose views — DO NOT call
        # .contiguous(). Beyond breaking the transpose-flag match above, it
        # measures slower on the same probe: making both sides contiguous costs
        # 6.2% on decode. This matches NPUMXFP8LinearMethod and msmodelslim's
        # offline layout.
        setattr(
            layer,
            f"{weight_prefix}_weight",
            Parameter(weight.transpose(1, 2), requires_grad=False),
        )
        setattr(
            layer,
            f"{weight_prefix}_weight_scale",
            Parameter(scale.transpose(1, 2), requires_grad=False),
        )

        if weight_prefix == "w13":
            from sglang.srt.layers.moe import get_moe_a2a_backend

            # The online/ModelSlim loading path retains BF16 DeepEP dispatch;
            # checkpoint-specific adapters may select MXFP8 per mode instead.
            dispatcher_dtype = "bf16" if get_moe_a2a_backend().is_deepep() else "mxfp8"
            self._set_moe_dispatch_dtype(layer, dispatcher_dtype)

    def apply_fused_gmm1_swiglu(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        group_list_type,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gate/up projection, swiglu and requantisation in one kernel (gmm1).

        Returns the e4m3 activations and their e8m0 block scale, i.e. exactly
        what the w2 gmm needs, which is why the runner skips its activation step
        for plain SwiGLU.

        ``pertoken_scale`` is None when the dispatcher handed over unquantised
        hidden states (e.g. DeepEP normal), in which case input quantization
        runs here before gmm1. Routing and transport paths therefore reach the
        kernel below with the same E4M3 payload and E8M0 scales.
        """
        if pertoken_scale is None:
            hidden_states, pertoken_scale = self.hidden_states_quantizer(hidden_states)

        e8m0_dtype = _require_e8m0_dtype()
        return self.matmul.forward(
            quant_info,
            "w13",
            hidden_states,
            expert_tokens,
            group_list_type=group_list_type,
            transposed=True,
            weight_scale=[quant_info.w13_weight_scale],
            x_scale=pertoken_scale,
            dequant_mode=2,
            quant_mode=2,
            dequant_dtype=torch.float32,
            quant_dtype=torch.float8_e4m3fn,
            # e4m3 is implicit for these two — it is not in the op's QUANT_DTYPES.
            x_dtype=None,
            weight_dtype=None,
            weight_scale_dtype=e8m0_dtype,
            x_scale_dtype=e8m0_dtype,
        )

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type,
    ) -> torch.Tensor:
        if weight_prefix == "w13":
            if pertoken_scale is None:
                hidden_states, pertoken_scale = npu_quant_ops.dynamic_mx_quant(
                    hidden_states, dst_type=torch.float8_e4m3fn
                )
            pertoken_scale = pertoken_scale.reshape(
                hidden_states.shape[0], hidden_states.shape[1] // 64, 2
            )

        e8m0_dtype = _require_e8m0_dtype()
        scale_args: Dict[str, Any] = {
            "scale": [getattr(quant_info, f"{weight_prefix}_weight_scale", None)],
            "per_token_scale": [pertoken_scale],
            "scale_dtype": e8m0_dtype,
            "per_token_scale_dtype": e8m0_dtype,
            "x_dtype": None,
            "weight_dtype": None,
        }
        matmul = self.unfused_matmul if weight_prefix == "w13" else self.matmul
        return matmul.forward(
            quant_info,
            weight_prefix,
            hidden_states,
            expert_tokens,
            output_dtype,
            group_list_type=group_list_type,
            transposed=True,
            **scale_args,
        )
