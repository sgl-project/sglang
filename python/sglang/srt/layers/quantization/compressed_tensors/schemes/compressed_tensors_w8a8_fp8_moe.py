from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz, scaled_fp8_quant
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
    FlashInferTrtllmFp8MoeQuantInfo,
)
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_runner_backend,
    get_moe_weight_sizes,
    route_dropped_experts_to_local,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.quantization.fp8_utils import (
    can_use_xpu_fp8_moe,
    fp8_channel_batch_invariant_on_gfx950,
    normalize_e4m3fn_to_e4m3fnuz,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    check_lora_marlin_fp8_moe_layer,
    prepare_moe_fp8_layer_for_marlin,
)
from sglang.srt.layers.quantization.utils import (
    all_close_1d,
    per_tensor_dequantize,
    swap_w13_to_w31,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_gfx1250_supported, is_sail, is_xpu
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

__all__ = ["CompressedTensorsW8A8Fp8MoE"]

_is_xpu = is_xpu()
_is_sail = is_sail()
# aiter has no FP8 MoE kernel on gfx1250
_use_aiter = use_aiter() and not is_gfx1250_supported()

if _use_aiter:
    from aiter.ops.shuffle import shuffle_weight


logger = logging.getLogger(__name__)


def _check_deterministic_channel_experts(moe_runner_backend: MoeRunnerBackend) -> None:
    """Deterministic inference on gfx950 runs channel-wise FP8 experts on the Triton
    runner with the standard dispatch; refuse setups that would run them otherwise."""
    if moe_runner_backend.is_aiter():
        # AITER's fused MoE picks its kernel by the token count.
        raise ValueError(
            "--moe-runner-backend aiter is not batch-invariant for channel-wise FP8 "
            "experts, so it cannot be used with --enable-deterministic-inference on "
            "gfx950. Use --moe-runner-backend auto or triton."
        )
    if moe_runner_backend.is_auto() and not get_moe_a2a_backend().is_none():
        # The Triton runner has no pre-permute for the all-to-all dispatchers.
        raise ValueError(
            "Deterministic inference on gfx950 runs channel-wise FP8 experts on the "
            "Triton runner, which needs the standard token dispatcher, but "
            f"--moe-a2a-backend is {get_moe_a2a_backend().value}. Drop "
            "--moe-a2a-backend or --enable-deterministic-inference."
        )


class CompressedTensorsW8A8Fp8MoE(CompressedTensorsMoEScheme):
    def __init__(self, weight_quant, input_quant):
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        # The runner configured for the model this method is built for.
        self._configured_runner_backend = get_moe_runner_backend()
        self.use_flashinfer_trtllm = (
            self._configured_runner_backend.is_flashinfer_trtllm()
        )

        per_tensor = (
            self.weight_quant.strategy == QuantizationStrategy.TENSOR
            and self.input_quant.strategy == QuantizationStrategy.TENSOR
        )
        per_channel = (
            self.weight_quant.strategy == QuantizationStrategy.CHANNEL
            and self.input_quant.strategy == QuantizationStrategy.TOKEN
        )
        if not (per_tensor or per_channel):
            assert self.weight_quant.strategy == QuantizationStrategy.BLOCK
            self.weight_block_size = self.weight_quant.block_structure
            assert self.weight_quant.dynamic is not None
        else:
            self.weight_block_size = None
        self.block_quant = self.weight_block_size is not None

        self.static_input_scales = not self.input_quant.dynamic
        if self.static_input_scales and per_channel:
            raise ValueError(
                "For FP8 Fused MoE layer, we require either per tensor or "
                "channelwise, dynamic per token quantization."
            )
        # lora_marlin: the LoRA MoE runner serves the experts W8A16 from Marlin tiles.
        self.use_marlin = get_moe_runner_backend().is_lora_marlin()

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
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        if self.use_marlin:
            check_lora_marlin_fp8_moe_layer(
                params_dtype, with_bias=extra_weight_attrs.get("with_bias", False)
            )

        params_dtype = torch.float8_e4m3fn

        if self.block_quant:
            assert self.weight_block_size is not None
            layer.weight_block_size = self.weight_block_size
            tp_size = layer.moe_tp_size
            block_n, block_k = (
                self.weight_block_size[0],
                self.weight_block_size[1],
            )
            # NOTE: To ensure proper alignment of the block-wise quantization
            # scales, the output_size of the weights for both the gate and up
            # layers must be divisible by block_n.
            # Required by column parallel or enabling merged weights
            if intermediate_size_per_partition % block_n != 0:
                raise ValueError(
                    f"The output_size of gate's and up's weight = "
                    f"{intermediate_size_per_partition} is not divisible by "
                    f"weight quantization block_n = {block_n}."
                )
            if tp_size > 1 and intermediate_size_per_partition % block_k != 0:
                # Required by row parallel
                raise ValueError(
                    f"The input_size of down's weight = "
                    f"{intermediate_size_per_partition} is not divisible by "
                    f"weight quantization block_k = {block_k}."
                )

        # AITER pads only a concatenated w13 to match its padded w2.
        concat_w13 = layer.moe_runner_config.is_gated or _use_aiter
        w13_up_dim, w2_down_dim, weight_padded = get_moe_weight_sizes(
            intermediate_size_per_partition,
            is_aiter_moe=_use_aiter,
            is_concat=concat_w13,
            is_packed=False,
        )
        w13_num_shards = 2 if concat_w13 else 1

        extra_weight_attrs.update(
            {"weight_padded": weight_padded},
        )

        # WEIGHTS
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_up_dim,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                w2_down_dim,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # WEIGHT_SCALES
        # per-tensor quantization
        if self.weight_quant.strategy == QuantizationStrategy.TENSOR:
            # One scale per w13 shard; gated layers combine theirs after loading.
            w13_weight_scale = torch.nn.Parameter(
                torch.ones(num_experts, w13_num_shards, dtype=torch.float32),
                requires_grad=False,
            )
            w2_weight_scale = torch.nn.Parameter(
                torch.ones(num_experts, dtype=torch.float32), requires_grad=False
            )
            weight_quant_method = FusedMoeWeightScaleSupported.TENSOR.value
        elif self.weight_quant.strategy == QuantizationStrategy.CHANNEL:
            w13_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    w13_up_dim,
                    1,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            w2_weight_scale = torch.nn.Parameter(
                torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
                requires_grad=False,
            )
            weight_quant_method = FusedMoeWeightScaleSupported.CHANNEL.value
        elif self.weight_quant.strategy == QuantizationStrategy.BLOCK:
            w13_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    w13_num_shards
                    * ((intermediate_size_per_partition + block_n - 1) // block_n),
                    (hidden_size + block_k - 1) // block_k,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            w2_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    (hidden_size + block_n - 1) // block_n,
                    (intermediate_size_per_partition + block_k - 1) // block_k,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            weight_quant_method = FusedMoeWeightScaleSupported.BLOCK.value
        else:
            raise ValueError(
                f"Unsupported weight quantization strategy: {self.weight_quant.strategy}"
            )

        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the weight scales are loaded in properly
        extra_weight_attrs.update({"quant_method": weight_quant_method})
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        # INPUT_SCALES
        if self.static_input_scales:
            assert self.input_quant.strategy == QuantizationStrategy.TENSOR, (
                "Only per-tensor quantization is supported for static input scales"
            )
            w13_input_scale = torch.nn.Parameter(
                torch.ones(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w13_input_scale", w13_input_scale)
            set_weight_attrs(w13_input_scale, extra_weight_attrs)

            w2_input_scale = torch.nn.Parameter(
                torch.ones(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w2_input_scale", w2_input_scale)
            set_weight_attrs(w2_input_scale, extra_weight_attrs)
        else:
            layer.w13_input_scale = None
            layer.w2_input_scale = None

    def process_weights_after_loading(self, layer: torch.nn.Module | FusedMoE) -> None:
        if self.use_marlin:
            # No activation scales or gate/up requant in W8A16: repack before any fold.
            block_size = [1, 128]
            if self.weight_quant.strategy == QuantizationStrategy.TENSOR:
                # Per-expert or per-gate/up-half scale.
                block_size = [layer.intermediate_size_per_partition, 128]
            elif self.block_quant:
                block_size = self.weight_block_size
            prepare_moe_fp8_layer_for_marlin(
                layer, block_size, torch.bfloat16, scales="weight_scale"
            )
            return

        # Fp8 moe kernels require a single activation scale.
        # We take the max of all the scales in case they differ.
        if self.static_input_scales:
            if layer.w13_input_scale is None or layer.w2_input_scale is None:
                raise ValueError(
                    "QuantConfig has static quantization, but found "
                    "activation scales are None."
                )
            if not all_close_1d(layer.w13_input_scale) or not all_close_1d(
                layer.w2_input_scale
            ):
                logger.warning(
                    "Found input_scales that are not equal for "
                    "fp8 MoE layer. Using the maximum across experts "
                    "for each layer."
                )
            layer.w13_input_scale = torch.nn.Parameter(
                layer.w13_input_scale.max(), requires_grad=False
            )
            layer.w2_input_scale = torch.nn.Parameter(
                layer.w2_input_scale.max(), requires_grad=False
            )

        if is_fp8_fnuz():
            # Normalize the weights and scales
            w13_weight, w13_weight_scale, w13_input_scale = (
                normalize_e4m3fn_to_e4m3fnuz(
                    layer.w13_weight, layer.w13_weight_scale, layer.w13_input_scale
                )
            )
            w2_weight, w2_weight_scale, w2_input_scale = normalize_e4m3fn_to_e4m3fnuz(
                layer.w2_weight, layer.w2_weight_scale, layer.w2_input_scale
            )
            # Reset the parameter
            layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(
                w13_weight_scale, requires_grad=False
            )
            if w13_input_scale is not None:
                layer.w13_input_scale = torch.nn.Parameter(
                    w13_input_scale, requires_grad=False
                )
            layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(
                w2_weight_scale, requires_grad=False
            )
            if w2_input_scale is not None:
                layer.w2_input_scale = torch.nn.Parameter(
                    w2_input_scale, requires_grad=False
                )
        if self.weight_quant.strategy == QuantizationStrategy.TENSOR:
            # Fp8 moe kernel needs single weight scale for w13 per expert.
            # We take the max then dequant and requant each expert.
            assert layer.w13_weight_scale is not None
            shard_size = layer.intermediate_size_per_partition
            max_w13_scales = layer.w13_weight_scale.max(dim=1).values
            for expert_id in range(layer.num_local_experts):
                start = 0
                for shard_id in range(layer.w13_weight_scale.shape[1]):
                    dq_weight = per_tensor_dequantize(
                        layer.w13_weight[expert_id][start : start + shard_size, :],
                        layer.w13_weight_scale[expert_id][shard_id],
                    )
                    (
                        layer.w13_weight[expert_id][start : start + shard_size, :],
                        _,
                    ) = scaled_fp8_quant(dq_weight, max_w13_scales[expert_id])

                    start += shard_size

            layer.w13_weight_scale = torch.nn.Parameter(
                max_w13_scales, requires_grad=False
            )

        if (
            self.weight_quant.strategy == QuantizationStrategy.CHANNEL
            and _use_aiter
            and self.runner.runner_backend.is_aiter()
        ):
            with torch.no_grad():
                # Pre-shuffle weights
                layer.w13_weight = torch.nn.Parameter(
                    shuffle_weight(layer.w13_weight.data, (16, 16)),
                    requires_grad=False,
                )
                layer.w13_weight.is_shuffled = True
                torch.cuda.empty_cache()
                layer.w2_weight = torch.nn.Parameter(
                    shuffle_weight(layer.w2_weight.data, (16, 16)),
                    requires_grad=False,
                )
                layer.w2_weight.is_shuffled = True
                torch.cuda.empty_cache()

        if (
            self.weight_quant.strategy == QuantizationStrategy.BLOCK
            and self.use_flashinfer_trtllm
        ):
            layer.w13_weight = torch.nn.Parameter(
                swap_w13_to_w31(layer.w13_weight.data),
                requires_grad=False,
            )
            layer.w13_weight_scale = torch.nn.Parameter(
                swap_w13_to_w31(layer.w13_weight_scale.data),
                requires_grad=False,
            )
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                reserve_trtllm_moe_workspace,
            )

            reserve_trtllm_moe_workspace(
                layer=layer,
                hidden_size=layer.w2_weight.shape[1],
                intermediate_size=layer.w2_weight.shape[2],
                quant_mode="fp8_block_scale",
                use_shuffled_weight=False,
                weight_layout=0,
                weight_scale_1=layer.w13_weight_scale,
                weight_scale_2=layer.w2_weight_scale,
            )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        # The SAIL engines' selection rules (DeepEP-family, opt-in) live with
        # them in the SAIL package; this chain only places the result.
        use_sail_deepgemm_for_a2a = False
        use_sail_deepgemm_for_auto = False
        if _is_sail:
            from sglang.srt.hardware_backend.sail.moe.deepgemm_moe import (
                compressed_fp8_layout,
                deepgemm_moe_selected_for_a2a,
                deepgemm_moe_selected_for_auto,
            )

            use_sail_deepgemm_for_a2a = deepgemm_moe_selected_for_a2a()
            use_sail_deepgemm_for_auto = deepgemm_moe_selected_for_auto()
            self.use_flashinfer_trtllm, self._deepgemm_block_shape = (
                compressed_fp8_layout(
                    moe_runner_backend,
                    self.weight_block_size,
                    use_sail_deepgemm_for_a2a,
                )
            )

        if (
            self.weight_quant.strategy == QuantizationStrategy.CHANNEL
            and fp8_channel_batch_invariant_on_gfx950()
        ):
            _check_deterministic_channel_experts(moe_runner_backend)
        if use_sail_deepgemm_for_a2a:
            moe_runner_backend = MoeRunnerBackend.DEEP_GEMM
        elif moe_runner_backend.is_auto() or (
            _is_xpu and moe_runner_backend.is_intel_xpu()
        ):
            if (
                _use_aiter
                and self.weight_quant.strategy == QuantizationStrategy.CHANNEL
                and get_moe_a2a_backend().supports_aiter()
                # AITER's fused MoE is batch-variant; the Triton runner uses one
                # fixed config in deterministic mode.
                and not fp8_channel_batch_invariant_on_gfx950()
            ):
                moe_runner_backend = MoeRunnerBackend.AITER
            elif (
                use_sail_deepgemm_for_auto
                and self.weight_quant.strategy == QuantizationStrategy.CHANNEL
            ):
                moe_runner_backend = MoeRunnerBackend.DEEP_GEMM
            else:
                moe_runner_backend = MoeRunnerBackend.TRITON

        if (
            moe_runner_backend.is_aiter()
            or moe_runner_backend.is_triton()
            or moe_runner_backend.is_flashinfer_trtllm()
            or moe_runner_backend.is_flashinfer_trtllm_routed()
            # Only SAIL ships a DeepGEMM path for this scheme; elsewhere deep_gemm
            # keeps falling through to the unhandled branch below.
            or (_is_sail and moe_runner_backend.is_deep_gemm())
        ):
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        elif not moe_runner_backend.is_lora():
            # Under a lora_* runner the LoRA MoE runner owns the expert forward.
            raise ValueError(
                "compressed-tensors FP8 MoE supports --moe-runner-backend auto, "
                "aiter, triton, intel_xpu, flashinfer_trtllm and "
                f"flashinfer_trtllm_routed; got {moe_runner_backend.value}."
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:

        x = dispatch_output.hidden_states

        moe_runner_config = self.moe_runner_config

        if (
            _is_xpu
            and not self._configured_runner_backend.is_triton()
            and self.weight_quant.strategy != QuantizationStrategy.CHANNEL
            and can_use_xpu_fp8_moe(moe_runner_config, self.weight_block_size)
        ):
            from sgl_kernel import fused_experts

            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

            if x.shape[0] == 0:
                return StandardCombineInput(hidden_states=torch.empty_like(x))

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights, topk_ids=topk_ids
            )
            output = fused_experts(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                b1=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                use_fp8_w8a8=True,
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                block_shape=self.weight_block_size if self.block_quant else None,
                # XPU "gelu" uses the tanh approximation.
                activation=(
                    "gelu"
                    if moe_runner_config.activation == "gelu_tanh"
                    else moe_runner_config.activation
                ),
                routed_scaling_factor=moe_runner_config.routed_scaling_factor,
                gemm1_alpha=moe_runner_config.gemm1_alpha,
                gemm1_limit=moe_runner_config.gemm1_clamp_limit,
                swiglu_limit=moe_runner_config.swiglu_limit,
            )
            return StandardCombineInput(hidden_states=output)

        if self.runner.runner_backend.is_aiter():
            from sglang.srt.layers.moe.moe_runner.aiter import (
                AiterMoeQuantInfo,
                AiterQuantType,
            )

            assert not moe_runner_config.no_combine, "unsupported"
            quant_info = AiterMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                quant_type=AiterQuantType.PER_TOKEN,
                w13_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                a13_scale=layer.w13_input_scale,
                a2_scale=layer.w2_input_scale,
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.weight_quant.strategy == QuantizationStrategy.BLOCK and not (
            _is_sail and self._deepgemm_block_shape is not None
        ):
            if self.use_flashinfer_trtllm:
                from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                    get_activation_type,
                )

                activation_type = get_activation_type(
                    moe_runner_config.activation,
                    is_gated=moe_runner_config.is_gated,
                )
                quant_info = FlashInferTrtllmFp8MoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    global_num_experts=layer.num_experts,
                    local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                    local_num_experts=layer.num_local_experts,
                    intermediate_size=layer.w2_weight.shape[2],
                    routing_method_type=layer.routing_method_type,
                    block_quant=self.block_quant,
                    weight_block_k=self.weight_block_size[1],
                    w13_weight_scale_inv=layer.w13_weight_scale,
                    w2_weight_scale_inv=layer.w2_weight_scale,
                    activation_type=activation_type,
                )
            else:
                quant_info = self.get_triton_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)
        else:
            if self.runner.runner_backend.is_deep_gemm():
                from sglang.srt.layers.moe.moe_runner.deep_gemm import (
                    DeepGemmMoeQuantInfo,
                )

                quant_info = DeepGemmMoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    use_fp8=True,
                    per_channel_quant=self.weight_quant.strategy
                    == QuantizationStrategy.CHANNEL,
                    w13_scale=layer.w13_weight_scale,
                    w2_scale=layer.w2_weight_scale,
                    block_shape=self._deepgemm_block_shape if _is_sail else None,
                )
            else:
                quant_info = self.get_triton_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        # Shared with FusedMoEWithLoRA so both runners use the same base quantization.
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            use_fp8_w8a8=True,
            per_channel_quant=self.weight_quant.strategy
            == QuantizationStrategy.CHANNEL,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
            block_shape=self.weight_block_size,
        )
