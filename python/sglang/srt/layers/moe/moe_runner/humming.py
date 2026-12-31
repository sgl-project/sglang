from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional
from weakref import WeakValueDictionary

import torch

from sglang.kernels.ops.moe.ep_moe_kernels import (
    moe_permute,
    moe_permute_with_scale,
    moe_unpermute,
)
from sglang.kernels.ops.moe.moe_fused_mul_sum import moe_fused_mul_sum
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
    register_fused_func,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.moe_runner.deep_gemm import _silu_and_mul_clamp
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPLLCombineInput,
        DeepEPLLDispatchOutput,
        DeepEPNormalCombineInput,
        DeepEPNormalDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


logger = logging.getLogger(__name__)


try:
    from humming import dtypes
    from humming.config import GemmType as HummingGemmType
    from humming.config import InputQuantizationMode
    from humming.layer import HummingMethod
except ModuleNotFoundError:
    pass


def get_standard_humming_moe_gemm_type() -> HummingGemmType:
    env_gemm_type_str = envs.SGLANG_HUMMING_MOE_GEMM_TYPE.get().lower()
    if env_gemm_type_str == "grouped":
        gemm_type = HummingGemmType.GROUPED_CONTIGUOUS
    else:
        gemm_type = HummingGemmType.INDEXED

    logger.info_once(f"Using {gemm_type.value} gemm for humming moe")

    return gemm_type


@dataclass
class HummingRunnerInput(RunnerInput):
    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    gemm_type: HummingGemmType
    expert_num_tokens: torch.Tensor | None = None
    expected_m: int | None = None
    hidden_states_scale: torch.Tensor | None = None
    apply_routed_scaling_factor: bool = True

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.HUMMING


@dataclass
class HummingRunnerOutput(RunnerOutput):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.HUMMING


@dataclass
class HummingMoeQuantInfo(MoeQuantInfo):
    layer: torch.nn.Module


def _humming_moe_runner_core_run_fake(
    moe_runner_id: int,
    gemm_type: str,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output_dtype: torch.dtype,
    expert_num_tokens: torch.Tensor | None = None,
    expected_m: int | None = None,
    hidden_states_scale: torch.Tensor | None = None,
    apply_routed_scaling_factor: bool = True,
) -> torch.Tensor:
    output_shape = hidden_states.shape
    if gemm_type == "grouped_masked" and hidden_states.ndim == 2:
        assert expert_num_tokens is not None
        num_experts = expert_num_tokens.shape[0]
        output_shape = (
            num_experts,
            hidden_states.shape[0] // num_experts,
            hidden_states.shape[-1],
        )
    # DeepEP can dispatch FP8 inputs, but the GEMMs return the model dtype.
    # Keep fake execution independent of the runtime runner registry.
    return hidden_states.new_empty(output_shape, dtype=output_dtype)


@register_custom_op(fake_impl=_humming_moe_runner_core_run_fake)
def humming_moe_runner_core_run(
    moe_runner_id: int,
    gemm_type: str,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output_dtype: torch.dtype,
    expert_num_tokens: torch.Tensor | None = None,
    expected_m: int | None = None,
    hidden_states_scale: torch.Tensor | None = None,
    apply_routed_scaling_factor: bool = True,
) -> torch.Tensor:
    runner = HummingRunnerCore.runner_cores[moe_runner_id]
    if gemm_type == "indexed":
        return runner._run_indexed_gemm(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            hidden_states_scale=hidden_states_scale,
            apply_routed_scaling_factor=apply_routed_scaling_factor,
        )
    elif gemm_type == "grouped_contiguous":
        return runner._run_grouped_contiguous_gemm(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            hidden_states_scale=hidden_states_scale,
            apply_routed_scaling_factor=apply_routed_scaling_factor,
        )
    elif gemm_type == "grouped_masked":
        assert expected_m is not None and expert_num_tokens is not None
        return runner._run_grouped_masked_gemm(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            expected_m=expected_m,
            expert_num_tokens=expert_num_tokens,
            hidden_states_scale=hidden_states_scale,
        )
    else:
        raise ValueError(f"Unknown gemm type: {gemm_type}")


class HummingRunnerCore(MoeRunnerCore):
    runner_cores: WeakValueDictionary = WeakValueDictionary()

    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        assert config.num_local_experts is not None
        assert config.num_experts is not None
        self.num_experts = config.num_local_experts
        self.global_num_experts = config.num_experts
        self.activation = config.activation
        self.swiglu_limit = config.swiglu_limit
        # The fused FP8 paths only support clamping before SiLU.
        self.post_silu_limit = (
            config.gemm1_clamp_limit
            if config.activation == "silu" and config.gemm1_alpha is None
            else None
        )
        self.layer: torch.nn.Module | None = None
        self.humming_gemm_configs = {}
        HummingRunnerCore.runner_cores[id(self)] = self

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.HUMMING

    def get_humming_gemm_configs(self, humming_gemm_type: HummingGemmType):
        if humming_gemm_type.value in self.humming_gemm_configs:
            return self.humming_gemm_configs[humming_gemm_type.value]

        compute_config = {
            "use_f16_accum": envs.SGLANG_HUMMING_USE_F16_ACCUM.get(),
            "gemm_type": humming_gemm_type.value,
        }
        w13_tuning_config = HummingMethod.get_default_tuning_configs(
            layer=self.layer,
            use_f16_accum=envs.SGLANG_HUMMING_USE_F16_ACCUM.get(),
            gemm_type=humming_gemm_type,
            sublayer_name="w13",
        )
        w2_tuning_config = HummingMethod.get_default_tuning_configs(
            layer=self.layer,
            use_f16_accum=envs.SGLANG_HUMMING_USE_F16_ACCUM.get(),
            gemm_type=humming_gemm_type,
            sublayer_name="w2",
        )
        # On SM90, short-K W4A8 indexed w2 (e.g. K=640, 5 K-stages) pays heavy
        # warp-specialization producer/consumer startup overhead; non-warp-spec
        # 3-stage 3-CTA/SM without stream-K is faster across low/mid batch sizes
        # while keeping block_m=8 (shared alignment with w13) and FP32 accum.
        from sglang.srt.runtime_context import get_platform

        w2_meta = self.layer.humming_metas["w2"]
        if (
            get_platform().is_sm90
            and humming_gemm_type == HummingGemmType.INDEXED
            and not envs.SGLANG_HUMMING_USE_F16_ACCUM.get()
            and w2_meta.a_dtype == dtypes.float8e4m3
            and w2_meta.b_dtype == dtypes.float4e2m1
            and w2_meta.shape_k <= 1024
            and w2_meta.shape_k % 128 == 0
            and w2_meta.shape_n % 256 == 0
        ):
            fast_w2_cfg = {
                "mma_type": "wgmma",
                "block_shape": [8, 256, 128],
                "warp_shape": [8, 32, 128],
                "num_stages": 3,
                "num_ctas_per_sm": 3,
                "use_stream_k": False,
                "use_warp_spec": False,
                "use_tma": False,
            }
            tail_cfgs = [
                [max(lo, 1024), hi, cfg]
                for lo, hi, cfg in w2_tuning_config
                if hi > 1024
            ]
            w2_tuning_config = [[0, 1024, fast_w2_cfg]] + tail_cfgs
        self.humming_gemm_configs[humming_gemm_type.value] = {
            "compute_config": compute_config,
            "w13_tuning_config": w13_tuning_config,
            "w2_tuning_config": w2_tuning_config,
            "compute_config_str": json.dumps(compute_config),
            "w13_tuning_config_str": json.dumps(w13_tuning_config),
            "w2_tuning_config_str": json.dumps(w2_tuning_config),
        }

        return self.humming_gemm_configs[humming_gemm_type.value]

    def estimate_local_valid_shape_m(
        self,
        topk_ids: torch.Tensor,
        expected_m: int | None = None,
    ):
        # estimate shape_m for kernel tuning
        if expected_m is not None:
            return expected_m * self.num_experts

        # TODO: update for EP and DP
        return topk_ids.nelement()

    def get_buffer_metas(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        gemm_type: HummingGemmType,
    ):
        num_experts = self.num_experts
        N = self.layer.intermediate_size_per_partition
        K = self.layer.hidden_size
        assert isinstance(num_experts, int)
        assert isinstance(N, int)
        assert isinstance(K, int)

        # hidden_states
        # (-> quanted_gate_up_input) (if not BF16/FP16 activation)
        # -> gate_up_output
        # -> activation_output
        # (-> quanted_down_input) (if not BF16/FP16 activation)
        # -> down_output
        # (-> output) (if not is_grouped_masked)
        # Neighboring nodes are required to utilize distinct workspaces.
        # The output must be derived from workspace1.

        is_grouped_masked = gemm_type == HummingGemmType.GROUPED_MASKED
        output_shape: tuple[int, ...]
        if gemm_type == HummingGemmType.GROUPED_MASKED:
            if hidden_states.ndim == 3:
                max_num_tokens = hidden_states.size(1)
            else:
                max_num_tokens = hidden_states.size(0) // num_experts
            input_shape_m = num_experts * max_num_tokens
            real_shape_m = num_experts * max_num_tokens
            output_shape = (num_experts, max_num_tokens, K)
        else:
            input_shape_m = hidden_states.size(0)
            real_shape_m = hidden_states.size(0) * topk_ids.size(1)
            if gemm_type == HummingGemmType.GROUPED_CONTIGUOUS:
                input_shape_m = real_shape_m
            output_shape = (hidden_states.size(0), K)

        down_input_size = N
        gate_up_dtype = self.layer.humming_metas["w13"].a_dtype
        down_dtype = self.layer.humming_metas["w2"].a_dtype
        c_dtype = self.layer.humming_metas["w13"].c_dtype
        output_dtype = dtypes.torch_dtype_map[c_dtype]
        gate_up_packing = max(8 // gate_up_dtype.num_bits, 1)
        down_packing = max(8 // down_dtype.num_bits, 1)

        buffer_metas = {
            "quanted_gate_up_input": {
                "shape": (input_shape_m, K // gate_up_packing),
                "dtype": dtypes.torch_dtype_map.get(gate_up_dtype, torch.uint8),
            },
            "gate_up_output": {
                "shape": (real_shape_m, N * 2),
                "dtype": output_dtype,
            },
            "activation_output": {
                "shape": (real_shape_m, down_input_size),
                "dtype": output_dtype,
            },
            "quanted_down_input": {
                "shape": (real_shape_m, down_input_size // down_packing),
                "dtype": dtypes.torch_dtype_map.get(down_dtype, torch.uint8),
            },
            "down_output": {
                "shape": output_shape if is_grouped_masked else (real_shape_m, K),
                "dtype": output_dtype,
            },
            "output": {
                "shape": output_shape,
                "dtype": output_dtype,
            },
        }

        required_buffers = []
        if gate_up_dtype.num_bits != 16:
            required_buffers.append("quanted_gate_up_input")
        required_buffers.append("gate_up_output")
        required_buffers.append("activation_output")
        if down_dtype.num_bits != 16:
            required_buffers.append("quanted_down_input")
        required_buffers.append("down_output")

        # grouped masked moe use down_output as output
        if gemm_type != HummingGemmType.GROUPED_MASKED:
            required_buffers.append("output")

        return buffer_metas, required_buffers

    def prepare_buffers(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        gemm_type: HummingGemmType,
    ) -> dict[str, torch.Tensor]:
        buffer_metas, required_buffers = self.get_buffer_metas(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            gemm_type=gemm_type,
        )

        # Assign buffers backwards so the final result lands in workspace 0.
        workspace_nbytes = [0, 0]
        layout = []
        for index, name in enumerate(reversed(required_buffers)):
            slot = index % 2
            meta = buffer_metas[name]
            shape, dtype = meta["shape"], meta["dtype"]
            numel = math.prod(shape)
            workspace_nbytes[slot] = max(workspace_nbytes[slot], numel * dtype.itemsize)
            layout.append((name, slot, shape, dtype, numel))

        workspace_dtype = self.layer.params_dtype
        workspaces = [
            torch.empty(nbytes // 2, dtype=workspace_dtype, device=hidden_states.device)
            for nbytes in workspace_nbytes
        ]
        buffers = {}
        if gemm_type == HummingGemmType.GROUPED_MASKED:
            # Keep the model-dtype output alias alongside the typed down_output.
            shape = buffer_metas["down_output"]["shape"]
            buffers["output"] = workspaces[0][: math.prod(shape)].view(shape)

        for name, slot, shape, dtype, numel in layout:
            workspace = workspaces[slot]
            if dtype != workspace_dtype:
                workspace = workspace.view(dtype)
            if numel != workspace.numel():
                workspace = workspace[:numel]
            buffers[name] = workspace.view(shape)

        return buffers

    def apply_activation(self, inputs: torch.Tensor, outputs: torch.Tensor):
        if self.post_silu_limit is not None:
            _silu_and_mul_clamp(inputs, outputs, self.post_silu_limit)
            return
        if self.activation == "silu" and self.swiglu_limit is not None:
            from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
                act_and_mul_triton,
            )

            in_2d = inputs.view(-1, inputs.shape[-1])
            out_2d = outputs.view(-1, outputs.shape[-1])
            act_and_mul_triton(
                gateup_output=in_2d,
                down_input=out_2d,
                config={},
                activation="silu",
                swiglu_limit=float(self.swiglu_limit),
            )
            return
        if self.activation == "silu":
            from sgl_kernel import silu_and_mul

            silu_and_mul(inputs, outputs)
        elif self.activation == "gelu":
            from sgl_kernel import gelu_and_mul

            gelu_and_mul(inputs, outputs)
        else:
            raise ValueError(f"Unsupported activation: {self.activation}")

    def _prepare_input(
        self,
        inputs: torch.Tensor,
        sublayer_name: str,
        quanted_input: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        meta = self.layer.humming_metas[sublayer_name]
        hadamard_block_size = self._get_hadamard_block_size(sublayer_name)
        if input_scale is not None:
            if hadamard_block_size > 1:
                raise ValueError("Humming Hadamard inputs require BF16 DeepEP dispatch")
            # DeepEP already supplies FP8 values with row-major FP32 group scales.
            meta.check_device(inputs.device)
            return inputs, input_scale, None

        quant_mode = meta.input_quant_mode
        token_scales = None
        if quant_mode.has_tensor_scale:
            scale_name = (
                meta.input_scale_2_name
                if quant_mode.has_secondary_scale
                else meta.input_scale_name
            )
            token_scales = getattr(self.layer, scale_name, None)
            if token_scales is None:
                raise ValueError(f"Humming {sublayer_name} requires {scale_name}")

        inputs, group_scales, token_scales = HummingMethod.may_process_input(
            layer=self.layer,
            inputs=inputs,
            outputs=quanted_input,
            token_scales=token_scales,
            hadamard_block_size=hadamard_block_size,
            m_major_scale=False,
            sublayer_name=sublayer_name,
        )
        input_scale = group_scales if quant_mode.has_group_scale else token_scales
        input_scale_2 = token_scales if quant_mode.has_secondary_scale else None
        return inputs, input_scale, input_scale_2

    def _get_hadamard_block_size(self, sublayer_name: str) -> int:
        weight_schemas = getattr(self.layer, "weight_schemas", {})
        weight_schema = weight_schemas.get(sublayer_name)
        return getattr(weight_schema, "hadamard_block_size", 0) or 0

    def _grouped_masked_act_quant(
        self,
        gate_up: torch.Tensor,
        expert_num_tokens: torch.Tensor,
        buffers: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        num_experts, max_tokens, two_i = gate_up.shape
        intermediate = two_i // 2
        w2_meta = self.layer.humming_metas["w2"]
        groups = intermediate // 128
        num_threads = intermediate // 8
        use_fused_masked_act_quant = (
            self.post_silu_limit is None
            and w2_meta.a_dtype == dtypes.float8e4m3
            and w2_meta.input_quant_mode == InputQuantizationMode.DynamicGroup
            and w2_meta.as_dtype == dtypes.float32
            and w2_meta.input_scale_group_size == 128
            and self._get_hadamard_block_size("w2") <= 1
            and self.activation == "silu"
            and gate_up.dtype == torch.bfloat16
            and intermediate % 256 == 0
            and num_threads <= 1024
            and num_experts <= min(256, num_threads)
        )
        if use_fused_masked_act_quant:
            from sglang.kernels.ops.moe.dsv4 import silu_and_mul_masked_post_quant

            down_input = torch.empty(
                (num_experts, max_tokens, intermediate),
                dtype=torch.float8_e4m3fn,
                device=gate_up.device,
            )
            down_scale = torch.empty(
                (num_experts, max_tokens, groups),
                dtype=torch.float32,
                device=gate_up.device,
            )
            silu_and_mul_masked_post_quant(
                gate_up,
                down_input,
                down_scale,
                128,
                expert_num_tokens,
                scale_ue8m0=False,
                topk=self.config.top_k,
                swiglu_limit=self.swiglu_limit,
            )
            return down_input.flatten(0, 1), down_scale.flatten(0, 1), None

        self.apply_activation(
            inputs=buffers["gate_up_output"],
            outputs=buffers["activation_output"],
        )
        return self._prepare_input(
            inputs=buffers["activation_output"],
            quanted_input=buffers.get("quanted_down_input"),
            sublayer_name="w2",
        )

    def _activate_and_prepare_w2_input(
        self,
        buffers: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        w2_meta = self.layer.humming_metas["w2"]
        gate_up_out = buffers["gate_up_output"]
        quanted_down = buffers.get("quanted_down_input")
        if (
            quanted_down is not None
            and self.post_silu_limit is None
            and w2_meta.a_dtype == dtypes.float8e4m3
            and w2_meta.input_quant_mode == InputQuantizationMode.DynamicGroup
            and w2_meta.as_dtype == dtypes.float32
            and w2_meta.input_scale_group_size == 128
            and self._get_hadamard_block_size("w2") <= 1
            and self.activation == "silu"
            and gate_up_out.dtype == torch.bfloat16
            and (gate_up_out.shape[-1] // 2) % 128 == 0
        ):
            from sglang.kernels.ops.quantization.per_token_group_quant import (
                per_token_group_quant,
            )

            # gate_up_output and quanted_down_input share workspace slot 0;
            # allocate a non-aliasing FP8 buffer for the fused read+write.
            down_q = torch.empty_like(quanted_down)
            down_scale = torch.empty(
                (gate_up_out.shape[0], (gate_up_out.shape[-1] // 2) // 128),
                dtype=torch.float32,
                device=gate_up_out.device,
            )
            inputs, input_scale = per_token_group_quant(
                gate_up_out,
                down_q,
                down_scale,
                group_size=128,
                scale_ue8m0=False,
                fuse_silu_and_mul=True,
                silu_and_mul_mode="legacy"
                if self.swiglu_limit is not None
                else "dense",
                swiglu_limit=(
                    float(self.swiglu_limit) if self.swiglu_limit is not None else 0.0
                ),
            )
            return inputs, input_scale, None

        self.apply_activation(
            inputs=gate_up_out,
            outputs=buffers["activation_output"],
        )
        return self._prepare_input(
            inputs=buffers["activation_output"],
            quanted_input=quanted_down,
            sublayer_name="w2",
        )

    def run(
        self,
        runner_input: HummingRunnerInput,
        quant_info: HummingMoeQuantInfo,
        running_state: dict,
        hooks: Optional[Any] = None,
    ) -> HummingRunnerOutput:
        self.layer = quant_info.layer
        if runner_input.hidden_states.size(0) == 0:
            return HummingRunnerOutput(
                hidden_states=torch.empty_like(
                    runner_input.hidden_states, dtype=self.config.params_dtype
                )
            )

        # Keep kernel selection opaque to torch.compile.
        output = humming_moe_runner_core_run(
            moe_runner_id=id(self),
            gemm_type=runner_input.gemm_type.value,
            hidden_states=runner_input.hidden_states,
            topk_weights=runner_input.topk_weights,
            topk_ids=runner_input.topk_ids,
            output_dtype=self.layer.params_dtype,
            expected_m=runner_input.expected_m,
            expert_num_tokens=runner_input.expert_num_tokens,
            hidden_states_scale=runner_input.hidden_states_scale,
            apply_routed_scaling_factor=runner_input.apply_routed_scaling_factor,
        )

        return HummingRunnerOutput(hidden_states=output)

    def _prepare_indexed_gemm_kwargs(
        self, topk_ids: torch.Tensor
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        configs = self.get_humming_gemm_configs(HummingGemmType.INDEXED)
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        alignments = {}
        gemm_kwargs = []
        for sublayer_name, top_k in (("w13", topk_ids.size(1)), ("w2", 1)):
            tuning_config = configs[f"{sublayer_name}_tuning_config"]
            for min_shape_m, max_shape_m, config in tuning_config:
                if min_shape_m < valid_shape_m <= max_shape_m:
                    moe_block_size = config["block_shape"][0]
                    break
            else:
                raise ValueError(
                    f"Cannot find {sublayer_name} MoE block size for shape {valid_shape_m}"
                )

            # Each kernel addresses expert IDs and sorted rows using its own M tile.
            # Heuristics can choose different tiles for the gate/up and down GEMMs.
            if moe_block_size not in alignments:
                alignments[moe_block_size] = moe_align_block_size(
                    topk_ids=topk_ids,
                    block_size=moe_block_size,
                    num_experts=self.num_experts,
                    ignore_invalid_expert=True,
                )
            sorted_ids, expert_ids, num_tokens_padded = alignments[moe_block_size]
            gemm_kwargs.append(
                {
                    "sorted_ids": sorted_ids,
                    "expert_ids": expert_ids,
                    "num_tokens_padded": num_tokens_padded,
                    "compute_config": configs["compute_config_str"],
                    "valid_shape_m": valid_shape_m,
                    "top_k": top_k,
                    "tuning_config": configs[f"{sublayer_name}_tuning_config_str"],
                }
            )

        return gemm_kwargs[0], gemm_kwargs[1]

    def _run_indexed_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
        apply_routed_scaling_factor: bool = True,
    ):
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        if hidden_states_scale is not None:
            hidden_states_scale = hidden_states_scale.reshape(
                -1, hidden_states_scale.size(-1)
            ).contiguous()
        buffers = self.prepare_buffers(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            gemm_type=HummingGemmType.INDEXED,
        )

        moe_kwargs1, moe_kwargs2 = self._prepare_indexed_gemm_kwargs(topk_ids)

        inputs, input_scale, input_scale_2 = self._prepare_input(
            inputs=hidden_states,
            input_scale=hidden_states_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            sublayer_name="w13",
        )

        HummingMethod.forward_layer(
            layer=self.layer,
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            sublayer_name="w13",
            **moe_kwargs1,
        )

        inputs, input_scale, input_scale_2 = self._activate_and_prepare_w2_input(
            buffers
        )

        HummingMethod.forward_layer(
            layer=self.layer,
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"].view(-1, hidden_states.size(-1)),
            sublayer_name="w2",
            **moe_kwargs2,
        )

        routed_scaling_factor = (
            self.config.routed_scaling_factor if apply_routed_scaling_factor else None
        )
        moe_fused_mul_sum(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            is_ep=self.num_experts != self.global_num_experts,
            routed_scaling_factor=routed_scaling_factor,
            outputs=buffers["output"],
        )

        return buffers["output"]

    def _run_grouped_contiguous_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        hidden_states_scale: torch.Tensor | None = None,
        apply_routed_scaling_factor: bool = True,
    ):
        configs = self.get_humming_gemm_configs(HummingGemmType.GROUPED_CONTIGUOUS)
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        buffers = self.prepare_buffers(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            gemm_type=HummingGemmType.GROUPED_CONTIGUOUS,
        )

        if hidden_states_scale is None:
            hidden_states, src2dst, expert_first_token_offset = moe_permute(
                inputs=hidden_states,
                topk_ids=topk_ids,
                num_experts=self.num_experts,
            )
        else:
            hidden_states_scale = hidden_states_scale.reshape(
                -1, hidden_states_scale.size(-1)
            ).contiguous()
            (
                hidden_states,
                hidden_states_scale,
                src2dst,
                expert_first_token_offset,
            ) = moe_permute_with_scale(
                inputs=hidden_states,
                input_scale=hidden_states_scale,
                topk_ids=topk_ids,
                num_experts=self.num_experts,
                outputs=buffers["quanted_gate_up_input"],
            )

        inputs, input_scale, input_scale_2 = self._prepare_input(
            inputs=hidden_states,
            input_scale=hidden_states_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            sublayer_name="w13",
        )

        HummingMethod.forward_layer(
            layer=self.layer,
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_first_token_offset,
            compute_config=configs["compute_config_str"],
            tuning_config=configs["w13_tuning_config_str"],
            sublayer_name="w13",
        )

        inputs, input_scale, input_scale_2 = self._activate_and_prepare_w2_input(
            buffers
        )

        HummingMethod.forward_layer(
            layer=self.layer,
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["down_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_first_token_offset,
            compute_config=configs["compute_config_str"],
            tuning_config=configs["w2_tuning_config_str"],
            sublayer_name="w2",
        )

        routed_scaling_factor = (
            self.config.routed_scaling_factor if apply_routed_scaling_factor else None
        )
        moe_unpermute(
            outputs=buffers["output"],
            inputs=buffers["down_output"],
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            src2dst=src2dst,
            routed_scaling_factor=routed_scaling_factor,
        )

        return buffers["output"]

    def _run_grouped_masked_gemm(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_num_tokens: torch.Tensor,
        expected_m: int,
        hidden_states_scale: torch.Tensor | None = None,
    ):
        configs = self.get_humming_gemm_configs(HummingGemmType.GROUPED_MASKED)
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids, expected_m)
        hidden_states = hidden_states.view(-1, hidden_states.size(-1))
        if hidden_states_scale is not None:
            hidden_states_scale = hidden_states_scale.reshape(
                -1, hidden_states_scale.size(-1)
            ).contiguous()

        buffers = self.prepare_buffers(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            gemm_type=HummingGemmType.GROUPED_MASKED,
        )

        inputs, input_scale, input_scale_2 = self._prepare_input(
            inputs=hidden_states,
            input_scale=hidden_states_scale,
            quanted_input=buffers.get("quanted_gate_up_input", None),
            sublayer_name="w13",
        )

        HummingMethod.forward_layer(
            layer=self.layer,
            inputs=inputs,
            input_scale=input_scale,
            input_scale_2=input_scale_2,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=configs["compute_config_str"],
            tuning_config=configs["w13_tuning_config_str"],
            sublayer_name="w13",
        )

        gate_up = buffers["gate_up_output"].view(
            expert_num_tokens.shape[0],
            -1,
            buffers["gate_up_output"].shape[-1],
        )
        down_input, down_scale, down_scale_2 = self._grouped_masked_act_quant(
            gate_up, expert_num_tokens, buffers
        )

        HummingMethod.forward_layer(
            layer=self.layer,
            inputs=down_input,
            input_scale=down_scale,
            input_scale_2=down_scale_2,
            outputs=buffers["down_output"].view(-1, hidden_states.size(-1)),
            valid_shape_m=valid_shape_m,
            expert_layout=expert_num_tokens,
            compute_config=configs["compute_config_str"],
            tuning_config=configs["w2_tuning_config_str"],
            sublayer_name="w2",
        )

        return buffers["down_output"]


@register_fused_func("none", "humming")
def fused_experts_none_to_humming(
    dispatch_output: StandardDispatchOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights

    runner_input = HummingRunnerInput(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        gemm_type=get_standard_humming_moe_gemm_type(),
    )

    # ``humming_moe_runner_core_run`` resolves the runner through
    # ``HummingRunnerCore.runner_cores[id(self)]`` and torch.compile bakes that
    # id into the graph. A per-call core would be dropped right after this call
    # (the registry is a WeakValueDictionary), so a replayed graph could miss
    # the entry or resolve an unrelated runner, leaving ``layer`` unset. Keep
    # one core per layer and bind the layer eagerly.
    runner_core = getattr(quant_info.layer, "_humming_standard_runner_core", None)
    if runner_core is None:
        runner_core = HummingRunnerCore(runner_config)
        runner_core.layer = quant_info.layer
        quant_info.layer._humming_standard_runner_core = runner_core

    runner_output = runner_core.run(runner_input, quant_info, {})

    return StandardCombineInput(hidden_states=runner_output.hidden_states)


def _validate_deepep_dispatch_input(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    layer: torch.nn.Module,
) -> None:
    expects_fp8 = layer._humming_uses_deepep_fp8_dispatch
    is_fp8 = hidden_states.dtype == torch.float8_e4m3fn
    if not expects_fp8:
        if is_fp8 or hidden_states_scale is not None:
            raise ValueError(
                "DeepEP returned FP8 input while Humming is configured for BF16 "
                "dispatch."
            )
        return

    if not is_fp8 or hidden_states_scale is None:
        raise ValueError(
            "Humming expected DeepEP FP8 hidden states and group-128 scales."
        )

    expected_groups, remainder = divmod(hidden_states.size(-1), 128)
    if (
        remainder != 0
        or hidden_states_scale.dtype != torch.float32
        or hidden_states_scale.size(-1) != expected_groups
        or hidden_states_scale.numel() != hidden_states.numel() // 128
    ):
        raise ValueError(
            "Humming requires row-major FP32 DeepEP scales with group size 128."
        )
    meta = layer.humming_metas["w13"]
    has_fp8_group_input = (
        meta.a_dtype == dtypes.float8e4m3 and meta.input_scale_group_size == 128
    )
    has_fp32_dynamic_scales = (
        meta.input_quant_mode == InputQuantizationMode.DynamicGroup
        and meta.as_dtype == dtypes.float32
    )
    if not has_fp8_group_input or not has_fp32_dynamic_scales:
        raise ValueError(
            "Humming w13 must use dynamic FP8 group-128 FP32 input scales."
        )


@register_pre_permute("deepep_ll", "humming")
def pre_permute_deepep_ll_to_humming(
    dispatch_output: DeepEPLLDispatchOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> HummingRunnerInput:
    hidden_states = dispatch_output.hidden_states
    topk_ids = dispatch_output.topk_ids
    topk_weights = dispatch_output.topk_weights
    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights
    _validate_deepep_dispatch_input(
        hidden_states, dispatch_output.hidden_states_scale, quant_info.layer
    )

    return HummingRunnerInput(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids.int(),
        expert_num_tokens=dispatch_output.masked_m,
        expected_m=dispatch_output.expected_m,
        gemm_type=HummingGemmType.GROUPED_MASKED,
        hidden_states_scale=dispatch_output.hidden_states_scale,
        apply_routed_scaling_factor=False,
    )


@register_post_permute("humming", "deepep_ll")
def post_permute_humming_to_deepep_ll(
    runner_output: HummingRunnerOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepEPLLCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLCombineInput

    # Pass raw topk_weights to the DeepEP LL combine (matching the deep_gemm
    # runner): the model applies routed_scaling_factor once on the combined
    # output (e.g. DeepSeek's op_output does so unconditionally on the EP
    # path). Pre-scaling here would double-apply it (s^2 on the routed branch)
    return DeepEPLLCombineInput(
        hidden_states=runner_output.hidden_states,
        topk_ids=running_state["topk_ids"],
        topk_weights=running_state["topk_weights"],
    )


@register_pre_permute("deepep_normal", "humming")
def pre_permute_deepep_normal_to_humming(
    dispatch_output: DeepEPNormalDispatchOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> HummingRunnerInput:
    hidden_states = dispatch_output.hidden_states
    topk_ids = dispatch_output.topk_ids
    topk_weights = dispatch_output.topk_weights
    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights
    _validate_deepep_dispatch_input(
        hidden_states, dispatch_output.hidden_states_scale, quant_info.layer
    )

    return HummingRunnerInput(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids.int(),
        gemm_type=get_standard_humming_moe_gemm_type(),
        hidden_states_scale=dispatch_output.hidden_states_scale,
        apply_routed_scaling_factor=False,
    )


@register_post_permute("humming", "deepep_normal")
def post_permute_humming_to_deepep_normal(
    runner_output: HummingRunnerOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepEPNormalCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPNormalCombineInput

    return DeepEPNormalCombineInput(
        hidden_states=runner_output.hidden_states,
        topk_ids=running_state["topk_ids"],
        topk_weights=running_state["topk_weights"],
    )


@register_pre_permute("standard", "humming")
def pre_permute_standard_to_humming(
    dispatch_output: StandardDispatchOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> HummingRunnerInput:
    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights

    return HummingRunnerInput(
        hidden_states=hidden_states,
        topk_weights=topk_weights,
        topk_ids=topk_ids.int(),
        gemm_type=get_standard_humming_moe_gemm_type(),
    )


@register_post_permute("humming", "standard")
def post_permute_humming_to_standard(
    runner_output: HummingRunnerOutput,
    quant_info: HummingMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    return StandardCombineInput(hidden_states=runner_output.hidden_states)
