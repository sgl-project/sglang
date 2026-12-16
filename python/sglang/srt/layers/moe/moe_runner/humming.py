from __future__ import annotations

import contextvars
import json
import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator, Optional
from weakref import WeakValueDictionary

import torch

from sglang.kernels.ops.activation.silu_mul_fp8_row_quant import silu_mul_fp8_row_quant
from sglang.kernels.ops.moe.ep_moe_kernels import (
    moe_permute,
    moe_permute_with_scale,
    moe_unpermute,
)
from sglang.kernels.ops.moe.fp8_row_quant import fp8_row_quant
from sglang.kernels.ops.moe.moe_fused_mul_sum import (
    moe_fused_mul_sum,
    moe_fused_mul_sum_scatter,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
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
from sglang.srt.layers.moe.moe_runner.humming_overlay import installed_overlay
from sglang.srt.layers.moe.moe_runner.humming_tuned_configs import (
    lookup_tuned_tables,
    tuned_layer_key,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import get_forward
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


class HummingDeferredMulSum:
    """The routed weighted sum an indexed-GEMM run skipped inside
    humming_deferred_mul_sum_context; mul_sum_kwargs stays None when no run
    deferred (another runner, gemm type or an empty batch)."""

    def __init__(self) -> None:
        self.mul_sum_kwargs: Optional[dict[str, Any]] = None

    def finalize_with_shared_add(self, shared: Optional[torch.Tensor]) -> torch.Tensor:
        """The routed output with ``shared`` added in the same kernel, bitwise
        the non-deferred output followed by ``routed += shared``."""
        assert self.mul_sum_kwargs is not None
        return moe_fused_mul_sum(**self.mul_sum_kwargs, shared=shared)

    def write_rows_with_shared_add(
        self, rows: slice, *, outputs: torch.Tensor, shared: torch.Tensor
    ) -> None:
        """``finalize_with_shared_add(...)[rows]`` written into ``outputs``, with
        ``shared`` holding only those rows; bitwise the same rows."""
        assert self.mul_sum_kwargs is not None
        kwargs = self.mul_sum_kwargs
        moe_fused_mul_sum(
            inputs=kwargs["inputs"][rows],
            topk_weights=kwargs["topk_weights"][rows],
            topk_ids=kwargs["topk_ids"][rows],
            is_ep=kwargs["is_ep"],
            routed_scaling_factor=kwargs["routed_scaling_factor"],
            outputs=outputs,
            shared=shared,
        )

    def write_all_rows_with_shared_add(
        self, *, rows: int, rank: int, outputs: list, shared: list
    ) -> None:
        """write_rows_with_shared_add of every row block p (rows ``[p * rows,
        (p + 1) * rows)`` into ``outputs[p]`` with ``shared[p]``) in one launch,
        targets after ``rank`` first; bitwise the same rows."""
        assert self.mul_sum_kwargs is not None
        kwargs = self.mul_sum_kwargs
        moe_fused_mul_sum_scatter(
            kwargs["inputs"],
            kwargs["topk_weights"],
            kwargs["topk_ids"],
            rows=rows,
            rank=rank,
            outputs=outputs,
            shared=shared,
            routed_scaling_factor=kwargs["routed_scaling_factor"],
        )


_deferred_mul_sum: contextvars.ContextVar[Optional[HummingDeferredMulSum]] = (
    contextvars.ContextVar("humming_deferred_mul_sum", default=None)
)


@contextmanager
def humming_deferred_mul_sum_context() -> Iterator[HummingDeferredMulSum]:
    """Indexed-GEMM runs inside return their (unwritten) output buffer and leave
    the final weighted sum to ``finalize_with_shared_add``."""
    deferred = HummingDeferredMulSum()
    token = _deferred_mul_sum.set(deferred)
    try:
        yield deferred
    finally:
        _deferred_mul_sum.reset(token)


# moe_align_block_size results by block size, from precompute_indexed_alignments
# of the topk_ids the run inside the context uses.
_precomputed_alignments: contextvars.ContextVar[Optional[dict[int, tuple]]] = (
    contextvars.ContextVar("humming_precomputed_alignments", default=None)
)


@contextmanager
def humming_precomputed_alignments_context(
    alignments: Optional[dict[int, tuple]],
) -> Iterator[None]:
    """Indexed-GEMM runs inside take ``alignments[block_size]`` instead of calling
    moe_align_block_size again, for a caller that computed it on another stream
    (and joined that stream) from the same top-k ids. Same function on the same
    input, so the GEMMs see the same bits."""
    token = _precomputed_alignments.set(alignments)
    try:
        yield
    finally:
        _precomputed_alignments.reset(token)


def _prepare_dispatcher_local_expert_mapping(experts_layer: torch.nn.Module) -> None:
    """Initialize StandardDispatcher.local_expert_mapping on the caller's stream
    before forking Stage 2 onto a side stream, avoiding cross-stream allocation."""
    dispatcher = getattr(experts_layer, "dispatcher", None)
    if dispatcher is None:
        return
    try:
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    except ImportError:
        return
    if (
        isinstance(dispatcher, StandardDispatcher)
        and dispatcher.moe_ep_size > 1
        and not dispatcher.skip_local_expert_mapping
        and dispatcher.local_expert_mapping is None
    ):
        dispatcher.local_expert_mapping = dispatcher._build_local_expert_mapping()


def _resolve_post_dispatch_topk_ids(
    experts_layer: torch.nn.Module, topk_ids: torch.Tensor
) -> Optional[torch.Tensor]:
    """Return the exact ``topk_ids`` tensor that ``HummingRunnerCore`` will see
    after token dispatch, or None if dispatch cannot be mirrored safely."""
    dispatcher = getattr(experts_layer, "dispatcher", None)
    if dispatcher is None:
        return topk_ids
    try:
        from sglang.srt.layers.dp_attention import (
            dp_moe_pad_rows_enabled,
            is_dp_max_padding,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _MASK_DP_PAD_MOE,
            StandardDispatcher,
            _map_topk_ids_to_local_experts,
        )
        from sglang.srt.layers.moe.utils import (
            should_use_flashinfer_cutlass_moe_fp4_allgather,
        )
        from sglang.srt.runtime_context import get_forward
    except ImportError:
        return None
    if not isinstance(dispatcher, StandardDispatcher):
        return None
    if should_use_flashinfer_cutlass_moe_fp4_allgather() or dispatcher.use_aiter_moe_runner:
        return None
    if _MASK_DP_PAD_MOE and is_dp_max_padding():
        return None
    fwd = get_forward()
    if (
        fwd.dp_moe_live_rows is not None and dp_moe_pad_rows_enabled()
    ) or fwd.dp_moe_request_counts is not None:
        return None
    if dispatcher.moe_ep_size > 1 and not dispatcher.skip_local_expert_mapping:
        if dispatcher.local_expert_mapping is None:
            dispatcher.local_expert_mapping = dispatcher._build_local_expert_mapping()
        return _map_topk_ids_to_local_experts(topk_ids, dispatcher.local_expert_mapping)
    if dispatcher.local_expert_mapping is not None and not dispatcher.skip_local_expert_mapping:
        return _map_topk_ids_to_local_experts(topk_ids, dispatcher.local_expert_mapping)
    return topk_ids


def humming_precompute_indexed_alignments(
    experts_layer: torch.nn.Module, topk_ids: torch.Tensor
) -> Optional[dict[int, tuple]]:
    """moe_align_block_size of post-dispatch ``topk_ids`` for the block sizes
    the indexed run will ask for, to hand back through
    humming_precomputed_alignments_context. None when ``experts_layer`` does
    not run indexed Humming GEMMs or dispatch remapping cannot be mirrored."""
    runner = experts_layer.runner
    core = None if runner is None else runner.runner_core
    if not isinstance(core, HummingRunnerCore):
        return None
    if envs.SGLANG_HUMMING_MOE_GEMM_TYPE.get().lower() == "grouped":
        return None
    effective_topk_ids = _resolve_post_dispatch_topk_ids(experts_layer, topk_ids)
    if effective_topk_ids is None:
        return None
    return core.precompute_indexed_alignments(effective_topk_ids, layer=experts_layer)


try:
    from humming import dtypes
    from humming.config import GemmType as HummingGemmType
    from humming.config import InputQuantizationMode
    from humming.layer import HummingMethod

    _humming_available = True
except ModuleNotFoundError:
    _humming_available = False


def get_standard_humming_moe_gemm_type() -> HummingGemmType:
    env_gemm_type_str = envs.SGLANG_HUMMING_MOE_GEMM_TYPE.get().lower()
    if env_gemm_type_str == "grouped":
        gemm_type = HummingGemmType.GROUPED_CONTIGUOUS
    else:
        gemm_type = HummingGemmType.INDEXED

    logger.info_once(f"Using {gemm_type.value} gemm for humming moe")

    return gemm_type


def _is_dynamic_row_fp8(meta) -> bool:
    """Dynamic per-row float8e4m3 input with a float32 scale, the format fp8_row_quant writes."""
    return (
        meta.a_dtype == dtypes.float8e4m3
        and meta.input_quant_mode == InputQuantizationMode.DynamicToken
        and meta.as_dtype == dtypes.float32
    )


def _row_quantizable(meta, inputs: torch.Tensor) -> bool:
    return (
        inputs.dtype in (torch.bfloat16, torch.float16)
        and inputs.stride(-1) == 1
        and _is_dynamic_row_fp8(meta)
    )


def _row_quant_input(
    inputs: torch.Tensor, quanted_input: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp8_row_quant of ``inputs``, keeping their shape (3D for grouped-masked inputs)."""
    rows = inputs.reshape(-1, inputs.shape[-1])
    out = quanted_input.view(rows.shape) if quanted_input is not None else None
    q, scale = fp8_row_quant(rows, out=out)
    return q.view(inputs.shape), scale


def humming_quant_input_rows(
    experts_layer: torch.nn.Module, x: torch.Tensor
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """fp8_row_quant of the bf16 rows ``x`` for the w13 input: ``(q, scale)``, q fp8
    e4m3 [rows, K] and scale fp32 [rows, 1], or None when w13 takes another input format.

    Row-local: quantizing any rows gives exactly those rows of quantizing all of
    them, so a CP rank may quantize its own rows before the gather; the runner
    takes the gathered pair as ``pre_quant_input`` with the fp8 ``q`` as the
    hidden states, bitwise the bf16-input run."""
    if not _humming_available:
        return None
    meta = experts_layer.humming_metas.get("w13")
    rows = x.reshape(-1, x.shape[-1])
    if meta is None or not _row_quantizable(meta, rows):
        return None
    q, scale = _row_quant_input(rows)
    return q, scale.reshape(q.shape[0], -1)


def humming_supports_row_pre_quant(experts_layer: torch.nn.Module) -> bool:
    """Whether ``experts_layer`` consumes dynamic per-row FP8 ``(q, scale)`` on
    the SM90 Humming path without Hadamard preprocessing."""
    if not _humming_available or not dsv41_sm90_on("moe"):
        return False
    humming_metas = getattr(experts_layer, "humming_metas", None)
    if not humming_metas:
        return False
    meta = humming_metas.get("w13")
    if meta is None or not _is_dynamic_row_fp8(meta):
        return False
    weight_schemas = getattr(experts_layer, "weight_schemas", {})
    weight_schema = weight_schemas.get("w13")
    hadamard_block_size = getattr(weight_schema, "hadamard_block_size", 0) or 0
    return hadamard_block_size <= 1


def _pre_quant_scale(dispatch_output) -> Optional[torch.Tensor]:
    """The scale of a standard dispatch whose hidden states arrive quantized by
    humming_quant_input_rows (fp8, with the pair as ``hidden_states_pre_quant``),
    else None; a bf16 dispatch keeps quantizing inside the runner."""
    pre_quant = dispatch_output.hidden_states_pre_quant
    if dispatch_output.hidden_states.dtype != torch.float8_e4m3fn or pre_quant is None:
        return None
    assert pre_quant[0].shape == dispatch_output.hidden_states.shape
    return pre_quant[1]


def _without_stream_k(configs):
    """``configs`` ([[lo, hi, cfg], ...]) with every tile config data-parallel.

    Humming's stream-K epilogue adds a tile's K slices into the bf16 output in
    place and in arrival order, so the result depends on timing and rounds each
    partial to bf16; on the H20 W4A8 MoE short prompts' first tokens then
    changed run to run and, without a BOS token, collapsed to unrelated tokens.
    """
    return [
        [lo, hi, {**cfg, "use_stream_k": False} if cfg.get("use_stream_k") else cfg]
        for lo, hi, cfg in configs
    ]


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
            topk_weights=topk_weights,
            expected_m=expected_m,
            expert_num_tokens=expert_num_tokens,
            hidden_states_scale=hidden_states_scale,
        )
    else:
        raise ValueError(f"Unknown gemm type: {gemm_type}")


class HummingRunnerCore(MoeRunnerCore):
    runner_cores: WeakValueDictionary = WeakValueDictionary()
    _sm90_moe = False

    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        assert config.num_local_experts is not None
        assert config.num_experts is not None
        self.num_experts = config.num_local_experts
        self.global_num_experts = config.num_experts
        self.activation = config.activation
        self.swiglu_limit = config.swiglu_limit
        self.layer: torch.nn.Module | None = None
        self.humming_gemm_configs = {}
        # The DeepSeek-V4.1 SM90 path: H20 tile tables, no stream-K, and the gate/up
        # activation fused with the per-row FP8 quant of the down-projection input.
        self._sm90_moe = dsv41_sm90_on("moe")
        self._sm90_role = dsv41_sm90_role()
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
        tuned_tables = (
            self._sm90_tuned_tables(humming_gemm_type) if self._sm90_moe else None
        )
        if tuned_tables is not None:
            w13_tuning_config, w2_tuning_config = tuned_tables
        else:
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
        if self._sm90_moe:
            w13_tuning_config = _without_stream_k(w13_tuning_config)
            w2_tuning_config = _without_stream_k(w2_tuning_config)
        self.humming_gemm_configs[humming_gemm_type.value] = {
            "compute_config": compute_config,
            "w13_tuning_config": w13_tuning_config,
            "w2_tuning_config": w2_tuning_config,
            "compute_config_str": json.dumps(compute_config),
            "w13_tuning_config_str": json.dumps(w13_tuning_config),
            "w2_tuning_config_str": json.dumps(w2_tuning_config),
        }

        return self.humming_gemm_configs[humming_gemm_type.value]

    def _sm90_tuned_tables(self, humming_gemm_type: HummingGemmType):
        # The tables were measured with fp32 accumulation.
        if envs.SGLANG_HUMMING_USE_F16_ACCUM.get():
            return None
        metas = self.layer.humming_metas
        return lookup_tuned_tables(
            key=tuned_layer_key(
                w13_meta=metas["w13"],
                w2_meta=metas["w2"],
                gemm_type=humming_gemm_type.value,
            ),
            device_name=torch.cuda.get_device_name(),
            role=self._sm90_role,
            overlay=installed_overlay(),
        )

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

        if (
            self._sm90_moe
            and hadamard_block_size <= 1
            and _row_quantizable(meta, inputs)
        ):
            return *_row_quant_input(inputs, quanted_input), None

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
            w2_meta.a_dtype == dtypes.float8e4m3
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

    def _w2_input(
        self, buffers: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """The W2 input and its scales from the gate/up output (indexed and grouped
        contiguous runs)."""
        if self._sm90_moe and self._act_quant_is_fusable():
            gate_up = buffers["gate_up_output"]
            # quanted_down_input shares a workspace with gate_up_output, which
            # the fused kernel is still reading.
            out = torch.empty(
                (gate_up.shape[0], gate_up.shape[1] // 2),
                dtype=torch.float8_e4m3fn,
                device=gate_up.device,
            )
            q, scale = silu_mul_fp8_row_quant(
                gate_up, swiglu_limit=self.swiglu_limit, out=out
            )
            return q, scale, None
        self.apply_activation(
            inputs=buffers["gate_up_output"],
            outputs=buffers["activation_output"],
        )
        return self._prepare_input(
            inputs=buffers["activation_output"],
            quanted_input=buffers.get("quanted_down_input"),
            sublayer_name="w2",
        )

    def _act_quant_is_fusable(self) -> bool:
        """Whether apply_activation + the W2 input quant is the Triton SwiGLU
        and fp8_row_quant on BF16 gate/up output, which silu_mul_fp8_row_quant
        reproduces bitwise."""
        w13_meta = self.layer.humming_metas["w13"]
        return (
            self.activation == "silu"
            and self.swiglu_limit is not None
            and w13_meta.c_dtype == dtypes.bfloat16
            and _is_dynamic_row_fp8(self.layer.humming_metas["w2"])
            and self._get_hadamard_block_size("w2") <= 1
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

    def _indexed_block_sizes(
        self, configs: dict[str, Any], valid_shape_m: int
    ) -> list[int]:
        block_sizes = []
        for sublayer_name in ("w13", "w2"):
            tuning_config = configs[f"{sublayer_name}_tuning_config"]
            for min_shape_m, max_shape_m, config in tuning_config:
                if min_shape_m < valid_shape_m <= max_shape_m:
                    block_sizes.append(config["block_shape"][0])
                    break
            else:
                raise ValueError(
                    f"Cannot find {sublayer_name} MoE block size for shape {valid_shape_m}"
                )
        return block_sizes

    def _indexed_alignments(
        self, topk_ids: torch.Tensor, block_sizes: list[int]
    ) -> dict[int, tuple]:
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        pre = _precomputed_alignments.get()
        alignments: dict[int, tuple] = (
            {} if pre is None else {b: pre[b] for b in block_sizes if b in pre}
        )
        if (
            block_sizes == [32, 16]
            and not alignments
            and envs.SGLANG_OPT_DSV41_SHARE_HUMMING_HIST.get()
            and self._sm90_moe
            and self._sm90_role in ("decode", "mix")
        ):
            from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
                maybe_align_32_16,
            )

            pair = maybe_align_32_16(topk_ids, self.num_experts)
            if pair is not None:
                alignments[32], alignments[16] = pair
        for moe_block_size in block_sizes:
            if moe_block_size not in alignments:
                alignments[moe_block_size] = moe_align_block_size(
                    topk_ids=topk_ids,
                    block_size=moe_block_size,
                    num_experts=self.num_experts,
                    ignore_invalid_expert=True,
                )
        return alignments

    def precompute_indexed_alignments(
        self, topk_ids: torch.Tensor, *, layer: torch.nn.Module
    ) -> Optional[dict[int, tuple]]:
        """_indexed_alignments of ``topk_ids`` ahead of the run that consumes it,
        for humming_precomputed_alignments_context. None when the tile tables do
        not resolve a block size for this shape, so the run computes its own."""
        self.layer = layer
        configs = self.get_humming_gemm_configs(HummingGemmType.INDEXED)
        try:
            block_sizes = self._indexed_block_sizes(
                configs, self.estimate_local_valid_shape_m(topk_ids)
            )
        except ValueError:
            return None
        return self._indexed_alignments(topk_ids, block_sizes)

    def _prepare_indexed_gemm_kwargs(
        self, topk_ids: torch.Tensor
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        configs = self.get_humming_gemm_configs(HummingGemmType.INDEXED)
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)

        gemms = (("w13", topk_ids.size(1)), ("w2", 1))
        block_sizes = HummingRunnerCore._indexed_block_sizes(self, configs, valid_shape_m)
        alignments = HummingRunnerCore._indexed_alignments(self, topk_ids, block_sizes)

        gemm_kwargs = []
        for (sublayer_name, top_k), moe_block_size in zip(gemms, block_sizes):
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

        inputs, input_scale, input_scale_2 = self._w2_input(buffers)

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
        mul_sum_kwargs = dict(
            inputs=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            # Idle-DP masking also leaves unwritten -1 expert outputs without EP.
            # Preserve the original non-EP path outside that dispatch scope.
            is_ep=(
                self.num_experts != self.global_num_experts
                or get_forward().dp_moe_request_counts is not None
                or get_forward().dp_moe_live_rows is not None
            ),
            routed_scaling_factor=routed_scaling_factor,
            outputs=buffers["output"],
        )
        deferred = _deferred_mul_sum.get()
        if deferred is not None:
            deferred.mul_sum_kwargs = mul_sum_kwargs
        else:
            moe_fused_mul_sum(**mul_sum_kwargs)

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

        inputs, input_scale, input_scale_2 = self._w2_input(buffers)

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
        topk_weights: torch.Tensor,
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
        hidden_states_scale=_pre_quant_scale(dispatch_output),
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
        hidden_states_scale=_pre_quant_scale(dispatch_output),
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
