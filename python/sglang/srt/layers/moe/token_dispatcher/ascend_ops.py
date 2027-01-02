"""Ascend Ops MoE communication dispatcher.

Expert regrouping is handled by the Ascend runner hooks. This module owns the
AllGather, AllToAllV and MC2 communication paths and selects the fused MegaMoE path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Optional
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import reduce_scatter_single
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe.routing import (
    INT8_QUANT_MODE,
    MXFP8_QUANT_MODE,
    ROUTING_QUANT_MODES,
    normalize_mxfp_scale,
    npu_moe_finalize_routing,
    npu_moe_init_routing,
)
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import (
    ascend_allgather_row_sizes_for_batch,
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
    is_dp_attention_enabled,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import AscendOpsConfig, DispatcherOutputDtype
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_forward,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
)
from sglang.srt.utils import is_npu

if is_npu():
    import torch_npu
    from sgl_kernel_npu.operators import quant as npu_quant_ops

# Routing and MC2 use different quant-mode enums.
_MC2_QUANT_MODE = {
    DispatcherOutputDtype.BF16: 0,
    DispatcherOutputDtype.INT8: 2,
    DispatcherOutputDtype.MXFP8: 4,
}

_QUANT_MODES = {
    "routing": ROUTING_QUANT_MODES,
    "mc2": _MC2_QUANT_MODE,
}

# MC2 expects an ATen ScalarType integer for ``y_dtype``.
_TORCH_DTYPE_TO_ATEN = {
    torch.int8: 1,
    torch.int32: 3,
    torch.float16: 5,
    torch.float32: 6,
    torch.bfloat16: 15,
    torch.bits8: 21,
    torch.float8_e5m2: 23,
    torch.float8_e4m3fn: 24,
}


class AscendOpsDispatchOutput(NamedTuple):
    """Dispatcher output shared by the Ascend execution paths."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_weights: Optional[torch.Tensor]
    topk_ids: Optional[torch.Tensor]
    expert_tokens: Optional[torch.Tensor]
    group_list_type: int
    exec_mode: str
    forward_state: AscendOpsForwardState
    quant_mode: int = -1
    recv_counts: Optional[torch.Tensor] = None

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.ASCEND_OPS


class AscendOpsCombineInput(NamedTuple):
    """Expert output consumed by the matching Ascend Ops combine path."""

    hidden_states: torch.Tensor
    forward_state: AscendOpsForwardState

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.ASCEND_OPS


@dataclass
class _MC2State:
    """Per-forward metadata required by MC2 combine."""

    num_tokens: int
    assist_info_for_combine: torch.Tensor
    ep_send_counts: torch.Tensor
    x_active_mask: Optional[torch.Tensor]
    expand_scales: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    copy_expert_input: torch.Tensor | None = None


@dataclass
class _AllGatherState:
    group: Any
    row_sizes: list[int]
    input_dtype: torch.dtype
    topk_weights: Optional[torch.Tensor] = None
    expanded_row_idx: Optional[torch.Tensor] = None


@dataclass
class _AllToAllVState:
    group: Any
    input_splits: list[int]
    output_splits: list[int]
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    expanded_row_idx: torch.Tensor
    hidden_shape: torch.Size
    local_expanded_row_idx: Optional[torch.Tensor] = None


@dataclass
class _MegaMoEState:
    group: Any
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    # Size of the single shared EP buffer. Both phases reuse it: the provider
    # registers peermem per process group, so a second buffer on the same group
    # makes the MegaMoE tiling fail with "Failed to get peermem base".
    buffer_capacity: int
    valid_topk_ids: bool = False
    ep_size: int = 0


AscendOpsForwardState = _MC2State | _AllGatherState | _AllToAllVState | _MegaMoEState


class AscendOpsDispatcher(BaseDispatcher):
    """Select and execute an Ascend dispatch/combine path."""

    def __init__(
        self,
        moe_runner_config: MoeRunnerConfig,
        moe_ascend_ops_config: Optional[AscendOpsConfig] = None,
    ) -> None:
        super().__init__()
        self.moe_ascend_ops_config = moe_ascend_ops_config or AscendOpsConfig()
        parallel = get_parallel()
        self.tp_group = parallel.tp_group.device_group
        self.ep_coordinator = parallel.moe_ep_group
        self.ep_group = self.ep_coordinator.device_group
        self.ep_size = self.ep_coordinator.world_size
        self.ep_rank = self.ep_coordinator.rank_in_group
        self.num_experts = moe_runner_config.num_experts
        self.num_local_experts = moe_runner_config.num_local_experts
        self.copy_expert_num = 0
        self.top_k = moe_runner_config.top_k
        self.hidden_size = moe_runner_config.hidden_size
        self.quant_config: Optional[dict] = None
        self._ep_comm_name: Optional[str] = None
        self._pad_buffers: dict[tuple, tuple] = {}
        if self.moe_ascend_ops_config.uses_fused_op:
            self._init_fused_op(moe_runner_config)
        self._mc2_capacity = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        self._mc2_mask = None
        if (
            self.moe_ascend_ops_config.decode == "low_latency"
            and self._mc2_capacity > 0
        ):
            # All decode graph sizes take a slice of the same true/false table.
            self._mc2_mask = (
                torch.arange(2 * self._mc2_capacity, device="npu") < self._mc2_capacity
            )
        if self.moe_ascend_ops_config.prefill == "allgather":
            if not (
                parallel.tp_size == parallel.moe_ep_size
                and self.num_local_experts * self.ep_size == self.num_experts
            ):
                raise ValueError(
                    "NPU AllGather requires TP=EP and contiguous expert "
                    "placement (per-rank fused shared slots included)"
                )

    def _needs_arch22_draft_fallback(self, config: MoeRunnerConfig) -> bool:
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        # Draft construction can precede the target's first buffer allocation.
        geometries = get_buffer("ascend_ops_arch22_geometry", WeakKeyDictionary)
        geometry = (
            self.num_experts,
            self._fused_buffer_capacity,
            self.top_k,
            self.hidden_size,
            config.intermediate_size_per_partition,
            isinstance(config.layer.w2_kernel, NPUUnquantMoEMethod),
        )
        if not config.layer.is_draft:
            geometries[self.ep_group] = geometry
            return False
        return (
            config.layer.w13_weight.dtype == torch.bfloat16
            and geometries.get(self.ep_group, geometry) != geometry
        )

    def _init_fused_op(self, config: MoeRunnerConfig) -> None:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        is_arch35 = is_npu_arch35()
        if not is_arch35 and not config.layer.is_draft and get_exec().moe.enable_eplb:
            raise ValueError(
                "ascend_ops fused_op on arch22 does not support --enable-eplb "
                "because rebalancing does not migrate cached per-expert weights."
            )
        self._init_fused_capacities(is_arch35)
        if not is_arch35 and self._needs_arch22_draft_fallback(config):
            ops = self.moe_ascend_ops_config
            self.moe_ascend_ops_config = replace(
                ops,
                prefill="alltoallv" if ops.prefill == "fused_op" else ops.prefill,
                decode="low_latency",
            )
            logging.getLogger(__name__).warning_once(
                "BF16 draft cannot share the arch22 MegaMoE EP buffer. "
                "Falling back to prefill=%s, decode=low_latency.",
                self.moe_ascend_ops_config.prefill,
            )
            return

        if (
            self.ep_size < 2
            or self.num_local_experts * self.ep_size != self.num_experts
            or config.num_fused_shared_experts
        ):
            raise ValueError(
                "ascend_ops fused_op requires EP >= 2, evenly partitioned "
                "experts and no fused shared experts"
            )
        if config.apply_router_weight_on_input or config.no_combine:
            raise ValueError(
                "ascend_ops fused_op applies routing weights to expert outputs "
                "and returns a combined result"
            )
        if not config.is_gated:
            raise ValueError("ascend_ops fused_op requires a gated expert FFN")

    def _init_fused_capacities(self, is_arch35: bool) -> None:
        if self.moe_ascend_ops_config.prefill == "fused_op":
            prefill_capacity = (
                max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
            )
            self._fused_prefill_capacity = (
                prefill_capacity if is_arch35 else min(prefill_capacity, 4096)
            )
            self._fused_full_prefill_capacity = self._fused_prefill_capacity
        if self.moe_ascend_ops_config.decode == "fused_op":
            decode_capacity = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
            if decode_capacity <= 0 or (not is_arch35 and decode_capacity > 4096):
                raise ValueError(
                    "ascend_ops fused_op decode requires a positive "
                    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK "
                    "(at most 4096 on arch22)"
                )
            self._fused_decode_capacity = decode_capacity

        # One shared EP buffer for both phases. The provider registers peermem
        # per process group, so creating a second buffer on the same group makes
        # the MegaMoE tiling fail with "Failed to get peermem base".
        self._update_fused_buffer_capacity()

    def _update_fused_buffer_capacity(self) -> None:
        self._fused_buffer_capacity = max(
            capacity
            for capacity in (
                getattr(self, "_fused_prefill_capacity", None),
                getattr(self, "_fused_decode_capacity", None),
            )
            if capacity
        )

    def use_rank_local_prefill_capacity(self, width: int) -> None:
        # The boundary pads to attention TP before splitting; compact rows may
        # be uneven or empty, but cannot exceed the padded slice.
        self._fused_prefill_capacity = (
            self._fused_full_prefill_capacity + width - 1
        ) // width
        self._update_fused_buffer_capacity()

    def set_quant_config(self, quant_config: dict) -> None:
        """Store quantization settings used by the routing kernels."""

        self.quant_config = quant_config

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> DispatchOutput:
        topk_weights, topk_ids, _ = topk_output
        # Capture forces is_extend_in_batch False; the scope term keeps a
        # prefill graph on the prefill path instead of the decode MC2 path.
        in_prefill_graph = is_in_prefill_graph_scope()
        is_prefill = get_is_extend_in_batch() or in_prefill_graph
        mode = (
            self.moe_ascend_ops_config.prefill
            if is_prefill
            else self.moe_ascend_ops_config.decode
        )
        if mode == "fused_op":
            return self._dispatch_fused_op(
                hidden_states, topk_weights, topk_ids, is_prefill
            )
        if is_prefill:
            if mode == "allgather":
                return self._dispatch_allgather(
                    hidden_states, topk_weights, topk_ids, self.tp_group
                )
            # The graph backend sees global fused_op even when a BF16 draft
            # falls back to alltoallv.
            if in_prefill_graph:
                raise ValueError(
                    "breakable NPU prefill graph cannot capture ascend_ops "
                    "prefill=alltoallv because it reads expert counts on the host. "
                    "Use --cuda-graph-backend-prefill disabled."
                )
            return self._dispatch_alltoallv(
                hidden_states, topk_weights, topk_ids, self.tp_group
            )

        return self._dispatch_low_latency(hidden_states, topk_weights, topk_ids)

    def combine(self, combine_input: CombineInput) -> torch.Tensor:
        if combine_input.format != CombineInputFormat.ASCEND_OPS:
            raise TypeError(
                "AscendOpsDispatcher.combine expects an AscendOpsCombineInput, "
                f"got {combine_input.format.value}"
            )
        state = combine_input.forward_state
        if isinstance(state, _AllGatherState):
            return self._combine_allgather(combine_input.hidden_states, state)
        if isinstance(state, _AllToAllVState):
            return self._combine_alltoallv(combine_input.hidden_states, state)
        if isinstance(state, _MC2State):
            return self._combine_mc2(combine_input.hidden_states, state)
        if isinstance(state, _MegaMoEState):
            return self._combine_fused_op(combine_input.hidden_states, state)
        raise TypeError(f"unknown Ascend Ops forward state: {type(state)!r}")

    def _dispatch_fused_op(self, hidden_states, topk_weights, topk_ids, is_prefill):
        capacity = (
            self._fused_prefill_capacity if is_prefill else self._fused_decode_capacity
        )
        num_tokens = hidden_states.shape[0]
        dp_rows = get_dp_global_num_tokens() if is_dp_attention_enabled() else None
        max_rows = max(num_tokens, max(dp_rows or (), default=0))
        if max_rows > capacity:
            phase = "prefill" if is_prefill else "decode"
            raise ValueError(
                f"ascend_ops fused_op {phase} received up to {max_rows} tokens "
                f"per rank, exceeding the MegaMoE capacity of {capacity}"
            )
        forward = get_forward()
        valid_topk_ids = bool(forward.npu_moe_valid_topk_ids)
        if valid_topk_ids:
            forward.set("npu_moe_valid_topk_ids", False)
        return AscendOpsDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_tokens=None,
            group_list_type=1,
            exec_mode="fused_op",
            forward_state=_MegaMoEState(
                self.ep_group,
                topk_ids,
                topk_weights,
                buffer_capacity=self._fused_buffer_capacity,
                valid_topk_ids=valid_topk_ids,
                ep_size=self.ep_size,
            ),
        )

    def _combine_fused_op(
        self, hidden_states: torch.Tensor, _state: _MegaMoEState
    ) -> torch.Tensor:
        """Return the output already combined by MegaMoE."""
        return hidden_states

    # Decode (MC2 low latency)

    def _dispatch_low_latency(self, hidden_states, topk_weights, topk_ids):
        num_tokens = hidden_states.shape[0]
        pad_bs = self._mc2_capacity
        if pad_bs and num_tokens > pad_bs:
            raise ValueError(
                f"ascend_ops decode got {num_tokens} tokens on this rank but "
                "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK limits the "
                f"padded batch to {pad_bs}; "
                "raise it or lower the decode batch size."
            )
        return self._dispatch_mc2(
            hidden_states,
            topk_ids,
            topk_weights,
            padded_bs=pad_bs or num_tokens,
            dtype_mode="low_latency",
        )

    def _dispatch_mc2(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        padded_bs: int,
        dtype_mode: str,
    ) -> AscendOpsDispatchOutput:
        """Dispatch one decode batch through MC2."""
        num_tokens = hidden_states.shape[0]
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = topk_weights.float()
        quant_mode = self._quant_mode("mc2", dtype_mode)

        x_active_mask = None
        if padded_bs != num_tokens:
            hidden_states, topk_ids, topk_weights, x_active_mask = self._pad_batch(
                hidden_states, topk_ids, topk_weights, num_tokens, padded_bs
            )

        dispatch_args = {}
        if quant_mode == _MC2_QUANT_MODE[DispatcherOutputDtype.MXFP8]:
            dispatch_args["y_dtype"] = _TORCH_DTYPE_TO_ATEN[torch.float8_e4m3fn]
        if self.copy_expert_num:
            dispatch_args["copy_expert_num"] = self.copy_expert_num

        (
            expand_x,
            dynamic_scales,
            assist_info_for_combine,
            expert_token_nums,
            ep_recv_counts,
            _tp_recv_counts,
            _expand_scales,
        ) = torch_npu.npu_moe_distribute_dispatch_v2(
            hidden_states,
            topk_ids,
            self._get_ep_comm_name(),
            self.ep_size,
            self.ep_rank,
            self.num_experts,
            x_active_mask=x_active_mask,
            quant_mode=quant_mode,
            global_bs=0,
            expert_token_nums_type=1,
            comm_alg=self.moe_ascend_ops_config.ll_dispatch_alg,
            **dispatch_args,
        )

        if quant_mode == _MC2_QUANT_MODE[DispatcherOutputDtype.MXFP8]:
            if hidden_states.shape[1] % 64 != 0:
                raise ValueError(
                    "MC2 MXFP8 decode requires hidden_size to be a multiple "
                    f"of 64, got {hidden_states.shape[1]}"
                )
            # Convert the flat e8m0 scale to the runner's pair-split layout.
            dynamic_scales = dynamic_scales.reshape(
                dynamic_scales.shape[0], hidden_states.shape[1] // 64, 2
            )

        expand_scales = None

        state = _MC2State(
            num_tokens=num_tokens,
            assist_info_for_combine=assist_info_for_combine,
            ep_send_counts=ep_recv_counts,
            x_active_mask=x_active_mask,
            expand_scales=expand_scales,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            copy_expert_input=hidden_states if self.copy_expert_num else None,
        )
        return AscendOpsDispatchOutput(
            hidden_states=expand_x,
            hidden_states_scale=(
                dynamic_scales
                if quant_mode != _MC2_QUANT_MODE[DispatcherOutputDtype.BF16]
                else None
            ),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_tokens=expert_token_nums,
            group_list_type=1,
            exec_mode="mc2",
            forward_state=state,
        )

    def _pad_batch(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        num_tokens: int,
        padded_bs: int,
    ):
        """Copy a possibly shorter batch into reusable padded buffers."""
        key = (padded_bs, hidden_states.shape[1], topk_ids.shape[1])
        bufs = self._pad_buffers.get(key)
        if bufs is None:
            bufs = (
                hidden_states.new_zeros((padded_bs, hidden_states.shape[1])),
                topk_ids.new_zeros((padded_bs, topk_ids.shape[1])),
                topk_weights.new_zeros((padded_bs, topk_weights.shape[1])),
            )
            self._pad_buffers[key] = bufs
        padded_x, padded_ids, padded_weights = bufs

        # MC2 dispatch and combine use the mask to skip the unused rows.
        padded_x[:num_tokens] = hidden_states
        padded_ids[:num_tokens] = topk_ids
        padded_weights[:num_tokens] = topk_weights

        mask = self._mc2_mask.narrow(0, padded_bs - num_tokens, padded_bs)
        return padded_x, padded_ids, padded_weights, mask

    def _combine_mc2(
        self, hidden_states: torch.Tensor, state: _MC2State
    ) -> torch.Tensor:
        """Run ``npu_moe_distribute_combine_v2`` for the batch dispatched last."""
        copy_args = (
            {"copy_expert_num": self.copy_expert_num, "ori_x": state.copy_expert_input}
            if state.copy_expert_input is not None
            else {}
        )
        combined = torch_npu.npu_moe_distribute_combine_v2(
            hidden_states,
            state.topk_ids,
            state.assist_info_for_combine,
            state.ep_send_counts,
            state.topk_weights,
            self._get_ep_comm_name(),
            self.ep_size,
            self.ep_rank,
            self.num_experts,
            x_active_mask=state.x_active_mask,
            expand_scales=state.expand_scales,
            global_bs=0,
            comm_quant_mode=0,
            comm_alg=self.moe_ascend_ops_config.ll_combine_alg,
            **copy_args,
        )

        return combined[: state.num_tokens]

    def _quant_mode(self, op: str, dtype_mode: Optional[str] = None) -> int:
        """Quant mode op ``"routing"`` or ``"mc2"`` uses for the wire dtype."""
        table = _QUANT_MODES.get(op)
        if table is None:
            raise ValueError(
                f"unknown Ascend Ops quant-mode op {op!r}; "
                f"expected one of {tuple(_QUANT_MODES)}"
            )
        dtype = self._resolve_dispatch_dtype(dtype_mode)
        try:
            return table[dtype]
        except KeyError:
            raise NotImplementedError(
                f"ascend_ops {op} dispatch does not support dispatcher output "
                f"dtype {dtype.value}; supported: "
                f"{tuple(d.value for d in table)}"
            ) from None

    def _resolve_dispatch_dtype(
        self, dtype_mode: Optional[str] = None
    ) -> DispatcherOutputDtype:
        """Resolve a mode-specific dtype, falling back to the shared dtype."""
        quant_config = self.quant_config or {}
        raw = None
        if dtype_mode is not None:
            raw = quant_config.get(f"{dtype_mode}_dispatcher_output_dtype")
        if raw is None:
            raw = quant_config.get("dispatcher_output_dtype")
        if raw is None:
            return DispatcherOutputDtype.BF16
        return DispatcherOutputDtype(raw)

    def _get_ep_comm_name(self) -> str:
        if self._ep_comm_name is None:
            backend = self.ep_group._get_backend(torch.device("npu"))
            if hasattr(backend, "get_hccl_comm_name"):
                name = backend.get_hccl_comm_name(self.ep_rank)
            else:
                name = self.ep_group.get_hccl_comm_name(self.ep_rank)
            self._ep_comm_name = name
        return self._ep_comm_name

    # Prefill: AllGather

    @staticmethod
    def _allgather_row_sizes(local_rows: int, group, device) -> list[int]:
        """Exchange the actual token rows contributed by every TP rank."""

        world_size = dist.get_world_size(group)
        local_rows_tensor = torch.tensor([local_rows], dtype=torch.int64, device=device)
        gathered_rows = [torch.empty_like(local_rows_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_rows, local_rows_tensor, group=group)
        return [int(rows.item()) for rows in gathered_rows]

    def _resolve_allgather_row_sizes(self, local_rows: int, group, device) -> list[int]:
        forward = get_forward()
        row_sizes = forward.ascend_allgather_row_sizes
        if row_sizes is None:
            batch = forward.forward_batch
            if batch is not None:
                row_sizes = ascend_allgather_row_sizes_for_batch(
                    batch,
                    use_cp=is_cp_active(batch),
                    use_tp_attn_a2a_scatter=forward.moe_input_attn_tp_sliced,
                )
        if row_sizes is None and is_in_prefill_graph_scope():
            # A captured segment cannot read the group's counts back from the
            # device. Capture gives every rank the same per-rank row count, so
            # the local count stands for the whole group.
            row_sizes = [local_rows] * dist.get_world_size(group)
        # Use the same branch on every rank. A local mismatch is an invariant
        # violation, so it cannot switch this rank to a different collective.
        if row_sizes is None or len(row_sizes) != dist.get_world_size(group):
            return self._allgather_row_sizes(local_rows, group, device)
        rank = dist.get_rank(group)
        if row_sizes[rank] != local_rows:
            raise ValueError(
                f"Ascend AllGather rank {rank} has {local_rows} rows, "
                f"expected {row_sizes[rank]}"
            )
        return row_sizes

    def _dispatch_allgather(self, hidden_states, topk_weights, topk_ids, group):
        """Gather the full batch on every TP rank."""
        input_dtype = hidden_states.dtype
        quant_mode = self._quant_mode("routing", "low_latency")
        if quant_mode not in (-1, INT8_QUANT_MODE, MXFP8_QUANT_MODE):
            raise NotImplementedError(
                "NPU AllGather supports BF16, INT8 and MXFP8 routing"
            )
        row_sizes = self._resolve_allgather_row_sizes(
            hidden_states.shape[0], group, hidden_states.device
        )
        world_size = len(row_sizes)
        max_rows = max(row_sizes)
        if max_rows == 0:
            raise RuntimeError("NPU prefill requires at least one global token")

        equal_rows = min(row_sizes) == max_rows

        def gather_rows(tensor):
            if equal_rows:
                padded = tensor.contiguous()
            else:
                padded = tensor.new_zeros((max_rows, *tensor.shape[1:]))
                padded[: tensor.shape[0]].copy_(tensor)
            gathered = tensor.new_empty((world_size * max_rows, *tensor.shape[1:]))
            dist.all_gather_into_tensor(gathered, padded, group=group)
            if equal_rows:
                return gathered
            return torch.cat(
                [
                    gathered[rank * max_rows : rank * max_rows + rows]
                    for rank, rows in enumerate(row_sizes)
                ],
                dim=0,
            )

        scales = None
        if quant_mode == MXFP8_QUANT_MODE:
            if hidden_states.shape[0] > 0:
                hidden_states, scales = npu_quant_ops.dynamic_mx_quant(
                    hidden_states, dst_type=torch.float8_e4m3fn
                )
                scales = normalize_mxfp_scale(scales).view(torch.uint8)
            else:
                hidden_states = hidden_states.new_empty(
                    (0, self.hidden_size), dtype=torch.float8_e4m3fn
                )
                scales = hidden_states.new_empty(
                    (0, (self.hidden_size + 63) // 64, 2), dtype=torch.uint8
                )

        state = _AllGatherState(
            group=group,
            row_sizes=row_sizes,
            input_dtype=input_dtype,
        )
        return AscendOpsDispatchOutput(
            hidden_states=gather_rows(hidden_states),
            hidden_states_scale=gather_rows(scales) if scales is not None else None,
            topk_weights=gather_rows(topk_weights.float()),
            topk_ids=gather_rows(topk_ids.to(torch.int32)),
            expert_tokens=None,
            group_list_type=1,
            exec_mode="allgather",
            quant_mode=quant_mode,
            forward_state=state,
        )

    def _combine_allgather(
        self, contributions: torch.Tensor, state: _AllGatherState
    ) -> torch.Tensor:
        """ReduceScatter contributions back to the local shard."""
        sizes = state.row_sizes
        group = state.group
        max_rows = max(sizes)
        if min(sizes) == max_rows:
            padded = contributions
        else:
            padded = contributions.new_zeros((len(sizes) * max_rows, self.hidden_size))
            offset = 0
            for rank, rows in enumerate(sizes):
                padded[rank * max_rows : rank * max_rows + rows].copy_(
                    contributions[offset : offset + rows]
                )
                offset += rows
        output = contributions.new_empty((max_rows, self.hidden_size))
        reduce_scatter_single(output, padded, group=group)
        output = output[: sizes[dist.get_rank(group)]].to(state.input_dtype)
        return output

    # Prefill: AllToAllV

    def _alltoall_counts(
        self, topk_ids: torch.Tensor, group
    ) -> tuple[list[int], list[int], torch.Tensor]:
        if self.num_experts is None or self.num_local_experts is None:
            raise ValueError("Ascend Ops alltoallv requires expert counts")
        ep_size = dist.get_world_size(group=group)
        if self.num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts={self.num_experts} must be divisible by EP size={ep_size}"
            )
        local_experts = self.num_experts // ep_size
        if self.num_local_experts != local_experts:
            raise ValueError(
                "Ascend Ops alltoallv requires num_local_experts to match "
                f"num_experts / ep_size ({self.num_local_experts} != {local_experts})"
            )

        local_counts = torch.histc(
            topk_ids.reshape(-1).to(torch.float32),
            bins=self.num_experts,
            min=0,
            max=self.num_experts,
        ).to(torch.int64)
        gathered_counts = torch.empty(
            ep_size * self.num_experts,
            dtype=local_counts.dtype,
            device=local_counts.device,
        )
        if ep_size == 1:
            gathered_counts.copy_(local_counts)
        else:
            dist.all_gather_into_tensor(gathered_counts, local_counts, group=group)
        gathered_counts = gathered_counts.view(ep_size, self.num_experts)
        rank = dist.get_rank(group=group)
        local_start = rank * local_experts
        local_end = local_start + local_experts
        recv_counts = gathered_counts[:, local_start:local_end]
        input_splits = (
            local_counts.view(ep_size, local_experts).sum(dim=1).cpu().tolist()
        )
        output_splits = recv_counts.sum(dim=1).cpu().tolist()
        return input_splits, output_splits, recv_counts

    def _alltoall_single(
        self,
        hidden_states: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        group,
    ) -> torch.Tensor:
        output = hidden_states.new_empty(
            (sum(output_splits),) + tuple(hidden_states.shape[1:])
        )
        dist.all_to_all_single(
            output,
            hidden_states.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return output

    def _dispatch_alltoallv(self, hidden_states, topk_weights, topk_ids, group):
        """Send each token to its expert-owning rank."""
        topk_ids = topk_ids.to(torch.int32)
        input_splits, output_splits, recv_counts = self._alltoall_counts(
            topk_ids, group
        )

        quant_mode = self._quant_mode("routing", "low_latency")
        routed = npu_moe_init_routing(
            hidden_states, topk_ids, self.num_experts, quant_mode=quant_mode
        )

        scale_for_comm = routed.scale
        if quant_mode not in (-1, INT8_QUANT_MODE) and scale_for_comm is not None:
            scale_for_comm = scale_for_comm.view(torch.uint8)
        received_scale = (
            self._alltoall_single(scale_for_comm, output_splits, input_splits, group)
            if scale_for_comm is not None
            else None
        )
        received = self._alltoall_single(
            routed.hidden_states, output_splits, input_splits, group
        )

        state = _AllToAllVState(
            group=group,
            input_splits=input_splits,
            output_splits=output_splits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expanded_row_idx=routed.expanded_row_idx.clone(),
            hidden_shape=hidden_states.shape,
        )
        return AscendOpsDispatchOutput(
            hidden_states=received,
            hidden_states_scale=received_scale,
            topk_weights=None,
            topk_ids=None,
            expert_tokens=None,
            group_list_type=1,
            exec_mode="alltoallv",
            quant_mode=quant_mode,
            recv_counts=recv_counts,
            forward_state=state,
        )

    def _combine_alltoallv(
        self, local_output: torch.Tensor, state: _AllToAllVState
    ) -> torch.Tensor:
        """Reverse AllToAllV and apply source-side router weights."""
        source_order = self._alltoall_single(
            local_output,
            state.input_splits,
            state.output_splits,
            state.group,
        )
        output = npu_moe_finalize_routing(
            source_order,
            state.expanded_row_idx,
            topk_weights=state.topk_weights,
        ).view(state.hidden_shape)
        return output
