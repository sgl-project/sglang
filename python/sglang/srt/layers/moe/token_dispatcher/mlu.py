# SPDX-License-Identifier: Apache-2.0
"""BF16 expert-parallel dispatch through All2AllV or CNCLEP on MLU."""

from typing import Optional
from weakref import WeakSet

import msgspec
import torch
import torch.distributed as dist
import torch_mlu_ops

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.dp_attention import (
    get_cuda_graph_max_batch_size,
    get_dp_global_num_tokens,
    get_eager_max_batch_size,
    get_is_extend_in_batch,
)
from sglang.srt.layers.layer_boundary.layout import batches_are_unpadded
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInputFormat,
    DispatchOutputFormat,
    iter_dispatchers,
)
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import get_deepep_mode
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_buffer as get_runtime_buffer
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_forward,
    get_model,
    get_parallel,
    get_resources,
    get_schedule,
    max_prefill_buffer_tokens,
    process_model_config,
)
from sglang.srt.utils.common import ceil_div


class _CNCLEPState(msgspec.Struct):
    handle: int
    dispatch_send: torch.Tensor
    dispatch_recv: torch.Tensor
    combine_send: torch.Tensor
    combine_recv: torch.Tensor
    expert_input: torch.Tensor
    max_routes_per_rank: int
    max_received_routes: int
    token_bytes: int
    graph_down_output: Optional[torch.Tensor] = None


class _MLUEPBufferState(msgspec.Struct):
    cnclep_states: dict[tuple, _CNCLEPState] = {}
    dispatchers: WeakSet = msgspec.field(default_factory=WeakSet)


class MLUEPBuffer:
    """Own shared MLU EP communication buffers in runtime resources."""

    _STATE_KEY = "mlu_ep_state"

    @classmethod
    def _state(cls) -> _MLUEPBufferState:
        return get_runtime_buffer(cls._STATE_KEY, _MLUEPBufferState)

    @classmethod
    def get_buffer(
        cls,
        *,
        group: GroupCoordinator,
        weight: torch.Tensor,
        num_experts: int,
        max_routes_per_rank: int,
    ) -> _CNCLEPState:
        """Get or create CNCLEP communication storage for this geometry."""
        if weight.dtype != torch.bfloat16:
            raise NotImplementedError("MLU All-to-All requires BF16 expert weights.")
        hidden_size = weight.shape[-1]
        key = (
            group.device_group,
            num_experts,
            hidden_size,
            weight.dtype,
            weight.device,
            max_routes_per_rank,
        )
        states = cls._state().cnclep_states
        state = states.get(key)
        if state is None:
            token_bytes = hidden_size * weight.element_size()
            max_received = max_routes_per_rank * group.world_size
            with torch.mlu.device(weight.device):
                (
                    handle,
                    _,
                    exchange_info,
                    dispatch_send,
                    dispatch_recv,
                    combine_send,
                    combine_recv,
                ) = torch_mlu_ops.moe_all2all_create(
                    dispatch_token_byte=token_bytes,
                    combine_token_byte=token_bytes,
                    max_expert_num=num_experts,
                    max_token_num=max_routes_per_rank,
                    rank=group.rank_in_group,
                    nrank=group.world_size,
                )
                all_exchange_info = torch.empty(
                    (group.world_size, exchange_info.numel()),
                    dtype=exchange_info.dtype,
                    device=exchange_info.device,
                )
                dist.all_gather_into_tensor(
                    all_exchange_info,
                    exchange_info.reshape(1, -1),
                    group=group.cpu_group,
                )
                torch_mlu_ops.moe_all2all_init(
                    handle=handle, all_exchange_info=all_exchange_info
                )
                dist.barrier(group=group.cpu_group)
                state = _CNCLEPState(
                    handle=handle,
                    dispatch_send=dispatch_send,
                    dispatch_recv=dispatch_recv,
                    combine_send=combine_send,
                    combine_recv=combine_recv,
                    expert_input=torch.empty(
                        (max_received, hidden_size),
                        dtype=weight.dtype,
                        device=weight.device,
                    ),
                    max_routes_per_rank=max_routes_per_rank,
                    max_received_routes=max_received,
                    token_bytes=token_bytes,
                )
            states[key] = state
        return state

    @classmethod
    def destroy(cls) -> None:
        state = get_resources().buffers.get(cls._STATE_KEY)
        if state is None:
            return
        states = state.cnclep_states
        try:
            for key in list(states):
                buffer = states[key]
                with torch.mlu.device(buffer.expert_input.device):
                    torch.mlu.synchronize()
                    torch_mlu_ops.moe_all2all_destroy(handle=buffer.handle)
                    del states[key]
        finally:
            for dispatcher in list(state.dispatchers):
                dispatcher._reset_buffers()


class _AllToAllVForwardState(msgspec.Struct):
    topk_weights: torch.Tensor
    combine_indices: torch.Tensor
    cumulative_counts: torch.Tensor
    original_shape: torch.Size
    send_splits: list[int]
    recv_splits: list[int]
    recv_combine_indices: Optional[torch.Tensor]


class _CNCLEPForwardState(msgspec.Struct):
    communication: _CNCLEPState
    topk_weights: torch.Tensor
    combine_indices: torch.Tensor
    cumulative_counts: torch.Tensor
    original_shape: torch.Size
    gather_by_rank: torch.Tensor
    token_sum: torch.Tensor
    recv_layout: torch.Tensor
    recv_counts: torch.Tensor


class MLUEPDispatchOutput(msgspec.Struct):
    hidden_states: torch.Tensor
    expert_num_tokens: torch.Tensor
    max_tokens_per_expert: int
    forward_state: _AllToAllVForwardState | _CNCLEPForwardState
    down_output_buffer: Optional[torch.Tensor] = None
    local_cumulative_counts: Optional[torch.Tensor] = None
    expand_idx: Optional[torch.Tensor] = None

    @property
    def format(self) -> DispatchOutputFormat:
        # MoeRunner pairs the DeepEP format tag with the runner backend to
        # select the MLU adapters. Combine uses forward_state to restore
        # token order and apply weights on the source rank.
        if isinstance(self.forward_state, _AllToAllVForwardState):
            return DispatchOutputFormat.DEEPEP_NORMAL
        return DispatchOutputFormat.DEEPEP_LL


class MLUEPCombineInput(msgspec.Struct):
    hidden_states: torch.Tensor
    forward_state: _AllToAllVForwardState | _CNCLEPForwardState

    @property
    def format(self) -> CombineInputFormat:
        if isinstance(self.forward_state, _AllToAllVForwardState):
            return CombineInputFormat.DEEPEP_NORMAL
        return CombineInputFormat.DEEPEP_LL


class _MLUEPGraphDispatchOutput(msgspec.Struct):
    """Carry this captured call's current eager result, without pinning inputs."""

    output_shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    result: Optional[MLUEPDispatchOutput] = None

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_NORMAL

    @property
    def hidden_states(self) -> torch.Tensor:
        return self.result.hidden_states


class _MLUEPGraphCombineInput(msgspec.Struct):
    dispatch_output: _MLUEPGraphDispatchOutput
    result: Optional[MLUEPCombineInput] = None

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_NORMAL

    @property
    def hidden_states(self) -> torch.Tensor:
        return self.result.hidden_states


class MLUEPDispatcher(BaseDispatcher):
    """Exchange BF16 rows and prepare routing for local experts.

    The effective ``--deepep-mode`` selects the transport:

        Mode           Prefill / mixed    Decode
        normal         All2AllV           All2AllV
        auto           All2AllV           CNCLEP
        low_latency    CNCLEP             CNCLEP

    Combine follows the saved dispatch state. All2AllV stays eager, including
    when used within prefill BCG. CNCLEP uses prebuilt, fixed-capacity buffers.
    """

    def __init__(self, config: MoeRunnerConfig):
        super().__init__()
        self.config = config
        self.deepep_mode = get_deepep_mode()
        self._eager_prefill = not self.deepep_mode.is_low_latency()
        self._token_shards = 1
        self.ep_group = get_parallel().moe_ep_group
        self.ep_size = self.ep_group.world_size
        self.num_experts = int(config.num_experts)
        self.num_local_experts = int(config.num_local_experts)
        # With one local expert, All2AllV rows are already grouped by expert.
        self._needs_alltoallv_reorder = (
            self.deepep_mode.enable_normal() and self.num_local_experts > 1
        )
        self._reset_buffers()
        MLUEPBuffer._state().dispatchers.add(self)

    def _reset_buffers(self) -> None:
        self._local_expert_ids: Optional[torch.Tensor] = None
        self.state: Optional[_CNCLEPState] = None
        self._max_tokens_per_expert = 0
        self._recv_layout: Optional[torch.Tensor] = None
        self._recv_counts: Optional[torch.Tensor] = None
        self._down_output: Optional[torch.Tensor] = None
        self._combine_output: Optional[torch.Tensor] = None

    @classmethod
    def bind_token_sharding(cls, model: torch.nn.Module) -> None:
        """Check shared expert placement and bind the FFN's token split."""
        attn_tp_size = get_parallel().attn_tp_size
        can_shard = attn_tp_size > 1 and not batches_are_unpadded()

        for layer in model.modules():
            # A2A returns complete token rows, so the FFN skips the final TP sum.
            experts = getattr(layer, "experts", None)
            if isinstance(getattr(experts, "dispatcher", None), cls):
                for name in ("shared_expert", "shared_experts"):
                    shared = getattr(layer, name, None)
                    down = getattr(shared, "down_proj", None)
                    if (
                        isinstance(down, RowParallelLinear)
                        and not down.reduce_results
                        and get_group_rank_size(down.tp_group)[1] > 1
                    ):
                        raise ValueError(
                            "MLU MoE A2A does not support TP-sharded shared experts "
                            f"in {type(layer).__name__}. Use --moe-a2a-backend none."
                        )

            boundary = vars(layer).get("ffn_boundary")
            if (
                not can_shard
                or boundary is None
                or boundary.declaration.row_transport is not None
                or not boundary.input_on_attn_tp_slices
            ):
                continue
            for dispatcher in iter_dispatchers(layer):
                if isinstance(dispatcher, cls):
                    dispatcher._token_shards = attn_tp_size

    @property
    def prebuild_pending(self) -> bool:
        return (self._needs_alltoallv_reorder and self._local_expert_ids is None) or (
            self.deepep_mode.enable_low_latency() and self.state is None
        )

    def _build_local_expert_ids(self, device: torch.device) -> torch.Tensor:
        # All2AllV receives one block of local expert counts per source rank.
        return torch.arange(
            self.num_local_experts, dtype=torch.int32, device=device
        ).repeat(self.ep_size)

    def _max_cnclep_tokens_per_rank(self) -> int:
        """Maximum tokens sent by one rank after padding and FFN sharding."""
        cnclep_prefill = self.deepep_mode.is_low_latency()
        role = get_disagg().disaggregation_mode
        graphs = get_exec().graph.cuda_graph_config
        max_requests = get_schedule().max_running_requests
        worker_bs = max(1, (max_requests or 0) // get_parallel().attn_dp_size)

        # Eager work follows the serving role. Auto uses All2AllV for prefill.
        eager_decode = worker_bs if role != "prefill" else 0
        eager_prefill = (
            max_prefill_buffer_tokens() if cnclep_prefill and role != "decode" else 0
        )

        # Explicit graph settings can enable capture even on the opposite PD role.
        graph_decode = 0
        if graphs.decode.backend != Backend.DISABLED:
            graph_decode = graphs.decode.max_bs or 0
            if max_requests is not None:
                graph_decode = min(graph_decode, worker_bs)

        graph_prefill = 0
        if cnclep_prefill and graphs.prefill.backend == Backend.BREAKABLE:
            buckets = graphs.prefill.bs or ()
            if max_requests is not None:
                # capture_prefill_graph drops buckets that cannot fit the request pool.
                context_len = (
                    get_model().context_length or process_model_config().context_len
                )
                limit = worker_bs * context_len
                buckets = (n for n in buckets if n <= limit)
            graph_prefill = max(buckets, default=0)

        tokens_per_worker = max(
            get_eager_max_batch_size(max(eager_decode, eager_prefill)),
            get_cuda_graph_max_batch_size(max(graph_decode, graph_prefill)),
        )
        return ceil_div(tokens_per_worker, self._token_shards)

    def prebuild(self) -> None:
        """Prepare All2AllV expert IDs and CNCLEP buffers before graph capture."""
        if not self.prebuild_pending:
            return
        weight = self.config.layer.w13_weight
        if self._needs_alltoallv_reorder and self._local_expert_ids is None:
            self._local_expert_ids = self._build_local_expert_ids(weight.device)
        if self.deepep_mode.is_normal() or self.state is not None:
            return

        max_tokens_per_rank = self._max_cnclep_tokens_per_rank()
        state = MLUEPBuffer.get_buffer(
            group=self.ep_group,
            weight=weight,
            num_experts=self.num_experts,
            max_routes_per_rank=max_tokens_per_rank * int(self.config.top_k),
        )
        self._max_tokens_per_expert = max(1, max_tokens_per_rank * self.ep_size)

        hidden_size = weight.shape[-1]
        self._recv_layout = weight.new_empty((self.ep_size, 2), dtype=torch.int32)
        self._recv_counts = weight.new_empty((self.num_experts,), dtype=torch.int32)

        # In auto mode, prefill BCG uses All2AllV, so only decode can capture CNCLEP.
        graphs = get_exec().graph.cuda_graph_config
        if graphs.decode.backend == Backend.DISABLED and (
            graphs.prefill.backend == Backend.DISABLED or self._eager_prefill
        ):
            # In eager mode, GEMM2 can overwrite the rows last read by GEMM1.
            self._down_output = state.expert_input
            combine_rows = max_tokens_per_rank
        else:
            # Combine consumes the GEMM2 output before the next layer reuses it.
            if state.graph_down_output is None:
                state.graph_down_output = torch.empty_like(state.expert_input)
            self._down_output = state.graph_down_output
            # Keep route-capacity backing storage as a guard for TMO graph replay.
            combine_rows = state.max_routes_per_rank

        self._combine_output = weight.new_empty((combine_rows, hidden_size))
        self.state = state

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> MLUEPDispatchOutput | _MLUEPGraphDispatchOutput:
        if (
            self._eager_prefill
            and is_in_prefill_graph_scope()
            and is_in_breakable_cuda_graph()
        ):
            output = _MLUEPGraphDispatchOutput(
                output_shape=hidden_states.shape,
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._eager_dispatch(
                hidden_states=hidden_states,
                topk_weights=topk_output.topk_weights,
                topk_ids=topk_output.topk_ids,
                output=output,
            )
            return output
        mode = self.deepep_mode
        if mode.is_auto():
            is_extend = get_is_extend_in_batch()
            # Eager batches that skip MLP sync don't publish the extend flag.
            if not get_is_capture_mode() and not torch.compiler.is_compiling():
                batch = get_forward().forward_batch
                if batch is not None and batch.global_num_tokens_cpu is None:
                    is_extend = batch.forward_mode.is_extend()
            mode = mode.resolve(is_extend)
        return self._dispatch(
            hidden_states,
            topk_output.topk_weights,
            topk_output.topk_ids,
            use_alltoallv=mode.is_normal(),
        )

    @eager_on_graph
    def _eager_dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: _MLUEPGraphDispatchOutput,
    ) -> None:
        # Only All2AllV prefill takes this graph break, even in auto mode.
        output.result = self._dispatch(
            hidden_states, topk_weights, topk_ids, use_alltoallv=True
        )

    def _dispatch(
        self,
        hidden_states: torch.Tensor,
        weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        use_alltoallv: bool,
    ) -> MLUEPDispatchOutput:
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        if x.dtype != torch.bfloat16:
            raise NotImplementedError("MLU All-to-All requires BF16 activations.")
        ids = topk_ids.to(torch.int32).contiguous()
        if ids.numel():
            expand, combine, counts, cumulative = torch_mlu_ops.moe_gen_idx(
                expert_id=ids, expert_num=self.num_experts
            )
        else:
            expand = combine = torch.empty(0, dtype=torch.int32, device=x.device)
            counts = torch.zeros(self.num_experts, dtype=torch.int32, device=x.device)
            cumulative = torch.zeros(
                self.num_experts + 1, dtype=torch.int32, device=x.device
            )

        if use_alltoallv:
            return self._dispatch_alltoallv(
                x=x,
                weights=weights,
                expand=expand,
                combine=combine,
                counts=counts,
                cumulative=cumulative,
            )
        return self._dispatch_cnclep(
            x=x,
            weights=weights,
            ids=ids,
            expand=expand,
            combine=combine,
            counts=counts,
            cumulative=cumulative,
        )

    def combine(
        self, combine_input: MLUEPCombineInput | _MLUEPGraphCombineInput
    ) -> torch.Tensor:
        if isinstance(combine_input, _MLUEPGraphCombineInput):
            return self._eager_combine(combine_input)
        meta = combine_input.forward_state
        expert_output = combine_input.hidden_states
        if isinstance(meta, _AllToAllVForwardState):
            return self._combine_alltoallv(expert_output=expert_output, meta=meta)
        return self._combine_cnclep(expert_output=expert_output, meta=meta)

    @eager_on_graph(
        on_capture=lambda *args, out, **kwargs: out.zero_(),
        output_factory=lambda self, combine_input: torch.empty(
            combine_input.dispatch_output.output_shape,
            dtype=combine_input.dispatch_output.dtype,
            device=combine_input.dispatch_output.device,
        ),
        pass_output=True,
    )
    def _eager_combine(
        self,
        combine_input: _MLUEPGraphCombineInput,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        eager_input = combine_input.result
        try:
            return self._combine_alltoallv(
                expert_output=eager_input.hidden_states,
                meta=eager_input.forward_state,
                out=out,
            )
        finally:
            # Dynamic intermediates belong to this replay, not the graph lifetime.
            combine_input.result = None
            combine_input.dispatch_output.result = None

    def _dispatch_alltoallv(
        self,
        *,
        x: torch.Tensor,
        weights: torch.Tensor,
        expand: torch.Tensor,
        combine: torch.Tensor,
        counts: torch.Tensor,
        cumulative: torch.Tensor,
    ) -> MLUEPDispatchOutput:
        # All ranks participate, even with no source tokens or received work.
        recv_counts = torch.empty_like(counts)
        dist.all_to_all_single(recv_counts, counts, group=self.ep_group.device_group)
        send_offsets = cumulative[:: self.num_local_experts]
        received_by_expert = recv_counts.view(self.ep_size, self.num_local_experts)
        expert_counts = received_by_expert.sum(dim=0, dtype=torch.int32)
        host_counts = torch.cat(
            (
                send_offsets.diff(),
                received_by_expert.sum(dim=1, dtype=torch.int32),
                expert_counts.amax().view(1),
            )
        ).tolist()
        send_splits = host_counts[: self.ep_size]
        recv_splits = host_counts[self.ep_size : -1]
        max_per_expert = host_counts[-1]
        num_sent, num_received = sum(send_splits), sum(recv_splits)
        payload = (
            torch_mlu_ops.moe_expand_input(input=x, gather_idx=expand[:num_sent])
            if num_sent
            else x.new_empty((0, x.shape[-1]))
        )
        received = x.new_empty((num_received, x.shape[-1]))
        dist.all_to_all_single(
            received,
            payload.contiguous(),
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=self.ep_group.device_group,
        )
        del payload

        recv_expand = recv_combine = None
        if num_received and self._needs_alltoallv_reorder:
            if self._local_expert_ids is None:
                self._local_expert_ids = self._build_local_expert_ids(x.device)
            expert_ids = torch.repeat_interleave(
                self._local_expert_ids, recv_counts, output_size=num_received
            )
            recv_expand, recv_combine, _, _ = torch_mlu_ops.moe_gen_idx(
                expert_id=expert_ids.view(-1, 1), expert_num=self.num_local_experts
            )
        state = _AllToAllVForwardState(
            topk_weights=weights,
            combine_indices=combine,
            cumulative_counts=cumulative,
            original_shape=x.shape,
            send_splits=send_splits,
            recv_splits=recv_splits,
            recv_combine_indices=recv_combine,
        )
        return MLUEPDispatchOutput(
            hidden_states=received,
            expert_num_tokens=expert_counts,
            max_tokens_per_expert=max_per_expert,
            forward_state=state,
            # GEMM1 gathers rank-ordered rows in expert order without a BF16 copy.
            expand_idx=recv_expand,
            # GEMM1 is the last reader of these rows, so GEMM2 can overwrite them.
            down_output_buffer=received,
        )

    def _combine_alltoallv(
        self,
        *,
        expert_output: torch.Tensor,
        meta: _AllToAllVForwardState,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_size = meta.original_shape[-1]
        send = (
            torch_mlu_ops.moe_expand_input(
                input=expert_output, gather_idx=meta.recv_combine_indices
            )
            if meta.recv_combine_indices is not None
            else expert_output
        )
        num_sent = sum(meta.send_splits)
        # Reordering copies the send rows, freeing expert_output for the return trip.
        rows = meta.topk_weights.numel() if num_sent else 0
        if send is not expert_output and expert_output.shape[0] >= rows:
            received = expert_output[:rows]
        else:
            received = expert_output.new_empty((rows, hidden_size))
        dist.all_to_all_single(
            received[:num_sent],
            send.contiguous(),
            output_split_sizes=meta.send_splits,
            input_split_sizes=meta.recv_splits,
            group=self.ep_group.device_group,
        )
        del send  # Release the reordered rows before allocating the combined output.
        if not num_sent:
            if out is not None:
                return out.zero_()
            return expert_output.new_zeros(meta.original_shape)
        return torch_mlu_ops.moe_combine_result(
            input=received,
            reduce_weight=meta.topk_weights,
            gather_ids=meta.combine_indices,
            residual=None,
            cusum_token_count=meta.cumulative_counts,
            start_expert_id=0,
            expert_size=self.num_experts,
            output=out,
        )

    def _dispatch_cnclep(
        self,
        *,
        x: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        expand: torch.Tensor,
        combine: torch.Tensor,
        counts: torch.Tensor,
        cumulative: torch.Tensor,
    ) -> MLUEPDispatchOutput:
        if self.state is None:
            if torch.mlu.is_current_stream_capturing():
                raise RuntimeError(
                    "Prebuild MLU All-to-All state before graph capture."
                )
            self.prebuild()
        state = self.state
        required_tokens = x.shape[0]
        parallel = get_parallel()
        if parallel.attn_dp_enabled:
            tokens = max(get_dp_global_num_tokens() or (), default=0)
            required_tokens = max(required_tokens, ceil_div(tokens, self._token_shards))
        if required_tokens * ids.shape[-1] > state.max_routes_per_rank:
            raise RuntimeError(
                "MLU All-to-All fixed route capacity exceeded; increase maximum "
                "running requests/decode graph capacity or use normal-mode prefill."
            )
        num_routes = weights.numel()
        hidden_size = x.shape[-1]
        if num_routes:
            dispatch_send = state.dispatch_send[: num_routes * state.token_bytes]
            torch_mlu_ops.moe_expand_input(
                input=x,
                gather_idx=expand,
                cusum_token_count=cumulative,
                start_expert_id=0,
                expert_size=self.num_experts,
                output=dispatch_send.view(x.dtype).view(num_routes, hidden_size),
            )
        send_layout = torch_mlu_ops.moe_all2all_gen_send_layout(
            token_count=counts, nrank=self.ep_size
        )
        # CNCLEP reads handle-owned communication buffers; do not pass explicit
        # tensor views that alias BF16 capture/replay staging.
        torch_mlu_ops.moe_all2all_dispatch(
            handle=state.handle,
            token_byte=state.token_bytes,
            token_num=num_routes,
            send_layout=send_layout,
            send_token_num=counts,
            recv_layout=self._recv_layout,
            recv_token_num=self._recv_counts,
        )
        gather_expert, gather_rank, expert_counts, token_sum, local_cumulative = (
            torch_mlu_ops.moe_all2all_gen_gather_index(
                token_num=self._recv_counts.view(self.ep_size, self.num_local_experts),
                pad_num=state.max_routes_per_rank,
                return_cusum_token_count=True,
            )
        )
        torch_mlu_ops.gather_split(
            input=state.dispatch_recv[: state.max_received_routes * state.token_bytes]
            .view(x.dtype)
            .view(state.max_received_routes, hidden_size),
            gather_index=gather_expert,
            valid_token_num=token_sum,
            output1=state.expert_input,
            output2=None,
        )
        forward_state = _CNCLEPForwardState(
            communication=state,
            topk_weights=weights,
            combine_indices=combine,
            cumulative_counts=cumulative,
            original_shape=x.shape,
            gather_by_rank=gather_rank,
            token_sum=token_sum,
            recv_layout=self._recv_layout,
            recv_counts=self._recv_counts,
        )
        return MLUEPDispatchOutput(
            hidden_states=state.expert_input,
            expert_num_tokens=expert_counts,
            max_tokens_per_expert=self._max_tokens_per_expert,
            forward_state=forward_state,
            down_output_buffer=self._down_output,
            local_cumulative_counts=local_cumulative,
        )

    def _combine_cnclep(
        self,
        *,
        expert_output: torch.Tensor,
        meta: _CNCLEPForwardState,
    ) -> torch.Tensor:
        hidden_size = meta.original_shape[-1]
        state = meta.communication
        num_routes = meta.topk_weights.numel()
        combine_send = state.combine_send.view(expert_output.dtype)[
            : state.max_received_routes * hidden_size
        ].view(state.max_received_routes, hidden_size)
        torch_mlu_ops.gather_split(
            input=expert_output,
            gather_index=meta.gather_by_rank,
            valid_token_num=meta.token_sum,
            output1=combine_send,
            output2=None,
        )
        send_layout = torch_mlu_ops.moe_all2all_gen_send_layout(
            token_count=meta.recv_counts, nrank=self.ep_size
        )
        torch_mlu_ops.moe_all2all_combine(
            handle=state.handle,
            token_byte=state.token_bytes,
            token_num=num_routes,
            send_src_layout=send_layout,
            send_dst_layout=meta.recv_layout,
        )
        output = self._combine_output[: meta.original_shape[0]]
        if not num_routes:
            return output.view(meta.original_shape)
        received = state.combine_recv.view(expert_output.dtype)[
            : num_routes * hidden_size
        ].view(num_routes, hidden_size)
        output = torch_mlu_ops.moe_combine_result(
            input=received,
            reduce_weight=meta.topk_weights,
            gather_ids=meta.combine_indices,
            residual=None,
            cusum_token_count=meta.cumulative_counts,
            start_expert_id=0,
            expert_size=self.num_experts,
            output=output,
        )
        return output.view(meta.original_shape)
