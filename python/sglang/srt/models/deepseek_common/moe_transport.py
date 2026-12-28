"""MoE operand transport and completion, preserving source residual rows."""

from contextlib import contextmanager, nullcontext, suppress

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import (
    ascend_allgather_row_sizes_for_batch,
    attn_tp_all_gather,
    attn_tp_all_gather_into_tensor,
    dp_gather_async,
    dp_gather_replicate,
    dp_gather_replicate_zero_pad,
    dp_reduce_scatterv_async,
    get_dp_tbo_comm_stream,
    get_global_dp_buffer,
    get_global_dp_buffer_len,
    get_is_extend_in_batch,
    get_local_dp_buffer_len,
    get_tbo_persistent_buffer,
    world_dp_gather_enabled,
)
from sglang.srt.layers.layer_boundary.exit import select_dp_return
from sglang.srt.layers.layer_boundary.ops import (
    attn_cp_interleave_reduce_scatter,
    dp_gather,
    return_to_dp_local,
)
from sglang.srt.layers.layer_boundary.output import DeferredFinalize
from sglang.srt.layers.layer_boundary.row_transport import ComputeTransport
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
    should_use_dp_reduce_scatterv,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_common import dsv41_xpu
from sglang.srt.models.deepseek_common.amd.routed_mxfp8_gather import (
    gather_routed_mxfp8,
    gather_routed_mxfp8_varlen,
    routed_mxfp8_gather_applies,
)
from sglang.srt.runtime_context import get_flags, get_forward, get_parallel
from sglang.srt.utils import get_bool_env_var, is_hip, is_xpu

_is_hip = is_hip()
_is_xpu = is_xpu()
SHARED_EXPERT_LOCAL = get_bool_env_var("SGLANG_DP_SHARED_EXPERT_LOCAL")


def shared_expert_runs_locally(moe):
    """Whether the replicated shared expert can run before the DP gather."""
    return (
        SHARED_EXPERT_LOCAL
        and moe.shared_experts is not None
        and moe._shared_expert_tp1
    )


@contextmanager
def every_row_routed(forward_batch, num_rows: int):
    # Under CP the real rows are not a prefix, so every row must be routed.
    saved = (
        forward_batch.num_token_non_padded,
        forward_batch.global_num_token_non_padded_cpu,
    )
    if saved[0] is not None:
        forward_batch.num_token_non_padded = torch.full_like(saved[0], num_rows)
    forward_batch.global_num_token_non_padded_cpu = num_rows
    try:
        yield
    finally:
        (
            forward_batch.num_token_non_padded,
            forward_batch.global_num_token_non_padded_cpu,
        ) = saved


def _mask_dp_pad_rows(local_hidden_states, forward_batch) -> None:
    n_real = forward_batch.num_token_non_padded
    num_rows = local_hidden_states.shape[0]
    if n_real is None or num_rows == 0:
        return
    pad = torch.arange(num_rows, device=local_hidden_states.device) >= n_real
    local_hidden_states.masked_fill_(
        pad.view(-1, *([1] * (local_hidden_states.dim() - 1))), 0
    )


def _attn_tp_all_gather_chunks(
    local: torch.Tensor, chunk_rows: list[int]
) -> torch.Tensor:
    # Tensor all_gather stays on aiter AG / pynccl under graph capture; the list
    # all_gather falls back to ProcessGroupNCCL, which invalidates HIP capture.
    max_rows = max(chunk_rows)
    padded = local
    if local.shape[0] != max_rows:
        padded = local.new_zeros((max_rows, *local.shape[1:]))
        padded[: local.shape[0]].copy_(local)
    gathered = local.new_empty((len(chunk_rows) * max_rows, *local.shape[1:]))
    attn_tp_all_gather_into_tensor(gathered, padded.contiguous())
    if all(rows == max_rows for rows in chunk_rows):
        return gathered
    return torch.cat(
        [
            gathered[i * max_rows : i * max_rows + rows]
            for i, rows in enumerate(chunk_rows)
        ]
    )


def _xpu_cp_reduce_scatters(parallel, rows: int) -> bool:
    """DeepSeek-V4.1 XPU prefill CP over the whole TP group: CP and TP rank order
    coincide, so this rank's shard is exactly its reduce-scatter chunk."""
    cp_size = parallel.attn_cp_size
    return (
        dsv41_xpu.cp_enabled()
        and parallel.tp_size == cp_size
        and parallel.tp_group.world_size == cp_size
        and parallel.tp_rank == parallel.attn_cp_rank
        and rows > 0
        and rows % cp_size == 0
    )


def cp_reduce_to_local_shard(hidden_states: torch.Tensor) -> torch.Tensor:
    """Sum the rank-major MoE output over TP and keep this CP rank's shard."""
    parallel = get_parallel()
    cp_size, cp_rank = parallel.attn_cp_size, parallel.attn_cp_rank
    if not _xpu_cp_reduce_scatters(parallel, hidden_states.shape[0]):
        hidden_states = parallel.tp_group.all_reduce(hidden_states)
        return hidden_states.tensor_split(cp_size)[cp_rank].contiguous()
    local = hidden_states.new_empty(
        (hidden_states.shape[0] // cp_size, *hidden_states.shape[1:])
    )
    hidden_states = hidden_states.contiguous()
    from sgl_kernel import ccl

    # The push reduce-scatter does not wait on the host for the whole MoE, as
    # oneCCL's large one does (draining the queue once per layer).
    group = parallel.tp_group.device_group
    if ccl.uses_push_reduce_scatter(local, hidden_states, group):
        ccl.reduce_scatter(local, hidden_states, group)
    else:
        parallel.tp_group.reduce_scatter_tensor(local, hidden_states)
    return local


def _gather_shared_input(gathered, hidden_states, forward_batch, leader_lane):
    # The legacy path can clear nonleader rows. The shared expert reads the
    # original tensor concurrently, so only modify our communication copy.
    local = hidden_states.clone(memory_format=torch.contiguous_format)
    if (
        leader_lane
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= 16
        and hidden_states.shape[1] == 5120
        and gathered.shape == (4 * hidden_states.shape[0], 5120)
        and gathered.dtype == torch.bfloat16
        and get_flags().dp.scoped_gather_slot is None
        and not world_dp_gather_enabled()
    ):
        # Re-establish the old source on every replay, including padded rows.
        # Never infer replication from the batch used to capture the graph.
        get_parallel().attn_tp_group.broadcast(local, src=0)
        if envs.SGLANG_DSV41_MOE_CHECK_REPLICAS.get():
            # Diagnostic runs only. Capture device operations, no host reads.
            torch._assert_async(
                (torch.isfinite(local) & (local == hidden_states)).all(),
                "DeepSeek MoE input differs from attention TP leader or is nonfinite",
            )
        dp_gather_replicate(gathered, local, forward_batch, attn_tp_replicated=True)
    else:
        dp_gather_replicate(gathered, local, forward_batch)


class MoeRowTransport(ComputeTransport):
    def __init__(
        self,
        moe,
        hidden_states,
        forward_batch,
        input_ids,
        input_ids_global,
        *,
        boundary_reduction: str,
        cp_return_contiguous=False,
        use_cp=None,
        moe_gather=None,
        attn_scatter=None,
        leader_lane: bool = False,
    ):
        self.moe_a2a_backend = get_moe_a2a_backend()
        _use_cp = is_cp_active(forward_batch) if use_cp is None else use_cp
        _use_tp_moe_gather = (
            moe_gather
            if moe_gather is not None
            else (
                not _use_cp
                and get_parallel().attn_dp_size > 1
                and get_moe_a2a_backend().is_none()
            )
        )
        _use_tp_attn_a2a_scatter = (
            attn_scatter
            if attn_scatter is not None
            else (
                not _use_cp
                and get_parallel().attn_tp_size > 1
                and not get_moe_a2a_backend().is_none()
            )
        )
        # The stage boundary chooses how the expert output returns over
        # attention DP; a reduce-scatter completes its sum on the way, so the
        # MoE leaves the sum to the return. The equal-chunk reduce-scatter is
        # opt-in here and requires one attention rank per DP shard.
        parallel = get_parallel()
        dp_return = (
            select_dp_return(
                forward_batch,
                may_reduce_scatter=boundary_reduction in ("rs", "rs+rsv")
                and parallel.tp_size == parallel.attn_dp_size,
                may_reduce_scatterv=boundary_reduction in ("rsv", "rs+rsv"),
                reduce_scatterv=boundary_reduction in ("rsv", "rs+rsv")
                and should_use_dp_reduce_scatterv(),
            )
            if _use_tp_moe_gather
            else None
        )
        mlp_reduce_scatter = _use_cp or dp_return is not None
        # A replicated shared expert can run on local rows before the gather;
        # its output is added after returning the routed experts' local slice.
        _shared_local = self._pending_shared = None
        do_shared_local = _use_tp_moe_gather and shared_expert_runs_locally(moe)
        run_shared = not _use_cp and do_shared_local and hidden_states.shape[0] > 0
        overlap_tp_size = (
            parallel.attn_tp_size
            if run_shared and not _is_hip and hidden_states.is_cuda
            else 0
        )
        if _use_cp:
            moe_a2a_backend = get_moe_a2a_backend()
            if moe_a2a_backend.is_none():
                hidden_states = attn_cp_interleave_gather(hidden_states)
            else:
                assert (
                    moe_a2a_backend.is_deepep()
                    or moe_a2a_backend.is_megamoe()
                    or moe_a2a_backend.is_mori()
                    or moe_a2a_backend.is_ascend_ops()
                ), (
                    "CP requires moe_a2a_backend in "
                    "('deepep', 'megamoe', 'mori', 'ascend_ops'), "
                    f"got {moe_a2a_backend.value!r}."
                )
        elif (
            overlap_tp_size > 1
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[0] <= 64
            and forward_batch.dp_padding_mode is not None
            and forward_batch.dp_padding_mode.is_max_len()
            and forward_batch.forward_mode.is_decode()
            and parallel.dp_lane_group is not None
        ):
            gathered = get_global_dp_buffer(parallel.tp_group)
            comm = get_dp_tbo_comm_stream()
            compute = torch.cuda.current_stream()
            comm.wait_stream(compute)
            with torch.cuda.stream(comm):
                _gather_shared_input(
                    gathered, hidden_states, forward_batch, leader_lane
                )
            _shared_local = moe._forward_shared_experts(hidden_states)
            compute.wait_stream(comm)
            hidden_states = gathered
        elif _use_tp_moe_gather:
            overlap = (
                overlap_tp_size == 1
                and moe.alt_stream is not None
                and not is_in_breakable_cuda_graph()
                and not is_in_tc_piecewise_cuda_graph()
                and not torch.compiler.is_compiling()
            )
            if run_shared and not overlap:
                _shared_local = moe._forward_shared_experts(hidden_states)
            if _is_hip:
                local_hidden_states = hidden_states
                hidden_states = get_global_dp_buffer(get_parallel().tp_group)
                if routed_mxfp8_gather_applies(
                    moe,
                    local_hidden_states,
                    forward_batch,
                    hidden_states.shape[0],
                    do_shared_local,
                ):
                    gather = (
                        gather_routed_mxfp8
                        if forward_batch.dp_padding_mode.is_max_len()
                        else gather_routed_mxfp8_varlen
                    )
                    routed = gather(moe, local_hidden_states, forward_batch, input_ids)
                    hidden_states = routed.hidden_q
                    moe._routed_prequant = routed
                elif not dp_gather_replicate_zero_pad(
                    hidden_states, local_hidden_states, forward_batch
                ):
                    # Graph replay does not refresh pad rows; stale values can
                    # overflow the MoE and contaminate the combine output.
                    _mask_dp_pad_rows(local_hidden_states, forward_batch)
                    dp_gather_replicate(
                        hidden_states, local_hidden_states, forward_batch
                    )
            else:
                local = hidden_states
                try:
                    if overlap:
                        # Attention TP=1 gathers read-only. Retain the local input
                        # through the join even during graph capture.
                        self._pending_shared = (moe.alt_stream, local)
                        moe._fork_alt_stream(
                            local,
                            None,
                            capturing=torch.cuda.is_current_stream_capturing(),
                        )
                    hidden_states = dp_gather(local, forward_batch)
                    if overlap:
                        with torch.cuda.stream(moe.alt_stream):
                            _shared_local = moe._forward_shared_experts(local)
                except BaseException:
                    self.release()
                    raise
        _a2a_scatter_chunks = None
        if _use_tp_attn_a2a_scatter:
            s, r = get_parallel().attn_tp_size, get_parallel().attn_tp_rank
            _a2a_scatter_chunks = list(hidden_states.tensor_split(s))
            hidden_states = _a2a_scatter_chunks[r].contiguous()
            # DSpark next-token layers are not hash-routed and intentionally do not
            # carry token IDs. Only split IDs for callers that actually provide them.
            if input_ids is not None:
                input_ids = input_ids.tensor_split(s)[r].contiguous()
            if input_ids_global is not None:
                input_ids_global = input_ids_global.tensor_split(s)[r].contiguous()
        gathered_rows = (
            every_row_routed(forward_batch, hidden_states.shape[0])
            if _use_cp and get_moe_a2a_backend().is_none()
            else nullcontext()
        )
        self.input = hidden_states
        self.input_ids, self.input_ids_global = input_ids, input_ids_global
        self.batch = forward_batch
        self.cp_return_contiguous = cp_return_contiguous
        self._use_cp = _use_cp
        self._use_tp_moe_gather = _use_tp_moe_gather
        self._use_tp_attn_a2a_scatter = _use_tp_attn_a2a_scatter
        self.dp_return = dp_return
        self.mlp_reduce_scatter = mlp_reduce_scatter
        self._shared_local = _shared_local
        self.do_shared_local = do_shared_local
        self._a2a_scatter_chunks = _a2a_scatter_chunks
        self.gathered_rows = gathered_rows

    def return_output(self, hidden_states):
        forward_batch = self.batch
        _use_cp = self._use_cp
        _use_tp_moe_gather = self._use_tp_moe_gather
        _use_tp_attn_a2a_scatter = self._use_tp_attn_a2a_scatter
        _shared_local = self._shared_local
        _a2a_scatter_chunks = self._a2a_scatter_chunks
        if _use_cp and self.moe_a2a_backend.is_none():
            if self.cp_return_contiguous:
                parallel = get_parallel()
                cp_size = parallel.attn_cp_size
                rows = hidden_states.shape[0]
                if (
                    hidden_states.is_cuda
                    and not _is_hip
                    and parallel.tp_size == cp_size
                    and parallel.tp_group.world_size == cp_size
                    and rows > 0
                    and rows % cp_size == 0
                ):
                    # CP and TP rank order coincide when CP spans the whole TP
                    # group. Return only this rank's reduced contiguous rows.
                    local = hidden_states.new_empty(
                        (rows // cp_size, *hidden_states.shape[1:])
                    )
                    parallel.tp_group.reduce_scatter_tensor(
                        local, hidden_states.contiguous()
                    )
                    hidden_states = local
                elif _is_xpu:
                    hidden_states = cp_reduce_to_local_shard(hidden_states)
                else:
                    hidden_states = parallel.tp_group.all_reduce(hidden_states)
                    hidden_states = hidden_states.tensor_split(cp_size)[
                        parallel.attn_cp_rank
                    ].contiguous()
            else:
                hidden_states = attn_cp_interleave_reduce_scatter(hidden_states)
        elif _use_tp_moe_gather:
            hidden_states = return_to_dp_local(
                hidden_states, forward_batch, self.dp_return
            )
            if self._pending_shared is not None:
                self._join_shared(_shared_local)
            if _shared_local is not None:
                shared = _shared_local[: hidden_states.shape[0]]
                if hidden_states.dtype == shared.dtype:
                    hidden_states.add_(shared)
                else:
                    hidden_states = hidden_states + shared
        if _use_tp_attn_a2a_scatter:
            assert _a2a_scatter_chunks is not None
            if _is_hip:
                hidden_states = _attn_tp_all_gather_chunks(
                    hidden_states, chunk_rows=[t.shape[0] for t in _a2a_scatter_chunks]
                )
            else:
                gathered = [torch.empty_like(t) for t in _a2a_scatter_chunks]
                attn_tp_all_gather(gathered, hidden_states.contiguous())
                hidden_states = torch.cat(gathered)
        return hidden_states

    @contextmanager
    def scope(self):
        row_layout = nullcontext()
        if (
            get_is_extend_in_batch()
            and self.moe_a2a_backend.is_ascend_ops()
            and get_moe_ascend_ops_config().prefill == "allgather"
        ):
            row_layout = get_forward().scoped(
                ascend_allgather_row_sizes=self._ascend_allgather_row_sizes()
            )
        with (
            get_forward().scoped(
                mlp_reduce_scatter=self.mlp_reduce_scatter, defer_moe_finalize=False
            ),
            self.gathered_rows,
            row_layout,
        ):
            yield

    def _ascend_allgather_row_sizes(self) -> list[int] | None:
        """Derive the layout only when the batch describes the entire TP group."""
        return ascend_allgather_row_sizes_for_batch(
            self.batch,
            use_cp=self._use_cp,
            use_tp_attn_a2a_scatter=self._use_tp_attn_a2a_scatter,
        )

    def _join_shared(self, output=None):
        try:
            main = torch.cuda.current_stream()
            main.wait_stream(self._pending_shared[0])
            if output is not None and not torch.cuda.is_current_stream_capturing():
                output.record_stream(main)
        finally:
            self._pending_shared = None

    def release(self):
        if self._pending_shared is not None:
            # An invalidated capture must not mask the original exception.
            with suppress(RuntimeError):
                self._join_shared()
        self.input = self._shared_local = self._a2a_scatter_chunks = None


def _tbo_gather_moe_input(moe, local, batch, sub, do_shared_local):
    shared_local = (
        moe._forward_shared_experts(local)
        if do_shared_local and local.shape[0] > 0
        else None
    )
    global_hidden = get_tbo_persistent_buffer(
        ("gh", sub),
        get_global_dp_buffer_len(),
        local.shape[1],
        local.dtype,
        local.device,
    )
    event, sent = dp_gather_async(
        global_hidden, local, batch, batch._tbo_tp_sizes, event_key=("gather", sub)
    )
    return global_hidden, event, shared_local, sent


def _tbo_combine_moe_output(output, batch, sub):
    local = get_tbo_persistent_buffer(
        ("lo", sub),
        get_local_dp_buffer_len(),
        output.shape[1],
        output.dtype,
        output.device,
    )
    event = dp_reduce_scatterv_async(
        local, output, batch._tbo_tp_sizes, event_key=("combine", sub)
    )
    return local, event


def _tbo_wait_moe_output(local, event, shared_local):
    torch.cuda.current_stream().wait_event(event)
    return local + shared_local[: local.shape[0]] if shared_local is not None else local


class MoeFinalize(DeferredFinalize, frozen=True):
    pieces: object = None
    partial: object = None

    def complete(self, *, reduce=True):
        """Merge the pieces and, with ``reduce``, run the owed MoE sum. A
        replicated shared output is added after that sum; left to a later sum,
        only the rank the boundary names adds it, so it is counted once."""
        from sglang.srt.layers.moe.utils import (
            adds_replicated_output_to_partial,
            sum_post_experts_output,
        )

        value = self.pieces.get_merged() if self.pieces is not None else self.partial
        if reduce:
            value = sum_post_experts_output(value)
        if (
            self.pieces is not None
            and self.pieces.shared is not None
            and self.pieces.shared_is_replicated
            and (reduce or adds_replicated_output_to_partial())
        ):
            value += self.pieces.shared
        return value


class OverlappedMoeTransport(ComputeTransport):
    """The TBO issue/wait protocol, owned by one microbatch.

    EP ops already return source rows. The TP path gathers normalized 2-D
    input and sums/scatters expert output asynchronously; residual coefficients
    stay on the source rows throughout. Neither finish path sums again.
    """

    is_overlapped = True

    def __init__(self, moe, hidden_states, batch, subbatch_index, rows):
        self.rows = rows
        self.moe, self.input, self.batch = moe, hidden_states, batch
        self.ep = not get_moe_a2a_backend().is_none()
        self.sub = subbatch_index
        self.do_shared_local = not self.ep and shared_expert_runs_locally(moe)
        self.shared_local = None
        self.gather_event = self.combine_event = None
        self.gather_keepalive = self.combine_keepalive = None
        self.global_hidden = self.local_out = None
        self.combined = False

    def release(self):
        events = (self.gather_event, self.combine_event)
        if any(event is not None for event in events):
            current = torch.cuda.current_stream()
            for event in events:
                if event is not None:
                    current.wait_event(event)
        self.gather_event = self.combine_event = None
        self.gather_keepalive = self.combine_keepalive = None
        self.global_hidden = self.local_out = self.shared_local = self.input = None

    def issue_gather(self):
        if self.ep or self.gather_event is not None or self.global_hidden is not None:
            raise RuntimeError("TBO gather cannot be issued twice")
        local = self.input
        (
            self.global_hidden,
            self.gather_event,
            self.shared_local,
            self.gather_keepalive,
        ) = _tbo_gather_moe_input(
            self.moe, local, self.batch, self.sub, self.do_shared_local
        )
        self.input = None

    def wait_gather(self):
        if self.gather_event is None:
            raise RuntimeError("TBO gather was not issued")
        torch.cuda.current_stream().wait_event(self.gather_event)
        self.gather_event = self.gather_keepalive = None
        return self.global_hidden

    def issue_combine(self, output):
        if self.ep or self.combine_event is not None or self.combined:
            raise RuntimeError("TBO combine cannot be issued twice")
        self.local_out, self.combine_event = _tbo_combine_moe_output(
            output, self.batch, self.sub
        )
        self.combine_keepalive = output
        self.global_hidden = None

    def wait_combine(self):
        if self.combine_event is None:
            raise RuntimeError("TBO combine was not issued")
        value = _tbo_wait_moe_output(
            self.local_out, self.combine_event, self.shared_local
        )
        self.combine_event = self.combine_keepalive = None
        self.local_out = self.shared_local = None
        self.combined = True
        return value

    def prepare_output(self, output):
        if not self.ep and not self.combined:
            raise RuntimeError("TBO finish requires the combine wait")
        return output


def _tbo_run_moe(layer, hidden, batch, do_shared_local):
    if hidden.shape[0] == 0:
        # Every rank gathers the same rows, so all ranks skip an empty
        # micro-batch together and no kernel launches on zero rows.
        return hidden
    global_ids = batch._tbo_global_input_ids
    with get_forward().scoped(mlp_reduce_scatter=True):
        return layer.mlp(
            hidden,
            batch,
            input_ids=global_ids,
            input_ids_global=global_ids,
            skip_shared_experts=do_shared_local,
        )
