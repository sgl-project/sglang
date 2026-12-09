"""Coordinate preparation, admission, and graph capture during live scale-up."""

from __future__ import annotations

import json
import logging
import time
import uuid

import torch.distributed as dist

logger = logging.getLogger(__name__)


def validate_live_scale_protocol() -> None:
    """Reject mixed modes before model loading, NIXL connection or admission."""
    from sglang.srt.distributed.utils import get_global_tcp_store
    from sglang.srt.runtime_context import get_exec

    moe = get_exec().moe
    mode = bytes((moe.elastic_ep_live_scale, moe.elastic_ep_reuse_cuda_graph))
    if (
        get_global_tcp_store().compare_set("elastic_ep/live_protocol", b"", mode)
        != mode
    ):
        raise ValueError(
            "Elastic EP ranks must use the same live scale and graph reuse settings"
        )


class LiveScaleCoordinator:
    def __init__(self, runner):
        self.runner = runner
        self.reuse_graphs = runner._elastic_cuda_graph_enabled()
        self.preparation = None
        self.agreed_target = 0

    def event(self, name, **fields):
        payload = dict(
            event=name,
            time=time.time(),
            rank=self.runner._elastic_global_rank(),
            operation_id=self.preparation.operation_id if self.preparation else None,
            **fields,
        )
        logger.info("[Live scale event] %s", json.dumps(payload))

    def initialize(self):
        from sglang.srt.layers.moe.token_dispatcher.nixl import NixlEPBuffer
        from sglang.srt.runtime_context import get_exec

        NixlEPBuffer.initialize_for_live_prepare()
        if get_exec().moe.is_ep_scale_joiner:
            self.runner._announce_elastic_ep_joiner()

    def start_preparation(self, old, target):
        from sglang.srt.distributed.utils import get_global_tcp_store
        from sglang.srt.elastic_ep.live_prepare import LiveScalePreparation
        from sglang.srt.layers.moe.token_dispatcher.nixl import NixlEPBuffer
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            resolve_elastic_cuda_graph_config,
        )
        from sglang.srt.runtime_context import get_exec, get_schedule

        if self.preparation is not None and self.preparation.target_size == target:
            return
        if self.preparation is not None and self.preparation.poll() != 1:
            raise RuntimeError(
                "Previous preparation is not safely complete; restart required"
            )
        store = get_global_tcp_store()
        key = f"elastic_ep/live_operation/{old}/{target}"
        if self.runner._elastic_global_rank() == 0:
            store.set(key, uuid.uuid4().hex.encode())
        operation_id = store.get(key).decode()
        manifest = repr(
            (
                old,
                target,
                get_exec().moe.elastic_ep_reuse_cuda_graph,
                get_schedule().disable_overlap_schedule,
                NixlEPBuffer.live_layout_signature(),
                resolve_elastic_cuda_graph_config(self.runner).signature(),
            )
        )
        self.preparation = LiveScalePreparation(
            store,
            self.runner._elastic_global_rank(),
            old,
            target,
            get_exec().moe.elastic_ep_scale_timeout,
            operation_id,
            manifest,
        )
        if self.reuse_graphs and self.runner._elastic_global_rank() < old:
            self.reuse_snapshot = self.graph_storage_snapshot()
        self.event("prepare_start", old=old, target=target)
        NixlEPBuffer.start_live_prepare(self.preparation, self.runner.gpu_id)

    def prepare(self, old, target):
        from sglang.srt.distributed.utils import get_global_tcp_store
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.runtime_context import get_exec

        state = ElasticEPStateManager.instance()
        error = None
        try:
            self.start_preparation(old, target)
            vote = self.preparation.poll()
            error = self.preparation.error
            if (
                time.monotonic() - state.pending_since
                > get_exec().moe.elastic_ep_scale_timeout
            ):
                vote, error = -1, "Live preparation timed out"
        except Exception as exc:
            vote, error = -1, str(exc)
        consensus = state.active_ranks.new_tensor(vote)
        dist.all_reduce(consensus, op=dist.ReduceOp.MIN, group=dist.group.WORLD)
        vote = consensus.item()
        if vote < 0:
            # A retry could race the uncancellable connection worker.
            raise RuntimeError(
                error or "Peer failed live preparation; restart required"
            )
        if vote == 0:
            return False
        # All participants have read the discovery key before publishing readiness.
        if self.runner._elastic_global_rank() == 0:
            get_global_tcp_store().delete_key(
                f"elastic_ep/live_operation/{old}/{target}"
            )
        self.event("prepare_complete", target=target)
        return True

    def finish_joiner(self):
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            finalize_cuda_graph_capture,
        )
        from sglang.srt.platforms import current_platform
        from sglang.srt.runtime_context import get_exec, get_parallel

        if get_exec().moe.ep_join_mode == "recover":
            if self.reuse_graphs:
                self.initialize()
            return
        if not get_exec().moe.is_ep_scale_joiner:
            return
        old = get_parallel().ep_join_rank_offset
        target = old + get_parallel().tp_size
        self.event("joiner_local_ready", old=old, target=target)
        self.start_preparation(old, target)
        self.preparation.wait_connected()
        if self.reuse_graphs:
            try:
                self.capture_joiner_graphs(target)
            except Exception as exc:
                self.preparation.store.set(
                    f"error/{self.preparation.rank}", str(exc).encode()
                )
                raise
        current_platform.synchronize()
        self.preparation.mark_ready()
        self.preparation.done.wait()
        if self.preparation.error is not None:
            raise RuntimeError(self.preparation.error)
        self.runner._initialize_elastic_ep_joiner()
        ElasticEPStateManager.on_scale(old, target)
        if self.reuse_graphs:
            self.validate_reused_graphs(target)
            # Match the survivors' commit before entering the ready barrier.
            ElasticEPStateManager.instance().pending_ep_size = target
            ElasticEPStateManager.commit_scale()
        finalize_cuda_graph_capture(self.runner)
        self.runner._finish_joiner_ready(target)
        self.complete_preparation()

    def capture_joiner_graphs(self, target):
        """Capture with local TP barriers and masked peers; never use expanded WORLD."""
        from sglang.srt.layers.moe.token_dispatcher.nixl import NixlEPBuffer
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            capture_elastic_cuda_graphs,
            refresh_deep_gemm_layout_memory_budget,
        )

        mr = self.runner
        self.event("joiner_capture_start", target=target)
        started = time.monotonic()
        NixlEPBuffer.prepare_local_capture(target, mr._elastic_global_rank())
        refresh_deep_gemm_layout_memory_budget(mr)
        capture = capture_elastic_cuda_graphs(model_runner=mr)
        mr.prefill_cuda_graph_runner = capture.prefill.runner
        mr.decode_cuda_graph_runner = capture.decode.runner
        mr.decode_cuda_graph_capture_bs = list(capture.decode.runner.capture_bs)
        mr.graph_memory_usage.update(capture.memory_usage)
        mr.graph_time_usage.update(capture.time_usage)
        self.reuse_snapshot = self.graph_storage_snapshot()
        self.event(
            "joiner_capture_end", target=target, duration=time.monotonic() - started
        )

    def graph_storage_snapshot(self):
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.moe.token_dispatcher.nixl import NixlEPBuffer
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            validate_elastic_prefill_runner,
        )

        runner = self.runner.decode_cuda_graph_runner
        if runner is None or runner is self.runner.eager_runner:
            raise RuntimeError("Live graph reuse requires captured decode graphs")

        prefill = self.runner.prefill_cuda_graph_runner
        validate_elastic_prefill_runner(prefill, self.runner.eager_runner)
        prefill_snapshot = (
            (id(prefill), tuple(id(g) for g in prefill.backend._graphs.values()))
            if prefill is not None and prefill is not self.runner.eager_runner
            else None
        )
        metadata = get_global_expert_location_metadata()
        pointers = tuple(
            tensor.data_ptr() if tensor is not None else None
            for tensor in (
                metadata.logical_to_all_physical_map,
                metadata.logical_to_all_physical_map_num_valid,
                metadata.logical_to_rank_dispatch_physical_map,
            )
        )
        return (
            id(runner),
            tuple(id(g) for g in runner.backend._graphs.values()),
            id(NixlEPBuffer._state().buffer),
            pointers,
            # Weight reloads must preserve captured parameter/scale addresses.
            tuple(
                (name, tensor.data_ptr())
                for name, tensor in (
                    *self.runner.model.named_parameters(),
                    *self.runner.model.named_buffers(),
                )
            ),
            prefill_snapshot,
        )

    def validate_reused_graphs(self, target):
        if self.graph_storage_snapshot() != self.reuse_snapshot:
            raise RuntimeError(
                "Graph-facing storage changed during live scale preparation"
            )
        prefill_snapshot = self.reuse_snapshot[-1]
        self.event(
            "graphs_reused",
            target=target,
            joiner=self.preparation.rank >= self.preparation.old_size,
            graph_count=len(self.reuse_snapshot[1]),
            prefill_graph_count=len(prefill_snapshot[1]) if prefill_snapshot else 0,
            storage_preserved=True,
        )

    def complete_preparation(self):
        if self.preparation is None:
            return
        # All ranks finished reading the operation store before the ready barrier.
        self.preparation.store.clear()
        self.preparation = None

    def local_control_target(self):
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.runtime_context import get_exec

        state = ElasticEPStateManager.instance()
        # Shrink deadlines and barrier cleanup belong to the shrink state machine.
        if state.pending_ep_size is None or ElasticEPStateManager.is_shrink_pending():
            return 0
        if (
            state.pending_since is not None
            and time.monotonic() - state.pending_since
            > get_exec().moe.elastic_ep_scale_timeout
        ):
            # Once preparation mutates NIXL, cancellation is unsafe.
            if self.preparation is not None and not state.pending_recover_ranks:
                return -1
            return -2
        if state.pending_recover_ranks:
            from mooncake.pg import get_peer_state

            # Mooncake can see replacements on one survivor a tick before another.
            if not all(get_peer_state(dist.group.WORLD, state.pending_recover_ranks)):
                return 0
        if self.preparation is not None:
            vote = self.preparation.poll()
            # Use the next DP gather for readiness, without another WORLD op.
            if vote <= 0:
                return vote
        return state.pending_ep_size

    def observe_control_targets(self, targets):
        """Consume the existing DP batch gather; never add an idle WORLD op."""
        if -1 in targets:
            raise RuntimeError("Live preparation failed or timed out; restart required")
        if -2 in targets:
            self.agreed_target = -2
            return
        nonzero = set(targets) - {0}
        if len(nonzero) > 1:
            raise RuntimeError("Conflicting live scale targets across DP ranks")
        self.agreed_target = targets[0] if targets and len(set(targets)) == 1 else 0

    def tick(self, before_admission=None):
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        mr = self.runner
        if self.agreed_target == -2:
            mr._fail_scale(
                "Timed out agreeing on an elastic scale target",
                ElasticEPStateManager.get_effective_ep_size(),
            )
            self.agreed_target = 0
            return
        # Wait for DP agreement to avoid racing the joiner's TP gather.
        if self.agreed_target > 0:
            mr.maybe_join_ep_ranks(before_admission=before_admission)
