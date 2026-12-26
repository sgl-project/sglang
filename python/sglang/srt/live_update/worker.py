"""Gate requests and rebuild graphs on an idle scheduler."""

from __future__ import annotations

import gc

import msgspec
import torch

from sglang.srt.live_update import recorder, stages
from sglang.srt.live_update.manager import RankUpdater
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_resources

_RUNNERS = ("decode_cuda_graph_runner", "prefill_cuda_graph_runner")


def _bind_pool(handle, borrow=None):
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        set_graph_pool_id,
    )

    pool.set_global_graph_memory_pool(handle)
    set_graph_pool_id(handle)
    get_resources().graph_pool_borrow = borrow


def _drain():
    from sglang.srt.distributed.communication_op import control_request_barrier

    torch.cuda.synchronize()
    control_request_barrier()


def _reset_glue(decode):
    for field in ("_metadata_glue", "_glue_graph"):
        if (glue := getattr(decode, field, None)) is not None:
            glue.reset()
            # Only a new live code generation may retry a failed capture.
            if hasattr(glue, "disabled"):
                glue.disabled = False


def _dispose(state):
    graphs = [state.get(key) for key in _RUNNERS]
    for graph in graphs:
        if graph is not None and graph is not state.get("eager_runner"):
            graph.backend.cleanup()


class SchedulerAdapter:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.closed = self.reenter = self.refreeze = False
        self.held = []

    @property
    def runner(self):
        return self.scheduler.tp_worker.model_runner

    def run_loop(self, dispatch):
        while True:
            try:
                return dispatch(self.scheduler)
            except LiveUpdateLoopReentry:
                continue

    def handle_step(self, req):
        from sglang.srt.distributed.communication_op import (
            control_request_all_gather_object,
        )
        from sglang.srt.live_update.manager import handle_scheduler_live_update_step

        if req.step == "detokenizer_snapshot":
            if self.rank == 0:
                self.scheduler.ipc_channels.send_to_detokenizer.send_output(req, req)
            return None
        return handle_scheduler_live_update_step(
            self.updater,
            req,
            tp_rank=self.rank,
            all_gather=control_request_all_gather_object,
        )

    def filter_requests(self, requests):
        if not self.closed and self.held:
            requests, self.held = self.held + list(requests), []
        return self._iter_requests(requests) if requests else requests

    def _iter_requests(self, requests):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        for req in requests:
            if isinstance(req, LiveUpdateWorkerReqInput):
                yield req
            elif self.closed or self.held:
                # Even if FINALIZE reopened the gate in this batch, a newer
                # request must not pass a request already held behind QUIESCE.
                self.held.append(req)
            else:
                yield req

    def after_ingest(self):
        if self.reenter:
            self.reenter = False
            raise LiveUpdateLoopReentry()

    def wait_for_release(self):
        # While closed keep polling only the ingress path, including ABORT.
        while self.closed and not self.scheduler.gracefully_exit:
            self.scheduler.ingest_requests()

    weights_replayable = True

    def is_fully_idle(self):
        updater = getattr(self.scheduler, "weight_updater", None)
        return (
            self.weights_replayable
            and not self.held
            and not getattr(updater, "_session", None)
            and not getattr(updater, "offload_tags", None)
            and self.scheduler.is_fully_idle()
        )

    def set_live_update_gate(self, closed):
        self.closed = closed
        if not closed and self.refreeze:
            gc.freeze()
            self.refreeze = False

    def request_event_loop_reentry(self):
        self.reenter = True

    def capture_model_signature(self):
        return stages.capture_module_tree_signature(self.runner.model)

    def verify_model_signature(self, baseline):
        stages.verify_module_tree_signature(self.runner.model, baseline)

    def invalidate_cuda_graph_archive(self):
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        if get_foundry_adapter().enabled:
            raise RuntimeError("Persistent graph archive is active")

    def _communicators(self):
        comms = (
            getattr(getattr(self.scheduler, k, None), "ca_comm", None)
            for k in ("tp_group", "attn_tp_group")
        )
        return {
            id(c): c
            for c in comms
            if hasattr(c, "reset_graph_inputs") and not c.disabled
        }.values()

    def _retire(self, operation):
        # Every owner keeps its allocations until every peer retired its mappings.
        if gc.get_freeze_count():
            gc.unfreeze()
            self.refreeze = True
        _drain()
        for comm in self._communicators():
            getattr(comm, operation)()
        _drain()

    def matching_graph_epoch(self, signature):
        # Without a saved graph, undo rebuilds from the previous source.
        return ""

    def can_stash_cuda_graphs(self):
        return False

    def _detach(self):
        pool._teardown_borrow_pool()
        _reset_glue(self.runner.decode_cuda_graph_runner)
        for name in (*_RUNNERS, "graph_shared_output"):
            setattr(self.runner, name, None)
        _bind_pool(None)
        stages.rounding_tables().clear()

    def release_cuda_graphs(self):
        self._retire("reset_graph_inputs")
        _dispose(vars(self.runner))
        self._detach()
        stages.clear_sglang_lru_caches()
        gc.collect()
        torch.cuda.empty_cache()

    def flush_cache(self):
        if not self.scheduler.flush_cache():
            return False
        _reset_glue(self.runner.decode_cuda_graph_runner)
        return True

    def init_all_attention_backends(self):
        self.scheduler.init_all_attention_backends()

    def _prewarm(self):
        if pool.graph_pool_borrow_enabled():
            with torch.cuda.stream(self.scheduler.forward_stream):
                pool.prewarm_graph_pool_borrow()
        torch.cuda.synchronize()

    def init_all_cuda_graphs(self):
        self.scheduler.init_all_cuda_graphs()
        self._prewarm()


def init_rank(scheduler, rank):
    from sglang.srt.live_update.host import default_kernel_adapters
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput
    from sglang.srt.utils.common import TypeBasedDispatcher

    recorder.bind_process(recorder.ProcessRole.RANK, rank)
    adapter = SchedulerAdapter(scheduler)
    for group in (
        getattr(scheduler, "tp_group", None),
        getattr(scheduler, "attn_tp_group", None),
    ):
        comm = getattr(group, "ca_comm", None)
        if (
            getattr(comm, "_supports_graph_inputs", False)
            and not getattr(comm, "disabled", True)
            and not hasattr(comm, "stash_graph_inputs")
        ):
            raise RuntimeError("Live update requires isolated all-reduce graph inputs")
    adapter.rank = rank
    adapter.updater = RankUpdater(
        rank,
        adapter,
        default_kernel_adapters(),
        generation=recorder.generation(),
        snapshot_fn=recorder.serving_snapshot,
    )
    adapter.dispatcher = TypeBasedDispatcher(
        [(LiveUpdateWorkerReqInput, adapter.handle_step)]
    )
    return adapter


def detokenizer_snapshot(req):
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    record = msgspec.to_builtins(recorder.serving_snapshot())
    return LiveUpdateWorkerReqOutput(
        rid=req.rid, replies=[{"tx_id": req.tx_id, "record": record}]
    )
