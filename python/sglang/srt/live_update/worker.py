"""Scheduler barrier adapter. The spare slot owns all objects referenced by its graphs."""

from __future__ import annotations

import gc
from dataclasses import dataclass

import msgspec
import torch

from sglang.srt.live_update import recorder, stages
from sglang.srt.live_update.kernels import snapshot_triton_compiled_kernels
from sglang.srt.live_update.manager import RankUpdater
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_resources, get_stream, set_stream

_RUNNERS = ("decode_cuda_graph_runner", "prefill_cuda_graph_runner")
_FIELDS = (
    *_RUNNERS,
    "eager_runner",
    "attn_backend",
    "graph_shared_output",
    "decode_cuda_graph_captured",
    "decode_cuda_graph_capture_bs",
    "graph_memory_usage",
    "graph_time_usage",
    "prefill_attention_backend_str",
    "decode_attention_backend_str",
)


@dataclass
class _Slot:
    epoch: str
    signature: bytes
    buffers: dict
    runner: dict
    pool: object
    borrow: object
    stream: object
    tag: int | None
    tables: dict
    pins: list
    backup_bytes: int
    graph_step: object = None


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


def _collect_retired_graphs():
    # A backend rebuild may never query the graph planner. Reclaim templates
    # when the owning runners retire, preserving any live rollback slot.
    from sglang.srt.live_update.cuda_graph.registry import prune_retired_graphs

    gc.collect()
    prune_retired_graphs()
    torch.cuda.empty_cache()


class SchedulerAdapter:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.closed = self.reenter = self.refreeze = False
        self.held = []
        self._stash = None
        self._spare_stream = None
        self._backup_bytes = 0
        self._pins = []
        self.graph_step = None

    def graph_reuse_enabled(self):
        from sglang.srt.live_update.cuda_graph.registry import enabled

        return (
            enabled()
            and len(getattr(self.scheduler.tp_worker, "model_runner_list", ())) <= 1
        )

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

    @property
    def stashed_graph_epoch(self):
        return (
            self.matching_graph_epoch(self.capture_model_signature())
            if self._stash
            else ""
        )

    def matching_graph_epoch(self, signature):
        slot = self._stash
        if (
            slot
            and slot.buffers.items() <= stages.named_buffers_signature().items()
            and signature == slot.signature
        ):
            return slot.epoch
        return ""

    def can_stash_cuda_graphs(self):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes

        runner = self.runner
        if len(getattr(self.scheduler.tp_worker, "model_runner_list", ())) > 1:
            return False
        if not any(
            getattr(runner, k, None) not in (None, runner.eager_runner)
            for k in _RUNNERS
        ):
            return False
        if not all(c.can_stash_graph_inputs() for c in self._communicators()):
            return False
        usage = getattr(runner, "graph_memory_usage", 0) or 0
        size = int(
            (sum(usage.values()) if isinstance(usage, dict) else usage) * (1 << 30)
        )
        override = envs.SGLANG_LIVE_UPDATE_CAPTURE_MIB.get() << 20
        required = (
            override if override > 0 else max(size * 3 // 2, 512 << 20)
        ) + stages.serving_reserve(runner)
        free = torch.cuda.mem_get_info()[0]
        if get_resources().graph_tms_slot is None:
            return free >= required
        if not self.scheduler.memory_saver_adapter.enabled:
            return False
        saved = self._backup_bytes = pool.estimate_graph_pool_bytes(
            pool.get_global_graph_memory_pool()
        )
        host = saved * self.scheduler.tp_group.world_size * 6 // 5 + (2 << 30)
        return (
            saved > 0
            and free + saved >= required
            and host_memory_headroom_bytes() >= host
        )

    def evict_stashed_cuda_graphs(self):
        # All ranks join both fences even if one already lost its local slot.
        self._retire("evict_stashed_graph_inputs")
        if not self._stash:
            return
        _dispose(self._stash.runner)
        self._stash = None
        _collect_retired_graphs()

    def _detach(self):
        pool._teardown_borrow_pool()
        _reset_glue(self.runner.decode_cuda_graph_runner)
        # The attention backend owns capture-sized tensors too. Transfer it
        # with the spare slot, or release it with the rest of this generation.
        for name in (*_RUNNERS, "graph_shared_output", "attn_backend", "eager_runner"):
            setattr(self.runner, name, None)
        self._pins = []
        self.graph_step = None
        _bind_pool(None)
        stages.rounding_tables().clear()

    def stash_cuda_graphs(self, epoch, baseline_sig):
        self.evict_stashed_cuda_graphs()
        self._retire("stash_graph_inputs")
        resources = get_resources()
        stream = get_stream(pool._CAPTURE_STREAM_NAME)
        # A restored pair already owns every object referenced by these graphs.
        pins = self._pins or snapshot_triton_compiled_kernels()
        stages.clear_sglang_lru_caches(pinned_cuda_tensors=None if self._pins else pins)
        state = {k: getattr(self.runner, k) for k in _FIELDS if hasattr(self.runner, k)}
        slot = self._stash = _Slot(
            epoch,
            baseline_sig,
            stages.named_buffers_signature(),
            state,
            resources.graph_memory_pool,
            resources.graph_pool_borrow,
            stream,
            resources.graph_tms_slot,
            stages.rounding_tables().copy(),
            pins,
            self._backup_bytes,
            self.graph_step,
        )
        self._detach()
        if slot.tag is not None:
            self.scheduler.memory_saver_adapter.pause(pool.get_graph_memory_saver_tag())
            resources.graph_tms_slot = 1 - slot.tag
        other = self._spare_stream
        while other is None or other.cuda_stream == stream.cuda_stream:
            other = torch.cuda.Stream(device=stream.device)
        set_stream(pool._CAPTURE_STREAM_NAME, other)
        self._spare_stream = None

    def release_cuda_graphs(self, *, evict_stash=True):
        if evict_stash:
            self.evict_stashed_cuda_graphs()
        self._retire("reset_graph_inputs")
        _dispose(vars(self.runner))
        self._detach()
        stages.clear_sglang_lru_caches()
        _collect_retired_graphs()

    def restore_stashed_cuda_graphs(self, expected_epoch):
        slot = self._stash
        if (
            not slot
            or expected_epoch != slot.epoch
            or not slot.buffers.items() <= stages.named_buffers_signature().items()
        ):
            raise RuntimeError("Stashed graph epoch or buffer identity changed")
        if slot.tag is not None:
            if slot.backup_bytes and torch.cuda.mem_get_info()[0] < slot.backup_bytes:
                raise RuntimeError("Insufficient HBM to resume paused graphs")
            get_resources().graph_tms_slot = slot.tag
            self.scheduler.memory_saver_adapter.resume(
                pool.get_graph_memory_saver_tag()
            )
        self._spare_stream = get_stream(pool._CAPTURE_STREAM_NAME)
        set_stream(pool._CAPTURE_STREAM_NAME, slot.stream)
        _bind_pool(slot.pool, slot.borrow)
        # Candidate mappings were retired before undo. No collective may
        # follow rank-local swap/flush failure until the reply barrier.
        torch.cuda.synchronize()
        for comm in self._communicators():
            comm.restore_stashed_graph_inputs()
        for name, value in slot.runner.items():
            setattr(self.runner, name, value)
        stages.rounding_tables().update(slot.tables)
        self._pins = slot.pins
        self.graph_step = slot.graph_step
        self._stash = None
        self._prewarm()
        return slot.signature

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
        # BACKENDS + GRAPHS has already installed a new backend. A GRAPHS-only
        # recapture must also start with a fresh owner, with or without a spare.
        if getattr(self.runner, "attn_backend", ...) is None:
            self.init_all_attention_backends()
        from contextlib import nullcontext

        from sglang.srt.live_update.cuda_graph.registry import enabled

        policy = nullcontext()
        if enabled():
            from sglang.srt.live_update.graph_bridge import recapture_policy

            policy = recapture_policy()
        with pool.recapture_scope(self.runner), policy:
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
