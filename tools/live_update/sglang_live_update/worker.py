"""Rank admission, resource validation and graph recapture."""

from __future__ import annotations

import gc
import sys

import msgspec
import torch
from sglang_live_update import recorder, stages, swap
from sglang_live_update.manager import RankUpdater
from sglang_live_update.source_tree import _module

from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_resources

_RUNNERS = ("decode_cuda_graph_runner", "prefill_cuda_graph_runner")
_DETOK_STEPS = frozenset(
    {
        "detokenizer_snapshot",
        "detokenizer_swap",
        "detokenizer_finalize",
        "detokenizer_abort",
        "detokenizer_undo",
    }
)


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
            if hasattr(glue, "disabled"):
                glue.disabled = False


def _dispose(state):
    graphs = [state.get(key) for key in _RUNNERS]
    for graph in graphs:
        if graph is not None and graph is not state.get("eager_runner"):
            graph.backend.cleanup()


def _collect_retired_graphs():
    # Thaw only for cycles owned by retired graphs. SGLang's own capture
    # already runs a full collection on exit and preserves the frozen heap.
    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        gc.collect()
    finally:
        if frozen:
            gc.freeze()
    torch.cuda.empty_cache()


class SchedulerAdapter:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.closed = self.reenter = False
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
        from sglang_live_update.manager import handle_scheduler_live_update_step

        from sglang.srt.distributed.communication_op import (
            control_request_all_gather_object,
        )

        if req.step in _DETOK_STEPS:
            if self.rank == 0:
                self.scheduler.ipc_channels.send_to_detokenizer.send_output(req, req)
            return None
        return handle_scheduler_live_update_step(
            self.updater,
            req,
            tp_rank=self.rank,
            all_gather=control_request_all_gather_object,
        )

    def filter_requests(self, requests, kv_gate=None):
        if not self.closed and self.held:
            requests, self.held = self.held + requests, []
        # KVReleaseGate materializes its input. Check the update gate after it
        # yields each item so a quiesce can still close the rest of this batch.
        if kv_gate is not None:
            requests = kv_gate.admit(requests)
        return self._iter_requests(requests) if requests else requests

    def _iter_requests(self, requests):
        from sglang_live_update.ipc import LiveUpdateWorkerReqInput

        for req in requests:
            if isinstance(req, LiveUpdateWorkerReqInput):
                yield req
            elif self.closed or self.held:
                self.held.append(req)
            else:
                yield req

    def after_ingest(self):
        if self.reenter:
            self.reenter = False
            raise LiveUpdateLoopReentry()

    def wait_for_release(self):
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
        _drain()
        for comm in self._communicators():
            getattr(comm, operation)()
        _drain()

    def matching_graph_epoch(self, signature):
        # This adapter rebuilds graphs on undo.
        return ""

    def _detach(self):
        pool._teardown_borrow_pool()
        _reset_glue(self.runner.decode_cuda_graph_runner)
        for name in (*_RUNNERS, "graph_shared_output", "attn_backend", "eager_runner"):
            setattr(self.runner, name, None)
        _bind_pool(None)
        stages.rounding_tables().clear()

    def release_cuda_graphs(self):
        self._retire("reset_graph_inputs")
        _dispose(vars(self.runner))
        self._detach()
        stages.clear_sglang_lru_caches()
        _collect_retired_graphs()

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
        if getattr(self.runner, "attn_backend", ...) is None:
            self.init_all_attention_backends()
        self.scheduler.init_all_cuda_graphs()
        self._prewarm()


def init_rank(scheduler, rank):
    from sglang_live_update.host import default_kernel_adapters
    from sglang_live_update.ipc import LiveUpdateWorkerReqInput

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
            and not hasattr(comm, "reset_graph_inputs")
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


_pending = _committed = None


def handle_detokenizer_live_update(req):
    """One pending change, one undo slot. Commit replaces the slot only on finalize."""
    global _pending, _committed
    from sglang_live_update.ipc import LiveUpdateWorkerReqOutput

    def reply(ok=True, **extra):
        return LiveUpdateWorkerReqOutput(
            rid=req.rid, replies=[dict(tx_id=req.tx_id, ok=ok, **extra)]
        )

    step = req.step.removeprefix("detokenizer_")
    if step == "snapshot":
        return reply(record=msgspec.to_builtins(recorder.serving_snapshot()))
    try:
        if _pending:
            tx, journal, undo = _pending
            if tx != req.tx_id:
                raise RuntimeError("Detokenizer transaction already active")
            if step == "finalize":
                _committed = None if undo else (tx, journal)
            elif step == "abort":
                swap.revert(journal)
            elif step == ("undo" if undo else "swap"):
                return reply()
            else:
                raise RuntimeError(f"Unexpected step: {step}")
            _pending = None
        elif step == "swap":
            journal = swap.apply_files(
                req.files,
                req.old_files,
                req.files,
                lambda p: sys.modules.get(_module(p)),
            )
            _pending = (req.tx_id, journal, False)
        elif step == "undo":
            if not _committed or _committed[0] != req.stash_epoch:
                raise RuntimeError("Detokenizer undo epoch mismatch")
            _pending = (req.tx_id, swap.revert(_committed[1]), True)
        elif step not in ("abort", "finalize"):
            raise RuntimeError(f"Unknown step: {step}")
        return reply()
    except Exception as exc:
        return reply(False, error=f"{type(exc).__name__}: {exc}")


detokenizer_snapshot = handle_detokenizer_live_update
