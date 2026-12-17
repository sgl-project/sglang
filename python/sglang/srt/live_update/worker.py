"""Bridge the live update protocol to a single TP scheduler."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

from sglang.srt.live_update import recorder, stages
from sglang.srt.live_update.kernels import TritonKernelAdapter
from sglang.srt.live_update.manager import RankUpdater
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


class SchedulerAdapter:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.closed = False
        self.reenter = False
        self.held = []
        self._refreeze = False

    def filter_requests(self, requests):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        for req in requests:
            if isinstance(req, LiveUpdateWorkerReqInput):
                yield req
            elif self.closed:
                self.held.append(req)
            else:
                if self.held:
                    pending = self.held
                    self.held = []
                    yield from pending
                yield req

    def is_fully_idle(self):
        return not self.held and self.scheduler.is_fully_idle()

    def set_live_update_gate(self, closed):
        self.closed = closed
        if not closed and self._refreeze:
            gc.freeze()
            self._refreeze = False

    def request_event_loop_reentry(self):
        self.reenter = True

    @property
    def runner(self):
        return self.scheduler.tp_worker.model_runner

    def capture_model_signature(self):
        return stages.capture_module_tree_signature(self.runner.model)

    def verify_model_signature(self, baseline):
        stages.verify_module_tree_signature(self.runner.model, baseline)
        if self._refreeze:
            gc.freeze()
            self._refreeze = False

    def invalidate_cuda_graph_archive(self):
        # Persistent Foundry graphs have no per-engine invalidation API yet.
        # Reject them at launch and fail closed if they are enabled later.
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        if get_foundry_adapter().enabled:
            raise RuntimeError("Cannot invalidate a persistent CUDA graph archive")

    def _reset_glue(self):
        decode = self.runner.decode_cuda_graph_runner
        glue = getattr(decode, "_glue_graph", None)
        if glue is not None:
            glue.reset()

    def release_cuda_graphs(self):
        import torch
        from sglang.srt.model_executor.runner import set_global_graph_memory_pool

        if gc.get_freeze_count():
            self._refreeze = True
            gc.unfreeze()
        torch.cuda.synchronize()
        self._reset_glue()
        runner = self.runner
        for name in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner"):
            graph = getattr(runner, name)
            if graph is not None and graph is not runner.eager_runner:
                graph.backend.cleanup()
            setattr(runner, name, None)
            del graph
        runner.graph_shared_output = None
        set_global_graph_memory_pool(None)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def flush_cache(self):
        if not self.scheduler.flush_cache():
            return False
        self._reset_glue()
        return True

    def init_all_attention_backends(self):
        self.scheduler.init_all_attention_backends()

    def init_all_cuda_graphs(self):
        self.scheduler.init_all_cuda_graphs()


def init_rank(scheduler: Scheduler, rank: int) -> tuple[SchedulerAdapter, RankUpdater]:
    from sglang.srt.live_update.cuda_jit_adapter import CudaJitKernelAdapter

    recorder.bind_process(recorder.ProcessRole.RANK, rank)
    adapter = SchedulerAdapter(scheduler)
    updater = RankUpdater(
        rank=rank,
        generation=recorder.generation(),
        scheduler=adapter,
        kernels=(TritonKernelAdapter(), CudaJitKernelAdapter()),
        snapshot_fn=recorder.serving_snapshot,
    )
    return adapter, updater


def run_loop(scheduler: Scheduler, dispatch):
    while True:
        try:
            return dispatch(scheduler)
        except LiveUpdateLoopReentry:
            continue


def detokenizer_snapshot(req):
    import msgspec
    from sglang.srt.managers.io_struct import LiveUpdateWorkerReqOutput

    if req.step != "detokenizer_snapshot":
        raise ValueError("Unexpected live update command for detokenizer")
    record = recorder.serving_snapshot()
    return LiveUpdateWorkerReqOutput(
        replies=[{"tx_id": req.tx_id, "record": msgspec.to_builtins(record)}]
    )
