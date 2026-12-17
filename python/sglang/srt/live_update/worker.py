"""Bridge the live update protocol to a single TP scheduler."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import gc
from typing import TYPE_CHECKING, Any, Optional

from sglang.srt.live_update import recorder, stages
from sglang.srt.live_update.kernels import (
    TritonKernelAdapter,
    snapshot_triton_compiled_kernels,
)
from sglang.srt.live_update.manager import RankUpdater
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


@dataclass
class _StashedGraphBundle:
    epoch: str
    baseline_sig: bytes
    attn_backend: Any
    decode_runner: Any
    prefill_runner: Any
    eager_runner: Any
    graph_shared_output: Any
    decode_captured: bool
    decode_capture_bs: list[int]
    graph_memory_usage: Any
    graph_time_usage: Any
    graph_memory_pool: Any
    capture_stream: Any
    pinned_triton_kernels: list[Any]
    pinned_lru_tensors: list[Any]
    tms_slot: Optional[int] = None
    tms_paused: bool = False
    released_hbm_bytes: int = 0
    prefill_attention_backend_str: Optional[str] = None
    decode_attention_backend_str: Optional[str] = None
    named_buffers_sig: tuple = ()
    saved_silu_tables: Optional[dict[Any, Any]] = None


class SchedulerAdapter:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.closed = False
        self.reenter = False
        self.held = []
        self._refreeze = False
        self.current_graph_epoch = "boot"
        self._stashed_graph: Optional[_StashedGraphBundle] = None
        self._alt_capture_stream: Any = None

    @staticmethod
    def _named_buffers_compatible(st: _StashedGraphBundle) -> bool:
        if not st.named_buffers_sig:
            return True
        from sglang.srt.live_update.state_guard import _named_buffers_signature

        cur_map = {entry[0]: entry for entry in _named_buffers_signature()}
        return all(cur_map.get(entry[0]) == entry for entry in st.named_buffers_sig)

    @property
    def stashed_graph_epoch(self) -> str:
        st = self._stashed_graph
        if st is None:
            return ""
        # Require exact parameter, buffer, and named-workspace storage pointers
        # so a moved buffer falls back to recapture rather than replaying old pointers.
        if (
            self.capture_model_signature() != st.baseline_sig
            or not self._named_buffers_compatible(st)
        ):
            self.evict_stashed_cuda_graphs()
            return ""
        return st.epoch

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
        return (
            not self.held
            and not getattr(
                getattr(self.scheduler, "weight_updater", None), "offload_tags", None
            )
            and self.scheduler.is_fully_idle()
        )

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

    def _reset_glue(self, decode_runner: Any = None):
        decode = (
            self.runner.decode_cuda_graph_runner
            if decode_runner is None
            else decode_runner
        )
        for attr in ("_metadata_glue", "_glue_graph"):
            glue = getattr(decode, attr, None)
            if glue is not None:
                glue.reset()

    def _live_custom_ar_v2_comms(self) -> list[Any]:
        """Collect active CustomAllReduceV2 instances owned by this rank's TP groups."""
        comms: list[Any] = []
        seen: set[int] = set()
        for attr in ("tp_group", "attn_tp_group"):
            grp = getattr(self.scheduler, attr, None)
            comm = getattr(grp, "ca_comm", None) if grp is not None else None
            if (
                comm is not None
                and id(comm) not in seen
                and callable(getattr(comm, "reset_graph_inputs", None))
                and not getattr(comm, "disabled", False)
            ):
                seen.add(id(comm))
                comms.append(comm)
        return comms

    def _estimate_graph_bytes(self) -> int:
        usage = getattr(self.runner, "graph_memory_usage", None)
        gb = 0.0
        if isinstance(usage, dict):
            gb = sum(float(v) for v in usage.values() if isinstance(v, (int, float)))
        elif isinstance(usage, (int, float)):
            gb = float(usage)
        if gb <= 0.0:
            gb = 4.0
        return int(gb * (1 << 30))

    def can_stash_cuda_graphs(self) -> bool:
        import torch
        from sglang.srt.mem_cache.host_memory import host_memory_headroom_bytes
        from sglang.srt.model_executor.runner import get_global_graph_memory_pool
        from sglang.srt.model_executor.runner_utils.pool import (
            estimate_graph_pool_bytes,
        )
        from sglang.srt.runtime_context import get_observability, get_resources
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        if get_foundry_adapter().enabled:
            return False
        if bool(get_observability().forward_hooks):
            return False
        if getattr(self.scheduler, "draft_worker", None) is not None:
            return False
        if getattr(self.scheduler, "uocr_runtime", None) is not None:
            return False
        if len(getattr(self.scheduler.tp_worker, "model_runner_list", ())) > 1:
            return False
        runner = self.runner
        if getattr(runner, "lora_manager", None) is not None:
            return False
        has_graph = any(
            getattr(runner, name, None) not in (None, runner.eager_runner)
            for name in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner")
        )
        if not has_graph:
            return False
        if not all(c.can_stash_graph_inputs() for c in self._live_custom_ar_v2_comms()):
            return False
        graph_bytes = self._estimate_graph_bytes()
        capture_budget = max(int(graph_bytes * 1.5) + (2 << 30), 4 << 30)
        free_bytes, _ = torch.cuda.mem_get_info()
        if get_resources().graph_tms_slot is None:
            reclaim_bytes = graph_bytes if self._stashed_graph is not None else 0
            return (free_bytes + reclaim_bytes) >= capture_budget
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_exec

        if (
            envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
            or get_exec().features.enable_decoder_swa_bounded_replay
        ):
            return False
        if not bool(
            getattr(
                getattr(self.scheduler, "memory_saver_adapter", None), "enabled", False
            )
        ):
            return False
        pool_bytes = estimate_graph_pool_bytes(get_global_graph_memory_pool())
        if pool_bytes <= 0:
            return False
        if (free_bytes + pool_bytes) < capture_budget:
            return False
        tp_size = max(1, int(getattr(self.scheduler, "tp_size", 1) or 1))
        nnodes = max(
            1,
            int(
                getattr(
                    getattr(self.scheduler, "server_args", None),
                    "nnodes",
                    1,
                )
                or 1
            ),
        )
        local_tp_size = max(1, tp_size // nnodes)
        host_required = local_tp_size * int(1.2 * pool_bytes) + (2 << 30)
        return host_memory_headroom_bytes() >= host_required

    def check_graph_stash_ready(self, stash_op: str) -> bool:
        import torch

        st = self._stashed_graph
        if stash_op.startswith("stash|"):
            if st is None:
                return False
            if st.tms_slot is None:
                return True
            if not st.tms_paused or st.released_hbm_bytes <= 0:
                return False
            free_bytes, _ = torch.cuda.mem_get_info()
            graph_bytes = self._estimate_graph_bytes()
            capture_budget = max(int(graph_bytes * 1.5) + (2 << 30), 4 << 30)
            return free_bytes >= capture_budget
        if stash_op.startswith("restore|"):
            _, target_ep = stash_op.split("|", 1)
            if st is None or st.epoch != target_ep:
                return False
            if (
                self.capture_model_signature() != st.baseline_sig
                or not self._named_buffers_compatible(st)
            ):
                return False
            if not st.tms_paused:
                return True
            free_bytes, _ = torch.cuda.mem_get_info()
            return free_bytes >= max(st.released_hbm_bytes, 0) + (512 << 20)
        return True

    def evict_stashed_cuda_graphs(self) -> None:
        if self._stashed_graph is None:
            return
        import torch

        if gc.get_freeze_count():
            self._refreeze = True
            gc.unfreeze()
        st = self._stashed_graph
        self._stashed_graph = None
        torch.cuda.synchronize()
        for comm in self._live_custom_ar_v2_comms():
            comm.evict_stashed_graph_inputs()
        self._reset_glue(st.decode_runner)
        g = None
        for g in (st.decode_runner, st.prefill_runner):
            if g is not None and g is not st.eager_runner:
                g.backend.cleanup()
        del g
        st.pinned_triton_kernels.clear()
        st.pinned_lru_tensors.clear()
        del st
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def stash_cuda_graphs(self, epoch: str, baseline_sig: bytes) -> None:
        import torch
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            set_graph_pool_id,
        )
        from sglang.srt.model_executor.runner import (
            get_global_graph_memory_pool,
            set_global_graph_memory_pool,
        )
        from sglang.srt.model_executor.runner_utils.pool import (
            _CAPTURE_STREAM_NAME,
            _teardown_borrow_pool,
            estimate_graph_pool_bytes,
            get_graph_memory_saver_tag,
        )
        from sglang.srt.runtime_context import get_resources, get_stream, set_stream

        self.evict_stashed_cuda_graphs()
        if gc.get_freeze_count():
            self._refreeze = True
            gc.unfreeze()
        torch.cuda.synchronize()
        self._reset_glue()
        _teardown_borrow_pool()
        # PyTorch's CUDAGraph.reset() calls clearCublasWorkspacesForStream(capture_stream)
        # (pytorch#193402), and PyTorch's stream pool has 32 round-robin slots.
        # Ensure the next capture uses a distinct raw cuda_stream handle so destroying
        # B never frees A's cuBLAS workspace.
        active_capture_stream = get_stream(_CAPTURE_STREAM_NAME)
        next_stream = self._alt_capture_stream
        while (
            next_stream is None
            or next_stream.device != active_capture_stream.device
            or next_stream.cuda_stream == active_capture_stream.cuda_stream
        ):
            next_stream = torch.cuda.Stream(device=active_capture_stream.device)
        self._alt_capture_stream = None
        pinned_lru: list[Any] = []
        stages.clear_sglang_lru_caches(pinned_cuda_tensors=pinned_lru)
        import sys as _sys

        _act_mod = _sys.modules.get("sglang.kernels.ops.activation.activation")
        _act_tables = (
            getattr(_act_mod, "_silu_rounding_tables", None)
            if _act_mod is not None
            else None
        )
        saved_silu_tables: Optional[dict[Any, Any]] = (
            dict(_act_tables) if isinstance(_act_tables, dict) else None
        )
        if isinstance(_act_tables, dict) and _act_tables:
            pinned_lru.extend(_act_tables.values())
            _act_tables.clear()
        runner = self.runner
        active_slot = get_resources().graph_tms_slot
        active_tag = get_graph_memory_saver_tag()
        from sglang.srt.live_update.state_guard import _named_buffers_signature

        st = _StashedGraphBundle(
            epoch=epoch,
            baseline_sig=baseline_sig,
            attn_backend=runner.attn_backend,
            decode_runner=runner.decode_cuda_graph_runner,
            prefill_runner=runner.prefill_cuda_graph_runner,
            eager_runner=runner.eager_runner,
            graph_shared_output=runner.graph_shared_output,
            decode_captured=bool(getattr(runner, "decode_cuda_graph_captured", False)),
            decode_capture_bs=list(
                getattr(runner, "decode_cuda_graph_capture_bs", []) or []
            ),
            graph_memory_usage=copy.deepcopy(
                getattr(runner, "graph_memory_usage", None)
            ),
            graph_time_usage=copy.deepcopy(getattr(runner, "graph_time_usage", None)),
            graph_memory_pool=get_global_graph_memory_pool(),
            capture_stream=active_capture_stream,
            pinned_triton_kernels=snapshot_triton_compiled_kernels(),
            pinned_lru_tensors=pinned_lru,
            tms_slot=active_slot,
            prefill_attention_backend_str=getattr(
                runner, "prefill_attention_backend_str", None
            ),
            decode_attention_backend_str=getattr(
                runner, "decode_attention_backend_str", None
            ),
            named_buffers_sig=_named_buffers_signature(),
            saved_silu_tables=saved_silu_tables,
        )
        self._stashed_graph = st
        for comm in self._live_custom_ar_v2_comms():
            comm.stash_graph_inputs()
        runner.decode_cuda_graph_runner = None
        runner.prefill_cuda_graph_runner = None
        runner.graph_shared_output = None
        set_global_graph_memory_pool(None)
        set_graph_pool_id(None)
        if active_slot is not None:
            pool_bytes = estimate_graph_pool_bytes(st.graph_memory_pool)
            torch.cuda.synchronize()
            free_before, _ = torch.cuda.mem_get_info()
            self.scheduler.memory_saver_adapter.pause(active_tag)
            torch.cuda.synchronize()
            free_after, _ = torch.cuda.mem_get_info()
            st.tms_paused = True
            delta = free_after - free_before
            st.released_hbm_bytes = max(pool_bytes, delta) if delta > 0 else 0
            get_resources().graph_tms_slot = 1 - active_slot
        set_stream(_CAPTURE_STREAM_NAME, next_stream)
        torch.cuda.synchronize()

    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes:
        import torch
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            set_graph_pool_id,
        )
        from sglang.srt.model_executor.runner import set_global_graph_memory_pool
        from sglang.srt.model_executor.runner_utils.pool import (
            _CAPTURE_STREAM_NAME,
            _teardown_borrow_pool,
        )
        from sglang.srt.runtime_context import get_resources, get_stream, set_stream

        st = self._stashed_graph
        if st is None or st.epoch != expected_epoch:
            got = st.epoch if st is not None else "<empty>"
            raise RuntimeError(
                f"Stashed CUDA graph epoch mismatch: expected {expected_epoch!r}, got {got!r}"
            )
        sig = st.baseline_sig
        if (
            self.capture_model_signature() != sig
            or not self._named_buffers_compatible(st)
        ):
            raise RuntimeError(
                "Model parameter, buffer, or named workspace pointer moved; cannot restore stashed CUDA graphs"
            )
        torch.cuda.synchronize()
        _teardown_borrow_pool()
        if st.tms_paused:
            free_bytes, _ = torch.cuda.mem_get_info()
            needed_bytes = max(st.released_hbm_bytes, 0) + (512 << 20)
            if free_bytes < needed_bytes:
                raise RuntimeError(
                    f"Insufficient free HBM to resume paused CUDA graphs: "
                    f"free={free_bytes} < needed={needed_bytes}"
                )
            tag = f"cuda_graph_slot_{st.tms_slot}"
            self.scheduler.memory_saver_adapter.resume(tag)
            torch.cuda.synchronize()
            st.tms_paused = False
            get_resources().graph_tms_slot = st.tms_slot
        prev_stream = get_stream(_CAPTURE_STREAM_NAME)
        if prev_stream.cuda_stream != st.capture_stream.cuda_stream:
            self._alt_capture_stream = prev_stream
        set_global_graph_memory_pool(st.graph_memory_pool)
        set_graph_pool_id(st.graph_memory_pool)
        set_stream(_CAPTURE_STREAM_NAME, st.capture_stream)
        for comm in self._live_custom_ar_v2_comms():
            comm.restore_stashed_graph_inputs()
        runner = self.runner
        runner.attn_backend = st.attn_backend
        if st.prefill_attention_backend_str is not None:
            runner.prefill_attention_backend_str = st.prefill_attention_backend_str
        if st.decode_attention_backend_str is not None:
            runner.decode_attention_backend_str = st.decode_attention_backend_str
        runner.eager_runner = st.eager_runner
        runner.prefill_cuda_graph_runner = st.prefill_runner
        runner.decode_cuda_graph_runner = st.decode_runner
        runner.graph_shared_output = st.graph_shared_output
        runner.decode_cuda_graph_captured = st.decode_captured
        runner.decode_cuda_graph_capture_bs = list(st.decode_capture_bs)
        if st.graph_memory_usage is not None:
            runner.graph_memory_usage = st.graph_memory_usage
        if st.graph_time_usage is not None:
            runner.graph_time_usage = st.graph_time_usage
        self._reset_glue()
        self.current_graph_epoch = st.epoch
        if st.saved_silu_tables is not None:
            import sys as _sys

            _act_mod = _sys.modules.get("sglang.kernels.ops.activation.activation")
            _act_tables = (
                getattr(_act_mod, "_silu_rounding_tables", None)
                if _act_mod is not None
                else None
            )
            if isinstance(_act_tables, dict):
                _act_tables.clear()
                _act_tables.update(st.saved_silu_tables)
        owner = st.decode_runner or st.prefill_runner or st.eager_runner
        if owner is not None and hasattr(owner, "__dict__"):
            owner.__dict__.setdefault("_lu_triton_pins", list(st.pinned_triton_kernels))
            owner.__dict__.setdefault("_lu_lru_pins", list(st.pinned_lru_tensors))
        torch.cuda.synchronize()
        self._stashed_graph = None
        return sig

    def release_cuda_graphs(self, *, evict_stash: bool = True):
        import torch
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            set_graph_pool_id,
        )
        from sglang.srt.model_executor.runner import set_global_graph_memory_pool
        from sglang.srt.model_executor.runner_utils.pool import _teardown_borrow_pool

        if gc.get_freeze_count():
            self._refreeze = True
            gc.unfreeze()
        torch.cuda.synchronize()
        for comm in self._live_custom_ar_v2_comms():
            comm.reset_graph_inputs()
        self._reset_glue()
        _teardown_borrow_pool()
        runner = self.runner
        for name in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner"):
            graph = getattr(runner, name)
            if graph is not None and graph is not runner.eager_runner:
                graph.backend.cleanup()
            setattr(runner, name, None)
            del graph
        runner.graph_shared_output = None
        if not evict_stash:
            runner.attn_backend = None
            runner.eager_runner = None
        set_global_graph_memory_pool(None)
        set_graph_pool_id(None)
        stages._clear_activation_rounding_tables()
        if evict_stash and self._stashed_graph is not None:
            self.evict_stashed_cuda_graphs()
        else:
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
    from sglang.srt.live_update.state_guard import StateGuard, register_builtin_resets

    recorder.bind_process(recorder.ProcessRole.RANK, rank)
    adapter = SchedulerAdapter(scheduler)
    updater = RankUpdater(
        rank=rank,
        generation=recorder.generation(),
        scheduler=adapter,
        kernels=(TritonKernelAdapter(), CudaJitKernelAdapter()),
        snapshot_fn=recorder.serving_snapshot,
        state_guard=StateGuard(scheduler),
    )
    register_builtin_resets(updater.resets, scheduler)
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
