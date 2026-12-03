"""SGLang 多进程直驱启动与零阻塞单步执行封装（对标 DeepInfer `examples/_launch.py` + `LLMEngine.step`）。

关键性能对齐点：
1. 绝不在 `step()` 中调用全设备同步 `device_module.synchronize()`（避免打断 CANN TaskQueue 异步流水）；
2. 当开启 Overlap (`enable_overlap=True`，对标 DeepInfer `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1`) 时，
   Step t 的 CPU 调度与前向下发与 Step t-1 的 NPU 计算完全重叠，Step t-1 的 CPU 后处理与 Step t 的 NPU 前向重叠；
3. 阶段切换/结束时通过 `flush_inflight()` 排空在途结果（对标 DeepInfer `flush_inflight_reqs()`）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import multiprocessing as mp
import os
from pathlib import Path
import selectors
import signal
import tempfile
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.server_args import PortArgs, ServerArgs


class DirectEngine:
    """将 SGLang `Scheduler` 封装为对标 DeepInfer `llm.llm_engine` 的无阻塞单步接口。"""

    def __init__(self, scheduler: Scheduler, tp_rank: int, dp_rank: int, cp_size: int) -> None:
        self.scheduler = scheduler
        self.tp_rank = tp_rank
        self.dp_rank = dp_rank
        self.cp_size = cp_size

        scheduler.enable_continuous_input_polling = False
        if hasattr(scheduler, "min_free_slots_delayer"):
            scheduler.min_free_slots_delayer = None
        if hasattr(scheduler, "prefill_decode_interval"):
            scheduler.prefill_decode_interval = 0
        if hasattr(scheduler, "_prefill_decode_interval_remaining"):
            scheduler._prefill_decode_interval_remaining = 0

        if scheduler.enable_overlap:
            scheduler.enable_skip_finishing_decode = True
            scheduler.result_queue = deque()
        else:
            scheduler.enable_skip_finishing_decode = False

        # 关闭外部 Tokenizer / Detokenizer ZMQ Socket，彻底消除 IPC 序列化开销
        for ch in (scheduler.ipc_channels.send_to_tokenizer, scheduler.ipc_channels.send_to_detokenizer):
            if ch is not None and getattr(ch, "socket", None) is not None:
                ch.socket.close(linger=0)
                ch.socket = None

        # 在模型加载（import deep_gemm）完成后再次强制写回预检通过的 CPATH / CPLUS_INCLUDE_PATH，防止模块 import 期覆盖
        if raw_bisheng_env := os.environ.get("BENCH_BISHENG_ENV_JSON"):
            import json

            for k, v in json.loads(raw_bisheng_env).items():
                if v:
                    os.environ[k] = v
                else:
                    os.environ.pop(k, None)

        # 仅当开启 Decode (MC2 low_latency) 时提前完成 moe_ep_group 建链；纯 Prefill 只用 tp_group，跳过可省下 ~3.8GB HBM
        if os.environ.get("BENCH_NEEDS_DECODE_EP", "1") == "1":
            self._prewarm_moe_ep_hccl()

    def _prewarm_moe_ep_hccl(self) -> None:
        import torch
        import torch.distributed as dist
        from sglang.srt.runtime_context import get_parallel

        s = self.scheduler
        parallel = get_parallel()
        ep_group = getattr(getattr(parallel, "moe_ep_group", None), "device_group", None)
        if ep_group is None or getattr(parallel, "ep_size", 1) <= 1:
            return
        s.device_module.empty_cache()
        warmup = torch.zeros(1, dtype=torch.int32, device=s.device)
        dist.all_reduce(warmup, group=ep_group)
        if hasattr(ep_group, "_get_backend"):
            backend = ep_group._get_backend(torch.device(s.device))
            if hasattr(backend, "get_hccl_comm_name"):
                backend.get_hccl_comm_name(parallel.moe_ep_rank)
        s.device_module.synchronize()
        del warmup
        s.device_module.empty_cache()

    def set_log_enabled(self, enabled: bool) -> None:
        reporter = getattr(self.scheduler, "metrics_reporter", None)
        if reporter is not None and hasattr(reporter, "is_stats_logging_rank"):
            reporter.is_stats_logging_rank = bool(enabled and self.tp_rank == 0)

    def has_pending_prefill(self) -> bool:
        from sglang.srt.disaggregation.mode import DisaggregationMode

        s = self.scheduler
        if s.waiting_queue or s.chunked_req is not None:
            return True
        if s.disaggregation_mode == DisaggregationMode.PREFILL:
            bq = getattr(s, "disagg_prefill_bootstrap_queue", None)
            if bq is not None and getattr(bq, "queue", None):
                return True
        return False

    def has_unfinished_requests(self) -> bool:
        if self.has_pending_prefill():
            return True
        rb = self.scheduler.running_batch
        return rb is not None and not rb.is_empty()

    def step(self) -> tuple[Any, int]:
        """执行单步调度与前向下发（对标 `llm.llm_engine.step()`，无全设备强同步阻塞）。"""
        from sglang.srt.disaggregation.mode import DisaggregationMode

        s = self.scheduler
        s.increment_scheduler_iterations()

        if s.disaggregation_mode == DisaggregationMode.PREFILL:
            # 固定 PD Prefill 路径（如 DeepGEMM fused_op）
            s.disagg_prefill_bootstrap_queue.move_bootstrapped(s.waiting_queue)
            plan = s.get_next_disagg_prefill_batch_to_run(
                running_batch=s.running_batch, last_batch=s.last_batch
            )
            s.running_batch = plan.running_batch
            batch = s.ngram_embedding_manager.prepare_for_forward(
                plan.batch_to_run, chunked_req=s.chunked_req
            )
            s.cur_batch_for_debug = batch
            if batch is None:
                raise RuntimeError("Scheduled empty batch in disagg prefill step")
            if s.enable_staging:
                s.maybe_prefetch_staging_for_batch(batch)
            result = s.run_batch(batch)
            s.process_batch_result(batch, result)
            s.process_disagg_prefill_transfer_queue()
            s.last_batch = batch
        elif s.enable_overlap:
            # Zero-Overhead Overlap 路径（1:1 对标 DeepInfer ZOS=1，CPU 调度/后处理与 NPU 计算重叠）
            def _pop_and_process() -> None:
                prev_batch, prev_result = s.result_queue.popleft()
                s.process_batch_result(prev_batch, prev_result)

            process_early = s.should_process_last_batch_early(s.last_batch)
            if process_early:
                _pop_and_process()
                if s.enable_unified_memory:
                    s.token_to_kv_pool_allocator.flush_opportunistic()

            plan = s.get_next_batch_to_run(
                running_batch=s.running_batch, last_batch=s.last_batch
            )
            s.running_batch = plan.running_batch
            batch = s.cur_batch_for_debug = plan.batch_to_run
            if batch is None:
                raise RuntimeError("Scheduled empty batch in overlap step")

            batch_result = s.run_batch(batch)
            s._apply_war_barrier()
            s.result_queue.append((batch.copy(), batch_result))

            if s.last_batch and not process_early:
                _pop_and_process()
            if s.is_generation:
                s.launch_batch_sample_if_needed(batch_result, batch)
            s.last_batch = batch
        else:
            # 同步调度路径（对标 DeepInfer ZOS=0，仅依赖内部细粒度 D2H Event，不做全设备 synchronize）
            plan = s.get_next_batch_to_run(
                running_batch=s.running_batch, last_batch=s.last_batch
            )
            s.running_batch = plan.running_batch
            batch = s.cur_batch_for_debug = plan.batch_to_run
            if batch is None:
                raise RuntimeError("Scheduled empty batch in normal step")
            result = s.run_batch(batch)
            s.process_batch_result(batch, result)
            s.last_batch = batch

        if batch.forward_mode.is_extend():
            stats = getattr(batch, "prefill_stats", None)
            processed = int(stats.log_input_tokens) if stats is not None else int(sum(batch.extend_lens))
        else:
            processed = 0
        return batch, processed

    def flush_inflight(self) -> None:
        """排空 Overlap 队列中的在途 batch（对标 DeepInfer `flush_inflight_reqs()`）。"""
        s = self.scheduler
        if not s.enable_overlap:
            return
        while s.result_queue:
            prev_batch, prev_result = s.result_queue.popleft()
            s.process_batch_result(prev_batch, prev_result)
        if s.last_batch is not None:
            if s.last_batch.forward_mode.is_extend():
                exclude = [r for r in (s.chunked_req, getattr(s.last_batch, "chunked_req", None)) if r is not None]
                s.last_batch.filter_batch(reqs_to_exclude=exclude)
                if not s.last_batch.is_empty() and s.last_batch is not s.running_batch:
                    from sglang.srt.managers.scheduler_components.request_list import move

                    move(
                        [r for req_list in ([s.last_batch.reqs],) for r in req_list if r not in s.running_reqs],
                        s.running_reqs,
                    )
                    if s.running_batch.is_empty():
                        s.running_batch = s.last_batch
                    else:
                        s.running_batch.merge_batch(s.last_batch)
            s.running_batch.filter_batch()
            s.last_batch = None


def _rank_cpus(local_rank: int) -> set[int]:
    if layout := os.environ.get("P8_CPU_LAYOUT"):
        groups = [
            set(range(int(a), int(b) + 1))
            for part in layout.split(";")
            for a, b in [part.strip().split("-")]
        ]
        return groups[local_rank]
    first = [144, 156, 48, 60, 72, 84, 168, 180][local_rank % 8]
    return set(range(first, first + 12))


def _worker_entry(
    server_args: ServerArgs,
    port_args: PortArgs,
    local_rank: int,
    tp_rank: int,
    dp_rank: int,
    cp_size: int,
    pipe_writer: Any,
    main_fn: Callable[[DirectEngine], None],
) -> None:
    from _config import configure_sglang_path

    configure_sglang_path()
    from sglang.srt.managers import scheduler as scheduler_mod

    if server_args.disaggregation_mode == "prefill":
        # 进程内直驱无需外部 Decode 节点与 Bootstrap Server：将 KVManager 替换为纯内存 FakeKVManager，避免网络初始化与 60s 注册重试
        from sglang.srt.disaggregation import prefill as disagg_prefill_mod
        from sglang.srt.disaggregation import utils as disagg_utils_mod
        from sglang.srt.disaggregation.fake import FakeKVManager

        _orig_get_kv_class = disagg_utils_mod.get_kv_class

        def _inproc_get_kv_class(transfer_backend: Any, class_type: Any) -> Any:
            if class_type == disagg_utils_mod.KVClassType.MANAGER:
                return FakeKVManager
            return _orig_get_kv_class(transfer_backend, class_type)

        disagg_utils_mod.get_kv_class = _inproc_get_kv_class
        disagg_prefill_mod.get_kv_class = _inproc_get_kv_class

    def _hook(sched: Scheduler) -> None:
        engine = DirectEngine(sched, tp_rank, dp_rank, cp_size)
        try:
            main_fn(engine)
        finally:
            engine.flush_inflight()
            sched.device_module.synchronize()
            sched.gracefully_exit = True

    scheduler_mod.dispatch_event_loop = _hook
    scheduler_mod.run_scheduler_process(
        server_args, port_args, local_rank, tp_rank, 0, dp_rank, pipe_writer, tp_rank, dp_rank, tp_rank
    )


def launch_dp(
    server_args: ServerArgs,
    main_fn: Callable[[DirectEngine], None],
    *,
    ep_size: int,
    cp_size: int,
    affinity: str = "default",
    timeout_s: float = 3600.0,
) -> None:
    """对标 DeepInfer `launch_dp`：按节点分发并看护所有直驱 Worker 进程。"""
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.server_args import PortArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    node_rank = int(os.environ.get("RANK", "0"))
    num_nodes = int(os.environ.get("WORLD_SIZE", "1"))
    local_world_size = ep_size // num_nodes

    _set_envs_and_config(server_args)
    if hasattr(signal, "SIGQUIT"):
        signal.signal(signal.SIGQUIT, lambda *_: None)

    nccl_port = int(os.environ["MASTER_PORT"]) if "MASTER_PORT" in os.environ else get_free_port_below_ephemeral()
    ctx = mp.get_context("spawn")

    with tempfile.TemporaryDirectory(prefix="sgl-bench-") as tmp:
        p = Path(tmp).as_posix()
        ports = PortArgs(
            tokenizer_ipc_name=f"ipc://{p}/tok",
            scheduler_input_ipc_name=f"ipc://{p}/sched",
            detokenizer_ipc_name=f"ipc://{p}/detok",
            nccl_port=nccl_port,
            metrics_ipc_name=f"ipc://{p}/metrics",
            tokenizer_worker_ipc_name=None,
            decoupled_spec_ipc_config=None,
        )
        procs: dict[int, BaseProcess] = {}
        readers: list[Any] = []
        try:
            for local_rank in range(local_world_size):
                tp_rank = node_rank * local_world_size + local_rank
                dp_rank = tp_rank // cp_size
                reader, writer = ctx.Pipe(duplex=False)
                proc = ctx.Process(
                    target=_worker_entry,
                    args=(server_args, ports, local_rank, tp_rank, dp_rank, cp_size, writer, main_fn),
                    daemon=False,
                )
                if affinity == "local12" and hasattr(os, "sched_getaffinity"):
                    prev = os.sched_getaffinity(0)
                    try:
                        os.sched_setaffinity(0, _rank_cpus(local_rank))
                        proc.start()
                    finally:
                        os.sched_setaffinity(0, prev)
                else:
                    proc.start()
                writer.close()
                readers.append(reader)
                procs[tp_rank] = proc

            deadline = time.monotonic() + timeout_s
            with selectors.DefaultSelector() as sel:
                for tp_rank, proc in procs.items():
                    sel.register(proc.sentinel, selectors.EVENT_READ, tp_rank)
                while sel.get_map():
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"Benchmark exceeded {timeout_s}s")
                    for key, _ in sel.select(timeout=min(1.0, rem)):
                        tp_rank = key.data
                        proc = procs[tp_rank]
                        proc.join()
                        sel.unregister(key.fileobj)
                        if proc.exitcode != 0:
                            time.sleep(3.0)
                            raise RuntimeError(f"Worker rank {tp_rank} exited with code {proc.exitcode}")
        finally:
            for proc in procs.values():
                if proc.pid is not None and proc.is_alive():
                    proc.kill()
            for proc in procs.values():
                if proc.pid is not None:
                    proc.join()
            for r in readers:
                r.close()
