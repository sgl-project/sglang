"""Live-update transport and process ownership for the single-node HTTP server."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec
from sglang.srt.live_update import recorder
from sglang.srt.live_update.kernels import TritonKernelAdapter
from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateManager,
    Phase,
    RankStep,
    decode_rank_step_replies,
)
from sglang.srt.live_update.recorder import ProcessRole, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
    WeightCacheGenerationTracker,
)

logger = logging.getLogger(__name__)


class Admission:
    """Event-loop-only ownership of HTTP admission, including streaming bodies."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.active = 0
        self.writer = None

    @property
    def closed(self):
        manager = self.tokenizer.live_update_manager
        return self.writer is not None or (
            manager is not None and manager.status().state == EngineState.UNHEALTHY
        )

    async def execute(self, phase, call):
        from sglang.srt.managers.io_struct import LiveUpdateReqOutput

        if phase not in (Phase.COMMIT, Phase.RESTART, Phase.ROLLBACK):
            return await call()
        if self.writer is not None or self.active or self.tokenizer.rid_to_state:
            return LiveUpdateReqOutput(
                success=False,
                error_code="busy",
                message="Engine is busy; retry when idle",
            )

        # Disconnects must not reopen admission while to_thread is still mutating.
        def done(task):
            self.writer = None
            if not task.cancelled():
                task.exception()

        self.writer = asyncio.create_task(call())
        self.writer.add_done_callback(done)
        return await asyncio.shield(self.writer)


class LiveUpdateMiddleware:
    def __init__(self, app, admission):
        self.app = app
        self.admission = admission

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        root_path = (scope.get("root_path") or "").rstrip("/")
        path = scope["path"]
        rel_path = (
            path[len(root_path) :]
            if root_path and path.startswith(root_path + "/")
            else path
        )
        if rel_path == "/live_update":
            return await self.app(scope, receive, send)
        if self.admission.closed:
            from starlette.responses import JSONResponse

            response = JSONResponse(
                {"error": "Engine temporarily unavailable"}, status_code=503
            )
            return await response(scope, receive, send)
        self.admission.active += 1
        try:
            return await self.app(scope, receive, send)
        finally:
            self.admission.active -= 1


class HttpWorkerSupervisor:
    """Synchronous manager calls run off-loop. Only the serving loop touches ZMQ."""

    def __init__(self, tokenizer, handles, daemons, coordinator):
        self.tokenizer = tokenizer
        self.handles = handles
        self.daemons = daemons
        self.coordinator = coordinator
        self.daemon_generation = 0
        self._restart_deadline: float | None = None

    def expected_processes(self):
        group = self.handles.scheduler_result
        gen = self.handles.generation
        roster = [(ProcessRole.HTTP, 0, os.getpid(), 0)]
        for role, children, generation in (
            (ProcessRole.RANK, group.scheduler_procs, gen),
            (ProcessRole.DETOKENIZER, group.detokenizer_procs, gen),
            (ProcessRole.WEIGHT_DAEMON, self.daemons, self.daemon_generation),
        ):
            for rank, proc in enumerate(children):
                if not proc.is_alive():
                    raise RuntimeError(
                        f"{role.value}[{rank}] exited before live update"
                    )
                roster.append((role, rank, proc.pid, generation))
        return roster

    def _on_loop(self, coroutine, deadline_s):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.tokenizer.event_loop)
        try:
            return future.result(timeout=deadline_s)
        except TimeoutError:
            future.cancel()
            raise TimeoutError("Live update worker RPC timed out") from None

    def _request(self, deadline_s, **kwargs):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        request = LiveUpdateWorkerReqInput(**kwargs)
        result = self._on_loop(
            self.tokenizer.live_update_worker_communicator(request), deadline_s
        )
        if len(result) != 1:
            raise RuntimeError("Missing or duplicate live update worker response")
        if not result[0].replies or any(
            item.get("tx_id") != request.tx_id for item in result[0].replies
        ):
            raise RuntimeError("Stale live update worker response")
        return result

    def run_rank_step(
        self,
        *,
        tx_id,
        step,
        deadline_s,
        old_files=None,
        files=None,
        plan=None,
        kernel_builds=(),
    ):
        outputs = self._request(
            deadline_s,
            tx_id=tx_id,
            step=step.value,
            old_files=dict(old_files or {}),
            files=dict(files or {}),
            plan_payload=msgspec.to_builtins(plan) if plan is not None else None,
            kernel_builds_payload=msgspec.to_builtins(list(kernel_builds)),
        )
        return decode_rank_step_replies(outputs)

    def collect_records(self, *, deadline_s=30.0):
        end = time.monotonic() + deadline_s
        records = [recorder.serving_snapshot()]
        ranks = self.run_rank_step(
            tx_id=uuid.uuid4().hex, step=RankStep.SNAPSHOT, deadline_s=deadline_s
        )
        for rank in ranks:
            if not rank.ok or rank.step != RankStep.SNAPSHOT or rank.record is None:
                raise RuntimeError(rank.error or "Missing live update rank snapshot")
            records.append(rank.record)
        detok = self._request(
            end - time.monotonic(), tx_id=uuid.uuid4().hex, step="detokenizer_snapshot"
        )
        records.extend(
            msgspec.convert(item["record"], StageRecord) for item in detok[0].replies
        )
        if self.daemons:
            # Only read weight-production records from daemon PIDs we started.
            # Their generation can outlive multiple scheduler replacements.
            folder = Path(os.environ["SGLANG_LIVE_UPDATE_RECORD_DIR"])
            records.extend(
                recorder.load_records(
                    [str(folder / f"record-{proc.pid}.json") for proc in self.daemons]
                )
            )
        return records

    async def _warm_workers(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        tm = self.tokenizer
        if tm.is_generation and not tm.server_args.skip_server_warmup:
            req = GenerateReqInput(
                input_ids=[10, 11, 12],
                sampling_params={"max_new_tokens": 2, "temperature": 0},
            )
            async for _ in tm.generate_request(req):
                pass
            if not (await tm.flush_cache()).success:
                raise RuntimeError("Failed to clear the new workers' warmup cache")

    def warm_restart(
        self,
        *,
        tree_digest,
        weight_digest,
        forward_digest,
        reload_weights,
        invalidate_graph_archive,
        active_kernels,
        deadline_s,
    ):
        end = time.monotonic() + deadline_s
        self._restart_deadline = end
        try:
            # Fresh ranks import all committed kernel sources from the engine copy.
            self.coordinator.warm_restart(
                tree_digest=tree_digest,
                weight_digest=weight_digest,
                forward_digest=forward_digest,
                reload_weights=reload_weights,
                invalidate_graph_archive=invalidate_graph_archive,
                deadline=end,
            )
            rem = end - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Warm restart exceeded deadline before warmup")
            self._on_loop(self._warm_workers(), rem)
            rem = end - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    "Warm restart exceeded deadline before worker check"
                )
            self.check_workers(rem)
            if time.monotonic() > end:
                raise TimeoutError("Warm restart exceeded deadline after worker check")
        finally:
            self._restart_deadline = None

    def check_workers(self, deadline_s):
        expected = self.expected_processes()
        records = self.collect_records(deadline_s=deadline_s)
        got = [(r.role, r.rank, r.pid, r.generation) for r in records]
        if len(got) != len(expected) or set(got) != set(expected):
            raise RuntimeError(f"Worker readiness mismatch: {got} != {expected}")
        for r in records:
            if not r.coverage_complete:
                logger.warning(
                    "Incomplete live update coverage for %s[%s]: %s",
                    r.role,
                    r.rank,
                    r.missing,
                )


def prepare_source_tree():
    """Overlap the one-time source scan with loading weights in the child processes."""
    from sglang.srt.live_update.plan import _TreeIndex

    def scan():
        tree = SourceTree(os.environ["SGLANG_LIVE_UPDATE_PKG_ROOT"])
        tree.digest()
        tree.weight_digest()
        tree.forward_digest()
        # Keep only per-file facts. Each candidate computes its own import graph.
        _TreeIndex(Path(tree.root), tree._file_index_cache)
        return tree

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-update-index")
    try:
        return executor.submit(scan)
    finally:
        executor.shutdown(wait=False)


def wire_http_server(
    *,
    tree,
    app,
    server_args,
    tokenizer,
    template,
    ports,
    group,
    watchdog,
    daemons,
    scheduler_target,
    detokenizer_target,
    publish_info,
    launch_callback,
):
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.tokenizer_manager import ServerStatus
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_model, get_observability
    from sglang.srt.utils.watchdog import SubprocessWatchdog

    recorder.bind_process(ProcessRole.HTTP)
    mode = get_model().weight_cache_mode
    handles = WarmRestartHandles(
        server_args=server_args,
        # Reuse the parent and its bound IPC sockets, event loop, signal
        # handlers and serving handlers. Only their worker peers are replaced.
        init_tokenizer_manager_fn=lambda *_: (tokenizer, template),
        run_scheduler_process_fn=scheduler_target,
        run_detokenizer_process_fn=detokenizer_target,
        scheduler_result=group,
        watchdog=watchdog,
        weight_tracker=WeightCacheGenerationTracker(
            tree.weight_digest() if daemons or mode == "client" else ""
        ),
    )

    def refresh_daemons(digest, generation):
        # WarmRestartCoordinator sets SGLANG_LIVE_UPDATE_GEN = handles.generation + 1
        # before invoking refresh, so spawned daemons record that generation.
        Engine._terminate_weight_cache_daemons(daemons)
        rem_timeout = None
        if supervisor._restart_deadline is not None:
            rem_timeout = max(0.0, supervisor._restart_deadline - time.monotonic())
        daemons[:] = Engine._launch_weight_cache_daemons(
            server_args, timeout_s=rem_timeout
        )
        supervisor.daemon_generation = handles.generation + 1

    def child(pid):
        current = handles.scheduler_result
        return next(
            p
            for p in (*current.scheduler_procs, *current.detokenizer_procs)
            if p.pid == pid
        )

    def stop_worker(pid, sig):
        worker = child(pid)
        if worker.is_alive():
            os.kill(pid, sig)

    def reap_worker(pid):
        worker = child(pid)
        wait_s = 10.0
        if supervisor._restart_deadline is not None:
            # Always keep a bounded 5s floor so TimeoutError cleanup after an
            # expired deadline still reaps SIGKILLed workers cleanly.
            wait_s = max(
                5.0, min(wait_s, supervisor._restart_deadline - time.monotonic())
            )
        worker.join(timeout=wait_s)
        if worker.is_alive():
            raise RuntimeError(
                f"Old worker pid={pid} remained alive after teardown; cannot reuse IPC endpoints"
            )

    def set_teardown_state(active: bool) -> None:
        if active:
            tokenizer._live_update_teardown_active = True
            return
        # All old workers have been SIGKILLed and reaped; drain any SIGQUIT
        # already queued on the HTTP asyncio loop and clear the guard ON the
        # loop itself so the guard can never drop before queued callbacks run.
        loop = getattr(tokenizer, "event_loop", None)
        if loop is not None and loop.is_running():
            async def _drain_and_clear() -> None:
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                tokenizer._live_update_teardown_active = False

            try:
                asyncio.run_coroutine_threadsafe(_drain_and_clear(), loop).result(
                    timeout=10.0
                )
            except Exception as exc:
                raise RuntimeError(
                    "Timed out draining HTTP loop after worker teardown"
                ) from exc
        else:
            tokenizer._live_update_teardown_active = False

    coordinator = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: ports,
        launch_schedulers_fn=Engine._launch_scheduler_processes,
        launch_detokenizers_fn=Engine._launch_detokenizer_subprocesses,
        watchdog_factory=SubprocessWatchdog,
        # This scheduler supplies max_req_input_len. The coordinator already
        # applies it to the surviving tokenizer before publishing the new info.
        set_global_state_fn=lambda _tm, _tpl, info: publish_info(info),
        server_up_status=ServerStatus.Up,
        refresh_weight_daemon_fn=refresh_daemons if mode == "daemon" else None,
        kill_fn=stop_worker,
        reap_fn=reap_worker,
        on_teardown_state_fn=set_teardown_state,
    )
    supervisor = HttpWorkerSupervisor(tokenizer, handles, daemons, coordinator)
    graph = get_exec().graph.cuda_graph_config
    can_rebuild = (
        graph is not None
        and graph.decode.backend in (Backend.FULL, Backend.DISABLED)
        and graph.prefill.backend in (Backend.BREAKABLE, Backend.DISABLED)
        and not bool(get_observability().forward_hooks)
    )
    from sglang.srt.live_update.cuda_jit_adapter import CudaJitKernelAdapter

    manager = LiveUpdateManager(
        source_tree=tree,
        supervisor=supervisor,
        kernels=(
            TritonKernelAdapter(),
            CudaJitKernelAdapter(
                artifact_root=Path(tree.root).parent / "cuda_jit_artifacts"
            ),
        ),
        allow_live_runtime=True,
        require_state_guard=True,
        backend_certified=can_rebuild,
    )
    tokenizer.live_update_admission = Admission(tokenizer)
    app.add_middleware(LiveUpdateMiddleware, admission=tokenizer.live_update_admission)

    def after_warmup():
        # Called on the warmup thread. Do not publish readiness until every
        # expected process has replied through the real control transport.
        try:
            recorder.finish_warmup()
            supervisor.check_workers(120.0)
        except Exception as exc:
            tokenizer.live_update_startup_error = str(exc)
            logger.exception("Live update initialization failed")
            raise
        tokenizer.live_update_manager = manager
        logger.info(
            "Live update ready; tree=%s, graph rebuild=%s", tree.digest(), can_rebuild
        )
        if launch_callback is not None:
            launch_callback()

    return after_warmup
