"""ASGI admission and the synchronous coordinator's bridge to the HTTP event loop."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec

from sglang.srt.environ import envs
from sglang.srt.live_update import recorder
from sglang.srt.live_update.kernels import TritonKernelAdapter
from sglang.srt.live_update.manager import (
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


def _strip_root_path(scope: dict) -> str:
    raw = scope.get("path", "")
    rp = (scope.get("root_path") or "").rstrip("/")
    if rp and (raw == rp or raw.startswith(rp + "/")):
        stripped = raw[len(rp) :]
        return stripped or "/"
    return raw


class Admission:
    """Only the ASGI loop touches these fields. Cancellation does not reopen a writer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.active = 0
        self.writer = None

    @property
    def closed(self):
        manager = self.tokenizer.live_update_manager
        return self.writer is not None or (
            manager is not None and getattr(manager, "is_unhealthy", True)
        )

    def _done(self, task):
        self.writer = None
        if not task.cancelled():
            task.exception()

    async def execute(self, phase, call):
        from sglang.srt.managers.io_struct import LiveUpdateReqOutput

        if phase not in (Phase.COMMIT, Phase.RESTART, Phase.ROLLBACK):
            return await call()
        # Warmup needs the tokenizer's generation gate. Never take the
        # writer while paused, since it would block /continue_generation.
        if (
            self.writer
            or self.active
            or self.tokenizer.rid_to_state
            or getattr(self.tokenizer, "is_pause", False)
        ):
            return LiveUpdateReqOutput(
                success=False, error_code="busy", message="Engine is busy"
            )
        self.writer = asyncio.create_task(call())
        self.writer.add_done_callback(self._done)
        return await asyncio.shield(self.writer)


class LiveUpdateMiddleware:
    def __init__(self, app, admission):
        self.app, self.admission = app, admission

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if (
            kind not in ("http", "websocket")
            or kind == "http"
            and _strip_root_path(scope) == "/live_update"
        ):
            return await self.app(scope, receive, send)
        if self.admission.closed:
            if kind == "websocket":
                return await send({"type": "websocket.close", "code": 1013})
            from starlette.responses import JSONResponse

            return await JSONResponse({"error": "Engine temporarily unavailable"}, 503)(
                scope, receive, send
            )
        self.admission.active += 1
        try:
            return await self.app(scope, receive, send)
        finally:
            self.admission.active -= 1


class HttpWorkerSupervisor:
    def __init__(self, tokenizer, handles, daemons):
        self.tm, self.handles, self.daemons = tokenizer, handles, daemons
        self.daemon_generation = 0
        self.disk_source = None
        self.scheduler_settings = {}
        self.deadline = None
        self.waiters = {}

    def expected_processes(self):
        group = self.handles.scheduler_result
        gen = self.handles.generation
        roster = [(ProcessRole.HTTP, 0, os.getpid(), 0)]
        for role, workers, generation in (
            (ProcessRole.RANK, group.scheduler_procs, gen),
            (ProcessRole.DETOKENIZER, group.detokenizer_procs, gen),
            (ProcessRole.WEIGHT_DAEMON, self.daemons, self.daemon_generation),
        ):
            for rank, worker in enumerate(workers):
                if not worker.is_alive():
                    raise RuntimeError(f"{role}[{rank}] exited")
                roster.append((role, rank, worker.pid, generation))
        return roster

    def receive(self, output):
        # Distinct request ids even across barriers of the same transaction.
        waiter = self.waiters.get(output.rid)
        if waiter and not waiter.done():
            waiter.set_result(output)

    async def _exchange(self, request):
        waiter = self.waiters[request.rid] = asyncio.get_running_loop().create_future()
        try:
            await self.tm._async_dispatch_to_scheduler(request)
            return await waiter
        finally:
            self.waiters.pop(request.rid, None)

    async def _watch_replacement(self, coro):
        # SIGQUIT is suppressed while the old group retires. The new group
        # must still be able to reply, including during its first generation.
        task = asyncio.create_task(coro)
        try:
            while not task.done():
                await asyncio.wait((task,), timeout=0.1)
                self.expected_processes()
            return await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _on_loop(self, coro, timeout):
        if getattr(self.tm, "_live_update_teardown_active", False):
            coro = self._watch_replacement(coro)
        future = asyncio.run_coroutine_threadsafe(coro, self.tm.event_loop)
        try:
            return future.result(timeout=max(0.0, timeout))
        except TimeoutError:
            future.cancel()
            raise TimeoutError("Live update RPC timed out") from None

    def _request(self, timeout, **kwargs):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        req = LiveUpdateWorkerReqInput(rid=uuid.uuid4().hex, **kwargs)
        output = self._on_loop(self._exchange(req), timeout)
        if not output.replies or any(
            row.get("tx_id") != req.tx_id for row in output.replies
        ):
            raise RuntimeError("Stale live update response")
        return output

    def run_rank_step(
        self, tx_id, step, deadline_s=120.0, plan=None, kernel_builds=(), **kwargs
    ):
        reply = self._request(
            deadline_s,
            tx_id=tx_id,
            step=step.value,
            plan_payload=msgspec.to_builtins(plan),
            kernel_builds_payload=msgspec.to_builtins(list(kernel_builds)),
            **kwargs,
        )
        return decode_rank_step_replies([reply])

    def collect_records(self, deadline_s=30.0):
        end = time.monotonic() + deadline_s
        ranks = self.run_rank_step(uuid.uuid4().hex, RankStep.SNAPSHOT, deadline_s)
        if any(not r.ok or r.step != RankStep.SNAPSHOT or not r.record for r in ranks):
            raise RuntimeError("Missing rank snapshot")
        return [
            *(r.record for r in ranks),
            *self.collect_observers(end - time.monotonic()),
        ]

    def collect_observers(self, deadline_s):
        reply = self._request(
            deadline_s, tx_id=uuid.uuid4().hex, step="detokenizer_snapshot"
        )
        records = [recorder.serving_snapshot()]
        records.extend(
            msgspec.convert(row["record"], type=StageRecord) for row in reply.replies
        )
        folder = Path(recorder.get_out_dir())
        records.extend(
            recorder.load_records(
                [folder / f"record-{d.pid}.json" for d in self.daemons]
            )
        )
        return records

    def check_workers(self, timeout):
        from sglang.srt.live_update.capabilities import build_capabilities

        records = self.collect_records(timeout)
        identities = [(r.role, r.rank, r.pid, r.generation) for r in records]
        if sorted(identities) != sorted(self.expected_processes()):
            raise RuntimeError(f"Invalid live process roster {identities}")
        for r in records:
            if not recorder.has_complete_coverage(r):
                raise RuntimeError(
                    f"Incomplete {r.role}[{r.rank}] evidence: {r.missing}, gap={r.coverage_gap}"
                )
        if not build_capabilities(records, expected_processes=identities).ready:
            raise RuntimeError("Worker generation or weight daemon identity mismatch")
        return records

    async def _warm(self):
        from sglang.srt.managers.io_struct import GenerateReqInput, SetInternalStateReq
        from sglang.srt.managers.load_snapshot import PushedToRanks

        # The single sender survived the restart. Pair it with this group's
        # zero-based intake counters before sending even the warmup request.
        if (sent := getattr(self.tm, "pushed_to_ranks", None)) is not None:
            self.tm.pushed_to_ranks = self.tm.all_pushed_to_ranks = PushedToRanks(
                sent.num_dp_ranks
            )

        # Reuse the scheduler's validators, including limits on the new pool.
        if self.scheduler_settings:
            settings = self.scheduler_settings.copy()
            accepted = await self.tm.set_internal_state(
                SetInternalStateReq(server_args=settings)
            )
            if not accepted or not all(accepted):
                raise RuntimeError("Replacement rejected scheduler settings")
            states = await self.tm.get_internal_state()
            if not states or any(
                not settings.items() <= state.items() for state in states
            ):
                raise RuntimeError("Replacement did not restore scheduler settings")

        if self.tm.is_generation and not self.tm.server_args.skip_server_warmup:
            req = GenerateReqInput(
                input_ids=[10, 11, 12],
                sampling_params={"max_new_tokens": 2, "temperature": 0},
            )
            try:
                async for _ in self.tm.generate_request(req):
                    pass
            finally:
                # A cancelled warmup's worker is torn down before it can reply.
                # Only retire this internal request, never another client's state.
                self.tm.rid_to_state.pop(req.rid, None)
            if not (await self.tm.flush_cache()).success:
                raise RuntimeError("Worker warmup flush failed")

    def warm_restart(self, *, deadline_s, **kwargs):
        from copy import deepcopy

        from sglang.srt.arg_groups.overrides import (
            declare_resolution,
            resolution_result,
        )

        self.deadline = time.monotonic() + deadline_s
        version = self.tm.config_value("weight_version")

        def ready():
            self.expected_processes()
            self._on_loop(self._warm(), self.deadline - time.monotonic())
            self.check_workers(self.deadline - time.monotonic())

        # The version label can change independently of the checkpoint.
        self.handles.weight_version = version
        self.handles.server_args = self.tm.server_args
        updates = {}
        if self.disk_source is not None:
            path, fmt = self.disk_source
            updates.update(
                model_path=path,
                load_format=fmt,
                served_model_name=self.tm.served_model_name,
            )
            self.handles.disk_source = (path, fmt, version)
        if updates or version != resolution_result(
            self.tm.server_args, "weight_version"
        ):
            args = deepcopy(self.tm.server_args)
            declare_resolution(
                args, "live_update.restart", weight_version=version, **updates
            )
            self.handles.server_args = args
        self.coordinator.warm_restart(
            deadline=self.deadline,
            ready=ready,
            check_alive=self.expected_processes,
            **kwargs,
        )

    def refresh_daemons(self, digest, generation):
        from sglang.srt.entrypoints.engine import Engine

        Engine._terminate_weight_cache_daemons(self.daemons)
        self.daemons[:] = Engine._launch_weight_cache_daemons(
            self.handles.server_args, timeout_s=self.deadline - time.monotonic()
        )
        self.daemon_generation = self.handles.generation

    def _child(self, pid):
        g = self.handles.scheduler_result
        return next(
            p for p in (*g.scheduler_procs, *g.detokenizer_procs) if p.pid == pid
        )

    def kill(self, pid, sig):
        if self._child(pid).is_alive():
            os.kill(pid, sig)

    def reap(self, pid):
        worker = self._child(pid)
        worker.join(timeout=max(0.0, min(10.0, self.deadline - time.monotonic())))
        if worker.is_alive():
            raise RuntimeError(f"Worker {pid} did not exit")


def prepare_source_tree():
    def scan():
        tree = SourceTree(envs.SGLANG_LIVE_UPDATE_PKG_ROOT.get())
        tree.digest()
        tree.weight_producer_digest()
        return tree

    executor = ThreadPoolExecutor(1)
    result = executor.submit(scan)
    executor.shutdown(wait=False)
    return result


def default_kernel_adapters(artifact_root=None):
    from sglang.srt.live_update.cuda_jit_adapter import CudaJitKernelAdapter

    return TritonKernelAdapter(), CudaJitKernelAdapter(artifact_root=artifact_root)


def _supervisor(
    tree,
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
):
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.managers.tokenizer_manager import ServerStatus
    from sglang.srt.runtime_context import get_model
    from sglang.srt.utils.foundry_adapter import get_foundry_adapter
    from sglang.srt.utils.watchdog import SubprocessWatchdog

    if get_foundry_adapter().enabled:
        raise ValueError("Live updates cannot use persistent CUDA graph archives")
    recorder.bind_process(ProcessRole.HTTP)
    daemon = get_model().weight_cache_mode == "daemon"
    tracker = WeightCacheGenerationTracker(
        tree.weight_producer_digest() if daemon else ""
    )
    handles = WarmRestartHandles(
        server_args,
        lambda *_: (tokenizer, template),
        scheduler_target,
        detokenizer_target,
        group,
        watchdog,
        weight_tracker=tracker,
    )
    host = HttpWorkerSupervisor(tokenizer, handles, daemons or [])
    host.coordinator = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: ports,
        launch_schedulers_fn=Engine._launch_scheduler_processes,
        launch_detokenizers_fn=Engine._launch_detokenizer_subprocesses,
        watchdog_factory=SubprocessWatchdog,
        server_up_status=ServerStatus.Up,
        set_global_state_fn=lambda tm, tpl, info: publish_info(info),
        refresh_weight_daemon_fn=host.refresh_daemons,
        kill_fn=host.kill,
        reap_fn=host.reap,
        on_teardown_state_fn=lambda active: setattr(
            tokenizer, "_live_update_teardown_active", active
        ),
    )
    return host


def wire_http_server(*, tree, app, tokenizer, launch_callback, **workers):
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_disagg, get_exec, get_observability

    host = _supervisor(tree, tokenizer=tokenizer, **workers)
    graph = get_exec().graph.cuda_graph_config
    certified = (
        graph is not None
        and graph.decode.backend in (Backend.FULL, Backend.DISABLED)
        and graph.prefill.backend in (Backend.BREAKABLE, Backend.DISABLED)
        and not get_observability().forward_hooks
        # Independent vision graphs do not participate in text graph retirement.
        and not (
            envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
            and tokenizer.model_config.is_multimodal
        )
    )
    disagg = get_disagg()
    manager = LiveUpdateManager(
        tree,
        host,
        default_kernel_adapters(Path(tree.root).parent / "artifacts"),
        backend_certified=certified,
        allow_live_runtime=True,
        text_only=(
            getattr(tokenizer.model_config, "is_multimodal", None) is False
            and getattr(tokenizer, "mm_processor", False) is None
            and disagg.encoder_only is False
            and disagg.language_model_only is False
            and disagg.language_only is False
            and disagg.disaggregation_mode == "null"
        ),
    )
    tokenizer.live_update_transport = host
    tokenizer.live_update_admission = Admission(tokenizer)
    app.add_middleware(LiveUpdateMiddleware, admission=tokenizer.live_update_admission)

    def after_warmup():
        try:
            recorder.finish_warmup()
            manager._records(host.check_workers(120.0))
        except Exception as exc:
            tokenizer.live_update_startup_error = str(exc)
            raise
        tokenizer.live_update_manager = manager
        if launch_callback:
            launch_callback()

    return after_warmup
