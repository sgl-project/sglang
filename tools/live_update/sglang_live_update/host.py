"""ASGI admission and the synchronous coordinator's bridge to the HTTP event loop."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgspec
from sglang_live_update import recorder
from sglang_live_update.kernels import TritonKernelAdapter
from sglang_live_update.manager import (
    LiveUpdateManager,
    Phase,
    RankStep,
    decode_rank_step_replies,
    format_live_update_reply,
)
from sglang_live_update.recorder import ProcessRole, StageRecord
from sglang_live_update.source_tree import SourceTree
from sglang_live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
)

from sglang.srt.environ import envs
from sglang.srt.live_update.manager import LiveUpdateReqOutput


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
        return self.writer is not None or (manager is not None and manager.is_unhealthy)

    def _done(self, task):
        self.writer = None
        if not task.cancelled():
            task.exception()

    async def execute(self, phase, call):
        if phase not in (Phase.COMMIT, Phase.RESTART, Phase.ROLLBACK):
            return await call()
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


async def execute_update(tokenizer, request):
    manager = tokenizer.live_update_manager
    if manager is None:
        return LiveUpdateReqOutput(
            success=request.phase == "status",
            status=tokenizer.get_live_update_status(),
            error_code="" if request.phase == "status" else "not_ready",
        )

    async def execute():
        reply = await asyncio.to_thread(
            manager.execute, **msgspec.structs.asdict(request)
        )
        return format_live_update_reply(reply)

    return await tokenizer.live_update_admission.execute(Phase(request.phase), execute)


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
    def __init__(self, tokenizer, handles, daemons, *, weights_read_only: bool = False):
        self.tm, self.handles, self.daemons = tokenizer, handles, daemons
        self.weights_read_only = bool(weights_read_only)
        self.daemon_generation = 0
        self.disk_source = None
        self.scheduler_settings = {}
        self.active_config = None
        self.deadline = None
        self.waiters = {}

    @property
    def external_weight_cache(self) -> bool:
        return self.handles.weight_cache_enabled and self.coordinator.refresh is None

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

    def _drain_failures(self, tx_id):
        folder = recorder.get_out_dir()
        markers = (
            sorted(Path(folder).glob(f"fail-{tx_id}-*.json"))
            if folder and tx_id
            else ()
        )
        errors = []
        corrupt = False
        seen_ranks = set()
        for fp in markers:
            try:
                info = msgspec.json.decode(fp.read_bytes())
            except Exception:  # noqa: BLE001
                info = {
                    "error": f"Asymmetric rank failure ({fp.name})",
                    "corrupt": True,
                }
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
            errors.append(info.get("error") or f"Rank failure ({fp.name})")
            corrupt |= bool(info.get("corrupt", False))
            if isinstance(info.get("rank"), int):
                seen_ranks.add(info["rank"])
        return errors, corrupt, seen_ranks

    def drain_failure_corruption(self, tx_id: str) -> bool:
        return self._drain_failures(tx_id)[1]

    def _check_rank_failure_markers(self, tx_id: str) -> None:
        errors, corrupt, seen_ranks = self._drain_failures(tx_id)
        if not errors:
            return
        expected_ranks = sum(
            1 for role, *_ in self.expected_processes() if role == ProcessRole.RANK
        )
        all_verified = (not corrupt) and (
            expected_ranks > 0 and len(seen_ranks) >= expected_ranks
        )
        exc = RuntimeError("; ".join(errors))
        exc.all_ranks_verified = all_verified
        # Fail closed when writable shared weights are used and any rank did not
        # report positive verification before the group is terminated.
        exc.corrupt = corrupt or (not all_verified and not self.weights_read_only)
        raise exc

    async def _watch_replacement(self, coro, tx_id: str = ""):
        task = asyncio.create_task(coro)
        try:
            while not task.done():
                await asyncio.wait((task,), timeout=0.1)
                self.expected_processes()
                if tx_id and not task.done():
                    self._check_rank_failure_markers(tx_id)
            return await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _on_loop(self, coro, timeout, tx_id: str = ""):
        # Watch worker liveness AND out-of-band rank failure markers so an
        # asymmetric TP CUDA OOM/exception retires the group in ~100 ms instead
        # of hanging in a stranded collective barrier for the full deadline.
        coro = self._watch_replacement(coro, tx_id=tx_id)
        future = asyncio.run_coroutine_threadsafe(coro, self.tm.event_loop)
        try:
            return future.result(timeout=max(0.0, timeout))
        except TimeoutError:
            future.cancel()
            raise TimeoutError("Live update RPC timed out") from None

    def _request(self, timeout, **kwargs):
        from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput

        req = LiveUpdateWorkerReqInput(rid=uuid.uuid4().hex, **kwargs)
        output = self._on_loop(self._exchange(req), timeout, tx_id=req.tx_id)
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

    def run_detokenizer_step(
        self,
        tx_id,
        step,
        deadline_s=30.0,
        old_files=None,
        files=None,
        stash_epoch="",
    ):
        reply = self._request(
            deadline_s,
            tx_id=tx_id,
            step=step,
            old_files=old_files or {},
            files=files or {},
            stash_epoch=stash_epoch,
        )
        for row in reply.replies:
            if not row.get("ok"):
                raise RuntimeError(row.get("error") or f"Detokenizer {step} failed")
        return reply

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

        async def http_snapshot():
            return recorder.serving_snapshot()

        records = [self._on_loop(http_snapshot(), deadline_s)]
        records.extend(
            msgspec.convert(row["record"], type=StageRecord) for row in reply.replies
        )
        if self.daemons:
            folder = Path(recorder.get_out_dir())
            records.extend(
                recorder.load_records(
                    [folder / f"record-{d.pid}.json" for d in self.daemons]
                )
            )
        return records

    def check_workers(self, timeout):
        from sglang_live_update.plan import Evidence

        records = self.collect_records(timeout)
        roster = tuple(self.expected_processes())
        evidence = Evidence(records, roster, False, False)
        if len(records) != len(roster) or not evidence.ranks or evidence.errors:
            raise RuntimeError(f"Invalid live worker evidence: {evidence.errors}")
        return records

    async def _warm(self, config=None):
        from sglang.srt.managers.io_struct import GenerateReqInput, SetInternalStateReq
        from sglang.srt.managers.load_snapshot import PushedToRanks

        if (sent := getattr(self.tm, "pushed_to_ranks", None)) is not None:
            self.tm.pushed_to_ranks = self.tm.all_pushed_to_ranks = PushedToRanks(
                sent.num_dp_ranks
            )

        settings = self.scheduler_settings.copy()
        if settings:
            accepted = await self.tm.set_internal_state(
                SetInternalStateReq(server_args=settings)
            )
            if not accepted or not all(accepted):
                raise RuntimeError("Replacement rejected scheduler settings")
        if config:
            settings.update(config.values)
        if settings:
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
                self.tm.rid_to_state.pop(req.rid, None)
            # The synchronous scheduler may retire the last request one step after its reply.
            if not (
                await self.tm.flush_cache(timeout_s=self.deadline - time.monotonic())
            ).success:
                raise RuntimeError("Worker warmup flush failed")

    def warm_restart(self, *, deadline_s, config=None, **kwargs):
        from copy import deepcopy

        from sglang.srt.arg_groups.overrides import (
            declare_resolution,
            resolution_result,
        )

        self.deadline = time.monotonic() + deadline_s
        version = self.tm.config_value("weight_version")

        def ready():
            self.expected_processes()
            self._on_loop(self._warm(effective), self.deadline - time.monotonic())
            self.check_workers(self.deadline - time.monotonic())

        self.handles.weight_version = version
        effective = config or self.active_config
        self.handles.server_args = effective.args if effective else self.tm.server_args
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
            self.handles.server_args, "weight_version"
        ):
            args = deepcopy(self.handles.server_args)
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

    def refresh_daemons(self):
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
        timeout = (
            10.0
            if self.deadline is None
            else max(0.0, min(10.0, self.deadline - time.monotonic()))
        )
        worker.join(timeout=timeout)
        if worker.is_alive():
            raise RuntimeError(f"Worker {pid} did not exit")


def prepare_source_tree():
    def scan():
        tree = SourceTree(envs.SGLANG_LIVE_UPDATE_PKG_ROOT.get())
        tree.digest()
        return tree

    executor = ThreadPoolExecutor(1)
    result = executor.submit(scan)
    executor.shutdown(wait=False)
    return result


def default_kernel_adapters(artifact_root=None):
    from sglang_live_update.cuda_jit_adapter import CudaJitKernelAdapter

    return TritonKernelAdapter(), CudaJitKernelAdapter(artifact_root=artifact_root)


def _supervisor(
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
    wc_mode = get_model().weight_cache_mode
    wc_transport = getattr(get_model(), "weight_cache_transport", "auto")
    use_wc = wc_mode in ("daemon", "client")
    weights_read_only = (not use_wc) or (wc_transport == "vmm_fd")
    handles = WarmRestartHandles(
        server_args,
        lambda *_: (tokenizer, template),
        scheduler_target,
        detokenizer_target,
        group,
        watchdog,
        weight_cache_enabled=use_wc,
    )
    host = HttpWorkerSupervisor(
        tokenizer, handles, daemons or [], weights_read_only=weights_read_only
    )
    host.coordinator = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda _: ports,
        launch_schedulers_fn=Engine._launch_scheduler_processes,
        launch_detokenizers_fn=Engine._launch_detokenizer_subprocesses,
        watchdog_factory=SubprocessWatchdog,
        server_up_status=ServerStatus.Up,
        set_global_state_fn=lambda tm, tpl, info: publish_info(info),
        refresh_weight_daemon_fn=host.refresh_daemons if wc_mode == "daemon" else None,
        kill_fn=host.kill,
        reap_fn=host.reap,
        on_teardown_state_fn=lambda active: setattr(
            tokenizer, "_live_update_teardown_active", active
        ),
        read_only_weights=weights_read_only,
    )
    return host


def wire_http_server(*, tree, app, tokenizer, launch_callback, **workers):
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_observability

    host = _supervisor(tokenizer=tokenizer, **workers)
    # Mark HTTP transition from BOOT to SERVE right before uvicorn/warmup starts
    # so warmup HTTP requests are recorded under Stage.SERVE rather than Stage.BOOT.
    recorder.enter_serving()
    graph = get_exec().graph.cuda_graph_config
    certified = (
        graph is not None
        and graph.decode.backend in (Backend.FULL, Backend.DISABLED)
        and graph.prefill.backend in (Backend.BREAKABLE, Backend.DISABLED)
        and not get_observability().forward_hooks
        and not (
            envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
            and tokenizer.model_config.is_multimodal
        )
    )
    manager = LiveUpdateManager(
        tree,
        host,
        default_kernel_adapters(Path(tree.root).parent / "artifacts"),
        backend_certified=certified,
        allow_live_runtime=True,
        text_only=(
            tokenizer.model_config.is_multimodal is False
            and getattr(tokenizer, "mm_processor", ...) is None
        ),
    )
    tokenizer.live_update_transport = host
    tokenizer.live_update_admission = Admission(tokenizer)
    app.add_middleware(LiveUpdateMiddleware, admission=tokenizer.live_update_admission)

    def after_warmup():
        try:
            recorder.finish_warmup()
            host.check_workers(120.0)
        except Exception as exc:
            tokenizer.live_update_startup_error = str(exc)
            raise
        tokenizer.live_update_manager = manager
        if launch_callback:
            launch_callback()

    return after_warmup
