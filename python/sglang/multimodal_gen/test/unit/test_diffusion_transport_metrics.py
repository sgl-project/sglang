# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for ZMQ transport request tracking (sglang:diffusion_num_transport_reqs)."""

from __future__ import annotations

import asyncio
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq
from prometheus_client import CollectorRegistry

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime import scheduler_client as scheduler_client_module
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints import http_server
from sglang.multimodal_gen.runtime.entrypoints.control_requests import ListLorasReq
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics
from sglang.multimodal_gen.runtime.observability.transport import (
    TransportReporter,
    TransportTracker,
    init_transport_reporter,
    start_transport_tracking,
    transport_endpoint,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.scheduler_client import AsyncSchedulerClient


@pytest.fixture
def short_ipc_dir():
    """Short directory under /tmp so ipc:// paths stay well under AF_UNIX's 104-byte limit."""
    path = tempfile.mkdtemp(prefix="sgl-tr-", dir="/tmp")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _req(prompt: str = "test") -> Req:
    return Req(sampling_params=SamplingParams(prompt=prompt))


def _sample(registry: CollectorRegistry, name: str, replica: str) -> float | None:
    return registry.get_sample_value(
        f"sglang:diffusion_{name}",
        {"role": "monolithic", "replica": replica},
    )


def _client_args(
    endpoints: list[str],
    *,
    timeout_s: int | None = None,
    enable_metrics: bool = True,
    port: int | None = 30000,
    disagg_role: RoleType = RoleType.MONOLITHIC,
) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler_endpoints=endpoints,
        scheduler_rpc_timeout=timeout_s,
        enable_metrics=enable_metrics,
        port=port,
        disagg_role=disagg_role,
        log_requests=False,
        log_requests_level=0,
        log_requests_format="text",
        log_requests_target=None,
    )


def _bind_local_router(context: zmq.Context) -> tuple[zmq.Socket, str]:
    sock = context.socket(zmq.ROUTER)
    sock.setsockopt(zmq.LINGER, 0)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    return sock, f"tcp://127.0.0.1:{port}"


def _connect_reporter(context: zmq.Context, endpoint: str) -> TransportReporter:
    reporter = TransportReporter(context, endpoint)
    # ZMQ_IMMEDIATE=1 drops messages until the async IPC handshake completes.
    assert reporter._socket.poll(1000, zmq.POLLOUT)
    return reporter


async def _cancel_client_tasks(client: AsyncSchedulerClient) -> None:
    pending = [t for t in list(client._pending_requests) if not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def _wait_until(predicate, *, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting for condition")
        await asyncio.sleep(0.01)


def test_transport_endpoint_explicit_gating() -> None:
    # Minimal mock without metrics/role/port attributes
    assert transport_endpoint(SimpleNamespace()) is None

    args = SimpleNamespace(
        enable_metrics=False,
        disagg_role=RoleType.MONOLITHIC,
        port=30000,
    )
    assert transport_endpoint(args) is None

    args.enable_metrics = True
    assert transport_endpoint(args).endswith("sglang-diffusion-transport-30000")

    args.port = None
    assert transport_endpoint(args) is None

    args.port = 30000
    args.disagg_role = RoleType.DENOISER
    assert transport_endpoint(args) is None

    args.disagg_role = RoleType.SERVER
    assert transport_endpoint(args) is None


def test_start_transport_tracking_skips_remote_only_and_bind_failure(
    short_ipc_dir,
) -> None:
    async def run_test() -> None:
        client = AsyncSchedulerClient()
        registry = CollectorRegistry()

        # Remote-only replicas: skip IPC socket and do not publish a gauge.
        remote_args = _client_args(["tcp://10.0.0.1:5555"])
        remote_path = os.path.join(short_ipc_dir, "remote-only")
        handle = start_transport_tracking(
            remote_args, client, registry=registry, endpoint=f"ipc://{remote_path}"
        )
        assert handle is None
        assert client._transport_tracker is None
        assert not os.path.exists(remote_path)
        assert _sample(registry, "num_transport_reqs", "tcp://10.0.0.1:5555") is None

        # Bind failure: must not publish a healthy-looking 0 gauge.
        local_args = _client_args(["tcp://127.0.0.1:5555"])
        bad_ep = f"ipc://{short_ipc_dir}/missing-dir/transport"
        handle = start_transport_tracking(
            local_args, client, registry=registry, endpoint=bad_ep
        )
        assert handle is None
        assert client._transport_tracker is None
        assert _sample(registry, "num_transport_reqs", "tcp://127.0.0.1:5555") is None

    asyncio.run(run_test())


def test_transport_tracker_idempotency_and_invariants() -> None:
    registry = CollectorRegistry()
    local_ep = "tcp://127.0.0.1:5555"
    remote_ep = "tcp://10.0.0.2:5555"
    tracker = TransportTracker(
        role="monolithic",
        endpoints=[local_ep, remote_ep],
        registry=registry,
    )

    assert _sample(registry, "num_transport_reqs", local_ep) == 0.0
    assert _sample(registry, "num_transport_reqs", remote_ep) is None

    # Remote endpoints and empty ids are ignored.
    assert tracker.add(b"r-remote", remote_ep) is False
    assert tracker.add(b"", local_ep) is False
    assert _sample(registry, "num_transport_reqs", remote_ep) is None

    # Duplicate add does not double-count.
    assert tracker.add(b"r1", local_ep) is True
    assert tracker.add(b"r1", local_ep) is False
    assert _sample(registry, "num_transport_reqs", local_ep) == 1.0

    # Discard is idempotent; duplicate, late, and unknown discards are no-ops.
    assert tracker.discard(b"unknown") is False
    assert tracker.discard(b"r1") is True
    assert tracker.discard(b"r1") is False
    assert _sample(registry, "num_transport_reqs", local_ep) == 0.0

    # Context manager cleans up on normal exit and exception.
    with tracker.track(local_ep, b"r2"):
        assert _sample(registry, "num_transport_reqs", local_ep) == 1.0
    assert _sample(registry, "num_transport_reqs", local_ep) == 0.0

    with pytest.raises(RuntimeError, match="boom"):
        with tracker.track(local_ep, b"r3"):
            assert _sample(registry, "num_transport_reqs", local_ep) == 1.0
            raise RuntimeError("boom")
    assert _sample(registry, "num_transport_reqs", local_ep) == 0.0

    # Reset clears pending entries and zeroes gauges.
    tracker.add(b"r4", local_ep)
    assert _sample(registry, "num_transport_reqs", local_ep) == 1.0
    tracker.reset()
    assert _sample(registry, "num_transport_reqs", local_ep) == 0.0
    assert tracker.discard(b"r4") is False


def test_real_handoff_transport_to_scheduler_queue_and_reply(short_ipc_dir) -> None:
    """Verify (transport, queue) moves (1, 0) -> (0, 1) -> (0, 0) under the same replica label."""

    async def run_test() -> None:
        registry = CollectorRegistry()
        sched_ctx = zmq.Context()
        router, replica_ep = _bind_local_router(sched_ctx)
        transport_ep = f"ipc://{short_ipc_dir}/handoff"

        args = _client_args([replica_ep])
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None
        reporter = None
        scheduler = None
        allow_recv = threading.Event()
        enqueued = threading.Event()
        allow_dispatch = threading.Event()
        loop_error: list[BaseException] = []
        thread = None

        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None

            scheduler = Scheduler.__new__(Scheduler)
            scheduler.server_args = SimpleNamespace(
                pipeline_config=PipelineConfig(),
                stage_role=None,
                comfyui_mode=False,
                sp_degree=1,
                enable_cfg_parallel=False,
                tp_size=1,
                pp_size=1,
                dp_size=1,
                sleep_on_idle=False,
                scheduler_endpoint=replica_ep,
                scheduler_endpoint_for=lambda _replica: replica_ep,
                warmup_mode="off",
                warmup_resolutions=None,
            )
            scheduler.dp_replica = 0
            scheduler.worker = SimpleNamespace(release_cache_if_idle=Mock())
            scheduler._async_output_save = False
            scheduler._inflight_finalizes = deque()
            scheduler._disagg_role = RoleType.MONOLITHIC
            scheduler._disagg_metrics = None
            scheduler.receiver = router
            scheduler.context = sched_ctx
            scheduler.waiting_queue = deque()
            scheduler._running = True
            scheduler._consecutive_error_count = 0
            scheduler._max_consecutive_errors = 1
            scheduler._req_based_warmup_failed = False
            scheduler._batching_max_size = 1
            scheduler._batching_delay_s = 0.0
            scheduler._log_warmup_result = Mock()
            scheduler._log_batch_metrics_summary = Mock()
            scheduler._cleanup_disagg = Mock()
            scheduler._should_return_lightweight_warmup_result = lambda _req: False
            scheduler.process_received_reqs_with_req_based_warmup = lambda reqs: reqs
            scheduler.metrics = DiffusionMetrics(
                role="monolithic", replica=replica_ep, registry=registry
            )
            reporter = _connect_reporter(sched_ctx, transport_ep)
            scheduler._transport_reporter = reporter

            real_recv_reqs = scheduler.recv_reqs

            def gated_recv_reqs():
                if not allow_recv.is_set():
                    allow_recv.wait(timeout=5.0)
                return real_recv_reqs()

            def gated_get_next_batch():
                if not scheduler.waiting_queue:
                    return None
                enqueued.set()
                if not allow_dispatch.is_set():
                    allow_dispatch.wait(timeout=5.0)
                identity, req, _ = scheduler.waiting_queue.popleft()
                return [(identity, req)]

            def fake_dispatch(items):
                scheduler._running = False
                return [OutputBatch(output="done") for _ in items]

            scheduler.recv_reqs = gated_recv_reqs
            scheduler.get_next_batch_to_run = gated_get_next_batch
            scheduler._dispatch_items = fake_dispatch

            def run_scheduler() -> None:
                try:
                    scheduler.event_loop()
                except BaseException as exc:  # pragma: no cover - surfaced below
                    loop_error.append(exc)

            thread = threading.Thread(target=run_scheduler, daemon=True)
            thread.start()

            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
            assert _sample(registry, "num_queue_reqs", replica_ep) == 0.0

            # Client sends while scheduler is blocked before recv_reqs().
            req_task = asyncio.create_task(client.forward([_req("video")]))
            await _wait_until(
                lambda: _sample(registry, "num_transport_reqs", replica_ep) == 1.0
            )
            assert _sample(registry, "num_queue_reqs", replica_ep) == 0.0

            # Let scheduler pull, enqueue into waiting_queue + DiffusionMetrics,
            # and push receipt ack, while holding dispatch and final reply.
            allow_recv.set()
            await _wait_until(
                lambda: (
                    enqueued.is_set()
                    and _sample(registry, "num_transport_reqs", replica_ep) == 0.0
                )
            )
            assert _sample(registry, "num_queue_reqs", replica_ep) == 1.0
            assert not req_task.done()

            # Release dispatch so the scheduler sends the final OutputBatch reply.
            allow_dispatch.set()
            result = await asyncio.wait_for(req_task, timeout=5.0)
            assert isinstance(result, OutputBatch)
            assert result.output == "done"
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
            assert _sample(registry, "num_queue_reqs", replica_ep) == 0.0
        finally:
            if scheduler is not None:
                scheduler._running = False
            allow_recv.set()
            allow_dispatch.set()
            if thread is not None:
                thread.join(timeout=5.0)
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()
            if reporter is not None:
                reporter.close()
            router.close(linger=0)
            sched_ctx.destroy(linger=0)

        assert not loop_error

    asyncio.run(run_test())


def test_control_requests_excluded_and_array_ipc_identity_preserved(
    short_ipc_dir, monkeypatch
) -> None:
    async def run_test() -> None:
        registry = CollectorRegistry()
        sched_ctx = zmq.Context()
        router, replica_ep = _bind_local_router(sched_ctx)
        transport_ep = f"ipc://{short_ipc_dir}/ctrl"

        args = _client_args([replica_ep])
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None

        events: list[str] = []
        expected_identities = iter(
            [
                b"sgldiffusion-request-ctrl001",
                b"sgldiffusion-request-gen002",
            ]
        )

        @contextmanager
        def fake_array_ipc_request(_endpoint: str):
            events.append("enter_array_ipc")
            try:
                yield next(expected_identities)
            finally:
                events.append("exit_array_ipc")

        def fake_materialize(output_batch):
            events.append("materialize_file_refs")

        monkeypatch.setattr(
            scheduler_client_module, "array_ipc_request", fake_array_ipc_request
        )
        monkeypatch.setattr(
            scheduler_client_module,
            "_materialize_output_batch_file_refs",
            fake_materialize,
        )

        tasks: list[asyncio.Task] = []
        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None

            # Control request should not increment diffusion_num_transport_reqs.
            ctrl_task = asyncio.create_task(client.forward(ListLorasReq()))
            tasks.append(ctrl_task)
            await _wait_until(lambda: bool(router.poll(0, zmq.POLLIN)))
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
            ident, empty, _payload = router.recv_multipart()
            assert ident == b"sgldiffusion-request-ctrl001"
            router.send_multipart([ident, empty, pickle.dumps(OutputBatch())])
            await asyncio.wait_for(ctrl_task, timeout=3.0)

            # Generation request preserves array_ipc_request identity and keeps
            # reply decoding/materialization inside array_ipc_request.
            events.clear()
            gen_task = asyncio.create_task(client.forward([_req("ipc-check")]))
            tasks.append(gen_task)
            await _wait_until(lambda: bool(router.poll(0, zmq.POLLIN)))
            assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0
            ident, empty, _payload = router.recv_multipart()
            assert ident == b"sgldiffusion-request-gen002"
            router.send_multipart(
                [ident, empty, pickle.dumps(OutputBatch(output="ok"))]
            )
            result = await asyncio.wait_for(gen_task, timeout=3.0)
            assert result.output == "ok"
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
            assert events == [
                "enter_array_ipc",
                "materialize_file_refs",
                "exit_array_ipc",
            ]
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
                    try:
                        await t
                    except BaseException:
                        pass
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()
            router.close(linger=0)
            sched_ctx.destroy(linger=0)

    asyncio.run(run_test())


def test_cancellation_late_ack_and_mark_failed(short_ipc_dir) -> None:
    async def run_test() -> None:
        registry = CollectorRegistry()
        sched_ctx = zmq.Context()
        router, replica_ep = _bind_local_router(sched_ctx)
        transport_ep = f"ipc://{short_ipc_dir}/cancel"

        args = _client_args([replica_ep])
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None
        reporter = None

        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None
            reporter = _connect_reporter(sched_ctx, transport_ep)

            # 1. Cancel pending task while unread in ZMQ; late ack is a no-op.
            task = asyncio.create_task(client.forward([_req("cancel-me")]))
            await _wait_until(lambda: bool(router.poll(0, zmq.POLLIN)))
            assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0

            # Scheduler later reads the orphaned message and reports receipt.
            ident, _empty, _payload = router.recv_multipart()
            reporter.report_received([ident])
            await asyncio.sleep(0.05)
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0

            # 2. mark_failed cancels pending requests and clears gauge.
            task2 = asyncio.create_task(client.forward([_req("worker-died")]))
            await _wait_until(lambda: bool(router.poll(0, zmq.POLLIN)))
            assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0

            client.mark_failed("worker died")
            with pytest.raises(RuntimeError, match="worker died"):
                await task2
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
        finally:
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()
            if reporter is not None:
                reporter.close()
            router.close(linger=0)
            sched_ctx.destroy(linger=0)

    asyncio.run(run_test())


def test_timeout_clears_transport_gauge(short_ipc_dir) -> None:
    async def run_test() -> None:
        registry = CollectorRegistry()
        sched_ctx = zmq.Context()
        router, replica_ep = _bind_local_router(sched_ctx)
        transport_ep = f"ipc://{short_ipc_dir}/timeout"

        args = _client_args([replica_ep])
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None

        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None

            with pytest.raises(TimeoutError):
                await client.forward([_req("slow")], timeout_ms=100)
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
        finally:
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()
            router.close(linger=0)
            sched_ctx.destroy(linger=0)

    asyncio.run(run_test())


@pytest.mark.parametrize("fail_on", ["send", "recv"])
def test_send_and_recv_failures_clear_transport_gauge(
    short_ipc_dir, fail_on: str
) -> None:
    async def run_test() -> None:
        registry = CollectorRegistry()
        replica_ep = "tcp://127.0.0.1:59991"
        transport_ep = f"ipc://{short_ipc_dir}/fail-{fail_on}"

        args = _client_args([replica_ep])
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None

        class _FailingSocket:
            def setsockopt(self, *_args, **_kwargs) -> None:
                pass

            def connect(self, _endpoint: str) -> None:
                pass

            async def send(self, _data: bytes) -> None:
                assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0
                if fail_on == "send":
                    raise zmq.ZMQError(zmq.EHOSTUNREACH, "send failed")

            async def recv(self) -> bytes:
                assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0
                raise zmq.ZMQError(zmq.ETERM, "recv failed")

            def close(self) -> None:
                pass

        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None
            client.context.term()
            client.context = SimpleNamespace(
                closed=False,
                socket=lambda _kind: _FailingSocket(),
                term=lambda: None,
            )
            with pytest.raises(zmq.ZMQError):
                await client.forward([_req(fail_on)])
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
        finally:
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()

    asyncio.run(run_test())


def test_lost_ack_without_deadline_clears_on_cancel_and_on_reply(
    short_ipc_dir,
) -> None:
    """With timeout_ms=None (default), a dropped ack stays stale until cancel or reply."""

    async def run_test() -> None:
        registry = CollectorRegistry()
        sched_ctx = zmq.Context()
        router, replica_ep = _bind_local_router(sched_ctx)
        transport_ep = f"ipc://{short_ipc_dir}/lost-ack"

        args = _client_args([replica_ep], timeout_s=None)
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None

        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None

            # Sub-case A: ack dropped, no deadline -> stays stale at 1 until cancel.
            task_a = asyncio.create_task(client.forward([_req("a")], timeout_ms=None))
            await _wait_until(lambda: bool(router.poll(0, zmq.POLLIN)))
            _ident_a, _empty_a, _payload_a = router.recv_multipart()
            # Deliberately do NOT send a receipt ack.
            await asyncio.sleep(0.05)
            assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0
            assert not task_a.done()

            task_a.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_a
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0

            # Sub-case B: ack dropped, no deadline -> stays stale at 1 until final reply.
            task_b = asyncio.create_task(client.forward([_req("b")], timeout_ms=None))
            await _wait_until(lambda: bool(router.poll(0, zmq.POLLIN)))
            ident_b, empty_b, _payload_b = router.recv_multipart()
            await asyncio.sleep(0.05)
            assert _sample(registry, "num_transport_reqs", replica_ep) == 1.0

            router.send_multipart(
                [ident_b, empty_b, pickle.dumps(OutputBatch(output="recovered"))]
            )
            res = await asyncio.wait_for(task_b, timeout=3.0)
            assert res.output == "recovered"
            assert _sample(registry, "num_transport_reqs", replica_ep) == 0.0
        finally:
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()
            router.close(linger=0)
            sched_ctx.destroy(linger=0)

    asyncio.run(run_test())


def test_multi_replica_independent_counts_and_lost_report(short_ipc_dir) -> None:
    async def run_test() -> None:
        registry = CollectorRegistry()
        sched_ctx = zmq.Context()
        router0, ep0 = _bind_local_router(sched_ctx)
        router1, ep1 = _bind_local_router(sched_ctx)
        transport_ep = f"ipc://{short_ipc_dir}/multi"

        args = _client_args([ep0, ep1])
        client = AsyncSchedulerClient()
        client.initialize(args)
        handle = None
        reporter0 = None

        try:
            handle = start_transport_tracking(
                args, client, registry=registry, endpoint=transport_ep
            )
            assert handle is not None
            reporter0 = _connect_reporter(sched_ctx, transport_ep)

            assert _sample(registry, "num_transport_reqs", ep0) == 0.0
            assert _sample(registry, "num_transport_reqs", ep1) == 0.0

            t0_a = asyncio.create_task(client.forward([_req("r0-a")], replica=0))
            t0_b = asyncio.create_task(client.forward([_req("r0-b")], replica=0))
            t1_a = asyncio.create_task(client.forward([_req("r1-a")], replica=1))

            await _wait_until(
                lambda: (
                    _sample(registry, "num_transport_reqs", ep0) == 2.0
                    and _sample(registry, "num_transport_reqs", ep1) == 1.0
                )
            )

            # Replica 0 receives both and sends receipt reports -> ep0 drops to 0, ep1 stays 1.
            r0_msgs = []
            for _ in range(2):
                await _wait_until(lambda: bool(router0.poll(0, zmq.POLLIN)))
                r0_msgs.append(router0.recv_multipart())
            reporter0.report_received([ident for ident, _, _ in r0_msgs])
            await _wait_until(
                lambda: _sample(registry, "num_transport_reqs", ep0) == 0.0
            )
            assert _sample(registry, "num_transport_reqs", ep1) == 1.0

            # Replica 1 receives its request, loses its receipt report, and replies -> self-heals to 0.
            await _wait_until(lambda: bool(router1.poll(0, zmq.POLLIN)))
            ident1, empty1, _ = router1.recv_multipart()
            assert _sample(registry, "num_transport_reqs", ep1) == 1.0
            router1.send_multipart([ident1, empty1, pickle.dumps(OutputBatch())])
            await asyncio.wait_for(t1_a, timeout=3.0)
            assert _sample(registry, "num_transport_reqs", ep1) == 0.0

            # Replica 0 replies -> both stay 0.
            for ident0, empty0, _ in r0_msgs:
                router0.send_multipart([ident0, empty0, pickle.dumps(OutputBatch())])
            await asyncio.wait_for(asyncio.gather(t0_a, t0_b), timeout=3.0)
            assert _sample(registry, "num_transport_reqs", ep0) == 0.0
            assert _sample(registry, "num_transport_reqs", ep1) == 0.0
        finally:
            if handle is not None:
                await handle.close()
            await _cancel_client_tasks(client)
            client.close()
            if reporter0 is not None:
                reporter0.close()
            router0.close(linger=0)
            router1.close(linger=0)
            sched_ctx.destroy(linger=0)

    asyncio.run(run_test())


def test_reporter_swallows_zmq_error_and_deduplicates_identities(
    short_ipc_dir,
) -> None:
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.setsockopt(zmq.LINGER, 0)
    ep = f"ipc://{short_ipc_dir}/reporter"
    pull.bind(ep)
    reporter = _connect_reporter(ctx, ep)
    try:
        # Warmup-cloned duplicate identities and empty frames are deduplicated.
        reporter.report_received([b"id-1", b"id-1", b"", b"id-2"])
        assert pull.poll(1000, zmq.POLLIN)
        assert pull.recv_multipart() == [b"id-1", b"id-2"]

        # Any ZMQError in report_received is swallowed so Scheduler.event_loop
        # never counts it as a scheduler failure or increments _consecutive_error_count.
        reporter._socket = Mock()
        reporter._socket.send_multipart.side_effect = zmq.ZMQError(
            zmq.EFSM, "unexpected zmq failure"
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = SimpleNamespace(
            pipeline_config=PipelineConfig(),
            stage_role=None,
        )
        scheduler.worker = SimpleNamespace(release_cache_if_idle=Mock())
        scheduler._async_output_save = False
        scheduler._inflight_finalizes = deque()
        scheduler.metrics = None
        scheduler._disagg_role = RoleType.MONOLITHIC
        scheduler._disagg_metrics = None
        scheduler.receiver = None
        scheduler.context = Mock()
        scheduler.waiting_queue = deque()
        scheduler._running = True
        scheduler._consecutive_error_count = 0
        scheduler._max_consecutive_errors = 1
        scheduler._req_based_warmup_failed = False
        scheduler._log_warmup_result = Mock()
        scheduler._log_batch_metrics_summary = Mock()
        scheduler._cleanup_disagg = Mock()
        scheduler._should_return_lightweight_warmup_result = lambda _req: False
        scheduler.return_result = Mock()
        scheduler.process_received_reqs_with_req_based_warmup = lambda reqs: reqs
        scheduler._transport_reporter = reporter
        req = _req("resilient")
        scheduler.recv_reqs = lambda: [(b"id-3", req)]
        scheduler.get_next_batch_to_run = lambda: [(b"id-3", req)]

        def stop_dispatch(items):
            scheduler._running = False
            return [OutputBatch() for _ in items]

        scheduler._dispatch_items = stop_dispatch
        scheduler.event_loop()
        assert scheduler._consecutive_error_count == 0
        assert reporter._warned is True
        scheduler.return_result.assert_called_once()

        # Verify init_transport_reporter respects disabled metrics.
        disabled_args = _client_args(["tcp://127.0.0.1:5555"], enable_metrics=False)
        assert init_transport_reporter(ctx, disabled_args) is None
    finally:
        pull.close(linger=0)
        ctx.destroy(linger=0)


def test_multiprocess_scrape_exports_matching_labels(tmp_path) -> None:
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    replica_ep = "tcp://127.0.0.1:5555"

    worker_script = """
import sys
from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics
m = DiffusionMetrics(role="monolithic", replica=sys.argv[1])
m.enqueue("req-0", is_warmup=False)
"""
    http_script = """
import sys
from sglang.multimodal_gen.runtime.observability.transport import TransportTracker
t = TransportTracker(role="monolithic", endpoints=[sys.argv[1]])
t.add(b"id-1", sys.argv[1])
t.add(b"id-2", sys.argv[1])
"""
    scrape_script = """
import asyncio
import sys
from types import SimpleNamespace
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, multiprocess
from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app

replica = sys.argv[1]
labels = {"role": "monolithic", "replica": replica}
r = CollectorRegistry()
multiprocess.MultiProcessCollector(r)
assert r.get_sample_value("sglang:diffusion_num_queue_reqs", labels) == 1.0
assert r.get_sample_value("sglang:diffusion_num_transport_reqs", labels) == 2.0

args = SimpleNamespace(
    enable_metrics=True,
    media_gateway_key_file=None,
    api_key=None,
    admin_api_key=None,
    pipeline_config=SimpleNamespace(
        supports_action_endpoint=lambda: False,
        supports_openpi_endpoint=lambda: False,
    ),
)
app = create_app(args)
app.state.server_warmup_done = asyncio.Event()
response = TestClient(app).get("/metrics")
assert response.status_code == 200
assert "sglang:diffusion_num_queue_reqs" in response.text
assert "sglang:diffusion_num_transport_reqs" in response.text
"""
    for script in (worker_script, http_script, scrape_script):
        subprocess.run(
            [sys.executable, "-c", script, replica_ep],
            env=env,
            check=True,
            timeout=90,
        )


def test_http_server_lifespan_starts_and_stops_transport_tracking(
    short_ipc_dir, monkeypatch
) -> None:
    transport_path = os.path.join(short_ipc_dir, "lifespan-transport")
    transport_ep = f"ipc://{transport_path}"
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.observability.transport.transport_endpoint",
        lambda _args: transport_ep,
    )

    with zmq.Context() as ctx, ctx.socket(zmq.REP) as probe:
        broker_port = probe.bind_to_random_port("tcp://127.0.0.1")
        probe.unbind(probe.last_endpoint)

    args = SimpleNamespace(
        enable_metrics=True,
        disagg_role=RoleType.MONOLITHIC,
        port=broker_port - 1,
        broker_port=broker_port,
        scheduler_endpoints=["tcp://127.0.0.1:5555"],
        media_gateway_key_file=None,
        api_key=None,
        admin_api_key=None,
        warmup_mode="off",
        progress_endpoint=None,
        cancel_endpoint=None,
        prompt_enhancer_config=None,
        log_requests=False,
        log_requests_level=0,
        log_requests_format="text",
        log_requests_target=None,
        pipeline_config=Mock(
            supports_action_endpoint=lambda: False,
            supports_openpi_endpoint=lambda: False,
        ),
    )

    async def run_test() -> None:
        client = AsyncSchedulerClient()
        monkeypatch.setattr(http_server, "async_scheduler_client", client)
        app = http_server.create_app(args)
        # Run two consecutive lifespans to verify clean cleanup and no duplicate
        # Prometheus collector registration on restart.
        for _ in range(2):
            async with http_server.lifespan(app):
                assert client._transport_tracker is not None
                assert os.path.exists(transport_path)
            assert client._transport_tracker is None
            assert not os.path.exists(transport_path)

    asyncio.run(run_test())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
