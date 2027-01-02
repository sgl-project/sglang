# SPDX-License-Identifier: Apache-2.0
"""Deferred-save metrics, DiffusionMetrics thread safety, and sleep drain."""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import zmq
from prometheus_client import CollectorRegistry

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.scheduler import (
    Scheduler,
    _DeferredOutput,
)
from sglang.multimodal_gen.runtime.observability.metrics import DiffusionMetrics
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req


def sample(registry, name, **labels):
    return registry.get_sample_value(
        "sglang:diffusion_" + name, {"role": "monolithic", "replica": "0", **labels}
    )


@pytest.fixture
def metrics():
    registry = CollectorRegistry()
    collector = DiffusionMetrics(role="monolithic", replica="0", registry=registry)
    return collector, registry


def _make_event_loop_scheduler(collector, *, executor: ThreadPoolExecutor):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=PipelineConfig(),
        stage_role=None,
        sleep_on_idle=False,
    )
    scheduler.worker = SimpleNamespace(
        release_cache_if_idle=Mock(),
        release_memory_occupation=Mock(return_value="released"),
        resume_memory_occupation=Mock(return_value="resumed"),
        is_sleeping=Mock(return_value=False),
    )
    scheduler._async_output_save = True
    scheduler._inflight_finalizes = deque()
    scheduler._finalize_executor = executor
    scheduler.metrics = collector
    scheduler.gpu_id = 0
    scheduler._disagg_role = RoleType.MONOLITHIC
    scheduler._disagg_metrics = None
    scheduler.receiver = None
    scheduler.context = Mock()
    scheduler.waiting_queue = deque()
    scheduler._running = True
    scheduler._consecutive_error_count = 0
    scheduler._max_consecutive_errors = 1
    scheduler._log_warmup_result = Mock()
    scheduler._log_batch_metrics_summary = Mock()
    scheduler._cleanup_disagg = Mock()
    scheduler._should_return_lightweight_warmup_result = Mock(return_value=False)
    scheduler.return_result = Mock()
    scheduler._req_based_warmup_failed = False
    scheduler.process_received_reqs_with_req_based_warmup = lambda reqs: reqs
    return scheduler


def test_deferred_output_records_success_metric_not_error(metrics):
    collector, registry = metrics
    finalize_delay_s = 0.05
    executor = ThreadPoolExecutor(max_workers=1)
    scheduler = _make_event_loop_scheduler(collector, executor=executor)

    req = Req(sampling_params=SamplingParams(prompt="deferred-ok"))
    dispatched_once = False

    def recv_reqs():
        nonlocal dispatched_once
        if not dispatched_once:
            dispatched_once = True
            return [(None, req)]
        return []

    def get_next_batch_to_run():
        if scheduler.waiting_queue:
            identity, queued_req, _ = scheduler.waiting_queue.popleft()
            return [(identity, queued_req)]
        return None

    def finalize():
        time.sleep(finalize_delay_s)

    def dispatch(items):
        assert sample(registry, "num_running_reqs") == 1
        assert sample(registry, "num_queue_reqs") == 0
        scheduler._running = False
        return [_DeferredOutput(output_batch=OutputBatch(), finalize=finalize)]

    scheduler.recv_reqs = recv_reqs
    scheduler.get_next_batch_to_run = get_next_batch_to_run
    scheduler._dispatch_items = dispatch

    scheduler.event_loop()

    success_count = sample(
        registry, "requests_total", status="success", is_warmup="false"
    )
    error_count = sample(registry, "requests_total", status="error", is_warmup="false")
    assert (success_count, error_count) == (1, None)
    assert sample(registry, "num_running_reqs") == 0
    assert sample(registry, "num_queue_reqs") == 0
    assert not collector._requests

    latency_sum = sample(
        registry,
        "request_latency_seconds_sum",
        status="success",
        is_warmup="false",
    )
    assert latency_sum is not None
    assert latency_sum >= finalize_delay_s * 0.8
    scheduler.return_result.assert_called_once()


def test_deferred_output_finalize_exception_records_error_metric(metrics):
    collector, registry = metrics
    executor = ThreadPoolExecutor(max_workers=1)
    scheduler = _make_event_loop_scheduler(collector, executor=executor)

    req = Req(sampling_params=SamplingParams(prompt="deferred-boom"))
    output_batch = OutputBatch(output="pinned-tensor", audio="pinned-audio")
    dispatched_once = False

    def recv_reqs():
        nonlocal dispatched_once
        if not dispatched_once:
            dispatched_once = True
            return [(None, req)]
        return []

    def get_next_batch_to_run():
        if scheduler.waiting_queue:
            identity, queued_req, _ = scheduler.waiting_queue.popleft()
            return [(identity, queued_req)]
        return None

    def boom():
        raise RuntimeError("save failed")

    def dispatch(items):
        scheduler._running = False
        return [_DeferredOutput(output_batch=output_batch, finalize=boom)]

    scheduler.recv_reqs = recv_reqs
    scheduler.get_next_batch_to_run = get_next_batch_to_run
    scheduler._dispatch_items = dispatch

    scheduler.event_loop()

    assert sample(registry, "requests_total", status="error", is_warmup="false") == 1
    assert (
        sample(registry, "requests_total", status="success", is_warmup="false") is None
    )
    assert output_batch.error is not None and "save failed" in output_batch.error
    assert output_batch.output is None
    assert output_batch.audio is None
    assert sample(registry, "num_running_reqs") == 0
    assert not collector._requests


def test_deferred_output_mixed_batch_and_submit_failure_cleanup(metrics):
    collector, registry = metrics
    executor = ThreadPoolExecutor(max_workers=1)
    scheduler = _make_event_loop_scheduler(collector, executor=executor)

    # Multi-item batch: item 0 is a grouped list[Req] deferred output,
    # item 1 is a normal OutputBatch whose return_result raises ZMQError,
    # item 2 is unreached so finally must clean it up with error=True.
    group_req = [Req(sampling_params=SamplingParams(prompt="group")) for _ in range(2)]
    normal_req = Req(sampling_params=SamplingParams(prompt="normal"))
    trailing_req = Req(sampling_params=SamplingParams(prompt="trailing"))
    batch = [group_req, normal_req, trailing_req]
    dispatched_once = False

    def recv_reqs():
        nonlocal dispatched_once
        if not dispatched_once:
            dispatched_once = True
            return [(None, r) for r in batch]
        return []

    def get_next_batch_to_run():
        if scheduler.waiting_queue:
            items = [(ident, r) for ident, r, _ in scheduler.waiting_queue]
            scheduler.waiting_queue.clear()
            return items
        return None

    def flaky_return(output_batch, identity=None, should_not_return=False):
        if output_batch.output == "fail-zmq":
            raise zmq.ZMQError(zmq.EAGAIN)

    scheduler.return_result = Mock(side_effect=flaky_return)

    def dispatch(items):
        scheduler._running = False
        return [
            _DeferredOutput(
                output_batch=OutputBatch(), finalize=lambda: time.sleep(0.03)
            ),
            OutputBatch(output="fail-zmq"),
            OutputBatch(),
        ]

    scheduler.recv_reqs = recv_reqs
    scheduler.get_next_batch_to_run = get_next_batch_to_run
    scheduler._dispatch_items = dispatch

    scheduler.event_loop()

    assert sample(registry, "requests_total", status="success", is_warmup="false") == 2
    assert sample(registry, "requests_total", status="error", is_warmup="false") == 1
    assert sample(registry, "num_running_reqs") == 0
    assert not collector._requests

    # If _submit_deferred_reply itself fails (e.g. shut-down executor),
    # finally must finish the metric with error=True instead of leaking _running.
    req_broken = Req(sampling_params=SamplingParams(prompt="broken-submit"))
    dispatched_broken = False

    def recv_broken():
        nonlocal dispatched_broken
        if not dispatched_broken:
            dispatched_broken = True
            return [(None, req_broken)]
        return []

    scheduler._running = True
    scheduler.recv_reqs = recv_broken
    scheduler._dispatch_items = lambda items: [
        _DeferredOutput(output_batch=OutputBatch(), finalize=lambda: None)
    ]

    with pytest.raises(RuntimeError):
        scheduler.event_loop()

    assert sample(registry, "requests_total", status="error", is_warmup="false") == 2
    assert sample(registry, "num_running_reqs") == 0
    assert not collector._requests


def test_metrics_thread_safety_concurrent_ops(metrics):
    collector, registry = metrics
    num_threads = 8
    ops_per_thread = 500
    total = num_threads * ops_per_thread
    barrier = threading.Barrier(num_threads)
    errors: list[BaseException] = []

    def worker(tid: int):
        try:
            barrier.wait()
            base = tid * ops_per_thread
            for i in range(ops_per_thread):
                key = base + i
                collector.enqueue(key, is_warmup=False)
                collector.dispatch(key)
                if i % 25 == 0:
                    collector.update_lora(
                        {
                            "loaded_adapters": [f"a{tid}"],
                            "active": {f"mod_{tid}_{i}": [{"nicknames": [f"a{tid}"]}]},
                        }
                    )
                collector.finish(key, error=(i % 10 == 0))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    expected_errors = num_threads * (ops_per_thread // 10)
    expected_success = total - expected_errors
    assert (
        sample(registry, "requests_total", status="success", is_warmup="false")
        == expected_success
    )
    assert (
        sample(registry, "requests_total", status="error", is_warmup="false")
        == expected_errors
    )
    assert sample(registry, "num_running_reqs") == 0
    assert sample(registry, "num_queue_reqs") == 0
    assert not collector._requests


def test_release_memory_occupation_drains_inflight_finalizes_and_preserves_executor(
    metrics,
):
    collector, registry = metrics
    executor = ThreadPoolExecutor(max_workers=1)
    scheduler = _make_event_loop_scheduler(collector, executor=executor)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pinned_tensor = torch.ones((512, 512), dtype=torch.float32, device=device)
    finalize_started = threading.Event()
    finalize_finished = threading.Event()
    events: list[str] = []

    req1 = Req(sampling_params=SamplingParams(prompt="before-sleep"))
    collector.enqueue(id(req1), is_warmup=False)
    collector.dispatch(id(req1))

    output_batch_1 = OutputBatch(output=pinned_tensor)

    def delayed_finalize():
        finalize_started.set()
        time.sleep(0.08)
        if device == "cuda":
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                host_copy = output_batch_1.output.to("cpu", non_blocking=False)
            stream.synchronize()
            output_batch_1.output = host_copy
        else:
            output_batch_1.output = output_batch_1.output.clone()
        events.append("finalize_done")
        finalize_finished.set()

    scheduler._submit_deferred_reply(
        item=(None, req1),
        deferred=_DeferredOutput(
            output_batch=output_batch_1, finalize=delayed_finalize
        ),
    )
    assert finalize_started.wait(timeout=5.0)

    def release():
        assert finalize_finished.is_set(), (
            "release_memory_occupation ran while deferred finalize was still in flight"
        )
        events.append("release")
        return "released"

    scheduler.worker.release_memory_occupation = release

    try:
        release_out = scheduler._handle_release_memory_occupation([])
        assert release_out.output == "released"
        assert events == ["finalize_done", "release"]
        assert not scheduler._inflight_finalizes
        assert isinstance(output_batch_1.output, torch.Tensor)
        assert output_batch_1.output.device.type == "cpu"

        # Resume and verify _finalize_executor is still usable for new requests.
        resume_out = scheduler._handle_resume_memory_occupation([])
        assert resume_out.output == "resumed"

        req2 = Req(sampling_params=SamplingParams(prompt="after-resume"))
        collector.enqueue(id(req2), is_warmup=False)
        collector.dispatch(id(req2))
        second_done = threading.Event()

        def second_finalize():
            events.append("second_finalize_done")
            second_done.set()

        scheduler._submit_deferred_reply(
            item=(None, req2),
            deferred=_DeferredOutput(
                output_batch=OutputBatch(), finalize=second_finalize
            ),
        )
        scheduler._wait_inflight_finalizes()
        assert second_done.is_set()
        assert events == ["finalize_done", "release", "second_finalize_done"]
        assert (
            sample(registry, "requests_total", status="success", is_warmup="false") == 2
        )
        assert sample(registry, "num_running_reqs") == 0
        assert not collector._requests
    finally:
        executor.shutdown(wait=True)
