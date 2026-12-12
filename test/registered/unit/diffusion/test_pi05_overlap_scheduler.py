# SPDX-License-Identifier: Apache-2.0

import gc
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
from sglang.multimodal_gen.runtime.managers.gpu_worker import _FatalDeviceError
from sglang.multimodal_gen.runtime.managers.pi05_overlap_scheduler import (
    Pi05OverlapScheduler,
)
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-diffusion-unit", runner_config="1-gpu-large"
)


def test_overlap_is_opt_in_for_the_pi05_pipeline_only():
    from sglang.multimodal_gen.runtime.pipelines.pi05 import Pi05Pipeline
    from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
        ComposedPipelineBase,
    )

    pipeline = Pi05Pipeline.__new__(Pi05Pipeline)
    config = Pi05PipelineConfig(enable_segmented_actions=True)
    scheduler = SimpleNamespace(server_args=SimpleNamespace(pipeline_config=config))
    assert pipeline.build_batch_overlap(scheduler, 0, 1) is None
    config.enable_context_action_overlap = True
    assert ComposedPipelineBase.build_batch_overlap(pipeline, scheduler, 0, 1) is None


@pytest.mark.parametrize("enter_loop", [True, False], ids=["shutdown", "before_ready"])
def test_releases_streams_after_joining_replies(monkeypatch, enter_loop):
    from sglang.multimodal_gen.runtime.managers import pi05_overlap_scheduler

    events = []

    @contextmanager
    def streams(device):
        events.append("open")
        try:
            yield object(), object()
        finally:
            events.append("close")

    monkeypatch.setattr(pi05_overlap_scheduler, "pi05_overlap_streams", streams)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._async_output_save = False
    scheduler._finalize_executor = Mock()
    scheduler._finalize_executor.shutdown.side_effect = lambda *, wait: events.append(
        ("join", wait)
    )
    scheduler._batch_overlap = Pi05OverlapScheduler(scheduler, 0)
    if enter_loop:
        scheduler._monolithic_event_loop = lambda: None
        scheduler._batch_overlap.run_loop()
    assert events == (["open", ("join", True), "close"] if enter_loop else ["open"])
    del scheduler
    gc.collect()
    assert events == ["open", ("join", True), "close"]


@pytest.mark.parametrize(
    "error,expected",
    [
        (RuntimeError("dispatch failed"), RuntimeError),
        (RuntimeError("CUDA error: illegal memory access"), _FatalDeviceError),
        (_FatalDeviceError("Action replay failed"), _FatalDeviceError),
    ],
)
def test_loop_cleanup_on_error(error, expected):
    overlap = Pi05OverlapScheduler.__new__(Pi05OverlapScheduler)
    overlap.scheduler = SimpleNamespace(_monolithic_event_loop=Mock(side_effect=error))
    overlap.close = Mock()
    with pytest.raises(expected):
        overlap.run_loop()
    assert overlap.close.call_count == (0 if expected is _FatalDeviceError else 1)


def test_segment_replies_release_state_after_materializing_completed_copies():
    replies = []
    segment_fields = {
        "pi05_flow",
        "pi05_segment_length",
        "actions",
        "prefix_context",
        "prefix_context_group",
        "observation_group",
        "observation_batch",
    }
    overlap = Pi05OverlapScheduler.__new__(Pi05OverlapScheduler)
    overlap.scheduler = Scheduler.__new__(Scheduler)
    overlap.scheduler.server_args = SimpleNamespace(
        pipeline_config=Pi05PipelineConfig(
            enable_context_action_overlap=True, enable_segmented_actions=True
        )
    )

    def reply(item, output):
        assert segment_fields.isdisjoint(item[1].extra["vla"])
        replies.append((item[0], output))

    overlap.scheduler._return_item_result = reply
    items = [
        (
            client,
            SimpleNamespace(extra={"vla": dict.fromkeys(segment_fields, object())}),
        )
        for client in (b"first", b"cancelled", b"last")
    ]
    host = torch.full((2, 1), -1.0)
    outputs = [
        OutputBatch(
            output=[
                {
                    "actions": host[0],
                    "timings": {"action_denoise_ms": 3.0, "postprocess_ms": 0.0},
                }
            ]
        ),
        OutputBatch(error="cancelled", cancelled=True),
        OutputBatch(output=[{"actions": host[1]}]),
    ]
    # Materialization adds the final segment to the previous segments' timing.
    items[0][1].extra["vla"]["timing_events"] = {
        "action_denoise_ms": (Mock(elapsed_time=Mock(return_value=7.0)), object())
    }

    # The pinned storage acquires valid values only after the D2H copy completes.
    def complete_copy():
        assert all(segment_fields.issubset(req.extra["vla"]) for _, req in items)
        host[:, 0] = torch.tensor([2.0, 3.0])

    overlap._return_actions(
        items, outputs, SimpleNamespace(synchronize=complete_copy), time.monotonic()
    )
    assert [client for client, _ in replies] == [b"first", b"cancelled", b"last"]
    first, cancelled, last = [batch for _, batch in replies]
    assert first.output[0]["actions"] == [2.0]
    assert first.output[0]["timings"]["action_denoise_ms"] == 10.0
    assert cancelled.cancelled and cancelled.error == "cancelled"
    assert last.output[0]["actions"] == [3.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_overlap_dispatches_whole_request_and_drains_before_control():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=Pi05PipelineConfig(enable_context_action_overlap=True)
    )
    scheduler._inflight_finalizes = deque()
    scheduler._run_pi05_segment = Mock(side_effect=AssertionError("unexpected segment"))
    output = OutputBatch(output=[{"actions": torch.tensor([2.0])}])
    scheduler._dispatch_items = Mock(return_value=output)
    scheduler._return_item_result = Mock()
    req = Req(sampling_params=Pi05SamplingParams(prompt="task"))
    req.extra["vla"] = {}
    items = [(b"client", req)]
    overlap = Pi05OverlapScheduler.__new__(Pi05OverlapScheduler)
    overlap.scheduler = scheduler
    overlap.context_stream, overlap.action_stream = (
        torch.cuda.Stream(),
        torch.cuda.Stream(),
    )
    with ThreadPoolExecutor(1) as scheduler._finalize_executor:
        assert overlap.try_dispatch(items)
        assert not overlap.try_dispatch([(None, object())])
        assert not scheduler._inflight_finalizes
        scheduler._return_item_result.assert_called_once_with(items[0], output)
    scheduler._dispatch_items.assert_called_once_with(items)
    scheduler._run_pi05_segment.assert_not_called()
    assert "pi05_segment_length" not in req.extra["vla"]
    assert output.output[0]["actions"] == [2.0]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
