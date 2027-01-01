# SPDX-License-Identifier: Apache-2.0

import gc
from contextlib import closing, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.runtime.managers.gpu_worker import _FatalDeviceError
from sglang.multimodal_gen.runtime.managers.scheduler_components import (
    vla_overlap_scheduler as vla,
)
from sglang.multimodal_gen.runtime.pipelines.pi05 import finish_vla_action_output
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.vla.overlap import (
    batch_overlap,
    current_overlap,
    finalize_actions,
    second_stage,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-diffusion-unit", runner_config="1-gpu-large"
)


def test_failed_dispatch_restores_scope_and_retains_only_its_own_inputs():
    with batch_overlap(None, None) as outer:
        with pytest.raises(ValueError), batch_overlap(None, None) as inner:
            tensor = torch.ones(1)
            retained = ref(tensor)
            inner.retain(tensor)
            del tensor
            raise ValueError("invalid input")
        assert current_overlap() is outer
        assert retained() is not None
        del inner
        assert retained() is None
    assert current_overlap() is None


def _host_overlap(monkeypatch, events):
    @contextmanager
    def streams(device, first_stage_sms):
        yield None, None
        events.append("close")

    monkeypatch.setattr(vla, "overlap_streams", streams)
    scheduler = SimpleNamespace(_monolithic_event_loop=lambda: None)
    scheduler._batch_overlap = vla.VLAOverlapScheduler(
        scheduler, 0, can_overlap=lambda req: True, finish=finish_vla_action_output
    )
    return scheduler._batch_overlap


@pytest.mark.parametrize("enter_loop", [True, False], ids=["shutdown", "before_ready"])
def test_releases_streams_after_joining_replies(monkeypatch, enter_loop):
    events = []
    overlap = _host_overlap(monkeypatch, events)
    executor = overlap._executor
    executor.submit(events.append, "reply")
    if enter_loop:
        overlap.run_loop()
    else:
        del overlap
        gc.collect()
    assert events == ["reply", "close"]
    with pytest.raises(RuntimeError, match="shutdown"):
        executor.submit(int)


@pytest.fixture
def host_overlap(monkeypatch):
    with closing(_host_overlap(monkeypatch, [])) as overlap:
        yield overlap


@pytest.mark.parametrize(
    "error,expected",
    [
        (RuntimeError("dispatch failed"), RuntimeError),
        (RuntimeError("CUDA error: illegal memory access"), _FatalDeviceError),
        (_FatalDeviceError("Action replay failed"), _FatalDeviceError),
    ],
)
def test_loop_cleanup_on_error(host_overlap, error, expected):
    host_overlap.scheduler._monolithic_event_loop = Mock(side_effect=error)
    with pytest.raises(expected):
        host_overlap.run_loop()
    assert host_overlap.close.alive == (expected is _FatalDeviceError)


def test_async_device_error_propagates_before_next_batch(host_overlap):
    done = Mock()
    done.synchronize.side_effect = RuntimeError("CUDA error: illegal memory access")
    future = host_overlap._executor.submit(
        host_overlap._finalize, [], [], done, 0, None
    )
    host_overlap._inflight.append(future)
    assert isinstance(future.exception(timeout=10), _FatalDeviceError)
    with pytest.raises(_FatalDeviceError):
        host_overlap.next_batch()


def test_replies_materialize_after_copy_and_preserve_order(host_overlap):
    replies = []
    host_overlap.scheduler._return_item_result = lambda item, out: replies.append(
        (item[0], out)
    )
    start = SimpleNamespace(elapsed_time=lambda end: 7.0)
    items = [(i, SimpleNamespace(extra={"vla": {}})) for i in range(3)]
    items[0][1].extra["vla"]["timing_events"] = {"action_denoise_ms": (start, object())}
    host = torch.full((2, 1), -1.0)
    timings = {"postprocess_ms": 0.0}
    outputs = [
        OutputBatch(output=[{"actions": host[0], "timings": timings}]),
        OutputBatch(error="cancelled", cancelled=True),
        OutputBatch(output=[{"actions": host[1]}]),
    ]
    done = SimpleNamespace(synchronize=lambda: host.copy_(torch.tensor([[2.0], [3.0]])))
    host_overlap._finalize(items, outputs, done, 0, None)

    assert [i for i, _ in replies] == [0, 1, 2]
    first, cancelled, last = (out for _, out in replies)
    assert first.output[0]["actions"] == [2.0]
    assert first.output[0]["timings"]["action_denoise_ms"] == 7.0
    assert cancelled.cancelled and cancelled.error == "cancelled"
    assert last.output[0]["actions"] == [3.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
@pytest.mark.parametrize("failure", [None, "first", "second"])
def test_model_defined_handoff_drains_before_control(monkeypatch, failure):
    # Exercise stream ordering independent of Green Context hardware support.
    monkeypatch.setattr(
        vla,
        "VLAGreenContext",
        lambda first_stage_sms: SimpleNamespace(stream=torch.cuda.Stream()),
    )
    replies = []

    def dispatch(items):
        first = torch.cuda.current_stream()
        value = torch.full((1,), 3.0, device="cuda")
        if failure == "first":
            raise ValueError(failure)
        with second_stage(value):
            assert torch.cuda.current_stream() != first
            if failure == "second":
                raise ValueError(failure)
            host = finalize_actions(value.square())
        assert torch.cuda.current_stream() == first
        return OutputBatch(output=[host])

    def finish(req, output):
        output.output = [output.output[0].item()]

    scheduler = SimpleNamespace(
        _dispatch_items=dispatch,
        _return_item_result=lambda item, out: replies.append((item[0], out)),
    )
    req = Req(sampling_params=ActionSamplingParams(prompt="task"))
    with closing(
        vla.VLAOverlapScheduler(
            scheduler,
            torch.cuda.current_device(),
            can_overlap=lambda r: r is req,
            finish=finish,
        )
    ) as overlap:
        assert overlap.try_dispatch([(b"client", req)])
        assert current_overlap() is None
        assert not overlap.try_dispatch([(None, object())])
        assert len(replies) == 1
        assert not overlap.try_dispatch(
            [(None, Req(sampling_params=ActionSamplingParams()))]
        )
    ((client, result),) = replies
    assert client == b"client"
    assert result.error == failure
    if failure is None:
        assert result.output == [9.0]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
