# SPDX-License-Identifier: Apache-2.0
"""Async TP publication, slot ownership and cross-projection ordering."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators import (
    tp_peer_partial,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.async_tp import (
    AsyncTp,
    AsyncTpPlan,
)


def _write(rows, out):
    out.copy_(rows)


@pytest.fixture
def tp2(monkeypatch):
    state = AsyncTp()
    comm = state.comm
    comm.group = object()
    comm.flag, comm.peer_flag = "local", "peer"
    comm.memops, comm.copy_stream = Mock(), Mock()
    layer = SimpleNamespace(
        tp_size=2,
        reduce_results=True,
        tp_group=SimpleNamespace(device_group=comm.group),
    )
    x = torch.arange(44, dtype=torch.bfloat16).view(11, 4)
    # Loop back pushes as if the peer computed the same partials.
    recv = x.new_zeros((2, x.numel()))
    comm.buffers[x.dtype] = recv, recv, torch.zeros_like(recv)
    monkeypatch.setattr(tp_peer_partial.TpPeerPartials, "ready", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=Mock()))
    monkeypatch.setattr(torch.cuda, "stream", MagicMock())
    return state, layer, x


@pytest.mark.parametrize("failure", ["slot", "writer"])
def test_async_tp_interrupted_submission_cannot_be_retried(tp2, failure):
    state, layer, x = tp2
    writer = Mock()
    if failure == "slot":
        state.comm.next_slot = Mock(side_effect=RuntimeError("interrupted"))
    else:
        writer.side_effect = RuntimeError("interrupted")
    plan = AsyncTpPlan(1)
    with pytest.raises(RuntimeError, match="interrupted"):
        state.submit(layer, x, x, plan=plan, write_rows=writer)
    assert state.pending is not None and state.comm.signal == 0
    with pytest.raises(RuntimeError, match="before another projection"):
        state.submit(layer, x, x, plan=plan, write_rows=writer)


def test_async_tp_rejects_invalid_publications_before_allocating_a_slot(tp2):
    state, layer, x = tp2
    for invalid in ((0,), (2, 1), (1, 1), (4,)):
        with pytest.raises(ValueError):
            state.submit(layer, x, x, plan=AsyncTpPlan(4, invalid), write_rows=_write)
    assert state.comm.calls == state.comm.signal == 0


def test_async_tp_keeps_slots_and_signals_separate_from_legacy_tp(tp2, monkeypatch):
    state, layer, x = tp2
    legacy = tp_peer_partial.TpPeerPartials()
    legacy.memops = Mock()
    legacy.buffers[x.dtype] = x.new_zeros(2, x.numel()), x.new_ones(2, x.numel()), None
    monkeypatch.setattr(tp_peer_partial, "TP_PEER_PARTIALS", legacy)
    layer.supports_partial_into = lambda _: True
    layer.partial_into = _write
    pending = state.submit(layer, x, x, plan=AsyncTpPlan(4, (1, 2)), write_rows=_write)
    # Cycle both legacy slots while the asynchronous projection is still live.
    for _ in range(2):
        tp_peer_partial.staged_partials(layer, -x, x)
    assert legacy.calls == 2 and state.comm.calls == 1
    bands = []
    pending.consume(lambda _, parts: bands.append(parts.reduce()))
    assert torch.equal(torch.cat(bands), x * 2)
    state.reset()
    assert not state.comm.buffers and state.comm.signal == 0 and legacy.calls == 2
    assert state.pending is None and state.compute_stream is None


@pytest.mark.parametrize("push", [False, True])
def test_async_tp_publishes_and_consumes_on_ordered_streams(tp2, push):
    state, layer, x = tp2
    comm, stream = state.comm, torch.cuda.current_stream()
    if not push:
        comm.copy_stream = None
        comm.buffers[x.dtype] = (
            x.new_zeros(2, x.numel()),
            x.new_ones(2, x.numel()),
            None,
        )
    plan = AsyncTpPlan(4, (1, 2))
    # Each copy must wait on the event recorded for its own chunk.
    stream.record_event.side_effect = range(4)
    pending = state.submit(layer, x, x, plan=plan, write_rows=_write)
    assert pending.can_chain is push
    sender = comm.copy_stream if push else stream
    if push:
        assert sender.wait_event.call_args_list == [call(i) for i in range(4)]
    assert comm.memops.mock_calls == [call.write(sender, "peer", i) for i in (1, 2, 3)]
    with pytest.raises(RuntimeError, match="before another projection"):
        state.submit(layer, x, x, plan=plan, write_rows=_write)
    other = Mock()
    torch.cuda.current_stream.return_value = other
    with pytest.raises(RuntimeError, match="producer"):
        pending.consume(Mock())
    torch.cuda.current_stream.return_value = stream
    seen = []

    def check_band(rows, parts):
        seen.append(rows)
        assert comm.memops.mock_calls[-1] == call.wait(stream, "local", len(seen))
        assert torch.equal(parts.reduce(), x[rows] * 2 if push else x[rows] + 1)

    pending.consume(check_band)
    assert seen == [slice(0, 3), slice(3, 6), slice(6, 11)]
    with pytest.raises(RuntimeError, match="already consumed"):
        pending.consume(check_band)

    torch.cuda.current_stream.return_value = other
    activation = x.to(torch.float8_e4m3fn)
    whole = state.submit(layer, activation, x, plan=AsyncTpPlan(4), write_rows=_write)
    other.wait_stream.assert_called_once_with(stream)
    comm.memops.wait.assert_called_with(other, "local", 4)
    values = activation.bfloat16()
    assert torch.equal(whole.reduce(), values * 2 if push else values + 1)
    assert state.pending is None


@pytest.fixture
def projection(tp2):
    state, layer, x = tp2
    plan = AsyncTpPlan(4, (1, 2, 3))
    return state, layer, x, state.submit(layer, x, x, plan=plan, write_rows=_write)


def test_async_tp_rejects_chaining_across_tp_groups(projection):
    _, layer, x, pending = projection
    other = copy(layer)
    other.tp_group = SimpleNamespace(device_group=object())
    with pytest.raises(ValueError, match="same TP group"):
        pending.consume_into(other, x, plan=AsyncTpPlan(4), write_rows=Mock())


@pytest.mark.parametrize("publish_after", [(1, 2), ()])
def test_async_tp_consume_into_order(projection, publish_after):
    state, layer, x, pending = projection
    signals = []
    comm = state.comm

    def project(rows, parts, dst):
        signals.append(comm.memops.write.call_args.args[-1])
        assert comm.memops.mock_calls[-1] == call.wait(
            state.compute_stream, "local", len(signals)
        )
        dst.copy_(parts.reduce() + x[rows])

    plan = AsyncTpPlan(4, publish_after)
    result = pending.consume_into(layer, x.unsqueeze(0), plan=plan, write_rows=project)
    if publish_after:
        assert signals == [4, 5, 6, 6]
        # Three publications of 3/3/5 rows cannot feed three chunks of 4/4/3.
        with pytest.raises(ValueError, match="boundaries"):
            result.consume_into(layer, x, plan=AsyncTpPlan(3), write_rows=project)
        bands = []
        result.consume(lambda rows, parts: bands.append(parts.reduce()))
        assert [len(b) for b in bands] == [3, 3, 5]
        actual = torch.cat(bands)
    else:
        assert signals == [4] * 4
        actual = result.reduce()
    assert torch.equal(actual, 2 * (2 * x + x))
    assert comm.calls == 2 and state.pending is None
    comm.memops.wait.assert_called_with(
        state.compute_stream, "local", 5 + len(publish_after)
    )


@pytest.mark.parametrize("chain", [False, True])
def test_async_tp_failed_consumer_cannot_replay_rows(projection, chain):
    state, layer, x, pending = projection
    plan = AsyncTpPlan(4, (1, 2))

    def project(rows, parts, dst=None):
        if rows.start:
            raise RuntimeError("interrupted")
        with pytest.raises(RuntimeError, match="before another projection"):
            state.submit(layer, x, x, plan=plan, write_rows=_write)
        if dst is not None:
            dst.copy_(parts.reduce())

    with pytest.raises(RuntimeError, match="interrupted"):
        if chain:
            pending.consume_into(layer, x, plan=plan, write_rows=project)
        else:
            pending.consume(project)
    assert state.comm.signal == (5 if chain else 4)
    with pytest.raises(RuntimeError, match="already consumed"):
        pending.consume(Mock())
    with pytest.raises(RuntimeError, match="before another projection"):
        state.submit(layer, x, x, plan=plan, write_rows=_write)
