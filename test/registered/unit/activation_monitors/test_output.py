from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import numpy as np
import pytest
import torch

from sglang.srt.activation_monitors import output as monitor_output
from sglang.srt.activation_monitors.base import OutputSpec
from sglang.srt.activation_monitors.output import (
    DeviceMonitorOutput,
    MonitorOutputBuffer,
    MonitorOutputChunk,
    accumulate_monitor_output,
    format_monitor_output,
)
from sglang.srt.managers.auxiliary_output import CommittedTokens
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

DESCRIPTORS = (("probe", (OutputSpec(name="score", score_type="logit"),)),)


def request(requested=True):
    return SimpleNamespace(
        return_activation_monitors=requested, activation_monitor_output=None
    )


def chunk(start, values, valid=None, descriptors=DESCRIPTORS):
    return MonitorOutputChunk(
        start,
        np.asarray(values, dtype=np.float32).tobytes(),
        np.ones((len(values), len(descriptors)), dtype=np.bool_).tobytes()
        if valid is None
        else np.asarray(valid, dtype=np.bool_).tobytes(),
        descriptors,
    )


def consume(reqs, values, commits, valid=None):
    scores = torch.tensor(values)
    device = DeviceMonitorOutput(
        scores,
        torch.ones((len(reqs), 1), dtype=torch.bool)
        if valid is None
        else torch.tensor(valid),
        DESCRIPTORS,
    )
    host = device.copy_to_host(torch.clone)
    scores.fill_(99)
    host.consume(SimpleNamespace(reqs=reqs), commits)


def format_output(req, count, *, stream=False, start=0):
    meta = {"completion_tokens": count}
    end = format_monitor_output(
        meta,
        req.activation_monitor_output,
        requested=True,
        stream=stream,
        token_start=start,
    )
    return meta["activation_monitors"]["probe"], end


def test_delivery_uses_commits_and_skips_unrequested_and_chunked_rows():
    reqs = [request(), request(False), request()]
    consume(
        reqs,
        [[1.0], [2.0], [3.0]],
        [CommittedTokens(0, (10,)), CommittedTokens(0, (20,)), None],
    )
    assert format_output(reqs[0], 1)[0]["scores"] == [[1.0]]
    assert reqs[1].activation_monitor_output is None
    assert reqs[2].activation_monitor_output.token_end == 0
    result, end = format_output(reqs[2], 0)
    assert end == 0
    assert result == {
        "outputs": [{"name": "score", "score_type": "logit"}],
        "status": "ok",
        "scores": [],
    }


def test_batch_and_per_request_delivery_reuse_validated_layout(monkeypatch):
    validate = Mock(wraps=monitor_output._widths)
    monkeypatch.setattr(monitor_output, "_widths", validate)
    host = DeviceMonitorOutput(
        torch.tensor([[1.0], [2.0]]), torch.ones((2, 1), dtype=torch.bool), DESCRIPTORS
    ).copy_to_host(torch.clone)
    batched, individual = [request(), request()], [request(), request()]
    for start in (0, 1):
        commits = [CommittedTokens(start, (10,)), CommittedTokens(start, (20,))]
        host.consume(SimpleNamespace(reqs=batched), commits)
        for i in (1, 0):
            host.consume_request(i, individual[i], commits[i])
        # One validation for the host and each of the four request buffers.
        assert validate.call_count == 5
    for i, (batch_req, single_req) in enumerate(zip(batched, individual)):
        assert format_output(batch_req, 2) == format_output(single_req, 2)
        assert format_output(single_req, 2)[0]["scores"] == [[float(i + 1)]] * 2


def test_missing_invalid_and_nonfinite_scores_preserve_indices():
    req = request()
    consume([req], [[1.0]], [CommittedTokens(1, (10,))])
    consume([req], [[2.0]], [CommittedTokens(2, (20,))], [[False]])
    consume([req], [[float("nan")]], [CommittedTokens(3, (30,))])
    result, end = format_output(req, 4)
    assert end == 4
    assert result["scores"] == [None, [1.0], None, None]
    assert result["status"] == "partial"
    result, _ = format_output(req, 4, stream=True, start=2)
    assert result["scores"] == [None, None]
    assert result["status"] == "unavailable"
    assert result["reason"] == "missing_or_nonfinite_scores"
    assert result["token_start"] == 2
    assert "outputs" not in result


def test_unrequested_mixed_batch_metadata_is_not_exposed():
    meta = {"completion_tokens": 1}
    buffer = MonitorOutputBuffer()
    buffer.append(chunk(0, [[2.0]]))
    format_monitor_output(meta, buffer, requested=False, stream=False, token_start=0)
    assert meta == {"completion_tokens": 1}


def test_monitors_keep_independent_widths_and_availability():
    req = request()
    descriptors = DESCRIPTORS + (
        ("pair", (OutputSpec("first", "logit"), OutputSpec("second", "logit"))),
    )
    host = DeviceMonitorOutput(
        torch.tensor([[1.0, 2.0, float("inf")]]),
        torch.tensor([[True, True]]),
        descriptors,
    ).copy_to_host(torch.clone)
    host.consume(SimpleNamespace(reqs=[req]), [CommittedTokens(0, (10,))])
    meta = {"completion_tokens": 1}
    format_monitor_output(
        meta, req.activation_monitor_output, requested=True, stream=False, token_start=0
    )
    assert meta["activation_monitors"]["probe"]["scores"] == [[1.0]]
    assert meta["activation_monitors"]["pair"]["scores"] == [None]


def test_unrequested_beam_search_tail_rows_do_not_reindex_other_requests():
    for row_count in (3, 4):
        reqs = [request(False), request()]
        host = DeviceMonitorOutput(
            torch.arange(row_count).float().unsqueeze(1),
            torch.ones((row_count, 1), dtype=torch.bool),
            DESCRIPTORS,
        ).copy_to_host(torch.clone)
        host.consume(
            SimpleNamespace(reqs=reqs),
            [None, CommittedTokens(0, (10,))],
        )
        assert reqs[0].activation_monitor_output is None
        assert format_output(reqs[1], 1)[0]["scores"] == [[1.0]]


def test_typed_wire_chunks_preserve_coalesced_stream_and_missing_rows():
    """IPC deltas accumulate before consumer coalescing without leaking future rows."""
    req = request()
    consume([req], [[1.0]], [CommittedTokens(0, (10,))])
    consume([req], [[3.0]], [CommittedTokens(2, (12,))])
    consume([req], [[4.0]], [CommittedTokens(3, (13,))])
    full, _ = format_output(req, 4)
    source = req.activation_monitor_output
    accumulated = None
    for start, end in ((0, 1), (1, 3)):
        chunk = msgspec.msgpack.decode(
            msgspec.msgpack.encode(source.take(start, end)), type=MonitorOutputChunk
        )
        assert (chunk.descriptors is not None) == (start == 0)
        accumulated = accumulate_monitor_output(accumulated, chunk)
    meta = {"completion_tokens": 2}
    end = format_monitor_output(
        meta, accumulated, requested=True, stream=True, token_start=0
    )
    first = meta["activation_monitors"]["probe"]
    assert first["scores"] == [[1.0], None]
    assert first["token_start"] == 0
    assert first["status"] == "partial"
    assert "outputs" in first
    accumulated = accumulate_monitor_output(accumulated, source.take(3, 4))
    meta = {"completion_tokens": 4}
    end = format_monitor_output(
        meta, accumulated, requested=True, stream=True, token_start=end
    )
    second = meta["activation_monitors"]["probe"]
    assert second["scores"] == [[3.0], [4.0]]
    assert second["token_start"] == 2
    assert "outputs" not in second
    assert first["scores"] + second["scores"] == full["scores"]
    format_monitor_output(
        meta, accumulated, requested=True, stream=True, token_start=end
    )
    assert end == 4
    assert meta["activation_monitors"]["probe"]["scores"] == []


def test_invalid_commitments_leave_missing_scores_without_stopping_the_batch():
    """Malformed auxiliary rows must not interrupt unrelated token delivery."""
    reqs = [request(), request()]
    consume(
        reqs, [[1.0], [2.0]], [CommittedTokens(0, (10, 11)), CommittedTokens(0, (20,))]
    )
    assert format_output(reqs[0], 2)[0]["scores"] == [None, None]
    assert format_output(reqs[1], 1)[0]["scores"] == [[2.0]]
    consume([reqs[1]], [[99.0]], [CommittedTokens(0, (20,))])
    consume([reqs[1]], [[3.0]], [CommittedTokens(2, (22,))])
    assert format_output(reqs[1], 3)[0]["scores"] == [[2.0], None, [3.0]]


@pytest.mark.parametrize(
    "bad",
    [
        MonitorOutputChunk(1, b"bad", b"\1"),
        MonitorOutputChunk(1.5, b"", b""),
        MonitorOutputChunk(-1, b"", b""),
        MonitorOutputChunk(1, [1.0], b"\1"),
        MonitorOutputChunk(1, b"", b"", (("probe",),)),
        MonitorOutputChunk(1, np.array([2.0], dtype=np.float32).tobytes(), b"\2"),
        chunk(1, [[2.0]], descriptors=(("other", DESCRIPTORS[0][1]),)),
        chunk(1, [[2.0]], descriptors=(("probe", ()),)),
        MonitorOutputChunk(1, b"", b"", DESCRIPTORS * 2),
    ],
)
def test_invalid_chunks_do_not_poison_later_score_alignment(bad):
    req = request()
    req.activation_monitor_output = accumulate_monitor_output(None, chunk(0, [[1.0]]))
    accumulate_monitor_output(req.activation_monitor_output, bad)
    accumulate_monitor_output(req.activation_monitor_output, chunk(2, [[3.0]]))
    assert format_output(req, 3)[0]["scores"] == [[1.0], None, [3.0]]


def test_invalid_host_descriptors_leave_existing_scores_available():
    req = request()
    consume([req], [[1.0]], [CommittedTokens(0, (10,))])
    host = DeviceMonitorOutput(
        torch.tensor([[2.0]]), torch.tensor([[True]]), (("probe",),)
    ).copy_to_host(torch.clone)
    host.consume(SimpleNamespace(reqs=[req]), [CommittedTokens(1, (11,))])
    assert format_output(req, 2)[0]["scores"] == [[1.0], None]


def test_packed_chunks_own_scores_after_streaming_prefix_release():
    """Delivery must free prefixes without mutating chunks still awaiting IPC."""
    source = accumulate_monitor_output(None, chunk(0, [[1.0], [2.0], [3.0]]))
    first = source.take(0, 2)
    assert source.token_start == 2
    assert len(source.scores) == 4 and len(source.valid) == 1
    source.append(chunk(3, [[4.0]]))
    receiver = accumulate_monitor_output(
        None,
        msgspec.msgpack.decode(msgspec.msgpack.encode(first), type=MonitorOutputChunk),
    )
    receiver.append(source.take(2, 4))
    meta = {"completion_tokens": 3}
    format_monitor_output(meta, receiver, requested=True, stream=True, token_start=0)
    assert meta["activation_monitors"]["probe"]["scores"] == [[1.0], [2.0], [3.0]]
    assert receiver.token_start == 3 and len(receiver.scores) == 4
    meta = {"completion_tokens": 4}
    format_monitor_output(meta, receiver, requested=True, stream=True, token_start=3)
    assert meta["activation_monitors"]["probe"]["scores"] == [[4.0]]
    assert not receiver.scores and not receiver.valid
    assert first.scores == np.array([1.0, 2.0], dtype=np.float32).tobytes()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
