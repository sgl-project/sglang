"""Exercise the BLOCKING PP handoff with native endpoints and in-memory replies."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang_simulator.simulation.sglang import disaggregation as pd


def test_single_stage_page_bytes():
    assert pd._pp_page_bytes([4096, 4096], SimpleNamespace(pp_size=1)) == 8192


@pytest.mark.parametrize(
    "sizes, expected_ms",
    [((10, 10), 10), ((10, 30), 30), ((30, 10), 30), ((0, 30), 30)],
)
def test_pp_transfer_wave(sizes, expected_ms):
    def gather(local):
        assert local == sizes[0] * 10**6
        return [size * 10**6 for size in sizes]

    parallel = SimpleNamespace(
        pp_size=2, pp_group=SimpleNamespace(all_gather_object=gather)
    )
    local = [sizes[0] * 10**6] if sizes[0] else []
    page_bytes = pd._pp_page_bytes(local, parallel)
    assert page_bytes / 1e9 == pytest.approx(expected_ms / 1000)


def test_pp_handoff_and_timeout_are_isolated_by_room(monkeypatch):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.runtime_context import get_parallel

    def socket(_):
        replies = deque()
        return SimpleNamespace(
            send_multipart=Mock(),
            poll=lambda _: bool(replies),
            recv_multipart=replies.popleft,
            replies=replies,
        )

    monkeypatch.setattr(pd, "_connect", socket)
    monkeypatch.setattr(pd, "_decode_endpoint", lambda: "decode")
    sender, receiver = pd._wall_clock_endpoints(FakeKVSender, FakeKVReceiver)
    estimator = Mock(alpha=0.0, bandwidth=1e9, handoff=None)
    estimator.est_excursion.return_value = 0.0
    prefill = SimpleNamespace(
        connections={}, estimator=estimator, page_bytes=30 * 10**6
    )
    addr = "127.0.0.1:8998"
    parallel = get_parallel()

    # Two Prefill stages share one control peer with one Decode stage.
    with parallel.override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        follower = sender(prefill, addr, 101)
        assert follower.connection is None
        assert follower.poll() == KVPoll.WaitingForInput
        follower.send([0])
        assert follower.poll() == KVPoll.Success
    with parallel.override(attn_tp_rank=0, attn_dp_rank=0, pp_rank=0, pp_size=2):
        leader = sender(prefill, addr, 101)
        stalled = sender(prefill, addr, 102)
    with parallel.override(attn_tp_rank=0, attn_dp_rank=0, pp_rank=0, pp_size=1):
        decode = receiver(SimpleNamespace(connections={}), addr, 101)
        decode.init(0)
        decode.send_metadata([0])

    link = leader.connection
    assert stalled.connection is link
    assert leader.poll() == stalled.poll() == KVPoll.Bootstrapping
    assert decode.poll() == KVPoll.Transferring
    stalled.timeout_at = 0
    assert stalled.poll() == KVPoll.Failed
    stalled.clear()
    assert set(link.pending) == {b"101"}
    assert link.socket.send_multipart.call_args.args[0] == [b"abort", b"102"]

    link.socket.replies.append((b"101", b"ok"))
    decode.connection.socket.replies.append((b"101", b"ok"))
    assert leader.poll() == KVPoll.WaitingForInput
    assert decode.poll() == KVPoll.Transferring
    leader.send([0])
    op, room, payload = link.socket.send_multipart.call_args.args[0]
    assert (op, room) == (b"wave", b"101")
    assert pd._WAVE_TIMES.unpack(payload) == pytest.approx((0, 0.030))
    assert leader.poll() == KVPoll.Transferring
    for endpoint in (leader, decode):
        conn = endpoint.connection
        assert conn.socket.send_multipart.call_args.args[0][-2:] == [b"finish", b"101"]
        conn.socket.replies.append((b"101", b"ok"))
        assert endpoint.poll() == KVPoll.Success
        endpoint.clear()
        assert not conn.pending
    estimator.finish_request.assert_any_call("101")
    estimator.finish_request.assert_any_call("102")
