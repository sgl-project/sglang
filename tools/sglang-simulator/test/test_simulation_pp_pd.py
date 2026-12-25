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
    estimator = Mock(alpha=0.0, bandwidth=1e9)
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
    with parallel.override(attn_tp_rank=0, pp_rank=0, pp_size=2):
        leader = sender(prefill, addr, 101)
        stalled = sender(prefill, addr, 102)
    with parallel.override(attn_tp_rank=0, pp_rank=0, pp_size=1):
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


def test_prefill_link_waits_for_last_stage_under_pp_local_result():
    sent = []
    link = pd._PrefillLink(
        lambda peer, room, status: sent.append((peer, room, status)),
        0.0,
        require_last_stage=True,
    )
    room = b"42"
    state = pd._Room(peers={b"P": b"p0", b"D": b"d0"}, finished={b"p0", b"d0"})
    link.rooms[room] = state

    # PP0 and Decode finished, but last PP stage has not signaled yet.
    link.complete_if_ready(room, state)
    assert sent == []
    assert room in link.rooms

    # Once last PP stage completes, both peers receive ok and room is cleared.
    state.last_finished = True
    link.complete_if_ready(room, state)
    assert set(sent) == {(b"p0", room, b"ok"), (b"d0", room, b"ok")}
    assert room not in link.rooms


def test_pp_local_result_sender_routes_waves_and_finish_from_last_stage(monkeypatch):
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.runtime_context import get_parallel

    sockets = []

    def socket(_):
        replies = deque()
        sock = SimpleNamespace(
            send_multipart=Mock(),
            poll=lambda _: bool(replies),
            recv_multipart=replies.popleft,
            replies=replies,
        )
        sockets.append(sock)
        return sock

    monkeypatch.setattr(pd, "_connect", socket)
    monkeypatch.setattr(pd, "_decode_endpoint", lambda: "decode")
    sender, _ = pd._wall_clock_endpoints(FakeKVSender, FakeKVReceiver)
    estimator = Mock(alpha=0.0, bandwidth=1e9)
    estimator.est_excursion.return_value = 0.0
    prefill = SimpleNamespace(
        connections={}, estimator=estimator, page_bytes=20 * 10**6, pp_local_result=True
    )
    addr = "127.0.0.1:8999"
    parallel = get_parallel()

    with parallel.override(attn_tp_rank=0, pp_rank=0, pp_size=2):
        leader = sender(prefill, addr, 202)
        leader.send([0], send_aux=False, indices_event=object())
        # Under PP_PD_LOCAL_RESULT, PP0 defers wave accounting to the last stage.
        assert all(
            call.args[0][0] != b"wave"
            for call in leader.connection.socket.send_multipart.call_args_list
        )

    with parallel.override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        last_stage = sender(prefill, addr, 202)
        last_stage.send([0], send_aux=True, indices_event=object())
        last_stage.notify_last_stage_done()
        # Idempotent second notification does not emit duplicate last_finish.
        last_stage.notify_last_stage_done()

    frames = [c.args[0] for c in last_stage._last_sock.send_multipart.call_args_list]
    assert frames[0][0] == b"last_wave" and frames[0][1] == b"202"
    assert pd._WAVE_TIMES.unpack(frames[0][2]) == pytest.approx((0.0, 0.020))
    assert frames[1] == [b"last_finish", b"202"]
    assert len(frames) == 2


def test_install_load_utils_stub_adds_cpu_mamba_stubs(monkeypatch):
    import sys
    from types import ModuleType

    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )

    fake_sgl_kernel = ModuleType("sgl_kernel")
    fake_load_utils = ModuleType("sgl_kernel.load_utils")
    fake_mamba = ModuleType("sgl_kernel.mamba")
    monkeypatch.setitem(sys.modules, "sgl_kernel", fake_sgl_kernel)
    monkeypatch.setitem(sys.modules, "sgl_kernel.load_utils", fake_load_utils)
    monkeypatch.setitem(sys.modules, "sgl_kernel.mamba", fake_mamba)

    install_load_utils_stub()
    for op in ("mamba_chunk_scan_combined_cpu", "selective_state_update_cpu"):
        assert hasattr(fake_mamba, op)
        with pytest.raises(RuntimeError, match="Unexpected CPU mamba activation"):
            getattr(fake_mamba, op)()
