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


def test_pp_local_result_backpressure_retries_in_order_and_aborts_on_timeout(
    monkeypatch,
):
    import zmq

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.runtime_context import get_parallel

    def make_flaky_socket(fail_calls):
        sent = []
        calls = [0]

        def send_multipart(frames, flags=0):
            calls[0] += 1
            if calls[0] in fail_calls:
                raise zmq.Again()
            sent.append(frames)

        replies = deque()
        return SimpleNamespace(
            send_multipart=send_multipart,
            sent=sent,
            poll=lambda _: bool(replies),
            recv_multipart=replies.popleft,
            replies=replies,
        )

    estimator = Mock(alpha=0.0, bandwidth=1e9)
    estimator.est_excursion.return_value = 0.0
    parallel = get_parallel()
    addr = "127.0.0.1:8997"

    # Case 1: first send (last_wave) hits zmq.Again; last_finish must wait behind it,
    # and once flushed, both arrive in strict FIFO order with no dropped work or duplicates.
    sock1 = make_flaky_socket({1})
    monkeypatch.setattr(pd, "_connect", lambda _: sock1)
    monkeypatch.setattr(pd, "_decode_endpoint", lambda: "decode")
    sender, _ = pd._wall_clock_endpoints(FakeKVSender, FakeKVReceiver)
    prefill = SimpleNamespace(
        connections={}, estimator=estimator, page_bytes=20 * 10**6, pp_local_result=True
    )
    with parallel.override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        last_stage = sender(prefill, addr, 301)
        last_stage.send([0], send_aux=True)
        assert sock1.sent == []
        # Enqueuing last_finish triggers a flush that delivers wave first, then finish.
        last_stage.notify_last_stage_done()
        assert [f[0] for f in sock1.sent] == [b"last_wave", b"last_finish"]
        assert pd._WAVE_TIMES.unpack(sock1.sent[0][2]) == pytest.approx((0.0, 0.020))
        assert last_stage.poll() == KVPoll.Success

    # Case 2: last_finish hits zmq.Again; poll stays Transferring and retries until sent.
    sock2 = make_flaky_socket({2})
    monkeypatch.setattr(pd, "_connect", lambda _: sock2)
    prefill2 = SimpleNamespace(
        connections={}, estimator=estimator, page_bytes=20 * 10**6, pp_local_result=True
    )
    with parallel.override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        last_stage2 = sender(prefill2, addr, 302)
        last_stage2.send([0], send_aux=True)
        last_stage2.notify_last_stage_done()
        assert [f[0] for f in sock2.sent] == [b"last_wave"]
        # Retry via poll delivers last_finish once and concludes cleanly.
        assert last_stage2.poll() == KVPoll.Success
        assert [f[0] for f in sock2.sent] == [b"last_wave", b"last_finish"]
        last_stage2.notify_last_stage_done()
        assert len(sock2.sent) == 2

    # Case 3: persistent backpressure past deadline fails closed and emits abort.
    sock3 = make_flaky_socket({1, 2})
    monkeypatch.setattr(pd, "_connect", lambda _: sock3)
    prefill3 = SimpleNamespace(
        connections={}, estimator=estimator, page_bytes=20 * 10**6, pp_local_result=True
    )
    with parallel.override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        last_stage3 = sender(prefill3, addr, 303)
        last_stage3.send([0], send_aux=True)
        assert sock3.sent == []
        last_stage3._last_deadline = 0.0
        assert last_stage3.poll() == KVPoll.Failed
        # The abort itself can hit backpressure. Never retry the expired wave.
        assert sock3.sent == []
        assert last_stage3.poll() == KVPoll.Failed
        assert sock3.sent == [[b"abort", b"303"]]


@pytest.mark.parametrize("expired", [False, True])
def test_last_finish_progresses_on_native_pp_transfer_pass(monkeypatch, expired):
    import zmq
    from sglang_simulator.simulation.sglang import scheduler
    from sglang_simulator.simulation.types import SimulationMode

    from sglang.srt.disaggregation import utils
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.runtime_context import get_parallel

    class Scheduler:
        _create_generation_req = init_req_max_new_tokens = None
        run_batch = process_batch_result = None
        pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)

        def process_disagg_prefill_transfer_queue(self):
            return utils.poll_and_all_reduce_transfer_release_pp(
                [req.disagg_kv_sender for req in self.disagg_prefill_transfer_queue],
                None,
                None,
                self.pp_group,
                1,
                2,
                None,
                None,
            )

    monkeypatch.setattr(scheduler.C_SchedulerHook, "SIM_MODE", SimulationMode.BLOCKING)
    monkeypatch.setattr(scheduler.request_stats_manager, "retain_history", False)
    sched = Scheduler()
    scheduler.C_SchedulerHook.hook(Scheduler)
    # PP0 has not seen last_finish yet. Nonzero stages do not poll the sender
    # while this decision is Transferring.
    monkeypatch.setattr(
        utils, "pp_sync_polls", lambda *args: ([KVPoll.Transferring], frozenset())
    )
    sent = []
    writable = False

    def send(frames, flags):
        if not writable:
            raise zmq.Again()
        sent.append(frames)

    monkeypatch.setattr(pd, "_connect", lambda _: SimpleNamespace(send_multipart=send))
    sender, _ = pd._wall_clock_endpoints(FakeKVSender, FakeKVReceiver)
    mgr = SimpleNamespace(estimator=None, page_bytes=0, pp_local_result=True)
    with get_parallel().override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        last = sender(mgr, "127.0.0.1:8997", 304)
        last.send([0])
        last.notify_last_stage_done()
        writable = True
        if expired:
            last._last_deadline = 0.0
        sched.disagg_prefill_transfer_queue = [
            SimpleNamespace(disagg_kv_sender=last, pending_bootstrap=False)
        ]
        for _ in range(2):
            polls, _ = sched.process_disagg_prefill_transfer_queue()
            assert polls == [KVPoll.Transferring]
        assert sent == [[b"abort" if expired else b"last_finish", b"304"]]


def test_install_load_utils_stub_adds_cpu_mamba_stubs(monkeypatch):
    import sys
    from types import ModuleType

    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )

    monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "1")
    fake_sgl_kernel = ModuleType("sgl_kernel")
    fake_load_utils = ModuleType("sgl_kernel.load_utils")
    fake_mamba = ModuleType("sgl_kernel.mamba")
    existing = lambda *args, **kwargs: "native"
    fake_mamba.mamba_chunk_scan_combined_cpu = existing
    monkeypatch.setitem(sys.modules, "sgl_kernel", fake_sgl_kernel)
    monkeypatch.setitem(sys.modules, "sgl_kernel.load_utils", fake_load_utils)
    monkeypatch.setitem(sys.modules, "sgl_kernel.mamba", fake_mamba)

    install_load_utils_stub()
    # Existing native op is preserved; missing op gets a fail-fast stub.
    assert fake_mamba.mamba_chunk_scan_combined_cpu is existing
    assert fake_mamba.mamba_chunk_scan_combined_cpu() == "native"
    assert hasattr(fake_mamba, "selective_state_update_cpu")
    with pytest.raises(RuntimeError, match="Unexpected CPU mamba activation"):
        fake_mamba.selective_state_update_cpu()


def test_install_load_utils_stub_skips_non_cpu_engine(monkeypatch):
    import sys
    from types import ModuleType

    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )

    monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "0")
    monkeypatch.setattr("sglang_simulator.compat.is_cpu_engine_enabled", lambda: False)
    fake_mamba = ModuleType("sgl_kernel.mamba")
    monkeypatch.setitem(sys.modules, "sgl_kernel.mamba", fake_mamba)

    install_load_utils_stub()
    assert not hasattr(fake_mamba, "mamba_chunk_scan_combined_cpu")
    assert not hasattr(fake_mamba, "selective_state_update_cpu")
