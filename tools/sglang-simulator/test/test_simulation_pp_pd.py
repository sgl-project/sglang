"""BLOCKING PD uses one PP control peer and the slowest stage's KV bytes."""

from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.sglang.disaggregation import (
    _WAVE_TIMES,
    _pp_page_bytes,
    _wall_clock_endpoints,
)


def test_single_stage_page_bytes():
    assert _pp_page_bytes([4096, 4096], SimpleNamespace(pp_size=1)) == 8192


@pytest.mark.parametrize(
    "sizes, expected_ms", [((10, 10), 10), ((10, 30), 30), ((30, 10), 30)]
)
def test_blocking_pd_handoff_gates_on_pp_rank_zero(monkeypatch, sizes, expected_ms):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    created_connections: list[tuple[str, bool]] = []

    class _FakeConnection:
        def __init__(self, address: str, decode: bool = False):
            created_connections.append((address, decode))
            self.sent: list[tuple] = []

        def send(self, op, room, *payload):
            self.sent.append((op, room, *payload))
            return True

        def abort(self, room):
            pass

    class _FakeSenderBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent = False

        def send(self, kv_indices, *args, **kwargs):
            self.has_sent = True

        def abort(self):
            pass

    class _FakeReceiverBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent_metadata = True

        def abort(self):
            pass

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        _FakeConnection,
    )

    def gather(local):
        assert local == sizes[0] * 10**6
        return [size * 10**6 for size in sizes]

    parallel = SimpleNamespace(
        pp_size=2, pp_group=SimpleNamespace(all_gather_object=gather)
    )
    page_bytes = _pp_page_bytes([sizes[0] * 10**6], parallel)
    sender_cls, create_receiver = _wall_clock_endpoints(
        _FakeSenderBase, _FakeReceiverBase
    )

    class _StubEstimator:
        alpha = 0.0
        bandwidth = 1e9

        def est_excursion(self, nbytes, room, wave_index):
            return 0.0

        def finish_request(self, room):
            pass

    mgr = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        page_bytes=page_bytes,
    )

    # PP rank 0 opens the connection and sends timing for the heaviest stage.
    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=2):
        s0 = sender_cls(mgr, "127.0.0.1:8998", 101)
        assert s0.connection is not None
        s0.send([0])
        ((op, _, payload),) = s0.connection.sent
        assert op == b"wave"
        assert _WAVE_TIMES.unpack(payload) == pytest.approx((0, expected_ms / 1000))
        r0 = create_receiver(mgr, "127.0.0.1:8998", 101)
        assert r0.connection is not None
    assert len(created_connections) == 1

    # PP rank 1 does not open a duplicate connection or overwrite PP rank 0's peer.
    mgr_rank1 = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        page_bytes=page_bytes,
    )
    with get_parallel().override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        s1 = sender_cls(mgr_rank1, "127.0.0.1:8998", 101)
        assert s1.connection is None
        assert s1.handoff() == KVPoll.Success
        r1 = create_receiver(mgr_rank1, "127.0.0.1:8998", 101)
        assert r1.connection is None
        assert r1.handoff() == KVPoll.Success
    assert len(created_connections) == 1
