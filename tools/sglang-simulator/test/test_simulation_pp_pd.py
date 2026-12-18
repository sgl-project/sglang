"""Focused unit tests for PP>1 BLOCKING disaggregation handoff and page bytes."""

from types import SimpleNamespace

from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.disaggregation import (
    _full_model_page_bytes,
    _wall_clock_endpoints,
)
from sglang_simulator.spec import ModelInfo


def test_pp_full_model_page_bytes(monkeypatch):
    kv_item_lens = [4096, 4096]

    # Single stage preserves exact local byte size.
    assert (
        _full_model_page_bytes(kv_item_lens=kv_item_lens, pp_rank=0, pp_size=1) == 8192
    )

    # Even 60-layer PP=2 scales stage 0 (30 layers) by 2x.
    monkeypatch.setattr(
        ConfigManager,
        "get_model_info",
        classmethod(
            lambda cls: ModelInfo(
                model_path="stub", num_hidden_layers=60, hidden_size=8192
            )
        ),
    )
    assert (
        _full_model_page_bytes(kv_item_lens=kv_item_lens, pp_rank=0, pp_size=2) == 16384
    )

    # Uneven 94-layer PP=4 (23, 23, 24, 24) scales stage 0 by 94/23.
    monkeypatch.setattr(
        ConfigManager,
        "get_model_info",
        classmethod(
            lambda cls: ModelInfo(
                model_path="stub", num_hidden_layers=94, hidden_size=8192
            )
        ),
    )
    assert _full_model_page_bytes(
        kv_item_lens=kv_item_lens, pp_rank=0, pp_size=4
    ) == round(8192 / (23 / 94))


def test_blocking_pd_handoff_gates_on_pp_rank_zero(monkeypatch):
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
    monkeypatch.setattr(
        ConfigManager,
        "get_model_info",
        classmethod(
            lambda cls: ModelInfo(
                model_path="stub", num_hidden_layers=60, hidden_size=8192
            )
        ),
    )

    sender_cls, create_receiver = _wall_clock_endpoints(
        _FakeSenderBase, _FakeReceiverBase
    )

    class _StubEstimator:
        alpha = 0.001
        bandwidth = 1e9

        def est_excursion(self, nbytes, room, wave_index):
            return 0.0

        def finish_request(self, room):
            pass

    mgr = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        kv_args=SimpleNamespace(kv_item_lens=[2048, 2048]),
    )

    # PP rank 0 opens the connection and scales page_bytes to full-model size.
    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=2):
        s0 = sender_cls(mgr, "127.0.0.1:8998", 101)
        assert s0.connection is not None
        assert s0.page_bytes == 8192
        r0 = create_receiver(mgr, "127.0.0.1:8998", 101)
        assert r0.connection is not None
    assert len(created_connections) == 1

    # PP rank 1 does not open a duplicate connection or overwrite PP rank 0's peer.
    mgr_rank1 = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        kv_args=SimpleNamespace(kv_item_lens=[2048, 2048]),
    )
    with get_parallel().override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        s1 = sender_cls(mgr_rank1, "127.0.0.1:8998", 101)
        assert s1.connection is None
        assert s1.handoff() == KVPoll.Success
        r1 = create_receiver(mgr_rank1, "127.0.0.1:8998", 101)
        assert r1.connection is None
        assert r1.handoff() == KVPoll.Success
    assert len(created_connections) == 1
