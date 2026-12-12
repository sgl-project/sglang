import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import conn
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(params=[(2, 1, 0), (1, 0, 1)], ids=["plain-dp", "dp-attention"])
def sender_manager(request, monkeypatch):
    mgr = conn.CommonKVManager.__new__(conn.CommonKVManager)
    mgr.system_dp_size, mgr.system_dp_rank, mgr.attn_dp_rank = request.param
    mgr.sender_trace_module = None
    mgr.deferred_bootstrap = None
    mgr.is_dummy_cp_rank = False
    mgr.update_status = Mock()
    mgr.record_failure = Mock()
    monkeypatch.setattr(
        conn,
        "get_parallel",
        lambda: SimpleNamespace(
            num_dp_ranks=2, load_balance_method="follow_bootstrap_room"
        ),
    )
    return mgr


def test_follow_bootstrap_room_checks_dispatched_rank(sender_manager):
    with conn.envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.override(False):
        conn.CommonKVSender(sender_manager, "127.0.0.1:8765", bootstrap_room=3)
        sender_manager.record_failure.assert_not_called()
        sender_manager.update_status.assert_called_once_with(3, KVPoll.Bootstrapping)

        conn.CommonKVSender(sender_manager, "127.0.0.1:8765", bootstrap_room=2)
        assert (
            "dispatched to dp_rank 1" in sender_manager.record_failure.call_args.args[1]
        )
        sender_manager.update_status.assert_called_with(2, KVPoll.Failed)


def test_bootstrap_registration_reports_dispatched_rank(sender_manager, monkeypatch):
    post = Mock(return_value=SimpleNamespace(status_code=200))
    monkeypatch.setattr(conn.requests, "post", post)
    with conn.envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.override(True):
        conn.CommonKVSender(sender_manager, "127.0.0.1:8765", bootstrap_room=3)
    sender_manager.record_failure.assert_not_called()
    post.assert_called_once_with(
        "http://127.0.0.1:8765/register_dp_rank",
        json={"bootstrap_room": 3, "dp_rank": 1},
        timeout=5,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
