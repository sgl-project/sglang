"""Regression coverage for neutral core seams and non-destructive rejection."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.role_switch.local import (
    component_hooks,
    prefill_hooks,
    scheduler_hooks,
)
from sglang.srt.disaggregation.role_switch.local.io import LocalRoleControlReq
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_handoff_predicate_never_changes_role_even_on_exception():
    scheduler = SimpleNamespace(disaggregation_mode=DisaggregationMode.PREFILL)
    req = SimpleNamespace(bootstrap_host=None)
    original = MagicMock(side_effect=RuntimeError("sentinel"))
    assert scheduler_hooks.max_tokens(original, scheduler, req) is False
    original.assert_not_called()
    req.bootstrap_host = FAKE_BOOTSTRAP_HOST
    with pytest.raises(RuntimeError, match="sentinel"):
        scheduler_hooks.max_tokens(original, scheduler, req)
    assert scheduler.disaggregation_mode == DisaggregationMode.PREFILL


def test_latest_send_and_answer_contract_preserves_fake_path():
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from sglang.srt.disaggregation.utils import TransferBackend

    scheduler = SimpleNamespace()
    local = SimpleNamespace(bootstrap_host=None)
    fake = SimpleNamespace(bootstrap_host=FAKE_BOOTSTRAP_HOST)
    send = MagicMock(return_value="sent")
    assert prefill_hooks.send(send, scheduler, local, end_idx=8192) is None
    send.assert_not_called()
    assert prefill_hooks.send(send, scheduler, fake, end_idx=8192) == "sent"
    send.assert_called_once_with(scheduler, fake, end_idx=8192)
    answer = MagicMock(return_value=True)
    facts = dict(
        disaggregation_mode=DisaggregationMode.PREFILL,
        transfer_backend=TransferBackend.FAKE,
    )
    assert prefill_hooks.answered(answer, local, **facts) is False
    answer.assert_not_called()
    assert prefill_hooks.answered(answer, fake, **facts) is True
    answer.assert_called_once_with(fake, **facts)
    from sglang.srt.disaggregation.role_switch.extension import RoleSwitchExtension
    from sglang.srt.disaggregation.role_switch.local.scheduler_hooks import (
        LocalRoleSwitchExtension,
    )

    assert hasattr(RoleSwitchExtension, "skip_prefill_send")
    assert hasattr(LocalRoleSwitchExtension, "skip_prefill_send")
    for name in ("maybe_send_cached_prefix", "send_kv", "_send_kv"):
        assert hasattr(SchedulerDisaggregationPrefillMixin, name)
    assert not hasattr(SchedulerDisaggregationPrefillMixin, "send_kv_chunk")


def test_extension_lists_keep_core_and_local_queues():
    carry, pending_prefill, paused = object(), object(), object()
    scheduler = SimpleNamespace(
        disagg_carry_queue=carry,
        pending_prefill_queue=pending_prefill,
        paused_decode_queue=paused,
    )
    core_waiting = []
    merged = scheduler_hooks.lists(
        lambda obj: {ListKind.WAITING: core_waiting, LocalListKind.CARRY: "stale"},
        scheduler,
    )
    assert merged[ListKind.WAITING] is core_waiting
    assert merged[LocalListKind.CARRY] is carry
    assert merged[LocalListKind.PENDING_PREFILL] is pending_prefill
    assert merged[LocalListKind.PAUSED_DECODE] is paused


def test_candidate_filter_keeps_original_queue_and_new_mutations():
    local = SimpleNamespace(bootstrap_host=None)
    remote = SimpleNamespace(bootstrap_host=FAKE_BOOTSTRAP_HOST)
    queue = SimpleNamespace(queue=[local, remote])
    original_queue = queue.queue
    assert prefill_hooks.abort_candidates(lambda q: list(q.queue), queue) == [remote]
    assert queue.queue is original_queue
    scheduler = SimpleNamespace(waiting_queue=original_queue)

    def candidates(obj):
        obj.waiting_queue.append(remote)
        return list(obj.waiting_queue)

    assert prefill_hooks.resolve_waiting(candidates, scheduler) == [remote, remote]
    assert scheduler.waiting_queue is original_queue
    assert len(original_queue) == 3


def test_idle_owners_preserve_other_extensions_and_only_add_carry():
    carry, held, other = object(), object(), object()
    checker = SimpleNamespace(
        get_request_lists=lambda: {
            LocalListKind.CARRY: [carry],
            ListKind.PD_HELD: [held],
        }
    )
    assert component_hooks.idle_owners(lambda obj: (other,), checker) == (other, carry)


def test_wire_version_mismatch_rejects_control_without_mutation():
    from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
        handle_local_control,
    )

    scheduler = SimpleNamespace(_pd_prefill_quiesced=False, _pd_quiesce_lease="")
    req = LocalRoleControlReq(
        control_id="control",
        lease_id="lease",
        operation="prepare",
        expires_at=123,
        wire_version="999",
    )
    reply = handle_local_control(scheduler, req)
    assert not reply.success
    assert "version mismatch" in reply.message
    assert scheduler._pd_prefill_quiesced is False
    assert scheduler._pd_quiesce_lease == ""


def test_wire_version_mismatch_rejects_switch_before_preflight():
    from sglang.srt.disaggregation.role_switch.local.engine import handle_pd_role_switch
    from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchReq

    scheduler = SimpleNamespace(disaggregation_mode=DisaggregationMode.PREFILL)
    with patch(
        "sglang.srt.disaggregation.role_switch.local.engine.core._reject_reason"
    ) as preflight:
        reply = handle_pd_role_switch(
            scheduler, LocalRoleSwitchReq(new_role="decode", wire_version="999")
        )
    assert not reply.success and reply.safe_to_restore
    preflight.assert_not_called()


def test_legacy_python_names_are_deprecated_not_new_wire_types():
    from sglang.srt.disaggregation.role_switch.local import io

    with pytest.warns(DeprecationWarning, match="use LocalRoleSwitchReq"):
        assert io.PdRoleSwitchReqInput is io.LocalRoleSwitchReq


def test_malformed_snapshot_stops_controller_not_process():
    from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
        RoleSwitchCoordinator,
    )

    coordinator = RoleSwitchCoordinator(
        SimpleNamespace(), capabilities=SimpleNamespace(snapshot_ranks=(0, 1, 2, 3))
    )
    coordinator.handle_snapshot(
        SimpleNamespace(state={"rank": 0, "wire_version": "999"})
    )
    assert coordinator.unhealthy
    assert not coordinator.snapshots
    assert "version mismatch" in coordinator.last_error


def test_rust_server_is_rejected_before_fixed_ep_validation():
    from sglang.srt.disaggregation.role_switch.local.resolution import pd

    cfg = SimpleNamespace(pd_role_switch_local=True)
    with (
        patch(
            "sglang.srt.disaggregation.role_switch.local.resolution.resolving_view",
            return_value=cfg,
        ),
        patch("sglang.srt.environ.envs.SGLANG_RUST_SERVER.get", return_value=True),
        pytest.raises(ValueError, match="requires the Python server"),
    ):
        pd(object(), MagicMock())


def test_one_incompatible_rank_cannot_satisfy_all_rank_snapshot_gate():
    import time

    from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
        RoleSwitchCoordinator,
    )

    coordinator = RoleSwitchCoordinator(
        SimpleNamespace(), capabilities=SimpleNamespace(snapshot_ranks=(0, 1, 2, 3))
    )
    for rank in range(4):
        state = dict(
            wire_version="999" if rank == 3 else "1",
            rank=rank,
            epoch=0,
            sequence=1,
            role="prefill",
            published_at=time.monotonic(),
            oldest_ready_age_s=0,
            ready_carry_count=1,
            safe_to_switch=True,
            prefill_capacity_blocked=False,
            unhealthy=False,
        )
        coordinator.handle_snapshot(SimpleNamespace(state=state))
    assert coordinator.unhealthy
    assert set(coordinator.snapshots) == {0, 1, 2}
    assert coordinator.cached_status() is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
