"""Transaction safety contracts for the local-layout executor."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.role_switch.local import engine
from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchReq
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def no_profile():
    with patch.object(engine, "reject_graph_change", return_value=None):
        yield


def scheduler():
    return SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        server_args=SimpleNamespace(enable_pd_role_switch=True),
        _pd_role_switch_unhealthy=False,
        _pd_role_switch_in_progress=False,
        disagg_prefill_bootstrap_queue=None,
        token_to_kv_pool_allocator=object(),
        request_lists=lambda: {},
        tp_worker=SimpleNamespace(get_decode_cuda_graph_bs=lambda: []),
        _get_total_prefill_busy_us=lambda: 0,
        _carry_prefill_busy_us=Mock(),
        gc_controller=Mock(),
        init_disaggregation=Mock(),
        device="cuda",
    )


@pytest.mark.parametrize("headroom", [None, -1, float("nan"), float("inf"), True, "2"])
def test_invalid_graph_headroom_never_tears_down(headroom):
    s = scheduler()
    with (
        patch.object(engine, "globally_idle", return_value=True),
        patch.object(engine.core, "teardown_disaggregation") as teardown,
    ):
        result = engine.handle_pd_role_switch(
            s,
            LocalRoleSwitchReq(new_role="decode", decode_cuda_graph_memory_gb=headroom),
        )
    assert not result.success and result.safe_to_restore
    teardown.assert_not_called()


def test_stale_expected_role_never_starts_destructive_switch():
    s = scheduler()
    result = engine.handle_pd_role_switch(
        s, LocalRoleSwitchReq(new_role="decode", expected_old_role="decode")
    )
    assert not result.success and result.safe_to_restore
    s.init_disaggregation.assert_not_called()


def test_prepare_is_readonly():
    s = scheduler()
    with (
        patch.object(engine, "globally_idle", return_value=True),
        patch.object(engine, "minimum_graph_headroom", return_value=3),
        patch.object(engine, "get_available_gpu_memory", return_value=3),
        patch.object(engine, "get_device", return_value=SimpleNamespace(gpu_id=0)),
        patch.object(engine.core, "teardown_disaggregation") as teardown,
    ):
        result = engine.handle_pd_role_switch(
            s,
            LocalRoleSwitchReq(
                new_role="decode", prepare_only=True, decode_cuda_graph_memory_gb=2
            ),
        )
    assert result.success and result.safe_to_restore
    teardown.assert_not_called()
    s.init_disaggregation.assert_not_called()


def test_busy_after_prepare_is_collectively_rejected_before_mutation():
    from sglang.srt.disaggregation.role_switch.local import role_switch_dsv4 as dsv4

    s = scheduler()
    s.is_fully_idle = lambda **kwargs: True
    s.tp_worker.get_decode_cuda_graph_bs = lambda: [1]
    eligible = Mock(return_value=True)
    with (
        patch.object(dsv4, "dsv4_role_switch_enabled", return_value=True),
        patch.object(
            dsv4,
            "get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=object())),
        ),
        patch("torch.distributed.all_reduce") as collective,
        patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_pending.can_suspend",
            eligible,
        ),
        patch.object(engine, "globally_idle", dsv4.globally_idle),
        patch.object(engine, "suspend_prefill") as suspend,
        patch.object(engine.core, "teardown_disaggregation") as teardown,
    ):
        assert engine.handle_pd_role_switch(
            s, LocalRoleSwitchReq(new_role="decode", prepare_only=True)
        ).success
        # A CHUNKED/partial-KV request appears after prepare, before invoke.
        eligible.return_value = False
        result = engine.handle_pd_role_switch(s, LocalRoleSwitchReq(new_role="decode"))
    assert not result.success and result.safe_to_restore
    assert not s._pd_role_switch_unhealthy
    assert collective.call_count == 2
    suspend.assert_not_called()
    teardown.assert_not_called()


def test_rebuild_failure_is_unhealthy_without_rollback_or_abort():
    s = scheduler()
    s.tp_worker.get_decode_cuda_graph_bs = lambda: [1]
    s.init_disaggregation.side_effect = RuntimeError("failed rebuild")
    context = Mock()
    with (
        patch.object(engine, "globally_idle", return_value=True),
        patch.object(engine, "suspend_prefill"),
        patch.object(engine, "release_drained_carry"),
        patch.object(engine.core, "teardown_disaggregation") as teardown,
        patch.object(engine, "get_context", return_value=context),
        patch(
            "sglang.srt.disaggregation.role_switch.local.topology.relayout_kv_shard_for_role_switch"
        ),
        patch.object(engine, "sync_role_state"),
        patch.object(engine, "apply_role_profile"),
    ):
        result = engine.handle_pd_role_switch(s, LocalRoleSwitchReq(new_role="decode"))
    assert not result.success and not result.safe_to_restore
    assert s._pd_role_switch_unhealthy and not s._pd_role_switch_in_progress
    teardown.assert_called_once_with(s)
    s.init_disaggregation.assert_called_once()
    context.override.assert_called_once_with(
        "role_switch.flip", disaggregation_mode="decode"
    )


def test_missing_provider_is_actionable_before_model_load():
    from sglang.srt.arg_groups import resolution_hooks
    from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(model_path="dummy", pd_role_switch_local=True)
    with (
        patch.object(resolution_hooks, "_HOOKS", {}),
        pytest.raises(ValueError, match="require a resolution provider"),
    ):
        handle_pd_disaggregation(args)


def test_successful_flip_uses_live_bags_without_removed_component_sync():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.runtime_context import get_context, get_disagg

    assert not hasattr(Scheduler, "_sync_disaggregation_mode_to_subcomponents")
    s = scheduler()
    s.tp_worker.get_decode_cuda_graph_bs = lambda: [1]
    s.tp_worker.ensure_decode_cuda_graphs = Mock()

    def assert_decode_bag():
        assert get_disagg().disaggregation_mode == "decode"

    s.init_disaggregation.side_effect = assert_decode_bag

    with (
        get_context().override_server_args(disaggregation_mode="prefill"),
        patch.object(engine, "globally_idle", return_value=True),
        patch.object(engine, "suspend_prefill"),
        patch.object(engine, "release_drained_carry"),
        patch.object(engine.core, "teardown_disaggregation"),
        patch(
            "sglang.srt.disaggregation.role_switch.local.topology.relayout_kv_shard_for_role_switch"
        ),
        patch.object(engine, "sync_role_state"),
        patch.object(engine, "apply_role_profile"),
        patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_dp_distribute._distribute_and_reinject"
        ),
        patch.object(engine, "restore_prefill"),
    ):
        result = engine.handle_pd_role_switch(s, LocalRoleSwitchReq(new_role="decode"))
        assert_decode_bag()
    assert result.success
    assert s._event_loop_should_restart and s._pd_role_epoch == 1
    assert not s._pd_role_switch_unhealthy and not s._pd_role_switch_in_progress
    s.init_disaggregation.assert_called_once()
    s.tp_worker.ensure_decode_cuda_graphs.assert_not_called()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
