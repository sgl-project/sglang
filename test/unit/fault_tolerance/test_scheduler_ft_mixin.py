from unittest.mock import Mock

import pytest

from sglang.srt.managers import scheduler_ft_mixin as ft


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_prepare_installs_mask_but_only_leader_replies(monkeypatch, tp_rank):
    parallel = Mock(attn_tp_rank=tp_rank, attn_cp_rank=0)
    monkeypatch.setattr(ft, "get_parallel", lambda: parallel)
    monkeypatch.setattr(ft, "_ft_dp_rank", lambda: 0)
    scheduler = ft.SchedulerFaultToleranceMixin()
    scheduler.pause_state = Mock(paused=True)
    scheduler.tp_worker = Mock()
    command = ft.FT_OPERATION_SCALE_DOWN_PREPARE
    req = ft.FaultToleranceCommandReqInput(
        request_id="s", command=command, target_ranks=[0], active_mask=[True, False]
    )
    ack = scheduler.handle_fault_tolerance_command(req)
    update = scheduler.tp_worker.model_runner.update_fault_tolerance_active_ranks
    update.assert_called_once_with(req.active_mask)
    scheduler.pause_state.resume.assert_not_called()
    assert (ack is None) == (tp_rank != 0)
