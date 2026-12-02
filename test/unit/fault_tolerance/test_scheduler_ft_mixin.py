from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers import scheduler_ft_mixin as ft
from sglang.srt.managers.scheduler_components.pause_state import PauseState


def test_ft_prepare_installs_mask_without_resuming(monkeypatch):
    scheduler = ft.SchedulerFaultToleranceMixin()
    scheduler.pause_state = PauseState()
    scheduler.pause_state.pause()
    runner = Mock()
    scheduler.tp_worker = SimpleNamespace(model_runner=runner)
    monkeypatch.setattr(ft, "_ft_dp_rank", lambda: 1)
    parallel = SimpleNamespace(attn_tp_rank=0, attn_cp_rank=0)
    monkeypatch.setattr(ft, "get_parallel", lambda: parallel)
    request = ft.FaultToleranceCommandReqInput(
        request_id="scale",
        command="scale_down_prepare",
        target_ranks=[1],
        active_mask=[True, False],
    )
    ack = scheduler.handle_fault_tolerance_command(request)
    runner.update_fault_tolerance_active_ranks.assert_called_once_with(
        request.active_mask
    )
    runner.shrink_elastic_ep_after_rank_loss.assert_not_called()
    assert ack.rank == 1 and scheduler.pause_state.paused
