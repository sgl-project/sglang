from unittest.mock import Mock

from sglang.srt.fault_tolerance.manager import FaultToleranceManager
from sglang.srt.managers.io_struct import ActiveRanksOutput, FaultToleranceDPExitOutput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context


def test_tokenizer_excludes_dead_dp_from_routing():
    tokenizer = TokenizerManager.__new__(TokenizerManager)
    tokenizer.elastic_worker_count = 3
    tokenizer._dispatch_to_scheduler = Mock()
    tokenizer.update_control_communicator_fan_out = Mock()
    with get_context().override_server_args(tp_size=3, attn_dp_size=3):
        tokenizer.fault_tolerance = FaultToleranceManager(
            send_to_scheduler=tokenizer._dispatch_to_scheduler,
            on_scale_down_committed=tokenizer._commit_ft_scale_down,
        )
    tokenizer.update_ft_dp_exit(FaultToleranceDPExitOutput(dp_rank=1))
    tokenizer.update_active_ranks(ActiveRanksOutput(status=[True] * 3))
    tokenizer.update_control_communicator_fan_out.assert_called_once_with(3)
    update = tokenizer._dispatch_to_scheduler.call_args.args[0]
    assert update.status == [True, False, True]
