import pytest

from sglang.srt.managers.io_struct import ContinueGenerationReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_context


@pytest.mark.parametrize("enabled", [False, True])
def test_scheduler_keeps_ft_pause_on_plain_continue(enabled):
    """Plain continue resumes without FT state only when FT is disabled."""
    with get_context().override_server_args(enable_fault_tolerance=enabled):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.init_pause_state()
        scheduler.pause_state.pause()
        if enabled:
            scheduler._ft_pause_deadline = 1.0
        else:
            del scheduler._ft_pause_deadline
        scheduler.continue_generation(ContinueGenerationReqInput())
        assert scheduler.pause_state.paused is enabled
