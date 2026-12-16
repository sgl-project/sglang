from sglang.srt.managers.io_struct import ContinueGenerationReqInput
from sglang.srt.managers.scheduler import Scheduler


def test_scheduler_keeps_ft_pause_on_plain_continue():
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.init_pause_state()
    scheduler.pause_state.pause()
    scheduler._ft_pause_deadline = 1.0
    scheduler.continue_generation(ContinueGenerationReqInput())
    assert scheduler.pause_state.paused
