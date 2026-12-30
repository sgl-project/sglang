"""Exercise live control flow and pointer registration at the two scheduler boundaries."""

from types import SimpleNamespace as NS

import pytest
from sglang_live_update.ipc import LiveUpdateWorkerReqInput
from sglang_live_update.worker import SchedulerAdapter


def msg(step):
    return LiveUpdateWorkerReqInput(rid=step, tx_id="t", step=step)


@pytest.mark.parametrize("last", ["finalize", "abort"])
@pytest.mark.parametrize("memory_saver", [False, True])
def test_gate_mid_batch_and_held_fifo(last, memory_saver):
    from sglang.srt.managers.scheduler_components.kv_release_gate import KVReleaseGate

    kv_gate = KVReleaseGate(offload_tags=set()) if memory_saver else None
    seen = []
    sc = NS(gracefully_exit=False)
    a = SchedulerAdapter(sc)

    def process(items):
        for x in a.filter_requests(items, kv_gate):
            if isinstance(x, LiveUpdateWorkerReqInput):
                seen.append(x.step)
                a.set_live_update_gate(x.step == "quiesce")
            else:
                seen.append(x)
        a.after_ingest()

    batches = iter([["middle"], [msg(last), "tail"]])
    sc.ingest_requests = lambda: process(next(batches))
    process(["before", msg("quiesce"), "first"])
    assert seen == ["before", "quiesce"]
    a.wait_for_release()
    assert seen == ["before", "quiesce", last] and not a.closed
    process(["new"])
    assert seen[3:] == ["first", "middle", "tail", "new"] and not a.held
    assert list(a.filter_requests([])) == []


def test_loop_reentry_during_wait():
    sc = NS(gracefully_exit=False)
    a = SchedulerAdapter(sc)
    a.set_live_update_gate(True)

    def resume():
        a.set_live_update_gate(False)
        a.request_event_loop_reentry()
        a.after_ingest()

    sc.ingest_requests = resume
    path = []

    def dispatch(scheduler):
        path.append(a.closed)
        if a.closed:
            a.wait_for_release()
            pytest.fail("a stale frame was resumed")
        return 7

    assert a.run_loop(dispatch) == 7 and path == [True, False] and not a.reenter
    sc.gracefully_exit = True
    a.set_live_update_gate(True)
    a.wait_for_release()
    assert a.closed


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
