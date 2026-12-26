"""Exercise live control flow and pointer registration at the two scheduler boundaries."""

from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as ar
from sglang.srt.live_update.worker import SchedulerAdapter
from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def msg(step):
    return LiveUpdateWorkerReqInput(rid=step, tx_id="t", step=step)


@pytest.mark.parametrize("last", ["finalize", "abort"])
def test_gate_mid_batch_and_held_fifo(last):
    seen = []
    sc = NS(gracefully_exit=False)
    a = SchedulerAdapter(sc)

    def process(items):
        for x in a.filter_requests(items):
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


@pytest.fixture
def comm(monkeypatch):
    handles = []

    class Handle:
        def __init__(self, **kw):
            self.released = False
            handles.append(self)

        def close(self):
            assert not self.released
            self.released = True

        destroy = close

    monkeypatch.setattr(ar, "IPCManager", Handle)
    monkeypatch.setattr(ar, "VmmGraphInputManager", Handle)
    monkeypatch.setattr(ar, "_MAX_GRAPH_INPUTS", 8)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    from sglang.srt.live_update.all_reduce import LiveUpdateAllReduce

    c = object.__new__(LiveUpdateAllReduce)
    c.disabled = False
    c._hier = c._ring = c._hier_ring = c._inbox = None
    c.group, c.rank, c.world_size, c.device = None, 0, 2, "cpu"
    c._supports_graph_inputs = True
    c._in_capture = False
    c._all_graph_rows = c._peer_ptr_table = torch.zeros(8, 2, dtype=torch.uint64)
    c._saved_inputs = None
    c._init_graph_inputs()
    yield c
    c.close()
    c.close()
    assert all(x.released for x in handles)


def fill(c, n, x):
    t = torch.zeros(4)
    rows = [c._allocate_graph_row(t, 16) for i in range(n)]
    c.register_peer_mapped_inputs([[x, i] for i in range(n)])
    return rows


def test_both_halves_restore_high_and_overflow(comm):
    c = comm
    root = c._all_graph_rows.data_ptr()
    low = fill(c, 4, 10)
    c.stash_graph_inputs()
    hi = fill(c, 4, 20)
    assert hi[0].data_ptr() == c._all_graph_rows[4].data_ptr()
    with pytest.raises(RuntimeError, match="overflow"):
        c._allocate_graph_row(torch.zeros(4), 16)
    assert [x.tolist() for x in low] == [[10, i] for i in range(4)]
    c.evict_stashed_graph_inputs()
    held = c._ipc_manager
    c.stash_graph_inputs()
    new = fill(c, 4, 30)
    assert new[0].data_ptr() == root and not held.released
    c.reset_graph_inputs()
    c.restore_stashed_graph_inputs()
    assert c._ipc_manager is held and c._num_registered_rows == 4
    assert c._peer_ptr_table.data_ptr() == hi[0].data_ptr()
    assert [x.tolist() for x in hi] == [[20, i] for i in range(4)]
    c.reset_graph_inputs()
    assert c._peer_ptr_table.data_ptr() == root
    fill(c, 8, 40)
    assert not c.can_stash_graph_inputs()
    with pytest.raises(RuntimeError, match="half-table"):
        c.stash_graph_inputs()
    with pytest.raises(RuntimeError, match="Missing"):
        c.restore_stashed_graph_inputs()


def test_failed_capture_drops_unregistered_rows(comm):
    c = comm
    c.obj = object()
    with pytest.raises(ValueError):
        with c.capture():
            assert not c.can_stash_graph_inputs()
            c._allocate_graph_row(torch.zeros(4), 16)
            raise ValueError("cancel capture")
    assert (
        not c._in_capture and not c._pending_graph_inputs and c.can_stash_graph_inputs()
    )
    c._allocate_graph_row(torch.zeros(4), 16)
    assert not c.can_stash_graph_inputs()
    c.reset_graph_inputs()
    c.stash_graph_inputs()
    fill(c, 2, 30)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
