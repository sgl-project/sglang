"""Guard upstream behavior when Live Update has not been requested."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import pytest


@pytest.mark.parametrize(
    "published,enabled,v2,expected",
    [
        (False, False, True, "base"),
        (True, False, True, "base"),
        (True, True, True, "live"),
        (True, False, False, "legacy"),
        (True, True, False, "legacy"),
    ],
)
def test_communicator_class_is_opt_in(monkeypatch, published, enabled, v2, expected):
    from sglang_live_update.all_reduce import LiveUpdateAllReduce
    from sglang_live_update.bootstrap import _select_all_reduce

    from sglang.srt import runtime_context
    from sglang.srt.distributed.device_communicators import (
        custom_all_reduce as dispatch,
    )
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as impl

    def fetch():
        assert published and v2
        return NS(features=NS(enable_live_update=enabled))

    ctx = NS(is_config_namespace_published=lambda k: published and k == "exec")
    monkeypatch.setattr(runtime_context, "get_context", lambda: ctx)
    monkeypatch.setattr(runtime_context, "get_exec", fetch)
    monkeypatch.setattr(dispatch, "_is_cuda", True)
    monkeypatch.setattr(dispatch, "_is_hip", False)
    monkeypatch.setattr(dispatch, "_use_custom_all_reduce_v2", lambda *_: True)
    monkeypatch.setattr(impl, "can_use_custom_all_reduce_v2", lambda **_: v2)
    monkeypatch.setattr("sglang.srt.utils.is_cuda", lambda: True)
    selected = dispatch.dispatch_custom_allreduce(None, None)
    assert selected is (impl.CustomAllReduceV2 if v2 else dispatch.CustomAllreduce)
    cls = _select_all_reduce(selected)
    assert (
        cls
        is {
            "base": impl.CustomAllReduceV2,
            "legacy": dispatch.CustomAllreduce,
            "live": LiveUpdateAllReduce,
        }[expected]
    )


def test_plain_v2_failure_and_close_match_upstream(monkeypatch):
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as impl

    events = []
    monkeypatch.setattr(impl, "can_use_custom_all_reduce_v2", lambda **_: False)
    c = impl.CustomAllReduceV2(group=None, device="cpu")
    c.disabled = False
    c._hier = c._ring = c._hier_ring = c._inbox = None
    c._ipc_manager = NS(destroy=lambda: events.append(("ipc", "obj" in vars(c))))
    c._vmm_graph_input_manager = NS(
        close=lambda: events.append(("vmm", "obj" in vars(c)))
    )
    c.obj = object()
    c._num_registered_rows = 0
    c._pending_graph_inputs = []
    c._peer_ptr_table = [object()]
    monkeypatch.setattr(impl, "_MAX_GRAPH_INPUTS", 1)
    try:
        with pytest.raises(ValueError, match="cancel"):
            with c.capture():
                c._allocate_graph_row(NS(data_ptr=lambda: 123), 8)
                raise ValueError("cancel")
        assert not c._in_capture and c._pending_graph_inputs == [(123, 8)]
        with pytest.raises(AssertionError, match="overflow"):
            c._allocate_graph_row(NS(data_ptr=lambda: 456), 8)
        c.close()
        assert events == [("ipc", True), ("vmm", False)]
    finally:
        c.disabled = True
        del c._vmm_graph_input_manager


@pytest.mark.parametrize("overlap", [False, True])
def test_ordinary_scheduler_never_enters_update_adapter(monkeypatch, overlap):
    from sglang_live_update import worker
    from sglang_live_update.ipc import LiveUpdateWorkerReqInput

    from sglang.srt.managers import scheduler

    def forbidden(*a, **kw):
        pytest.fail("disabled scheduler reached an update hook")

    monkeypatch.setattr(worker, "init_rank", forbidden)
    monkeypatch.setattr(
        scheduler, "get_exec", lambda: NS(features=NS(enable_live_update=False))
    )
    s = MagicMock()
    scheduler.Scheduler.init_request_dispatcher(s)
    assert s.live_update_adapter is None
    assert LiveUpdateWorkerReqInput not in s._request_dispatcher._mapping
    s.get_admission_cap.return_value = 10
    s.req_to_token_pool.available_size.return_value = 12
    s.beam_coordinator.pending_member_rows.return_value = 2
    s.beam_coordinator.pending_member_rows_of.return_value = 1
    assert scheduler.Scheduler.get_num_allocatable_reqs(s, 2, beam_width=3) == 3
    s.pause_state.paused = True
    s.gracefully_exit = False
    s._record_scheduler_state_for_paused_engine.side_effect = lambda: setattr(
        s, "gracefully_exit", True
    )
    run = (
        scheduler.Scheduler.event_loop_overlap
        if overlap
        else scheduler.Scheduler.event_loop_normal
    )
    run(s)
    s.ingest_requests.assert_called_once()
    s.get_next_batch_to_run.assert_not_called()


@pytest.mark.parametrize("root", ["", "/app", "/ready", "/metrics", "/health"])
def test_only_update_handler_rechecks_admin(monkeypatch, root):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from sglang.srt.entrypoints import http_server
    from sglang.srt.utils.auth import add_api_key_middleware

    app = FastAPI()
    app.post("/live_update")(http_server.live_update)
    app.get("/health")(lambda: {"ok": True})
    add_api_key_middleware(app, get_keys=lambda: ("client", "admin"))
    monkeypatch.setattr(http_server, "get_serving", lambda: NS(admin_api_key="admin"))
    with TestClient(app, root_path=root) as client:
        for key in ("", "client", "wrong"):
            resp = client.post(
                root + "/live_update",
                content=b"{",
                headers={"Authorization": "Bearer " + key},
            )
            assert resp.status_code == 401
        resp = client.post(
            root + "/live_update",
            content=b"{",
            headers={"Authorization": "Bearer admin"},
        )
        assert resp.status_code == 400
        if root != "/app":
            assert client.get(root + "/health").status_code == 200


def test_no_manager_load_on_disabled_endpoint(monkeypatch):
    import asyncio

    from sglang.srt.managers import tokenizer_control_mixin as control

    monkeypatch.setattr(
        control, "get_exec", lambda: NS(features=NS(enable_live_update=False))
    )
    owner = NS(auto_create_handle_loop=Mock())
    result = asyncio.run(
        control.TokenizerControlMixin.live_update(owner, NS(phase="status"))
    )
    assert result.error_code == "disabled"
    owner.auto_create_handle_loop.assert_not_called()


@pytest.mark.parametrize(
    "cfg",
    [
        NS(),
        NS(enable_live_update=False),
        NS(enable_live_update="false"),
        MagicMock(),
        None,
    ],
)
def test_partial_configs_never_opt_in(cfg):
    from sglang.srt.runtime_context import live_update_enabled_of

    assert not live_update_enabled_of(cfg)
    assert live_update_enabled_of(NS(enable_live_update=True))


def test_launch_registers_kernel_adapters():
    from sglang_live_update.host import default_kernel_adapters

    assert {a.family for a in default_kernel_adapters()} == {"triton.jit", "cuda_jit"}


def test_worker_rebuilds_graphs_before_prewarming(monkeypatch):
    from sglang_live_update.worker import SchedulerAdapter

    events = []
    scheduler = NS(
        tp_worker=NS(model_runner=NS()),
        init_all_cuda_graphs=lambda: events.append("capture"),
    )
    adapter = SchedulerAdapter(scheduler)
    monkeypatch.setattr(adapter, "_prewarm", lambda: events.append("prewarm"))
    adapter.init_all_cuda_graphs()
    assert events == ["capture", "prewarm"]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
