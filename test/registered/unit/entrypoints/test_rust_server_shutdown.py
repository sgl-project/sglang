"""The Python side of the Rust server's SIGTERM drain: the main process relays
SIGTERM to the listener-hosting schedulers and waits for the schedulers with
Python mode's bound; the listener's scheduler drains on SIGTERM and stops the
schedulers once its drain completed, with attention DP once every DP
listener closed."""

import ctypes
import os
import signal
import socket
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest

from sglang.srt.managers.io_struct import ShutdownReq
from sglang.srt.managers.scheduler_components.dp_attn import DRAIN_STATE_NO_LISTENER
from sglang.srt.runtime_context import (
    create_context,
    use_context,
)
from sglang.srt.rust_server import shutdown as rust_shutdown
from sglang.srt.rust_server.server import (
    DRAIN_CLOSED,
    DRAIN_DRAINING,
    DRAIN_FORCE_REQUESTED,
    RustServer,
    claim_sigterm_before_compiles,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=21, suite="base-a-test-cpu")


@pytest.fixture
def restore_sigterm():
    handler = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, handler)
    signal.set_wakeup_fd(-1)


class _FakeServer:
    """The pyo3 ``Server`` surface the drain uses."""

    def __init__(self):
        self.complete = False
        self.drains = []
        self.closed = False
        self.held = False
        self.release_calls = 0
        self.releases = 0
        self.scheduler_idle = False
        self.idle_reports = []
        self.pending = []
        self.read_fd, self.write_fd = os.pipe()
        os.set_blocking(self.read_fd, False)
        os.set_blocking(self.write_fd, False)

    def recv_requests(self, limit):
        out, self.pending = self.pending[:limit], self.pending[limit:]
        return out

    def recv_requests_with_idle_report(self, limit):
        return self.recv_requests(limit), self.scheduler_idle if self.drains else None

    def drain_complete(self):
        return self.complete

    def begin_drain(self, force=False):
        self.drains.append(force)

    def drain_state(self):
        state = DRAIN_DRAINING if self.drains else 0
        if any(self.drains):
            state |= DRAIN_FORCE_REQUESTED
        return state | (DRAIN_CLOSED if self.closed else 0)

    def report_scheduler_idle(self, idle):
        self.scheduler_idle = idle
        self.idle_reports.append(idle)

    def hold_drain_end(self):
        assert not self.drains, "held after the drain began"
        self.held = True

    def release_drain_end(self):
        self.release_calls += 1
        if not self.drains:
            return False
        self.releases += 1
        return True

    def drain_signal_fd(self, signum, force=False, notify=None):
        self.signum, self.notify = signum, notify
        return self.write_fd


def test_listener_drains_on_sigterm_and_stops_schedulers_once(restore_sigterm):
    fake = _FakeServer()
    server = RustServer(fake, http_port=0)
    server._broadcasts_shutdown = True
    server.install_sigterm_drain(notify="launcher")
    assert (fake.signum, fake.notify) == (signal.SIGTERM, "launcher")

    os.kill(os.getpid(), signal.SIGTERM)  # must not terminate the scheduler
    assert fake.drains == [False]
    # The wakeup fd, which a Rust thread reads, carries the signal number.
    assert os.read(fake.read_fd, 16) == bytes([signal.SIGTERM])

    assert server.drain(8) == []
    fake.complete = True
    assert [type(req) for req in server.drain(8)] == [ShutdownReq]
    assert server.drain(8) == []

    # Only the rank that broadcasts to every scheduler stops them, and only it
    # reports the drain's end to the main process.
    other = RustServer(fake, http_port=0)
    other.install_sigterm_drain(notify="launcher")
    assert fake.notify is None
    assert other.drain(8) == []


def test_force_shutdown_env_forces_the_drain(restore_sigterm, monkeypatch):
    monkeypatch.setenv("SGLANG_FORCE_SHUTDOWN", "1")
    fake = _FakeServer()
    RustServer(fake, http_port=0).install_sigterm_drain()
    os.kill(os.getpid(), signal.SIGTERM)
    assert fake.drains == [True]


DRAINING, FORCED, CLOSED = DRAIN_DRAINING, DRAIN_FORCE_REQUESTED, DRAIN_CLOSED
NO_LISTENER = DRAIN_STATE_NO_LISTENER


def _dp_listener(fake, *, hold, attn_dp_size=3, force_env=False, monkeypatch=None):
    if force_env:
        monkeypatch.setenv("SGLANG_FORCE_SHUTDOWN", "1")
    server = RustServer(fake, http_port=0)
    server._broadcasts_shutdown = hold
    context = create_context(
        ServerArgs(model_path="dummy", tp_size=attn_dp_size, attn_dp_size=attn_dp_size),
        role="test",
    )
    with use_context(context):
        server.install_sigterm_drain(hold_drain_end=hold)
    return server


def test_any_draining_listener_drains_every_listener(restore_sigterm):
    fake = _FakeServer()
    server = _dp_listener(fake, hold=False)
    server.on_drain_rows([0, 0, NO_LISTENER])
    assert fake.drains == []
    for _ in range(2):  # a step can gather twice
        server.on_drain_rows([0, DRAINING | CLOSED, 0])
    assert fake.drains == [False]
    # A peer forced later upgrades the graceful drain; a failed probe, which
    # shows only as closed, does not.
    server.on_drain_rows([DRAINING, CLOSED | DRAINING, 0])
    assert fake.drains == [False]
    server.on_drain_rows([DRAINING, DRAINING | FORCED, 0])
    server.on_drain_rows([DRAINING | FORCED, DRAINING | FORCED, 0])
    assert fake.drains == [False, True]
    assert fake.releases == 0


def test_force_shutdown_env_forces_a_propagated_drain(restore_sigterm, monkeypatch):
    fake = _FakeServer()
    server = _dp_listener(fake, hold=False, force_env=True, monkeypatch=monkeypatch)
    server.on_drain_rows([0, DRAINING])
    assert fake.drains == [True]


def test_rank_0_ends_its_drain_once_every_listener_closed(restore_sigterm):
    fake = _FakeServer()
    server = _dp_listener(fake, hold=True)
    assert fake.held
    # Every listener closed, but no drain is under way here: no release.
    fake.closed = True
    server.on_drain_rows([CLOSED, CLOSED, CLOSED])
    assert fake.release_calls == 0
    fake.closed = False

    server.on_drain_rows([0, DRAINING, 0])
    assert fake.drains == [False]
    fake.closed = True
    for rows in (
        [DRAINING | CLOSED, DRAINING, DRAINING | CLOSED],
        [DRAINING | CLOSED, DRAINING | CLOSED, DRAINING],
    ):
        server.on_drain_rows(rows)
        assert fake.releases == 0, rows
    for _ in range(2):
        server.on_drain_rows([DRAINING | CLOSED] * 3)
    assert fake.releases == 1


def test_no_release_once_a_forced_drain_stopped_the_schedulers(restore_sigterm):
    fake = _FakeServer()
    server = _dp_listener(fake, hold=True)
    server.server.begin_drain(True)
    fake.complete = fake.closed = True  # a forced drain skips the hold
    assert [type(req) for req in server.drain(8)] == [ShutdownReq]
    server.on_drain_rows([DRAINING | FORCED | CLOSED] * 3)
    assert fake.release_calls == 0


def test_no_release_while_rank_0_has_not_begun_draining(restore_sigterm):
    """Rank 0's own state, read fresh, must be draining, even if every row
    shows a closed listener."""
    fake = _FakeServer()
    server = _dp_listener(fake, hold=True)
    fake.begin_drain = lambda force=False: None  # the drain never begins here
    server.on_drain_rows([CLOSED, DRAINING | CLOSED, CLOSED])
    assert fake.release_calls == 0


@pytest.mark.parametrize(
    "rows",
    [
        # Every other DP group's row is an inactive slot: vacuously closed.
        [CLOSED, NO_LISTENER, NO_LISTENER],
        # One listener row short.
        [CLOSED, CLOSED],
    ],
)
def test_a_mismatched_row_set_fails_open_with_one_error(restore_sigterm, caplog, rows):
    fake = _FakeServer()
    server = _dp_listener(fake, hold=True)
    caplog.set_level("ERROR")
    server.on_drain_rows(rows)
    server.on_drain_rows(rows)
    assert fake.releases == 0, "released with no drain under way"
    errors = [r for r in caplog.records if "drain barrier disabled" in r.message]
    assert len(errors) == 1

    server.server.begin_drain(False)
    server.on_drain_rows(rows)
    assert fake.releases == 0, "released before this listener closed"
    fake.closed = True
    server.on_drain_rows(rows)
    assert fake.releases == 1
    assert len([r for r in caplog.records if "drain barrier" in r.message]) == 1


def _sigaction(signum, new=None):
    """Raw sigaction(2): the disposition before `new` (if any) applied, as an
    opaque buffer whose first field is the handler."""
    libc = ctypes.CDLL(None, use_errno=True)
    old = ctypes.create_string_buffer(512)
    assert libc.sigaction(signum, new, old) == 0, ctypes.get_errno()
    return old


def test_claimed_sigterm_survives_an_llvm_style_restore(restore_sigterm):
    """Triton's LLVM saves every disposition on its first compile and restores
    them all when one of its handlers fires; a SIGTERM saved at SIG_DFL would
    then silently undo the drain handler. Claimed first, the saved disposition
    is Python's own C handler, which runs the drain handler."""
    claim_sigterm_before_compiles()
    saved = _sigaction(signal.SIGTERM)  # LLVM's registration
    fake = _FakeServer()
    RustServer(fake, http_port=0).install_sigterm_drain()
    _sigaction(signal.SIGTERM, saved)  # LLVM's restore
    handler = ctypes.c_void_p.from_buffer(_sigaction(signal.SIGTERM)).value
    assert handler not in (None, 0), "SIGTERM is back at SIG_DFL"
    os.kill(os.getpid(), signal.SIGTERM)
    assert fake.drains == [False]


def _notify(name, payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.sendto(payload, "\0" + name)


def _name():
    return f"sglang-drain-unit-{os.getpid()}-{time.monotonic_ns()}"


def test_sigterm_relay_accepts_only_the_drain_notification():
    name = _name()
    drain = rust_shutdown.RustServerSigtermDrain([], [], None, name)
    try:
        drain._on_sigterm()
        _notify(name, b"not drained")
        drain._poll_notify()
        assert not drain._drain_ended
        _notify(name, b"drained")
        drain.wait()
        assert drain._drain_ended
        assert not drain._adopted_listener_drain
    finally:
        drain._notify.close()


def test_unowned_sender_cannot_adopt_rpc_shutdown():
    name = _name()
    # The datagrams contain our real SCM_CREDENTIALS, not the registered PID.
    listener = SimpleNamespace(pid=os.getppid(), exitcode=0)
    drain = rust_shutdown.RustServerSigtermDrain([], [listener], None, name)
    try:
        for payload in (b"rpc-started", b"rpc-drained", b"rpc-unconfirmed", b"drained"):
            _notify(name, payload)
        drain.wait()
        assert not drain._sigterm_received
        assert not drain._drain_ended
        assert not drain._rpc_requested
    finally:
        drain._notify.close()


@pytest.mark.parametrize(
    "reports,expected_status",
    [
        ([b"rpc-drained"], 0),
        ([b"rpc-unconfirmed"], os.EX_TEMPFAIL),
        ([], os.EX_TEMPFAIL),
        ([b"rpc-unconfirmed", b"rpc-drained"], os.EX_TEMPFAIL),
        ([b"rpc-drained", b"rpc-unconfirmed"], os.EX_TEMPFAIL),
        ([b"drained"], os.EX_TEMPFAIL),
    ],
)
def test_rpc_requires_owned_clean_terminal_even_after_scheduler_exit(
    reports, expected_status
):
    name = _name()
    # Already reaped. The last terminal may still be in the notification socket.
    listener = SimpleNamespace(pid=os.getpid(), exitcode=0, is_alive=lambda: False)
    drain = rust_shutdown.RustServerSigtermDrain([listener], [listener], None, name)
    try:
        _notify(name, b"rpc-started")
        for payload in reports:
            _notify(name, payload)
        if expected_status:
            with pytest.raises(SystemExit) as error:
                drain.wait()
            assert error.value.code == expected_status
        else:
            drain.wait()
    finally:
        drain._notify.close()


def test_rpc_drain_kills_a_wedged_scheduler_and_reports_failure(monkeypatch):
    class WedgedScheduler:
        pid = os.getpid()
        exitcode = None

        def is_alive(self):
            return self.exitcode is None

        def kill(self):
            self.exitcode = -signal.SIGKILL

    proc = WedgedScheduler()
    name = _name()
    drain = rust_shutdown.RustServerSigtermDrain([proc], [proc], None, name)
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 0)
    # The current process is the credentialled sender; intercept its SIGTERM.
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    try:
        _notify(name, b"rpc-started")
        _notify(name, b"rpc-drained")
        with pytest.raises(SystemExit) as error:
            drain.wait()
        assert error.value.code == os.EX_TEMPFAIL
        assert proc.exitcode == -signal.SIGKILL
        assert drain._adopted_listener_drain
    finally:
        drain._notify.close()


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("enabled", [False, True])
def test_scheduler_configures_only_owning_pd_kv_manager(mode, enabled, pd_fake_server):
    from unittest.mock import Mock

    from sglang.srt.disaggregation.mode import current_disaggregation_mode
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.runtime_context import get_context

    scheduler = SimpleNamespace()
    scheduler._pd_drain_kv_manager = partial(Scheduler._pd_drain_kv_manager, scheduler)
    prefill = Mock()
    decode = Mock()
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=prefill)
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(kv_manager=decode)

    scheduler.rust_server = RustServer(pd_fake_server, http_port=0)
    scheduler.rust_server.install_sigterm_drain(
        scheduler_idle=(lambda: True) if enabled else None
    )
    with get_context().override_server_args(disaggregation_mode=mode):
        scheduler.disaggregation_mode = current_disaggregation_mode()
        Scheduler._configure_pd_shutdown_drain(scheduler)
    assert prefill.enable_shutdown_drain.call_count == int(
        enabled and mode == "prefill"
    )
    assert decode.enable_shutdown_drain.call_count == int(enabled and mode == "decode")


@pytest.fixture
def pd_fake_server(restore_sigterm):
    fake = _FakeServer()
    yield fake
    signal.set_wakeup_fd(-1)
    os.close(fake.read_fd)
    os.close(fake.write_fd)


def test_pd_drain_reports_scheduler_idle_only_while_draining(pd_fake_server):
    """Prefill/Decode drain reports idle/busy to the native gate; non-draining
    polls must not evaluate the heavy callback."""
    fake = pd_fake_server
    server = RustServer(fake, http_port=0)
    calls = []

    def idle():
        calls.append(True)
        return True

    server.install_sigterm_drain(scheduler_idle=idle)
    assert server.drain(8) == []
    assert calls == []
    assert fake.idle_reports == []

    fake.begin_drain(False)
    assert server.drain(8) == []
    assert calls == [True]
    assert fake.idle_reports == [True]
    assert server.drain(8) == []
    assert fake.idle_reports == [True]  # unchanged since the last poll
    fake.scheduler_idle = False  # Rust admitted work and invalidated the report
    assert server.drain(8) == []
    assert fake.idle_reports == [True, True]


def test_pd_drain_pending_out_and_busy_callback_report_busy(pd_fake_server):
    fake = pd_fake_server
    server = RustServer(fake, http_port=0)
    # The scheduler may still own a request after the API reader disappears.
    server.install_sigterm_drain(scheduler_idle=lambda: False)
    fake.begin_drain(False)
    assert server.drain(8) == []
    assert fake.idle_reports == []  # Rust already knows the scheduler is busy

    server._scheduler_idle = lambda: True
    assert server.drain(8) == []
    assert fake.idle_reports == [True]

    # A newly received request is not in the scheduler lists yet. An old
    # idle snapshot must not close the listener before it is admitted.
    class _Req:
        header = b""
        buffers = []

    fake.pending = [_Req()]
    server._admit = lambda header, buffers: object()
    out = server.drain(8)
    assert len(out) == 1
    assert fake.idle_reports == [True, False]


@pytest.fixture
def prefill_role():
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(disaggregation_mode="prefill"):
        yield


def test_pd_drain_scheduler_idle_covers_held_deferred_and_transfer_lists(prefill_role):
    """Drain quiescence keeps PD_HELD / DEFERRED busy even when the real
    ``is_fully_idle`` skips them, and also waits on bootstrap/sending/receiving."""
    from unittest.mock import MagicMock

    from sglang.srt.disaggregation.mode import current_disaggregation_mode
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.pause_state import PauseState
    from sglang.srt.managers.scheduler_components.request_list import (
        IndexedReqList,
        ListKind,
        move,
    )

    def _idle_scheduler(lists):
        scheduler = SimpleNamespace(disaggregation_mode=current_disaggregation_mode())
        for name in (
            "is_fully_idle",
            "_pending_results",
            "_pd_drain_kv_manager",
            "_pd_drain_scheduler_idle",
        ):
            setattr(scheduler, name, partial(getattr(Scheduler, name), scheduler))
        scheduler.running_batch = MagicMock(is_empty=MagicMock(return_value=True))
        scheduler.last_batch = None
        scheduler.enable_overlap = False
        scheduler.inflight_steps = []
        scheduler._pp_microbatches_drained = MagicMock(return_value=True)
        scheduler.request_receiver = MagicMock(
            has_pending=MagicMock(return_value=False)
        )
        scheduler.uocr_runtime = None
        manager = SimpleNamespace(is_shutdown_quiescent=lambda: True)
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=manager)
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(kv_manager=manager)
        scheduler.decode_offload_manager = None
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_lmcache = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler.pause_state = PauseState()
        scheduler.waiting_queue = []
        scheduler.request_lists = MagicMock(return_value=lists)
        return scheduler

    empty = {
        ListKind.WAITING: [],
        ListKind.PD_HELD: IndexedReqList(ListKind.PD_HELD),
        ListKind.DEFERRED: IndexedReqList(ListKind.DEFERRED),
        ListKind.PD_SENDING: IndexedReqList(ListKind.PD_SENDING),
        ListKind.PD_BOOTSTRAP: IndexedReqList(ListKind.PD_BOOTSTRAP),
        ListKind.PD_RECEIVING: IndexedReqList(ListKind.PD_RECEIVING),
    }
    assert Scheduler._pd_drain_scheduler_idle(_idle_scheduler(empty))
    running = _idle_scheduler(empty)
    running.running_batch.is_empty.return_value = False
    running._pd_drain_kv_manager = MagicMock()
    assert not Scheduler._pd_drain_scheduler_idle(running)
    running._pd_drain_kv_manager.assert_not_called()
    running.request_lists.assert_not_called()
    running.request_receiver.has_pending.assert_not_called()

    for kind in (
        ListKind.PD_HELD,
        ListKind.DEFERRED,
        ListKind.PD_SENDING,
        ListKind.PD_BOOTSTRAP,
        ListKind.PD_RECEIVING,
        ListKind.PD_PREALLOC,
        ListKind.PD_RETRACTED,
        ListKind.PD_RELEASING,
        ListKind.PD_OFFLOADING,
    ):
        lists = dict(empty)
        busy = IndexedReqList(kind)
        move([MagicMock(owner_list=None, kv=MagicMock(holds_kv=False))], busy)
        lists[kind] = busy
        scheduler = _idle_scheduler(lists)
        if kind in (ListKind.PD_HELD, ListKind.DEFERRED):
            assert scheduler.is_fully_idle(), f"{kind.name} skipped by is_fully_idle"
        else:
            assert not scheduler.is_fully_idle(), f"{kind.name} busy for is_fully_idle"
        assert not Scheduler._pd_drain_scheduler_idle(scheduler), kind.name

    scheduler = _idle_scheduler(empty)
    queue = scheduler.disagg_prefill_bootstrap_queue
    manager = queue.kv_manager
    for unavailable in (None, SimpleNamespace(is_shutdown_quiescent=lambda: False)):
        queue.kv_manager = unavailable
        assert not scheduler._pd_drain_scheduler_idle()
        scheduler.request_lists.assert_not_called()
        scheduler.request_receiver.has_pending.assert_not_called()

    # The transfer worker can become busy during the scheduler's idle scan.
    queue.kv_manager = manager
    manager.is_shutdown_quiescent = MagicMock(side_effect=[True, False])
    assert not scheduler._pd_drain_scheduler_idle()
    scheduler.request_lists.assert_called_once()


@pytest.mark.parametrize(
    "mode,options,supported",
    [
        ("prefill", {}, True),
        ("decode", {}, True),
        ("null", {}, False),
        ("decode", {"disaggregation_transfer_backend": "nixl"}, False),
        ("prefill", {"disaggregation_transfer_backend": "mori"}, False),
        ("prefill", {"tp_size": 2}, False),
        ("decode", {"tp_size": 2, "attn_cp_size": 2}, False),
        ("decode", {"pp_size": 2}, False),
        ("decode", {"dp_size": 2}, False),
        ("decode", {"nnodes": 2}, False),
        ("prefill", {"enable_pd_role_switch": True}, False),
        ("prefill", {"grpc_port": None}, False),
        ("prefill", {"admin_api_key": None}, False),
    ],
)
def test_pd_shutdown_capability_fails_closed(mode, options, supported):
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_context
    from sglang.srt.rust_server.config import supports_pd_shutdown_drain

    fields = {
        "disaggregation_mode": mode,
        "disaggregation_transfer_backend": "mooncake",
        "grpc_port": 30001,
        "admin_api_key": "admin",
        **options,
    }
    with (
        get_context().override_server_args(**fields),
        envs.SGLANG_ENABLE_NATIVE_SHUTDOWN_RPC.override(True),
        envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.override(True),
    ):
        assert supports_pd_shutdown_drain() is supported
        if supported:
            with envs.SGLANG_ENABLE_NATIVE_SHUTDOWN_RPC.override(False):
                assert not supports_pd_shutdown_drain()
            with envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.override(False):
                assert not supports_pd_shutdown_drain()


def test_pd_shutdown_waits_for_worker_cleanup_and_remembers_unproven_writes():
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.common.conn import CommonKVManager

    manager = SimpleNamespace(
        _shutdown_quiescence_lost=CommonKVManager._shutdown_quiescence_lost,
        _status_lock=threading.Lock(),
        _send_records=None,
    )
    for name in (
        "is_shutdown_quiescent",
        "mark_shutdown_unquiescent",
        "poison_deferred_ack_room",
        "update_status",
        "_pop_staging_outstanding",
        "_forget_sends",
    ):
        setattr(manager, name, partial(getattr(CommonKVManager, name), manager))
    manager.enable_deferred_decode_kv_release = True
    manager._staging_outstanding = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._deferred_ack_targets = {}
    manager.request_status = {}
    assert manager.is_shutdown_quiescent()
    for count in (1, 0):
        manager._staging_outstanding[7] = count
        assert not manager.is_shutdown_quiescent()
    manager._staging_outstanding.clear()
    assert manager.is_shutdown_quiescent()
    manager.poison_deferred_ack_room(7)
    manager.update_status(7, KVPoll.Bootstrapping)
    assert not manager._deferred_ack_poisoned_rooms
    assert not manager.is_shutdown_quiescent(), (
        "room reuse cannot prove an old write settled"
    )

    manager._shutdown_quiescence_lost = False
    manager._staging_outstanding[8] = 1
    manager.update_status(8, KVPoll.Bootstrapping)
    assert not manager._staging_outstanding
    assert not manager.is_shutdown_quiescent(), (
        "replacing an active room loses its drain proof"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
