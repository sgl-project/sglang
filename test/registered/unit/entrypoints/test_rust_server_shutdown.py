"""The Python side of the Rust server's SIGTERM drain: the main process relays
SIGTERM to the listener-hosting schedulers and waits for the schedulers with
Python mode's bound; the listener's scheduler drains on SIGTERM and stops the
schedulers once its drain completed, with attention DP once every DP
listener closed."""

import contextlib
import ctypes
import multiprocessing as mp
import multiprocessing.connection
import os
import signal
import threading
import time
import uuid

import pytest

from sglang.srt.entrypoints import engine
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
        self.read_fd, self.write_fd = os.pipe()
        os.set_blocking(self.read_fd, False)
        os.set_blocking(self.write_fd, False)

    def recv_requests(self, limit):
        return []

    def drain_complete(self):
        return self.complete

    def begin_drain(self, force=False):
        self.drains.append(force)

    def drain_state(self):
        state = DRAIN_DRAINING if self.drains else 0
        if any(self.drains):
            state |= DRAIN_FORCE_REQUESTED
        return state | (DRAIN_CLOSED if self.closed else 0)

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


def _shutdown_name():
    return f"test_rust_shutdown_{os.getpid()}_{uuid.uuid4().hex}"


def _exits_with(delay, code):
    if delay > 0:
        time.sleep(delay)
    os._exit(code)


def _exits_zero_on_sigterm(ready):
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    ready.set()
    done.wait(30)
    os._exit(0)


def _wedged_child(ready):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    time.sleep(60)


def test_drain_wait_clean_all_zero_and_sigterm_straggler(restore_sigterm, monkeypatch):
    """All-zero exits and SIGTERM-bounded straggler kills return cleanly."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 1)
    ctx = mp.get_context("fork")

    clean_procs = [ctx.Process(target=_exits_with, args=(0.05, 0)) for _ in range(2)]
    for proc in clean_procs:
        proc.start()
    try:
        drain = rust_shutdown.RustServerSigtermDrain(
            clean_procs, [clean_procs[0]], None, _shutdown_name()
        )
        drain.wait()
        assert [proc.exitcode for proc in clean_procs] == [0, 0]
    finally:
        for proc in clean_procs:
            if proc.exitcode is None:
                proc.kill()
            proc.join()

    clean_ready, wedged_ready = ctx.Event(), ctx.Event()
    clean = ctx.Process(target=_exits_zero_on_sigterm, args=(clean_ready,))
    wedged = ctx.Process(target=_wedged_child, args=(wedged_ready,))
    clean.start()
    wedged.start()
    try:
        assert clean_ready.wait(30) and wedged_ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [clean, wedged], [clean], None, _shutdown_name()
        )
        drain.install()
        os.kill(os.getpid(), signal.SIGTERM)
        drain.wait()
        assert (clean.exitcode, wedged.exitcode) == (0, -signal.SIGKILL)
    finally:
        for proc in (clean, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


def test_drain_wait_clean_gang_shutdown_straggler_returns_zero(monkeypatch):
    """Without SIGTERM, a clean peer exit (with no crashed peer) bounds and
    SIGKILLs wedged stragglers and still returns cleanly."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 1)
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    clean = ctx.Process(target=_exits_with, args=(0.05, 0))
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    clean.start()
    wedged.start()
    try:
        assert ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [clean, wedged], [clean], None, _shutdown_name()
        )
        drain.wait()
        assert (clean.exitcode, wedged.exitcode) == (0, -signal.SIGKILL)
    finally:
        for proc in (clean, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


def test_drain_wait_crash_early_return_and_loop_exit_raise(monkeypatch):
    """A non-zero scheduler exit raises RuntimeError on both the deadline
    early-return path (wedged sibling killed) and the normal loop-exit path."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 1)
    ctx = mp.get_context("fork")

    # Early-return path after deadline straggler kill.
    ready = ctx.Event()
    crashed = ctx.Process(target=_exits_with, args=(0.05, 1))
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    crashed.start()
    wedged.start()
    try:
        assert ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [crashed, wedged], [crashed], None, _shutdown_name()
        )
        with pytest.raises(RuntimeError, match=f"pid={crashed.pid} exitcode=1"):
            drain.wait()
        assert (crashed.exitcode, wedged.exitcode) == (1, -signal.SIGKILL)
    finally:
        for proc in (crashed, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()

    # Normal loop-exit path (all schedulers exited before deadline).
    solo = ctx.Process(target=_exits_with, args=(0.05, 1))
    solo.start()
    try:
        drain = rust_shutdown.RustServerSigtermDrain(
            [solo], [solo], None, _shutdown_name()
        )
        with pytest.raises(RuntimeError, match=f"pid={solo.pid} exitcode=1"):
            drain.wait()
    finally:
        if solo.exitcode is None:
            solo.kill()
        solo.join()


@pytest.mark.parametrize("order", ["simultaneous", "clean_first"])
def test_drain_wait_crash_racing_clean_peer_exit_still_raises(monkeypatch, order):
    """A peer exiting 0 must never mask another scheduler's non-zero crash."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 2)
    ctx = mp.get_context("fork")
    if order == "simultaneous":
        clean = ctx.Process(target=_exits_with, args=(0.0, 0))
        crashed = ctx.Process(target=_exits_with, args=(0.0, 1))
        clean.start()
        crashed.start()
        clean.join(10)
        crashed.join(10)
    else:
        clean = ctx.Process(target=_exits_with, args=(0.05, 0))
        crashed = ctx.Process(target=_exits_with, args=(0.35, 1))
        clean.start()
        crashed.start()
    try:
        drain = rust_shutdown.RustServerSigtermDrain(
            [clean, crashed], [clean], None, _shutdown_name()
        )
        with pytest.raises(RuntimeError, match=f"pid={crashed.pid} exitcode=1"):
            drain.wait()
        assert (clean.exitcode, crashed.exitcode) == (0, 1)
    finally:
        for proc in (clean, crashed):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


@pytest.mark.parametrize("crash_code", [1, -signal.SIGKILL])
def test_drain_wait_latches_crash_before_later_sigterm(monkeypatch, crash_code):
    """A scheduler crash observed before SIGTERM (both +1, which would be
    suppressed after SIGTERM, and -SIGKILL) stays latched and raises even when
    SIGTERM arrives before wait() finishes."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 1.5)
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    crashed = (
        ctx.Process(target=_sigkills_self, args=(0.3,))
        if crash_code == -signal.SIGKILL
        else ctx.Process(target=_exits_with, args=(0.3, crash_code))
    )
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    crashed.start()
    wedged.start()
    timer = None
    try:
        assert ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [crashed, wedged], [wedged], None, _shutdown_name()
        )
        timer = threading.Timer(0.8, drain._on_sigterm)
        timer.start()
        with pytest.raises(
            RuntimeError, match=f"pid={crashed.pid} exitcode={crash_code}"
        ):
            drain.wait()
        assert drain._sigterm_received
        assert (crashed.exitcode, wedged.exitcode) == (
            crash_code,
            -signal.SIGKILL,
        )
    finally:
        if timer is not None:
            timer.cancel()
        for proc in (crashed, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


@pytest.mark.parametrize("crash_code", [1, -signal.SIGKILL])
def test_drain_wait_latches_crash_after_clean_peer_before_later_sigterm(
    monkeypatch, crash_code
):
    """Even if a clean peer exit already set the deadline, a sibling crashing
    before SIGTERM (+1 or -SIGKILL) is latched and still raises if SIGTERM
    arrives afterward."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 1.5)
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    clean = ctx.Process(target=_exits_with, args=(0.05, 0))
    crashed = (
        ctx.Process(target=_sigkills_self, args=(0.25,))
        if crash_code == -signal.SIGKILL
        else ctx.Process(target=_exits_with, args=(0.25, crash_code))
    )
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    clean.start()
    crashed.start()
    wedged.start()
    timer = None
    try:
        assert ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [clean, crashed, wedged], [wedged], None, _shutdown_name()
        )
        timer = threading.Timer(0.7, drain._on_sigterm)
        timer.start()
        with pytest.raises(
            RuntimeError, match=f"pid={crashed.pid} exitcode={crash_code}"
        ):
            drain.wait()
        assert drain._sigterm_received
    finally:
        if timer is not None:
            timer.cancel()
        for proc in (clean, crashed, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


def test_drain_wait_post_sigterm_fatal_signal_raises_while_drain_and_deadline_kill_pass(
    monkeypatch,
):
    """After SIGTERM, a fatal signal such as SIGKILL on a scheduler (not sent by
    our own deadline) raises RuntimeError, while drain exits (+1/-SIGTERM) and
    our own deadline SIGKILL on a wedged straggler return cleanly."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 1)
    ctx = mp.get_context("fork")

    # Case 1: post-SIGTERM external SIGKILL raises even with a wedged sibling.
    ready = ctx.Event()
    killed = ctx.Process(target=_sigkills_self, args=(0.05,))
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    killed.start()
    wedged.start()
    try:
        assert ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [killed, wedged], [wedged], None, _shutdown_name()
        )
        drain._on_sigterm()
        with pytest.raises(
            RuntimeError, match=f"pid={killed.pid} exitcode={-signal.SIGKILL}"
        ):
            drain.wait()
    finally:
        for proc in (killed, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()

    # Case 2: post-SIGTERM drain exit (+1) plus own deadline SIGKILL on a wedged
    # straggler returns cleanly without raising.
    ready2 = ctx.Event()
    exited_one = ctx.Process(target=_exits_with, args=(0.05, 1))
    straggler = ctx.Process(target=_wedged_child, args=(ready2,))
    exited_one.start()
    straggler.start()
    try:
        assert ready2.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [exited_one, straggler], [straggler], None, _shutdown_name()
        )
        drain._on_sigterm()
        drain.wait()
        assert (exited_one.exitcode, straggler.exitcode) == (1, -signal.SIGKILL)
    finally:
        for proc in (exited_one, straggler):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


def test_drain_wait_latches_positive_exit_when_sigterm_fires_during_crash_log(
    monkeypatch,
):
    """A positive (+1) pre-SIGTERM exit (which would be suppressed after SIGTERM)
    stays latched even when SIGTERM arrives while logging 'Scheduler crashed'."""
    monkeypatch.setattr(rust_shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 0.5)
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    crashed = ctx.Process(target=_exits_with, args=(0.05, 1))
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    crashed.start()
    wedged.start()
    orig_warn = rust_shutdown.logger.warning
    try:
        assert ready.wait(30)
        drain = rust_shutdown.RustServerSigtermDrain(
            [crashed, wedged], [wedged], None, _shutdown_name()
        )

        def _sigterm_on_crash_log(msg, *args, **kwargs):
            if "Scheduler crashed" in str(msg):
                drain._on_sigterm()
            orig_warn(msg, *args, **kwargs)

        monkeypatch.setattr(rust_shutdown.logger, "warning", _sigterm_on_crash_log)
        with pytest.raises(RuntimeError, match=f"pid={crashed.pid} exitcode=1"):
            drain.wait()
        assert drain._sigterm_received
        assert (crashed.exitcode, wedged.exitcode) == (1, -signal.SIGKILL)
    finally:
        for proc in (crashed, wedged):
            if proc.exitcode is None:
                proc.kill()
            proc.join()


def _sigkills_self(delay):
    if delay > 0:
        time.sleep(delay)
    os.kill(os.getpid(), signal.SIGKILL)


def test_wait_for_scheduler_procs_sigkilled_child_with_wedged_sibling():
    """A SIGKILLed child (no SIGQUIT) raises within a bounded time even when an
    earlier sibling in the list is wedged forever, letting caller cleanup reap
    the wedged sibling."""
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    crashed = ctx.Process(target=_sigkills_self, args=(0.05,))
    wedged.start()
    crashed.start()
    flag = engine._SigtermFlag()
    try:
        assert ready.wait(30)
        start = time.monotonic()
        with pytest.raises(
            RuntimeError, match=f"pid={crashed.pid} exitcode={-signal.SIGKILL}"
        ):
            engine._wait_for_scheduler_procs([wedged, crashed], sigterm_received=flag)
        assert time.monotonic() - start < 3.0
        assert wedged.is_alive()
    finally:
        for proc in (wedged, crashed):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)
    assert not wedged.is_alive()
    assert wedged.exitcode == -signal.SIGKILL


def test_wait_for_scheduler_procs_latches_crash_before_later_sigterm():
    """Once a non-zero exit is observed before SIGTERM, a subsequent SIGTERM
    must not erase the latched failure."""
    ctx = mp.get_context("fork")
    crashed = ctx.Process(target=_exits_with, args=(0.05, 1))
    crashed.start()
    flag = engine._SigtermFlag()

    class _SigtermOnStopWatchdog:
        def start(self):
            pass

        def stop(self):
            flag.set()

    try:
        with pytest.raises(RuntimeError, match=f"pid={crashed.pid} exitcode=1"):
            engine._wait_for_scheduler_procs(
                [crashed], sigterm_received=flag, watchdog=_SigtermOnStopWatchdog()
            )
        assert flag.received
    finally:
        if crashed.is_alive():
            crashed.kill()
        crashed.join(timeout=5)


def _sigterms_self(delay):
    if delay > 0:
        time.sleep(delay)
    os.kill(os.getpid(), signal.SIGTERM)


def test_wait_for_scheduler_procs_sigterm_before_drain_exits_returns():
    """When SIGTERM is already recorded, drain-looking exits (0, positive codes,
    and -SIGTERM) join all children and return cleanly."""
    ctx = mp.get_context("fork")
    exited_one = ctx.Process(target=_exits_with, args=(0.05, 1))
    termed = ctx.Process(target=_sigterms_self, args=(0.05,))
    flag = engine._SigtermFlag()
    flag.set()
    exited_one.start()
    termed.start()
    try:
        engine._wait_for_scheduler_procs([exited_one, termed], sigterm_received=flag)
        assert (exited_one.exitcode, termed.exitcode) == (1, -signal.SIGTERM)
    finally:
        for proc in (exited_one, termed):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)


def test_wait_for_scheduler_procs_sigterm_followed_by_sigkill_raises():
    """After SIGTERM, a fatal signal such as SIGKILL still raises promptly
    instead of waiting forever on a wedged sibling."""
    ctx = mp.get_context("fork")
    ready = ctx.Event()
    wedged = ctx.Process(target=_wedged_child, args=(ready,))
    killed = ctx.Process(target=_sigkills_self, args=(0.05,))
    flag = engine._SigtermFlag()
    flag.set()
    wedged.start()
    killed.start()
    try:
        assert ready.wait(30)
        start = time.monotonic()
        with pytest.raises(
            RuntimeError, match=f"pid={killed.pid} exitcode={-signal.SIGKILL}"
        ):
            engine._wait_for_scheduler_procs([wedged, killed], sigterm_received=flag)
        assert time.monotonic() - start < 3.0
        assert wedged.is_alive()
    finally:
        for proc in (wedged, killed):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)


@pytest.mark.parametrize(
    "exitcodes,should_raise",
    [
        ([0, 0], False),
        ([0, 1], True),
    ],
)
def test_wait_for_scheduler_procs_clean_and_mixed_peer_exits(exitcodes, should_raise):
    """All-zero exits return cleanly; a clean peer exit never masks a crash."""
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_exits_with, args=(0.05, code)) for code in exitcodes]
    for proc in procs:
        proc.start()
    flag = engine._SigtermFlag()
    try:
        if should_raise:
            with pytest.raises(RuntimeError, match="Scheduler process exited non-zero"):
                engine._wait_for_scheduler_procs(procs, sigterm_received=flag)
        else:
            engine._wait_for_scheduler_procs(procs, sigterm_received=flag)
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)


def _closes_sentinel_and_stays_alive(ready, release):
    os.closerange(3, 1 << 16)
    ready.set()
    release.wait(60)
    os._exit(0)


def test_wait_for_scheduler_procs_unreapable_ready_sentinel_does_not_block_peer_crash():
    """A child whose sentinel closed before it is reapable must never block
    waitpid(pid, 0) or delay reporting a peer crash."""
    ctx = mp.get_context("fork")
    ready, release = ctx.Event(), ctx.Event()
    unreapable = ctx.Process(
        target=_closes_sentinel_and_stays_alive, args=(ready, release)
    )
    crashed = ctx.Process(target=_sigkills_self, args=(0.15,))
    unreapable.start()
    crashed.start()
    flag = engine._SigtermFlag()
    try:
        assert ready.wait(30)
        start = time.monotonic()
        with pytest.raises(
            RuntimeError, match=f"pid={crashed.pid} exitcode={-signal.SIGKILL}"
        ):
            engine._wait_for_scheduler_procs(
                [unreapable, crashed], sigterm_received=flag
            )
        assert time.monotonic() - start < 3.0
        assert unreapable.is_alive()
    finally:
        release.set()
        for proc in (unreapable, crashed):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)


def test_wait_for_scheduler_procs_sigterm_during_scan_suppresses_later_nonzero_exit(
    monkeypatch,
):
    """SIGTERM arriving while logging an earlier clean exit in the same scan
    is sampled fresh before observing a later child's non-zero exit."""
    ctx = mp.get_context("fork")
    clean = ctx.Process(target=_exits_with, args=(0.0, 0))
    later_nonzero = ctx.Process(target=_exits_with, args=(0.0, 1))
    clean.start()
    later_nonzero.start()
    flag = engine._SigtermFlag()
    orig_info = engine.logger.info

    def _info_triggers_sigterm(msg, *args, **kwargs):
        flag.set()
        orig_info(msg, *args, **kwargs)

    monkeypatch.setattr(engine.logger, "info", _info_triggers_sigterm)
    try:
        # Ensure both children have exited before the single scan starts.
        assert multiprocessing.connection.wait([clean.sentinel], timeout=10)
        assert multiprocessing.connection.wait([later_nonzero.sentinel], timeout=10)
        while clean.is_alive() or later_nonzero.is_alive():
            time.sleep(0.01)
        engine._wait_for_scheduler_procs(
            [clean, later_nonzero], sigterm_received=flag
        )
        assert flag.received
    finally:
        for proc in (clean, later_nonzero):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=5)


def test_subprocess_watchdog_ignore_exits_narrows_post_sigterm_suppression(monkeypatch):
    """SubprocessWatchdog suppresses SIGQUIT on drain-looking exits (-SIGTERM,
    positive codes) after SIGTERM without exiting its monitor loop, handles
    exitcode=None safely, and still sends SIGQUIT immediately on fatal signals
    such as SIGKILL even after SIGTERM."""
    from sglang.srt.utils import watchdog as watchdog_mod

    class _FakeProc:
        def __init__(self, pid, exitcode, alive=False):
            self.pid = pid
            self.exitcode = exitcode
            self._alive = alive

        def is_alive(self):
            return self._alive

    sent = []
    monkeypatch.setattr(
        watchdog_mod.os, "kill", lambda pid, sig: sent.append((pid, sig))
    )

    def _pred(flag):
        return lambda code: flag.received and watchdog_mod.is_expected_drain_exit(code)

    # Case 1: flag flips to True during error logging for -SIGTERM -> no SIGQUIT,
    # and _check_processes returns False so the monitor loop stays alive.
    flag = engine._SigtermFlag()
    orig_error = watchdog_mod.logger.error

    def _flip_during_log(msg, *args, **kwargs):
        flag.set()
        orig_error(msg, *args, **kwargs)

    monkeypatch.setattr(watchdog_mod.logger, "error", _flip_during_log)
    wd_suppressed = watchdog_mod.SubprocessWatchdog(
        [_FakeProc(12345, -signal.SIGTERM), _FakeProc(12346, None)],
        ["scheduler_0", "scheduler_1"],
        ignore_exits=_pred(flag),
    )
    assert wd_suppressed._check_processes() is False
    assert flag.received
    assert sent == []

    # Case 2: after SIGTERM, a suppressed drain exit followed by a sibling dying
    # with -SIGKILL must still trigger SIGQUIT.
    monkeypatch.setattr(watchdog_mod.logger, "error", orig_error)
    wd_post_term_crash = watchdog_mod.SubprocessWatchdog(
        [_FakeProc(12345, -signal.SIGTERM), _FakeProc(12346, -signal.SIGKILL)],
        ["scheduler_0", "scheduler_1"],
        ignore_exits=_pred(flag),
    )
    assert wd_post_term_crash._check_processes() is True
    assert sent == [(os.getpid(), signal.SIGQUIT)]

    # Case 3: flag remains False -> sends SIGQUIT on -SIGTERM as before.
    sent.clear()
    unset = engine._SigtermFlag()
    wd_crash = watchdog_mod.SubprocessWatchdog(
        [_FakeProc(12345, -signal.SIGTERM)],
        ["scheduler_0"],
        ignore_exits=_pred(unset),
    )
    assert wd_crash._check_processes() is True
    assert sent == [(os.getpid(), signal.SIGQUIT)]


def test_follower_sigterm_handler_wiring_suppresses_nonzero_exit(
    restore_sigterm, monkeypatch
):
    """End-to-end check of the real follower SIGTERM wiring: delivering SIGTERM
    through _install_follower_sigterm_handler -> _block_until_follower_schedulers_exit
    -> _make_block_until_scheduler_exits suppresses raising on a non-zero child
    exit."""

    @contextlib.contextmanager
    def _noop_sidecar(_node_hosts_listener):
        yield

    monkeypatch.setattr(engine, "rust_server_sidecar", _noop_sidecar)
    ctx = mp.get_context("fork")

    calls = []
    flag = engine._install_follower_sigterm_handler(
        lambda signum, _frame: calls.append(signum)
    )
    os.kill(os.getpid(), signal.SIGTERM)
    assert calls == [signal.SIGTERM]
    assert flag.received

    crashed = ctx.Process(target=_exits_with, args=(0.05, 1))
    crashed.start()
    try:
        result = engine.SchedulerInitResult(
            scheduler_infos=[],
            block_until_scheduler_exits=engine._make_block_until_scheduler_exits(
                [crashed], prelaunch_dp_schedulers=False
            ),
            scheduler_procs=[crashed],
            rust_listener_procs=[],
        )
        engine._block_until_follower_schedulers_exit(
            result,
            [crashed],
            _shutdown_name(),
            False,
            sigterm_received=flag,
        )
        assert crashed.exitcode == 1
    finally:
        if crashed.is_alive():
            crashed.kill()
        crashed.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
