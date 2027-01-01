"""The Python side of the Rust server's SIGTERM drain: the main process relays
SIGTERM to the listener-hosting schedulers and waits for the schedulers with
Python mode's bound; the listener's scheduler drains on SIGTERM and stops the
schedulers once its drain completed, with attention DP once every DP
listener closed."""

import ctypes
import os
import signal

import pytest

from sglang.srt.managers.io_struct import ShutdownReq
from sglang.srt.managers.scheduler_components.dp_attn import DRAIN_STATE_NO_LISTENER
from sglang.srt.runtime_context import (
    create_context,
    use_context,
)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
