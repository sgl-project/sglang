from asc_bench.cleanup import STRAGGLER_PATTERNS, kill_stragglers, wait_hbm_freed


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_passes_when_usage_returns_to_baseline():
    clock = Clock()
    samples = iter([{0: 5000}, {0: 120}])
    ok = wait_hbm_freed(
        lambda: next(samples),
        {0: 100},
        budget_mb=500,
        timeout_s=100,
        poll_s=1,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert ok is True
    assert clock.now == 1.0  # one dirty probe, one clean probe


def test_extra_kill_runs_once_then_success():
    clock = Clock()
    samples = iter([{0: 5000}, {0: 5000}, {0: 100}])
    kills = []

    def extra_kill():
        kills.append(1)

    ok = wait_hbm_freed(
        lambda: next(samples),
        {0: 100},
        budget_mb=100,
        timeout_s=100,
        poll_s=1,
        grace_s=0,
        extra_kill=extra_kill,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert ok is True
    assert len(kills) == 1


def test_timeout_returns_false_when_still_dirty():
    clock = Clock()
    kills = []

    def extra_kill():
        kills.append(1)

    ok = wait_hbm_freed(
        lambda: {0: 9000},
        {0: 100},
        budget_mb=100,
        timeout_s=10,
        poll_s=2,
        grace_s=0,
        extra_kill=extra_kill,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert ok is False
    assert len(kills) == 1
    assert clock.now >= 10


def test_no_probe_degrades_to_grace_wait():
    clock = Clock()
    ok = wait_hbm_freed(
        None,
        None,
        timeout_s=30,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert ok is True
    assert clock.now == 10.0


def test_kill_stragglers_invokes_pkill_per_pattern():
    calls = []

    class FakeResult:
        returncode = 0

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return FakeResult()

    kill_stragglers(run=fake_run)
    assert calls == [["pkill", "-9", "-f", p] for p in STRAGGLER_PATTERNS]


def test_kill_stragglers_ignores_missing_pkill():
    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("no pkill")

    kill_stragglers(run=fake_run)  # must not raise


def test_extra_kill_waits_for_grace_period():
    clock = Clock()
    kills = []

    def extra_kill():
        kills.append(clock.now)

    ok = wait_hbm_freed(
        lambda: {0: 9000},
        {0: 100},
        budget_mb=100,
        timeout_s=7,
        poll_s=1,
        grace_s=5,
        extra_kill=extra_kill,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert ok is False
    assert kills == [5.0]  # escalated once, only after the grace window


def test_grace_longer_than_timeout_never_escalates():
    clock = Clock()
    kills = []

    ok = wait_hbm_freed(
        lambda: {0: 9000},
        {0: 100},
        budget_mb=100,
        timeout_s=3,
        poll_s=1,
        grace_s=60,
        extra_kill=lambda: kills.append(1),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    assert ok is False
    assert kills == []


def test_kill_stragglers_scopes_to_session_when_given():
    calls = []

    class FakeResult:
        returncode = 0

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return FakeResult()

    kill_stragglers(session_id=4321, run=fake_run)
    assert calls == [["pkill", "-9", "-s", "4321"]]


def test_kill_stragglers_stays_session_scoped_when_session_kill_finds_nothing():
    # server already exited (pkill -s rc=1) but HBM still reclaiming:
    # the sweep must NOT fall through to a host-wide pkill -f by default.
    calls = []

    class FakeResult:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return FakeResult(1 if "-s" in cmd else 0)

    kill_stragglers(session_id=4321, run=fake_run)
    assert calls == [["pkill", "-9", "-s", "4321"]]


def test_kill_stragglers_hostwide_requires_explicit_opt_in():
    calls = []

    class FakeResult:
        def __init__(self, rc):
            self.returncode = rc

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return FakeResult(1 if "-s" in cmd else 0)

    kill_stragglers(session_id=4321, allow_hostwide=True, run=fake_run)
    assert calls[0] == ["pkill", "-9", "-s", "4321"]
    assert calls[1:] == [["pkill", "-9", "-f", p] for p in STRAGGLER_PATTERNS]
