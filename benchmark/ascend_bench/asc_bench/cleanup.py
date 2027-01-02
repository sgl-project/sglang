"""Post-run hard gate: verify HBM is actually freed before the next cell.

Inference engines routinely leave orphaned workers holding tens of GB of
HBM after their parent is killed; without this gate the next cell fails
with a phantom OOM and pollutes the whole sweep.
"""

from __future__ import annotations

import subprocess
import time
from typing import Any, Callable, Iterable

# probe() -> {device: used_mb} | None
Probe = Callable[[], dict[int, int] | None]
Sleep = Callable[[float], None]

DEFAULT_BUDGET_MB = 500
DEFAULT_TIMEOUT_S = 240
DEFAULT_POLL_S = 5.0
DEFAULT_GRACE_S = 30.0


def wait_hbm_freed(
    probe: Probe | None,
    baseline: dict[int, int] | None,
    *,
    budget_mb: int = DEFAULT_BUDGET_MB,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    poll_s: float = DEFAULT_POLL_S,
    grace_s: float = DEFAULT_GRACE_S,
    extra_kill: Callable[[], None] | None = None,
    log: Callable[[str], None] = lambda _msg: None,
    sleep: Sleep = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> bool:
    """Wait until per-device HBM usage is back near the pre-run baseline.

    Returns True when freed (or when no probe exists — degraded mode waits
    a short grace period and trusts the process-group kill).

    ``extra_kill`` (straggler sweep) is only invoked once the usage has been
    above budget for ``grace_s`` — right after SIGTERM/SIGKILL the driver is
    still reclaiming memory, and an immediate sweep would fire on a healthy
    node.  It runs at most once; polling continues until the deadline.
    Returning False means the node is still dirty and the caller must flag
    the cell.
    """
    if probe is None:
        log("hbm probe unavailable; degraded mode — fixed grace wait")
        sleep(min(10.0, timeout_s))
        return True

    baseline = baseline or {}
    start = monotonic()
    deadline = start + timeout_s
    escalate_at = min(deadline, start + max(0.0, grace_s))
    killed_stragglers = False
    while monotonic() < deadline:
        usage = probe()
        if usage is not None:
            dirty = {
                dev: used
                for dev, used in usage.items()
                if used > baseline.get(dev, 0) + budget_mb
            }
            if not dirty:
                return True
            log(f"hbm still above baseline: {dirty}")
        if (
            not killed_stragglers
            and extra_kill is not None
            and monotonic() >= escalate_at
        ):
            log("invoking straggler kill and re-probing")
            extra_kill()
            killed_stragglers = True
        sleep(poll_s)
    return False


STRAGGLER_PATTERNS = (
    "sglang::",  # engine workers: sglang::scheduler / detokenizer / ...
    # server main; the char class keeps this pattern from matching any
    # plain-text occurrence (the pkill self-match trap)
    "sglang[.]launch_server",
)


def kill_stragglers(
    patterns: Iterable[str] = STRAGGLER_PATTERNS,
    *,
    session_id: int | None = None,
    allow_hostwide: bool = False,
    run: Callable[..., Any] = subprocess.run,
    log: Callable[[str], None] = lambda _msg: None,
) -> None:
    """Best-effort SIGKILL sweep for engine processes that survived the
    process-group kill (orphaned workers keep holding HBM).

    When ``session_id`` is given (the server was started in its own session,
    so its sid equals its pid), only processes in that session are killed.
    A host-wide ``pkill -f`` sweep is never a silent fallback: if the
    session-scoped attempt finds nothing (e.g. the server already exited
    while HBM is still being reclaimed), the sweep stops instead of risking
    unrelated SGLang jobs on a shared host.  Host-wide cleanup happens only
    when the caller explicitly opts in via ``allow_hostwide=True`` (the
    ``run.hbm_hostwide_kill`` config knob).  Silently no-ops where pkill is
    unavailable (e.g. Windows dev hosts).
    """
    if session_id is not None:
        try:
            proc = run(
                ["pkill", "-9", "-s", str(session_id)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            proc = None
        if proc is not None and proc.returncode == 0:
            log(f"pkill -9 -s {session_id} killed straggler(s) in the server session")
            return
        if not allow_hostwide:
            log(
                f"session-scoped kill for {session_id} found nothing; "
                "skipping host-wide sweep (set run.hbm_hostwide_kill to opt in)"
            )
            return

    for pattern in patterns:
        try:
            proc = run(
                ["pkill", "-9", "-f", pattern],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            log(f"pkill -9 -f {pattern!r} killed straggler(s)")
