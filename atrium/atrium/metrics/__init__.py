"""atrium metrics: near-zero-overhead recording of what the KV-cache system does, for debugging, finding
bottlenecks and showing it.

Knobs (environment):
    ATRIUM_METRICS        0 off (default: every hook site is one ``is not None`` check), 1 counters + 1 s capacity
                          snapshots + one record per request (+ decisions, stage times, sampled eviction rows), 2 + one
                          record per transfer, planned move and lockstep step
    ATRIUM_METRICS_DIR    run directory (every process writes ``<host>-<pid>.atm`` into it; default ./atrium_metrics)
    ATRIUM_METRICS_PROC   process name in the run (default: the program name; hooks set e.g. "service", "sim")
    ATRIUM_METRICS_CENSUS_S   seconds between content censuses of the directory (default 1)

Use from instrumented code::

    from atrium import metrics
    rec = metrics.get()          # None when off: guard every hook site with `if rec is not None`

Offline: each process's ``.atm`` file is read with ``codec.read_chunks``.
"""
import atexit
import os
import threading

from . import schema
from .recorder import Recorder

__all__ = ["Recorder", "get", "start", "stop", "level", "schema"]

_rec = None
_auto_checked = False
_lock = threading.Lock()


def level():
    """The configured level (ATRIUM_METRICS), 0 when unset or invalid."""
    try:
        return max(0, int(os.environ.get("ATRIUM_METRICS", "0") or 0))
    except ValueError:
        return 0


def get():
    """The process recorder, started from the environment on first use; None when metrics are off."""
    global _auto_checked
    if _rec is not None or _auto_checked:
        return _rec
    with _lock:
        if not _auto_checked:
            _auto_checked = True
            lv = level()
            if lv > 0 and _rec is None:
                start(lv)
    return _rec


def start(level=1, out_dir=None, proc=None, role="", clock="mono", interval=1.0, meta=None, start_thread=True):
    """Start (or replace) the process recorder explicitly."""
    global _rec, _auto_checked
    if _rec is not None:
        stop()
    _auto_checked = True
    if not level:
        return None
    _rec = Recorder(level, out_dir, proc, role, clock, interval, meta, start_thread=start_thread)
    return _rec


def stop():
    """Flush and close the process recorder (also runs at exit)."""
    global _rec
    rec, _rec = _rec, None
    if rec is not None:
        rec.close()


def _reset_after_fork():
    # a forked child must not write into its parent's file with the parent's (dead) flusher thread
    global _rec, _auto_checked
    _rec = None
    _auto_checked = False


atexit.register(stop)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)
