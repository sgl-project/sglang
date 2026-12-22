"""Capture-local forward observations for the standalone graph API."""

import sys
import threading
from contextlib import contextmanager
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[3]) + "/"


@contextmanager
def observe_returns(select, callback, *, producers=None, calls=None):
    """Observe selected methods without replacing a profiler or stage recorder.

    Local events are per interpreter, not per thread. Ignore other threads
    and release all code objects and callbacks before giving back the tool ID.
    No observer means no evidence, so automatic swaps must refuse that capture.
    """
    mon = getattr(sys, "monitoring", None)
    if mon is None:
        yield False
        return
    # 3 and 4 are the two IDs not reserved for debugger, coverage, profiler
    # or optimizer. Do not disarm another tool to make room.
    for tid in (3, 4):
        try:
            mon.use_tool_id(tid, "sglang.graph.forward")
        except ValueError:
            continue
        break
    else:
        yield False
        return

    owner = threading.get_ident()
    selected = {}
    handlers = {}

    def start(code, offset):
        if threading.get_ident() != owner or id(code) in selected:
            return
        if not code.co_filename.startswith(_ROOT):
            return
        key = f"{code.co_filename[len(_ROOT) :]}::{code.co_qualname}"
        producer = producers.get(key) if producers else None
        if producer is None and not select(key, code):
            return
        selected[id(code)] = (code, key, producer)
        events = mon.events.PY_RETURN
        if calls is not None and producer is None:
            for pos, handler in calls(key, code).items():
                handlers[id(code), pos] = handler
                events |= mon.events.CALL
        mon.set_local_events(tid, code, events)

    def on_call(code, offset, fn, arg):
        if threading.get_ident() == owner:
            if (handler := handlers.get((id(code), offset))) is not None:
                handler(fn, arg)

    def on_return(code, offset, value):
        if threading.get_ident() != owner:
            return
        _, key, producer = selected[id(code)]
        if producer is None:
            callback(key, value)
            return
        caller = sys._getframe(1).f_back
        if caller is not None:
            parent = selected.get(id(caller.f_code))
            if parent is not None and parent[2] is None:
                producer(parent[1], parent[0], caller.f_lasti, value)

    try:
        mon.register_callback(tid, mon.events.PY_START, start)
        mon.register_callback(tid, mon.events.PY_RETURN, on_return)
        mon.register_callback(tid, mon.events.CALL, on_call)
        mon.set_events(tid, mon.events.PY_START)
        yield True
    finally:
        mon.set_events(tid, 0)
        for code, _, _ in selected.values():
            mon.set_local_events(tid, code, 0)
        for event in (mon.events.PY_START, mon.events.PY_RETURN, mon.events.CALL):
            mon.register_callback(tid, event, None)
        mon.free_tool_id(tid)
