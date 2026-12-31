"""Capture-local observations, with or without a service stage recorder."""

import sys
import threading
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[3]) + "/"


@lru_cache(maxsize=8)
def _paths(roots, producers):
    # Cache only path strings, never functions or bound methods.
    paths = [_ROOT + prefix for prefix in roots]
    for key in producers:
        path = key.partition("::")[0]
        if not path.startswith(roots):
            paths.append(_ROOT + path)
    return tuple(paths)


@contextmanager
def observe_returns(
    select,
    callback,
    *,
    producers=None,
    calls=None,
    operators=None,
    roots=("",),
    service=None,
):
    """Observe selected methods without replacing a profiler or stage recorder.

    Local events are per interpreter, not per thread. Ignore other threads
    and release all code objects and callbacks before giving back the tool ID.
    No observer means no evidence, so automatic swaps must refuse that capture.
    """
    if service is not None:
        # The service owns stage markers and may suppress repeated PY_START
        # events. Leave its tool untouched; arm only enrolled code locally.
        with service(select, callback, producers=producers, calls=calls) as active:
            if not active or not operators:
                yield active
            else:
                with observe_returns(None, None, operators=operators) as enrolled:
                    yield enrolled
        return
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
    begin = operators.begin if operators else None
    finish = operators.finish if operators else None
    single = None

    def start(code, offset):
        if threading.get_ident() != owner:
            return
        if code is single:
            begin(code, sys._getframe(1))
            return
        hit = selected.get(id(code))
        if hit is not None:
            if hit[3]:
                begin(code, sys._getframe(1))
            return
        if not code.co_filename.startswith(_ROOT):
            return
        key = f"{code.co_filename[len(_ROOT) :]}::{code.co_qualname}"
        producer = producers.get(key) if producers else None
        if producer is None and not select(key, code):
            return
        selected[id(code)] = (code, key, producer, False)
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
        if code is single:
            finish(sys._getframe(1), value)
            return
        _, key, producer, enrolled = selected[id(code)]
        if enrolled:
            finish(sys._getframe(1), value)
            if key is None:
                return
        if producer is None:
            callback(key, value)
            return
        caller = sys._getframe(1).f_back
        if caller is not None:
            parent = selected.get(id(caller.f_code))
            if parent is not None and parent[1] is not None and parent[2] is None:
                producer(parent[1], parent[0], caller.f_lasti, value)

    try:
        dispatch = start
        if operators:
            codes = operators.codes
            for code in codes:
                # A launcher may also be an observed forward. Keep both
                # callbacks and its local CALL events in that case.
                if select is not None and code.co_filename.startswith(_ROOT):
                    start(code, 0)
                hit = selected.get(id(code))
                if hit is None:
                    # A non-shared launcher needs no forward or producer
                    # dispatch. Only take this shortcut after selection.
                    if len(codes) == 1:
                        single = code
                    selected[id(code)] = (code, None, None, True)
                    events = mon.events.PY_RETURN
                    if select is None:
                        events |= mon.events.PY_START
                    mon.set_local_events(tid, code, events)
                else:
                    selected[id(code)] = (code, hit[1], hit[2], True)
            if operators.probe and select is not None:
                dispatch = operators.probe.make_start(
                    _paths(roots, tuple(producers or ())), codes, start
                )
        mon.register_callback(tid, mon.events.PY_START, dispatch)
        mon.register_callback(tid, mon.events.PY_RETURN, on_return)
        mon.register_callback(tid, mon.events.CALL, on_call)
        if select is not None:
            mon.set_events(tid, mon.events.PY_START)
        yield True
    finally:
        mon.set_events(tid, 0)
        if operators:
            operators.clear()
        for code, _, _, _ in selected.values():
            mon.set_local_events(tid, code, 0)
        for event in (mon.events.PY_START, mon.events.PY_RETURN, mon.events.CALL):
            mon.register_callback(tid, event, None)
        mon.free_tool_id(tid)
