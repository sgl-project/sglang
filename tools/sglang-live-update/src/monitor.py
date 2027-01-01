"""Process-local observation hooks. Importing them must leave monitoring disarmed."""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import os
import sys
import threading
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from types import CodeType, FrameType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sglang.srt.live_update.lifecycle import ProcessRole, Stage

    from .records import StageRecord

    EditWatch = tuple[CodeType, CodeType | Stage | None]


class Monitor(Protocol):
    """Record one process from startup through warmup, then scope later probes."""

    def arm(
        self, out_dir: str, *, base_digest: str = "", capability_epoch: str = ""
    ) -> None:
        """Arm before scheduler construction. An empty out_dir keeps records in memory."""
        ...

    def bind_process(self, role: ProcessRole, rank: int = 0) -> None:
        """Bind the armed recorder to its role and rank before sealing warmup."""
        ...

    def enter_serving(self) -> None:
        """Switch HTTP and detokenizer processes from BOOT to SERVE before warmup."""
        ...

    def finish_warmup(self) -> bool:
        """Seal and flush startup evidence. Return False if coverage is incomplete."""
        ...

    def capture_scope(self, stage: Stage | None = None) -> AbstractContextManager[None]:
        """Record a rebuild under the given stage, defaulting to graph capture when None.

        Keep enclosing resource owners visible to nested calls and restore the
        previous scope even if the rebuild raises.
        """
        ...

    def watch_edits(
        self,
        changes: Iterable[EditWatch],
        restore: bool = False,
    ) -> tuple[EditWatch, ...]:
        """Watch the first call to previously unobserved code after warmup.

        Each pair identifies a symbol by its code object and supplies a probe
        target, a recorded stage or None to clear it. Pass the returned pairs
        back with restore=True to undo the subscriptions.
        """
        ...

    def snapshot(self) -> StageRecord | None:
        """Read current evidence without sealing warmup. Return None before arm()."""
        ...

    def serving_snapshot(self) -> StageRecord:
        """Seal warmup if needed and include symbols pinned by suspended frames.

        Call on the owner thread after draining requests. Requires an armed monitor.
        """
        ...

    def coverage_lost(self) -> bool:
        """Report a monitoring gap or an outstanding scope that can still add evidence."""
        ...

    def disarm(self) -> None:
        """Remove probes and flush the record with a gap because observation stopped."""
        ...


_STATE: _RecorderState | None = None


class _RecorderState:
    def __init__(self, out_dir: str, *, base_digest: str, capability_epoch: str):
        import sglang
        from sglang.srt.live_update import lifecycle

        self.lifecycle = lifecycle
        # Nested calls also contribute to artifacts being built by outer scopes.
        stage = lifecycle.Stage
        self.resource_owners = (
            stage.WEIGHTS,
            stage.POOLS,
            stage.BACKENDS,
            stage.GRAPHS,
        )
        self.scopes: contextvars.ContextVar[tuple[Stage, ...]] = contextvars.ContextVar(
            "live_update_scopes", default=()
        )
        self.root = str(Path(sglang.__file__).parent) + os.sep
        self.root_len = len(self.root)
        self.out_dir = out_dir
        self.base_digest = base_digest
        self.capability_epoch = capability_epoch
        self.lock = threading.RLock()
        self.sealed = False
        self.gap = False
        self.startup = True
        self.serving = False
        self.rank = 0
        self.epoch = 0
        self.role: ProcessRole | None = None
        self.tool_id: int | None = None
        # Local monitoring is per object, even for equal code after a swap.
        self.armed = True
        self.pending: dict[str, CodeType] = {}
        self.local_hits: dict[str, Stage] = {}
        self.marker_codes: dict[int, CodeType] = {}
        self.frames: dict[FrameType, contextvars.Token] = {}
        self.active: list[Stage] = []
        self.completed: set[Stage] = set()
        self.functions: dict[str, dict[Stage, tuple[str, ...]]] = {}

    def _stages(self) -> tuple[Stage, ...]:
        stack = self.scopes.get()
        if stack:
            # Nested helpers can also construct their parent's resources.
            outer = (stage for stage in stack[:-1] if stage in self.resource_owners)
            return tuple(dict.fromkeys((stack[-1], *outer)))
        if self.active:
            return tuple(dict.fromkeys(self.active))
        return (
            self.lifecycle.Stage.SERVE if self.serving else self.lifecycle.Stage.BOOT,
        )

    def _key(self, code: CodeType) -> str | None:
        if code.co_filename.startswith(self.root):
            path = code.co_filename[self.root_len :]
            if not path.startswith("srt/live_update/"):
                return f"{path}::{code.co_qualname}".partition(".<locals>.")[0]

    def enter(self, stage: Stage) -> contextvars.Token:
        stack = self.scopes.get()
        if not stack and self.active:
            # Executor threads do not inherit ContextVars. Preserve the outer
            # resource scopes, but keep unrelated event-loop tasks separate.
            import asyncio

            try:
                asyncio.get_running_loop()
            except RuntimeError:
                stack = tuple(self.active)
        if not self.startup and self.active and stage != self.lifecycle.Stage.GRAPHS:
            # A nested backend or constructor can reuse code already seen in capture.
            sys.monitoring.restart_events()
        self.active.append(stage)
        return self.scopes.set((*stack, stage))

    def leave(self, token: contextvars.Token, complete: bool) -> None:
        stage = self.scopes.get()[-1]
        self.scopes.reset(token)
        self.active.remove(stage)
        if complete:
            self.completed.add(stage)
            if (
                stage is self.lifecycle.Stage.SCHED_INIT
                and self.lifecycle.Stage.SERVE
                not in self.lifecycle.STAGE_MARKERS.values()
            ):
                self.serving = True
        elif stage not in (self.lifecycle.Stage.SERVE, self.lifecycle.Stage.FWD):
            # Serving and forward warmup may catch exceptions to select a fallback.
            self.gap = True
        self.epoch += 1
        if not self.active and not self.startup:
            self.monitor(False)
            if self.sealed:
                self.flush()

    def _marker(self, code: CodeType) -> Stage | None:
        path = code.co_filename[self.root_len :]
        name = code.co_qualname
        stage = self.lifecycle.STAGE_MARKERS.get((path, name))
        if stage is self.lifecycle.Stage.FWD:
            stack = self.scopes.get()
            if not self.startup or (stack and stack[-1] is self.lifecycle.Stage.GRAPHS):
                return None
        if stage and code.co_flags & (
            inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
        ):
            self.gap = True
            raise TypeError(f"Expected synchronous stage marker: {path}::{name}")
        return stage

    def on_start(self, code, offset):
        # A Triton launch executes the shared JITFunction.run, not the kernel's
        # Python body. Keep that event enabled for the next kernel and stage.
        if code.co_qualname == "JITFunction.run":
            frame = sys._getframe(1)
            if frame.f_globals.get("__name__") == "triton.runtime.jit":
                kernel = frame.f_locals["self"].fn
                if key := self._key(kernel.__code__):
                    with self.lock:
                        hits = self.functions.setdefault(key, {})
                        for current in self._stages():
                            hits.setdefault(current, ())
                return
        key = self._key(code)
        if not key:
            return sys.monitoring.DISABLE
        with self.lock:
            if self.tool_id is None:
                return
            if self.pending.get(key) is code:
                self.unwatch(key)
                if not self.startup and not self.active:
                    self.local_hits[key] = self._serving_stage()
                    self.epoch += 1
                    if not self.pending:
                        self.monitor(False)
                    return
            stage = self._marker(code)
            if stage is self.lifecycle.Stage.SERVE:
                # The dispatcher and its enclosing scheduler loop stay on the
                # stack until shutdown. Dispatch completes one-time loop setup.
                if self.scopes.get() == (self.lifecycle.Stage.SCHED_INIT,):
                    frame = sys._getframe(1).f_back
                    while frame is not None and frame not in self.frames:
                        frame = frame.f_back
                    if frame is not None:
                        self.leave(self.frames.pop(frame), complete=True)
                self.serving = True
            elif stage:
                if id(code) not in self.marker_codes:
                    sys.monitoring.set_local_events(
                        self.tool_id, code, sys.monitoring.events.PY_RETURN
                    )
                    self.marker_codes[id(code)] = code
                self.frames[sys._getframe(1)] = self.enter(stage)
            hits = self.functions.setdefault(key, {})
            for current in self._stages():
                hits.setdefault(current, ())
            # Only deduplicate while the idle engine is rebuilding graphs. Keep
            # lifecycle markers and concurrent startup paths observable.
            if (
                not self.startup
                and stage is None
                and self.active
                and all(s == self.lifecycle.Stage.GRAPHS for s in self.active)
            ):
                return sys.monitoring.DISABLE

    def on_return(self, code, offset, value):
        with self.lock:
            if token := self.frames.pop(sys._getframe(1), None):
                self.leave(token, complete=True)

    def on_unwind(self, code, offset, exc):
        # PY_UNWIND, unlike PY_RETURN, can only be enabled globally.
        if id(code) in self.marker_codes:
            with self.lock:
                if token := self.frames.pop(sys._getframe(1), None):
                    self.leave(token, complete=False)

    def _serving_stage(self) -> Stage:
        frame = sys._getframe(1)
        while frame:
            code = frame.f_code
            if (
                code.co_filename.startswith(self.root)
                and self.lifecycle.STAGE_MARKERS.get(
                    (code.co_filename[self.root_len :], code.co_qualname)
                )
                is self.lifecycle.Stage.FWD
            ):
                return self.lifecycle.Stage.FWD
            frame = frame.f_back
        return self.lifecycle.Stage.SERVE

    def unwatch(self, key):
        if (code := self.pending.pop(key, None)) is not None:
            sys.monitoring.set_local_events(self.tool_id, code, 0)

    def monitor(self, enable: bool, *, local=False) -> None:
        mon = sys.monitoring
        events = mon.events
        if self.tool_id is None:
            if not (enable or local):
                return
            for tid in (3, 4, 2):
                try:
                    mon.use_tool_id(tid, "sglang.live_update")
                    break
                except ValueError:
                    continue
            else:
                self.gap = True
                raise RuntimeError("No sys.monitoring tool id available")
            self.tool_id = tid
            mon.register_callback(tid, events.PY_START, self.on_start)
            mon.register_callback(tid, events.PY_RETURN, self.on_return)
            mon.register_callback(tid, events.PY_UNWIND, self.on_unwind)
        if local:
            return
        if enable:
            mon.set_events(self.tool_id, events.PY_START | events.PY_UNWIND)
            mon.restart_events()
        else:
            tid = self.tool_id
            mon.set_events(tid, 0)
            for code in self.marker_codes.values():
                mon.set_local_events(tid, code, 0)
            self.marker_codes.clear()
            if self.pending:
                return
            for event in (events.PY_START, events.PY_RETURN, events.PY_UNWIND):
                mon.register_callback(tid, event, None)
            mon.free_tool_id(tid)
            self.tool_id = None

    def snapshot(self) -> StageRecord:
        from .records import REQUIRED_BY_ROLE, StageRecord

        with self.lock:
            missing = tuple(
                s
                for s in REQUIRED_BY_ROLE.get(self.role, ())
                if s not in self.completed
            )
            loaded = {k.partition("::")[0] for k in self.functions}
            for module in sys.modules.copy().values():
                if isinstance(module, type(sys)):
                    path = vars(module).get("__file__")
                    if isinstance(path, str) and path.startswith(self.root):
                        loaded.add(path[self.root_len :])
            functions = {k: dict(v) for k, v in self.functions.items()}
            for key, stage in self.local_hits.items():
                functions.setdefault(key, {})[stage] = ()
            return StageRecord(
                role=self.role or self.lifecycle.ProcessRole.HTTP,
                pid=os.getpid(),
                base_digest=self.base_digest,
                capability_epoch=self.capability_epoch,
                api_version=self.lifecycle.API_VERSION,
                rank=self.rank,
                missing=missing,
                coverage_complete=self.sealed
                and self.role is not None
                and not (missing or self.active or self.gap),
                monitoring_gap=self.gap,
                coverage_gap=self.gap,
                resource_epoch=self.epoch,
                functions=functions,
                local_hits=tuple(sorted(self.local_hits)),
                loaded_files=tuple(sorted(loaded)),
            )

    def flush(self) -> StageRecord:
        record = self.snapshot()
        if self.out_dir:
            from .records import write_record

            write_record(record, self.out_dir)
        return record


def arm(out_dir: str, *, base_digest: str = "", capability_epoch: str = "") -> None:
    """Start observing the installed package before scheduler construction."""
    global _STATE
    if sys.version_info < (3, 12):
        raise RuntimeError("Live update requires Python 3.12+")
    if _STATE is not None and _STATE.armed:
        return
    state = _RecorderState(
        out_dir, base_digest=base_digest, capability_epoch=capability_epoch
    )
    state.monitor(True)
    _STATE = state


def _current() -> _RecorderState:
    if _STATE is None:
        raise RuntimeError("Recorder not armed")
    return _STATE


def bind_process(role: ProcessRole, rank: int = 0) -> None:
    state = _current()
    state.role, state.rank = role, rank


def bind_revision(base_digest: str, capability_epoch: str) -> None:
    """Bind the loaded source snapshot once, before sealing startup observation."""
    state = _current()
    with state.lock:
        if state.sealed or state.base_digest or state.capability_epoch:
            raise RuntimeError("Monitor revision already bound")
        state.base_digest = base_digest
        state.capability_epoch = capability_epoch


def enter_serving() -> None:
    """Transition HTTP or Detokenizer from BOOT to SERVE before warmup requests."""
    state = _STATE
    if state is None:
        return
    with state.lock:
        state.serving = True


def finish_warmup() -> bool:
    if _STATE is None:
        return False
    state = _STATE
    with state.lock:
        state.startup = False
        state.serving = True
        state.sealed = True
        if not state.active:
            state.monitor(False)
        return state.flush().coverage_complete


def disarm() -> None:
    if _STATE is not None:
        state = _STATE
        with state.lock:
            state.startup = False
            state.gap = True
            state.armed = False
            for key in tuple(state.pending):
                state.unwatch(key)
            if not state.active:
                state.monitor(False)
            state.flush()


def watch_edits(
    changes: Iterable[EditWatch], restore: bool = False
) -> tuple[EditWatch, ...]:
    """Track only installed functions. Save prior subscriptions for one-step undo."""
    state = _STATE
    if not state or not state.sealed or not state.armed:
        return ()
    Stage = state.lifecycle.Stage
    previous = []
    with state.lock:
        for marker, value in changes:
            key = state._key(marker)
            if not key:
                continue
            prior = state.pending.get(key) or state.local_hits.get(key)
            if not restore and (
                key in state.functions
                or (value is not None and isinstance(prior, Stage))
            ):
                continue
            # A new helper can acquire graph evidence between swap and undo.
            if restore and value is None:
                state.functions.pop(key, None)
            previous.append((marker, prior))
            state.unwatch(key)
            state.local_hits.pop(key, None)
            if isinstance(value, Stage):
                state.local_hits[key] = value
            elif value is not None and key not in state.functions:
                state.monitor(False, local=True)
                state.pending[key] = value
                sys.monitoring.set_local_events(
                    state.tool_id, value, sys.monitoring.events.PY_START
                )
        if not (state.pending or state.active or state.startup):
            state.monitor(False)
    return tuple(previous)


@contextlib.contextmanager
def capture_scope(stage: Stage | None = None) -> Iterator[None]:
    state = _STATE
    if state is None or not state.armed:
        yield
        return
    with state.lock:
        if not state.active and not state.startup:
            state.monitor(True)
        token = state.enter(stage or state.lifecycle.Stage.GRAPHS)
    complete = False
    try:
        yield
        complete = True
    finally:
        with state.lock:
            state.leave(token, complete)


def get_out_dir() -> str | None:
    return _STATE.out_dir if _STATE else None


def coverage_lost() -> bool:
    state = _STATE
    return bool(state and (state.gap or state.active))


def snapshot() -> StageRecord | None:
    return _STATE.snapshot() if _STATE else None


def serving_snapshot() -> StageRecord:
    state = _current()
    if not state.sealed:
        finish_warmup()
    record = state.snapshot()
    ProcessRole = state.lifecycle.ProcessRole
    if record.role not in (ProcessRole.HTTP, ProcessRole.DETOKENIZER):
        return record

    # Replacing __code__ does not change a suspended frame. Sample after
    # draining requests, on the owner thread, without pinning it permanently.
    held = set()
    for frame in sys._current_frames().values():
        while frame:
            if key := state._key(frame.f_code):
                held.add(key)
            frame = frame.f_back
    if record.role == ProcessRole.HTTP:
        import asyncio

        try:
            tasks = asyncio.all_tasks()
        except RuntimeError:
            tasks = ()
        for task in tasks:
            coro = task.get_coro()
            while inspect.iscoroutine(coro):
                if key := state._key(coro.cr_code):
                    held.add(key)
                coro = coro.cr_await
    import msgspec

    return msgspec.structs.replace(record, pinned=tuple(sorted(held)))
