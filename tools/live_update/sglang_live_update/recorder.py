"""Observe startup, warmup and explicit rebuilds with CPython 3.12+ monitoring."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from importlib.util import find_spec
from pathlib import Path
from types import CodeType, FrameType

import msgspec

from sglang.srt.environ import envs
from sglang.srt.live_update.lifecycle import (
    FORWARD_MARKER,
    RESOURCE_OWNERS,
    RUNNER,
    STAGE_MARKERS,
    ProcessRole,
    Stage,
)
from sglang.srt.live_update.recorder import (
    StageRecord,
)
from sglang.srt.live_update.recorder import (
    has_complete_coverage as has_complete_coverage,
)

_SCOPES: contextvars.ContextVar[tuple[Stage, ...]] = contextvars.ContextVar(
    "live_update_scopes", default=()
)
_REQUIRED_BY_ROLE = {
    ProcessRole.RANK: (
        Stage.SCHED_INIT,
        Stage.POST_CAPTURE,
        Stage.LOAD_OTHER,
        Stage.POOLS,
        Stage.WEIGHTS,
        Stage.BACKENDS,
        Stage.GRAPHS,
    ),
    ProcessRole.WEIGHT_DAEMON: (Stage.WEIGHTS,),
}
_STATE: _RecorderState | None = None


class _RecorderState:
    def __init__(self, out_dir: str, pkg_root: str | Path):
        self.root = str(Path(pkg_root).resolve()) + os.sep
        self.root_len = len(self.root)
        self.out_dir = out_dir
        self.lock = threading.RLock()
        self.sealed = False
        self.gap = False
        self.startup = False
        self.serving = False
        self.generation = int(envs.SGLANG_LIVE_UPDATE_GEN.get() or 0)
        self.weight_manifest_version = envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.get() or ""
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
        self.kernels: set[str] = set()

    def _stages(self) -> tuple[Stage, ...]:
        stack = _SCOPES.get()
        if stack:
            # Nested helpers can also construct their parent's resources.
            outer = (stage for stage in stack[:-1] if stage in RESOURCE_OWNERS)
            return tuple(dict.fromkeys((stack[-1], *outer)))
        if self.active:
            return tuple(dict.fromkeys(self.active))
        if self.serving or (
            self.role == ProcessRole.RANK and Stage.SCHED_INIT in self.completed
        ):
            return (Stage.SERVE,)
        return (Stage.BOOT,)

    def _key(self, code):
        if code and code.co_filename.startswith(self.root):
            path = code.co_filename[self.root_len :]
            if not path.startswith("srt/live_update/"):
                return f"{path}::{code.co_qualname}".partition(".<locals>.")[0]

    def enter(self, stage: Stage) -> contextvars.Token:
        stack = _SCOPES.get()
        if not stack and self.active:
            # Executor threads do not inherit ContextVars. Preserve the outer
            # resource scopes, but keep unrelated event-loop tasks separate.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                stack = tuple(self.active)
        if not self.startup and self.active and stage != Stage.GRAPHS:
            # A nested backend or constructor can reuse code already seen in capture.
            sys.monitoring.restart_events()
        self.active.append(stage)
        return _SCOPES.set((*stack, stage))

    def leave(self, token: contextvars.Token, complete: bool) -> None:
        stage = _SCOPES.get()[-1]
        _SCOPES.reset(token)
        self.active.remove(stage)
        if complete:
            self.completed.add(stage)
            if stage is Stage.SCHED_INIT:
                self.serving = True
        elif stage not in (Stage.SERVE, Stage.FWD):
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
        if (path, name) == FORWARD_MARKER:
            stack = _SCOPES.get()
            if not self.startup or (stack and stack[-1] is Stage.GRAPHS):
                return None
        stage = STAGE_MARKERS.get((path, name))
        if stage is None and "." in name and ".<locals>." not in name:
            stage = STAGE_MARKERS.get((path, "*." + code.co_name))
        if stage and code.co_flags & (
            inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
        ):
            self.gap = True
            raise TypeError(f"Expected synchronous stage marker: {path}::{name}")
        return stage

    def on_start(self, code, offset):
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
            if stage := self._marker(code):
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
                and all(s == Stage.GRAPHS for s in self.active)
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

    def _serving_stage(self):
        frame = sys._getframe(1)
        while frame:
            code = frame.f_code
            if (
                code.co_qualname == "ModelRunner.forward"
                and code.co_filename == self.root + RUNNER
            ):
                return Stage.FWD
            frame = frame.f_back
        return Stage.SERVE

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
        with self.lock:
            missing = tuple(
                s
                for s in _REQUIRED_BY_ROLE.get(self.role, ())
                if s not in self.completed
            )
            loaded = {k.partition("::")[0] for k in self.functions}
            for module in sys.modules.copy().values():
                if isinstance(module, type(sys)):
                    path = vars(module).get("__file__")
                    if isinstance(path, str) and path.startswith(self.root):
                        loaded.add(path[self.root_len :])
            # Triton invalidates its live registry on swap. Only CUDA JIT
            # consumes an inventory of specializations for precompilation.
            functions = {k: dict(v) for k, v in self.functions.items()}
            for key, stage in self.local_hits.items():
                functions.setdefault(key, {})[stage] = ()
            return StageRecord(
                role=self.role or ProcessRole.HTTP,
                pid=os.getpid(),
                rank=self.rank,
                generation=self.generation,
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
                loaded_kernels=tuple(sorted(self.kernels)),
                weight_manifest_version=self.weight_manifest_version,
            )

    def flush(self) -> StageRecord:
        record = self.snapshot()
        if self.out_dir:
            path = Path(self.out_dir, f"record-{os.getpid()}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(msgspec.json.encode(record))
            tmp.replace(path)
        return record


def arm(out_dir: str) -> None:
    global _STATE
    if not hasattr(sys, "monitoring"):
        raise RuntimeError("Live update requires Python 3.12+")
    if _STATE is not None:
        return
    root = (
        envs.SGLANG_LIVE_UPDATE_PKG_ROOT.get()
        or Path(find_spec("sglang").origin).resolve().parent
    )
    state = _RecorderState(out_dir, root)
    # Only imports from this engine's isolated package can leave evidence gaps.
    state.gap = any(
        getattr(
            sys.modules.get("sglang." + path[:-3].replace("/", ".")), "__file__", None
        )
        == state.root + path
        for path, _ in STAGE_MARKERS
    )
    _STATE = state
    state.startup = True
    state.monitor(True)


def _current() -> _RecorderState:
    if _STATE is None:
        raise RuntimeError("Recorder not armed")
    return _STATE


def bind_process(role: ProcessRole, rank: int = 0) -> None:
    state = _current()
    state.role, state.rank = role, rank


def enter_serving() -> None:
    """Transition HTTP or Detokenizer from BOOT to SERVE before warmup requests."""
    state = _STATE
    if state is None:
        return
    with state.lock:
        state.serving = True


def generation() -> int:
    return _current().generation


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


def watch_edits(changes, *, restore=False):
    """Track only installed functions. Save prior subscriptions for one-step undo."""
    state = _STATE
    if not state or not state.sealed or not state.armed:
        return ()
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
def capture_scope(stage: Stage = Stage.GRAPHS) -> Iterator[None]:
    state = _STATE
    if state is None:
        yield
        return
    with state.lock:
        if not state.active and not state.startup:
            state.monitor(True)
        token = state.enter(stage)
    complete = False
    try:
        yield
        complete = True
    finally:
        with state.lock:
            state.leave(token, complete)


def record_weight_peer(pid: int) -> None:
    if _STATE and (version := envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.get()):
        if not pid:
            _STATE.gap = True
        _STATE.weight_manifest_version = f"{version}:{pid}"


def get_out_dir() -> str | None:
    return _STATE.out_dir if _STATE else None


def replace_cuda_jit_spec(sid: str, token: str) -> None:
    state = _STATE
    if state is not None:
        prefix = f"cuda_jit:v1:{sid}:"
        with state.lock:
            state.kernels = {k for k in state.kernels if not k.startswith(prefix)}
            state.kernels.add("cuda_jit:inventory:complete")
            state.kernels.add(token)
            if state.sealed:
                state.flush()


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
    return msgspec.structs.replace(record, pinned=tuple(sorted(held)))


def load_records(paths: Sequence[str | Path]) -> list[StageRecord]:
    files = set()
    for path in map(Path, paths):
        files.update(path.glob("record-*.json") if path.is_dir() else [path])
    return [
        msgspec.json.decode(p.read_bytes(), type=StageRecord) for p in sorted(files)
    ]
