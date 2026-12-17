"""Stage recorder: which startup stages each function ran in, per process.

A stage is open while its marker function runs. Every function that starts
while it is open is filed under it, however many calls lie in between, so the
planner needs no call graph.

Recording uses ``sys.monitoring`` (Python 3.12+): external libraries return
``DISABLE`` on first hit. A monitored function can stop dispatching only
when no thread can add a new stage to its lifetime record.
``finish_warmup()`` seals startup coverage. Explicit ``disarm()`` leaves a
permanent gap in the record, even if monitoring resumes or ``capture_scope()``
records a serving-time rebuild.

This module imports nothing from sglang: a ``sitecustomize`` shim loads it by
path and arms it before the engine is imported.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import contextvars
import dis
import enum
import os
import sys
import threading
from collections import deque
from functools import wraps
from importlib.machinery import PathFinder
from pathlib import Path
from types import CodeType
from typing import Any, Iterator, Optional, Sequence

import msgspec

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"
WEIGHT_DAEMON = "srt/weight_cache/daemon.py"
DETOKENIZER_MOD = "srt/managers/detokenizer_manager.py"


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"  # surviving parent process; edits here need FULL_RESTART
    DETOKENIZER = "detokenizer"  # restarted with the ranks on WARM_RESTART (Part 2.1)
    RANK = "rank"  # TP Scheduler worker
    WEIGHT_DAEMON = "weight_daemon"  # WeightCacheDaemon owner (Part 2.3 / #50943)


class Stage(str, enum.Enum):
    """Startup stages in the order a rank opens them, then the serving ones."""

    BOOT = "boot"  # outside every marker, until init_model_worker returns
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"  # outside every marker, after init_model_worker returns
    SERVE = "serve"
    FWD = "fwd"  # what a serving thread runs inside FORWARD_MARKER


# A disabled PY_START site is shared by all threads and contexts. The
# recorder accumulates a union of stages per symbol for the worker lifetime.
_ALL_STAGES = frozenset(Stage)

STAGE_MARKERS: dict[tuple[str, str], Stage] = {
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
    (LOADER, "*.load_model"): Stage.WEIGHTS,
    (EXPERT_PACK_LOADER, "ExpertPackModelLoader.load_model"): Stage.WEIGHTS,
    (IPC_LOADER, "WeightCacheModelLoader.load_model"): Stage.WEIGHTS,
    (WEIGHT_DAEMON, "WeightCacheDaemon.load"): Stage.WEIGHTS,
    (LOADER, "*.load_weights_and_postprocess"): Stage.WEIGHTS,
    # Startup weight-load overlap (disallowed in v1, but explicitly mapped to
    # WEIGHTS so overlap weight-loading edits never fall into POST_CAPTURE).
    (RUNNER, "ModelRunner.start_startup_weight_load"): Stage.WEIGHTS,
    (RUNNER, "ModelRunner.finalize_startup_weight_load"): Stage.WEIGHTS,
    (SCHED, "Scheduler.init_memory_pools"): Stage.POOLS,
    (SCHED, "Scheduler.init_all_attention_backends"): Stage.BACKENDS,
    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
    (SCHED, "Scheduler.init_model_worker"): Stage.POST_CAPTURE,
    (SCHED, "_dispatch_event_loop_once"): Stage.SERVE,
}
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")

_EXPECTED_RANK_STAGES: tuple[Stage, ...] = (
    Stage.LOAD_OTHER,
    Stage.CONSTRUCT,
    Stage.WEIGHTS,
    Stage.POOLS,
    Stage.BACKENDS,
    Stage.GRAPHS,
    Stage.POST_CAPTURE,
)


class StageRecord(msgspec.Struct, frozen=True, kw_only=True):
    """What one process ran, by stage; kept as ``<out_dir>/record-<pid>.json``."""

    pid: int
    role: ProcessRole
    rank: int = 0
    generation: int = 0
    coverage_complete: bool = False
    monitoring_gap: bool = False
    functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
    registered: tuple[str, ...] = ()
    code_as_data: tuple[str, ...] = ()
    loaded_files: tuple[str, ...] = ()
    loaded_kernels: tuple[str, ...] = ()
    weight_manifest_version: str = ""
    graph_archive_digest: str = ""
    missing: tuple[Stage, ...] = ()

    @property
    def is_rank(self) -> bool:
        return self.role == ProcessRole.RANK


_CAPTURE_STAGE_VAR: contextvars.ContextVar[Optional[Stage]] = contextvars.ContextVar(
    "_CAPTURE_STAGE_VAR", default=None
)
# DISABLE acts on the entire interpreter. A second thread or a nested
# capture can still need a different stage for the very same code object.
_CAPTURE_SEEN: contextvars.ContextVar[dict[int, CodeType] | None] = (
    contextvars.ContextVar("_CAPTURE_SEEN", default=None)
)
_THREAD_INHERITED_STAGES: contextvars.ContextVar[tuple[Stage, ...]] = (
    contextvars.ContextVar("_THREAD_INHERITED_STAGES", default=())
)
_THREAD_HOOKS_INSTALLED = False


def _install_thread_stage_propagation() -> None:
    """Propagate active enclosing stages (e.g. ``Stage.WEIGHTS``) across ``threading.Thread``
    creation and ``ThreadPoolExecutor.submit`` so worker pools inherit weight/capture stages."""
    global _THREAD_HOOKS_INSTALLED
    if _THREAD_HOOKS_INSTALLED:
        return
    _THREAD_HOOKS_INSTALLED = True

    def _current_propagated_ctx() -> tuple[tuple[Stage, ...], Optional[Stage]]:
        cap = _CAPTURE_STAGE_VAR.get()
        st = _STATE
        if st is None:
            return ((), cap)
        stack = st.thread_stack()
        non_boot = [s for s in stack if s != Stage.BOOT]
        if stack and stack[-1] == Stage.SERVE and getattr(st.tls, "fwd_depth", 0) > 0:
            non_boot.append(Stage.FWD)
        stages_out = tuple(non_boot) if non_boot else (stack[-1],)
        return (stages_out, cap)

    orig_thread_init = threading.Thread.__init__

    def _wrapped_thread_init(self, *args, **kwargs):
        inherited, cap = _current_propagated_ctx()
        orig_thread_init(self, *args, **kwargs)
        orig_target = getattr(self, "_target", None)
        # Never wrap ThreadPoolExecutor's persistent `_worker` loop thread in a one-shot
        # capture_scope; individual pool tasks get their own per-task scope via submit().
        if (
            (inherited or cap is not None)
            and orig_target is not None
            and getattr(orig_target, "__name__", "") != "_worker"
        ):

            def _staged_target(
                *t_args, _fn=orig_target, _st=inherited, _cap=cap, **t_kw
            ):
                tok_s = _THREAD_INHERITED_STAGES.set(_st)
                try:
                    if _cap is not None:
                        with capture_scope(_cap):
                            return _fn(*t_args, **t_kw)
                    return _fn(*t_args, **t_kw)
                finally:
                    _THREAD_INHERITED_STAGES.reset(tok_s)

            self._target = _staged_target

    threading.Thread.__init__ = _wrapped_thread_init  # type: ignore[method-assign]

    orig_pool_submit = concurrent.futures.ThreadPoolExecutor.submit

    def _wrapped_pool_submit(self, fn, /, *args, **kwargs):
        inherited, cap = _current_propagated_ctx()
        if not inherited and cap is None:
            return orig_pool_submit(self, fn, *args, **kwargs)

        def _staged_task(*t_args, _fn=fn, _st=inherited, _cap=cap, **t_kw):
            st_obj = _STATE
            prev_stack = (
                getattr(st_obj.tls, "stack", None) if st_obj is not None else None
            )
            tok_s = _THREAD_INHERITED_STAGES.set(_st)
            if st_obj is not None and _st:
                st_obj.tls.stack = list(_st)
            try:
                if _cap is not None:
                    with capture_scope(_cap):
                        return _fn(*t_args, **t_kw)
                return _fn(*t_args, **t_kw)
            finally:
                _THREAD_INHERITED_STAGES.reset(tok_s)
                if st_obj is not None:
                    if prev_stack is None:
                        if hasattr(st_obj.tls, "stack"):
                            delattr(st_obj.tls, "stack")
                    else:
                        st_obj.tls.stack = prev_stack

        return orig_pool_submit(self, _staged_task, *args, **kwargs)

    concurrent.futures.ThreadPoolExecutor.submit = _wrapped_pool_submit  # type: ignore[method-assign]


class _RecorderState:
    def __init__(self, out_dir: str, pkg_root: str) -> None:
        self.out_dir = out_dir
        self.pkg_root = pkg_root if pkg_root.endswith("/") else pkg_root + "/"
        self.root_len = len(self.pkg_root)
        self.lock = threading.Lock()
        self.tls = threading.local()
        self.main_tid = threading.get_ident()
        self.tool_id: Optional[int] = None
        self.general_armed = False
        self.armed_late = False
        self.active_captures = 0
        self.coverage_complete = False
        self.monitoring_gap: bool = False
        self.role: Optional[ProcessRole] = None
        self.rank = int(os.environ.get("SGLANG_LIVE_UPDATE_RANK", "0") or "0")
        self.generation = int(os.environ.get("SGLANG_LIVE_UPDATE_GEN", "0") or "0")
        self.code_cache_by_id: dict[int, tuple[CodeType, Any]] = {}
        self.capture_seen: dict[Stage, dict[int, CodeType]] = {}
        self.other_seen: dict[tuple[Stage, ...], dict[int, CodeType]] = {}
        self.served: dict[int, CodeType] = {}
        self.forwarded: dict[int, CodeType] = {}
        self.local_armed_code_ids: set[int] = set()
        self.local_armed_codes: dict[int, CodeType] = {}
        self.serving_started = False
        self.functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
        self.registered: set[str] = set()
        self.code_as_data: set[str] = set()
        self.loaded_files: set[str] = set()
        self.loaded_kernels: set[str] = set()
        self.triton_launches: set[tuple[int, int, Stage, tuple[Stage, ...]]] = set()
        self.cuda_jit_calls: set[tuple[str, Stage, tuple[Stage, ...]]] = set()
        self.stages_opened: set[Stage] = set()
        self.weight_manifest_version = ""
        self.graph_archive_digest = ""

    def classify_code(self, code: CodeType) -> Any:
        cid = id(code)
        entry = self.code_cache_by_id.get(cid)
        if entry is not None and entry[0] is code:
            return entry[1]
        fn = code.co_filename
        if not fn.startswith(self.pkg_root) or "/srt/live_update/" in fn:
            # Never strongly retain external/transient code objects (e.g. per-request Jinja templates);
            # returning mon.DISABLE stops CPython from invoking PY_START on them again with 0 memory retained!
            return False
        rel = fn[self.root_len :]
        self.loaded_files.add(rel)
        qn = code.co_qualname
        pair = (rel, qn)
        st = STAGE_MARKERS.get(pair)
        if st is None and "." in qn:
            wildcard = (rel, "*." + qn.split(".", 1)[-1])
            st = STAGE_MARKERS.get(wildcard)
        if (
            st is None
            and qn.endswith(".load_model")
            and rel.startswith(("srt/model_loader/", "srt/weight_cache/"))
        ):
            st = Stage.WEIGHTS
        is_fwd = pair == FORWARD_MARKER
        val = (f"{rel}::{qn}", pair, st, is_fwd)
        self.code_cache_by_id[cid] = (code, val)
        return val

    def thread_stack(self) -> list[Stage]:
        st = getattr(self.tls, "stack", None)
        if st is None:
            inherited = _THREAD_INHERITED_STAGES.get()
            st = list(inherited) if inherited else [Stage.BOOT]
            self.tls.stack = st
            self.tls.fwd_depth = 0
        return st

    def current_stage(self, stack: list[Stage], cap_stage: Optional[Stage]) -> Stage:
        if cap_stage is not None:
            return cap_stage
        if stack[-1] == Stage.SERVE and getattr(self.tls, "fwd_depth", 0) > 0:
            return Stage.FWD
        return stack[-1]

    def infer_role(self) -> ProcessRole:
        if self.role is not None:
            return self.role
        if any(
            "http_server.py" in f or "entrypoints/engine.py" in f
            for f in self.loaded_files
        ) or any(
            "http_server.py::" in k or "entrypoints/engine.py::" in k
            for k in self.functions
        ):
            return ProcessRole.HTTP
        if (
            WEIGHT_DAEMON in self.loaded_files
            or any(k.startswith(f"{WEIGHT_DAEMON}::") for k in self.functions)
        ) and any(
            k
            in (
                f"{WEIGHT_DAEMON}::WeightCacheDaemon.__init__",
                f"{WEIGHT_DAEMON}::WeightCacheDaemon.load",
                f"{WEIGHT_DAEMON}::WeightCacheDaemon.serve",
                f"{WEIGHT_DAEMON}::run_weight_cache_daemon",
            )
            for k in self.functions
        ):
            return ProcessRole.WEIGHT_DAEMON
        if (
            any("detokenizer_manager.py" in f for f in self.loaded_files)
            or any(k.startswith(f"{DETOKENIZER_MOD}::") for k in self.functions)
        ) and any(
            k.startswith(f"{DETOKENIZER_MOD}::")
            and not k.endswith(("::<module>", "::DetokenizerManager"))
            for k in self.functions
        ):
            return ProcessRole.DETOKENIZER
        if any(
            k.startswith((f"{SCHED}::Scheduler.", f"{SCHED}::run_scheduler_process"))
            for k in self.functions
        ):
            return ProcessRole.RANK
        return ProcessRole.HTTP

    def to_record(self) -> StageRecord:
        with self.lock:
            role = self.infer_role()
            rank_val = self.rank
            if (
                role in (ProcessRole.RANK, ProcessRole.WEIGHT_DAEMON)
                and "SGLANG_LIVE_UPDATE_RANK" not in os.environ
            ):
                rc_mod = sys.modules.get("sglang.srt.runtime_context")
                if rc_mod is not None and hasattr(rc_mod, "get_parallel"):
                    try:
                        rank_val = int(rc_mod.get_parallel().tp_rank)
                        self.rank = rank_val
                    except Exception:
                        pass
            # A parent snapshot may run in a management thread while the HTTP
            # loop executes. Copy the outer dict atomically before iterating.
            funcs_copy = {k: v.copy() for k, v in self.functions.copy().items()}
            missing: tuple[Stage, ...] = ()
            if role == ProcessRole.RANK and (
                Stage.SERVE in self.stages_opened or not self.general_armed
            ):
                missing = tuple(
                    s
                    for s in (*_EXPECTED_RANK_STAGES, Stage.SERVE)
                    if s not in self.stages_opened
                )
            return StageRecord(
                pid=os.getpid(),
                role=role,
                rank=rank_val,
                generation=self.generation,
                coverage_complete=self.coverage_complete,
                monitoring_gap=self.monitoring_gap,
                functions=funcs_copy,
                registered=tuple(sorted(self.registered)),
                code_as_data=tuple(sorted(self.code_as_data)),
                loaded_files=tuple(sorted(self.loaded_files)),
                loaded_kernels=tuple(sorted(self.loaded_kernels)),
                weight_manifest_version=self.weight_manifest_version,
                graph_archive_digest=self.graph_archive_digest,
                missing=missing,
            )

    def flush_to_disk(self) -> None:
        if not self.out_dir:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        rec = self.to_record()
        out_path = os.path.join(self.out_dir, f"record-{rec.pid}.json")
        tmp_path = f"{out_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        data = msgspec.json.encode(rec)
        with self.lock:
            with open(tmp_path, "wb") as f:
                f.write(data)
            os.replace(tmp_path, out_path)


_STATE: Optional[_RecorderState] = None


def _detect_pkg_root() -> str:
    # recorder.py lives at <pkg_root>/srt/live_update/recorder.py
    here = Path(__file__).resolve()
    return str(here.parents[2])


def record_code_as_data(path: str) -> None:
    """Remember a source path read as data for the next flush."""
    state = _STATE
    if state is not None:
        norm = os.path.normpath(path).replace("\\", "/")
        state.code_as_data.add(norm.removeprefix(state.pkg_root).lstrip("/"))


def _record_symbol_stage(
    state: _RecorderState, key: str, stack: list[Stage], cap_stage: Optional[Stage]
) -> Stage:
    cur_stage = state.current_stage(stack, cap_stage)
    stages = state.functions.setdefault(key, {})
    stages.setdefault(cur_stage, ())
    # Preserve enclosing obligations (e.g. WEIGHTS around CONSTRUCT), never ambient BOOT.
    if cap_stage is None and len(stack) > 1:
        for stage in stack[:-1]:
            if stage in (Stage.WEIGHTS, Stage.GRAPHS, Stage.BACKENDS):
                stages.setdefault(stage, ())
    return cur_stage


def get_out_dir() -> Optional[str]:
    """Return the active recorder output directory, or None if not armed."""
    state = _STATE
    return state.out_dir if state is not None else None


def record_cuda_jit_spec(sid: str, token: str) -> None:
    """Record (or replace) a loaded CUDA JIT specialization manifest token and current stage."""
    replace_cuda_jit_spec(sid, token)
    record_cuda_jit_call(sid)


def replace_cuda_jit_spec(sid: str, token: str) -> None:
    """Atomically replace any prior manifest token for ``sid`` in `loaded_kernels`."""
    state = _STATE
    if state is None:
        return
    pfx = f"cuda_jit:v1:{sid}:"
    with state.lock:
        stale = [k for k in state.loaded_kernels if k.startswith(pfx)]
        for k in stale:
            state.loaded_kernels.discard(k)
        state.loaded_kernels.add(token)


def record_cuda_jit_call(sid: str) -> None:
    """Record execution of a CUDA JIT specialization under the active stage stack."""
    state = _STATE
    if state is None:
        return
    cap_stage = _CAPTURE_STAGE_VAR.get() if state.active_captures else None
    if not state.general_armed and cap_stage is None:
        return
    stack = state.thread_stack()
    enclosing = (
        ()
        if cap_stage is not None
        else tuple(
            s for s in stack[:-1] if s in (Stage.WEIGHTS, Stage.GRAPHS, Stage.BACKENDS)
        )
    )
    key = (sid, state.current_stage(stack, cap_stage), enclosing)
    if key in state.cuda_jit_calls:
        return
    state.cuda_jit_calls.add(key)
    _record_symbol_stage(state, f"cuda_jit:{sid}", stack, cap_stage)


def clear_code_lookups() -> None:
    """Forget memoized code identities after a swap, keeping all stage evidence.

    Called while the rank is gated. Active marker frames still need their
    PY_RETURN handlers, so leave local_armed_codes and the stage stack alone.
    """
    state = _STATE
    if state is not None:
        state.other_seen.clear()
        state.served.clear()
        state.forwarded.clear()
        # Launch keys include id(code), which may be recycled after eviction.
        state.triton_launches.clear()
        state.code_cache_by_id.clear()


def clear_triton_launch_cache() -> None:
    """Clear the per-launch Triton provenance dedup cache after kernel hot-swap/rollback."""
    state = _STATE
    if state is not None:
        state.triton_launches.clear()


def _record_triton_launch(state: _RecorderState, jit: Any) -> None:
    cap_stage = _CAPTURE_STAGE_VAR.get() if state.active_captures else None
    if not state.general_armed and cap_stage is None:
        return
    stack = state.thread_stack()
    enclosing = (
        ()
        if cap_stage is not None
        else tuple(
            s for s in stack[:-1] if s in (Stage.WEIGHTS, Stage.GRAPHS, Stage.BACKENDS)
        )
    )
    code0 = getattr(getattr(jit, "fn", None), "__code__", None)
    launch = (id(jit), id(code0), state.current_stage(stack, cap_stage), enclosing)
    if launch in state.triton_launches:
        return
    state.triton_launches.add(launch)

    # Device helpers compile into their caller without emitting PY_START.
    queue = deque([(jit, 0)])
    seen = {id(jit)}
    while queue:
        cur, depth = queue.popleft()
        fn = getattr(cur, "fn", None)
        code = getattr(fn, "__code__", None)
        if code is None:
            continue
        hit = state.classify_code(code)
        if hit is False:
            continue
        key = hit[0]
        _record_symbol_stage(state, key, stack, cap_stage)
        state.loaded_kernels.add(key)
        if depth < 3:
            # Only follow actual global loads (`LOAD_GLOBAL`), never attribute
            # accesses (`tl.sum`) or unrelated sibling kernels in module globals.
            for ins in dis.get_instructions(code):
                if ins.opname != "LOAD_GLOBAL":
                    continue
                helper = fn.__globals__.get(ins.argval)
                if type(helper) is type(jit) and id(helper) not in seen:
                    seen.add(id(helper))
                    queue.append((helper, depth + 1))


_TRITON_JIT = "triton.runtime.jit"


class _TritonImportHook:
    """Run once after Triton initializes its JIT, without importing it ourselves."""

    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname != _TRITON_JIT:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def _exec_module(module):
            exec_module(module)
            install_triton_provenance_hook()

        spec.loader.exec_module = _exec_module
        return spec


def install_triton_provenance_hook() -> None:
    """Wrap JITFunction.run now or on first import, once per runtime."""
    module = sys.modules.get(_TRITON_JIT)
    if module is None:
        if _TritonImportHook not in sys.meta_path:
            sys.meta_path.insert(0, _TritonImportHook)
        return
    if _TritonImportHook in sys.meta_path:
        sys.meta_path.remove(_TritonImportHook)

    jit_cls = getattr(module, "JITFunction", None)
    run = getattr(jit_cls, "run", None)
    if run is None or getattr(run, "_sglang_provenance", False):
        return

    @wraps(run)
    def _run(self, *args, **kwargs):
        state = _STATE
        if state is not None and (state.general_armed or state.active_captures > 0):
            _record_triton_launch(state, self)
        return run(self, *args, **kwargs)

    _run._sglang_provenance = True
    jit_cls.run = _run


def _install_monitoring(state: _RecorderState) -> None:
    if sys.version_info < (3, 12) or not hasattr(sys, "monitoring"):
        raise RuntimeError(
            "--enable-live-update requires Python 3.12+ with sys.monitoring"
        )
    mon = sys.monitoring
    if state.tool_id is None:
        for tid in (3, 4, 2):
            try:
                mon.use_tool_id(tid, "sglang.live_update")
                state.tool_id = tid
                break
            except ValueError:
                continue
        if state.tool_id is None:
            raise RuntimeError("No free sys.monitoring tool_id available")

    tid = state.tool_id

    # Ordinary code only. Never cache marker entry/exit or JIT provenance.
    served, forwarded = state.served, state.forwarded
    tls = state.tls
    serve, sched_init = Stage.SERVE, Stage.SCHED_INIT

    capture_seen = _CAPTURE_SEEN.get
    other_seen = state.other_seen
    registration = threading.Lock()

    def _on_start(code: CodeType, offset: int) -> Any:
        cid = id(code)
        if state.active_captures and (seen := capture_seen()) is not None:
            if seen.get(cid) is code:
                return None
        elif state.general_armed:
            # External Python frames can run before a new Thread's target
            # installs its inherited stages. Don't initialize its TLS here.
            stack = (
                getattr(tls, "stack", None)
                or _THREAD_INHERITED_STAGES.get()
                or (Stage.BOOT,)
            )
            if len(stack) == 2 and stack[0] is sched_init and stack[1] is serve:
                seen = forwarded if getattr(tls, "fwd_depth", 0) else served
            else:
                # A pool thread can run under multiple enclosing stages.
                context = tuple(stack)
                if stack[-1] is serve and getattr(tls, "fwd_depth", 0):
                    context += (Stage.FWD,)
                seen = other_seen.get(context)
                if seen is None:
                    seen = other_seen.setdefault(context, {})
            if seen.get(cid) is code:
                return None
        else:
            return None

        hit = state.classify_code(code)
        if hit is False:
            return mon.DISABLE
        key, pair, marker_stage, is_fwd = hit
        stack = state.thread_stack()

        keep_local = False
        if is_fwd:
            state.tls.fwd_depth = getattr(state.tls, "fwd_depth", 0) + 1
            keep_local = True
        elif marker_stage is not None:
            if pair == WORKER_MARKER:
                state.role = ProcessRole.RANK
            elif pair == (WEIGHT_DAEMON, "WeightCacheDaemon.load"):
                state.role = ProcessRole.WEIGHT_DAEMON
            if marker_stage == Stage.SERVE:
                state.serving_started = True
            state.stages_opened.add(marker_stage)
            stack.append(marker_stage)
            keep_local = True

        if keep_local and cid not in state.local_armed_code_ids:
            state.local_armed_code_ids.add(cid)
            state.local_armed_codes[cid] = code
            mon.set_local_events(tid, code, mon.events.PY_RETURN)

        cap_stage: Optional[Stage] = (
            _CAPTURE_STAGE_VAR.get() if state.active_captures > 0 else None
        )
        if not state.general_armed and cap_stage is None:
            # Unrelated task/thread running while general recording is disarmed!
            return None

        if keep_local:
            _record_symbol_stage(state, key, stack, cap_stage)
            return None
        # Serialize first hits from overlapping workers. No lock on hits.
        with registration:
            if seen.get(cid) is code:
                return None
            _record_symbol_stage(state, key, stack, cap_stage)
            # A marker or another thread may still add a different stage.
            # The union is monotone, even across rollback and code replacement.
            seen[cid] = code
            if _ALL_STAGES.issubset(state.functions[key]):
                return mon.DISABLE
        return None

    def _on_exit(code: CodeType, offset: int, retval_or_exc: Any) -> Any:
        if id(code) not in state.local_armed_code_ids:
            return None
        hit = state.classify_code(code)
        if hit is False:
            return None
        _, pair, marker_stage, is_fwd = hit
        if is_fwd:
            d = getattr(state.tls, "fwd_depth", 0) - 1
            state.tls.fwd_depth = d if d > 0 else 0
        elif marker_stage is not None:
            stack = state.thread_stack()
            if len(stack) > 1 and stack[-1] == marker_stage:
                stack.pop()
            if pair == WORKER_MARKER and stack:
                stack[0] = Stage.SCHED_INIT
        return None

    mon.register_callback(tid, mon.events.PY_START, _on_start)
    mon.register_callback(tid, mon.events.PY_RETURN, _on_exit)
    mon.register_callback(tid, mon.events.PY_UNWIND, _on_exit)
    mon.set_events(tid, mon.events.PY_START | mon.events.PY_UNWIND)
    # CPython can reuse a tool id whose locations were disabled by its
    # previous owner. Re-arm once on installation, never once per function.
    mon.restart_events()


def _evaluate_coverage_complete(state: _RecorderState) -> bool:
    if state.armed_late:
        return False
    role = state.infer_role()
    if role == ProcessRole.RANK:
        return (
            Stage.SERVE in state.stages_opened
            and any(Stage.FWD in m for m in state.functions.copy().values())
            and all(s in state.stages_opened for s in _EXPECTED_RANK_STAGES)
        )
    return True


def arm(out_dir: str) -> None:
    """Start (or resume) recording this process; its record is kept up to date in ``out_dir``."""
    global _STATE
    _install_thread_stage_propagation()
    install_triton_provenance_hook()
    if _STATE is not None:
        if _STATE.general_armed:
            return
        # Re-arming the same process after an explicit benchmark disarm() preserves its record!
        with _STATE.lock:
            _STATE.general_armed = True
            if _STATE.tool_id is None:
                _install_monitoring(_STATE)
            else:
                mon = sys.monitoring
                mon.set_events(
                    _STATE.tool_id, mon.events.PY_START | mon.events.PY_UNWIND
                )
        return
    pkg_root = os.environ.get("SGLANG_LIVE_UPDATE_PKG_ROOT") or _detect_pkg_root()
    already_loaded_engine = any(
        m.startswith("sglang.srt.") and not m.startswith("sglang.srt.live_update")
        for m in sys.modules
    )
    state = _RecorderState(out_dir=out_dir, pkg_root=pkg_root)
    state.general_armed = True
    state.armed_late = already_loaded_engine
    state.coverage_complete = False
    _install_monitoring(state)
    _STATE = state
    try:
        from sglang.srt.live_update.cuda_jit_adapter import (
            CUDA_JIT_INVENTORY_TOKEN,
            install_cuda_jit_provenance_hook,
        )

        if install_cuda_jit_provenance_hook():
            state.loaded_kernels.add(CUDA_JIT_INVENTORY_TOKEN)
    except Exception:
        pass
    atexit.register(state.flush_to_disk)


def bind_process(role: ProcessRole, rank: int = 0) -> None:
    """Use the launcher's explicit identity, including on a fresh worker generation."""
    if _STATE is None or not _STATE.general_armed or _STATE.armed_late:
        raise RuntimeError("Live update must be armed before importing the engine")
    _STATE.role = role
    _STATE.rank = rank


def finish_warmup() -> bool:
    """Seal startup/warmup completeness while keeping ``sys.monitoring`` armed (Mode A default)."""
    state = _STATE
    if state is None:
        return False
    with state.lock:
        if state.general_armed:
            state.coverage_complete = _evaluate_coverage_complete(state)
    state.flush_to_disk()
    return state.coverage_complete


def disarm() -> None:
    """Explicitly tear down general ``sys.monitoring`` callbacks (e.g. for pure throughput
    benchmarking) while keeping the ``StageRecord`` available to ``snapshot()`` and ``capture_scope()``."""
    state = _STATE
    if state is None:
        return
    mon = sys.monitoring
    with state.lock:
        if state.general_armed and not state.coverage_complete:
            state.coverage_complete = _evaluate_coverage_complete(state)
        state.general_armed = False
        state.monitoring_gap = True
        if state.active_captures <= 0 and state.tool_id is not None:
            tid = state.tool_id
            mon.set_events(tid, 0)
            for c in list(state.local_armed_codes.values()):
                try:
                    mon.set_local_events(tid, c, 0)
                except Exception:
                    pass
            state.local_armed_codes.clear()
            state.local_armed_code_ids.clear()
            for ev in (
                mon.events.PY_START,
                mon.events.PY_RESUME,
                mon.events.PY_RETURN,
                mon.events.PY_UNWIND,
            ):
                mon.register_callback(tid, ev, None)
            try:
                mon.free_tool_id(tid)
            except Exception:
                pass
            state.tool_id = None
    state.flush_to_disk()


@contextlib.contextmanager
def capture_scope(stage: Stage = Stage.GRAPHS) -> Iterator[None]:
    """Record an explicit serving-time capture or rebuild under ``stage``."""
    state = _STATE
    if state is None:
        yield
        return
    with state.lock:
        state.active_captures += 1
        state.stages_opened.add(stage)
        if state.tool_id is None:
            _install_monitoring(state)
        # Work submitted by a capture can re-enter this stage in a pool.
        # Share only within an overlapping capture wave and the same stage.
        seen = state.capture_seen.setdefault(stage, {})
    tok = _CAPTURE_STAGE_VAR.set(stage)
    seen_token = _CAPTURE_SEEN.set(seen)
    try:
        yield
    finally:
        _CAPTURE_SEEN.reset(seen_token)
        _CAPTURE_STAGE_VAR.reset(tok)
        should_teardown = False
        with state.lock:
            state.active_captures = max(0, state.active_captures - 1)
            if state.active_captures == 0:
                # A copied context can outlive its original scope.
                for cache in state.capture_seen.values():
                    cache.clear()
                state.capture_seen.clear()
                should_teardown = not state.general_armed
        if should_teardown:
            disarm()
        else:
            state.flush_to_disk()


def generation() -> int:
    if _STATE is None:
        raise RuntimeError("Live update recorder not initialized")
    return _STATE.generation


def serving_snapshot() -> StageRecord:
    """Requested by the parent after warmup, then on each planning pass."""
    if _STATE is None:
        raise RuntimeError("Live update recorder not initialized")
    if not _STATE.coverage_complete:
        finish_warmup()
    return _STATE.to_record()


def snapshot() -> Optional[StageRecord]:
    """The current or sealed ``StageRecord`` of this process, or None if ``arm()`` never ran."""
    if _STATE is None:
        return None
    return _STATE.to_record()


def load_records(paths: Sequence[str]) -> list[StageRecord]:
    """Records from files, or from every ``record-*.json`` in a directory."""
    records: list[StageRecord] = []
    seen_files: set[Path] = set()
    for p_str in paths:
        p = Path(p_str)
        if p.is_dir():
            candidates = sorted(p.glob("record-*.json"))
        elif p.is_file():
            candidates = [p]
        else:
            continue
        for fp in candidates:
            rp = fp.resolve()
            if rp in seen_files:
                continue
            seen_files.add(rp)
            raw = rp.read_bytes()
            records.append(msgspec.json.decode(raw, type=StageRecord))
    return records
