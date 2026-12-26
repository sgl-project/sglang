"""Record startup and scoped builds with CPython 3.12+ monitoring.

Loadable by path before engine imports. No global serving callbacks after
finish_warmup. Only unobserved, declared entries get a one-shot local probe.
"""

from __future__ import annotations

import _thread
import asyncio
import contextlib
import contextvars
import enum
import inspect
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import wraps
from multiprocessing.process import BaseProcess
from pathlib import Path
from types import FunctionType, MappingProxyType, MethodType

import msgspec

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"
WEIGHT_DAEMON = "srt/weight_cache/daemon.py"


def _launch_setting(name):
    # A sitecustomize loader can arm this file before package import.
    if registry := sys.modules.get("sglang.srt.environ"):
        return getattr(registry.envs, name).get()
    return os.environ.get(name)


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"  # surviving parent process; edits here need FULL_RESTART
    DETOKENIZER = "detokenizer"  # restarted with the ranks on WARM_RESTART
    RANK = "rank"  # TP Scheduler worker
    WEIGHT_DAEMON = "weight_daemon"  # WeightCacheDaemon owner


class Stage(str, enum.Enum):
    """Startup stages in the order a rank opens them, then the serving ones."""

    BOOT = "boot"  # outside every marker, until init_model_worker returns
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    WORKER_STATE = "worker_state"  # Built once and retained across graph generations.
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"  # outside every marker, after init_model_worker returns
    SERVE = "serve"
    FWD = "fwd"  # what a serving thread runs inside FORWARD_MARKER


# Marker function -> the stage open while it runs. Paths are relative to the
# sglang package, and "*" matches any class of the file.
STAGE_MARKERS: dict[tuple[str, str], Stage] = {
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    # Covers custom and snapshot loaders dispatched through
    # load_model_with_memory_saver, plus direct loader entry points and
    # the standalone WeightCacheDaemon.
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
    (SCHED, "Scheduler.__init__"): Stage.SCHED_INIT,
    (RUNNER, "ModelRunner.init_decode_cuda_graph"): Stage.GRAPHS,
    (RUNNER, "ModelRunner.init_prefill_cuda_graph"): Stage.GRAPHS,
    # The worker keeps these products even when the calling runner is rebuilt.
    ("kernels/jit/cute_aot_cache.py", "get_jit_cache"): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/base_runner.py",
        "BaseRunner._warmup",
    ): Stage.WORKER_STATE,
    # Virtual implementations do not have a static call edge to BaseRunner.
    (
        "srt/model_executor/runner/eager_runner.py",
        "EagerRunner._autotune_buffers",
    ): Stage.WORKER_STATE,
    (
        "srt/model_executor/runner/decode_cuda_graph_runner.py",
        "DecodeCudaGraphRunner._autotune_buffers",
    ): Stage.WORKER_STATE,
    # Autotuning invokes the normal forward. Its kernels are still replayable.
    ("srt/model_executor/runner/base_runner.py", "BaseRunner._dummy_run"): Stage.GRAPHS,
    **{
        (
            "srt/distributed/device_communicators/triton_symm_mem_ag.py",
            "MultimemAllGatherer." + name,
        ): Stage.WORKER_STATE
        for name in ("_build", "_create_state", "prebuild")
    },
    ("srt/layers/cp/base.py", "init_cp_strategy"): Stage.CONSTRUCT,
    (
        "srt/layers/moe/token_dispatcher/standard.py",
        "StandardDispatcher._build_local_expert_mapping",
    ): Stage.CONSTRUCT,
    (
        "srt/layers/moe/flashinfer_megamoe.py",
        "_ensure_flashinfer_megamoe_layer",
    ): Stage.CONSTRUCT,
    ("srt/layers/moe/topk.py", "TopKConfig.correction_bias_for_dtype"): Stage.WEIGHTS,
    ("srt/weight_cache/snapshot_loader.py", "SnapshotLoader.load_model"): Stage.WEIGHTS,
    (
        "srt/model_executor/model_runner_components/attention_backend_setup.py",
        "build_attention_backends",
    ): Stage.BACKENDS,
    **{
        (
            "srt/model_executor/model_runner_components/weight_updater.py",
            "WeightUpdater." + method,
        ): Stage.WEIGHTS
        for method in (
            "update_weights_from_disk",
            "begin_weight_update",
            "end_weight_update",
            "load_weights_from_distributed",
            "update_weights_from_tensor",
            "update_weights_from_ipc",
        )
    },
    **{
        ("srt/model_executor/runner/" + module + ".py", name): Stage.GRAPHS
        for module, name in (
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture"),
            ("decode_cuda_graph_runner", "DecodeCudaGraphRunner.capture_one_shape"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture"),
            ("prefill_cuda_graph_runner", "PrefillCudaGraphRunner.capture_one_shape"),
            ("row_bucket_graph_runner", "RowBucketGraphRunner._capture"),
            ("metadata_glue_graph", "MetadataGlueGraph._capture"),
        )
    },
}
# A process that runs this is a rank.
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")


class LiveEntry(msgspec.Struct, frozen=True):
    owner: str
    mode: str
    profile: str
    rewrite_hints: tuple[str, ...] = ()


class StageRecord(msgspec.Struct, frozen=True, kw_only=True):
    """What one process ran, by stage; kept as ``<out_dir>/record-<pid>.json``."""

    pid: int
    role: ProcessRole
    rank: int = 0
    generation: int = 0
    # True only when the recorder armed before engine imports and saw startup + warmup finish.
    coverage_complete: bool = False
    # True if general sys.monitoring callbacks were disarmed after warmup or paused.
    monitoring_gap: bool = False
    # "<file>::<qualname>" -> {stage it ran in: the first chain of callers seen}
    functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
    # "<file>::<qualname>" registered on dispatch tables (e.g. FastAPI routes) before first call.
    registered: tuple[str, ...] = ()
    # "<file>::<qualname>" inspected as data at startup (inspect.signature, __doc__, triton.jit).
    code_as_data: tuple[str, ...] = ()
    # Relative paths under sglang imported by this process.
    loaded_files: tuple[str, ...] = ()
    # Active kernel specialization names loaded on this process.
    loaded_kernels: tuple[str, ...] = ()
    # Provenance links to externally built artifacts so skipped startup stages
    # are never blind spots: SnapshotManifest.version and Foundry archive digest.
    weight_manifest_version: str = ""
    graph_archive_digest: str = ""
    # Stages of STAGE_MARKERS that a serving rank never opened: the table is stale.
    missing: tuple[Stage, ...] = ()

    coverage_gap: bool = False
    # None denotes pre-allowlist records. Empty means no startup grants.
    live_entries: dict[str, LiveEntry] | None = None
    resource_epoch: int = 0
    # Supplied by the rank, never by the patch. Older snapshots grant none.
    managed_slots: tuple[str, ...] = ()
    # Package-relative compilation inputs. Directory roots end with a slash.
    worker_sources: tuple[str, ...] = ()

    @property
    def is_rank(self) -> bool:
        return self.role == ProcessRole.RANK


def has_complete_coverage(record):
    """All three readers must reject both old and new gap flags."""
    return record.coverage_complete and not (
        record.missing or record.monitoring_gap or record.coverage_gap
    )


_SCOPES = contextvars.ContextVar("live_update_scopes", default=())
_REQUIRED = (
    Stage.SCHED_INIT,
    Stage.POST_CAPTURE,
    Stage.LOAD_OTHER,
    Stage.POOLS,
    Stage.WEIGHTS,
    Stage.BACKENDS,
    Stage.GRAPHS,
)
_REQUIRED_BY_ROLE = {
    ProcessRole.RANK: _REQUIRED,
    ProcessRole.WEIGHT_DAEMON: (Stage.WEIGHTS,),
}
_RESOURCES = {Stage.WEIGHTS, Stage.BACKENDS, Stage.GRAPHS, Stage.POOLS}
_STATE = None
_JIT_RUN = "JITFunction.run"
_REFLECTION = ("APIRouter.add_api_route", "signature", "getsource")


def live_entry(*, owner: str, mode: str, profile: str = "", rewrite_hints=()):
    """Metadata only. Importing a candidate after seal cannot register new grants."""
    if owner != "rank" or mode not in ("serve", "forward", "observed"):
        raise ValueError((owner, mode))
    contract = LiveEntry(owner, mode, profile, tuple(rewrite_hints))

    def decorate(fn):
        fn.__live_entry__ = contract
        state = _STATE
        if state and not state.sealed:
            key = state.key(fn.__code__)
            if key:
                state.entries[key] = contract
                state.codes[fn.__code__] = key
        return fn

    return decorate


def record_stage(stage: Stage):
    def decorate(fn):
        if (
            inspect.isgeneratorfunction(fn)
            or inspect.iscoroutinefunction(fn)
            or inspect.isasyncgenfunction(fn)
        ):
            raise TypeError("Expected synchronous resource builder")

        @wraps(fn)
        def build(*args, **kwargs):
            if _STATE is None or not _STATE.armed:
                return fn(*args, **kwargs)
            with capture_scope(stage):
                if stage == Stage.WORKER_STATE and "source_paths" in kwargs:
                    _STATE.record_sources(kwargs["source_paths"])
                return fn(*args, **kwargs)

        return build

    return decorate


# Return events on submission work even for bound methods saved before arm().
_SUBMIT = (
    threading.Thread.start.__code__,
    BaseProcess.start.__code__,
    ThreadPoolExecutor.submit.__code__,
    ProcessPoolExecutor.submit.__code__,
    asyncio.BaseEventLoop.create_task.__code__,
    asyncio.BaseEventLoop.call_at.__code__,
    asyncio.BaseEventLoop.call_soon.__code__,
    asyncio.BaseEventLoop.call_soon_threadsafe.__code__,
    asyncio.run_coroutine_threadsafe.__code__,
)
# Audited long-lived service infrastructure threads that intentionally outlive startup.
_LONG_LIVED_SERVICE_THREADS = frozenset(
    {
        "srt/utils/watchdog.py::WatchdogRaw.__init__",
        "srt/utils/watchdog.py::SubprocessWatchdog.start",
        "srt/managers/async_d2h_copy_worker.py::AsyncD2HCopyWorker.__init__",
        "srt/weight_cache/ipc_loader.py::WeightCacheModelLoader._start_daemon_liveness_watchdog",
        "srt/managers/cache_controller.py::HiCacheController.__init__",
        "srt/managers/cache_controller.py::HiCacheController._start_storage_worker",
        "srt/observability/cpu_monitor.py::start_cpu_monitor_thread",
        "srt/observability/forward_pass_metrics.py::ForwardPassMetrics.__init__",
        "srt/utils/rank_consensus_checker.py::init_rank_consensus_checker",
        "srt/distributed/device_communicators/gated_transfer.py::_ensure_watchdog",
    }
)
_EXTERNAL_DAEMON_PREFIXES = (
    "tqdm.",
    "torch._inductor.",
    "triton.",
    "flashinfer.",
    "zmq.",
    "multiprocessing.queues",
)


class _Scope:
    def __init__(self, stage):
        self.stage = stage
        self.pending = []

    def escaped(self):
        for work in self.pending:
            if isinstance(work, (threading.Thread, BaseProcess)):
                if not getattr(work, "_closed", False) and work.is_alive():
                    return True
            elif isinstance(work, asyncio.Handle):
                loop = work._loop
                if not work.cancelled() and (
                    work in loop._ready or work in loop._scheduled
                ):
                    return True
            elif not work.done():
                return True
        # uvloop schedules even direct asyncio.Task instances in C. Check
        # inherited scope identity so unrelated requests cannot poison a vote.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        return any(
            self in task.get_context().get(_SCOPES, ())
            for task in asyncio.all_tasks(loop)
        )


class _RecorderState:
    def __init__(self, out_dir, pkg_root):
        self.root = str(Path(pkg_root).resolve()) + os.sep
        self.out_dir = out_dir
        self.lock = threading.RLock()
        self.armed = True
        self.sealed = self.gap = self.startup = False
        self.generation = int(_launch_setting("SGLANG_LIVE_UPDATE_GEN") or 0)
        self.weight_manifest_version = (
            _launch_setting("SGLANG_LIVE_UPDATE_WEIGHT_GEN") or ""
        )
        self.rank = self.epoch = 0
        self.role = self.tool_id = None
        # A scope owns its pending work. Only its stage evidence may be shared.
        self.active = {}
        self.completed = set()
        self.functions = {}
        self.registered = set()
        self.code_as_data = set()
        self.worker_sources = set()
        self.kernels = set()
        self.entries = {}
        self.codes = {}
        self.graph_start = self.graph_return = None
        self.graph_calls = {}

    def record_sources(self, paths):
        # Use the cache's own fingerprint inputs even on disk hits, where no
        # generator runs. Only package files can be edited by Live Update.
        with self.lock:
            for raw in paths:
                path = Path(raw).resolve()
                if path.is_relative_to(self.root):
                    rel = path.relative_to(self.root).as_posix()
                    self.worker_sources.add(rel + "/" if path.is_dir() else rel)

    def key(self, code):
        if code and code.co_filename.startswith(self.root):
            path = code.co_filename[len(self.root) :]
            if not path.startswith("srt/live_update/"):
                return f"{path}::{code.co_qualname}"

    def scopes(self):
        # Context follows async submissions. Only untagged pool threads
        # need conservative attribution to all concurrent builders.
        stack = _SCOPES.get()
        if not stack and self.active:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return tuple(self.active)
        return stack

    def stages(self):
        if self.active:
            scopes = self.scopes()
            if not _SCOPES.get():
                return {s.stage for s in scopes}
            return {scopes[-1].stage} | {
                s.stage for s in scopes if s.stage in _RESOURCES
            }
        if self.role == ProcessRole.RANK and Stage.SCHED_INIT in self.completed:
            # During controlled warmup a helper inherits the nearest declared
            # entry, including calls nested inside ModelRunner.forward.
            frame = sys._getframe(2)
            while frame:
                grant = self.entries.get(self.codes.get(frame.f_code))
                if grant and grant.mode != "observed":
                    return {Stage.FWD if grant.mode == "forward" else Stage.SERVE}
                frame = frame.f_back
            return {Stage.SERVE}
        return {Stage.BOOT}

    def infrastructure(self, thread, caller):
        if (
            getattr(thread, "_target", None)
            is sys.modules["concurrent.futures.thread"]._worker
        ):
            return True
        if not thread.daemon:
            return False
        key = self.key(caller.f_code) or ""
        modules = (
            caller.f_globals.get("__name__"),
            type(thread).__module__,
            getattr(getattr(thread, "_target", None), "__module__", None),
        )
        return (
            key in _LONG_LIVED_SERVICE_THREADS
            or key.startswith("srt/utils/cuda_vmm_utils.py::")
            or any((m or "").startswith(_EXTERNAL_DAEMON_PREFIXES) for m in modules)
        )

    def submitted(self, code, offset, result):
        if (returned := self.graph_return) is not None and returned(code, result):
            return
        # A graph return can arrive after its observer detached. Only submission APIs return work.
        if not any(code is submit for submit in _SUBMIT):
            return
        with self.lock:
            if not self.active or not (scopes := self.scopes()):
                return
            if code in (threading.Thread.start.__code__, BaseProcess.start.__code__):
                result = sys._getframe(1).f_locals["self"]
                if isinstance(result, threading.Thread) and self.infrastructure(
                    result, sys._getframe(2)
                ):
                    return
            elif isinstance(result, asyncio.Handle):
                # Direct Task(coro) also schedules a step via call_soon. The
                # handle can drain while its owning task is still suspended.
                task = getattr(result._callback, "__self__", None)
                # A task_wakeup callback resumes an existing waiter, often
                # the builder itself. Only a first step denotes a new Task.
                if (
                    isinstance(task, asyncio.Task)
                    and task._fut_waiter is None
                    and task is not asyncio.current_task(loop=result._loop)
                ):
                    result = task
            for scope in scopes:
                scope.pending.append(result)

    def on_call(self, code, offset, target, arg):
        if (
            self.graph_calls
            and (hit := self.graph_calls.get((id(code), offset)))
            and threading.get_ident() == hit[0]
        ):
            hit[1](target, arg)
        # The low-level API returns only an id, so there is no join proof.
        # Thread.start itself is accounted for by submitted().
        raw = (
            target is _thread.start_new_thread
            and code is not threading.Thread.start.__code__
        )
        # A native loop's direct callback submission has no PY_RETURN handle.
        if raw or type(arg) is self.uvloop and target in self.callbacks:
            with self.lock:
                if self.active and self.scopes():
                    self.gap = True

    def watch_raw_threads(self, enabled):
        self.uvloop = getattr(sys.modules.get("uvloop"), "Loop", None)
        if self.uvloop:
            self.callbacks = (
                self.uvloop.call_soon,
                self.uvloop.call_soon_threadsafe,
                self.uvloop.call_at,
                self.uvloop.call_later,
            )
        mon = sys.monitoring
        events = mon.get_events(self.tool_id)
        mon.set_events(
            self.tool_id,
            events | mon.events.CALL if enabled else events & ~mon.events.CALL,
        )

    def record_jit(self, jit, seen):
        if id(jit) in seen:
            return
        seen.add(id(jit))
        fn = getattr(jit, "fn", None)
        key = self.key(getattr(fn, "__code__", None))
        if key:
            self.kernels.add(key)
            self.record(key, self.stages())
            for name in fn.__code__.co_names:
                helper = fn.__globals__.get(name)
                if isinstance(helper, type(jit)):
                    self.record_jit(helper, seen)

    def record(self, key, stages):
        if not stages:
            return
        hits = self.functions.setdefault(key, {})
        for stage in stages:
            if stage not in hits:
                chain = []
                frame = sys._getframe(2)
                while frame and len(chain) < 6:
                    caller = self.key(frame.f_code)
                    if caller and caller != key:
                        chain.append(caller)
                    frame = frame.f_back
                hits[stage] = tuple(chain)

    def on_start(self, code, offset):
        name = code.co_qualname
        if name == _JIT_RUN:
            self.record_jit(sys._getframe(1).f_locals["self"], set())
        if name in _REFLECTION:
            args = sys._getframe(1).f_locals
            fn = args.get(
                {"getsource": "object", "signature": "obj"}.get(name, "endpoint")
            )
            # Triton reads signatures while constructing the very wrapper
            # owned by the adapter. Other reflection is still a hard veto.
            parent = sys._getframe(1).f_back
            caller = parent.f_globals.get("__name__", "") if parent else ""
            if name == "signature" and caller.startswith("triton."):
                return
            # A bound method can hold a callable without __code__ (e.g. an
            # LRU cache). Read wrapper metadata without invoking descriptors.
            if type(fn) is MethodType:
                fn = fn.__func__
                if type(fn) is not FunctionType:
                    fn = inspect.getattr_static(fn, "__wrapped__", None)
            if type(fn) is FunctionType:
                ref = self.key(fn.__code__)
                if ref:
                    (
                        self.registered
                        if name.startswith("APIRouter")
                        else self.code_as_data
                    ).add(ref)
        if not code.co_filename.startswith(self.root):
            return
        if (start := self.graph_start) is not None:
            start(code)
        stack = _SCOPES.get()
        seen = self.active.get(stack[-1]) if stack else None
        if seen is not None and seen.get(id(code)) is code:
            return
        key = self.key(code)
        if not key:
            return
        with self.lock:
            if not self.active and not self.startup:
                # One-shot local probe. Never infer activation from module import.
                if code not in self.codes or self.tool_id is None:
                    return
                mode = self.entries[key].mode
                self.record(key, {Stage.SERVE if mode == "serve" else Stage.FWD})
                # DISABLE also suppresses later *global* build events at this
                # instruction. Remove only our local subscription.
                sys.monitoring.set_local_events(self.tool_id, code, 0)
                return
            self.record(key, self.stages())
            if seen is not None:
                seen[id(code)] = code

    def monitor(self, enable):
        mon = sys.monitoring
        if self.tool_id is None and not enable:
            return
        events = mon.events
        if self.tool_id is None:
            for tid in (3, 4, 2):
                try:
                    mon.use_tool_id(tid, "sglang.live_update")
                    break
                except ValueError:
                    continue
            else:
                self.gap = True
                raise RuntimeError("No monitoring tool available")
            self.tool_id = tid
            mon.register_callback(tid, events.PY_START, self.on_start)
            mon.register_callback(tid, events.PY_RESUME, self.on_start)
            mon.register_callback(tid, events.PY_RETURN, self.submitted)
            mon.register_callback(tid, events.CALL, self.on_call)
        tid = self.tool_id
        mon.set_events(tid, (events.PY_START | events.PY_RESUME) if enable else 0)
        for code in _SUBMIT:
            mon.set_local_events(tid, code, events.PY_RETURN if enable else 0)
        serving = not enable and self.armed and self.role == ProcessRole.RANK
        probing = False
        for code, key in self.codes.items():
            probe = (
                serving
                and key not in self.functions
                and self.entries[key].mode != "observed"
            )
            mon.set_local_events(tid, code, events.PY_START if probe else 0)
            probing |= probe
        if not enable and not probing:
            for event in (
                events.PY_START,
                events.PY_RESUME,
                events.PY_RETURN,
                events.CALL,
            ):
                mon.register_callback(tid, event, None)
            mon.free_tool_id(tid)
            self.tool_id = None

    def snapshot(self):
        with self.lock:
            missing = tuple(
                s
                for s in _REQUIRED_BY_ROLE.get(self.role, ())
                if s not in self.completed
            )
            loaded = {
                k.split("::")[0] for k in self.functions.keys() | self.entries.keys()
            }
            for module in sys.modules.copy().values():
                if isinstance(module, type(sys)):
                    path = vars(module).get("__file__")
                    if isinstance(path, str) and path.startswith(self.root):
                        loaded.add(path[len(self.root) :])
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
                functions={k: dict(v) for k, v in self.functions.items()},
                loaded_files=tuple(sorted(loaded)),
                registered=tuple(sorted(self.registered)),
                code_as_data=tuple(sorted(self.code_as_data)),
                worker_sources=tuple(sorted(self.worker_sources)),
                loaded_kernels=tuple(sorted(self.kernels)),
                weight_manifest_version=self.weight_manifest_version,
                live_entries=self.entries.copy(),
            )

    def flush(self):
        if self.out_dir:
            path = Path(self.out_dir, f"record-{os.getpid()}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(msgspec.json.encode(self.snapshot()))
            tmp.replace(path)


def arm(out_dir: str) -> None:
    global _STATE
    if not hasattr(sys, "monitoring"):
        raise RuntimeError("Live update requires Python 3.12+")
    if _STATE is not None:
        _STATE.armed = True
        return
    # A sitecustomize launcher may have loaded this module by file path.
    # Engine decorators must refer to the very same recorder.
    module = sys.modules.setdefault(
        "sglang.srt.live_update.recorder", sys.modules[__name__]
    )
    if module is not sys.modules[__name__]:
        raise RuntimeError("A different recorder is already imported")
    root = (
        _launch_setting("SGLANG_LIVE_UPDATE_PKG_ROOT")
        or Path(__file__).resolve().parents[2]
    )
    state = _RecorderState(out_dir, root)
    state.gap = any(
        isinstance(
            getattr(
                m := sys.modules.get("sglang." + p[:-3].replace("/", ".")),
                "__file__",
                None,
            ),
            str,
        )
        and os.path.abspath(m.__file__).startswith(state.root)
        for p, _ in STAGE_MARKERS
    )
    _STATE = state
    state.startup = True
    state.monitor(True)


def _current():
    if _STATE is None:
        raise RuntimeError("Recorder not armed")
    return _STATE


def bind_process(role: ProcessRole, rank: int = 0) -> None:
    state = _current()
    state.role, state.rank = role, rank


def generation() -> int:
    return _current().generation


def finish_warmup() -> bool:
    if _STATE is None:
        return False
    state = _STATE
    with state.lock:
        state.startup = False
        if not state.sealed:
            state.entries = MappingProxyType(state.entries.copy())
            state.sealed = True
        if not state.active:
            state.monitor(False)
        state.flush()
        return state.snapshot().coverage_complete


def disarm() -> None:
    if _STATE is not None:
        state = _STATE
        with state.lock:
            state.armed = state.startup = False
            state.gap = True
            state.monitor(False)
            state.flush()


@contextlib.contextmanager
def capture_scope(stage: Stage = Stage.GRAPHS) -> Iterator[None]:
    state = _STATE
    if state is None:
        yield
        return
    scope = _Scope(stage)
    with state.lock:
        if not state.active:
            if not state.startup:
                state.monitor(True)
            state.watch_raw_threads(True)
        stack = _SCOPES.get()
        token = _SCOPES.set((*state.scopes(), scope))
        parent = stack[-1] if stack else None
        state.active[scope] = (
            state.active.get(parent, {}) if parent and parent.stage is stage else {}
        )
    complete = False
    try:
        yield
        complete = True
    finally:
        _SCOPES.reset(token)
        with state.lock:
            del state.active[scope]
            state.gap |= not complete or scope.escaped()
            scope.pending.clear()
            if complete:
                state.completed.add(stage)
            state.epoch += 1
            if not state.active and state.tool_id is not None:
                state.watch_raw_threads(False)
                if not state.startup:
                    state.monitor(False)
                    if state.sealed:
                        state.flush()


def _filter_events(stack, tid, state, probe, seen):
    """Route potential hits through the unchanged Python callbacks."""
    mon = sys.monitoring
    dispatch = probe.make_recorder(
        state.on_start,
        state.on_call,
        state.graph_calls,
        vars(_thread),
        "start_new_thread",
        state.uvloop,
        state.root,
        state.root + "srt/live_update/",
        frozenset((_JIT_RUN, *_REFLECTION)),
        _SCOPES,
        state.active,
        seen,
    )
    for event in (mon.events.PY_START, mon.events.PY_RESUME, mon.events.CALL):
        old = mon.register_callback(tid, event, dispatch)
        stack.callback(mon.register_callback, tid, event, old)


@contextlib.contextmanager
def observe_returns(select, callback, *, producers=None, calls=None, probe=None):
    """Share the recorder's start events for one CUDA graph capture.

    A selector examines immutable bytecode. Remember misses as well as hits,
    but never cache return values or suppress other monitoring tools.
    """
    state = _current()
    mon = sys.monitoring
    tid = state.tool_id
    if (
        tid is None
        or not (mon.get_events(tid) & mon.events.PY_START)
        or state.graph_start is not None
    ):
        yield False
        return
    owner = threading.get_ident()
    seen, selected = {}, {}

    def start(code):
        ident = id(code)
        if ident in seen or threading.get_ident() != owner:
            return
        seen[ident] = code  # keep id() unique until capture ends
        key = state.key(code)
        if key is None:
            return
        producer = producers.get(key) if producers else None
        if producer is None and not select(key, code):
            return
        previous = mon.get_local_events(tid, code)
        selected[ident] = key, producer, previous
        events = previous | mon.events.PY_RETURN
        if calls and producer is None:
            for pos, handler in calls(key, code).items():
                state.graph_calls[ident, pos] = (owner, handler)
                events |= mon.events.CALL
        mon.set_local_events(tid, code, events)

    def returned(code, value):
        hit = selected.get(id(code))
        if hit is None:
            return False
        if threading.get_ident() == owner:
            key, producer, _ = hit
            if producer is None:
                callback(key, value)
            else:
                # submitted -> returning producer -> its direct caller
                caller = sys._getframe(2).f_back
                parent = caller and selected.get(id(caller.f_code))
                if parent and parent[1] is None:
                    producer(parent[0], caller.f_code, caller.f_lasti, value)
        return True

    state.graph_start, state.graph_return = start, returned
    try:
        with contextlib.ExitStack() as stack:
            if probe is not None and state.active:
                _filter_events(stack, tid, state, probe, seen)
            yield True
    finally:
        state.graph_start = state.graph_return = None
        state.graph_calls.clear()
        for ident, (_, _, previous) in selected.items():
            mon.set_local_events(tid, seen[ident], previous)
        seen.clear()
        selected.clear()


def record_weight_peer(pid):
    if _STATE and (version := _launch_setting("SGLANG_LIVE_UPDATE_WEIGHT_GEN")):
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
    # Check the live scope again at the rank barrier, without copying all records.
    state = _STATE
    return bool(state and (state.gap or state.active))


def snapshot() -> StageRecord | None:
    return _STATE.snapshot() if _STATE else None


def serving_snapshot() -> StageRecord:
    state = _current()
    if not state.sealed:
        finish_warmup()
    return state.snapshot()


def load_records(paths: Sequence[str]) -> list[StageRecord]:
    files = set()
    for path in map(Path, paths):
        files.update(path.glob("record-*.json") if path.is_dir() else [path])
    return [
        msgspec.json.decode(p.read_bytes(), type=StageRecord) for p in sorted(files)
    ]
