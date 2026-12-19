"""The scheduler RPCs: swap the model's forward and recapture its decode CUDA graphs.

``hot_reload_forward`` makes every scheduler load ``path``, call its
``make_forward(original_forward)``, serve the callable it returns and recapture
the decode CUDA graphs. ``restore_forward`` serves the original forward again.
Prefill must run eager (``--disable-prefill-cuda-graph``): prefill CUDA graphs
replay the decoder layers and never call ``model.forward``. Wrap the new forward
with ``functools.wraps(original_forward)``; callers inspect its signature.

Every TP rank checks the same preconditions and agrees before any rank changes
state, and a rank that cannot get back to a captured graph stops the engine
instead of serving. A capture issues TP collectives, so a rank it fails on can
leave a peer blocked on one it never joins: before the ranks compare how their
captures went, each waits a bounded time for every rank to finish capturing,
and a rank that stops waiting stops the engine.

The loaded code runs inside the engine's processes, so a swap refuses what
restoring the original callable cannot undo:

- a ``make_forward`` that moves, reshapes or replaces a parameter;
- process state (see ``ProcessStateGuard``) that differs once the original
  forward is back, whether it was restored or kept after a refused candidate.

Anything else a candidate changes outside the callable it returns survives the
restore unless its module defines ``teardown()``. It runs on every rank before
an earlier forward is captured again: at ``restore_forward``, and when the
candidate is refused at build or its capture is rejected. A teardown that
raises on any rank stops the engine, and so does a failed capture once a
restore's teardown has run.

A recapture captures custom all-reduce through its init-time input buffer (see
``custom_allreduce``), so an engine can recapture without a limit.
"""

import contextlib
import datetime
import functools
import hashlib
import importlib.util
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist

from . import custom_allreduce
from .process_state_guard import ProcessStateGuard

ORIGINAL = "original"
BUILD_TIMEOUT_ENV = "SGLANG_FORWARD_HOT_RELOAD_BUILD_TIMEOUT_S"
DEFAULT_BUILD_TIMEOUT_S = 60.0
CAPTURE_EXIT_TIMEOUT_ENV = "SGLANG_FORWARD_HOT_RELOAD_CAPTURE_EXIT_TIMEOUT_S"
DEFAULT_CAPTURE_EXIT_TIMEOUT_S = 300.0

logger = logging.getLogger(__name__)


def _enabled() -> bool:
    return os.environ.get("SGLANG_FORWARD_HOT_RELOAD") == "1"


def _parallel():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel()


def parameter_layout(model) -> tuple:
    return tuple(
        (name, p.data_ptr(), tuple(p.shape), tuple(p.stride()), p.dtype)
        for name, p in model.named_parameters()
    )


def _module_name(sha256: str) -> str:
    return f"_sglang_forward_{sha256}"


def load_make_forward(path: str, sha256: str):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != sha256:
        raise ValueError(f"{path} does not match sha256 {sha256}")
    name = _module_name(sha256)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module.make_forward


class ForwardSlot:
    """The forward state of one model runner."""

    def __init__(self, model):
        self.original = model.forward
        self.active = ORIGINAL
        self.layout = parameter_layout(model)
        self.guard = ProcessStateGuard(torch)
        # True while no verified captured graph matches the served forward.
        self.broken = False
        self.calls = _no_calls()
        self.draft = None


def _no_calls() -> dict:
    return {"capture": 0, "eager": 0, "eager_fallback": 0}


def _counted(candidate, original, calls: dict, eager_fallback: bool):
    """The served forward: ``candidate``, with this rank's calls counted.

    With ``eager_fallback`` an eager call the candidate raises on runs the
    original forward instead; calls under capture stay strict. Ranks that fall
    back on different calls issue different collectives and can wait on each
    other until the watchdog fires.
    """
    # The draft owns this wrapper. Capturing the draft itself would leave a
    # cycle that a frozen heap cannot collect after restore or rejection.
    has_cuda = torch.cuda.is_available()

    @functools.wraps(original)
    def forward(*args, **kwargs):
        if has_cuda and torch.cuda.is_current_stream_capturing():
            calls["capture"] += 1
            return candidate(*args, **kwargs)
        calls["eager"] += 1
        if not eager_fallback:
            return candidate(*args, **kwargs)
        try:
            return candidate(*args, **kwargs)
        except Exception:
            if not calls["eager_fallback"]:
                logger.exception(
                    "candidate forward failed eagerly; serving the original"
                )
            calls["eager_fallback"] += 1
            return original(*args, **kwargs)

    return forward


@contextlib.contextmanager
def _deadline(seconds):
    """Raise ``TimeoutError`` in this thread after ``seconds``.

    A signal only interrupts Python code, and only in the main thread: elsewhere
    there is no deadline.
    """
    if not seconds or threading.current_thread() is not threading.main_thread():
        yield
        return

    def expired(signum, frame):
        raise TimeoutError(f"building the candidate took longer than {seconds:g} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _slot(runner) -> ForwardSlot:
    slot = getattr(runner, "forward_hot_reload_slot", None)
    if slot is None:
        slot = runner.forward_hot_reload_slot = ForwardSlot(runner.model)
    return slot


def _has_prefill_graph(runner) -> bool:
    graph = getattr(runner, "prefill_cuda_graph_runner", None)
    return graph not in (None, getattr(runner, "eager_runner", None))


def _recapture(runner, *, draft=False) -> None:
    if _has_prefill_graph(runner):
        # Full and breakable prefill graphs replay the decoder layers, not
        # model.forward, and piecewise ones are compiled from it once.
        raise NotImplementedError(
            "cannot recapture prefill CUDA graphs; launch with "
            "--disable-prefill-cuda-graph"
        )
    with custom_allreduce.copy_in():
        if draft:
            # A failed capture can clear the draft graph. The generic
            # recapture helper skips graphless drafts outside their placement
            # scopes. Here we already validated ownership and entered them.
            runner.init_decode_cuda_graph()
        else:
            runner.recapture_decode_cuda_graph()


def _all_ranks(scheduler, check, *, collective=False):
    """Run ``check`` on every TP rank; raise on every rank if one raised or the
    ranks returned different values, so that no rank goes on alone.

    A ``collective`` check (a capture) issues TP collectives: if it raises on one
    rank, a peer can block on a collective that rank never joins and never reach
    the gather, so every rank first waits for every rank to finish ``check``.
    """
    try:
        value, error = check(), None
    except Exception as exc:
        value, error = None, f"{type(exc).__name__}: {exc}"
    group = scheduler.tp_group.cpu_group
    if collective:
        _await_every_rank(group, error)
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, (value, error), group=group)
    if any(error for _, error in reports):
        raise RuntimeError(f"rank checks failed: {reports}")
    if any(report != reports[0] for report in reports):
        raise RuntimeError(f"ranks disagree: {reports}")
    return value


def _await_every_rank(group, error) -> None:
    seconds = float(
        os.environ.get(CAPTURE_EXIT_TIMEOUT_ENV, DEFAULT_CAPTURE_EXIT_TIMEOUT_S)
    )
    try:
        dist.monitored_barrier(
            group=group,
            timeout=datetime.timedelta(seconds=seconds),
            wait_all_ranks=True,
        )
    except Exception as exc:
        # SystemExit escapes handle_rpc_request's handler: a rank that did not
        # arrive is blocked in a collective, and only stopping the engine ends it.
        raise SystemExit(
            f"a TP rank did not finish capturing within {seconds:g} s "
            f"(this rank: {error or 'finished'}): {exc}"
        ) from exc


def _every_rank(scheduler, value) -> list:
    group = scheduler.tp_group.cpu_group
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def _teardown(name):
    module = sys.modules.get(_module_name(name))
    return getattr(module, "teardown", None) if module is not None else None


def _unwind(scheduler, name, what: str) -> None:
    """Run candidate ``name``'s teardown() on every rank that loaded it, so that
    what its module and make_forward changed does not outlive it."""

    def run():
        teardown = _teardown(name)
        if teardown is not None:
            teardown()

    try:
        _all_ranks(scheduler, run)
    except RuntimeError as exc:
        # The ranks are left in unknown, possibly different states.
        raise SystemExit(f"{what}, and its teardown() failed: {exc}") from exc


def _report(scheduler, status_dir, result: dict) -> str:
    text = json.dumps(result)
    if status_dir is not None:
        rank = dist.get_rank(scheduler.tp_group.cpu_group)
        dest = Path(status_dir) / f"rank-{rank}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(dest)
    return text


def _cpu_backend(scheduler) -> str:
    return dist.get_backend(scheduler.tp_group.cpu_group)


def _preflight(scheduler, runner, slot):
    if not _enabled():
        raise RuntimeError(
            "set SGLANG_FORWARD_HOT_RELOAD=1 in the engine's environment"
        )
    parallel = _parallel()
    # Ranks agree within their TP group only, so two DP ranks (replicas or
    # attention DP groups) could go on serving different forwards.
    if parallel.num_dp_ranks > 1 or parallel.pp_size > 1:
        raise RuntimeError("forward hot reload supports tensor parallelism only")
    backend = _cpu_backend(scheduler)
    if backend != dist.Backend.GLOO:
        # The capture exit check is a monitored barrier, which only Gloo has.
        raise RuntimeError(
            f"forward hot reload needs a Gloo TP CPU group, not {backend}"
        )
    if _has_prefill_graph(runner):
        # Prefill graphs replay the decoder layers and never call model.forward,
        # so a swapped forward would be skipped on prefill.
        raise RuntimeError(
            "forward hot reload needs eager prefill: launch with "
            "--disable-prefill-cuda-graph"
        )
    if slot.broken:
        raise RuntimeError("an earlier swap left this engine without a known forward")
    if not scheduler.is_fully_idle():
        raise RuntimeError("the engine is serving requests")
    return slot.active


def _check_layout(runner, slot):
    if parameter_layout(runner.model) != slot.layout:
        raise RuntimeError("parameter storage changed")


def _verify_original(scheduler, slot, what: str) -> None:
    # A candidate's module code has run even when the candidate was refused, so
    # the original forward must not go on serving in a state it left behind.
    try:
        _all_ranks(scheduler, slot.guard.verify)
    except RuntimeError as exc:
        slot.broken = True
        raise SystemExit(f"{what} but {exc}") from exc


class _DSparkDraft:
    """A draft forward paired with a target until restore or rollback."""

    def __init__(self, scheduler):
        worker = getattr(scheduler, "draft_worker", None)
        if worker is None:
            raise RuntimeError("make_draft_forward requires DSpark")
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        if not isinstance(worker, DSparkWorkerV2) or not worker._hosts_draft:
            raise RuntimeError("every TP rank must host a DSpark draft")
        self.worker = worker
        self.runner = worker.draft_model_runner
        self.original = self.runner.model.forward
        self.layout = parameter_layout(self.runner.model)
        self.calls = _no_calls()
        self.check()

    def check(self):
        runner = self.worker.draft_model_runner
        graph = runner.decode_cuda_graph_runner
        if (
            runner is not self.runner
            or graph is None
            or graph is runner.eager_runner
            or _has_prefill_graph(runner)
        ):
            raise RuntimeError("DSpark requires a draft decode graph and eager prefill")
        _check_layout(self.runner, self)

    def recapture(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            draft_pp_context,
        )

        # Reuse the sampler hooks installed at startup. Worker initialization
        # would append them again. The draft has its own parallel placement.
        with draft_pp_context(), self.worker._draft_context():
            _recapture(self.runner, draft=True)
        torch.cuda.synchronize()
        self.check()


def _swap(
    scheduler, runner, slot, forward, name, *, rollback=True, draft=None
) -> float:
    def drain():
        if not scheduler.flush_cache():
            raise RuntimeError("could not flush the KV cache")
        torch.cuda.synchronize()

    _all_ranks(scheduler, drain)

    previous_name, previous = slot.active, runner.model.forward
    paired = draft or slot.draft
    if paired is not None:
        previous_draft = paired.runner.model.forward
    capture_s = None

    def capture_target():
        nonlocal capture_s
        started = time.perf_counter()
        _recapture(runner)
        torch.cuda.synchronize()
        capture_s = time.perf_counter() - started
        _check_layout(runner, slot)
        if paired is not None:
            graph = runner.decode_cuda_graph_runner
            if graph is None or graph is runner.eager_runner:
                raise RuntimeError("lost the target decode graph")

    def capture_draft():
        nonlocal capture_s
        before = paired.calls["capture"]
        started = time.perf_counter()
        paired.recapture()
        capture_s += time.perf_counter() - started
        if (
            paired.runner.model.forward is paired.forward
            and paired.calls["capture"] == before
        ):
            raise RuntimeError("DSpark capture bypassed the draft candidate")

    def capture_pair():
        _all_ranks(scheduler, capture_target, collective=True)
        if paired is not None:
            # No rank may enter draft collectives if target capture failed.
            _all_ranks(scheduler, capture_draft, collective=True)

    slot.broken = True
    runner.model.forward = forward
    if paired is not None:
        paired.runner.model.forward = draft.forward if draft else paired.original
    try:
        capture_pair()
    except Exception as rejected:
        if not rollback:
            raise
        runner.model.forward = previous
        if paired is not None:
            paired.runner.model.forward = previous_draft
        if name != previous_name:
            _unwind(scheduler, name, f"the capture was rejected ({rejected})")
            sys.modules.pop(_module_name(name), None)
        try:
            capture_pair()
        except Exception as failed:
            # SystemExit escapes handle_rpc_request's handler: a rank without a
            # captured graph for its forward must not return to generation.
            raise SystemExit(
                f"forward swap and rollback both failed: {failed}"
            ) from rejected
        slot.broken = False
        if previous_name == ORIGINAL:
            _verify_original(
                scheduler, slot, "kept the original forward after a rejected capture"
            )
        raise RuntimeError(f"kept the previous forward: {rejected}") from rejected
    slot.broken = False
    slot.active = name
    slot.draft = draft
    if previous_name not in (ORIGINAL, name):
        sys.modules.pop(_module_name(previous_name), None)
    return capture_s


def hot_reload_forward(
    scheduler,
    *,
    path: str,
    sha256: str,
    status_dir=None,
    eager_fallback: bool = False,
    build_timeout_s: float | None = None,
) -> str:
    runner = scheduler.tp_worker.model_runner
    slot = _slot(runner)
    if build_timeout_s is None:
        build_timeout_s = float(
            os.environ.get(BUILD_TIMEOUT_ENV, DEFAULT_BUILD_TIMEOUT_S)
        )

    def preflight():
        active = _preflight(scheduler, runner, slot)
        if active == ORIGINAL:
            # The engine has served on its original state and is about to leave
            # it: this is the state a later restore must find again.
            slot.guard.reference()
        elif slot.draft is not None:
            raise RuntimeError("restore the active DSpark candidate first")
        elif _teardown(active) is not None:
            # Its teardown would run before a candidate that may not load.
            raise RuntimeError(
                "restore the active candidate first: it defines teardown()"
            )
        return active

    _all_ranks(scheduler, preflight)
    forward = draft = None
    target_calls = _no_calls()

    def build():
        nonlocal forward, draft
        with _deadline(build_timeout_s):
            factory = load_make_forward(path, sha256)
            module = sys.modules[_module_name(sha256)]
            if hasattr(module, "make_draft_forward"):
                if slot.active != ORIGINAL or eager_fallback:
                    raise RuntimeError(
                        "restore first and disable eager fallback for DSpark"
                    )
                if runner.decode_cuda_graph_runner in (None, runner.eager_runner):
                    raise RuntimeError("DSpark requires a target decode graph")
                draft = _DSparkDraft(scheduler)
                fn = module.make_draft_forward(draft.original)
                if not callable(fn):
                    raise TypeError("make_draft_forward must return a callable")
                draft.forward = _counted(fn, draft.original, draft.calls, False)
            candidate = factory(slot.original)
        if not callable(candidate):
            raise TypeError("make_forward must return a callable")
        forward = _counted(candidate, slot.original, target_calls, eager_fallback)
        return draft is not None

    def check_weights():
        _check_layout(runner, slot)
        if draft is not None:
            _check_layout(draft.runner, draft)

    try:
        _all_ranks(scheduler, build)
    except Exception:
        if sha256 != slot.active:
            # make_forward may have run on some ranks.
            _unwind(scheduler, sha256, "the candidate was refused")
            sys.modules.pop(_module_name(sha256), None)
        if slot.active == ORIGINAL:
            _verify_original(
                scheduler, slot, "kept the original forward after a refused candidate"
            )
        raise
    finally:
        try:
            _all_ranks(scheduler, check_weights)
        except RuntimeError as exc:
            slot.broken = True
            raise SystemExit(f"make_forward changed the weights: {exc}") from exc
    capture_s = _swap(scheduler, runner, slot, forward, sha256, draft=draft)
    slot.calls = target_calls
    calls = _every_rank(scheduler, dict(slot.calls))
    return _report(
        scheduler,
        status_dir,
        {
            "active": sha256,
            **(
                {"draft_calls": _every_rank(scheduler, dict(draft.calls))}
                if draft
                else {}
            ),
            "capture_s": capture_s,
            "custom_ar_capture": custom_allreduce.capture_mode(),
            "calls": calls,
        },
    )


def restore_forward(scheduler, *, status_dir=None) -> str:
    runner = scheduler.tp_worker.model_runner
    slot = _slot(runner)

    def preflight():
        active = _preflight(scheduler, runner, slot)
        if slot.draft is not None:
            slot.draft.check()
        return active, slot.draft is not None

    _all_ranks(scheduler, preflight)
    capture_s = calls = custom_ar_capture = None
    if slot.active != ORIGINAL:
        custom_ar_capture = custom_allreduce.capture_mode()
        calls = _every_rank(scheduler, dict(slot.calls))
        # Every rank takes the same path, also when only some of them define
        # teardown(): the others run none inside the same gather.
        needs_teardown = _every_rank(scheduler, _teardown(slot.active) is not None)
        if not any(needs_teardown):
            capture_s = _swap(scheduler, runner, slot, slot.original, ORIGINAL)
        else:
            # Once teardown() has run the candidate cannot serve again: the
            # original forward is captured or the engine stops.
            slot.broken = True
            _unwind(scheduler, slot.active, "restoring the original forward")
            try:
                capture_s = _swap(
                    scheduler, runner, slot, slot.original, ORIGINAL, rollback=False
                )
            except Exception as exc:
                # SystemExit escapes handle_rpc_request's handler.
                raise SystemExit(
                    f"teardown() ran, but capturing the original forward failed: {exc}"
                ) from exc
        slot.calls = _no_calls()
    _verify_original(scheduler, slot, "original forward restored")
    moved = slot.guard.moved()
    return _report(
        scheduler,
        status_dir,
        {
            "active": ORIGINAL,
            "capture_s": capture_s,
            "custom_ar_capture": custom_ar_capture,
            "env_moved": [] if moved is None else moved["env"],
            "calls": calls,
        },
    )
