"""The scheduler RPCs: hot reload forwards with optional prefill graph recapture.

``hot_reload_forward`` makes every scheduler load ``path``, call its
``make_forward(original_forward)``, serve the callable it returns and recapture
the decode CUDA graphs, optionally including FULL/BREAKABLE prefill graphs.
``restore_forward`` serves the original forwards again.

Prefill graph recapture is experimental and strictly opt-in: FULL/BREAKABLE
capture inner layer_model.forward, not just the outer model.forward, so the
candidate must also define make_layer_forward(original). Both replacements are
served under the originals' signatures, which SGLang inspects.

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

``set_recapture_shapes`` limits every later recapture to some of the decode
batch sizes and prefill token counts the engine launched with, which shortens
each swap and restore; a batch then replays the next larger captured size, or
runs eager above them, and a prefill also runs eager when that size is more
than twice its token count.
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

from . import BUSY_REFUSAL, custom_allreduce
from .candidate_grid import CandidateGrid
from .prefill_recapture import (
    recapture_prefill_and_decode,
    validate_prefill_backend,
)
from .process_state_guard import ProcessStateGuard

ORIGINAL = "original"
# The shapes a swap captures when it does not name them: the slot's.
_SLOT_SHAPES = object()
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


def _graph_config():
    from sglang.srt.runtime_context import get_exec

    return get_exec().graph.cuda_graph_config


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
        # Optional body-forward binding for FULL/BREAKABLE prefill graphs.
        self.layer_owner = None
        self.original_layer_forward = None
        self.prefill_backend = None
        self.active_prefill_graphs = False
        # The decode batch sizes every recapture captures; None keeps the
        # engine's configuration. launch_decode_bs is that configuration.
        self.decode_bs = None
        self.launch_decode_bs = None
        # The same for the prefill graphs' token counts.
        self.prefill_tokens = None
        self.launch_prefill_tokens = None
        self.candidate_grid = None
        self.calls = _no_calls()


def _no_calls() -> dict:
    return {"capture": 0, "eager": 0, "eager_fallback": 0}


def _counted(candidate, slot: ForwardSlot, eager_fallback: bool):
    """The served forward: ``candidate``, with this rank's calls counted.

    With ``eager_fallback`` an eager call the candidate raises on runs the
    original forward instead; calls under capture stay strict. Ranks that fall
    back on different calls issue different collectives and can wait on each
    other until the watchdog fires.
    """
    original = slot.original
    has_cuda = torch.cuda.is_available()

    @functools.wraps(original)
    def forward(*args, **kwargs):
        if has_cuda and torch.cuda.is_current_stream_capturing():
            slot.calls["capture"] += 1
            return candidate(*args, **kwargs)
        slot.calls["eager"] += 1
        if not eager_fallback:
            return candidate(*args, **kwargs)
        try:
            return candidate(*args, **kwargs)
        except Exception:
            if not slot.calls["eager_fallback"]:
                logger.exception(
                    "candidate forward failed eagerly; serving the original"
                )
            slot.calls["eager_fallback"] += 1
            return original(*args, **kwargs)

    return forward


def _counted_layer(candidate, slot: ForwardSlot):
    """The served prefill layer forward: ``candidate``, with this rank's calls
    counted, under the original's signature, from which SGLang picks the
    arguments it captures the layer forward with."""
    has_cuda = torch.cuda.is_available()

    @functools.wraps(slot.original_layer_forward)
    def forward(*args, **kwargs):
        if has_cuda and torch.cuda.is_current_stream_capturing():
            slot.calls["layer_capture"] += 1
        else:
            slot.calls["layer_eager"] += 1
        return candidate(*args, **kwargs)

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


@contextlib.contextmanager
def _decode_batch_sizes(decode_bs):
    """Capture the decode graphs at ``decode_bs`` while open, by setting the
    configuration the decode runner reads, as the PD role switch's
    ModelRunner.ensure_decode_cuda_graphs() does; None keeps it."""
    if decode_bs is None:
        yield
        return
    config = _graph_config()
    configured = config.decode.bs
    config.decode.bs = list(decode_bs)
    try:
        yield
    finally:
        config.decode.bs = configured


@contextlib.contextmanager
def _prefill_token_counts(prefill_tokens):
    """The same for the token counts the prefill runner captures."""
    if prefill_tokens is None:
        yield
        return
    config = _graph_config()
    configured = config.prefill.bs
    config.prefill.bs = list(prefill_tokens)
    try:
        yield
    finally:
        config.prefill.bs = configured


def _recapture(
    runner, *, prefill_backend=None, decode_bs=None, prefill_tokens=None
) -> None:
    if prefill_backend is None and _has_prefill_graph(runner):
        raise NotImplementedError(
            "cannot recapture prefill graphs without prefill_graphs=True; "
            "launch with --disable-prefill-cuda-graph for decode-only reload"
        )
    with custom_allreduce.copy_in(), _decode_batch_sizes(decode_bs):
        if prefill_backend is not None:
            with _prefill_token_counts(prefill_tokens):
                recapture_prefill_and_decode(runner, expected_backend=prefill_backend)
        else:
            runner.recapture_decode_cuda_graph()


def _captured_decode_bs(runner) -> list:
    return list(runner.decode_cuda_graph_capture_bs)


def _captured_prefill_tokens(runner) -> list:
    if not _has_prefill_graph(runner):
        return []
    return list(runner.prefill_cuda_graph_runner.capture_num_tokens)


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


def _preflight(scheduler, runner, slot, *, prefill_graphs=False):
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
        if not prefill_graphs:
            raise RuntimeError(
                "forward hot reload needs eager prefill unless "
                "prefill_graphs=True (experimental)"
            )
        prefill_backend = validate_prefill_backend(runner)
        owner = runner.prefill_cuda_graph_runner.layer_model
        if owner is runner.model:
            # Its forward is the outer one, which the swap binds on its own.
            raise RuntimeError("the prefill graph's layer model is the model itself")
        if slot.layer_owner is None:
            slot.layer_owner = owner
            slot.original_layer_forward = owner.forward
            slot.prefill_backend = prefill_backend
        elif owner is not slot.layer_owner or prefill_backend != slot.prefill_backend:
            raise RuntimeError("prefill layer owner/backend changed since admission")
    elif prefill_graphs:
        # make_layer_forward would be served nowhere and measured as the original.
        raise RuntimeError(
            "prefill_graphs=True needs FULL or BREAKABLE prefill graphs; "
            "this engine runs prefill eagerly"
        )
    if slot.broken:
        raise RuntimeError("an earlier swap left this engine without a known forward")
    if not scheduler.is_fully_idle():
        raise RuntimeError(BUSY_REFUSAL)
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


def _swap(
    scheduler,
    runner,
    slot,
    forward,
    name,
    *,
    layer_forward=None,
    prefill_graphs=False,
    rollback=True,
    decode_bs=_SLOT_SHAPES,
    prefill_tokens=_SLOT_SHAPES,
) -> float:
    def drain():
        if not scheduler.flush_cache():
            raise RuntimeError("could not flush the KV cache")
        torch.cuda.synchronize()

    _all_ranks(scheduler, drain)

    previous_name, previous = slot.active, runner.model.forward
    previous_layer = slot.layer_owner.forward if prefill_graphs else None
    if prefill_graphs and (layer_forward is None or slot.layer_owner is None):
        raise RuntimeError("prefill reload requires a layer forward binding")
    if decode_bs is _SLOT_SHAPES:
        decode_bs = slot.decode_bs
    if prefill_tokens is _SLOT_SHAPES:
        prefill_tokens = slot.prefill_tokens
    capture_s = None

    def recapture(*, batch_sizes, token_counts):
        nonlocal capture_s
        started = time.perf_counter()
        _recapture(
            runner,
            prefill_backend=slot.prefill_backend if prefill_graphs else None,
            decode_bs=batch_sizes,
            prefill_tokens=token_counts,
        )
        if prefill_graphs and (
            runner.prefill_cuda_graph_runner.layer_model is not slot.layer_owner
        ):
            raise RuntimeError("recapture changed the prefill layer owner")
        torch.cuda.synchronize()
        capture_s = time.perf_counter() - started
        _check_layout(runner, slot)

    slot.broken = True
    runner.model.forward = forward
    if prefill_graphs:
        slot.layer_owner.forward = layer_forward
    try:
        _all_ranks(
            scheduler,
            lambda: recapture(batch_sizes=decode_bs, token_counts=prefill_tokens),
            collective=True,
        )
    except Exception as rejected:
        if not rollback:
            raise
        runner.model.forward = previous
        if prefill_graphs:
            slot.layer_owner.forward = previous_layer
        if name != previous_name:
            _unwind(scheduler, name, f"the capture was rejected ({rejected})")
            sys.modules.pop(_module_name(name), None)
        try:
            # The previous forward goes back to the shapes it was captured at.
            _all_ranks(
                scheduler,
                lambda: recapture(
                    batch_sizes=slot.decode_bs, token_counts=slot.prefill_tokens
                ),
                collective=True,
            )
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
    slot.active_prefill_graphs = bool(prefill_graphs)
    slot.decode_bs = decode_bs
    slot.prefill_tokens = prefill_tokens
    if previous_name not in (ORIGINAL, name):
        sys.modules.pop(_module_name(previous_name), None)
    return capture_s


def hot_reload_forward(
    scheduler,
    *,
    path: str,
    sha256: str,
    status_dir=None,
    prefill_graphs=False,
    eager_fallback: bool = False,
    build_timeout_s: float | None = None,
    candidate_buckets=None,
) -> str:
    if prefill_graphs and eager_fallback:
        # The fallback runs the original outer forward, which reaches the
        # candidate layer forward again.
        raise ValueError("eager_fallback=True cannot cover a prefill layer candidate")
    if prefill_graphs and candidate_buckets is not None:
        raise ValueError(
            "candidate_buckets cannot be combined with prefill_graphs=True"
        )
    if isinstance(candidate_buckets, str):
        candidate_buckets = json.loads(candidate_buckets)
    runner = scheduler.tp_worker.model_runner
    slot = _slot(runner)
    if build_timeout_s is None:
        build_timeout_s = float(
            os.environ.get(BUILD_TIMEOUT_ENV, DEFAULT_BUILD_TIMEOUT_S)
        )

    grid = None

    def preflight():
        nonlocal grid
        active = _preflight(scheduler, runner, slot, prefill_graphs=prefill_graphs)
        if active == ORIGINAL:
            # The engine has served on its original state and is about to leave
            # it: this is the state a later restore must find again.
            slot.guard.reference()
        elif _teardown(active) is not None:
            # Its teardown would run before a candidate that may not load.
            raise RuntimeError(
                "restore the active candidate first: it defines teardown()"
            )
        if candidate_buckets is not None:
            if active != ORIGINAL:
                raise RuntimeError(
                    "restore the original forward before using candidate_buckets"
                )
            grid = CandidateGrid(scheduler, runner, candidate_buckets)
        return active

    _all_ranks(scheduler, preflight)
    forward = None
    layer_forward = None

    def build():
        nonlocal forward, layer_forward
        with _deadline(build_timeout_s):
            candidate = load_make_forward(path, sha256)(slot.original)
            if not callable(candidate):
                raise TypeError("make_forward must return a callable")
            if prefill_graphs:
                module = sys.modules[_module_name(sha256)]
                factory = getattr(module, "make_layer_forward", None)
                if not callable(factory):
                    raise TypeError(
                        "prefill_graphs=True requires make_layer_forward(original) "
                        "in addition to make_forward(original)"
                    )
                layer_candidate = factory(slot.original_layer_forward)
                if not callable(layer_candidate):
                    raise TypeError("make_layer_forward must return a callable")
                layer_forward = _counted_layer(layer_candidate, slot)
        forward = _counted(candidate, slot, eager_fallback)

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
            _all_ranks(scheduler, lambda: _check_layout(runner, slot))
        except RuntimeError as exc:
            slot.broken = True
            raise SystemExit(f"make_forward changed the weights: {exc}") from exc
    slot.calls = _no_calls()
    if prefill_graphs:
        slot.calls.update(layer_capture=0, layer_eager=0)
    swap_decode_bs = list(grid.buckets) if grid is not None else _SLOT_SHAPES
    capture_s = _swap(
        scheduler,
        runner,
        slot,
        forward,
        sha256,
        layer_forward=layer_forward,
        prefill_graphs=prefill_graphs,
        decode_bs=swap_decode_bs,
    )
    if grid is not None:
        slot.candidate_grid = grid
        try:
            _all_ranks(scheduler, lambda: grid.check(scheduler, runner, reduced=True))
        except Exception:
            slot.candidate_grid = None
            restore_swap = functools.partial(
                _swap,
                scheduler,
                runner,
                slot,
                slot.original,
                ORIGINAL,
                layer_forward=slot.original_layer_forward,
                prefill_graphs=slot.active_prefill_graphs,
                decode_bs=None,
            )
            needs_teardown = _every_rank(scheduler, _teardown(slot.active) is not None)
            if any(needs_teardown):
                slot.broken = True
                _unwind(
                    scheduler,
                    slot.active,
                    "rolling back a failed candidate_buckets check",
                )
            try:
                restore_swap(rollback=False)
            except Exception as exc:
                slot.broken = True
                raise SystemExit(
                    "candidate_buckets check failed, and restoring the original "
                    f"forward failed: {exc}"
                ) from exc
            slot.calls = _no_calls()
            _verify_original(
                scheduler,
                slot,
                "original forward restored after failed candidate_buckets check",
            )
            raise
    calls = _every_rank(scheduler, dict(slot.calls))
    return _report(
        scheduler,
        status_dir,
        {
            "active": sha256,
            "capture_s": capture_s,
            "prefill_backend": slot.prefill_backend if prefill_graphs else None,
            "prefill_tokens": _captured_prefill_tokens(runner),
            "decode_bs": _captured_decode_bs(runner),
            "custom_ar_capture": custom_allreduce.capture_mode(),
            "calls": calls,
        },
    )


def restore_forward(scheduler, *, status_dir=None) -> str:
    runner = scheduler.tp_worker.model_runner
    slot = _slot(runner)
    _all_ranks(
        scheduler,
        lambda: _preflight(
            scheduler, runner, slot, prefill_graphs=_has_prefill_graph(runner)
        ),
    )
    capture_s = calls = custom_ar_capture = None
    if slot.active != ORIGINAL:
        custom_ar_capture = custom_allreduce.capture_mode()
        calls = _every_rank(scheduler, dict(slot.calls))
        active_grid = slot.candidate_grid
        restore_decode_bs = None if active_grid is not None else _SLOT_SHAPES
        swap = functools.partial(
            _swap,
            scheduler,
            runner,
            slot,
            slot.original,
            ORIGINAL,
            layer_forward=slot.original_layer_forward,
            prefill_graphs=slot.active_prefill_graphs,
            decode_bs=restore_decode_bs,
        )
        # Every rank takes the same path, also when only some of them define
        # teardown(): the others run none inside the same gather.
        needs_teardown = _every_rank(scheduler, _teardown(slot.active) is not None)
        if not any(needs_teardown):
            capture_s = swap()
        else:
            # Once teardown() has run the candidate cannot serve again: the
            # original forward is captured or the engine stops.
            slot.broken = True
            _unwind(scheduler, slot.active, "restoring the original forward")
            try:
                capture_s = swap(rollback=False)
            except Exception as exc:
                # SystemExit escapes handle_rpc_request's handler.
                raise SystemExit(
                    f"teardown() ran, but capturing the original forward failed: {exc}"
                ) from exc
        if active_grid is not None:
            _all_ranks(
                scheduler, lambda: active_grid.check(scheduler, runner, reduced=False)
            )
            slot.candidate_grid = None
        slot.calls = _no_calls()
    _verify_original(scheduler, slot, "original forward restored")
    moved = slot.guard.moved()
    return _report(
        scheduler,
        status_dir,
        {
            "active": ORIGINAL,
            "capture_s": capture_s,
            "prefill_tokens": _captured_prefill_tokens(runner),
            "decode_bs": _captured_decode_bs(runner),
            "custom_ar_capture": custom_ar_capture,
            "env_moved": [] if moved is None else moved["env"],
            "calls": calls,
        },
    )


def _sizes(sizes):
    """Sorted unique sizes from a list, or from the JSON list an RPC carries."""
    if isinstance(sizes, str):
        sizes = json.loads(sizes)
    return None if sizes is None else sorted({int(size) for size in sizes})


def _some_of(*, name, sizes, launch):
    if sizes is not None and (not sizes or not set(sizes) <= set(launch)):
        raise ValueError(f"{name} {sizes} must be some of the launch sizes {launch}")


def set_recapture_shapes(
    scheduler, *, decode_bs=None, prefill_tokens=None, status_dir=None
) -> str:
    """Recapture the original forward's decode graphs at ``decode_bs``, some of
    the batch sizes the engine launched with, and its prefill graphs, if any,
    at ``prefill_tokens``, some of the token counts it launched with; every
    later swap, rollback and restore captures them too. None goes back to the
    launch configuration. Set them before measuring the original, so that both
    sides of a comparison replay the same shapes."""
    runner = scheduler.tp_worker.model_runner
    slot = _slot(runner)
    prefill_graphs = _has_prefill_graph(runner)
    decode_bs = _sizes(decode_bs)
    prefill_tokens = _sizes(prefill_tokens)

    def preflight():
        active = _preflight(scheduler, runner, slot, prefill_graphs=prefill_graphs)
        if active != ORIGINAL:
            raise RuntimeError(
                "restore the original forward before changing the recapture shapes"
            )
        if decode_bs is not None and slot.launch_decode_bs is None:
            slot.launch_decode_bs = sorted(_graph_config().decode.bs)
        _some_of(name="decode_bs", sizes=decode_bs, launch=slot.launch_decode_bs)
        if prefill_tokens is not None:
            if not prefill_graphs:
                raise RuntimeError("the engine captures no prefill graphs")
            if slot.launch_prefill_tokens is None:
                slot.launch_prefill_tokens = sorted(_graph_config().prefill.bs)
        _some_of(
            name="prefill_tokens",
            sizes=prefill_tokens,
            launch=slot.launch_prefill_tokens,
        )
        return decode_bs, prefill_tokens

    _all_ranks(scheduler, preflight)
    capture_s = _swap(
        scheduler,
        runner,
        slot,
        slot.original,
        ORIGINAL,
        layer_forward=slot.original_layer_forward if prefill_graphs else None,
        prefill_graphs=prefill_graphs,
        decode_bs=decode_bs,
        prefill_tokens=prefill_tokens,
    )
    _verify_original(scheduler, slot, "original forward recaptured")
    return _report(
        scheduler,
        status_dir,
        {
            "active": ORIGINAL,
            "capture_s": capture_s,
            "prefill_tokens": _captured_prefill_tokens(runner),
            "decode_bs": _captured_decode_bs(runner),
        },
    )
