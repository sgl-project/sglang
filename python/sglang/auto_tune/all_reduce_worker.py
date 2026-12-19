"""Time one all-reduce backend at each message size and keep every timed call.

    python -m torch.distributed.run --standalone --nproc_per_node=8 -m sglang.auto_tune.all_reduce_worker \
        --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
        --mode graph --sizes 32768 1048576 --raw-results-dir raw_results

``round`` starts this under torchrun, one rank per GPU; this file is what every rank runs. ``--reduce-backend`` is a
full class name from the communicator scan. ``--mode eager`` times each call as it is launched from Python (the server
does that for prefill: a custom all-reduce copies its input into the registered staging buffer first, and the copy is
part of the time). ``--mode graph`` captures ``--ingraph-calls`` calls into a CUDA graph inside the backend's capture
context and times each replay (a captured custom all-reduce reads its input in place, which is what a decode replay
runs).

``main`` opens the backend once, calls ``run_backend`` for every size, gathers the rows of all ranks on rank 0 and
writes one CSV with a meta file beside it (see ``round``), which ``summary_round`` reads. ``run_backend`` is the
measurement of one size on one rank: it checks the precision, runs ``--warmup`` calls or replays, then ``--n-iter``
timed ones in bursts of ``--burst``, queued back to back behind a spin kernel of ``--spin-time`` microseconds
(``time_bursts``). The first call of every burst is dropped. A kept call is one row per rank, with ``t0`` and ``t1`` its
start and end on the host clock; the summary takes the last arrival over the ranks from them. Nothing is averaged here.

Which backends compete is whatever the SGLang and AITER scans find that ``open_backend`` can construct. A class that
offers quantization regimes (HIP QuickReduce, FlyDSL) runs the requested quant if it is one of its own regimes.
Otherwise it runs its lossless default FP when it has one; a class whose only regimes are lossy (FlyDSL's INT4) is left
out. A backend that declines a size, or that cannot be opened here, is a note and a skip, not a failed run.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import gc
import importlib
import inspect
import math
import os
import shlex
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    TextIO,
    Tuple,
    TypeVar,
    cast,
)

import msgspec
import torch
import torch.distributed as dist
from torch.cuda import CUDAGraph
from torch.distributed import ProcessGroup

from sglang.auto_tune.aiter_comms import ScannedParams, unscanned_source
from sglang.auto_tune.round import (
    MODES,
    add_note,
    add_run_arguments,
    collect_meta,
    parse_checked,
    plan_scanned_backends,
    scan_kwargs,
    write_results,
)

# ---------------------------------------------------------------------------
# The backend, and how it is opened
# ---------------------------------------------------------------------------


_Answer = TypeVar("_Answer")


class CommFacts(msgspec.Struct, frozen=True):
    """What one constructed communicator offers, read once.

    The classes the scan finds share no base: one has ``disabled``, another ``available``, some a ``capture`` context
    and some not. Every field here is always set, so the code that opens and times a backend reads a field instead of
    asking an object it does not own whether it has an attribute.

    ``min_bytes`` is the size the kernel starts at, ``staging_bytes`` the IPC pool a call that bypasses the class's
    own size check copies through, and ``disabled`` and ``available`` are what the class reports about itself, or
    None when it reports neither. ``enable`` is the scope that turns the collective on for a class that keeps one,
    and ``capture`` the scope a graph is captured in, both None for a class that brings neither. The ``has_`` fields
    say which optional method the class brings;
    ``tracks_capturing`` says it keeps a ``_IS_CAPTURING`` flag, whose value changes when ``capture`` is entered and
    so is read at call time, not here.
    """

    min_bytes: int
    staging_bytes: int
    device: Optional[torch.device]
    disabled: Optional[bool]
    available: Optional[bool]
    tms_cudagraph: bool
    register_for_capturing: bool
    tracks_capturing: bool
    has_past_cap_impl: bool
    has_plain_all_reduce: bool
    has_preload: bool
    has_symm_mem_check: bool
    has_mscclpp_check: bool
    has_custom_ar_check: bool
    capture: Optional[Callable[[], ContextManager[None]]]
    enable: Optional[Callable[[], ContextManager[None]]]
    close: Callable[[], None]


def read_facts(comm: Any) -> CommFacts:
    """Read what the worker needs from a communicator it did not write, once, before anything is timed.

    The only place that inspects a communicator rather than calling it. A class that declares none of a name gets the
    value the caller would behave as if it had: no size floor, no capture context of its own, nothing to close.
    Reading them here, and before the first call, keeps that decision out of the timed path and out of every opener.
    """
    # Two names for the same teardown, and a workspace nobody tears down keeps its IPC buffers mapped.
    teardown: Callable[[], None] = getattr(
        comm, "close", getattr(comm, "destroy", lambda: None)
    )
    # The pool a call past the class's own size check copies through: the IPC buffer it allocated, measured, or
    # the size it was built with when that buffer is not a tensor this process can measure.
    pool = getattr(comm, "buffer", None)
    return CommFacts(
        min_bytes=int(getattr(comm, "min_bytes", 0)),
        staging_bytes=(
            pool.numel() * pool.element_size()
            if isinstance(pool, torch.Tensor)
            else int(getattr(comm, "max_size", 0))
        ),
        device=getattr(comm, "device", None),
        disabled=getattr(comm, "disabled", None),
        available=getattr(comm, "available", None),
        tms_cudagraph=bool(getattr(comm, "tms_cudagraph", False)),
        register_for_capturing=bool(
            getattr(comm, "enable_register_for_capturing", False)
        ),
        tracks_capturing=hasattr(comm, "_IS_CAPTURING"),
        has_past_cap_impl=hasattr(comm, "_all_reduce_impl"),
        has_plain_all_reduce=hasattr(comm, "all_reduce"),
        has_preload=hasattr(comm, "preload"),
        has_symm_mem_check=hasattr(comm, "should_torch_symm_mem_allreduce"),
        has_mscclpp_check=hasattr(comm, "should_mscclpp_allreduce"),
        has_custom_ar_check=hasattr(comm, "should_custom_ar"),
        capture=getattr(comm, "capture", None),
        # A class whose collective stays off until a scope turns it on, PyNccl and PyMscclpp: the server enters that
        # scope around the call, so the worker times the call inside it.
        enable=(
            (lambda: comm.change_state(enable=True))
            if hasattr(comm, "change_state")
            else None
        ),
        close=teardown,
    )


class Backend(msgspec.Struct):
    """One opened all-reduce.

    ``check`` returns why a tensor cannot run, or None. ``call`` runs one out-of-place all-reduce and returns its
    output. ``capture`` is the class's own capture scope, entered around a graph capture the way
    ``GroupCoordinator.graph_capture`` enters each communicator's ``capture()``, and None for a class that brings
    none: its graph is captured plainly, with no buffer of it registered with the peers. ``prepare`` gets every size
    before the first one is timed.
    """

    check: Callable[[torch.Tensor], Optional[str]]
    call: Callable[[torch.Tensor], Optional[torch.Tensor]]
    close: Callable[[], None] = lambda: None
    capture: Optional[Callable[[], ContextManager[None]]] = None
    prepare: Optional[Callable[[List[int]], None]] = None
    name: str = ""


def agree(ok: bool, group: ProcessGroup) -> bool:
    """True only when every rank passes ``ok``.

    A rank that skips a backend while the others enter its collectives leaves them waiting forever, so every rank must
    take the same branch.
    """
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _declined(tensor: torch.Tensor, predicate: str, detail: str = "") -> str:
    """Why a size is not timed: the class's own predicate turned this tensor down."""
    nbytes = tensor.numel() * tensor.element_size()
    return f"{nbytes}B of {tensor.dtype} was declined by {predicate}{detail}"


class _CustomComm(Protocol):
    """What the custom all-reduce opener calls. ``_all_reduce_impl`` and ``all_reduce`` belong to one class family
    each, and ``CommFacts`` says which."""

    _IS_CAPTURING: bool

    def should_custom_ar(self, tensor: torch.Tensor) -> bool: ...

    def custom_all_reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]: ...

    def _all_reduce_impl(
        self, tensor: torch.Tensor, registered: bool
    ) -> Optional[torch.Tensor]: ...

    def all_reduce(
        self, tensor: torch.Tensor, registered_input: bool
    ) -> Optional[torch.Tensor]: ...


class _QuickComm(Protocol):
    """What the HIP QuickReduce opener calls."""

    def should_quick_allreduce(self, tensor: torch.Tensor) -> bool: ...

    def quick_all_reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]: ...


class _QuantComm(Protocol):
    """What the quantized opener calls. ``preload`` is optional, see ``CommFacts.has_preload``."""

    def preload(self, payload_range: Tuple[int, int]) -> None: ...

    def allreduce(self, tensor: torch.Tensor, out: torch.Tensor) -> None: ...


class _PcieComm(Protocol):
    """What the PCIe IPC opener calls."""

    def should_pcie_ipc_ar(self, tensor: torch.Tensor) -> bool: ...

    def pcie_ipc_all_reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]: ...


class _FlyComm(Protocol):
    """What the FlyDSL opener calls."""

    def should_fly_ar(self, tensor: torch.Tensor) -> bool: ...

    def fly_ar(self, tensor: torch.Tensor) -> Optional[torch.Tensor]: ...


class _OutplaceComm(Protocol):
    """What the out-of-place opener calls."""

    def outplace_all_reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]: ...


class _PlainComm(Protocol):
    """What the plain opener calls. Every check is optional, see ``CommFacts``."""

    def should_torch_symm_mem_allreduce(self, tensor: torch.Tensor) -> bool: ...

    def should_mscclpp_allreduce(self, tensor: torch.Tensor) -> bool: ...

    def should_custom_ar(self, tensor: torch.Tensor) -> bool: ...

    def all_reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]: ...


def _custom_ar_call(
    comm: _CustomComm, facts: CommFacts, tensor: torch.Tensor, past_cap: bool
) -> Optional[torch.Tensor]:
    """One call, the way the server runs a custom all-reduce: inside the class's cap, or past it."""
    if not past_cap:
        return comm.custom_all_reduce(tensor)
    capturing = (
        facts.tracks_capturing
        and comm._IS_CAPTURING
        and torch.cuda.is_current_stream_capturing()
    )
    if facts.has_past_cap_impl:
        return comm._all_reduce_impl(
            tensor, registered=capturing and not facts.tms_cudagraph
        )
    return comm.all_reduce(
        tensor, registered_input=capturing and facts.register_for_capturing
    )


def _constructor_parameters(cls: type) -> Dict[str, inspect.Parameter]:
    """Parameters ``cls`` can be called with, including the ones it forwards through ``**kwargs`` to a base."""
    merged: Dict[str, inspect.Parameter] = {}
    # The first ``__init__`` of the MRO is the one a call runs, whether ``cls`` wrote it or inherited it.
    called = True
    accepts_var_keyword = False
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            parameters = inspect.signature(init).parameters
        except (TypeError, ValueError):
            continue
        var_keyword = any(
            param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()
        )
        if called:
            merged.update(parameters)
            accepts_var_keyword = var_keyword
            called = False
            if not var_keyword:
                break
            continue
        if not accepts_var_keyword:
            break
        for name, param in parameters.items():
            if name in merged or param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            merged[name] = param
        if not var_keyword:
            break
    return merged


def _construct(
    cls: type, group: ProcessGroup, device: torch.device, algorithm: str
) -> Any:
    """Build ``cls`` from the process group, device, and FlyDSL schedule it asks for."""
    kwargs: Dict[str, Any] = {}
    for name, param in _constructor_parameters(cls).items():
        if name == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in ("group", "cpu_group"):
            kwargs[name] = group
        elif name == "algorithm":
            kwargs[name] = algorithm
        elif name == "device":
            kwargs["device"] = device
        elif name == "rank":
            kwargs["rank"] = dist.get_rank(group=group)
        elif name == "world_size":
            kwargs["world_size"] = dist.get_world_size(group=group)
        elif name == "enable_register_for_capturing":
            from sglang.srt.environ import envs

            kwargs[
                "enable_register_for_capturing"
            ] = not envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        elif param.default is inspect.Parameter.empty:
            raise TypeError(f"{cls.__name__} requires {name}")
    return cls(**kwargs)


def _custom_backend(comm: _CustomComm, facts: CommFacts, lift_cap: bool) -> Backend:
    """A custom all-reduce: ``should_custom_ar`` decides, and with ``lift_cap`` a size past its cap still runs.

    Past the cap the payload is copied through the IPC pool the class allocated, and a payload larger than that
    pool is written out of bounds: a segfault, which no ``except`` turns into a skip, so it is kept out here. AITER's
    plain ``all_reduce`` holds both stages of its two-stage path in that pool, so it takes half.
    """
    lift_cap = lift_cap and (facts.has_past_cap_impl or facts.has_plain_all_reduce)
    two_stage = facts.has_plain_all_reduce and not facts.has_past_cap_impl
    pool = facts.staging_bytes // 2 if two_stage else facts.staging_bytes
    past_cap: Dict[int, bool] = {}

    def check(tensor: torch.Tensor) -> Optional[str]:
        nbytes = tensor.numel() * tensor.element_size()
        if comm.should_custom_ar(tensor):
            past_cap[nbytes] = False
            return None
        if not lift_cap:
            return _declined(tensor, "should_custom_ar")
        # Everything should_custom_ar weighs except the size holds for a 16B head of the same tensor, which has its
        # dtype and its strides and fits any cap. One it declines was turned down for a reason lifting the cap
        # does not touch.
        if not comm.should_custom_ar(tensor[: 16 // tensor.element_size()]):
            return _declined(tensor, "should_custom_ar", ", and not for its size")
        if nbytes > pool:
            return f"{nbytes}B does not fit the {pool}B pool a past-cap call copies through"
        past_cap[nbytes] = True
        return None

    def call(tensor: torch.Tensor) -> Optional[torch.Tensor]:
        nbytes = tensor.numel() * tensor.element_size()
        return _custom_ar_call(comm, facts, tensor, past_cap.get(nbytes, False))

    return Backend(check=check, call=call)


def _quick_backend(comm: _QuickComm, facts: CommFacts) -> Backend:
    """HIP QuickReduce."""

    def check(tensor: torch.Tensor) -> Optional[str]:
        if comm.should_quick_allreduce(tensor):
            return None
        return _declined(tensor, "should_quick_allreduce")

    return Backend(check=check, call=comm.quick_all_reduce)


def _quant_backend(comm: _QuantComm, facts: CommFacts) -> Backend:
    """A FlyDSL-style quantized all-reduce, from its own ``min_bytes`` up, output into a fresh tensor.

    The class offers no predicate to ask, so a tensor it cannot take is found out by calling it: what that costs is
    one reported drop for that size, and what guessing costs is a rule of theirs restated here and later wrong.
    """
    floor = facts.min_bytes

    def prepare(sizes: List[int]) -> None:
        if not facts.has_preload:
            return
        usable = [size for size in sizes if size >= floor]
        if not usable:
            return
        comm.preload(payload_range=(min(usable), max(usable)))
        torch.cuda.synchronize(facts.device)

    def check(tensor: torch.Tensor) -> Optional[str]:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes < floor:
            return f"{nbytes}B is below the {floor}B floor the class declares"
        return None

    def call(tensor: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(tensor)
        comm.allreduce(tensor, out)
        return out

    return Backend(check=check, call=call, prepare=prepare)


def _pcie_backend(comm: _PcieComm) -> Backend:
    """A FlashInfer PCIe IPC all-reduce, which takes the buffer as one row because it declines a 1-D tensor."""

    def check(tensor: torch.Tensor) -> Optional[str]:
        if comm.should_pcie_ipc_ar(tensor.view(1, -1)):
            return None
        return _declined(tensor, "should_pcie_ipc_ar")

    def call(tensor: torch.Tensor) -> Optional[torch.Tensor]:
        out = comm.pcie_ipc_all_reduce(tensor.view(1, -1))
        return None if out is None else out.view(-1)

    return Backend(check=check, call=call)


def _fly_backend(comm: _FlyComm) -> Backend:
    """A FlyDSL schedule, which allocates its own output and runs the regime it was built at."""

    def check(tensor: torch.Tensor) -> Optional[str]:
        if comm.should_fly_ar(tensor):
            return None
        return _declined(tensor, "should_fly_ar")

    return Backend(check=check, call=comm.fly_ar)


def _in_scope(
    call: Callable[[torch.Tensor], _Answer],
    enable: Callable[[], ContextManager[None]],
) -> Callable[[torch.Tensor], _Answer]:
    """``call`` made inside the scope that turns the collective on.

    Both the check and the call need it: while the state is off, ``PyMscclppCommunicator`` declines every tensor and
    its ``all_reduce`` returns None, the way ``GroupCoordinator`` only reaches it inside ``graph_capture``.
    """

    def inside(tensor: torch.Tensor) -> _Answer:
        with enable():
            return call(tensor)

    return inside


def _plain_backend(comm: _PlainComm, facts: CommFacts) -> Backend:
    """A communicator with a plain ``all_reduce``, and perhaps a check of its own.

    The checks are the ones ``GroupCoordinator._resolve_outplace_all_reduce_method`` puts in front of the same call.
    """

    def check(tensor: torch.Tensor) -> Optional[str]:
        if facts.has_symm_mem_check:
            if comm.should_torch_symm_mem_allreduce(tensor):
                return None
            return _declined(tensor, "should_torch_symm_mem_allreduce")
        if facts.has_mscclpp_check:
            if comm.should_mscclpp_allreduce(tensor):
                return None
            return _declined(tensor, "should_mscclpp_allreduce")
        if facts.has_custom_ar_check and not comm.should_custom_ar(tensor):
            return _declined(tensor, "should_custom_ar")
        return None

    return Backend(check=check, call=comm.all_reduce)


def _pick_collective(
    comm: Any, facts: CommFacts, params: ScannedParams
) -> Optional[Backend]:
    """The wrapper for the one collective ``comm`` offers, by the methods the scan saw, else None."""
    methods = set(params["methods"])
    if params["quant_suffix"] or (
        "allreduce" in methods and "quick_all_reduce" not in methods
    ):
        backend = _quant_backend(cast(_QuantComm, comm), facts)
    elif "quick_all_reduce" in methods:
        backend = _quick_backend(cast(_QuickComm, comm), facts)
    elif "custom_all_reduce" in methods:
        backend = _custom_backend(cast(_CustomComm, comm), facts, params["lift_cap"])
    elif "pcie_ipc_all_reduce" in methods:
        backend = _pcie_backend(cast(_PcieComm, comm))
    elif "fly_ar" in methods:
        backend = _fly_backend(cast(_FlyComm, comm))
    elif "outplace_all_reduce" in methods:
        backend = Backend(
            check=lambda tensor: None,
            call=cast(_OutplaceComm, comm).outplace_all_reduce,
        )
    elif "all_reduce" in methods:
        backend = _plain_backend(cast(_PlainComm, comm), facts)
    else:
        return None
    if facts.enable is not None:
        backend.check = _in_scope(backend.check, facts.enable)
        backend.call = _in_scope(backend.call, facts.enable)
    backend.name = params["qualname"]
    backend.capture = facts.capture
    backend.close = facts.close
    return backend


def open_backend(
    params: ScannedParams,
    group: ProcessGroup,
    device: torch.device,
    algorithm: str,
) -> Tuple[Optional[Backend], str]:
    """Build the class the scan named. (backend, "") or (None, why it cannot run here).

    Collective: every rank takes the same branch, so a class one rank cannot open is closed on all of them. A class
    the environment configures is built with its variables set and they are put back afterwards, so opening one
    backend does not decide how the next one runs. A QuickReduce class reads its regime and its bf16 cast when its
    module is first imported, so they are set before the import, and a FlyDSL class reads its opt-in while it is
    constructed. The collective to call on what was built is ``_pick_collective``.
    """
    qualname = params["qualname"]
    methods = set(params["methods"])
    # The QuickReduce names come from the scan, which read them out of the class's own module: AITER and SGLang
    # spell them differently and each ignores the other's spelling.
    settings: Dict[str, str] = {}
    if "quick_all_reduce" in methods and not params["quant_suffix"]:
        settings = {
            params["quant_env"]: params["quant"],
            params["cast_env"]: "1" if params["cast_bf16_to_fp16"] else "0",
        }
    elif "fly_ar" in methods:
        # ``aiter.ops.flydsl.allreduce_policy.enabled()`` reads AITER_FLY_AR and only "1" opts in, so a FlyDSL class
        # built without it disables itself and is never timed.
        settings = {"AITER_FLY_AR": "1"}
    settings.pop("", None)
    previous: Optional[Dict[str, Optional[str]]] = None
    comm: Optional[Any] = None
    facts: Optional[CommFacts] = None
    why = ""
    try:
        if settings:
            previous = {name: os.environ.get(name) for name in settings}
            os.environ.update(settings)
        module_name, _, class_name = qualname.rpartition(".")
        cls = getattr(importlib.import_module(module_name), class_name)
        comm = _construct(cls, group, device, algorithm)
        facts = read_facts(comm)
        # ``available`` is what a class that has one says about itself, and it is the flag to read: a class that
        # keeps both leaves ``disabled`` True after a successful build, because the server turns the collective on
        # per call (``change_state``) rather than for good.
        if facts.available is not None:
            if not facts.available:
                why = "it reports available=False here"
        elif facts.disabled:
            why = "it reports disabled=True here"
    except Exception as error:
        why = f"{type(error).__name__}: {error}"
    finally:
        for name, value in (previous or {}).items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if not agree(not why, group) or facts is None:
        if facts is not None:
            facts.close()
        return None, why or "another rank could not open it"
    backend = _pick_collective(comm, facts, params)
    if backend is None:
        return None, "none of its collective methods can be called"
    return backend, ""


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


def _input_seed(rank: int, size_bytes: int, role: str) -> int:
    """One rank's input seed, so a failure can be regenerated: ``role`` is ``timed`` or ``graph``."""
    return zlib.crc32(f"{role}:{size_bytes}:{rank}".encode())


def _random_input(numel: int, device: torch.device, seed: int) -> torch.Tensor:
    """``numel`` bf16 normal values on ``device``, the same for the same ``seed``."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(numel, dtype=torch.bfloat16, device=device, generator=generator)


def _relative_error(
    out: torch.Tensor, reference: torch.Tensor, reported_indices: int = 32
) -> Tuple[float, str]:
    """(``||out - ref|| / ||ref||``, where it is not finite), ``inf`` and a text when anything is not."""
    out32 = out.float()
    smallest = torch.finfo(torch.float32).tiny
    error = ((out32 - reference).norm() / reference.norm().clamp_min(smallest)).item()
    if math.isfinite(error):
        return error, ""
    bad_out = ~torch.isfinite(out32.flatten())
    bad_ref = ~torch.isfinite(reference.flatten())
    count = int(bad_out.sum().item())
    nan = int(torch.isnan(out32).sum().item())
    first = torch.nonzero(bad_out).flatten()[:reported_indices].tolist()
    text = (
        f"output: {count} of {out32.numel()} elements are not finite ({nan} NaN, {count - nan} inf), "
        f"first at flat indices {first}; reference: {int(bad_ref.sum().item())} not finite"
    )
    if not count and not bad_ref.any():
        text = "no element is not finite, the float32 norm of the error overflowed"
    return math.inf, text


def report_nonfinite(
    raw_dir: str,
    backend: str,
    mode: str,
    check: str,
    tensor: torch.Tensor,
    seed: int,
    description: str,
) -> None:
    """Write the bug report of one non-finite output of this rank, print it and note it.

    Not a collective: every rank reports for itself. ``check`` is ``eager`` (one call against a float32
    ``dist.all_reduce``) or ``graph`` (a replay against the same calls launched eagerly), ``tensor`` the input it ran on
    and ``seed`` what ``_input_seed`` gave it. The report is Markdown, ready to paste into an issue: the class, the input
    tensor with the seed that regenerates it bit for bit, the elements that are not finite and the command that ran it.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    nbytes = tensor.numel() * tensor.element_size()
    from sglang.srt.utils import is_hip

    props = torch.cuda.get_device_properties(tensor.device)
    arch = props.gcnArchName if is_hip() else props.name
    values = tensor.float()
    pointer = tensor.data_ptr()
    text = f"""# {backend}: output is not finite ({mode} mode, {check} check, {nbytes} bytes, rank {rank} of {world_size})

`{backend}` returned NaN or inf for a finite {tensor.dtype} input of {nbytes} bytes on rank {rank} of {world_size}.

- {description}
- input: shape {tuple(tensor.shape)}, device `{tensor.device}` ({arch}), contiguous {tensor.is_contiguous()},
  data_ptr % 16 = {pointer % 16}, min {values.min().item():.6g},
  max {values.max().item():.6g}, mean |x| {values.abs().mean().item():.6g}
- environment: torch {torch.__version__}, HIP {torch.version.hip}, CUDA {torch.version.cuda}
- written {time.strftime("%Y-%m-%dT%H:%M:%S")}

The input is regenerated bit for bit by

```python
g = torch.Generator(device="{tensor.device}"); g.manual_seed({seed})
x = torch.randn({tensor.numel()}, dtype={tensor.dtype}, device="{tensor.device}", generator=g)
```

The other ranks use their own seeds, see `_input_seed` in `sglang/auto_tune/all_reduce_worker.py`. Under
`torchrun --nproc-per-node {world_size}` the worker command line was

```
{shlex.join(sys.argv)}
```
"""
    folder = Path(raw_dir) / "bug_reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{backend}_{check}_{nbytes}B_rank{rank}.pr"
    path.write_text(text)
    print(
        f"[{backend}] the output of the {check} check is not finite on rank {rank}: {description}. Bug report: {path}",
        flush=True,
    )
    add_note(
        raw_dir,
        backend,
        mode,
        "non-finite output",
        f"{check} check, {nbytes}B, rank {rank}: {path}",
    )


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _spin_cycles_per_us(calibration_time: float) -> float:
    """Cycles ``torch.cuda._sleep`` spins per microsecond here, from a spin of ``calibration_time`` milliseconds."""
    # Measured, never a constant: _sleep counts a clock whose rate differs between GPUs and between builds.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    cycles, elapsed_ms = 1, 0.0
    while elapsed_ms < calibration_time:
        cycles *= 2
        start.record()
        torch.cuda._sleep(cycles)
        end.record()
        end.synchronize()
        elapsed_ms = start.elapsed_time(end)
    return cycles / (elapsed_ms * 1000)


def time_bursts(
    call: Callable[[], object],
    n_iter: int,
    burst: int,
    spin_time: float,
    cycles_per_us: float,
    barrier: Callable[[], None],
) -> List[Tuple[int, float, float]]:
    """``(iter, t0, t1)`` of every kept call.

    The calls run in bursts of ``burst``, queued back to back behind a spin kernel of ``spin_time`` microseconds, which
    is ``cycles_per_us`` cycles of ``torch.cuda._sleep`` each (see ``_spin_cycles_per_us``), so the
    GPU is busy while the host launches the burst and the start and end events of a call span only the kernels it
    queued. ``t0`` and ``t1`` are those two events in ``time.perf_counter()`` seconds: each burst reads the host clock
    and records an anchor event on the idle queue right after it, and an event's time is the anchor's plus its distance
    from the anchor on the GPU. The ranks of a node share the host clock, so the summary can take the last arrival over
    the ranks.

    The first call of every burst is dropped: the ranks leave the barrier apart, so their spins end apart and that call
    waits for the last rank.
    """
    spin_cycles = int(spin_time * cycles_per_us)
    kept: List[Tuple[int, float, float]] = []
    for begin in range(0, n_iter, burst):
        count = min(burst, n_iter - begin)
        anchor = torch.cuda.Event(enable_timing=True)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
        barrier()
        host = time.perf_counter()
        anchor.record()
        torch.cuda._sleep(spin_cycles)
        for start, end in zip(starts, ends):
            start.record()
            call()
            end.record()
        # ``barrier`` synchronizes this rank's device, so every event of the burst has completed when it returns.
        barrier()
        for offset in range(1, count):
            kept.append(
                (
                    begin + offset,
                    host + anchor.elapsed_time(starts[offset]) / 1e3,
                    host + anchor.elapsed_time(ends[offset]) / 1e3,
                )
            )
    return kept


def capture_graph(
    step: Callable[[], torch.Tensor],
    capture: Optional[Callable[[], ContextManager[None]]],
    ingraph_calls: int,
    barrier: Callable[[], None],
    n_warmup: int,
) -> Tuple[CUDAGraph, torch.Tensor]:
    """Warm ``step`` up eagerly, then capture ``ingraph_calls`` back-to-back calls of it into a graph.

    A class that brings no ``capture`` scope is captured plainly, with nothing registered with the peers; whether its
    replay then reads what it should is what ``graph_error`` measures.

    Returns the graph and the output buffer of its last captured call, which a replay writes and ``graph_error`` reads.
    """
    # Eager warm-up first: it builds kernels and workspaces outside the graph. Inside a capture context a non-captured
    # call is a warm-up that returns zeros, so it would not exercise the kernel.
    for _ in range(n_warmup):
        step()
    barrier()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Exiting ``capture`` registers the captured inputs with the peers. That is a collective, so it runs after the
    # capture ends, on every rank.
    with capture() if capture is not None else contextlib.nullcontext():
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(ingraph_calls):
                out = step()
    # Registration only agreed on the peers' addresses, it did not wait for them. A rank that replays now hands its
    # kernel an address a peer has yet to publish.
    barrier()
    return graph, out


def _call_checked(backend: Backend, tensor: torch.Tensor) -> torch.Tensor:
    """One all-reduce of ``backend``, which owes an output: a tensor it cannot reduce is what ``check`` is for."""
    out = backend.call(tensor)
    if out is None:
        raise RuntimeError(
            f"[{backend.name}] the call returned None after its check passed"
        )
    return out


def eager_error(
    backend: Backend, inp: torch.Tensor, group: ProcessGroup
) -> Tuple[float, str, bool]:
    """(relative error, where it is not finite, whether it reduced into its input) of one call of ``backend``,
    against a float32 ``dist.all_reduce``.

    A collective: every rank calls it for the same sizes. The call gets a copy, because some backends reduce in place,
    so ``inp`` is as it was, and whether it did is what the copy also answers.
    """
    reference = inp.float()
    dist.all_reduce(reference)
    given = inp.clone()
    out = _call_checked(backend, given)
    error, bad = _relative_error(out, reference)
    return error, bad, out.data_ptr() == given.data_ptr()


def graph_error(
    step: Callable[[], torch.Tensor],
    graph: CUDAGraph,
    captured_out: torch.Tensor,
    inp: torch.Tensor,
    source: torch.Tensor,
    ingraph_calls: int,
    barrier: Callable[[], None],
) -> Tuple[float, str]:
    """(relative error, where it is not finite) of one graph replay against the same calls launched eagerly.

    The timed path in graph mode is the replay, and the eager check never touches it: a graph registered with a peer
    address that was not published yet reads stale memory and still returns finite numbers. Both sides here run the
    same ``ingraph_calls`` calls on the same input ``source``, so the loss of the codec itself cancels out and what is
    left is the registration. It is a collective: every rank runs it. The last thing it does is refill ``inp`` with
    ``source``, so the timed calls that follow read the input both sides were checked on.
    """
    inp.copy_(source)
    for _ in range(ingraph_calls):
        out = step()
    # A copy, because the next call may write the buffer this output lives in again.
    expected = out.float().clone()
    barrier()
    inp.copy_(source)
    graph.replay()
    torch.cuda.synchronize()
    barrier()
    result = _relative_error(captured_out, expected)
    inp.copy_(source)
    return result


def _visible_device(local_rank: int) -> str:
    """The GPU of ``local_rank`` as ``HIP_VISIBLE_DEVICES`` (or ``CUDA_VISIBLE_DEVICES``) names it."""
    visible = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )
    devices = visible.split(",") if visible else []
    return devices[local_rank] if local_rank < len(devices) else str(local_rank)


class TimingPlan(msgspec.Struct, frozen=True):
    """What every size is timed under, fixed before the first one is.

    Built once in ``main``, from the command line and from the spin calibration this process measured. The timed path
    reads a field of it instead of an ``argparse`` namespace, so no size can be measured under a setting the size
    before it did not see.
    """

    mode: str
    quant: str
    n_iter: int
    burst: int
    n_warmup: int
    ingraph_calls: int
    spin_time: float
    cycles_per_us: float
    raw_dir: str


@torch.inference_mode()
def run_backend(
    timing: TimingPlan,
    backend: Backend,
    device: torch.device,
    size: int,
    barrier: Callable[[], None],
    group: ProcessGroup,
) -> List[Dict[str, object]]:
    """The rows of one rank for one backend at one size (``round`` is added by the caller).

    A collective, every rank runs it for the same sizes. First the precision: the backend's output against a float32
    ``dist.all_reduce`` of the same input and, in graph mode, a graph replay against the same calls launched eagerly;
    the larger error is every row's ``precision_error``, ``inf`` when an output is not finite (and a bug report is
    written, see ``report_nonfinite``). Then ``n_warmup`` calls or replays, a barrier, and the timed bursts of
    ``time_bursts``. In graph mode ``ingraph_calls`` calls are captured into a graph and one replay is one timed call.
    """
    rank = dist.get_rank()
    seed = _input_seed(rank, size, "timed")
    inp = _random_input(size // 2, device, seed)
    error, bad, in_place = eager_error(backend, inp, group)

    def step() -> torch.Tensor:
        # What is timed is one out-of-place all-reduce, the call a server makes. A backend that reduces into its
        # input is given a copy, the way ``GroupCoordinator._all_reduce_out_place`` clones for PyMscclpp and for its
        # own in-place fallback, so that copy is counted where the server pays it.
        return _call_checked(backend, inp.clone() if in_place else inp)

    if bad:
        report_nonfinite(
            timing.raw_dir, backend.name, timing.mode, "eager", inp, seed, bad
        )
    if timing.mode == "graph":
        graph, captured = capture_graph(
            step, backend.capture, timing.ingraph_calls, barrier, timing.n_warmup
        )
        # Warm the replay up, with a barrier after each so the ranks stay together. None of this is timed.
        for _ in range(timing.n_warmup):
            graph.replay()
            barrier()
        graph_seed = _input_seed(rank, size, "graph")
        source = _random_input(size // 2, device, graph_seed)
        replay_error, bad = graph_error(
            step, graph, captured, inp, source, timing.ingraph_calls, barrier
        )
        if bad:
            report_nonfinite(
                timing.raw_dir, backend.name, timing.mode, "graph", source, graph_seed, bad
            )  # fmt: skip
        error = max(error, replay_error)
        call: Callable[[], object] = graph.replay
    else:
        for _ in range(timing.n_warmup):
            step()
        call = step
    barrier()
    kept = time_bursts(
        call=call,
        n_iter=timing.n_iter,
        burst=timing.burst,
        spin_time=timing.spin_time,
        cycles_per_us=timing.cycles_per_us,
        barrier=barrier,
    )
    return [
        {
            "iter": i,
            "device": _visible_device(device.index),
            "size": size,
            "backend": backend.name,
            "mode": timing.mode,
            "quant": timing.quant,
            "t0": t0,
            "t1": t1,
            "precision_error": error,
        }
        for i, t0, t1 in kept
    ]


def time_size(
    timing: TimingPlan,
    backend: Backend,
    device: torch.device,
    size: int,
    barrier: Callable[[], None],
    group: ProcessGroup,
) -> List[Dict[str, object]]:
    """``run_backend`` at one size, or ``[]`` when the backend declines the size or fails on any rank.

    A rank that skipped the size while the others go on into its collectives would leave them waiting, so the check
    and the outcome are agreed across the ranks. A rank that raised inside a collective is past saving here; that is
    what the launcher's ``--run-timeout`` is for.
    """
    rank = dist.get_rank()
    barrier()
    try:
        reason = backend.check(
            torch.empty(size // 2, dtype=torch.bfloat16, device=device)
        )
    except Exception as error:
        reason = f"check raised {type(error).__name__}: {error}"
    if not agree(reason is None, group):
        if rank == 0:
            print(
                f"[{backend.name}] {size}B: skipped, {reason or 'another rank declined the tensor'}",
                flush=True,
            )
        return []
    rows: List[Dict[str, object]] = []
    failure = None
    try:
        rows = run_backend(
            timing=timing,
            backend=backend,
            device=device,
            size=size,
            barrier=barrier,
            group=group,
        )
    except Exception as error:
        failure = f"timing raised {type(error).__name__}: {error}"
    ok = agree(failure is None, group)
    if not ok and rank == 0:
        print(
            f"[{backend.name}] {size}B: dropped, {failure or 'another rank failed while timing'}",
            flush=True,
        )
    # Give this size's cached blocks back to the driver, so the next size does not run out of memory. Synchronize
    # first: a block is free only once the kernels that read it are done. The communicator's own workspaces are still
    # referenced, so they stay.
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    barrier()
    return rows if ok else []


# ---------------------------------------------------------------------------
# The process
# ---------------------------------------------------------------------------


class StackWatchdog:
    """Where every rank stands when the run stops making progress.

    The worker calls ``beat`` whenever it passes a point it should reach again soon. A pending dump that nothing
    cancelled fires after ``period_s``, so a dump means that no beat arrived for that long, not that the run is slow. A
    rank caught inside ``torch.cuda.synchronize`` is waiting on a kernel, one inside ``barrier`` or
    ``all_gather_object`` is waiting on a peer, and reading the eight ranks together says which of the two happened.
    Every rank writes ``<directory>/rank<n>.txt``; rank 0 also prints the last ``tail_lines`` of all of them to stderr
    when they grow.
    ``period_s`` 0 arms nothing. ``faulthandler`` is process-wide, so there is one watchdog per process.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        period_s: float,
        directory: str,
        tail_lines: int = 8,
    ) -> None:
        self.period_s = period_s
        self.tail_lines = tail_lines
        self.stream: Optional[TextIO] = None
        if period_s <= 0:
            return
        os.makedirs(directory, exist_ok=True)
        self.stream = open(os.path.join(directory, f"rank{rank}.txt"), "w")
        faulthandler.enable(file=self.stream, all_threads=True)
        faulthandler.dump_traceback_later(period_s, file=self.stream)
        if rank == 0:
            paths = [
                os.path.join(directory, f"rank{other}.txt")
                for other in range(world_size)
            ]
            threading.Thread(
                target=self.report, args=(paths,), name="stack-report", daemon=True
            ).start()

    def beat(self) -> None:
        """The worker is still moving: drop the pending dump and wait another ``period_s``."""
        if self.stream is not None:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(self.period_s, file=self.stream)

    def close(self) -> None:
        """Stop the dumps and close the file, so a finished worker leaves nothing armed."""
        if self.stream is not None:
            faulthandler.cancel_dump_traceback_later()
            self.stream.close()
            self.stream = None

    def report(self, paths: Sequence[str]) -> None:
        """Print the tail of every rank's dump to this terminal, while there are new dumps."""
        seen = [-1] * len(paths)
        while True:
            time.sleep(self.period_s)
            sizes = [
                os.path.getsize(path) if os.path.exists(path) else -1 for path in paths
            ]
            if sizes == seen:  # nobody dumped since the last look: the run is moving
                continue
            seen = sizes
            parts = ["\n===== where each rank is ====="]
            for other, path in enumerate(paths):
                try:
                    with open(path) as handle:
                        lines = handle.readlines()
                except OSError:
                    lines = []
                tail = "".join(lines[-self.tail_lines :]).rstrip() or "(no dump yet)"
                parts.append(f"--- rank {other} ---\n{tail}")
            print("\n".join(parts), file=sys.stderr, flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time one all-reduce backend per message size, per call, eagerly or in a CUDA graph."
    )
    parser.add_argument(
        "--reduce-backend",
        required=True,
        help="The communicator to time, as the scan names it: a full class name, or <class name>@<regime> for a "
        "class that competes at two regimes.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="eager",
        help="eager (default): one launched call per iteration. graph: one replay of a captured graph per iteration.",
    )
    parser.add_argument(
        "--round",
        type=int,
        default=0,
        help="The launcher round this process belongs to, written to every row. Default 0.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Rank 0 prints the scan.",
    )
    add_run_arguments(parser)
    return parse_checked(parser, argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if "LOCAL_RANK" not in os.environ:
        sys.exit(
            "Needs one process per GPU:\n"
            "python -m torch.distributed.run --standalone --nproc_per_node=8 -m sglang.auto_tune.all_reduce_worker "
            "--reduce-backend <class name> ..."
        )
    # The openers read a class's attributes the way the scanned source declares them, so the source the scan read has
    # to be the source this process imports. Before anything is timed, because the timings would mean nothing. A tree
    # the run did not name was not scanned, so it brings no class to check.
    for package, scanned_dir in (
        ("aiter", args.aiter_dir),
        ("sglang", args.sglang_dir),
    ):
        if scanned_dir is None:
            continue
        mismatch = unscanned_source(package, scanned_dir)
        if mismatch:
            sys.exit(f"the results cannot be guaranteed correct: {mismatch}")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    watchdog = StackWatchdog(rank, world_size, args.stack_period_s, args.stack_dir)
    dist.init_process_group(
        backend="nccl", init_method="env://", rank=rank, world_size=world_size
    )
    # Custom all-reduce, QuickReduce and PyNccl attach to a gloo process group, as in the server. The group spans the
    # world, so this process is a member of it and never gets the non-member sentinel ``new_group`` may return.
    group = cast(ProcessGroup, dist.new_group(backend="gloo"))

    def barrier() -> None:
        torch.cuda.synchronize()
        dist.barrier(group=group)
        # Leaving a barrier is the worker's proof of progress: every rank was here.
        watchdog.beat()

    plan = plan_scanned_backends(
        **scan_kwargs(args), verbose=args.verbose and rank == 0
    )
    if args.reduce_backend not in plan:
        sys.exit(
            f"{args.reduce_backend} is not a backend of the scan. The scan has: {', '.join(plan)}"
        )
    backend, why = open_backend(
        plan[args.reduce_backend]["params"], group, device, args.fly_algorithm
    )
    try:
        if backend is None:
            # A backend that cannot run in this setup is a skip, not a failed run.
            if rank == 0:
                print(
                    f"[{args.reduce_backend}] skipped: could not be opened here, {why}",
                    flush=True,
                )
                add_note(
                    args.raw_results_dir,
                    args.reduce_backend,
                    args.mode,
                    "not opened",
                    why,
                )
            return
        if backend.prepare is not None:
            backend.prepare(args.sizes)
        timing = TimingPlan(
            mode=args.mode,
            quant=args.qr_quant,
            n_iter=args.n_iter,
            burst=args.burst,
            n_warmup=args.warmup,
            ingraph_calls=args.ingraph_calls,
            spin_time=args.spin_time,
            # Calibrated once: the rate of the spin clock does not change between the sizes.
            cycles_per_us=_spin_cycles_per_us(args.calibration_time),
            raw_dir=args.raw_results_dir,
        )
        rows: List[Dict[str, object]] = []
        for size in args.sizes:
            rows += time_size(
                timing=timing,
                backend=backend,
                device=device,
                size=size,
                barrier=barrier,
                group=group,
            )
        gathered: List[Optional[List[Dict[str, object]]]] = [None] * world_size
        dist.all_gather_object(gathered, rows, group=group)
        if rank != 0:
            return
        every_row = [
            {"round": args.round, **row} for part in gathered for row in part or []
        ]
        if not every_row:
            print(
                f"[{args.reduce_backend}] {args.mode}: skipped: it declined every size, nothing written",
                flush=True,
            )
            add_note(
                args.raw_results_dir, args.reduce_backend, args.mode, "declined every size",
                "no size passed the backend's own check",
            )  # fmt: skip
            return
        # Collected before the CSV is written: a setup that cannot be collected must not leave a CSV without a meta file.
        meta = collect_meta(args, world_size)
        said = ""
        if args.mode == "graph":
            # Only the class's own capture scope registers the captured buffers with the peers, and most classes
            # bring none. Both are timed, so both are said here and kept beside the rows: a graph captured plainly
            # is a weaker measurement, even when its ``precision_error`` comes out small.
            own = backend.capture is not None
            meta["capture"] = "own" if own else "none"
            said = (
                " (captured in the class's own capture())"
                if own
                else " (captured plainly: the class brings no capture())"
            )
        path = write_results(
            every_row, meta, args.raw_results_dir, args.reduce_backend, args.mode
        )
        print(
            f"[{args.reduce_backend}] {args.mode}: written to {path}{said}", flush=True
        )
    finally:
        # Close together: a rank that frees its IPC buffers early can leave a peer still using them.
        torch.cuda.synchronize()
        dist.barrier(group=group)
        if backend is not None:
            try:
                backend.close()
            except Exception as error:
                print(
                    f"[rank {rank}] closing {args.reduce_backend} raised {type(error).__name__}: {error}",
                    file=sys.stderr,
                )
        dist.destroy_process_group()
        watchdog.close()


if __name__ == "__main__":
    main()
