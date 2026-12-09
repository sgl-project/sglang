"""All-reduce backend plumbing for the timed benchmark: the scan, the openers and the timing helpers.

The server dispatches all-reduces in two stages, and so does the benchmark:

- eager: each call is launched from Python, as prefill and other calls
  outside a CUDA graph are. A custom all-reduce copies its input into the
  registered staging buffer first, and that copy is part of the time.
- graph: the calls are captured into a CUDA graph inside each communicator's
  capture context, and the graph is replayed. A captured custom all-reduce
  reads its input in place, with no copy, which is what a decode replay runs.

Which backends compete is whatever the SGLang and AITER source scans find
that this module can construct. A class that offers quantization regimes
(HIP QuickReduce, FlyDSL) runs the requested quant if it is one of its own
regimes. Otherwise it runs its lossless default FP when it has one; a class
whose only regimes are lossy (FlyDSL's INT4) is left out. Backends are named
by their full class name.

``timed_benchmark`` times one backend with these helpers and ``run_allreduce``
launches it for every backend.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import inspect
import logging
import os
import time
from typing import (
    TYPE_CHECKING,
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypedDict,
    Union,
    cast,
)

from sglang.auto_tune.aiter_comms import (
    DEFAULT_AITER_DIR,
    DEFAULT_SCAN_DIRS,
    DEFAULT_SGLANG_DIR,
    OpenerSpec,
    ScannedParams,
    backend_plan,
    format_scan,
    scan_aiter,
    scan_dirs,
    scan_sglang,
    unmatched_skips,
)

if TYPE_CHECKING:
    import torch
    from torch.cuda import CUDAGraph
    from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

_QR_QUANT_ENVS = (
    "ROCM_QUICK_REDUCE_QUANTIZATION",
    "AITER_QUICK_REDUCE_QUANTIZATION",
)

MODES = ("eager", "graph")

# Why a backend could not be opened in this process, by full class name: the
# exception it raised, or that it reported itself unavailable or disabled.
# The worker reports it in its log as a skip, not as a failed run.
OPEN_ERRORS: Dict[str, str] = {}


DEFAULT_NUM_WARMUP = 20

# The kernels spin-wait on their peers, so a call only completes once every
# rank runs it. Nothing inside a timing loop keeps the ranks together, so they
# are brought back in step every this many calls or replays.
_SYNC_EVERY = 10


# One timed call. The return is the reduced tensor.
StepFn = Callable[[], "torch.Tensor"]
BarrierFn = Callable[[], None]
CaptureFn = Callable[[], ContextManager[None]]
CheckFn = Callable[["torch.Tensor"], Optional[str]]
CallFn = Callable[["torch.Tensor"], Optional["torch.Tensor"]]


class ReadyParams(ScannedParams):
    """Scan parameters plus the process group this rank will construct with."""

    cpu_group: "ProcessGroup"
    device: "torch.device"
    algorithm: str


class ReadySpec(TypedDict):
    opener: str
    params: ReadyParams


class _Capturable(Protocol):
    def capture(self) -> ContextManager[None]: ...


class _Closeable(Protocol):
    def close(self) -> None: ...


class _SglangTopo(Protocol):
    """SGLang custom all-reduce link check."""

    world_size: int
    full_nvlink: bool
    use_amd_deterministic_impl: bool


class _CustomProbe(Protocol):
    max_size: int
    world_size: int

    def should_custom_ar(self, tensor: "torch.Tensor") -> bool: ...
    def custom_all_reduce(self, tensor: "torch.Tensor") -> Optional["torch.Tensor"]: ...
    def _all_reduce_impl(
        self, tensor: "torch.Tensor", registered: bool = False
    ) -> "torch.Tensor": ...
    def all_reduce(
        self, tensor: "torch.Tensor", registered_input: bool = False
    ) -> "torch.Tensor": ...


class _QuickComm(Protocol):
    _SUPPORTED_DTYPES: Tuple["torch.dtype", ...]

    def should_quick_allreduce(self, tensor: "torch.Tensor") -> bool: ...
    def quick_all_reduce(self, tensor: "torch.Tensor") -> "torch.Tensor": ...


class _FlyComm(Protocol):
    device: "torch.device"

    def preload(
        self, *, payload_range: Optional[Tuple[int, int]] = None
    ) -> None: ...
    def compile(self, inp: "torch.Tensor", out: "torch.Tensor") -> None: ...
    def allreduce(self, inp: "torch.Tensor", out: "torch.Tensor") -> None: ...


class _OutplaceComm(Protocol):
    def change_state(
        self, enable: Optional[bool] = None
    ) -> ContextManager[None]: ...
    def outplace_all_reduce(
        self, tensor: "torch.Tensor"
    ) -> Optional["torch.Tensor"]: ...


class _SymmComm(Protocol):
    dtype: "torch.dtype"

    def should_torch_symm_mem_allreduce(self, tensor: "torch.Tensor") -> bool: ...


class _AllReduceCall(Protocol):
    def all_reduce(self, tensor: "torch.Tensor") -> Optional["torch.Tensor"]: ...
    def should_custom_ar(self, tensor: "torch.Tensor") -> bool: ...


def _no_capture() -> ContextManager[None]:
    return contextlib.nullcontext()


@dataclasses.dataclass
class _Backend:
    """One opened all-reduce.

    ``check`` returns why the tensor cannot run, or None. ``call`` runs one
    out-of-place all-reduce and returns its output. ``capture`` is entered
    around a graph capture, the way ``GroupCoordinator.graph_capture`` enters
    each communicator's ``capture()``.
    """

    check: CheckFn
    call: CallFn
    close: Callable[[], None]
    capture: CaptureFn = _no_capture
    prepare: Optional[Callable[[List[int]], None]] = None
    impl: str = ""
    note: str = ""
    method: str = ""


def _normalize_sizes(sizes: List[int]) -> List[int]:
    """The message sizes to time, in bytes. Each one is a bf16 tensor."""
    cleaned = sorted({int(size) for size in sizes})
    bad = [size for size in cleaned if size <= 0 or size % 2]
    if not cleaned or bad:
        raise ValueError(
            "sizes must be positive multiples of 2 bytes, one bf16 tensor "
            f"each. Rejected: {bad or 'none given'}"
        )
    return cleaned


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def _reclaim_size_cache(tries: int = 8) -> None:
    """Give this size's cached blocks back to the driver.

    Communicator workspaces stay allocated for the whole sweep, so this does
    not wait for the device to read empty. It stops when ``empty_cache`` no
    longer shrinks the cache, or after ``tries``.
    """
    import gc

    import torch

    gc.collect()
    torch.cuda.synchronize()
    previous: Optional[int] = None
    for _ in range(tries):
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved()
        if reserved <= torch.cuda.memory_allocated() or reserved == previous:
            return
        previous = reserved
        torch.cuda.synchronize()


def _replay(
    graph: "CUDAGraph", count: int, barrier: BarrierFn, sync_every: int
) -> None:
    """Replay ``count`` times, letting the ranks drift at most ``sync_every`` replays apart."""
    for i in range(count):
        graph.replay()
        if i + 1 == count or (sync_every and (i + 1) % sync_every == 0):
            barrier()


def _capture_graph(
    step: StepFn,
    capture: CaptureFn,
    ingraph_calls: int,
    barrier: BarrierFn,
    num_warmups: int = DEFAULT_NUM_WARMUP,
) -> "CUDAGraph":
    """Warm ``step`` up eagerly, then capture ``ingraph_calls`` back-to-back calls of it into a graph."""
    import torch

    # Eager warm-up first: it builds kernels and workspaces outside the graph.
    # Inside a capture context a non-captured call is a warm-up that returns
    # zeros, so it would not exercise the kernel.
    for _ in range(num_warmups):
        step()
    barrier()

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Exiting ``capture`` registers the captured inputs with the peers. That
    # is a collective, so it runs after the capture ends, on every rank.
    with capture():
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(ingraph_calls):
                step()
    # Registration only agreed on the peers' addresses, it did not wait for
    # them. A rank that replays now hands its kernel an address a peer has yet
    # to publish.
    barrier()
    return graph


# ---------------------------------------------------------------------------
# Opening backends
# ---------------------------------------------------------------------------


def _reason_from(exc: Exception, what: str) -> str:
    """One line naming the exception, for the skipped column."""
    text = str(exc).splitlines()[0] if str(exc) else ""
    detail = f": {text}" if text else ""
    return f"{what} raised {type(exc).__name__}{detail}"


def _check_backend(backend: _Backend, tensor: "torch.Tensor") -> Optional[str]:
    """Why the tensor cannot run, or None. A raising check counts as a reason.

    A rank that raised here while the others went on into the collectives would
    leave them waiting, so the exception becomes a reason like any other and is
    then agreed across the ranks.
    """
    try:
        return backend.check(tensor)
    except Exception as e:
        return _reason_from(e, "check")


def _agree(ok: bool, cpu_group: "ProcessGroup") -> bool:
    """True only when every rank passes ``ok``.

    A rank that skips a backend while the others enter its collectives leaves
    them waiting forever, so every rank must take the same branch.
    """
    import torch
    import torch.distributed as dist

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(flag.item())


def _shape_reason(
    tensor: "torch.Tensor", supported_dtypes: Sequence["torch.dtype"]
) -> Optional[str]:
    """Why this tensor's dtype or layout is not one the kernel can run."""
    if tensor.dtype not in supported_dtypes:
        return f"dtype {tensor.dtype} is not supported"
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes % 16 != 0:
        return f"{nbytes}B is not a multiple of 16"
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        is_weak_contiguous,
    )

    if not is_weak_contiguous(tensor):
        return "tensor is not contiguous"
    return None


def _float_dtypes() -> Tuple["torch.dtype", "torch.dtype", "torch.dtype"]:
    import torch

    return (torch.float32, torch.float16, torch.bfloat16)


def _custom_ar_call(
    car: object, tensor: "torch.Tensor", past_cap: bool
) -> Optional["torch.Tensor"]:
    """One call, the way the server runs a custom all-reduce.

    Inside the class's cap that is ``custom_all_reduce``: in a capture context
    on a capturing stream it hands the kernel the input itself, otherwise it
    copies the input into the staging buffer. Past the cap, a class with
    ``_all_reduce_impl`` uses that, and a class with ``all_reduce`` uses that.
    """
    import torch

    custom = cast(_CustomProbe, car)
    if not past_cap:
        return custom.custom_all_reduce(tensor)
    capturing = bool(getattr(car, "_IS_CAPTURING", False)) and (
        torch.cuda.is_current_stream_capturing()
    )
    if hasattr(car, "_all_reduce_impl"):
        return custom._all_reduce_impl(
            tensor, registered=capturing and not bool(getattr(car, "tms_cudagraph", False))
        )
    return custom.all_reduce(
        tensor,
        registered_input=capturing
        and bool(getattr(car, "enable_register_for_capturing", False)),
    )


def _sglang_topology_ok(car: _SglangTopo) -> bool:
    from sglang.srt.utils import is_hip

    if not is_hip():
        return car.world_size == 2 or car.full_nvlink
    return bool(car.use_amd_deterministic_impl or car.full_nvlink)


def _import_class(qualname: str) -> type:
    """Import the class the scan named. The name is ``module.Class``."""
    import importlib

    module_name, _, class_name = qualname.rpartition(".")
    if not module_name or not class_name:
        raise ImportError(qualname)
    return cast(type, getattr(importlib.import_module(module_name), class_name))


def _constructor_parameters(cls: type) -> Dict[str, inspect.Parameter]:
    """Parameters ``cls`` can be called with.

    A subclass such as ``QuickAllReduceInt4`` only names ``algorithm`` and
    ``min_bytes`` and forwards everything else through ``**kwargs`` to
    ``FlyQuickAllReduce``. Those forwarded names are part of the call too.
    """
    merged: Dict[str, inspect.Parameter] = {}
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
        if klass is cls:
            merged.update(parameters)
            accepts_var_keyword = var_keyword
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
    cls: type,
    cpu_group: "ProcessGroup",
    device: "torch.device",
    algorithm: Optional[str] = None,
) -> object:
    """Build ``cls`` from the process group, device, and FlyDSL schedule it asks for."""
    import torch.distributed as dist

    kwargs: Dict[str, Union["ProcessGroup", "torch.device", str, int, bool]] = {}
    for name, param in _constructor_parameters(cls).items():
        if name == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in ("group", "cpu_group"):
            kwargs[name] = cpu_group
        elif name == "algorithm":
            if algorithm is None:
                if param.default is inspect.Parameter.empty:
                    raise TypeError(f"{cls.__name__} requires {name}")
            else:
                kwargs[name] = algorithm
        elif name == "device":
            kwargs["device"] = device
        elif name == "rank":
            kwargs["rank"] = dist.get_rank(group=cpu_group)
        elif name == "world_size":
            kwargs["world_size"] = dist.get_world_size(group=cpu_group)
        elif name == "enable_register_for_capturing":
            from sglang.srt.environ import envs

            kwargs["enable_register_for_capturing"] = (
                not envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
            )
        elif param.default is inspect.Parameter.empty:
            raise TypeError(f"{cls.__name__} requires {name}")
    return cls(**kwargs)


def _close_comm(comm: object) -> None:
    if comm is not None and hasattr(comm, "close"):
        comm.close()


# A quant-class allreduce accepts any contiguous bf16 payload up to this
# window. The check lives here so a declined size is a skip, not an exception
# in the timed loop.
_FLYDSL_MAX_BYTES = 4 * 1024**3
_FLYDSL_ALIGN = 16
_FLYDSL_WARMUP_BYTES = 1024 * 1024


def _open_scanned(
    qualname: str,
    methods: Sequence[str],
    quant_suffix: str,
    quant: str,
    lift_cap: bool,
    cast_bf16_to_fp16: bool,
    algorithm: str,
    cpu_group: "ProcessGroup",
    device: "torch.device",
) -> Optional[_Backend]:
    """Open the class ``qualname`` and call the collective the scan saw on it."""
    method_names = set(methods)
    comm: Optional[object] = None
    ok = False
    previous: Optional[Dict[str, Optional[str]]] = None
    try:
        if "quick_all_reduce" in method_names and not quant_suffix:
            os.environ["ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16"] = (
                "1" if cast_bf16_to_fp16 else "0"
            )
            previous = {name: os.environ.get(name) for name in _QR_QUANT_ENVS}
            for name in _QR_QUANT_ENVS:
                os.environ[name] = quant
        # After the variables above: the AITER module reads
        # AITER_QUICK_REDUCE_QUANTIZATION when it is first imported, and with
        # it unset its QuickAllReduce disables itself.
        cls = _import_class(qualname)
        comm = _construct(cls, cpu_group, device, algorithm=algorithm)
        if quant_suffix and hasattr(comm, "compile"):
            import torch

            warmup = torch.empty(
                _FLYDSL_WARMUP_BYTES // 2, dtype=torch.bfloat16, device=device
            )
            cast(_FlyComm, comm).compile(warmup, torch.empty_like(warmup))
            torch.cuda.synchronize(device)
        if "outplace_all_reduce" in method_names and "custom_all_reduce" not in method_names:
            ok = bool(getattr(comm, "available", False))
            if not ok:
                OPEN_ERRORS[qualname] = "it reports available=False here"
        else:
            ok = not getattr(comm, "disabled", False)
            if not ok:
                OPEN_ERRORS[qualname] = "it reports disabled=True here"
    except Exception as e:
        OPEN_ERRORS[qualname] = f"{type(e).__name__}: {e}"
        logger.warning("%s failed: %s", qualname, e)
    finally:
        if previous is not None:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    if not _agree(ok, cpu_group) or comm is None:
        OPEN_ERRORS.setdefault(qualname, "another rank could not open it")
        _close_comm(comm)
        return None
    return _backend_for(comm, method_names, quant_suffix, lift_cap, qualname)


def _backend_for(
    comm: object,
    methods: set[str],
    quant_suffix: str,
    lift_cap: bool,
    qualname: str,
) -> Optional[_Backend]:
    """Check and call chosen from the methods the scan recorded."""
    capture: CaptureFn = (
        cast(_Capturable, comm).capture if hasattr(comm, "capture") else _no_capture
    )
    close: Callable[[], None] = (
        cast(_Closeable, comm).close if hasattr(comm, "close") else (lambda: None)
    )
    if quant_suffix or (
        "allreduce" in methods and "quick_all_reduce" not in methods
    ):
        return _quant_backend(comm, qualname, capture, close)
    if "quick_all_reduce" in methods:
        return _quick_backend(comm, qualname, capture, close)
    if "custom_all_reduce" in methods:
        return _custom_backend(comm, lift_cap, qualname, capture, close)
    if "outplace_all_reduce" in methods:
        outplace = cast(_OutplaceComm, comm)

        def call_out(tensor: "torch.Tensor") -> Optional["torch.Tensor"]:
            with outplace.change_state(enable=True):
                return outplace.outplace_all_reduce(tensor)

        return _Backend(
            check=lambda tensor: None,
            call=call_out,
            close=close,
            capture=capture,
            impl=qualname,
            method="outplace_all_reduce",
        )
    if "all_reduce" in methods:
        return _all_reduce_backend(comm, qualname, capture, close)
    _close_comm(comm)
    return None


def _custom_backend(
    comm: object,
    lift_cap: bool,
    qualname: str,
    capture: CaptureFn,
    close: Callable[[], None],
) -> _Backend:
    has_past = hasattr(comm, "_all_reduce_impl") or hasattr(comm, "all_reduce")
    if not has_past:
        lift_cap = False
    aiter_past = hasattr(comm, "all_reduce") and not hasattr(comm, "_all_reduce_impl")
    supported = cast(
        Sequence["torch.dtype"],
        getattr(comm, "_SUPPORTED_DTYPES", None) or _float_dtypes(),
    )
    probe = cast(_CustomProbe, comm)
    past_cap_limit = 0
    if has_past:
        past_cap_limit = int(probe.max_size) // 2 if aiter_past else int(probe.max_size)
    past_cap: Dict[int, bool] = {}

    def check(tensor: "torch.Tensor") -> Optional[str]:
        if has_past:
            reason = _shape_reason(tensor, supported)
            if reason:
                return reason
            if not aiter_past and not _sglang_topology_ok(cast(_SglangTopo, comm)):
                return "not supported on this link topology"
        nbytes = tensor.numel() * tensor.element_size()
        if probe.should_custom_ar(tensor):
            past_cap[nbytes] = False
            return None
        if not lift_cap:
            return f"{nbytes}B was declined by should_custom_ar"
        if aiter_past and not (
            probe.world_size == 2 or bool(getattr(comm, "fully_connected", False))
        ):
            return "not supported on this link topology"
        if nbytes > past_cap_limit:
            return f"{nbytes}B does not fit the {past_cap_limit}B buffer"
        past_cap[nbytes] = True
        return None

    def call(tensor: "torch.Tensor") -> Optional["torch.Tensor"]:
        nbytes = tensor.numel() * tensor.element_size()
        return _custom_ar_call(comm, tensor, past_cap.get(nbytes, False))

    note = ""
    if lift_cap:
        note = f"cap lifted up to the {past_cap_limit}B buffer"
    return _Backend(
        check=check,
        call=call,
        close=close,
        capture=capture,
        impl=qualname,
        note=note,
        method="custom_all_reduce",
    )


def _quick_backend(
    comm: object, qualname: str, capture: CaptureFn, close: Callable[[], None]
) -> _Backend:
    quick = cast(_QuickComm, comm)

    def check(tensor: "torch.Tensor") -> Optional[str]:
        if not quick.should_quick_allreduce(tensor):
            reason = _shape_reason(tensor, quick._SUPPORTED_DTYPES)
            nbytes = tensor.numel() * tensor.element_size()
            return reason or f"{nbytes}B is outside the QuickReduce size window"
        return None

    return _Backend(
        check=check,
        call=quick.quick_all_reduce,
        close=close,
        capture=capture,
        impl=qualname,
        method="quick_all_reduce",
    )


def _quant_backend(
    comm: object, qualname: str, capture: CaptureFn, close: Callable[[], None]
) -> _Backend:
    import torch

    floor = int(getattr(comm, "min_bytes", 0))
    fly = cast(_FlyComm, comm)

    def prepare(sizes: List[int]) -> None:
        if not hasattr(comm, "preload"):
            return
        usable = [int(size) for size in sizes if int(size) >= floor]
        if not usable:
            return
        fly.preload(payload_range=(min(usable), max(usable)))
        torch.cuda.synchronize(fly.device if hasattr(comm, "device") else None)

    def check(tensor: "torch.Tensor") -> Optional[str]:
        if tensor.dtype != torch.bfloat16:
            return "quant allreduce supports bf16"
        if not tensor.is_contiguous():
            return "quant allreduce requires a contiguous tensor"
        if tensor.data_ptr() % _FLYDSL_ALIGN:
            return "quant allreduce requires 16-byte alignment"
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes % _FLYDSL_ALIGN:
            return f"{nbytes}B is not a multiple of {_FLYDSL_ALIGN}"
        if nbytes < floor:
            return f"{nbytes}B is below the {floor}B floor"
        if nbytes > _FLYDSL_MAX_BYTES:
            return f"{nbytes}B exceeds the 4GiB window"
        return None

    def call(tensor: "torch.Tensor") -> "torch.Tensor":
        out = torch.empty_like(tensor)
        fly.allreduce(tensor, out)
        return out

    return _Backend(
        check=check,
        call=call,
        close=close,
        capture=capture,
        prepare=prepare,
        impl=qualname,
        method="allreduce",
    )


def _all_reduce_backend(
    comm: object, qualname: str, capture: CaptureFn, close: Callable[[], None]
) -> _Backend:
    def check(tensor: "torch.Tensor") -> Optional[str]:
        if hasattr(comm, "should_torch_symm_mem_allreduce"):
            symm = cast(_SymmComm, comm)
            if not symm.should_torch_symm_mem_allreduce(tensor):
                return _shape_reason(tensor, (symm.dtype,)) or "tensor was declined"
            return None
        plain = cast(_AllReduceCall, comm)
        if hasattr(comm, "should_custom_ar") and not plain.should_custom_ar(tensor):
            nbytes = tensor.numel() * tensor.element_size()
            return f"{nbytes}B was declined by should_custom_ar"
        return None

    return _Backend(
        check=check,
        call=cast(_AllReduceCall, comm).all_reduce,
        close=close,
        capture=capture,
        impl=qualname,
        method="all_reduce",
    )


def _cpu_group(process_group: "ProcessGroup") -> "ProcessGroup":
    """Custom all-reduce, QuickReduce and PyNccl attach to a gloo process group, as in the server."""
    import torch.distributed as dist

    if dist.get_backend(process_group) != dist.Backend.NCCL:
        return process_group
    return dist.new_group(backend="gloo")


_OPENERS = {"scanned": _open_scanned}


def _open_backends(
    bound: Dict[str, ReadySpec],
    verbose: bool,
) -> Dict[str, _Backend]:
    """Open every backend once, in the same order on every rank.

    ``bound`` maps the table name to its opener and kwargs. Each torchrun
    process is one GPU and calls this once; the ranks pass the same map, so
    they open the same communicators.
    """
    backends: Dict[str, _Backend] = {}
    for name, spec in bound.items():
        if verbose:
            print(f"  opening {name}", flush=True)
        try:
            opener = _OPENERS[spec["opener"]]
        except KeyError:
            raise ValueError(
                f"{name}: selection opener {spec['opener']!r} has no tuner "
                "implementation"
            ) from None
        params = spec["params"]
        opened = opener(
            qualname=params["qualname"],
            methods=params["methods"],
            quant_suffix=params["quant_suffix"],
            quant=params["quant"],
            lift_cap=params["lift_cap"],
            cast_bf16_to_fp16=params["cast_bf16_to_fp16"],
            algorithm=params["algorithm"],
            cpu_group=params["cpu_group"],
            device=params["device"],
        )
        if opened is None:
            if verbose:
                print(f"  {name}: unavailable", flush=True)
            continue
        backends[name] = opened
        if verbose:
            print(f"  {name}: ready", flush=True)
            if opened.note:
                print(f"  {opened.note}", flush=True)
    return backends


# ---------------------------------------------------------------------------
# Scan and command-line options
# ---------------------------------------------------------------------------


def plan_scanned_backends(
    *,
    aiter_dir: str,
    sglang_dir: str,
    scandirs: Sequence[str],
    qr_quant: str,
    ignore_acr_max_size: bool,
    ignore_scr_max_size: bool,
    qr_cast_bf16_to_fp16: bool,
    skip: Sequence[str],
    fly_algorithm: str = "mesh",
    verbose: bool = False,
) -> Dict[str, OpenerSpec]:
    """Scan the AITER and SGLang trees: the communicators the tuner can build, by full class name.

    It reads source files only. No GPU, no process group and no import of the
    scanned classes, so a launcher can call it before any torchrun starts.
    """
    scan = scan_aiter(aiter_dir, scandirs)
    sglang_scan = scan_sglang(sglang_dir, scandirs)
    plan, skipped, defaulted, left_out = backend_plan(
        scan,
        sglang_scan,
        qr_quant,
        ignore_acr_max_size=ignore_acr_max_size,
        ignore_scr_max_size=ignore_scr_max_size,
        qr_cast_bf16_to_fp16=qr_cast_bf16_to_fp16,
        skip=skip,
    )
    if verbose:
        print("Scan directories:", flush=True)
        for entry in scan_dirs(scandirs):
            print(f"  {entry}", flush=True)
        print(format_scan(scan, sglang_scan, qr_quant), flush=True)
        print(f"FlyDSL algorithm: {fly_algorithm}", flush=True)
        print("Opened from the scan:", flush=True)
        if plan:
            for name in plan:
                print(f"  {name}", flush=True)
        else:
            print("  (none)", flush=True)
        if defaulted:
            print(f"Run at their default regime, not {qr_quant}:", flush=True)
            for name in defaulted:
                print(f"  {name}", flush=True)
        if left_out:
            print("Left out by quant (no lossless default):", flush=True)
            for name in left_out:
                print(f"  {name}", flush=True)
        if skipped:
            print("Not opened:", flush=True)
            for name in skipped:
                print(f"  {name}", flush=True)
        unknown = unmatched_skips(
            [item.qualname for item in (*scan.found, *sglang_scan.found)],
            skip,
        )
        if unknown:
            print("Skip names matched no scanned class:", flush=True)
            for name in unknown:
                print(f"  {name}", flush=True)
    return plan


def bool01(value: str) -> bool:
    """An argparse type for a 0/1 flag."""
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected 0 or 1")


def add_scan_arguments(parser: argparse.ArgumentParser) -> None:
    """The options that decide which communicators the scan finds and how they are built.

    Every command that scans or opens backends takes the same ones.
    """
    parser.add_argument(
        "--aiter-dir",
        default=DEFAULT_AITER_DIR,
        help=(
            "AITER source tree to parse for communicator classes and "
            f"quantizations. Default {DEFAULT_AITER_DIR}."
        ),
    )
    parser.add_argument(
        "--sglang-dir",
        default=DEFAULT_SGLANG_DIR,
        help=(
            "Directory that contains the sglang package. Its device "
            f"communicators are parsed and logged. Default {DEFAULT_SGLANG_DIR}."
        ),
    )
    parser.add_argument(
        "--qr-quant",
        default="FP",
        help=(
            "Regime for the classes that offer one (HIP QuickReduce, FlyDSL), any name. Default FP, "
            "which is lossless. A class that declares this regime runs it. A class that declares "
            "regimes but not this one runs its lossless default FP, and is left out if it has no "
            "lossless default (FlyDSL, whose only regime is INT4, so it runs only at INT4). The rest "
            "run their plain all-reduce. A regime a class declares but cannot run in this setup (for "
            "example INT3 above TP2) makes that backend's run fail, and the sweep goes on."
        ),
    )
    parser.add_argument(
        "--qr-cast-bf16-to-fp16",
        type=int,
        choices=(0, 1),
        default=1,
        help=(
            "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16 for HIP QuickReduce. 1 (the "
            "server default) casts inside the timed kernel."
        ),
    )
    parser.add_argument(
        "--scandir",
        nargs="+",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Directories or files to parse for communicator classes. A "
            "relative path is taken under --aiter-dir or --sglang-dir, "
            "whichever has it; an absolute path must be inside one of them. "
            "'*' is allowed. Give it to replace the defaults, so list the "
            "SGLang directory too if it should still be scanned. Repeat the "
            "flag, or pass several paths after one --scandir. Default: "
            + ", ".join(DEFAULT_SCAN_DIRS)
            + "."
        ),
    )
    parser.add_argument(
        "--fly-algorithm",
        default="mesh",
        choices=("mesh", "ring"),
        help=(
            "FlyQuickAllReduce schedule, also applied to QuickAllReduceInt4. "
            "AITER registers two. mesh (default): each rank pushes to all "
            "N-1 peers on both the reduce-scatter and the all-gather, two "
            "hops, the xGMI schedule, and QuickAllReduceInt4's own default. "
            "ring: 2(N-1) hops, each a single write to one neighbor, the "
            "PCIe schedule."
        ),
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        action="append",
        default=[],
        metavar="CLASS",
        help=(
            "Communicators to leave out of the timing. Each value is a full "
            "class name, for example "
            "aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4, or "
            "the class name alone. Use it when a class is obsolete on this "
            "AITER pin, or when its accuracy is not acceptable. Repeat the "
            "flag, or pass several names after one --skip."
        ),
    )
    parser.add_argument(
        "--ignore-acr-max-size",
        type=bool01,
        default=False,
        help=(
            "1: time AITER past AITER_CUSTOM_AR_MAX_SIZE, up to half its "
            "registered pool. The server runs such a row the same way."
        ),
    )
    parser.add_argument(
        "--ignore-scr-max-size",
        type=bool01,
        default=False,
        help=(
            "1: time SGLang's custom all-reduce past its max size, up to "
            "its buffer. The server runs such a row the same way."
        ),
    )


def scan_kwargs(args: argparse.Namespace) -> Dict[str, object]:
    """The keywords of ``plan_scanned_backends`` and ``_open_scanned_backends``, from parsed scan arguments."""
    return {
        "aiter_dir": args.aiter_dir,
        "sglang_dir": args.sglang_dir,
        "scandirs": tuple(path for paths in args.scandir for path in paths),
        "qr_quant": args.qr_quant,
        "ignore_acr_max_size": args.ignore_acr_max_size,
        "ignore_scr_max_size": args.ignore_scr_max_size,
        "qr_cast_bf16_to_fp16": bool(args.qr_cast_bf16_to_fp16),
        "fly_algorithm": args.fly_algorithm,
        "skip": tuple(name for names in args.skip for name in names),
    }


def scan_cli_args(args: argparse.Namespace) -> List[str]:
    """The command-line words that give another process the same scan arguments."""
    words = [
        "--aiter-dir", args.aiter_dir,
        "--sglang-dir", args.sglang_dir,
        "--qr-quant", args.qr_quant,
        "--qr-cast-bf16-to-fp16", str(int(args.qr_cast_bf16_to_fp16)),
        "--fly-algorithm", args.fly_algorithm,
        "--ignore-acr-max-size", str(int(args.ignore_acr_max_size)),
        "--ignore-scr-max-size", str(int(args.ignore_scr_max_size)),
    ]  # fmt: skip
    for paths in args.scandir:
        words += ["--scandir", *paths]
    for names in args.skip:
        words += ["--skip", *names]
    return words


def _open_scanned_backends(
    *,
    aiter_dir: str,
    sglang_dir: str,
    scandirs: Sequence[str],
    qr_quant: str,
    ignore_acr_max_size: bool,
    ignore_scr_max_size: bool,
    qr_cast_bf16_to_fp16: bool,
    fly_algorithm: str,
    skip: Sequence[str],
    cpu_group: "ProcessGroup",
    device: "torch.device",
    verbose: bool,
    only: Optional[str] = None,
) -> Dict[str, _Backend]:
    """Scan the AITER and SGLang trees and open every communicator the tuner can build.

    ``only`` is a full class name from the scan: open that one communicator
    and no other.
    """
    plan = plan_scanned_backends(
        aiter_dir=aiter_dir,
        sglang_dir=sglang_dir,
        scandirs=scandirs,
        qr_quant=qr_quant,
        ignore_acr_max_size=ignore_acr_max_size,
        ignore_scr_max_size=ignore_scr_max_size,
        qr_cast_bf16_to_fp16=qr_cast_bf16_to_fp16,
        skip=skip,
        fly_algorithm=fly_algorithm,
        verbose=verbose,
    )
    if only is not None:
        if only not in plan:
            raise ValueError(
                f"{only!r} is not a backend of the scan. The scan has: {', '.join(plan) or 'none'}"
            )
        plan = {only: plan[only]}
    ready: Dict[str, ReadySpec] = {}
    for name, spec in plan.items():
        params = spec["params"]
        ready[name] = {
            "opener": spec["opener"],
            "params": {
                "qualname": params["qualname"],
                "methods": params["methods"],
                "quant_suffix": params["quant_suffix"],
                "quant": params["quant"],
                "lift_cap": params["lift_cap"],
                "cast_bf16_to_fp16": params["cast_bf16_to_fp16"],
                "cpu_group": cpu_group,
                "device": device,
                "algorithm": fly_algorithm,
            },
        }
    backends = _open_backends(ready, verbose)
    return backends
