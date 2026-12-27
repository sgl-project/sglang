"""Common all-reduce backend interface, family adapters, and AITER/SGLang scan constants.

An adapter needs a process group and a device, no server and no model. ``check`` answers for a
tensor of any shape and dtype, not only for the flat bf16 buffers the tuner makes.

All AITER- and SGLang-specific knowledge lives here: the source directories to scan
(``SCAN_DIRS``), skipped classes (``SKIP_CLASSES``), quantization/env patterns, the
default callable method allowlist (``CALLABLE_METHODS``), and the ``CALLABLE_ADAPTER_MAP``
dispatch table mapping each method name to its ``AllReduceBackend`` adapter.

``torch`` is imported lazily-safe so ``scan_comms.py`` can import the constants without
requiring ``torch`` or a GPU.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import os
import re
from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterator,
    Optional,
    Sequence,
    Tuple,
)

if TYPE_CHECKING:
    import torch
    from torch.distributed import ProcessGroup

    from sglang.auto_tune.scan_comms import ScannedParams

try:
    import torch
    import torch.distributed as dist
except ImportError:  # pragma: no cover - CPU-only scan_comms import
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]

# Where the communicators live. Each entry is a directory or a file, relative
# to the AITER tree (``--aiter-dir``) or to the directory that contains the
# ``sglang`` package (``--sglang-dir``); a tree is read for the entries it has
# and ignores the others. An entry may use ``*``. The rest of each tree is
# kernels.
# FlyDSL all-reduce is whichever ``quick_allreduce*.py`` that revision ships:
# ``quick_allreduce.py`` on current AITER, ``quick_allreduce_int4.py`` on
# older trees such as 90596736. The scan reads the files that exist.
SCAN_DIRS: Tuple[str, ...] = (
    "aiter/dist/device_communicators",
    "aiter/ops/flydsl",
    "sglang/srt/distributed/device_communicators",
)

# An entry with dots is the full name of one class, for a name that two packages share.
SKIP_CLASSES = frozenset(
    {
        # The same out-of-place ncclAllReduce as AITER's PyNcclCommunicator, which competes: timing both
        # lets noise pick the champion and makes a server open two RCCL communicators.
        "sglang.srt.distributed.device_communicators.pynccl.PyNcclCommunicator",
        "FlyDSLQuickAllReduce",  # wrapper around ops.flydsl.quick_allreduce.FlyQuickAllReduce
        "CudaCommunicator",  # dispatcher: calls the first of the other AITER classes that accepts
        "DeviceCommunicatorBase",  # base class of CudaCommunicator, plain torch.distributed
        "DpxHierAllReduce",  # gfx1250-only helper instantiated by CustomAllReduceV2 (requires pairs)
        "HierRingSimpleAllReduce",  # gfx1250-only helper instantiated by CustomAllReduceV2 (requires pairs)
        "RingSimpleAllReduce",  # gfx1250-only helper instantiated by CustomAllReduceV2 (requires num_channels)
    }
)

# The constructor keyword a class takes its quantization regime from, whose default is the
# regime it runs when the tuner does not pass one.
QUANT_PARAMETER = "quantization"

COMM_NAME = re.compile(r"(AllReduce|Allreduce|Communicator)$")

QUANT_CLASS = re.compile(r"QuickAllReduce(Int4|INT4|INT8|INT6|INT3|FP8|FP)$")
FLY_MODULE_PREFIX = "aiter.ops.flydsl"

# The environment variables a QuickReduce module reads to pick its regime and to decide
# whether bf16 is cast to fp16. AITER spells them ``AITER_QUICK_REDUCE_...`` and SGLang
# ``ROCM_QUICK_REDUCE_...``, and each module ignores the other's spelling, so the names a
# module reads are taken from that module.
QR_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_QUANTIZATION")
QR_CAST_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_CAST_BF16_TO_FP16")

# AST symbol names and special method names recognised in AITER / SGLang communicator modules.
QR_REGIME_CLASS = "QuickReduceRegime"
FLY_QUANTIZATIONS_VAR = "FLY_QUANTIZATIONS"
HIP_QR_METHOD = "quick_all_reduce"
LAMPORT_METHOD = "lamport_all_reduce"


def _capture_register_enabled() -> bool:
    """SGLang's memory saver turns off registration for CUDA graph capture; the opposite is passed on."""
    from sglang.srt.environ import envs

    return not envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()


def _tlx_max_bytes() -> int:
    """Maximum message size in bytes for ``TlxAllReduce`` (``SGLANG_TLX_ALLREDUCE_MAX_BYTES``)."""
    from sglang.srt.environ import envs

    return envs.SGLANG_TLX_ALLREDUCE_MAX_BYTES.get()


# Constructor parameters the tuner fills in, by name, from the process group, device and FlyDSL
# schedule of the opener. A name not here is filled only if it has a default. Each value is
# computed when that parameter is asked for, so a class that does not take it reads nothing.
# Update this when a scanned class's constructor changes in AITER or SGLang.
CONSTRUCT_PARAM_VAL: Dict[str, Callable[[ProcessGroup, torch.device, str], Any]] = {
    "group": lambda group, device, algorithm: group,
    "cpu_group": lambda group, device, algorithm: group,
    "algorithm": lambda group, device, algorithm: algorithm,
    "device": lambda group, device, algorithm: device,
    "rank": lambda group, device, algorithm: dist.get_rank(group=group),
    "world_size": lambda group, device, algorithm: dist.get_world_size(group=group),
    "max_bytes": lambda group, device, algorithm: _tlx_max_bytes(),
    "enable_register_for_capturing": lambda group, device, algorithm: (
        _capture_register_enabled()
    ),
}

# Class-specific adapter overrides by full name, checked before ``CALLABLE_ADAPTER_MAP``.
CLASS_ADAPTER_MAP: Dict[str, str] = {
    "sglang.srt.distributed.device_communicators.tlx_all_reduce.TlxAllReduce": "TlxARBackend",
}

# Default mapping from callable all-reduce method name to its ``AllReduceBackend`` adapter class.
# Order defines selection priority in ``select_methods`` when a class exposes multiple methods.
CALLABLE_ADAPTER_MAP: Dict[str, str] = {
    "outplace_all_reduce": "PlainARBackend",
    HIP_QR_METHOD: "QuickARBackend",
    "custom_all_reduce": "CustomARBackend",
    "all_reduce": "PlainARBackend",
    "allreduce": "AiterOpsFlydsl",
    "fly_ar": "FlyDSLBackend",
    "pcie_ipc_all_reduce": "PcieIpcBackend",
    LAMPORT_METHOD: "LamportARBackend",
}

# Default callable all-reduce method names recognised by ``scan_comms.py`` (override with ``--callable``).
CALLABLE_METHODS: Tuple[str, ...] = tuple(CALLABLE_ADAPTER_MAP)


def select_methods(methods: Sequence[str]) -> Tuple[str, ...]:
    """Select the competition method(s) for a scanned communicator class.

    - Pick the highest-priority method according to ``CALLABLE_METHODS`` order
      (falling back to the first surviving method for custom ``--callable`` names).
    - Keep ``lamport_all_reduce`` as a separate gfx1250 entry when present.
    """
    out: list[str] = []
    lamport = [m for m in methods if m == LAMPORT_METHOD]
    rest = [m for m in methods if m != LAMPORT_METHOD]
    if rest:
        out.append(next((m for m in CALLABLE_METHODS if m in rest), rest[0]))
    out.extend(lamport)
    return tuple(out)


def agree(ok: bool, group: ProcessGroup) -> bool:
    """True only when every rank passes ``ok``."""
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _declined(tensor: torch.Tensor, predicate: str, detail: str = "") -> str:
    nbytes = tensor.numel() * tensor.element_size()
    return f"{nbytes}B of {tensor.dtype} was declined by {predicate}{detail}"


@contextlib.contextmanager
def _temporary_env(settings: Dict[str, str]) -> Iterator[None]:
    """Set ``settings`` in ``os.environ`` for the body and restore every touched key afterwards."""
    clean = {k: v for k, v in settings.items() if k}
    if not clean:
        yield
        return
    previous = {name: os.environ.get(name) for name in clean}
    os.environ.update(clean)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class AllReduceBackend(ABC):
    """One opened all-reduce, as the tuner times it.

    Subclasses own everything specific to their family: the environment it is built under,
    how a tensor is checked, the collective call, and optional preparation.
    """

    @classmethod
    def env(cls, params: ScannedParams) -> Dict[str, str]:
        """Environment variables set while the communicator is imported and constructed."""
        return {}

    @classmethod
    def pre_open_blocker(cls, group: ProcessGroup, device: torch.device) -> str:
        """Why this backend cannot be opened on ``group``, or ``""`` when ready to construct.

        Runs before the communicator class is imported or built, for classes that do not
        refuse an unsupported setup themselves.
        """
        return ""

    @classmethod
    def unavailable_reason(cls, comm: Any) -> str:
        """Why ``comm`` cannot run here, or ``""`` when ready.

        ``available`` is the primary flag when present (a class that keeps both leaves
        ``disabled`` True until ``change_state`` turns it on).
        """
        available = getattr(comm, "available", None)
        if available is not None:
            return "" if available else "it reports available=False here"
        if getattr(comm, "disabled", False):
            return "it reports disabled=True here"
        return ""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        self.comm = comm
        self.name = params["qualname"]
        self.quant = params["quant"]
        change_state = getattr(comm, "change_state", None)
        self._enable: Optional[Callable[[], ContextManager[None]]] = (
            functools.partial(change_state, enable=True)
            if callable(change_state)
            else None
        )
        capture_fn = getattr(comm, "capture", None)
        self._capture: Optional[Callable[[], ContextManager[None]]] = (
            capture_fn if callable(capture_fn) else None
        )
        self.has_own_capture: bool = self._capture is not None
        self._close: Callable[[], None] = getattr(
            comm, "close", getattr(comm, "destroy", lambda: None)
        )

    def prepare(self, sizes: Optional[Sequence[int]] = None) -> None:
        """Optional one-time preparation before the first call (e.g. kernel preloading).

        ``sizes`` are the only message sizes that will be reduced, None when any size may come.
        """

    def capture(self) -> ContextManager[None]:
        """The class's own graph capture scope, or a no-op context when it brings none."""
        return (
            self._capture() if self._capture is not None else contextlib.nullcontext()
        )

    def scope(self) -> ContextManager[None]:
        """The scope that enables the collective (e.g. ``change_state(enable=True)``)."""
        return self._enable() if self._enable is not None else contextlib.nullcontext()

    def close(self) -> None:
        self._close()

    @abstractmethod
    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        """Return ``None`` if this backend accepts ``tensor``, else why it declines."""

    @abstractmethod
    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        """Run one out-of-place all-reduce: ``tensor`` is kept, the result has its shape."""

    def check(self, tensor: torch.Tensor) -> Optional[str]:
        with self.scope():
            return self._check(tensor)

    def call(self, tensor: torch.Tensor) -> torch.Tensor:
        with self.scope():
            out = self._reduce(tensor)
        if out is None:
            raise RuntimeError(
                f"[{self.name}] the call returned None after its check passed"
            )
        return out


class CustomARBackend(AllReduceBackend):
    """Custom all-reduce: ``should_custom_ar`` decides, with optional past-cap IPC staging."""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        super().__init__(comm, params)
        self._has_past_cap_impl = hasattr(comm, "_all_reduce_impl")
        self._has_plain_all_reduce = hasattr(comm, "all_reduce")
        self._tracks_capturing = hasattr(comm, "_IS_CAPTURING")
        self._tms_cudagraph = bool(getattr(comm, "tms_cudagraph", False))
        self._register_for_capturing = bool(
            getattr(comm, "enable_register_for_capturing", False)
        )
        pool = getattr(comm, "buffer", None)
        staging_bytes = (
            pool.numel() * pool.element_size()
            if isinstance(pool, torch.Tensor)
            else int(getattr(comm, "max_size", 0))
        )
        self._lift_cap = bool(params["lift_cap"]) and (
            self._has_past_cap_impl or self._has_plain_all_reduce
        )
        two_stage = self._has_plain_all_reduce and not self._has_past_cap_impl
        self._pool = staging_bytes // 2 if two_stage else staging_bytes
        self._past_cap: Dict[int, bool] = {}

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        nbytes = tensor.numel() * tensor.element_size()
        if self.comm.should_custom_ar(tensor):
            self._past_cap[nbytes] = False
            return None
        if not self._lift_cap:
            return _declined(tensor, "should_custom_ar")
        # Everything should_custom_ar weighs except size holds for a 16B head of the same tensor.
        # The head is taken from the flat view: slicing a 2-D tensor would take whole rows.
        if nbytes % 16 or not tensor.is_contiguous():
            return _declined(tensor, "should_custom_ar", ", and not for its size")
        if not self.comm.should_custom_ar(
            tensor.view(-1)[: 16 // tensor.element_size()]
        ):
            return _declined(tensor, "should_custom_ar", ", and not for its size")
        if nbytes > self._pool:
            return (
                f"{nbytes}B does not fit the {self._pool}B pool "
                "a past-cap call copies through"
            )
        self._past_cap[nbytes] = True
        return None

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        nbytes = tensor.numel() * tensor.element_size()
        if not self._past_cap.get(nbytes, False):
            return self.comm.custom_all_reduce(tensor)
        capturing = (
            self._tracks_capturing
            and self.comm._IS_CAPTURING
            and torch.cuda.is_current_stream_capturing()
        )
        if self._has_past_cap_impl:
            return self.comm._all_reduce_impl(
                tensor, registered=capturing and not self._tms_cudagraph
            )
        return self.comm.all_reduce(
            tensor, registered_input=capturing and self._register_for_capturing
        )


class QuickARBackend(AllReduceBackend):
    """HIP QuickReduce configured via its module's regime and cast environment variables."""

    @classmethod
    def env(cls, params: ScannedParams) -> Dict[str, str]:
        if params["quant_suffix"]:
            return {}
        return {
            params["quant_env"]: params["quant"],
            params["cast_env"]: "1" if params["cast_bf16_to_fp16"] else "0",
        }

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        if self.comm.should_quick_allreduce(tensor):
            return None
        return _declined(tensor, "should_quick_allreduce")

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        return self.comm.quick_all_reduce(tensor)


class AiterOpsFlydsl(AllReduceBackend):
    """FlyDSL-style quantized all-reduce, from ``min_bytes`` up, writing into a fresh tensor."""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        super().__init__(comm, params)
        self._floor = int(getattr(comm, "min_bytes", 0))
        self._has_preload = callable(getattr(comm, "preload", None))
        self._device = getattr(comm, "device", None)

    def prepare(self, sizes: Optional[Sequence[int]] = None) -> None:
        if not self._has_preload:
            return
        if sizes is None:
            self.comm.preload()
            torch.cuda.synchronize(self._device)
            return
        usable = [size for size in sizes if size >= self._floor]
        if not usable:
            return
        self.comm.preload(payload_range=(min(usable), max(usable)))
        torch.cuda.synchronize(self._device)

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes < self._floor:
            return f"{nbytes}B is below the {self._floor}B floor the class declares"
        # The class has no predicate of its own: it raises on a tensor its kernels cannot read.
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
            return f"{tensor.dtype} is not a contiguous bf16 tensor"
        if nbytes % 16 or tensor.data_ptr() % 16:
            return f"{nbytes}B at {tensor.data_ptr():#x} is not 16-byte aligned"
        return None

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        out = torch.empty_like(tensor)
        self.comm.allreduce(tensor, out)
        return out


class FlyDSLBackend(AllReduceBackend):
    """FlyDSL schedule, opted in via ``AITER_FLY_AR=1`` during construction."""

    @classmethod
    def env(cls, params: ScannedParams) -> Dict[str, str]:
        return {"AITER_FLY_AR": "1"}

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        if self.comm.should_fly_ar(tensor):
            return None
        return _declined(tensor, "should_fly_ar")

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        return self.comm.fly_ar(tensor)


class PcieIpcBackend(AllReduceBackend):
    """FlashInfer PCIe IPC all-reduce, reshaping 1-D buffers to ``(1, -1)``."""

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        if not tensor.is_contiguous():
            return "the tensor is not contiguous"
        if self.comm.should_pcie_ipc_ar(tensor.view(1, -1)):
            return None
        return _declined(tensor, "should_pcie_ipc_ar")

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        out = self.comm.pcie_ipc_all_reduce(tensor.view(1, -1))
        return None if out is None else out.view(tensor.shape)


class PlainARBackend(AllReduceBackend):
    """Plain ``all_reduce`` or ``outplace_all_reduce``, with optional predicate checks."""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        super().__init__(comm, params)
        self._method = params["method"]
        self._outplace = self._method == "outplace_all_reduce"
        self._has_symm_mem_check = hasattr(comm, "should_torch_symm_mem_allreduce")
        self._has_mscclpp_check = hasattr(comm, "should_mscclpp_allreduce")
        self._has_custom_ar_check = hasattr(comm, "should_custom_ar")
        self._has_all_reduce_check = hasattr(comm, "should_all_reduce")

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        if self._outplace:
            return None
        if self._has_symm_mem_check and not self.comm.should_torch_symm_mem_allreduce(
            tensor
        ):
            return _declined(tensor, "should_torch_symm_mem_allreduce")
        if self._has_mscclpp_check and not self.comm.should_mscclpp_allreduce(tensor):
            return _declined(tensor, "should_mscclpp_allreduce")
        if self._has_custom_ar_check and not self.comm.should_custom_ar(tensor):
            return _declined(tensor, "should_custom_ar")
        if self._has_all_reduce_check and not self.comm.should_all_reduce(tensor):
            return _declined(tensor, "should_all_reduce")
        return None

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        # MSCCL++ reduces into its input, so it gets a copy, as in ``GroupCoordinator``.
        if self._has_mscclpp_check:
            tensor = tensor.clone()
        return getattr(self.comm, self._method)(tensor)


class LamportARBackend(AllReduceBackend):
    """Lamport all-reduce (gfx1250 route on ``CustomAllreduce``)."""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        super().__init__(comm, params)
        self._has_lamport_check = hasattr(comm, "should_lamport_ar")

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        if self._has_lamport_check and not self.comm.should_lamport_ar(tensor):
            return _declined(tensor, "should_lamport_ar")
        return None

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        return self.comm.lamport_all_reduce(tensor)


class TlxARBackend(AllReduceBackend):
    """TLX one-stage all-reduce (``TlxAllReduce``): gates construction on Triton spin-loop support."""

    @classmethod
    def pre_open_blocker(cls, group: ProcessGroup, device: torch.device) -> str:
        """Why ``TlxAllReduce`` cannot run on ``group``, or ``""``. Collective, the same answer on every rank.

        The class does not check this itself; ``maybe_create_tlx_all_reduce`` does it for the server. A Triton that
        drops the spin loops of its barriers still launches the kernel, but unsynchronized.
        """
        from sglang.kernels.ops.communication import tlx
        from sglang.srt.distributed.device_communicators import tlx_all_reduce

        world_size = dist.get_world_size(group=group)
        if world_size not in tlx.ONE_STAGE_ALL_REDUCE_WORLD_SIZES:
            return f"no kernel for {world_size} ranks"
        return "; ".join(
            tlx_all_reduce._group_blockers(group, device, _tlx_max_bytes())
        )

    def _check(self, tensor: torch.Tensor) -> Optional[str]:
        if self.comm.should_all_reduce(tensor):
            return None
        return _declined(tensor, "should_all_reduce")

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        return self.comm.all_reduce(tensor)


def _constructor_parameters(cls: type) -> Dict[str, inspect.Parameter]:
    """Parameters ``cls`` can be called with, including those forwarded through ``**kwargs``."""
    merged: Dict[str, inspect.Parameter] = {}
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
        if name in CONSTRUCT_PARAM_VAL:
            kwargs[name] = CONSTRUCT_PARAM_VAL[name](group, device, algorithm)
        elif param.default is inspect.Parameter.empty:
            raise TypeError(f"{cls.__name__} requires {name}")
    return cls(**kwargs)


def open_backend(
    params: ScannedParams,
    group: ProcessGroup,
    device: torch.device,
    algorithm: str,
) -> Tuple[Optional[AllReduceBackend], str]:
    """Build the scanned class and wrap it in its family adapter.

    Collective: every rank takes the same branch, so a class one rank cannot open is closed
    on all of them. Environment variables requested by the adapter's ``env(params)`` are set
    before importing the module and restored afterwards.
    """
    method = params["method"]
    if not method:
        return None, "no callable method in params"
    qualname = params["qualname"]
    adapter_name = CLASS_ADAPTER_MAP.get(qualname) or CALLABLE_ADAPTER_MAP.get(method)
    if adapter_name is not None:
        adapter_cls: type[AllReduceBackend] = globals()[adapter_name]
    else:
        adapter_cls = AiterOpsFlydsl if params["quant_suffix"] else PlainARBackend

    backend: Optional[AllReduceBackend] = None
    why = ""
    with _temporary_env(adapter_cls.env(params)):
        try:
            why = adapter_cls.pre_open_blocker(group, device)
            if not why:
                module_name, _, class_name = qualname.rpartition(".")
                cls = getattr(importlib.import_module(module_name), class_name)
                comm = _construct(cls, group, device, algorithm)
                backend = adapter_cls(comm, params)
                why = adapter_cls.unavailable_reason(comm)
        except Exception as error:
            why = f"{type(error).__name__}: {error}"
    if not agree(not why, group) or backend is None:
        if backend is not None:
            backend.close()
        return None, why or "another rank could not open it"
    return backend, ""
