"""Common all-reduce backend interface and family adapters for ``all_reduce_worker``.

Each scanned communicator family is wrapped by one subclass of ``AllReduceBackend``. The
scanner (``scan_comms.py``) decides ``params["kind"]`` once, and ``open_backend`` looks up
the matching adapter in ``BACKEND_FOR_KIND`` without re-inferring the family from method
names.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import os
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterator,
    Optional,
    Sequence,
    Tuple,
)

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.auto_tune.scan_comms import ScannedParams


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

    def prepare(self, sizes: Sequence[int]) -> None:
        """Optional one-time preparation before timing begins (e.g. kernel preloading)."""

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
        """Run one out-of-place all-reduce of ``tensor``."""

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
        if not self.comm.should_custom_ar(tensor[: 16 // tensor.element_size()]):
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


class QuantARBackend(AllReduceBackend):
    """FlyDSL-style quantized all-reduce, from ``min_bytes`` up, writing into a fresh tensor."""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        super().__init__(comm, params)
        self._floor = int(getattr(comm, "min_bytes", 0))
        self._has_preload = callable(getattr(comm, "preload", None))
        self._device = getattr(comm, "device", None)

    def prepare(self, sizes: Sequence[int]) -> None:
        if not self._has_preload:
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
        if self.comm.should_pcie_ipc_ar(tensor.view(1, -1)):
            return None
        return _declined(tensor, "should_pcie_ipc_ar")

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        out = self.comm.pcie_ipc_all_reduce(tensor.view(1, -1))
        return None if out is None else out.view(-1)


class PlainARBackend(AllReduceBackend):
    """Plain ``all_reduce`` or ``outplace_all_reduce``, with optional predicate checks."""

    def __init__(self, comm: Any, params: ScannedParams) -> None:
        super().__init__(comm, params)
        self._outplace = params["kind"] == "outplace"
        self._has_symm_mem_check = hasattr(comm, "should_torch_symm_mem_allreduce")
        self._has_mscclpp_check = hasattr(comm, "should_mscclpp_allreduce")
        self._has_custom_ar_check = hasattr(comm, "should_custom_ar")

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
        return None

    def _reduce(self, tensor: torch.Tensor) -> Optional[torch.Tensor]:
        if self._outplace:
            return self.comm.outplace_all_reduce(tensor)
        return self.comm.all_reduce(tensor)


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


BACKEND_FOR_KIND: Dict[str, type[AllReduceBackend]] = {
    "custom": CustomARBackend,
    "quick": QuickARBackend,
    "quant": QuantARBackend,
    "fly": FlyDSLBackend,
    "pcie": PcieIpcBackend,
    "outplace": PlainARBackend,
    "plain": PlainARBackend,
    "lamport": LamportARBackend,
}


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
    adapter_cls = BACKEND_FOR_KIND.get(params["kind"])
    if adapter_cls is None:
        return None, f"unknown backend kind {params['kind']!r}"

    qualname = params["qualname"]
    backend: Optional[AllReduceBackend] = None
    why = ""
    with _temporary_env(adapter_cls.env(params)):
        try:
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
