"""Shared helpers: caching decorator, CI test gating, and runtime detection."""

from __future__ import annotations

import contextlib
import functools
import logging
import re
import subprocess
import threading
from typing import Any, Callable, Dict, List, Sequence, TypeVar

import torch

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")

logger = logging.getLogger(__name__)


def should_run_full_tests() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_JIT_KERNEL_RUN_FULL_TESTS.get()


def get_ci_test_range(full_range: List[Any], ci_range: List[Any]) -> List[Any]:
    from sglang.srt.environ import envs

    if should_run_full_tests():
        return full_range
    return ci_range if envs.SGLANG_IS_IN_CI.get() else full_range


_NO_GUARD = contextlib.nullcontext()


def device_guard(t: torch.Tensor) -> contextlib.AbstractContextManager:
    """``torch.cuda.device(t.device)``, skipped when ``t`` is already on the current device."""
    if t.get_device() == torch.cuda.current_device():
        return _NO_GUARD
    return torch.cuda.device(t.device)


def cache_once(fn: F) -> F:
    """
    NOTE: `functools.lru_cache` is not compatible with `torch.compile`
    So we manually implement a simple cache_once decorator to replace it.
    """
    result_map = {}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        if key not in result_map:
            result_map[key] = fn(*args, **kwargs)
        return result_map[key]

    return wrapper  # type: ignore


# The detected target, or the error detection raised. parallel_compile can reach
# detection from several worker threads.
_ROCM_GCN_ARCH: dict[int | None, str | RuntimeError] | None = None
_ROCM_GCN_ARCH_LOCK = threading.Lock()


# About 10x the slowest measured call: 0.26 s alone and 1.8 s with 32 concurrent
# calls on 8x MI350X. It runs only after the PyTorch query fails, and at most
# once per process.
_ROCMINFO_TIMEOUT_S = 20


def rocm_gcn_arch_name(device: int | None = None) -> str:
    """The local GPU's full target ID, e.g. ``gfx942:sramecc+:xnack-``.

    Detection runs once per device, and both the target and a failure are
    cached. Every flag therefore comes from the same answer, and a hung
    ``rocminfo`` delays only the first build; later builds raise at once.
    """
    global _ROCM_GCN_ARCH
    if device is None:
        try:
            device = torch.cuda.current_device()
        except Exception:
            # rocminfo can recover a homogeneous target without a HIP context.
            pass
    if _ROCM_GCN_ARCH is not None and device in _ROCM_GCN_ARCH:
        result = _ROCM_GCN_ARCH[device]
        if isinstance(result, RuntimeError):
            raise result
        return result
    with _ROCM_GCN_ARCH_LOCK:
        if _ROCM_GCN_ARCH is None:
            _ROCM_GCN_ARCH = {}
        if device not in _ROCM_GCN_ARCH:
            try:
                _ROCM_GCN_ARCH[device] = _detect_rocm_gcn_arch_name(device)
            except RuntimeError as error:
                _ROCM_GCN_ARCH[device] = error
        result = _ROCM_GCN_ARCH[device]
    if isinstance(result, RuntimeError):
        raise result
    return result


def _triton_hip_arch(device: int) -> str:
    import triton

    return str(triton.runtime.driver.active.utils.get_device_properties(device)["arch"])


def _detect_rocm_gcn_arch_name(device: int | None) -> str:
    try:
        if device is None:
            device = torch.cuda.current_device()
        name = str(torch.cuda.get_device_properties(device).gcnArchName)
        # An empty or non-gfx name would become --offload-arch= with no target.
        if not re.match(r"gfx[0-9a-zA-Z]+", name):
            raise ValueError(f"gcnArchName is {name!r}")
        return name
    except Exception as error:
        device_error = error
    if device is not None:
        try:
            name = _triton_hip_arch(device)
            if not re.fullmatch(r"gfx[0-9a-f]+(?::(?:sramecc|xnack)[+-])*", name):
                raise ValueError(f"Triton HIP target is {name!r}")
            return name
        except Exception as error:
            device_error = RuntimeError(f"{device_error}; Triton: {error}")
    try:
        output = subprocess.check_output(
            ["rocminfo"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=_ROCMINFO_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as rocminfo_error:
        raise RuntimeError(
            "Cannot detect the ROCm architecture with PyTorch "
            f"({device_error}) or rocminfo ({rocminfo_error})"
        ) from rocminfo_error

    # rocminfo honors ROCR_VISIBLE_DEVICES but not HIP_VISIBLE_DEVICES or the
    # current device, so it cannot say which GPU is ours: every one must agree.
    targets = sorted(set(_rocminfo_gpu_targets(output)))
    if len(targets) != 1:
        found = ", ".join(targets) or "no GPU agent"
        raise RuntimeError(
            f"Cannot detect the ROCm architecture: PyTorch failed ({device_error}) "
            f"and rocminfo reports {found}. Restrict ROCR_VISIBLE_DEVICES to "
            "GPUs of one target, or fix the PyTorch device query."
        ) from device_error
    logger.warning(
        "PyTorch ROCm device query failed (%s); using %s from rocminfo.",
        device_error,
        targets[0],
    )
    return targets[0]


def rocm_uses_fp8_fnuz(device: int | None = None) -> bool:
    """The FP8 storage format shared by HIP JIT writers and runtime readers."""
    return rocm_gcn_arch_name(device).split(":", 1)[0] in ("gfx940", "gfx941", "gfx942")


def _rocminfo_gpu_targets(output: str) -> List[str]:
    """Each GPU agent's target ID, spelled the way PyTorch's ``gcnArchName`` is.

    An agent lists its own ISA (``amdgcn-amd-amdhsa--gfx950:sramecc+:xnack-``)
    and may add generic ones (``gfx9-4-generic``); only the one named after the
    agent carries its target.
    """
    targets: List[str] = []
    agent = None
    for line in output.splitlines():
        if match := re.fullmatch(r"\s*Name:\s+(gfx[0-9a-zA-Z]+)\s*", line):
            agent = match.group(1)
            targets.append(agent)
        elif agent is not None and (
            match := re.fullmatch(r"\s*Name:\s+amdgcn-amd-amdhsa--(\S+)\s*", line)
        ):
            if match.group(1).split(":")[0] == agent:
                targets[-1] = match.group(1)
                agent = None
    return targets


@functools.lru_cache(maxsize=None)
def empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached 0-element tensor for optional-tensor FFI slots (the numel-0
    "not present" convention). Allocating a fresh empty per call costs
    ~1.2us CPU on eager paths; the sentinel is never read, so one cached
    instance per (device, dtype) is safe to share."""
    return torch.empty(0, dtype=dtype, device=device)


def is_hip_runtime() -> bool:
    from sglang.kernels.spec import PlatformInfo

    return PlatformInfo.detect().is_hip


def is_musa_runtime() -> bool:
    from sglang.kernels.spec import PlatformInfo

    return PlatformInfo.detect().is_musa


@cache_once
def is_sail_runtime() -> bool:
    # T-HEAD SAIL device names carry the "ZW" tag; keep the check aligned with
    # sglang.srt.utils.is_sail so all layers agree on what "running on SAIL" means.
    return (
        torch.version.hip is None
        and torch.cuda.is_available()
        and "ZW" in torch.cuda.get_device_name()
    )


_REGISTERED_CLASSES: Dict[type, type] = {}


def lazy_register_class(name: str, init_fn: Callable[[], None]) -> Callable[[T], T]:
    """A decorator to lazily register a tvm-ffi object class on first use.

    `init_fn` runs once (typically JIT-compiling and registering the C++
    reflection) right before the class is registered under the FFI type key
    `name`; afterwards instantiation proceeds normally.
    """

    def decorator(cls: T) -> T:
        def __new__(cls, *args, **kwargs):
            import tvm_ffi

            if cls not in _REGISTERED_CLASSES:
                init_fn()  # lazy initialization before registration once
                _REGISTERED_CLASSES[cls] = tvm_ffi.register_object(name)(cls)
            cls = _REGISTERED_CLASSES[cls]
            return original_new(cls, *args, **kwargs)

        original_new = cls.__new__
        cls.__new__ = __new__
        return cls

    return decorator


def aligned_new_empty(
    shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
    *,
    alignment_bytes: int,
) -> torch.Tensor:
    """An uninitialized tensor whose row stride is a multiple of `alignment` bytes.

    The last dimension is padded up and then sliced back off, so the result has
    the requested shape and a non-contiguous stride whenever padding was needed.
    Callers are kernels that state an alignment contract on a row address, such
    as a TMA descriptor or a vectorized load.
    """
    assert alignment_bytes <= 512, "Exceed torch cached allocator min alignment"
    assert len(shape) >= 1 and alignment_bytes % dtype.itemsize == 0
    step = alignment_bytes // dtype.itemsize
    last_dim = shape[-1]
    padded_last_dim = (last_dim + step - 1) // step * step
    aligned_shape = (*shape[:-1], padded_last_dim)
    return torch.empty(aligned_shape, dtype=dtype, device=device)[..., :last_dim]
