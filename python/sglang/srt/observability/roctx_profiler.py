"""ROCm rocprofiler-sdk ROCTx region control (`roctxProfilerResume` / `roctxProfilerPause`).

Allows `/start_profile` and `/stop_profile` (and `sglang.benchmark.model_batch`) to bracket
collection windows for `rocprofv3 --selected-regions` on AMD ROCm GPUs, mirroring
`cudaProfilerStart()` / `cudaProfilerStop()` for NVIDIA Nsight Systems.
"""

from __future__ import annotations

import ctypes
import functools
import logging
from typing import Iterable, Optional

import torch

from sglang.srt.utils.device import is_hip

logger = logging.getLogger(__name__)

_ROCTX_SONAMES = (
    "librocprofiler-sdk-roctx.so",
    "librocprofiler-sdk-roctx.so.1",
    "libroctx64.so",
    "libroctx64.so.4",
)
_ROCTX_FALLBACK_PATHS = (
    "/opt/rocm/lib/librocprofiler-sdk-roctx.so",
    "/opt/rocm/lib/librocprofiler-sdk-roctx.so.1",
    "/opt/rocm/lib/libroctx64.so",
    "/opt/rocm/lib/libroctx64.so.4",
)


def uses_roctx_profiler(activities: Optional[Iterable[str]]) -> bool:
    """Return True if ``activities`` requires ROCTx profiler control on this platform."""
    if not activities:
        return False
    activity_set = set(activities)
    return "ROCPROF" in activity_set or ("CUDA_PROFILER" in activity_set and is_hip())


def _roctx_library_candidates() -> list[str]:
    candidates: list[str] = []
    # PyTorch ROCm wheels bundle ROCm under `rocm_sdk` (`_rocm_sdk_core` / `_rocm_sdk_devel`),
    # which may not be on LD_LIBRARY_PATH. Query `rocm_sdk` first so we load the matching build.
    try:
        import rocm_sdk
    except ImportError:
        rocm_sdk = None
    if rocm_sdk is not None:
        for lib_name in ("rocprofiler-sdk-roctx", "roctx64"):
            try:
                for path in rocm_sdk.find_libraries(lib_name):
                    candidates.append(str(path))
            except (FileNotFoundError, KeyError, OSError, RuntimeError) as exc:
                logger.debug("rocm_sdk.find_libraries(%s) failed: %s", lib_name, exc)
    candidates.extend(_ROCTX_SONAMES)
    candidates.extend(_ROCTX_FALLBACK_PATHS)
    return candidates


@functools.lru_cache(maxsize=1)
def _load_roctx_lib() -> ctypes.CDLL:
    for candidate in _roctx_library_candidates():
        try:
            lib = ctypes.CDLL(candidate)
        except OSError:
            continue
        if hasattr(lib, "roctxProfilerResume") and hasattr(lib, "roctxProfilerPause"):
            lib.roctxProfilerResume.argtypes = [ctypes.c_uint64]
            lib.roctxProfilerResume.restype = ctypes.c_int
            lib.roctxProfilerPause.argtypes = [ctypes.c_uint64]
            lib.roctxProfilerPause.restype = ctypes.c_int
            logger.info("Loaded ROCTx profiler control library: %s", candidate)
            return lib
    raise RuntimeError(
        "Could not load a rocprofiler-sdk ROCTx library exposing "
        "roctxProfilerResume/roctxProfilerPause. Ensure rocprofiler-sdk "
        "(librocprofiler-sdk-roctx.so) is installed and on LD_LIBRARY_PATH."
    )


def gather_group_error(local_error: Optional[str], cpu_group) -> Optional[str]:
    """Return the first non-None error across ``cpu_group`` when distributed is active."""
    if cpu_group is not None and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size(cpu_group)
        if world_size > 1:
            errors: list[Optional[str]] = [None] * world_size
            torch.distributed.all_gather_object(errors, local_error, group=cpu_group)
            return next((err for err in errors if err), None)
    return local_error


def validate_native_profiler_activities(
    activities: Optional[Iterable[str]],
    cpu_group=None,
) -> Optional[str]:
    """Check ROCTx availability across ``cpu_group``; return error string or None."""
    if not uses_roctx_profiler(activities):
        return None
    local_error: Optional[str] = None
    try:
        _load_roctx_lib()
    except RuntimeError as exc:
        local_error = str(exc)
    return gather_group_error(local_error, cpu_group)


def roctx_profiler_resume(tid: int = 0) -> None:
    """Resume rocprofv3 collection (`--selected-regions`). ``tid=0`` targets all threads."""
    lib = _load_roctx_lib()
    rc = int(lib.roctxProfilerResume(tid))
    if rc != 0:
        raise RuntimeError(f"roctxProfilerResume({tid}) failed with status {rc}")


def roctx_profiler_pause(tid: int = 0) -> None:
    """Pause rocprofv3 collection (`--selected-regions`). ``tid=0`` targets all threads."""
    lib = _load_roctx_lib()
    rc = int(lib.roctxProfilerPause(tid))
    if rc != 0:
        raise RuntimeError(f"roctxProfilerPause({tid}) failed with status {rc}")


def start_native_profiler(*, first_rank_in_node: bool = True) -> None:
    """Start external native hardware profiler (NVIDIA cudart or AMD rocprofiler-sdk ROCTx)."""
    if is_hip():
        # Each worker rank is its own OS process and roctxProfilerResume(0) is process-scoped,
        # so every rank calls it (rank filtering is controlled externally by rocprofv3).
        logger.info("Call roctxProfilerResume(0)")
        roctx_profiler_resume(0)
    elif first_rank_in_node:
        logger.info("Call cudaProfilerStart")
        torch.cuda.cudart().cudaProfilerStart()


def stop_native_profiler(*, first_rank_in_node: bool = True) -> None:
    """Stop external native hardware profiler (NVIDIA cudart or AMD rocprofiler-sdk ROCTx)."""
    if is_hip():
        logger.info("Call roctxProfilerPause(0)")
        roctx_profiler_pause(0)
    elif first_rank_in_node:
        logger.info("Call cudaProfilerStop")
        torch.cuda.cudart().cudaProfilerStop()
