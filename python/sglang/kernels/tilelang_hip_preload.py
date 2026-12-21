"""Import before `tilelang` on ROCm.

TVM loads libtvm_runtime with RTLD_GLOBAL, which puts TileLang's libstub_hip
into the global symbol scope. The stub exports `hipGetDevicePropertiesR0600`
but forwards it to the unversioned (R0000-layout) `hipGetDeviceProperties`, so
every extension dlopen'ed afterwards (the AITER JIT modules) that binds to the
stub reads a misaligned hipDeviceProp_t: warpSize becomes clockRate and
gcnArchName is empty. Their launches then fail with "invalid configuration
argument" or "no workspace dispatch table ... gcnArchName=''". Promoting the
HIP runtime torch already loaded to RTLD_GLOBAL first keeps it ahead of the
stub in symbol resolution.
"""

import ctypes
import logging

import torch

logger = logging.getLogger(__name__)


def _loaded_hip_runtime():
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.rsplit(None, 1)[-1]
                if "/libamdhip64.so" in path:
                    return path
    except OSError:
        pass
    return None


if torch.version.hip is not None:
    _hip_runtime = _loaded_hip_runtime()
    if _hip_runtime is not None:
        ctypes.CDLL(_hip_runtime, mode=ctypes.RTLD_GLOBAL)
    else:
        logger.warning(
            "libamdhip64.so is not mapped in this process; AITER kernels loaded "
            "after TileLang may read a misaligned hipDeviceProp_t."
        )
