"""ctypes binding of the SDMA copy shim (``sdma_shim.cpp``), built with hipcc at first use.

The SDMA engines of an AMD GPU move device-to-device bytes without a kernel on
the compute units; the shim orders such copies against a HIP stream.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import uuid

from sglang.kernels.jit.utils.compile.cache import cache_root
from sglang.kernels.jit.utils.hipcc import hipcc_path

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sdma_shim.cpp")


def _build() -> str:
    with open(_SRC, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    out_dir = cache_root() / "sdma_shim"
    out_dir.mkdir(parents=True, exist_ok=True)
    library = out_dir / f"libsglang_sdma_{tag}.so"
    if not library.exists():
        # every rank may build at once: publish with an atomic rename
        staging = out_dir / f".{library.name}.{uuid.uuid4().hex}"
        subprocess.run(
            [
                hipcc_path(),
                "-O2",
                "-shared",
                "-fPIC",
                _SRC,
                "-lhsa-runtime64",
                "-o",
                str(staging),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        os.replace(staging, library)
    return str(library)


@functools.cache
def load_sdma_shim() -> ctypes.CDLL:
    """The shim, or OSError / subprocess.CalledProcessError / RuntimeError when
    it cannot be built, loaded or initialized."""
    lib = ctypes.CDLL(_build())
    u64, i64, vp = ctypes.c_uint64, ctypes.c_int64, ctypes.c_void_p
    u64_p = ctypes.POINTER(u64)
    lib.sd_agent.restype = u64
    lib.sd_agent.argtypes = [vp]
    lib.sd_preferred.restype = ctypes.c_uint32
    lib.sd_preferred.argtypes = [u64, u64]
    lib.sd_copy_engine_status.restype = ctypes.c_uint32
    lib.sd_copy_engine_status.argtypes = [u64, u64]
    lib.sd_signal.restype = u64
    lib.sd_signal_destroy.restype = ctypes.c_int
    lib.sd_signal_destroy.argtypes = [u64]
    lib.sd_signal_set.restype = None
    lib.sd_signal_set.argtypes = [u64, i64]
    lib.sd_signal_add.restype = None
    lib.sd_signal_add.argtypes = [u64, i64]
    lib.sd_signal_addr.restype = vp
    lib.sd_signal_addr.argtypes = [u64]
    lib.sd_wall_clock_khz.restype = ctypes.c_int
    lib.sd_wall_clock_khz.argtypes = [ctypes.c_int]
    lib.sd_wait_timeout.restype = ctypes.c_int
    lib.sd_wait_timeout.argtypes = [u64, u64]
    lib.sd_wait.restype = i64
    lib.sd_wait.argtypes = [u64]
    lib.sd_copy.argtypes = [
        vp,
        u64,
        vp,
        u64,
        ctypes.c_size_t,
        u64,
        ctypes.c_uint32,
        ctypes.c_int,
        u64_p,
    ]
    lib.sd_malloc.restype = vp
    lib.sd_malloc.argtypes = [ctypes.c_size_t]
    lib.sd_free.restype = ctypes.c_int
    lib.sd_free.argtypes = [vp]
    lib.sd_ipc_get.argtypes = [vp, vp]
    lib.sd_ipc_open.restype = vp
    lib.sd_ipc_open.argtypes = [vp]
    lib.sd_ipc_close.argtypes = [vp]
    lib.sd_alloc_base.restype = u64
    lib.sd_alloc_base.argtypes = [vp]
    lib.sd_stream_write.argtypes = [vp, vp, i64]
    lib.sd_stream_wait.argtypes = [
        vp,
        ctypes.c_int,
        u64_p,
        ctypes.POINTER(i64),
        ctypes.POINTER(ctypes.c_int32),
        u64,
        u64,
    ]
    if lib.sd_init() != 0:
        raise RuntimeError("hsa_init failed")
    return lib
