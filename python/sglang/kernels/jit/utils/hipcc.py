"""hipcc build and HIP module-launch helpers for the hand-written gfx950 kernels."""

from __future__ import annotations

import ctypes
import logging
import os
import struct
import subprocess
import tempfile
from typing import Optional

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.common import cache_once
from sglang.kernels.jit.utils.compile.toolchain import rocm_home
from sglang.srt.distributed.device_communicators.cuda_wrapper import (
    find_loaded_library,
)

logger = logging.getLogger(__name__)

_hip = None


def hip_lib():
    global _hip
    if _hip is None:
        # Bind to the HIP runtime torch already mapped. ROCm 10 ships a second
        # libamdhip64 in _rocm_sdk_devel; an unversioned CDLL("libamdhip64.so")
        # picks that one, and every launch on a torch stream then fails with
        # hipErrorContextIsDestroyed (709).
        torch.cuda.current_device()
        _hip = ctypes.CDLL(find_loaded_library("libamdhip64") or "libamdhip64.so")
        _hip.hipModuleLoad.restype = ctypes.c_int
        _hip.hipModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        _hip.hipModuleGetFunction.restype = ctypes.c_int
        _hip.hipModuleGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        _hip.hipModuleLaunchKernel.restype = ctypes.c_int
        _hip.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        )
        _hip.hipGetErrorString.restype = ctypes.c_char_p
    return _hip


def check_hip(rc, what):
    if rc != 0:
        raise RuntimeError(
            f"HIP {what} failed: {rc} ({hip_lib().hipGetErrorString(rc).decode()})"
        )


class HipKernel:
    def __init__(self, mod, name):
        self.fn = ctypes.c_void_p()
        check_hip(
            hip_lib().hipModuleGetFunction(ctypes.byref(self.fn), mod, name.encode()),
            f"hipModuleGetFunction {name}",
        )

    def launch(self, grid, args, stream, block=256, shared=0):
        size = ctypes.c_size_t(ctypes.sizeof(args))
        extra = (ctypes.c_void_p * 5)(
            1,
            ctypes.cast(ctypes.byref(args), ctypes.c_void_p).value,
            2,
            ctypes.cast(ctypes.byref(size), ctypes.c_void_p).value,
            3,
        )
        check_hip(
            hip_lib().hipModuleLaunchKernel(
                self.fn,
                grid,
                1,
                1,
                block,
                1,
                1,
                shared,
                ctypes.c_void_p(stream),
                None,
                ctypes.cast(extra, ctypes.c_void_p),
            ),
            "hipModuleLaunchKernel",
        )


def kernel_args(*values) -> ctypes.Array:
    """The packed by-value struct of a kernel: a tensor as its address, an int as int32, a float as fp32."""
    data = b""
    for value in values:
        if isinstance(value, torch.Tensor):
            data += struct.pack("<Q", value.data_ptr())
        else:
            data += struct.pack("<f" if isinstance(value, float) else "<i", value)
    return ctypes.create_string_buffer(data, len(data))


def persistent_workers() -> int:
    """Workgroups to launch when each one keeps a compute unit until the work is done. One unit per XCD stays free
    for the short shaders of other streams, such as the flags of copy-engine collectives."""
    compute_units = current_arch().num_sms
    return compute_units - compute_units // 32


def hipcc_path():
    return os.path.join(rocm_home(), "bin", "hipcc")


def build_gfx950_module(src: str, prefix: str) -> ctypes.c_void_p:
    """Compile ``src`` for gfx950 with hipcc into a fresh temp dir and load it."""
    return build_hip_module(src, prefix, "gfx950")


def build_hip_module(src: str, prefix: str, arch: str) -> ctypes.c_void_p:
    """Compile ``src`` for ``arch`` (e.g. gfx942) with hipcc into a fresh temp dir and load it.

    Raises OSError / subprocess.CalledProcessError (with text stderr) when hipcc
    fails, and RuntimeError when the code object does not load.
    """
    return _load_code_object(_compile(src, prefix, arch))


def _compile(src: str, prefix: str, arch: str) -> str:
    co = os.path.join(tempfile.mkdtemp(prefix=prefix), "k.co")
    cmd = [hipcc_path(), "--genco", f"--offload-arch={arch}", "-O3", "-o", co, src]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return co


def _load_code_object(co: str) -> ctypes.c_void_p:
    mod = ctypes.c_void_p()
    check_hip(hip_lib().hipModuleLoad(ctypes.byref(mod), co.encode()), "hipModuleLoad")
    return mod


def _kernel_metadata(co: str) -> list[dict]:
    """What the code object says of each of its kernels, such as the registers that the compiler spilled."""
    with open(co, "rb") as f:
        data = f.read()
    # an ELF note: the sizes of its name and its contents, its type, the name, and as contents a msgpack map
    start = data.index(b"AMDGPU\0\0") + 8
    size = int.from_bytes(data[start - 16 : start - 12], "little")
    return msgspec.msgpack.decode(data[start : start + size])["amdhsa.kernels"]


@cache_once
def load_gfx950_kernels(
    src: str, *names: str, asm_reads_sgprs: bool = False
) -> Optional[tuple[HipKernel, ...]]:
    """The kernels ``names`` of ``src``, built at the first call. None, with one warning, if they cannot be built or
    this compiler spills registers to memory, which makes kernels that need nearly all of them several times slower.
    ``asm_reads_sgprs``: memory instructions in inline assembly read SGPRs. SGPRs spilled to VGPRs are refused then as
    well, because the compiler puts no wait states between their reload and such an instruction."""
    file = os.path.basename(src)
    refused = [".private_segment_fixed_size", ".vgpr_spill_count"]
    if asm_reads_sgprs:
        refused.append(".sgpr_spill_count")
    try:
        co = _compile(src, f"sglang_{file}_", "gfx950")
        metadata = _kernel_metadata(co)
        spilled = {key: max(kernel[key] for kernel in metadata) for key in refused}
        if any(spilled.values()):
            raise RuntimeError(f"this compiler spills registers: {spilled}")
        mod = _load_code_object(co)
        kernels = tuple(HipKernel(mod, name) for name in names)
    except subprocess.CalledProcessError as e:
        # the first error: the source lines and the whole command come behind it
        errors = [line for line in e.stderr.splitlines() if "error:" in line]
        reason = errors[0] if errors else e.stderr[-400:]
    except (OSError, RuntimeError, ValueError) as e:
        reason = e
    else:
        logger.info("%s: gfx950 kernels active", file)
        return kernels
    logger.warning("%s: gfx950 kernels not used: %s", file, reason)
    return None


def hip_version():
    if torch.version.hip:
        return tuple(int(x) for x in torch.version.hip.split("-")[0].split(".")[:3])
    return (0, 0, 0)
