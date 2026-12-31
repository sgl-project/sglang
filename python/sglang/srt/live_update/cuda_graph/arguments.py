"""Own kernel argument bytes across graph edits and validate the ABI before launch."""

import ctypes
import math
from typing import Optional

from sglang.srt.live_update.cuda_graph import driver


class OwnedArgs:
    """A kernelParams array that owns copies of a node's argument bytes."""

    __slots__ = ("_bufs", "_ptrs")

    def __init__(self, k: driver.KernelNode):
        layout = driver.param_layout(k.func)
        kp = int(k.params.kernelParams)
        if not kp or not layout:
            raise ValueError(f"{k.name}: only kernelParams-form nodes are supported")
        ptrs = (ctypes.c_void_p * len(layout)).from_address(kp)
        bufs = tuple(
            ctypes.string_at(ptrs[i], size) for i, (_, size) in enumerate(layout)
        )
        # The driver reads the ABI size, not a C string. Hold the immutable
        # byte copies directly; never index c_char_p (it would stop at NUL).
        self._bufs = bufs
        self._ptrs = (ctypes.c_char_p * len(bufs))(*bufs)

    @property
    def address(self) -> int:
        return ctypes.addressof(self._ptrs)

    @property
    def buffers(self) -> tuple[bytes, ...]:
        """Immutable host-side copies for callers with an operator-specific ABI."""
        return self._bufs


def swap_incompatibilities(
    old_func: int,
    new_func: int,
    *,
    name: str = "",
    smem: int = 0,
    block: Optional[tuple[int, int, int]] = None,
) -> list[str]:
    """Why a node captured for ``old_func`` cannot be repointed at ``new_func``; empty when ABI and hardware
    limits match. Checked before any repointed launch (canary and apply)."""
    label = name or driver.func_name(new_func)
    reasons = []
    if driver.param_layout(old_func) != driver.param_layout(new_func):
        reasons.append(
            f"{label}: argument layout {driver.param_layout(old_func)} -> {driver.param_layout(new_func)}"
        )
    dims = ("WIDTH", "HEIGHT", "DEPTH")
    if [driver.func_attr(old_func, f"REQUIRED_CLUSTER_{d}") for d in dims] != [
        driver.func_attr(new_func, f"REQUIRED_CLUSTER_{d}") for d in dims
    ]:
        reasons.append(f"{label}: compile-time cluster shape differs")
    if smem > driver.func_attr(new_func, "MAX_DYNAMIC_SHARED_SIZE_BYTES"):
        reasons.append(f"{label}: nodes need {smem} B of dynamic shared memory")
    if block is not None and math.prod(block) > driver.func_attr(
        new_func, "MAX_THREADS_PER_BLOCK"
    ):
        reasons.append(f"{label}: block {block} exceeds its thread limit")
    return reasons


def node_params(
    k: driver.KernelNode,
    args: OwnedArgs,
    *,
    func: Optional[int] = None,
):
    """CUDA_KERNEL_NODE_PARAMS for ``k`` with its arguments from ``args``, or another function."""
    src = k.params
    p = driver.cu.CUDA_KERNEL_NODE_PARAMS()
    p.func = driver.cu.CUfunction(func if func is not None else int(src.func))
    resolved = k.launch
    p.gridDimX, p.gridDimY, p.gridDimZ = resolved.grid
    p.blockDimX, p.blockDimY, p.blockDimZ = resolved.block
    p.sharedMemBytes = resolved.smem
    p.kernelParams = args.address
    p.extra = 0
    return p
