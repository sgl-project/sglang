"""SiLU-and-mul from a separately built JIT library, for the live_update_cuda_graph_newso demo.

Every ``next_build()`` makes the next call build and load a new .so (same source, new module name);
``release()`` drops every reference to the loaded builds and unloads them (what a KernelAdapter.release does).
"""

from __future__ import annotations

import gc
import os

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.jit.utils.compile.loader import unload_jit
from sglang.srt.utils.custom_op import register_custom_op

CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "newso_silu.cuh")
MODULE = "live_update_demo_silu"
_TAG = os.environ.get("LIVE_UPDATE_DEMO_TAG", "d0")
_MODULES: dict = {}  # (build, dtype) -> tvm-ffi Module: the only reference besides load_jit's global one
_BUILD = [0]


def _build() -> str:
    return f"{_TAG}b{_BUILD[0]}"


def _module(dtype: torch.dtype):
    key = (_build(), dtype)
    if key not in _MODULES:
        args = make_cpp_args(dtype, is_arch_support_pdl())
        _MODULES[key] = load_jit(
            MODULE,
            key[0],
            *args,
            cuda_files=[CUH],
            cuda_wrappers=[
                ("run", f"sglang::live_update_demo::NewSilu<{args}>::run"),
                ("launches", f"sglang::live_update_demo::NewSilu<{args}>::launches"),
            ],
        )
    return _MODULES[key]


@register_custom_op(mutates_args=["out"])
def _newso_silu_and_mul_inplace(input: torch.Tensor, out: torch.Tensor) -> None:
    hidden = input.shape[-1] // 2
    _module(input.dtype).run(input.view(-1, hidden * 2), out.view(-1, hidden))


def silu_and_mul(input: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    if out is None:
        out = input.new_empty(*input.shape[:-1], input.shape[-1] // 2)
    _newso_silu_and_mul_inplace(input, out)
    return out


def launches() -> int:
    """Launches of the current build's kernel so far (a device-side counter)."""
    torch.cuda.synchronize()
    return int(_module(torch.bfloat16).launches())


def next_build() -> str:
    _BUILD[0] += 1
    return _build()


def prebuild(builds: int) -> None:
    """Build the first ``builds`` libraries ahead of time, as a live update's prepare stage builds aside,
    so the ranks only load them (and never compile one concurrently into the shared JIT cache)."""
    for i in range(builds):
        _BUILD[0] = i
        _module(torch.bfloat16)
    _BUILD[0] = 0
    release()


def mapped_sos() -> list:
    """Libraries of this module mapped in the calling process."""
    with open("/proc/self/maps") as f:
        return sorted(
            {l.split()[-1] for l in f if MODULE in l and l.rstrip().endswith(".so")}
        )


def memory() -> dict:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    with open("/proc/self/status") as f:
        rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS:"))
    return dict(gpu_used_gb=round((total - free) / 1e9, 3), rss_gb=round(rss / 1e6, 3))


def release() -> dict:
    released = [k[0] for k in _MODULES]
    while _MODULES:
        unload_jit(_MODULES.popitem()[1])
    gc.collect()
    return dict(released=released, mapped_after=mapped_sos())
