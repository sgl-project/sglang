"""JIT ops for the two-rank pinned-host all-reduce (``csrc/distributed/pinned_host_all_reduce.cuh``).

Port of vllm-project/vllm#69979 (LDD19): kernels unchanged, launch glue rewritten for tvm-ffi.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    wrappers = [
        ("buffer_size", "pinned_host_ar::buffer_size"),
        ("register_host", "pinned_host_ar::register_host"),
        ("unregister_host", "pinned_host_ar::unregister_host"),
        ("gather_buffer_size", "pinned_host_ar::gather_buffer_size"),
        ("all_gather", "pinned_host_ar::all_gather"),
    ]
    wrappers += [
        (f"sum_halves_{n}", f"pinned_host_ar::sum_halves<{t}>")
        for n, t in (("f32", "float"), ("bf16", "__nv_bfloat16"), ("f16", "half"))
    ]
    wrappers += [
        (f"all_reduce_{n}", f"pinned_host_ar::all_reduce<{t}>")
        for n, t in (("f32", "float"), ("bf16", "__nv_bfloat16"), ("f16", "half"))
    ]
    return load_jit(
        "pinned_host_all_reduce",
        cuda_files=["distributed/pinned_host_all_reduce.cuh"],
        cuda_wrappers=wrappers,
    )


_SUFFIX = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}


def buffer_size(ll_max: int, flag_max: int, max_size: int) -> int:
    return int(_module().buffer_size(ll_max, flag_max, max_size))


def register_host(host_addr: int, nbytes: int) -> int:
    return int(_module().register_host(host_addr, nbytes))


def unregister_host(host_addr: int) -> None:
    _module().unregister_host(host_addr)


def all_reduce(
    inp, out, state, host_addr, device_addr, rank, ll_max, flag_max, max_size
) -> None:
    getattr(_module(), "all_reduce_" + _SUFFIX[inp.dtype])(
        inp, out, state, host_addr, device_addr, rank, ll_max, flag_max, max_size
    )


def gather_buffer_size(max_size: int) -> int:
    return int(_module().gather_buffer_size(max_size))


def all_gather(inp, out, state, host_addr, device_addr, rank, max_size) -> None:
    _module().all_gather(
        inp,
        out,
        state,
        host_addr,
        device_addr,
        rank,
        max_size,
        inp.numel() * inp.element_size(),
    )


def sum_halves(gathered, out) -> None:
    getattr(_module(), "sum_halves_" + _SUFFIX[out.dtype])(gathered, out)
