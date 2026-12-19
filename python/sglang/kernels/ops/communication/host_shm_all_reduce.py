# SPDX-License-Identifier: Apache-2.0
"""JIT-compiled host-mapped shared-memory small-message all-reduce (ROCm & CUDA)."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_ENTRY_POINTS = (
    "init",
    "unlink",
    "destroy",
    "all_reduce",
    "max_size",
)


@cache_once
def _module():
    return load_jit(
        "host_shm_all_reduce",
        cuda_files=["distributed/host_shm_all_reduce.cuh"],
        cuda_wrappers=[
            (name, f"sglang::host_shm_all_reduce::HostShmAllReduce::{name}")
            for name in _ENTRY_POINTS
        ],
    )


def host_shm_ar_init(shm_name: str, rank: int, world_size: int, create: bool) -> int:
    return int(_module().init(shm_name, int(rank), int(world_size), bool(create)))


def host_shm_ar_unlink(shm_name: str) -> None:
    _module().unlink(shm_name)


def host_shm_ar_destroy(handle: int) -> None:
    _module().destroy(int(handle))


def host_shm_ar_all_reduce(handle: int, inp: torch.Tensor, out: torch.Tensor) -> None:
    _module().all_reduce(int(handle), inp.reshape(-1), out.reshape(-1))


def host_shm_ar_max_size() -> int:
    return int(_module().max_size())
