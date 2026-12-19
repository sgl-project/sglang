# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""torch.distributed process-group and object broadcast helpers."""

from __future__ import annotations

import functools
import os
import pickle
from importlib.metadata import entry_points
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.utils.common import torch_release
from sglang.srt.utils.device import is_musa

__all__ = [
    "monkey_patch_p2p_access_check",
    "broadcast_pyobj",
    "point_to_point_pyobj",
    "init_custom_process_group",
]


def monkey_patch_p2p_access_check():
    """
    Monkey patch the slow p2p access check.
    NOTE: We assume the p2p access is always allowed, which can be wrong for some setups.
    """

    import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as tgt

    setattr(tgt, "gpu_p2p_access_check", lambda *arg, **kwargs: True)

    # Suppress the warnings from this delete function when using sglang.benchmark.model_batch
    from sglang.srt.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    setattr(CustomAllreduce, "__del__", lambda *args, **kwargs: None)


# Size codes that stand alone for an empty list or dict: no payload follows and
# the receiver builds the object. No pickled payload is 0 bytes long, so a code
# is never a real size. Every other object is pickled and arrives as sent.
_EMPTY_BY_SIZE = {0: list, -1: dict}


def _empty_size_code(data: Any) -> Optional[int]:
    if len(data) == 0:
        for size, kind in _EMPTY_BY_SIZE.items():
            if type(data) is kind:
                return size
    return None


def broadcast_pyobj(
    data: Any,
    rank: int,
    dist_group: Optional[torch.distributed.ProcessGroup] = None,
    src: int = 0,
    force_cpu_device: bool = True,
):
    """Broadcast inputs from src rank to all other ranks with torch.dist backend.
    The `rank` here refer to the source rank on global process group (regardless
    of dist_group argument).
    """
    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not force_cpu_device
        else "musa"
        if is_musa() and not force_cpu_device
        else "cpu"
    )

    if rank == src:
        size_code = _empty_size_code(data)
        if size_code is not None:
            tensor_size = torch.tensor([size_code], dtype=torch.long, device=device)
            dist.broadcast(tensor_size, src=src, group=dist_group)
        else:
            serialized_data = pickle.dumps(data)
            size = len(serialized_data)

            tensor_data = torch.ByteTensor(
                np.frombuffer(serialized_data, dtype=np.uint8)
            ).to(device)
            tensor_size = torch.tensor([size], dtype=torch.long, device=device)

            dist.broadcast(tensor_size, src=src, group=dist_group)
            dist.broadcast(tensor_data, src=src, group=dist_group)
        return data
    else:
        tensor_size = torch.tensor([0], dtype=torch.long, device=device)
        dist.broadcast(tensor_size, src=src, group=dist_group)
        size = tensor_size.item()

        if size in _EMPTY_BY_SIZE:
            return _EMPTY_BY_SIZE[size]()

        tensor_data = torch.empty(size, dtype=torch.uint8, device=device)
        dist.broadcast(tensor_data, src=src, group=dist_group)

        serialized_data = bytes(tensor_data.cpu().numpy())
        data = pickle.loads(serialized_data)
        return data


def point_to_point_pyobj(
    data: Any,
    rank: int,
    group: Optional[torch.distributed.ProcessGroup] = None,
    src: int = 0,
    dst: int = 1,
    async_send: bool = False,
    tag: int = 0,
):
    """Send data from src to dst in group."""
    from sglang.srt.distributed.parallel_state import P2PWork, isend_outside_profiler

    if async_send:
        send_func = isend_outside_profiler
    else:
        send_func = dist.send
    if rank == src:
        p2p_works = []
        size_code = _empty_size_code(data)
        if size_code is not None:
            tensor_size = torch.tensor(
                [size_code],
                dtype=torch.long,
            )
            work = send_func(tensor_size, dst, group=group, tag=tag)
            if async_send:
                p2p_works.append(P2PWork(work, tensor_size))
        else:
            serialized_data = pickle.dumps(data)
            size = len(serialized_data)
            tensor_data = torch.ByteTensor(
                np.frombuffer(serialized_data, dtype=np.uint8)
            )
            tensor_size = torch.tensor([size], dtype=torch.long)

            work = send_func(tensor_size, dst, group=group, tag=tag)
            if async_send:
                p2p_works.append(P2PWork(work, tensor_size))
            work = send_func(tensor_data, dst, group=group, tag=tag)
            if async_send:
                p2p_works.append(P2PWork(work, tensor_data))
        return p2p_works

    elif rank == dst:
        tensor_size = torch.tensor(
            [0],
            dtype=torch.long,
        )
        work = dist.irecv(tensor_size, src=src, group=group, tag=tag)
        work.wait()
        size = tensor_size.item()

        if size in _EMPTY_BY_SIZE:
            return _EMPTY_BY_SIZE[size]()

        tensor_data = torch.empty(
            size,
            dtype=torch.uint8,
        )
        work = dist.irecv(tensor_data, src=src, group=group, tag=tag)
        work.wait()

        serialized_data = bytes(tensor_data.cpu().numpy())
        data = pickle.loads(serialized_data)
        return data

    # Other ranks in pp_group do nothing
    return []


def _engine_nccl_backend(backend: Any) -> Any:
    """The NCCL implementation sglang workers run, for a group that joins them.

    sglang workers default to legacy NCCL (``TORCH_DIST_USE_NCCL2=0``, set before
    they import torch). A trainer process has usually imported torch without it,
    so under Torch 2.15 its ``"nccl"`` resolves to nccl2, and an nccl2 rank and a
    legacy rank never finish initializing a group together: the weight-update
    group hangs. Name the legacy implementation explicitly unless nccl2 was opted
    into, so both sides match whatever each process imported.
    """
    if (
        isinstance(backend, str)
        and backend.lower() == "nccl"
        and os.environ.get("TORCH_DIST_USE_NCCL2", "0") == "0"
        and _has_legacy_nccl_backend()
    ):
        return "nccl-legacy"
    return backend


@functools.lru_cache(maxsize=None)
def _has_legacy_nccl_backend() -> bool:
    # Torch 2.15+ registers "nccl-legacy" through an entry point on first use.
    return any(
        ep.name == "nccl-legacy"
        for ep in entry_points(group="torch.distributed.backends")
    )


# Copy from pytorch and OpenRLHF to allow creating multiple main groups.
# https://github.com/pytorch/pytorch/blob/main/torch/distributed/distributed_c10d.py
# https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/utils/distributed_util.py
def init_custom_process_group(
    backend=None,
    init_method=None,
    timeout=None,
    world_size=-1,
    rank=-1,
    store=None,
    group_name=None,
    pg_options=None,
    device_id=None,
):
    from torch.distributed.distributed_c10d import (
        Backend,
        PrefixStore,
        _new_process_group_helper,
        _world,
        default_pg_timeout,
        rendezvous,
    )

    assert (store is None) or (init_method is None), (
        "Cannot specify both init_method and store."
    )

    if store is not None:
        assert world_size > 0, "world_size must be positive if using store"
        assert rank >= 0, "rank must be non-negative if using store"
    elif init_method is None:
        init_method = "env://"

    if backend:
        backend = Backend(_engine_nccl_backend(backend))
    else:
        backend = Backend("undefined")

    if timeout is None:
        timeout = default_pg_timeout

    # backward compatible API
    if store is None:
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)

        # Use a PrefixStore to avoid accidental overrides of keys used by
        # different systems (e.g. RPC) in case the store is multi-tenant.
        store = PrefixStore(group_name, store)

    # NOTE: The pg_options parameter was renamed into backend_options in PyTorch 2.6.0
    # https://github.com/pytorch/pytorch/commit/a0c7029a75628cd5fa8df83c0de0ea98ee7fd844
    # We need to determine the appropriate parameter name based on PyTorch version
    pg_options_param_name = (
        "backend_options" if torch_release >= (2, 6) else "pg_options"
    )
    # Torch splits a new group from the default group when that group is bound to
    # a device, and a split cannot reach the ranks of another launch. Hide the
    # binding while creating the group, but keep its device, which NCCL2 would
    # otherwise guess from the group rank.
    default_pg = _world.default_pg
    saved_bound_device_id = (
        default_pg.bound_device_id if default_pg is not None else None
    )
    if saved_bound_device_id is not None:
        default_pg.bound_device_id = None
        if device_id is None:
            device_id = saved_bound_device_id
    try:
        pg, _ = _new_process_group_helper(
            world_size,
            rank,
            [],
            backend,
            store,
            group_name=group_name,
            **{pg_options_param_name: pg_options},
            timeout=timeout,
            device_id=device_id,
        )
    finally:
        if saved_bound_device_id is not None:
            default_pg.bound_device_id = saved_bound_device_id
    assert pg is not dist.GroupMember.NON_GROUP_MEMBER, (
        f"rank={rank} is not a member of the custom process group {group_name!r}"
    )

    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}

    return pg
