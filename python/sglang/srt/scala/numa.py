# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Place SCALA's pinned canonical rows on the NUMA node of the rank's GPU.

``cudaHostAlloc`` populates and locks its pages when the allocation is made, on
the node the calling thread's memory policy selects at that moment; pinned pages
cannot be migrated afterwards. Binding the memory policy, and only the memory
policy, around the allocation puts every rank's mirror next to its GPU even when
the job's cgroup has no CPU cores on that socket, which is exactly where the
combined cpu+mem ``numactl`` bind gives up and leaves the mirror remote.
"""

from __future__ import annotations

import ctypes
import logging
from contextlib import contextmanager
from typing import Iterator, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.numa_utils import _query_numa_node_for_gpu, get_libnuma

logger = logging.getLogger(__name__)

_MPOL_BIND = 2


def gpu_numa_node(device_index: int) -> Optional[int]:
    """NUMA node of a CUDA device, or None when it cannot be determined."""
    nodes = _query_numa_node_for_gpu(device_index)
    return nodes[0] if nodes else None


def _nodemask(lib, node: int):
    words = (int(lib.numa_max_node()) + 1 + 63) // 64
    mask = (ctypes.c_ulong * words)()
    mask[node // 64] |= 1 << (node % 64)
    return mask, ctypes.c_ulong(words * 64)


@contextmanager
def membind_to_gpu_node(device_index: Optional[int] = None) -> Iterator[Optional[int]]:
    """Bind this thread's memory policy to the GPU's NUMA node for the block.

    Yields the node or None if unbound. Only bind after saving the caller's
    policy, then restore it on exit even if allocation fails.
    """
    if not envs.SGLANG_AUTO_NUMA_BIND.get() or not torch.cuda.is_available():
        yield None
        return
    lib = get_libnuma()
    if lib is None or lib.numa_available() < 0:
        yield None
        return
    index = torch.cuda.current_device() if device_index is None else device_index
    node = gpu_numa_node(index)
    if node is None:
        yield None
        return
    mask, maxnode = _nodemask(lib, node)
    old_mode = ctypes.c_int()
    old_mask = type(mask)()
    if (
        lib.get_mempolicy(
            ctypes.byref(old_mode), old_mask, maxnode, None, ctypes.c_ulong(0)
        )
        != 0
    ):
        logger.warning(
            "SCALA could not read the current NUMA policy. Skipping binding."
        )
        yield None
        return
    if lib.set_mempolicy(ctypes.c_int(_MPOL_BIND), mask, maxnode) != 0:
        logger.warning(
            "SCALA could not bind canonical rows to NUMA node %d. Keeping the current policy.",
            node,
        )
        yield None
        return
    try:
        yield node
    finally:
        if lib.set_mempolicy(old_mode, old_mask, maxnode) != 0:
            logger.error(
                "SCALA failed to restore the thread's NUMA policy after binding to node %d",
                node,
            )
