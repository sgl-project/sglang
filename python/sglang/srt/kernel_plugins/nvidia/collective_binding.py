# SPDX-License-Identifier: Apache-2.0
"""What a megakernel reads of a group's CustomAllReduceV2, offered through
MegakernelBinding: the lamport_two_shot buffer whose rounds it may join, whether an
all-reduce of a size runs there, and the push workspace it may lease."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch

from sglang.srt.distributed.device_communicators.symm_workspace import WorkspaceLease
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )


class LamportTwoShotView(msgspec.Struct, frozen=True, kw_only=True):
    """Read-only handle on a group's lamport_two_shot buffer, for kernels that join
    its rounds.

    Each rank's buffer at ``peer_ptrs[rank]`` is laid out ``[2 phases][2 stages
    (reduce-scatter, all-gather)][world_size sources][slot_bytes]``; a 16 B vector
    is empty while it holds bf16 -0, so writers turn -0 into +0, and a reader puts
    -0 back once it has read. ``epoch_counter`` (int64 [2] on this rank, element 1
    unused) picks the phase: bit 32 of element 0. Every launch must add exactly
    ``1 << 32`` to element 0 once all its blocks are done, and must run in the same
    order on every rank, on the stream of the all-reduces.
    """

    rank: int
    peer_ptrs: tuple[int, ...]
    slot_bytes: int
    epoch_counter: torch.Tensor
    min_bytes: int
    max_bytes: int


def _custom_all_reduce(group: Any) -> Optional[CustomAllReduceV2]:
    # Imported here: custom_all_reduce_v2 imports tvm_ffi, which XPU lacks, and
    # binding.py imports this module on every platform.
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    comm = (get_parallel().tp_group if group is None else group).ca_comm
    if not isinstance(comm, CustomAllReduceV2) or comm.disabled:
        return None
    return comm


def lamport_two_shot_view(*, group: Any = None) -> Optional[LamportTwoShotView]:
    """The lamport_two_shot buffer of group (default: TP); None where its custom
    all-reduce does not run lamport_two_shot."""
    comm = _custom_all_reduce(group)
    if comm is None or comm._lamport is None:
        return None
    lamport = comm._lamport
    return LamportTwoShotView(
        rank=lamport.rank,
        peer_ptrs=lamport.peer_ptrs,
        slot_bytes=lamport.slot_bytes,
        epoch_counter=lamport.epoch,
        min_bytes=lamport.served.min_bytes,
        max_bytes=lamport.served.max_bytes,
    )


def _may_route_before_custom_all_reduce(coordinator: Any) -> bool:
    # GroupCoordinator.all_reduce offers the tensor to FlashInfer and pymscclpp
    # before ca_comm, and either may take it.
    pymscclpp = coordinator.pymscclpp_comm
    return coordinator._fi_workspace_hint is not None or (
        pymscclpp is not None and not pymscclpp.disabled
    )


def uses_lamport_two_shot(nbytes: int, *, group: Any = None) -> bool:
    """Whether group's (default: TP) all-reduce of a bf16 tensor of nbytes runs
    lamport_two_shot now (eager, or inside its graph capture); False wherever
    FlashInfer or pymscclpp may take that all-reduce first."""
    from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
        Route,
    )
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        choose_route,
    )

    coordinator = get_parallel().tp_group if group is None else group
    comm = _custom_all_reduce(coordinator)
    if (
        comm is None
        or nbytes <= 0
        or _may_route_before_custom_all_reduce(coordinator)
        or comm.forced_algo is not None
        or not comm._lamport_eligible(nbytes, torch.bfloat16)
    ):
        return False
    choice = choose_route(
        comm.config,
        nbytes,
        can_use_graph=comm._can_use_graph(),
        lamport_eligible=True,
    )
    return choice is not None and choice.route is Route.LAMPORT_TWO_SHOT


def push_workspace_lease(*, group: Any = None) -> Optional[WorkspaceLease]:
    """The shared symmetric workspace group's (default: TP) custom all-reduce draws
    from; None where it has none."""
    comm = _custom_all_reduce(group)
    return None if comm is None else comm._lease
