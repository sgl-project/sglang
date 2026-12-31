"""TLX one-stage all-reduce for gfx950 tensor-parallel groups (``SGLANG_USE_TLX_ALLREDUCE``).

Runs ``sglang.kernels.ops.communication.tlx.one_stage_all_reduce`` (the vendored ``tlx.ops`` one-stage kernel) for bf16
messages up to ``SGLANG_TLX_ALLREDUCE_MAX_BYTES``; larger messages stay on aiter's custom all-reduce. Every rank copies
its input into its own uncached staging bank, passes one per-program barrier and reads the message from every peer's
bank, so a rank only ever reads its own input: the caller's tensor is passed straight to the kernel, with no copy into
a registered buffer and no graph-buffer registration. Graph replay is safe because the barrier counters and staging
banks live in device memory and advance per call.
"""

import logging
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication import tlx as tlx_comm
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class TlxAllReduce:
    def __init__(self, group: ProcessGroup, max_bytes: int):
        self.max_bytes = max_bytes
        self._group = group
        # Two staging banks of at least 64 KiB, as tlx_allreduce.CustomAllReduce sizes them.
        self._state = tlx_comm.make_one_stage_all_reduce_state(
            group, max_bytes=max(max_bytes, 64 * 1024)
        )
        self.world_size = self._state.world_size
        self.disabled = False

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        return not self.disabled and tlx_comm.one_stage_all_reduce_supported(
            inp, self.max_bytes
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        return tlx_comm.one_stage_all_reduce(self._state, inp)

    def close(self):
        """Unmap and free the buffers. Collective over the group, which must still exist: every rank's kernels finish
        before any rank unmaps, since a peer's kernel reads this rank's staging banks and signal block."""
        torch.cuda.synchronize()
        dist.barrier(self._group)
        self._state.close()


def _local_blocker(device: torch.device) -> Optional[str]:
    """Why this rank cannot run the kernel, or None. Never raises: a rank that raised here would leave its peers
    waiting in the eligibility exchange."""
    try:
        if not tlx_comm.collectives_supported(device):
            return (
                "needs gfx950 and TLX that keeps volatile spin loops "
                "(uTLX 3.9.0.post8 or later, or fbtriton)"
            )
    except Exception as e:  # noqa: BLE001
        return f"support check failed: {e}"
    return None


def _group_blockers(
    group: ProcessGroup, device: torch.device, max_bytes: int
) -> list[str]:
    """Why the group cannot run the kernel; the same list on every rank. Collective over ``group``."""
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    # Already agreed across the group: the result is all-reduced.
    blockers = (
        []
        if all(in_the_same_node_as(group, source_rank=0))
        else ["ranks span more than one node"]
    )
    views = [None] * dist.get_world_size(group)
    dist.all_gather_object(views, (_local_blocker(device), max_bytes), group=group)
    blockers += [f"rank {rank}: {why}" for rank, (why, _) in enumerate(views) if why]
    if len({size for _, size in views}) > 1:
        blockers.append("SGLANG_TLX_ALLREDUCE_MAX_BYTES differs across ranks")
    return blockers


def maybe_create_tlx_all_reduce(
    group: ProcessGroup, device: torch.device, world_size: int
) -> Optional[TlxAllReduce]:
    """A TLX all-reduce on every rank of ``group``, or None on every rank. Collective over ``group`` (a CPU group)
    when ``SGLANG_USE_TLX_ALLREDUCE`` is set, which every rank of one server inherits."""
    if not envs.SGLANG_USE_TLX_ALLREDUCE.get():
        return None
    if world_size not in tlx_comm.ONE_STAGE_ALL_REDUCE_WORLD_SIZES:
        return None
    max_bytes = envs.SGLANG_TLX_ALLREDUCE_MAX_BYTES.get()
    blockers = _group_blockers(group, device, max_bytes)
    if blockers:
        logger.warning(
            f"[AR] SGLANG_USE_TLX_ALLREDUCE: using aiter on every rank: {'; '.join(blockers)}"
        )
        return None
    try:
        comm = TlxAllReduce(group, max_bytes)
    except Exception as e:  # noqa: BLE001  (raised on every rank: the setup agrees on its outcome)
        logger.warning(
            f"[AR] TLX all-reduce setup failed on the group, using aiter on every rank: {e}"
        )
        return None
    logger.info(
        f"[AR] TLX one-stage all-reduce for bf16 messages up to {comm.max_bytes} bytes"
    )
    return comm
