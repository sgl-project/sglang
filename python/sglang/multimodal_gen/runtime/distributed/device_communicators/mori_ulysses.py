# SPDX-License-Identifier: Apache-2.0
"""Head-group pipelined Ulysses attention over the SDMA engines (ROCm).

The ROCm counterpart of ``ipc_a2a_multi``'s pipelined attention, on mori's
``UlyssesA2AOp``.
"""

import logging
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.utils import get_hip_version

logger = logging.getLogger(__name__)


@contextmanager
def _on_every_rank(group):
    """Raises on every rank of ``group`` when the block raises on any."""
    error = None
    try:
        yield
    except Exception as e:
        error = e
    ok = torch.tensor(int(error is None), device="cuda")
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    if not ok:
        raise RuntimeError(error or "it failed on another rank") from error


class MoriUlyssesState:
    def __init__(self):
        self.group = None
        self.comm = None
        self.op = None
        self.failed = False

    def reset(self) -> None:
        """Release the window and the communicator; every rank must."""
        if self.op is not None:
            self.op.close()
        if self.comm is not None:
            self.comm.destroy()
        self.__init__()

    def _build(self, group, operand_bytes: int) -> None:
        self.reset()
        os.environ.setdefault("MORI_ENABLE_SDMA", "1")
        # Workaround until ROCm writes back the L2 on free (mori's MORI-CCO-GUIDE.md):
        # stale L2 lines of a freed window can overwrite the memory's next owner.
        os.environ.setdefault("MORI_FLUSH_L2_ON_UNCACHED_FREE", "1")
        rank, world = dist.get_rank(group), dist.get_world_size(group)
        with _on_every_rank(group):
            # HIP 7.0 to 7.2 can fail to map mori's second window on random ranks, and
            # their peers can hang (fixed by ROCm/rocm-systems#2451).
            if get_hip_version() < (7, 14):
                raise RuntimeError("needs HIP 7.14 or newer")
            from mori.cco import Communicator, UniqueId
            from mori.ops.ulysses_a2a import UlyssesA2AOp

            torch.cuda.empty_cache()  # the window is not torch's memory
            window = UlyssesA2AOp.window_bytes_for(operand_bytes)
            # A rank that cannot allocate below would leave its peers waiting there.
            need = window * 3 // 2  # the window, a call's outputs and its result
            if torch.cuda.mem_get_info()[0] < need:
                raise RuntimeError(f"needs {need >> 20} MiB of free GPU memory")
            uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
        with _on_every_rank(group):
            dist.broadcast_object_list(uid, group=group, group_src=0)
            self.comm = Communicator.init(
                world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=2 * window
            )
            self.op = UlyssesA2AOp(self.comm, operand_bytes=operand_bytes)
        self.group = group
        logger.info(
            "SDMA Ulysses pipeline: %d MiB window on %d ranks", window >> 20, world
        )

    def pipelined_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attend,
        *,
        groups: int,
        group,
    ) -> torch.Tensor | None:
        """``usp.ulysses_head_group_pipelined_attention`` over SDMA; None when some
        rank cannot use it (the caller keeps RCCL)."""
        if group is not self.group or q.nbytes > self.op.operand_bytes:
            try:
                self._build(group=group, operand_bytes=q.nbytes)
            except RuntimeError as e:
                logger.warning("SDMA Ulysses pipeline unavailable (%s); using RCCL", e)
                self.reset()
                self.failed = True
                return None
        try:
            return self.op(q, k, v, attend, groups=groups)
        except Exception:
            self.failed = True  # the ranks may have stopped at different steps
            raise


MORI_ULYSSES = MoriUlyssesState()


def sdma_pipeline_enabled() -> bool:
    return (
        envs.SGLANG_DIFFUSION_IPC_A2A_MULTI is True
        and current_platform.is_rocm()
        and not MORI_ULYSSES.failed
    )


def pipeline_groups(q: torch.Tensor, *, default: int) -> int:
    """Head groups for the exchange of ``q`` ``[..., rows, heads, head_size]``; 0 keeps
    it sequential. ``default`` is the automatic count without SDMA."""
    groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    if groups >= 0:
        return groups if groups > 1 else 0
    if torch.compiler.is_compiling() or not sdma_pipeline_enabled():
        return default
    # Fitted to Wan on 2 to 8 MI355X: within 10% of the best count, 1% on average.
    # Below 3M elements Wan is faster over RCCL.
    limit = min(10, q.numel() // 3_000_000)
    local_heads = q.shape[-2] // get_ulysses_parallel_world_size()
    return max(
        (g for g in range(1, limit + 1) if local_heads % g == 0), default=default
    )
