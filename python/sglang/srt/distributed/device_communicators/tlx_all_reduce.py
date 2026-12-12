"""TLX one-stage all-reduce for gfx950 tensor-parallel groups (``SGLANG_USE_TLX_ALLREDUCE``).

Runs ``sglang.kernels.ops.communication.tlx.all_reduce`` (the vendored ``tlx.ops`` one-stage kernel) for bf16
messages up to ``SGLANG_TLX_ALLREDUCE_MAX_BYTES``; larger messages stay on aiter's custom all-reduce. Every rank copies
its input into its own uncached staging bank, passes one per-program barrier and reads the message from every peer's
bank, so a rank only ever reads its own input: the caller's tensor is passed straight to the kernel, with no copy into
a registered buffer and no graph-buffer registration. Graph replay is safe because the barrier counters and staging
banks live in device memory and advance per call.
"""

import logging
from typing import Optional

import torch
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication import tlx as tlx_comm
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class TlxAllReduce:
    def __init__(self, group: ProcessGroup):
        self.max_bytes = envs.SGLANG_TLX_ALLREDUCE_MAX_BYTES.get()
        # The staging buffer holds two banks of max_bytes; the vendored class also maps its two-stage buffers.
        self._state = tlx_comm.make_all_reduce_state(
            group, max_bytes=max(self.max_bytes, 64 * 1024)
        )
        self.world_size = self._state.world_size
        self.disabled = False

    @staticmethod
    def supported(world_size: int, device: torch.device) -> bool:
        """2, 4 or 8 ranks, and what the kernel's per-program barrier needs: gfx950, TLX, and a Triton that keeps its
        volatile spin loop (``collectives_supported``). Identical on every rank of one installation.
        """
        return (
            world_size in tlx_comm.ALL_REDUCE_WORLD_SIZES
            and tlx_comm.collectives_supported(device)
        )

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        return not self.disabled and tlx_comm.all_reduce_supported(inp, self.max_bytes)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        return tlx_comm.all_reduce(self._state, inp)

    def close(self):
        self._state.close()


def maybe_create_tlx_all_reduce(
    group: ProcessGroup, device: torch.device, world_size: int
) -> Optional[TlxAllReduce]:
    if not envs.SGLANG_USE_TLX_ALLREDUCE.get():
        return None
    if not TlxAllReduce.supported(world_size, device):
        if world_size in tlx_comm.ALL_REDUCE_WORLD_SIZES:
            logger.warning(
                "SGLANG_USE_TLX_ALLREDUCE needs gfx950 and TLX that keeps volatile spin loops "
                "(uTLX 3.9.0.post8 or later, or fbtriton); using aiter"
            )
        return None
    try:
        comm = TlxAllReduce(group)
    except Exception as e:  # noqa: BLE001  (no TLX all-reduce: aiter / NCCL stay in charge)
        logger.warning(f"[AR] TLX all-reduce setup failed, using aiter: {e}")
        return None
    logger.info(
        f"[AR] TLX one-stage all-reduce for bf16 messages up to {comm.max_bytes} bytes"
    )
    return comm
