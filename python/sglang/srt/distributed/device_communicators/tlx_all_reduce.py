"""TLX one-stage all-reduce for gfx950 tensor-parallel groups (``SGLANG_USE_TLX_ALLREDUCE``).

Runs the vendored ``tlx.ops`` one-stage kernel (``sglang.kernels.ops.communication.tlx_allreduce``) for bf16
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

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class TlxAllReduce:
    def __init__(self, group: ProcessGroup, device: torch.device):
        from sglang.kernels.ops.communication import tlx_allreduce as kernels

        self._kernels = kernels
        self.max_bytes = envs.SGLANG_TLX_ALLREDUCE_MAX_BYTES.get()
        # The staging buffer holds two banks of max_bytes; the vendored class also maps its two-stage buffers.
        self._comm = kernels.CustomAllReduce(
            group, max_bytes=max(self.max_bytes, 64 * 1024)
        )
        self.world_size = self._comm.world_size
        self.disabled = False

    @staticmethod
    def supported(world_size: int, device: torch.device) -> bool:
        props = torch.cuda.get_device_properties(device)
        return world_size in (2, 4, 8) and "gfx950" in props.gcnArchName

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        n = inp.numel()
        return (
            not self.disabled
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and n % self._kernels.PACK == 0
            and 0 < n * 2 <= self.max_bytes
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        k = self._kernels
        comm = self._comm
        n = inp.numel()
        out = torch.empty_like(inp)
        block = 2 * 64 * k.PACK
        grid = (min(k.ONE_STAGE_PROGRAMS, -(-n // block)),)
        k._one_stage_kernel[grid](
            inp,
            comm._stages,
            comm._sigs,
            comm._self_sig,
            comm._one_ctr,
            out,
            comm.rank,
            n,
            STAGE=comm.max_bytes // 2,
            NGPUS=comm.world_size,
            BLOCK=block,
            num_warps=2,
        )
        return out

    def close(self):
        self._comm.close()


def maybe_create_tlx_all_reduce(
    group: ProcessGroup, device: torch.device, world_size: int
) -> Optional[TlxAllReduce]:
    if not envs.SGLANG_USE_TLX_ALLREDUCE.get() or not TlxAllReduce.supported(
        world_size, device
    ):
        return None
    try:
        comm = TlxAllReduce(group, device)
    except Exception as e:  # noqa: BLE001  (no TLX all-reduce: aiter / NCCL stay in charge)
        logger.warning(f"[AR] TLX all-reduce setup failed, using aiter: {e}")
        return None
    logger.info(
        f"[AR] TLX one-stage all-reduce for bf16 messages up to {comm.max_bytes} bytes"
    )
    return comm
