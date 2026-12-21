"""Direct GDN projection into a two-rank zigzag reduce-scatter workspace."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

# Amortize the peer barriers on long prefill chunks. Bound the allocation even
# when chunking is disabled (160 MiB per rank at hidden size 2560).
_MIN_ROWS = 4096
_MAX_ROWS = 32768


def _both_ready(group, ready):
    votes = [None, None]
    dist.all_gather_object(votes, ready, group=group)
    return all(votes)


class ZigzagReduce:
    def __init__(self, local, peer, handle):
        self.local = local
        self.peer = peer
        self.handle = handle
        self._key = None
        self._stream = None

    @classmethod
    def create(cls, group, hidden: int, chunk_size: int):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
            in_one_nvlink_domain,
        )

        rows = (
            min(chunk_size, _MAX_ROWS) if chunk_size and chunk_size > 0 else _MAX_ROWS
        )
        if (
            group.world_size != 2
            or rows < _MIN_ROWS
            or hidden % 512
            or rows * hidden >= 2**31
        ):
            return None
        device = torch.device("cuda", torch.cuda.current_device())
        if not in_one_nvlink_domain(group.cpu_group, device):
            return None

        # Both ranks must agree before entering rendezvous and again before
        # replacing any collective. Allocation can fail on just one rank.
        local = None
        try:
            import torch.distributed._symmetric_memory as symm_mem

            local = symm_mem.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        except (ImportError, AttributeError, RuntimeError):
            logger.warning("Cannot allocate zigzag reduction workspace", exc_info=True)
        if not _both_ready(group.cpu_group, local is not None):
            return None

        workspace = None
        try:
            handle = symm_mem.rendezvous(local, group.device_group.group_name)
            peer = handle.get_buffer(1 - group.rank_in_group, local.shape, local.dtype)
            workspace = cls(local, peer, handle)
        except (AttributeError, RuntimeError):
            logger.warning("Cannot map zigzag reduction peer", exc_info=True)
        return (
            workspace if _both_ready(group.cpu_group, workspace is not None) else None
        )

    def projection_buffer(self, proj, x, batch):
        from sglang.srt.layers.cp.zigzag import ZigzagContextParallelMetadata

        if (
            not isinstance(batch.attn_cp_metadata, ZigzagContextParallelMetadata)
            or x.ndim != 2
            or not _MIN_ROWS <= x.shape[0] <= self.local.shape[0]
            or not 0 < batch.attn_cp_metadata.total_seq_lens <= x.shape[0]
            or x.device != self.local.device
            or x.dtype != torch.bfloat16
            or proj.reduce_results
            or not proj.input_is_parallel
            or proj.bias is not None
            or not hasattr(proj.quant_method, "apply_into")
            or proj.weight.dtype != x.dtype
            or proj.weight.shape != (self.local.shape[1], x.shape[1])
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        # A single slot may only be reused on the stream that fences its reads.
        stream = torch.cuda.current_stream()
        if self._stream is None:
            self._stream = stream
        if self._stream != stream:
            return None
        return self.local[: x.shape[0]]

    def reduce(self, batch):
        from sglang.kernels.ops.communication.zigzag_reduce_scatter import (
            zigzag_reduce_scatter,
        )
        from sglang.srt.layers.cp.base import get_cp_strategy

        meta = batch.attn_cp_metadata
        key = (
            tuple(meta.split_list),
            tuple(meta.zigzag_index),
            tuple(meta.per_rank_actual_token),
        )
        if key != self._key:
            # Reuse the strategy's row ordering and padding. One-based indices
            # turn its zero padding into the kernel's -1 sentinel.
            rows = torch.arange(
                1, meta.total_seq_lens + 1, dtype=torch.int32, device=self.local.device
            )
            self._indices = get_cp_strategy().shard_hidden_states(rows, batch) - 1
            self._key = key

        # Publish the two GEMMs, then fence peer reads before the next layer
        # can overwrite the same slot.
        self.handle.barrier(channel=0)
        out = zigzag_reduce_scatter(self.local, self.peer, self._indices)
        self.handle.barrier(channel=1)
        return out
