# SPDX-License-Identifier: Apache-2.0
"""Two-rank ROCm Ulysses transport for dense BF16 attention."""

import logging

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.ulysses_peer_store import (
    ulysses_push_output,
    ulysses_push_qkv,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_kv_gather import (
    TwoRankIpc,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group
from sglang.multimodal_gen.runtime.layers.utils import register_custom_op

logger = logging.getLogger(__name__)


class _PeerStore(TwoRankIpc):
    def __init__(self):
        super().__init__()
        self.local = self.peer = None
        self.capacity = 0
        self.stream = None
        self.last_offset = None

    def prepare(self, q):
        if self.failed or torch.cuda.is_current_stream_capturing():
            return False
        if self.local is not None:
            return q.numel() <= self.capacity

        sp = get_sp_group()
        self.group = sp.ulysses_group
        self.cpu_group = sp.cpu_group
        self.rank = sp.ulysses_rank
        self.init_peer(q.device)
        if self.failed:
            return False
        # BF16 has no portable CUDA array interface typestr. Share raw 16-bit
        # storage and keep both original tensors alive as the mapping owners.
        pair = self.allocate_pair(q.view(torch.int16))
        if pair is None:
            return False
        self.local, self.peer = pair
        self.capacity = q.numel()
        logger.info(
            "Ulysses peer stores: rank %d, capacity %d", self.rank, self.capacity
        )
        return True

    def destinations(self, offset, size):
        # Preserve the alternating QKV/output order across worker stream changes.
        stream = torch.cuda.current_stream()
        if self.stream is not None and stream != self.stream:
            stream.wait_stream(self.stream)
        self.stream = stream
        # Normally the other phase's fence protects reuse. If two exchanges
        # of the same kind run back-to-back, wait for both reads explicitly.
        if self.last_offset == offset:
            self.fence()
        self.last_offset = offset
        buffers = (self.local, self.peer) if self.rank == 0 else (self.peer, self.local)
        return tuple(
            b.view(torch.bfloat16).view(-1).narrow(0, offset, size) for b in buffers
        )

    def reset(self):
        if self.local is not None:
            torch.cuda.synchronize(self.local.device)
            self.peer = None
            # Both mappings must be closed before either owner frees its storage.
            dist.barrier(group=self.cpu_group)
        self.__init__()


PEER_STORE = _PeerStore()


def _packed_shape(q):
    _, rows, heads, dim = q.shape
    return (1, 2 * rows, heads // 2, 3 * dim)


@register_custom_op(fake_impl=lambda q, k, v: q.new_empty(_packed_shape(q)))
def ulysses_peer_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    state = PEER_STORE
    if not state.prepare(q):
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            _usp_input_all_to_all_qkv,
            uncached_a2a_staging,
        )

        with uncached_a2a_staging():
            return torch.cat(_usp_input_all_to_all_qkv(q, k, v), dim=-1)

    # The first three quarters hold QKV, the last quarter holds output.
    dst = state.destinations(0, 3 * q.numel())
    rank = state.rank
    ulysses_push_qkv(q, k, v, dst[0].view(2, -1)[rank], dst[1].view(2, -1)[rank])
    state.fence()
    # FMHA revisits K/V across query tiles; keep those reads off uncached IPC.
    return dst[rank].view(_packed_shape(q)).clone()


def _output_shape(x):
    _, rows, heads, dim = x.shape
    return (1, rows // 2, 2 * heads, dim)


@register_custom_op(fake_impl=lambda x: x.new_empty(_output_shape(x)))
def ulysses_peer_output(x: torch.Tensor) -> torch.Tensor:
    state = PEER_STORE
    if torch.cuda.is_current_stream_capturing() or x.numel() > state.capacity:
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            _usp_output_all_to_all,
            uncached_a2a_staging,
        )

        with uncached_a2a_staging():
            return _usp_output_all_to_all(x, head_dim=2).contiguous()

    dst = state.destinations(3 * state.capacity, x.numel())
    ulysses_push_output(x.contiguous(), dst[0], dst[1], state.rank)
    state.fence()
    return dst[state.rank].view(_output_shape(x)).clone()
