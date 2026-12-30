# SPDX-License-Identifier: Apache-2.0
"""Two-rank ROCm Ulysses transport for dense BF16 attention."""

import logging
from datetime import timedelta

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcTransferError,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_kv_gather import (
    TwoRankIpc,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group

logger = logging.getLogger(__name__)


class _PeerStore(TwoRankIpc):
    def __init__(self):
        super().__init__()
        self.local = self.peer = None
        self.inbox = self.remote = None
        self.capacity = 0
        self.stream = None
        self.epoch = 0
        self.pending = False

    def _init_peer(self, device):
        super()._init_peer(device)
        from sglang.kernels.ops.communication.ulysses_peer_store import (
            load_ulysses_peer_fence,
        )

        module = load_ulysses_peer_fence()
        self.launch = module.fence
        timeout_ms = envs.SGLANG_DIFFUSION_IPC_A2A_TIMEOUT_MS
        self.budget = int(module.ticks_per_ms(device.index) * timeout_ms)
        if not 0 < self.budget < 2**63:
            raise ValueError("invalid Ulysses peer timeout")
        self.timeout = timedelta(milliseconds=timeout_ms)
        self.signal = torch.empty((), dtype=torch.int32, device=device)

    def prepare(self, q):
        if self.epoch % 2:
            raise IpcTransferError(
                "Interrupted Ulysses peer exchange; restart the worker"
            )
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
        pair = self.allocate_pair(q.view(torch.int16), fine_grained=True)
        if pair is None:
            return False
        self.local, self.peer = pair
        pair = self.allocate_pair(self.signal)
        if pair is None:
            self._close()
            return False
        self.inbox, self.remote = pair
        # Finish zeroing both inboxes before either rank publishes epoch 1.
        torch.cuda.synchronize(q.device)
        dist.barrier(group=self.cpu_group)
        self.capacity = q.numel()
        logger.info(
            "Ulysses peer stores: rank %d, capacity %d", self.rank, self.capacity
        )
        return True

    def fence(self):
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        self.pending = True
        self.launch(self.inbox.view(-1), self.remote.view(-1), self.epoch, self.budget)

    def check_timeout(self):
        if not self.pending:
            return
        try:
            self.stream.synchronize()
            if self.inbox.view(-1)[1].item():
                # A failed peer may never reach the stage boundary.
                raise IpcTransferError("Ulysses peer store timed out")
            # Only publish a result once both ranks have checked their streams.
            # Bound this wait too: the peer can fail after its last GPU fence.
            dist.barrier(group=self.cpu_group, async_op=True).wait(self.timeout)
        except IpcTransferError:
            raise
        except Exception as exc:
            raise IpcTransferError("Ulysses peer completion failed") from exc
        self.pending = False

    def _close(self):
        if self.local is not None:
            torch.cuda.synchronize(self.local.device)
            self.peer = self.remote = None
            # Both mappings must be closed before either owner frees its storage.
            dist.barrier(group=self.cpu_group)
            self.local = self.inbox = None

    def reset(self):
        self._close()
        self.__init__()


PEER_STORE = _PeerStore()


@torch.compiler.disable
def ulysses_peer_attention(q, k, v, attend, sequential):
    """Keep borrowed IPC views inside this eager region, including the AITER call."""
    state = PEER_STORE
    if not state.prepare(q):
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            uncached_a2a_staging,
        )

        with uncached_a2a_staging():
            return sequential()

    # From here the peer can already be waiting. Request-level recovery or
    # switching to a collective on just this rank would strand it.
    try:
        return _exchange(state, q, k, v, attend)
    except Exception as exc:
        raise IpcTransferError(
            f"Ulysses peer exchange interrupted on rank {state.rank}"
        ) from exc


def _exchange(state, q, k, v, attend):
    from sglang.kernels.ops.communication.ulysses_peer_store import (
        ulysses_push_output,
        ulysses_push_qkv,
    )

    stream = torch.cuda.current_stream()
    if state.stream is not None and stream != state.stream:
        stream.wait_stream(state.stream)
    state.stream = stream
    rank = state.rank
    buffers = (state.local, state.peer) if rank == 0 else (state.peer, state.local)
    dst = [b.view(torch.bfloat16).view(-1) for b in buffers]
    _, rows, heads, dim = q.shape
    # Opposite phases use disjoint slots. The output fence follows both
    # attention reads; the next QKV fence follows both output clones.
    inputs = [b[: 3 * q.numel()].view(2, -1)[rank] for b in dst]
    ulysses_push_qkv(q, k, v, *inputs)
    state.fence()
    packed = dst[rank][: 3 * q.numel()].view(1, 2 * rows, heads // 2, 3 * dim)
    x = attend(*packed.chunk(3, dim=-1))
    outputs = [b.narrow(0, 3 * state.capacity, q.numel()) for b in dst]
    ulysses_push_output(x.contiguous(), *outputs, rank)
    state.fence()
    return outputs[rank].view_as(q).clone()
