# SPDX-License-Identifier: Apache-2.0
"""ROCm Ulysses peer stores over two-rank HIP IPC or a shared FABRIC domain."""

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
from sglang.srt.utils.media_collectives import gather_values

logger = logging.getLogger(__name__)


class _PeerStore(TwoRankIpc):
    def __init__(self):
        super().__init__()
        self.local = self.peer = None
        self.inbox = self.remote = None
        self.fabric = None
        self.capacity = 0
        self.stream = None
        self.epoch = 0
        self.pending = False

    def _init_peer(self, q):
        device = q.device
        if self.world == 2:
            super()._init_peer(device)
            self.signal = torch.empty((), dtype=torch.int32, device=device)
        else:
            from sglang.srt.utils.hip_vmm_utils import (
                is_fabric_handle_supported,
                is_hip_runtime_supported,
            )

            if not is_hip_runtime_supported() or not is_fabric_handle_supported(
                device.index
            ):
                raise RuntimeError("HIP FABRIC handles unavailable")
            # The VMM window is outside the torch allocator. Leave room for
            # cacheable QKV, the attention result and the caller's output.
            if torch.cuda.mem_get_info(device)[0] < 9 * q.nbytes:
                raise RuntimeError("insufficient memory for Ulysses FABRIC exchange")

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

    def _allocate_ipc(self, q):
        pair = self.allocate_pair(q.view(torch.int16), fine_grained=True)
        if pair is None:
            return False
        self.local, self.peer = pair
        pair = self.allocate_pair(self.signal)
        if pair is None:
            self._close()
            return False
        self.inbox, self.remote = pair
        return True

    def _allocate_fabric(self, q):
        from sglang.srt.utils.hip_vmm_utils import HipSymmetricBuffer

        try:
            self.fabric = HipSymmetricBuffer(
                4 * q.nbytes + (self.world + 1) * 4,
                q.device,
                self.cpu_group,
                require_fabric=True,
            )
        except RuntimeError as e:
            logger.warning("Ulysses FABRIC mapping unavailable: %s", e)
        if not self._agree(self.fabric is not None):
            self.failed = True
            if self.fabric is not None:
                self.fabric.close()
                self.fabric = None
            return False
        return True

    def _bind_views(self, q):
        if self.fabric is not None:
            peers = self.fabric.buffers
            slab = peers[self.rank]
            self.local = slab[: 4 * q.nbytes]
            self.inbox = slab[4 * q.nbytes :].view(torch.int32).zero_()
            self.inputs = torch.tensor(
                [p.data_ptr() for p in peers], device=q.device, dtype=torch.int64
            )
            self.signals = self.inputs + 4 * q.nbytes
        else:
            order = [self.rank, 1 - self.rank]
            self.inputs = torch.tensor(
                [(self.local, self.peer)[i].data_ptr() for i in order],
                device=q.device,
                dtype=torch.int64,
            )
            self.signals = torch.tensor(
                [(self.inbox, self.remote)[i].data_ptr() for i in order],
                device=q.device,
                dtype=torch.int64,
            )
        self.outputs = self.inputs + 3 * q.nbytes
        self.buffer = self.local.view(torch.bfloat16).view(-1)
        self.output = self.buffer[3 * q.numel() :]
        torch.cuda.synchronize(q.device)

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
        self.world = dist.get_world_size(self.group)
        if dist.get_process_group_ranks(self.group) != dist.get_process_group_ranks(
            self.cpu_group
        ):
            self.failed = True
            return False
        shapes = [None] * self.world
        gather_values(shapes, tuple(q.shape), group=self.cpu_group)
        if len(set(shapes)) != 1:
            self.failed = True
            return False
        self.init_peer(q)
        if self.failed:
            return False
        allocate = self._allocate_ipc if self.world == 2 else self._allocate_fabric
        if not allocate(q):
            return False
        try:
            self._bind_views(q)
            ready = True
        except (RuntimeError, ValueError, OverflowError, MemoryError) as e:
            logger.warning("Ulysses peer tables unavailable: %s", e)
            ready = False
        if not self._agree(ready):
            self.failed = True
            self._close()
            return False
        self.capacity = q.numel()
        logger.info(
            "Ulysses peer stores: rank %d/%d, %s, capacity %d",
            self.rank,
            self.world,
            "FABRIC" if self.fabric is not None else "IPC",
            self.capacity,
        )
        return True

    def fence(self):
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        self.pending = True
        self.launch(self.signals, self.rank, self.epoch, self.budget)

    def check_timeout(self):
        if not self.pending:
            return
        try:
            self.stream.synchronize()
            if self.inbox.view(-1)[0].item():
                # A failed peer may never reach the stage boundary.
                raise IpcTransferError("Ulysses peer store timed out")
            # Only publish a result once all ranks have checked their streams.
            # Bound this wait too: the peer can fail after its last GPU fence.
            dist.barrier(group=self.cpu_group, async_op=True).wait(self.timeout)
        except IpcTransferError:
            raise
        except Exception as exc:
            raise IpcTransferError("Ulysses peer completion failed") from exc
        self.pending = False

    def _close(self):
        if self.fabric is not None:
            torch.cuda.synchronize(self.fabric.device)
            self.fabric.close(group=self.cpu_group)
            self.fabric = None
        elif self.local is not None:
            torch.cuda.synchronize(self.local.device)
            self.peer = self.remote = None
            # Close every imported mapping before any owner frees its storage.
            dist.barrier(group=self.cpu_group)
        self.local = self.inbox = self.buffer = self.output = None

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
    world = state.world
    _, rows, heads, dim = q.shape
    # Opposite phases use disjoint slots. Each fence orders reuse of the other phase.
    ulysses_push_qkv(q, k, v, state.inputs, state.rank)
    state.fence()
    packed = state.buffer[: 3 * q.numel()].view(
        1, world * rows, heads // world, 3 * dim
    )
    if state.fabric is not None:
        # FMHA rereads K/V across query tiles. Keep those reads off uncached VMM.
        packed = packed.clone()
    x = attend(*packed.chunk(3, dim=-1))
    if x.shape != (1, world * rows, heads // world, dim) or x.dtype != q.dtype:
        raise IpcTransferError("Unexpected attention output for Ulysses peer stores")
    ulysses_push_output(x.contiguous(), state.outputs, state.rank)
    state.fence()
    return state.output[: q.numel()].view_as(q).clone()
