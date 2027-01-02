"""Attention-TP2 all-gather / reduce-scatter through symmetric memory, for DP
attention where each DP group is a TP2 pair and the rows are small (decode)."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.communication.attn_tp_push_comm import (
    FLAG_STRIDE_I32,
    attn_tp_push_all_gather,
    attn_tp_push_reduce_scatter,
    warmup_attn_tp_push_kernel,
)
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)

# Arbitrary; covers decode (graph max bs x verify tokens) with room, larger rows take NCCL.
_MAX_GATHERED_ROWS = 4096
# Cap CTAs at <= SM count so all CTAs fit concurrently when no unrelated stream
# or parallel CUDA graph branch saturates the GPU. Blackwell (SM100+) benefits
# from 96 CTAs to saturate NVLink 5.0 / HBM3e at 2K-4K rows.
_MAX_PUSH_CTAS = 64
_MAX_PUSH_CTAS_SM100 = 96


class _PushCommUnavailable(RuntimeError):
    """Both ranks agreed to skip push comm before symmetric rendezvous."""


def _tp_min(group, *values: int) -> list[int]:
    # Use the CPU group so a CUDA allocation failure cannot prevent the vote.
    status = torch.tensor(values, dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        status, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return status.tolist()


class _AttnTpPushComm:
    """Double-buffered single-kernel symmetric-memory push comm for TP2.

    A single JIT CUDA kernel tracks a per-CTA generation counter in GPU memory
    to alternate between two symmetric buffer slots per op kind, needing only
    one per-CTA system-scope release/acquire signal and no exit barrier across
    arbitrary layer parities and back-to-back CUDA graph replays. Aligned
    inputs take the 16-byte vectorized path and unaligned or non-multiple-of-8
    inputs take the scalar bf16 path, so differences in pointer alignment do
    not change the synchronization protocol. If JIT compilation is unavailable,
    both ranks fall back to the two-barrier PyTorch implementation.

    Calls on the same communicator must be serialized on each rank, with
    explicit synchronization when switching streams. Both ranks must issue
    matching collectives in the same order and agree on push-path eligibility.
    """

    def __init__(self, *, group, max_rows: int, hidden: int, device):
        self.rank = group.rank_in_group
        self.peer = 1 - self.rank
        self.max_rows = max_rows
        self.hidden = hidden
        self.device = torch.device(device)
        self._late_reader_cycles = 0

        props = torch.cuda.get_device_properties(self.device)
        max_ctas = _MAX_PUSH_CTAS_SM100 if props.major >= 10 else _MAX_PUSH_CTAS
        local_ctas = min(props.multi_processor_count, max_ctas)
        local_fused_ok = False
        local_gens = {}
        try:
            warmup_attn_tp_push_kernel()
            local_gens = {
                kind: torch.zeros((local_ctas,), dtype=torch.int32, device=self.device)
                for kind in ("gather", "scatter")
            }
            local_fused_ok = True
        except Exception as exc:
            local_gens.clear()
            logger.warning(
                "Attention TP2 fused push kernel unavailable (%s); "
                "falling back to PyTorch push comm",
                exc,
            )
        fused, self.num_ctas = _tp_min(group, int(local_fused_ok), local_ctas)
        self._fused_available = bool(fused)
        if not self._fused_available:
            local_gens.clear()

        buf_shape = (
            (2, max_rows // 2, hidden)
            if self._fused_available
            else (max_rows // 2, hidden)
        )
        # Allocate both ops before the first collective rendezvous. A later
        # local OOM would otherwise leave the peer waiting inside rendezvous.
        flag_shape = (self.num_ctas, FLAG_STRIDE_I32)
        buffers = {}
        flags = {}
        try:
            import torch.distributed._symmetric_memory as symm_mem

            for kind in ("gather", "scatter"):
                buffers[kind] = symm_mem.empty(
                    buf_shape, dtype=torch.bfloat16, device=self.device
                )
                if self._fused_available:
                    flags[kind] = symm_mem.empty(
                        flag_shape, dtype=torch.int32, device=self.device
                    )
                    flags[kind].zero_()
            ready = True
        except Exception as exc:
            logger.warning("Attention TP2 workspace allocation failed: %s", exc)
            ready = False

        if not _tp_min(group, int(ready))[0]:
            raise _PushCommUnavailable("symmetric workspace unavailable on a TP rank")

        # From here on, a local fallback would split the pair across backends.
        group_name = group.device_group.group_name
        self.slots = {}
        self._fused_slots = {}
        for kind, local in buffers.items():
            handle = symm_mem.rendezvous(local, group_name)
            peer = handle.get_buffer(self.peer, buf_shape, torch.bfloat16)
            if self._fused_available:
                self.slots[kind] = (local[0], peer[0], handle)
                local_flags = flags[kind]
                flag_handle = symm_mem.rendezvous(local_flags, group_name)
                peer_flags = flag_handle.get_buffer(self.peer, flag_shape, torch.int32)
                # Ensure both ranks' flag zeroing completes before any peer write.
                flag_handle.barrier(channel=0)
                self._fused_slots[kind] = (
                    local,
                    peer,
                    local_flags,
                    peer_flags,
                    local_gens[kind][: self.num_ctas],
                    flag_handle,
                )
            else:
                self.slots[kind] = (local, peer, handle)
        if self._fused_available:
            torch.cuda.current_stream(self.device).synchronize()

    def takes(self, full: torch.Tensor, shard: torch.Tensor) -> bool:
        return (
            full.dim() == 2
            and shard.dim() == 2
            and full.device == self.device
            and shard.device == self.device
            and full.dtype == torch.bfloat16
            and shard.dtype == torch.bfloat16
            and full.shape[1] == self.hidden
            and shard.shape[1] == self.hidden
            and full.stride(-1) == 1
            and shard.stride(-1) == 1
            and 0 < full.shape[0] <= self.max_rows
            and full.shape[0] == 2 * shard.shape[0]
        )

    def _exchange(self, kind: str, rows_for_peer: torch.Tensor):
        """Send ``rows_for_peer``; returns ``(received_rows, handle)``."""
        local, peer, handle = self.slots[kind]
        rows = rows_for_peer.shape[0]
        # An elementwise kernel, not copy_: copy_ into peer-mapped memory takes the
        # driver's peer memcpy, measured ~15 us slower per call on B300.
        torch.bitwise_or(
            rows_for_peer.view(torch.int16), 0, out=peer[:rows].view(torch.int16)
        )
        handle.barrier(channel=0)
        return local[:rows], handle

    def all_gather_into_tensor(self, output: torch.Tensor, shard: torch.Tensor):
        if self._fused_available:
            local_buf, peer_buf, local_flags, peer_flags, local_gen, _ = (
                self._fused_slots["gather"]
            )
            attn_tp_push_all_gather(
                output,
                shard,
                local_buf,
                peer_buf,
                local_flags,
                peer_flags,
                local_gen,
                rank=self.rank,
                num_ctas=self.num_ctas,
                late_reader_cycles=self._late_reader_cycles,
            )
            return
        rows = shard.shape[0]
        received, handle = self._exchange("gather", shard)
        output[self.peer * rows : (self.peer + 1) * rows].copy_(received)
        handle.barrier(channel=1)
        output[self.rank * rows : (self.rank + 1) * rows].copy_(shard)

    def reduce_scatter_tensor(self, output: torch.Tensor, partial: torch.Tensor):
        if self._fused_available:
            local_buf, peer_buf, local_flags, peer_flags, local_gen, _ = (
                self._fused_slots["scatter"]
            )
            attn_tp_push_reduce_scatter(
                output,
                partial,
                local_buf,
                peer_buf,
                local_flags,
                peer_flags,
                local_gen,
                rank=self.rank,
                num_ctas=self.num_ctas,
                late_reader_cycles=self._late_reader_cycles,
            )
            return
        rows = output.shape[0]
        received, handle = self._exchange(
            "scatter", partial[self.peer * rows : (self.peer + 1) * rows]
        )
        torch.add(
            partial[self.rank * rows : (self.rank + 1) * rows], received, out=output
        )
        handle.barrier(channel=1)


def initialize_attn_tp_push_comm(*, hidden_size: int, uses_megamoe: bool) -> None:
    """Runs once per worker after distributed setup, on every rank of the group."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        in_one_nvlink_domain,
    )

    get_resources().attn_tp_push_comm = None
    if not uses_megamoe or not is_cuda():
        return
    parallel = get_parallel()
    group = parallel.attn_tp_group
    if group.world_size != 2 or parallel.attn_tp_size == parallel.tp_size:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    # The final NVLink query is rank-local. Agree before either rank enters init.
    nvlink_ok = in_one_nvlink_domain(group.cpu_group, device)
    if not _tp_min(group, int(nvlink_ok))[0]:
        logger.info(
            "Attention TP2 collectives keep NCCL: NVLink not confirmed on both ranks"
        )
        return
    try:
        get_resources().attn_tp_push_comm = _AttnTpPushComm(
            group=group,
            max_rows=_MAX_GATHERED_ROWS,
            hidden=hidden_size,
            device=device,
        )
    except _PushCommUnavailable as exc:
        logger.warning(
            "Attention TP2 symmetric-memory push comm init failed (%s); falling back to NCCL",
            exc,
        )
        return
    logger.info("Attention TP2 collectives use the symmetric-memory push comm")


def push_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor) -> bool:
    """Returns False when the rows are not ones the comm takes (caller uses NCCL)."""
    comm = get_resources().attn_tp_push_comm
    if comm is None or not comm.takes(output, input):
        return False
    comm.all_gather_into_tensor(output, input)
    return True


def push_reduce_scatter_tensor(output: torch.Tensor, input: torch.Tensor) -> bool:
    comm = get_resources().attn_tp_push_comm
    if comm is None or not comm.takes(input, output):
        return False
    comm.reduce_scatter_tensor(output, input)
    return True
