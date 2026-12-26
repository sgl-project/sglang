"""Gloo control votes and HCCL migration communication for Ascend EPLB."""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.environ import envs

# Per-peer warmup payload in bytes, independent of HCCL buffer capacity.
_EPLB_WARMUP_BYTES_PER_PEER = 4 << 20
# Scale and bias rows up to this size can share a P2P submission.
_SMALL_FIELD_BYTES = 64 * 1024


# Forward votes use a Gloo group separate from the background plan exchange.
class EplbControl:
    def __init__(self, group: dist.ProcessGroup, *, gather_votes: bool = False):
        self.group = group
        self.wait_seconds = 0.0
        # The forward thread owns votes and waits for each reduction to finish.
        self._vote_values = np.empty(8, dtype=np.int64)
        self._vote_flags = torch.from_numpy(self._vote_values)
        # For small single-host groups, collecting 64 bytes per rank at the
        # root costs fewer Gloo round trips than an all-reduce.
        self._gather_votes = gather_votes
        self._vote_rows = None
        if gather_votes and group.rank() == 0:
            self._rank_votes = np.empty(
                (group.size(), self._vote_values.size), dtype=np.int64
            )
            self._vote_rows = list(torch.from_numpy(self._rank_votes).unbind())

    def vote(
        self, epoch: int, phase: int, layer: int, ready: bool, error: bool
    ) -> tuple[bool, bool]:
        # MAX(x), MAX(-x) detects mismatched protocol positions on every rank.
        self._vote_values[:] = (
            epoch,
            -epoch,
            phase,
            -phase,
            layer,
            -layer,
            int(not ready),
            int(error),
        )
        start = time.perf_counter()
        if self._gather_votes:
            dist.gather(self._vote_flags, self._vote_rows, dst=0, group=self.group)
            if self._vote_rows is not None:
                self._rank_votes.max(axis=0, out=self._vote_values)
            # All ranks must observe the same result before checking for drift.
            dist.broadcast(self._vote_flags, src=0, group=self.group)
        else:
            dist.all_reduce(self._vote_flags, op=dist.ReduceOp.MAX, group=self.group)
        self.wait_seconds += time.perf_counter() - start
        (
            max_epoch,
            neg_min_epoch,
            max_phase,
            neg_min_phase,
            max_layer,
            neg_min_layer,
            any_unready,
            any_error,
        ) = self._vote_flags.tolist()
        if (
            max_epoch != -neg_min_epoch
            or max_phase != -neg_min_phase
            or max_layer != -neg_min_layer
        ):
            raise RuntimeError("EPLB ranks reached different protocol boundaries")
        return any_unready == 0, bool(any_error)

    def close(self) -> None:
        dist.destroy_process_group(self.group)


def _make_comm_rank_lookup(old_layout, new_layout, local_experts):
    """Index only experts gaining an owner. Local permutations need no P2P."""
    transfers = defaultdict(lambda: ([], []))
    residents = []
    for start in range(0, len(old_layout), local_experts):
        slots = slice(start, start + local_experts)
        old = set(old_layout[slots])
        residents.append(old)
        for expert in set(new_layout[slots]) - old:
            transfers[expert][1].append(start // local_experts)

    # The updater assigns destinations by rank order, including old owners
    # that lose their last replica in the new layout.
    for rank, old in enumerate(residents):
        for expert in old & transfers.keys():
            transfers[expert][0].append(rank)
    return transfers


def _prefer_exchange(comm_ranks, world_size):
    """Choose the same exchange on every rank, including idle ranks."""
    if len(comm_ranks) >= world_size:
        return True
    # A one-row rotation can skip a few ranks. Keep small swaps on the
    # regular updater unless a majority of ranks receive new rows.
    receivers = {rank for _, peers in comm_ranks.values() for rank in peers}
    return len(receivers) > world_size // 2


def _use_layer_batches(world_size: int, ranks_per_node: int) -> bool:
    return (
        world_size == ranks_per_node == 8
        and not envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.is_set()
    )


def _hccl_batch_size(
    world_size: int, ranks_per_node: int, physical_experts: int
) -> int:
    chunk = envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE
    if chunk.is_set():
        size = chunk.get()
        if size <= 0:
            raise ValueError("Async EPLB requires a positive P2P batch chunk size")
        return size

    # On Ascend 950 EP8, avoid serial HCCL submissions when the layer fits.
    if _use_layer_batches(world_size, ranks_per_node):
        from sglang.srt.hardware_backend.npu.utils import is_ascend_950

        if is_ascend_950():
            return physical_experts
    return chunk.get()


def _hccl_endpoint_rows(old_layout, new_layout, world_size, padded):
    ranks = np.arange(world_size)[:, None]
    owners = np.zeros((world_size, padded), dtype=bool)
    receivers = np.zeros_like(owners)
    owners[ranks, np.asarray(old_layout).reshape(world_size, -1)] = True
    receivers[ranks, np.asarray(new_layout).reshape(world_size, -1)] = True
    receivers &= ~owners

    # The updater splits each expert's destinations evenly among its old
    # owners, giving the remainder to the lowest owner ranks.
    quotient, remainder = np.divmod(
        receivers.sum(axis=0), owners.sum(axis=0).clip(min=1)
    )
    sends = owners * (quotient + (owners.cumsum(axis=0) <= remainder))
    return sends, receivers


# Ascend 950 AIV batch send/recv has a 64 KiB kernel argument limit.
# Leave headroom for fixed arguments in addition to the 32-byte operations.
_HCCL_BATCH_OP_LIMIT = 1536


def _hccl_batch_plan(
    old_layout,
    new_layout,
    num_logical,
    world_size,
    batch_size,
    num_fields,
    *,
    num_moving=None,
):
    """Derive identical batch boundaries on every rank without a collective."""
    local = len(old_layout) // world_size
    redundant = len(old_layout) - num_logical
    # A rank receives at most local rows. Each of its old experts can send
    # one row plus one for every extra replica in the target layout.
    if num_moving is None:
        num_moving = num_logical
    elif num_moving <= batch_size:
        # Only moving experts have P2P ops. Cover the full ID range in one
        # batch even when those few experts are far apart in the layout.
        batch_size = len(old_layout)
    max_rows = min(2 * local, batch_size, num_moving) + redundant
    if max_rows * num_fields > _HCCL_BATCH_OP_LIMIT:
        sends, receives = _hccl_endpoint_rows(
            old_layout, new_layout, world_size, num_logical
        )
        ops = (sends + receives) * num_fields
        # Split on global expert IDs, never on the local P2P list. A sparse
        # move can still fit in one batch even with many quantization fields.
        while True:
            starts = np.arange(0, num_logical, batch_size)
            if np.add.reduceat(ops, starts, axis=1).max() <= _HCCL_BATCH_OP_LIMIT:
                return None, batch_size
            if batch_size == 1:
                raise ValueError("A single expert exceeds the HCCL batch limit")
            batch_size = (batch_size + 1) // 2

    block_size = 4
    if batch_size % block_size or num_logical <= batch_size:
        return None, batch_size
    num_batches = (num_logical + batch_size - 1) // batch_size
    padded = num_batches * batch_size
    endpoint_rows = np.concatenate(
        _hccl_endpoint_rows(old_layout, new_layout, world_size, padded), axis=0
    )
    contiguous = endpoint_rows.reshape(-1, num_batches, batch_size).sum(axis=2)
    contiguous_cost = contiguous.max(axis=0).sum()
    if contiguous_cost == 0:
        return None, batch_size
    interleaved = endpoint_rows.reshape(
        -1, batch_size // block_size, num_batches, block_size
    ).sum(axis=(1, 3))

    # Require a substantial drop in busiest-endpoint rows to offset extra
    # submissions on lightly loaded ranks.
    if interleaved.max(axis=0).sum() * 3 > contiguous_cost * 2:
        return None, batch_size
    order = (
        np.arange(padded)
        .reshape(-1, num_batches, block_size)
        .transpose(1, 0, 2)
        .flatten()
        .tolist()
    )
    return order, batch_size


def _submit_hccl_batches(p2p_op_infos, expert_order, batch_size, work_handles):
    ops_by_expert = dict(p2p_op_infos)
    if not any(ops_by_expert.values()):
        return
    if batch_size >= len(expert_order):
        # In a single batch only the common per-peer order matters.
        expert_order = sorted(ops_by_expert)
    for start in range(0, len(expert_order), batch_size):
        batch_ops = [
            op
            for expert in expert_order[start : start + batch_size]
            for op in ops_by_expert.get(expert, ())
        ]
        if batch_ops:
            work = dist.batch_isend_irecv(batch_ops)
            work_handles.extend(work)
            for request in work:
                request.wait()


def _validate_migration_topology(group_size: int) -> None:
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    world_size = dist.get_world_size()
    # TP and WORLD must have the same members and rank numbering.
    if parallel.pp_size != 1 or not (
        parallel.tp_size == parallel.moe_ep_size == group_size == world_size
    ):
        raise ValueError(
            "NPU EPLB requires PP=1 and TP size = EP size = EPLB group size = "
            f"WORLD size; got PP={parallel.pp_size}, TP={parallel.tp_size}, "
            f"EP={parallel.moe_ep_size}, EPLB group={group_size}, WORLD={world_size}."
        )


def prewarm_eplb_communication() -> None:
    """Warm the migration communicator before KV sizing."""
    from sglang.srt.runtime_context import get_exec, get_parallel

    # The async runtime warms its dedicated group after weight loading.
    if get_exec().moe.eplb_async_rebalance:
        return
    group = get_parallel().tp_group.device_group
    world_size = dist.get_world_size(group)
    _validate_migration_topology(world_size)
    if world_size == 1:
        return
    buffers = _allocate_migration_warmup_buffers(world_size)
    _warm_migration_group(group, *buffers)
    del buffers
    torch.npu.empty_cache()


def _allocate_migration_warmup_buffers(
    world_size: int,
    staging: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Warmup drains before the first migration. Borrow one dense byte field,
    # keeping the send and every peer's receive range disjoint.
    size = _EPLB_WARMUP_BYTES_PER_PEER
    for field in staging or ():
        if (
            field.dtype == torch.uint8
            and field.is_contiguous()
            and field.storage_offset() == 0
            and field.numel() >= world_size * size
        ):
            rows = field.view(-1)[: world_size * size].view(world_size, size)
            return rows[0], rows[1:]
    send = torch.empty(size, dtype=torch.uint8, device="npu")
    recv = torch.empty(
        (world_size - 1, send.numel()), dtype=send.dtype, device=send.device
    )
    return send, recv


def _warm_migration_group(
    group: dist.ProcessGroup, send: torch.Tensor, recv: torch.Tensor
) -> None:
    ops = []
    rank = dist.get_rank()
    world_size = dist.get_world_size(group)
    for slot, peer in enumerate(p for p in range(world_size) if p != rank):
        ops.extend(
            [
                dist.P2POp(dist.isend, send, peer, group=group),
                dist.P2POp(dist.irecv, recv[slot], peer, group=group),
            ]
        )
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    dist.all_reduce(send.view(torch.int32), group=group)
    torch.npu.synchronize()
