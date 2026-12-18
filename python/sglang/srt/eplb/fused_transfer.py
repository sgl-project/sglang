"""Opt-in grouped transfers for dense expert weights on CUDA."""

import hashlib
import logging

import torch
import torch.distributed as dist

from sglang.srt.eplb.fused_transfer_plan import plan

logger = logging.getLogger(__name__)


def _wire_format(tensors, capacity, device):
    """Return a rank-comparable format for plain dense rows or reject it."""
    if not 1 <= len(tensors) <= 8:
        return None
    spec = []
    for t in tensors:
        if (
            t.device != device
            or t.layout != torch.strided
            or t.ndim < 2
            or t.is_quantized
            or t.element_size() not in (1, 2, 4, 8)
            or t.shape[0] != capacity
            or t.data_ptr() % 16
            or t.stride(0) != t[0].numel()
            or not t[0].nbytes
            or t[0].nbytes % 4096
            or t.is_conj()
            or t.is_neg()
        ):
            return None
        # A dense transposed scale can travel in storage order only when
        # every peer has the same strides. Reject padding and internal overlap.
        span = 1
        for stride, size in sorted(zip(t.stride()[1:], t.shape[1:])):
            if size != 1:
                if stride != span:
                    return None
                span *= size
        spec.append((tuple(t.shape), t.stride(), t.dtype))
    return tuple(spec)


def _storage_rows(tensors):
    capacity = tensors[0].size(0)
    # The checked strides guarantee that each row is dense in storage order.
    return [
        t.as_strided((capacity, t.stride(0)), (t.stride(0), 1)).view(torch.int32)
        for t in tensors
    ]


def _indices(p, device):
    indices = torch.tensor(
        p.src + p.dst + p.incoming, dtype=torch.int64, pin_memory=True
    ).to(device, non_blocking=True)
    return indices.split((len(p.src), len(p.dst), len(p.incoming)))


def _run_layer(tensors, old, new, rank, ppn):
    from sglang.kernels.ops.moe.eplb_copy_rows import eplb_copy_rows

    capacity = tensors[0].size(0)
    p = plan(old, new, rank, capacity, ppn)
    rows = _storage_rows(tensors)
    width = sum(t.shape[1] for t in rows)
    device = tensors[0].device
    send = torch.empty((len(p.src), width), dtype=torch.int32, device=device)
    recv = torch.empty((sum(p.recv_counts), width), dtype=torch.int32, device=device)
    src, dst, back = _indices(p, device)
    eplb_copy_rows(rows, send, src, src, install=False)
    for request in _exchange(p, rank, send, recv):
        request.wait()
    eplb_copy_rows(rows, recv, dst, back, install=True)


def _exchange(p, rank, send, recv):
    ops = []
    a = b = 0
    for peer, (n, m) in enumerate(zip(p.send_counts, p.recv_counts)):
        if rank == peer:
            # TODO(yz-wqf): Keep retained experts in their original slots when
            # building the new layout to avoid these same-rank copies.
            if n:
                recv[b : b + m].copy_(send[a : a + n])
        else:
            if n:
                ops.append(dist.P2POp(dist.isend, send[a : a + n], peer))
            if m:
                ops.append(dist.P2POp(dist.irecv, recv[b : b + m], peer))
        a += n
        b += m
    return dist.batch_isend_irecv(ops) if ops else []


def _run_two_node(weights, old, new, layer_ids, rank, capacity, device):
    """Pipeline peer-packed EP16 layers over the NCCL world communicator.

    Each packed row contains all weights and scales. NCCL routes intra-node
    segments over NVLink and can use GPUDirect RDMA for the remote segments.
    Two buffer pairs let the next pack overlap the previous exchange.
    """
    from sglang.kernels.ops.moe.eplb_copy_rows import eplb_copy_rows

    layers = [i for i in layer_ids if not torch.equal(old[i], new[i])]
    if not layers:
        return True

    # One owner per expert bounds both directions by the local capacity.
    # A replica may fan out to many destinations, so in that case retain
    # the original exact-sized per-layer buffers.
    def permutation(layout):
        ordered = layout[layers].sort(dim=1).values
        return bool((ordered == torch.arange(layout.size(1))).all())

    if not (permutation(old) and permutation(new)):
        for i in layers:
            _run_layer(weights[i], old[i].tolist(), new[i].tolist(), rank, 8)
        return True

    width = sum(t.size(1) for t in _storage_rows(weights[layers[0]]))
    depth = min(2, len(layers))
    # Allocate before touching live weights. A rank with insufficient headroom
    # must take the same fallback as its peers, even if its local shape differs.
    failed = torch.zeros(1, dtype=torch.int32, device=device)
    try:
        workspace = torch.empty(
            (depth, 2 * capacity, width), dtype=torch.int32, device=device
        )
    except torch.cuda.OutOfMemoryError:
        failed.fill_(1)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        return False

    def install(requests, rows, recv, dst, back):
        for request in requests:
            request.wait()
        eplb_copy_rows(rows, recv, dst, back, install=True)

    pending = None
    for idx, layer in enumerate(layers):
        p = plan(old[layer].tolist(), new[layer].tolist(), rank, capacity, 8)
        rows = _storage_rows(weights[layer])
        buf = workspace[idx % depth]
        send = buf[: len(p.src)]
        recv = buf[capacity : capacity + sum(p.recv_counts)]
        src, dst, back = _indices(p, device)
        eplb_copy_rows(rows, send, src, src, install=False)
        work = _exchange(p, rank, send, recv)
        # Waiting on the current stream before slot reuse orders both the
        # install and the next pack without a host synchronization per layer.
        if pending is not None:
            install(*pending)
        pending = work, rows, recv, dst, back
    install(*pending)
    return True


def try_fused_transfer(
    weights, before, after, layer_ids, nnodes, rank, *, log_metrics=False
):
    """Return False only before transfers start, with all ranks taking the same path."""
    world = dist.get_world_size()
    if (
        dist.get_backend() != "nccl"
        or torch.version.hip is not None
        # EP16 uses two contiguous eight-GPU nodes. The peer planner prefers
        # local replicas and NCCL routes the remaining messages across hosts.
        or not (2 <= world <= 8 or (world == 16 and nnodes == 2))
        or nnodes < 1
        or world % nnodes
        or not layer_ids
    ):
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    old = before.physical_to_logical_map_cpu
    new = after.physical_to_logical_map_cpu
    capacity = before.num_local_physical_experts
    fmt = _wire_format(weights[layer_ids[0]], capacity, device)
    # Metrics can be enabled on just one rank. It must still join the vote.
    supported = (
        not log_metrics
        and rank == dist.get_rank()
        and before.ep_size == after.ep_size == world
        and old.shape == new.shape
        and old.shape[1] == world * capacity
        and fmt is not None
        and all(
            _wire_format(weights[i], capacity, device) == fmt for i in layer_ids[1:]
        )
    )
    # A packed peer buffer requires the same physical layout on both ends.
    # Decide collectively before the first layer. No fallback is possible
    # after any weight has moved.
    digest = hashlib.blake2b(digest_size=8)
    for x in (old, new):
        digest.update(x.numpy().tobytes())
    digest.update(str((list(layer_ids), nnodes)).encode())
    tag = int.from_bytes(digest.digest(), "little", signed=True)
    wire = int.from_bytes(
        hashlib.blake2b(str(fmt).encode(), digest_size=8).digest(),
        "little",
        signed=True,
    )
    local = torch.tensor([int(supported), tag, wire], dtype=torch.int64, device=device)
    group = local.new_empty(world * 3)
    dist.all_gather_into_tensor(group, local)
    rows = group.view(world, 3).cpu().tolist()
    if any(t != tag for _, t, _ in rows):
        raise RuntimeError("Ranks disagree on the expert migration layout")
    if not all(active and signature == wire for active, _, signature in rows):
        return False
    if world == 16:
        if not _run_two_node(weights, old, new, layer_ids, rank, capacity, device):
            return False
    else:
        for layer in layer_ids:
            _run_layer(
                weights[layer],
                old[layer].tolist(),
                new[layer].tolist(),
                rank,
                world // nnodes,
            )
    if rank == 0:
        logger.info("EPLB fused transfer for %d layers", len(layer_ids))
    # Order the caller's metadata update after all ranks installed the weights.
    dist.all_reduce(torch.ones(1, device=device))
    return True
