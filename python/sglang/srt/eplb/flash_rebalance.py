"""FlashRebalance: fused, peer-grouped, pipelined expert weight transfers on CUDA."""

import hashlib
import importlib.util
import logging

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.eplb.flash_rebalance_plan import build_rebalance_plan

__all__ = ["try_flash_rebalance"]

logger = logging.getLogger(__name__)


_MAX_COMPONENTS = 16
_MAX_LOCALITY_DOMAINS = 8


def _is_dense_row_tensor(t, capacity, device):
    if (
        capacity <= 0
        or t.device != device
        or t.layout != torch.strided
        or t.ndim < 1
        or t.is_quantized
        or t.element_size() not in (1, 2, 4, 8)
        or t.shape[0] != capacity
        or t.data_ptr() % 4
        or t.stride(0) != t[0].numel()
        or not t[0].nbytes
        or t[0].nbytes % 4
        or t.is_conj()
        or t.is_neg()
    ):
        return False
    # A dense transposed scale can travel in storage order only when
    # every peer has the same strides. Reject padding and internal overlap.
    span = 1
    for stride, size in sorted(zip(t.stride()[1:], t.shape[1:])):
        if size != 1:
            if stride != span:
                return False
            span *= size
    return True


def _expand_components(tensors, capacity, device):
    """Expand dense or domain-localized tensors into disjoint dense views."""
    if capacity <= 0 or not tensors:
        return None
    components = []
    for t in tensors:
        if _is_dense_row_tensor(t, capacity, device):
            components.append(t)
            continue
        # Support domain-localized expert weights (shape (E, D, ...), e.g.
        # weights localized across locality domains) where each bank t[:, d] is
        # dense and separated by >= E * stride(0).
        if (
            t.device == device
            and t.layout == torch.strided
            and t.ndim >= 3
            and not t.is_quantized
            and t.shape[0] == capacity
            and 1 <= t.shape[1] <= _MAX_LOCALITY_DOMAINS
            and t.stride(0) > 0
            and t.stride(1) >= capacity * t.stride(0)
            and not t.is_conj()
            and not t.is_neg()
        ):
            banks = [t.select(1, d) for d in range(t.shape[1])]
            if all(_is_dense_row_tensor(b, capacity, device) for b in banks):
                components.extend(banks)
                continue
        return None
    if not 1 <= len(components) <= _MAX_COMPONENTS:
        return None
    # Reject aliased or overlapping component storage so install cannot race.
    spans = sorted(
        (c.data_ptr(), c.data_ptr() + capacity * c[0].nbytes) for c in components
    )
    for (_, prev_end), (cur_start, _) in zip(spans, spans[1:]):
        if cur_start < prev_end:
            return None
    return components


def _wire_format(tensors, capacity, device):
    """Return a rank-comparable format for plain or domain-localized dense rows."""
    components = _expand_components(tensors, capacity, device)
    if components is None:
        return None
    return tuple((tuple(c.shape), c.stride(), c.dtype) for c in components)


def _storage_rows(tensors):
    capacity = tensors[0].size(0)
    device = tensors[0].device
    components = _expand_components(tensors, capacity, device)
    assert components is not None
    # The checked strides guarantee that each row is dense in storage order.
    return [
        c.as_strided(
            (capacity, c.stride(0)), (c.stride(0), 1), c.storage_offset()
        ).view(torch.int32)
        for c in components
    ]


def _indices(p, device):
    indices = torch.tensor(
        p.src + p.dst + p.incoming, dtype=torch.int64, pin_memory=True
    ).to(device, non_blocking=True)
    return indices.split((len(p.src), len(p.dst), len(p.incoming)))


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


def _run_chunk(weights, old, new, layer_ids, rank, ppn, ready, *, changed=None):
    """Reserve staging for the entire chunk before installing any layer."""
    from sglang.kernels.ops.moe.eplb_copy_rows import (
        eplb_copy_rows,
        packed_row_width,
    )

    if changed is None:
        changed = [
            (i, old[i].tolist(), new[i].tolist())
            for i in layer_ids
            if not torch.equal(old[i], new[i])
        ]
    if not changed:
        return True

    layers = [layer for layer, _, _ in changed]
    capacity = weights[layers[0]][0].size(0)
    world = old.size(1) // capacity
    # Pipeline multi-node chunks with two staging buffers so the next layer's
    # pack overlaps the previous exchange. Fall back to depth=1 collectively if
    # depth=2 OOMs on any rank.
    pipeline = world > ppn and len(layers) > 1
    plans = [
        build_rebalance_plan(old_row, new_row, rank, capacity, ppn)
        for _, old_row, new_row in changed
    ]
    max_rows = max(len(p.src) + sum(p.recv_counts) for p in plans)
    width = packed_row_width(_storage_rows(weights[layers[0]]))
    workspace = None
    indices = None
    depth = 1
    depths = (2, 1) if pipeline else (1,)
    for attempt, candidate_depth in enumerate(depths):
        workspace = None
        if attempt > 0:
            ready.fill_(1)
        try:
            if indices is None:
                indices = [_indices(p, ready.device) for p in plans]
            workspace = torch.empty(
                (candidate_depth, max_rows, width),
                dtype=torch.int32,
                device=ready.device,
            )
        except torch.cuda.OutOfMemoryError:
            ready.zero_()
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        if ready.item():
            depth = candidate_depth
            pipeline = depth == 2
            break
    else:
        return False

    def install(requests, rows, recv, dst, back):
        for request in requests:
            request.wait()
        eplb_copy_rows(rows, recv, dst, back, install=True)

    pending = None
    for idx, layer in enumerate(layers):
        p = plans[idx]
        rows = _storage_rows(weights[layer])
        buf = workspace[idx % depth]
        send = buf[: len(p.src)]
        recv = buf[len(p.src) : len(p.src) + sum(p.recv_counts)]
        src, dst, back = indices[idx]
        eplb_copy_rows(rows, send, src, src, install=False)
        work = _exchange(p, rank, send, recv)
        if not pipeline:
            install(work, rows, recv, dst, back)
            continue
        # The second buffer lets the next pack overlap the previous exchange.
        if pending is not None:
            install(*pending)
        pending = work, rows, recv, dst, back
    if pending is not None:
        install(*pending)
    return True


def _is_supported_runtime(nnodes, layer_ids):
    """Detect whether the current hardware, backend, and topology support fused transfer."""
    if (
        not layer_ids
        or nnodes < 1
        or not dist.is_available()
        or not dist.is_initialized()
        or dist.get_backend() != "nccl"
        or not torch.cuda.is_available()
        or torch.version.hip is not None
        or importlib.util.find_spec("triton") is None
    ):
        return False
    world = dist.get_world_size()
    return world >= 2 and world % nnodes == 0


def _changed_layer_maps(old, new, layer_ids):
    """Convert changed layer maps once; return None if any target expert has no source."""
    changed = []
    for layer_id in layer_ids:
        if torch.equal(old[layer_id], new[layer_id]):
            continue
        old_row = old[layer_id].tolist()
        new_row = new[layer_id].tolist()
        if not set(new_row).issubset(old_row):
            return None
        changed.append((layer_id, old_row, new_row))
    return changed


def _validate_transfer(
    weights,
    before,
    after,
    layer_ids,
    nnodes,
    rank,
    *,
    enabled,
    log_metrics,
    max_layers_per_batch=None,
):
    if not _is_supported_runtime(nnodes, layer_ids):
        return None
    world = dist.get_world_size()
    # Skip the WORLD collective when EP spans only a subset of WORLD (e.g. PP > 1),
    # because different pipeline stages pass stage-local layer IDs.
    if before.ep_size != world or after.ep_size != world:
        return None
    device = torch.device("cuda", torch.cuda.current_device())
    old = before.physical_to_logical_map_cpu
    new = after.physical_to_logical_map_cpu
    capacity = before.num_local_physical_experts
    fmt = _wire_format(weights[layer_ids[0]], capacity, device)
    # Opt-out flags, explicit P2P chunk limits, and metrics may differ per rank,
    # so every rank still joins the collective vote before deciding to fall back.
    local_ok = (
        enabled
        and not log_metrics
        and not envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.is_set()
        and rank == dist.get_rank()
        and old.shape == new.shape
        and old.shape[1] == world * capacity
        and fmt is not None
        and all(
            _wire_format(weights[i], capacity, device) == fmt for i in layer_ids[1:]
        )
    )
    changed = _changed_layer_maps(old, new, layer_ids) if local_ok else None
    supported = local_ok and changed is not None
    # A packed peer buffer requires the same physical layout on both ends.
    # Decide collectively before the first layer. No fallback is possible
    # after any weight has moved.
    digest = hashlib.blake2b(digest_size=8)
    for x in (old, new):
        digest.update(x.numpy().tobytes())
    digest.update(str((list(layer_ids), nnodes, max_layers_per_batch)).encode())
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
        return None
    # Reuse the eligibility bit so neither vote needs a fresh CUDA allocation.
    return local[:1], fmt, changed


def try_flash_rebalance(
    weights,
    before,
    after,
    layer_ids,
    nnodes,
    rank,
    *,
    log_metrics=False,
    enabled=True,
):
    """Return False only before transfers start, with all ranks taking the same path."""
    agreed = _validate_transfer(
        weights,
        before,
        after,
        layer_ids,
        nnodes,
        rank,
        enabled=enabled,
        log_metrics=log_metrics,
    )
    if agreed is None:
        return False
    ready, _, changed = agreed
    world = dist.get_world_size()
    old = before.physical_to_logical_map_cpu
    new = after.physical_to_logical_map_cpu
    if not _run_chunk(
        weights, old, new, layer_ids, rank, world // nnodes, ready, changed=changed
    ):
        return False
    if rank == 0:
        logger.info("FlashRebalance: EPLB fused transfer for %d layers", len(layer_ids))
    # Order the caller's metadata update after all ranks installed the weights.
    dist.all_reduce(ready)
    return True
