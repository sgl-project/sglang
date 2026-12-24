"""Online swap execution for DP attention during decode or dedicated prefill.

All distributed calls run on the forwarding thread in a fixed order. Only
local CPU planning runs on a worker. Each yield is a globally counted
forward. Never branch on rank-local stream readiness or number of requests.
"""

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.eplb.covariance import (
    plan_placement,
    plan_placement_from_gram,
    plan_swaps,
    transfer_groups,
)
from sglang.srt.eplb.covariance_transfer import (
    SymmMemPackedCommunicator,
    plan_all_packed_transfers,
    source_slots_for_dst,
)

logger = logging.getLogger(__name__)
MAX_SWAPS = 4
PLAN_LEAD = 3
_SWAP_WARMED = False


def _prewarm_swap_experts():
    global _SWAP_WARMED
    if _SWAP_WARMED:
        return
    from sglang.srt.eplb.covariance_swap import swap_experts

    swap_experts(
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((4, 2), dtype=np.float32),
        np.array([0, 0, 1, 1], dtype=np.int64),
        np.ones(4, dtype=np.bool_),
        1,
        -1e-7,
    )
    _SWAP_WARMED = True


def _old_slots_for_layers(layer_ids, old_map_np, new_map_np):
    """Build ``[len(layer_ids), E]`` gather indices mapping new slots to old slots."""
    perms = []
    num_experts = old_map_np.shape[1]
    for lid in layer_ids:
        old_row = old_map_np[lid]
        new_row = new_map_np[lid]
        perm = np.arange(num_experts, dtype=np.int64)
        dst = np.flatnonzero(old_row != new_row)
        if dst.size:
            perm[dst] = source_slots_for_dst(old_row, new_row, dst)
        perms.append(perm)
    return torch.from_numpy(np.stack(perms))


_ERROR = -2


def _to_host(x):
    if not x.is_cuda:
        return x
    host = torch.empty_like(x, device="cpu", pin_memory=True)
    host.copy_(x, non_blocking=True)
    return host


def _count_stats(counts, rank, world):
    """Agree on one lossless transport, even with mixed recording paths."""
    by_owner = counts.unflatten(-1, (world, -1))
    maxima = by_owner.amax(dim=(0, 1, 3))
    peak = maxima.amax()
    maxima[rank] = 0
    # Reject negative counts. A single cross-owner contribution means we
    # need SUM, even if every other rank used in-kernel receive counters.
    stats = torch.stack(((counts.amin() < 0).int(), peak, maxima.amax()))
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    return _to_host(stats)


def _shard_gram_gpu(shard, world, block_m):
    """Compute per-layer normalized Gram matrices ``[n, E, E]`` on GPU via bmm."""
    x = shard.float()
    if block_m:
        x = torch.where(shard > 0, 1.0 + torch.ceil(x / block_m), 0.0)
    step_tot = x.sum(dim=-1)  # [n, steps]
    active = (step_tot > 0).sum(dim=-1).to(torch.int32)  # [n]
    layer_tot = step_tot.sum(dim=-1).clamp_min_(1.0)  # [n]
    x.mul_(torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
    gram = torch.bmm(x.transpose(1, 2), x)
    gram.mul_((float(world * world) / layer_tot)[:, None, None])
    gram = 0.5 * (gram + gram.transpose(1, 2))
    return gram, active


def _shard_counts(counts, rank, world, stats, *, gpu_gram_block_m=None):
    """Route complete layers to planners before computing any GEMM tiles."""
    negative, peak, foreign = stats.tolist()
    if negative:
        raise ValueError("Negative physical count")
    layers, steps, experts = counts.shape
    n = (layers + world - 1) // world
    if not foreign:
        # MegaMoE fp8xfp4 and low-latency DeepEP can count after dispatch.
        # Each source already holds the final counts of its own columns.
        # Exchange an [owner, layer] grid without sending any zero padding
        # for the other owners. Use bytes so NCCL need not support int16.
        capacity = experts // world
        counts = counts.narrow(2, rank * capacity, capacity)
        if peak <= 32767:
            counts = counts.to(torch.int16)
    elif experts % 2 == 0 and peak <= 32767 // world:
        # SUM cannot carry into the adjacent lane or overflow signed int32.
        counts = counts.to(torch.int16).view(torch.int32)
    if n * world != layers:
        counts = torch.nn.functional.pad(counts, (0, 0, 0, 0, 0, n * world - layers))
    if not foreign:
        counts = counts.contiguous()
        received = torch.empty_like(counts)
        dist.all_to_all_single(received.view(torch.uint8), counts.view(torch.uint8))
        shard = (
            received.view(world, n, steps, capacity)
            .permute(1, 2, 0, 3)
            .reshape(n, steps, experts)
        )
        phase = "owner_exchange"
    else:
        shard = counts.new_empty((n, steps, counts.size(-1)))
        dist.reduce_scatter_tensor(shard, counts)
        if shard.size(-1) != experts:
            shard = shard.view(torch.int16)
        phase = "reduce_scatter"
    if gpu_gram_block_m is not None and counts.is_cuda:
        gram, active = _shard_gram_gpu(shard, world, gpu_gram_block_m)
        host = (_to_host(gram), _to_host(active))
        ready = torch.cuda.current_stream().record_event()
        return host, ready, phase + "_bmm", counts.nbytes
    host = _to_host(shard)
    ready = torch.cuda.current_stream().record_event() if counts.is_cuda else None
    return host, ready, phase, counts.nbytes


def _plan(
    host,
    ready,
    rank,
    world,
    block_m,
    interval,
    payback,
    metadata,
    weights,
    recent,
    ranks_per_node,
    cross_node_cost,
    transfer="auto",
    routed_layers=None,
    max_plan_layer=None,
):
    if ready is not None:
        ready.synchronize()
    start = perf_counter()
    signature = _signature(metadata, weights, world, transfer, routed_layers)
    rows = metadata.physical_to_logical_map_cpu.numpy()
    num_experts = rows.shape[1]
    precomputed = isinstance(host, tuple)
    n_shard = len(host[0]) if precomputed else len(host)
    layouts = rows[rank * n_shard : (rank + 1) * n_shard]
    result = torch.full((n_shard, num_experts), -1, dtype=torch.int32)
    if precomputed:
        grams_np = host[0].numpy()
        active_np = host[1].numpy()
        for i in range(len(layouts)):
            old_row = layouts[i]
            result[i] = torch.from_numpy(old_row.astype(np.int32, copy=False))
            layer_id = rank * n_shard + i
            if layer_id not in weights:
                if active_np[i] > 0:
                    raise ValueError("Unexpected routing counts for a dense layer")
                continue
            if max_plan_layer is not None and layer_id >= max_plan_layer:
                continue
            new_row = plan_placement_from_gram(
                grams_np[i], float(active_np[i]), world, old_row
            )
            if new_row is not None:
                result[i] = torch.from_numpy(new_row.astype(np.int32, copy=False))
        return result, perf_counter() - start, signature
    for i, layer in enumerate(host.numpy()[: len(layouts)]):
        old_row = layouts[i]
        result[i] = torch.from_numpy(old_row.astype(np.int32, copy=False))
        layer_id = rank * n_shard + i
        if layer_id not in weights:
            if layer.any():
                raise ValueError("Unexpected routing counts for a dense layer")
            continue
        if max_plan_layer is not None and layer_id >= max_plan_layer:
            continue
        if payback == 0 and cross_node_cost == 0:
            new_row = plan_placement(
                layer,
                world,
                block_m,
                old_row,
                recent=recent,
            )
            if new_row is not None:
                result[i] = torch.from_numpy(new_row.astype(np.int32, copy=False))
        else:
            pairs = plan_swaps(
                layer,
                world,
                block_m,
                interval,
                MAX_SWAPS,
                payback,
                old_row,
                recent=recent,
                ranks_per_node=ranks_per_node,
                cross_node_cost=cross_node_cost,
            )
            if pairs:
                new_row = old_row.copy()
                for a, b in pairs:
                    new_row[a], new_row[b] = new_row[b], new_row[a]
                result[i] = torch.from_numpy(new_row.astype(np.int32, copy=False))
    return result, perf_counter() - start, signature


def _signature(metadata, weights, world, transfer="auto", routed_layers=None):
    """Reject inconsistent layouts or incompatible split sizes before P2P."""
    capacity = metadata.num_local_physical_experts
    rows = metadata.physical_to_logical_map_cpu
    if world != metadata.ep_size or any(
        not torch.equal(row.unique(), torch.arange(metadata.num_logical_experts))
        for row in rows
    ):
        raise ValueError("Expected all logical experts in physical_to_logical_map")
    digest = hashlib.blake2b(rows.numpy().tobytes(), digest_size=8)
    if transfer != "default":
        # Peers must agree on the protocol and the raw order of dense scales.
        digest.update(transfer.encode())
    # Global layer IDs can include dense layers between routed layers.
    if routed_layers is None:
        routed_layers = sorted(weights)
    if set(weights) != set(routed_layers):
        raise ValueError("Routed layer IDs do not match the model configuration")
    for layer in routed_layers:
        digest.update(layer.to_bytes(4, "little"))
        tensors = weights[layer]
        if not tensors or any(
            t.shape[0] != capacity
            or t.device != metadata.physical_to_logical_map.device
            for t in tensors
        ):
            raise ValueError(f"Invalid routed weights at layer {layer}")
        if transfer != "default":
            digest.update(str([t.stride()[1:] for t in tensors]).encode())
        digest.update(str([(t.shape, t.dtype) for t in tensors]).encode())
    return int.from_bytes(digest.digest(), "little", signed=True)


def _plan_message(future, metadata, world):
    try:
        local, elapsed, signature = future.result()
    except Exception:
        # Participate in the same collective even on a local planner error.
        logger.exception("Cov-EPLB preflight failed")
        num_experts = metadata.physical_to_logical_map_cpu.shape[1]
        local = torch.full(
            ((metadata.num_layers + world - 1) // world, num_experts),
            _ERROR,
            dtype=torch.int32,
        )
        elapsed, signature = 0, 0
    message = torch.cat(
        [
            torch.tensor([signature], dtype=torch.int64).view(torch.int32),
            local.flatten(),
        ]
    )
    return message, elapsed


def _read_plan(gathered, metadata, world):
    gathered = gathered.view(world, -1)
    if (gathered[:, 2] == _ERROR).any() or (gathered[:, :2] != gathered[0, :2]).any():
        raise RuntimeError(
            "Cov-EPLB planning failed or ranks disagree on layout/weights"
        )
    old_map = metadata.physical_to_logical_map_cpu
    num_experts = old_map.shape[1]
    new_map = gathered[:, 2:].reshape(-1, num_experts)[: metadata.num_layers]
    changed = [
        i
        for i in range(metadata.num_layers)
        if not torch.equal(new_map[i], old_map[i].to(new_map.dtype))
    ]
    return new_map, changed


def _transfer_layout(ids, plan, weights, capacity, rank, world):
    """Legacy symmetric swap layout helper retained for unit tests."""
    peers = [[] for _ in range(world)]
    for layer in ids:
        for a, b in plan[layer]:
            if b // capacity == rank:
                a, b = b, a
            if a // capacity == rank:
                peers[b // capacity].extend(t[a % capacity] for t in weights[layer])
    sizes = [0] * world
    slices = []
    offset = 0
    for peer, tensors in enumerate(peers):
        for tensor in tensors:
            size = (tensor.nbytes + 15) // 16 * 16
            slices.append((tensor, offset))
            sizes[peer] += size
            offset += size
    return sizes, slices


def _perm_transfer_layout(ids, old_map, new_map, weights, capacity, rank, world):
    """Compute send/recv byte layouts for an arbitrary single-replica permutation.

    Both sides iterate layers and destination slots in identical order so no
    size exchange is needed even for asymmetric multi-rank cycles.
    """
    send_peers = [[] for _ in range(world)]
    recv_peers = [[] for _ in range(world)]
    for layer in ids:
        old_row = old_map[layer]
        new_row = new_map[layer]
        dst = np.flatnonzero(old_row != new_row)
        if not dst.size:
            continue
        src = source_slots_for_dst(old_row, new_row, dst)
        for s_slot, d_slot in zip(src.tolist(), dst.tolist()):
            src_rank, src_local = divmod(s_slot, capacity)
            dst_rank, dst_local = divmod(d_slot, capacity)
            if src_rank == rank:
                send_peers[dst_rank].extend(t[src_local] for t in weights[layer])
            if dst_rank == rank:
                recv_peers[src_rank].extend(t[dst_local] for t in weights[layer])

    def _pack_meta(peers):
        sizes = [0] * world
        slices = []
        offset = 0
        for peer, tensors in enumerate(peers):
            for tensor in tensors:
                size = (tensor.nbytes + 15) // 16 * 16
                slices.append((tensor, offset))
                sizes[peer] += size
                offset += size
        return sizes, slices

    send_sizes, send_slices = _pack_meta(send_peers)
    recv_sizes, recv_slices = _pack_meta(recv_peers)
    return send_sizes, send_slices, recv_sizes, recv_slices


def _packed_view(buffer, pos, tensor):
    return buffer.narrow(0, pos, tensor.nbytes).view(tensor.dtype).view(tensor.shape)


def _wire_views(slices, buf):
    # Use raw bytes for contiguous matrices and dense transposed scales.
    # Never flatten across padding in a non-dense tensor.
    local, wire, fallback = [], [], []
    for tensor, pos in slices:
        if not tensor.is_contiguous():
            if tensor.ndim != 2 or tensor.stride() != (1, tensor.size(0)):
                fallback.append((tensor, pos))
                continue
            tensor = tensor.t()
        local.append(tensor.view(-1).view(torch.uint8))
        wire.append(buf.narrow(0, pos, tensor.nbytes))
    return local, wire, fallback


def _post_peers(recv, send, recv_sizes, send_sizes):
    ops = []
    send_off = 0
    recv_off = 0
    for peer, (s_sz, r_sz) in enumerate(zip(send_sizes, recv_sizes)):
        if s_sz:
            ops.append(dist.P2POp(dist.isend, send.narrow(0, send_off, s_sz), peer))
            send_off += s_sz
        if r_sz:
            ops.append(dist.P2POp(dist.irecv, recv.narrow(0, recv_off, r_sz), peer))
            recv_off += r_sz
    return dist.batch_isend_irecv(ops) if ops else []


def _perm_layer_groups(changed_layers, old_map, new_map, world, capacity, chunk):
    """Group changed layers for NCCL fallback transfers."""
    # Represent each changed layer by its (src, dst) pairs for transfer_groups
    # when every move is a disjoint swap; otherwise fall back to chunked order.
    if chunk is not None and chunk == 1:
        return [[lid] for lid in changed_layers]
    pseudo_plan = {}
    for lid in changed_layers:
        dst = np.flatnonzero(old_map[lid] != new_map[lid])
        src = source_slots_for_dst(old_map[lid], new_map[lid], dst)
        pseudo_plan[lid] = list(zip(src.tolist(), dst.tolist()))
    return transfer_groups(pseudo_plan, world, capacity, chunk)


class CovarianceRuntime:
    @classmethod
    def from_config(cls, model_config, moe, parallel):
        from sglang.srt.configs.moe_model_registry import model_supports_deepep_v2
        from sglang.srt.runtime_context import get_disagg, get_exec
        from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

        role = get_disagg()
        prefill = moe.moe_a2a_backend == "deepep_v2"
        routed_layers = None
        if prefill:
            if not (
                role.disaggregation_mode == "prefill"
                and not role.enable_pd_role_switch
                and model_supports_deepep_v2(model_config.hf_config)
                and parallel.nnodes == 2
                and (parallel.attn_dp_size, parallel.attn_tp_size) in ((2, 8), (8, 2))
                and parallel.tp_size == 16
            ):
                raise ValueError(
                    "Cov-EPLB requires a registered DeepEP v2 model on a dedicated "
                    "two-node prefill worker with DP2 x TP8 or DP8 x TP2 and EP16"
                )
            config = model_config.hf_text_config
            first = getattr(config, "first_k_dense_replace", None)
            freq = getattr(config, "moe_layer_freq", None)
            if not (
                isinstance(first, int)
                and 0 <= first < config.num_hidden_layers
                and isinstance(freq, int)
                and freq > 0
            ):
                raise ValueError("Cov-EPLB requires a valid routed layer schedule")
            routed_layers = tuple(
                i for i in range(first, config.num_hidden_layers) if i % freq == 0
            )
            if not routed_layers:
                raise ValueError("Cov-EPLB requires at least one routed layer")
        elif not (
            model_config.hf_config.model_type in ("deepseek_v41", "inkling_mm_model")
            and moe.moe_a2a_backend in ("megamoe", "deepep", "none")
            and parallel.attn_dp_size in (1, parallel.tp_size)
        ):
            raise ValueError(
                "Cov-EPLB requires DeepEP v2 prefill, DeepSeek V4.1, or Inkling "
                "with MegaMoE/DeepEP/none and DP=1 or TP=DP"
            )
        if not (
            moe.eplb_rebalance_num_iterations > 0
            and (
                moe.ep_dispatch_algorithm == "static"
                or (
                    moe.moe_a2a_backend == "none"
                    and moe.ep_dispatch_algorithm == "dynamic"
                )
            )
            and moe.expert_distribution_recorder_mode == "stat"
            and moe.expert_distribution_recorder_buffer_size > 0
            and not envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
            and moe.elastic_ep_backend is None
            and parallel.tp_size == parallel.moe_ep_size == dist.get_world_size()
            and parallel.moe_ep_rank == dist.get_rank()
        ):
            raise ValueError(
                "Cov-EPLB requires static dispatch, a bounded stat recorder, "
                "TP=EP=WORLD with scheduler all-gather and no elasticity"
            )
        assert_weight_cache_inactive("moving experts")
        block_m = envs.SGLANG_EPLB_COV_BLOCK_M.get()
        if block_m < 0:
            raise ValueError("SGLANG_EPLB_COV_BLOCK_M must be non-negative")
        if block_m == 0:
            if prefill or model_config.hf_config.model_type == "inkling_mm_model":
                block_m = 128
            elif moe.moe_a2a_backend == "megamoe":
                block_m = 16
            else:
                block_m = 32
        # Without all-to-all scatter before routing (moe_a2a_backend == "none"),
        # every TP rank records the full batch, so reduced counts are attn_tp_size×.
        count_scale = (
            parallel.attn_tp_size
            if (moe.moe_a2a_backend == "none" and parallel.attn_tp_size > 1)
            else 1
        )
        max_plan_layer = None
        if (
            role.disaggregation_mode == "prefill"
            and model_config.hf_config.model_type == "deepseek_v41"
            and getattr(get_exec().features, "enable_decoder_swa_bounded_replay", False)
        ):
            kv_sources = getattr(
                model_config.hf_text_config, "kv_source_layer_ids", None
            )
            if kv_sources:
                max_plan_layer = max(kv_sources)
        cross_node_cost = envs.SGLANG_EPLB_COV_CROSS_NODE_COST.get()
        if cross_node_cost and (
            parallel.nnodes < 1 or parallel.tp_size % parallel.nnodes
        ):
            raise ValueError("Cross-node costs require equally sized nodes")
        include_prefill = not prefill and (
            envs.SGLANG_EPLB_COV_INCLUDE_PREFILL.get() or parallel.attn_dp_size == 1
        )
        return cls(
            moe.eplb_rebalance_num_iterations,
            0 if moe.eplb_algorithm == "covariance_token" else block_m,
            envs.SGLANG_EPLB_COV_PAYBACK.get(),
            moe.eplb_rebalance_layers_per_chunk,
            recent=moe.eplb_algorithm == "covariance_recent",
            ranks_per_node=parallel.tp_size // parallel.nnodes
            if cross_node_cost or prefill
            else None,
            cross_node_cost=cross_node_cost,
            transfer=envs.SGLANG_EPLB_COV_TRANSFER.get(),
            prefill=prefill,
            include_prefill=include_prefill,
            routed_layers=routed_layers,
            count_scale=count_scale,
            max_plan_layer=max_plan_layer,
        )

    def __init__(
        self,
        interval,
        block_m,
        payback,
        chunk,
        *,
        recent=False,
        ranks_per_node=None,
        cross_node_cost=0,
        transfer="auto",
        prefill=False,
        include_prefill=False,
        routed_layers=None,
        count_scale=1,
        max_plan_layer=None,
    ):
        self.prefill = prefill
        self.include_prefill = include_prefill
        self.routed_layers = routed_layers
        self.count_scale = count_scale
        self.max_plan_layer = max_plan_layer
        if transfer not in ("auto", "symm_mem", "default", "batched", "peer"):
            raise ValueError(f"Unknown Cov-EPLB transfer mode {transfer!r}")
        self.transfer = transfer
        self.recent = recent
        if cross_node_cost < 0 or (
            cross_node_cost and (not ranks_per_node or ranks_per_node < 1)
        ):
            raise ValueError("Invalid cross-node transport configuration")
        self.ranks_per_node = ranks_per_node
        self.cross_node_cost = cross_node_cost
        if payback < 0 or (chunk is not None and chunk < 1):
            raise ValueError("Expected non-negative payback and positive chunk size")
        self.interval, self.block_m, self.payback, self.chunk = (
            interval,
            block_m,
            payback,
            chunk,
        )
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cov-eplb")
        self.stream = None
        self.pending = []
        self._symm_comm = None
        self._symm_checked = False
        _prewarm_swap_experts()

    def _get_symm_comm(self, weights, device):
        if device.type != "cuda" or self.transfer not in ("auto", "symm_mem"):
            return None
        if not self._symm_checked:
            self._symm_checked = True
            self._symm_comm = SymmMemPackedCommunicator.try_create(
                weights, self.routed_layers
            )
            if self.transfer == "symm_mem" and self._symm_comm is None:
                raise RuntimeError(
                    "SGLANG_EPLB_COV_TRANSFER=symm_mem requested, "
                    "but SymmMem Copy-Engine communicator could not initialize"
                )
        return self._symm_comm

    def _stamp(self, device):
        if device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return perf_counter()

    def report_ready(self):
        # Resolve timings lazily. Logging must not synchronize the device.
        while self.pending:
            phase, begin, end, nbytes = self.pending[0]
            if self.stream is not None:
                if not end.query():
                    break
                ms = begin.elapsed_time(end)
            else:
                ms = (end - begin) * 1000
            logger.info("Cov-EPLB %s ms=%.3f local_bytes=%d", phase, ms, nbytes)
            self.pending.pop(0)

    def _side(self, device):
        if device.type != "cuda":
            return nullcontext()
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        return torch.cuda.stream(self.stream)

    def rebalance(self, recorder, metadata, weights):
        rank, world = dist.get_rank(), dist.get_world_size()
        device = metadata.physical_to_logical_map.device
        self.report_ready()
        start = self._stamp(device)
        counts = recorder.snapshot_physical_counts()
        self.pending.append(("snapshot", start, self._stamp(device), counts.nbytes))
        with self._side(device):
            if counts.is_cuda:
                counts.record_stream(self.stream)
            start = self._stamp(device)
            stats = _count_stats(counts, rank, world)
            done = self._stamp(device)
            self.pending.append(("count_stats", start, done, stats.nbytes))
        yield
        if counts.is_cuda:
            done.synchronize()
        effective_block_m = self.block_m * self.count_scale
        with self._side(device):
            start = self._stamp(device)
            gpu_gram_block_m = (
                effective_block_m
                if (self.payback == 0 and self.cross_node_cost == 0 and not self.recent)
                else None
            )
            host, ready, phase, size = _shard_counts(
                counts, rank, world, stats, gpu_gram_block_m=gpu_gram_block_m
            )
            self.pending.append((phase, start, self._stamp(device), size))
        del counts
        future = self.worker.submit(
            _plan,
            host,
            ready,
            rank,
            world,
            effective_block_m,
            self.interval,
            self.payback,
            metadata,
            weights,
            self.recent,
            self.ranks_per_node,
            self.cross_node_cost,
            self.transfer,
            self.routed_layers,
            self.max_plan_layer,
        )
        for _ in range(PLAN_LEAD - 2):
            yield
        wait = perf_counter()
        message, elapsed = _plan_message(future, metadata, world)
        stall = perf_counter() - wait
        # Enqueue the small plan exchange one forward before cutover.
        # Keep all CUDA dependencies on the side stream until that point.
        with self._side(device):
            start = self._stamp(device)
            message = message.to(device, non_blocking=True)
            gathered = message.new_empty(world * message.numel())
            dist.all_gather_into_tensor(gathered, message)
            cpu_plan = _to_host(gathered)
            done = self._stamp(device)
            self.pending.append(("plan_exchange", start, done, gathered.nbytes))
        yield
        wait = perf_counter()
        if device.type == "cuda":
            done.synchronize()
        exchange_stall = perf_counter() - wait
        new_map, changed_layers = _read_plan(cpu_plan, metadata, world)
        logger.info(
            "Cov-EPLB plan_ms=%.3f planner_stall_ms=%.3f exchange_stall_ms=%.3f",
            elapsed * 1000,
            stall * 1000,
            exchange_stall * 1000,
        )
        del host
        if not changed_layers:
            self.report_ready()
            return

        old_map_np = metadata.physical_to_logical_map_cpu.numpy()
        new_map_np = new_map.numpy()
        capacity = metadata.num_local_physical_experts
        moved_total = int(np.count_nonzero(old_map_np != new_map_np))

        symm_comm = self._get_symm_comm(weights, device)
        if symm_comm is not None:
            batches = plan_all_packed_transfers(old_map_np, new_map_np, rank, capacity)
            logger.info(
                "Cov-EPLB moved=%d symm_mem_batches=%d changed_layers=%d",
                moved_total,
                len(batches),
                len(changed_layers),
            )
            for batch_idx, batch in enumerate(batches):
                with self._side(device):
                    if batch_idx > 0:
                        # Ensure every peer has finished committing the previous
                        # batch before overwriting its symmetric receive buffer.
                        symm_comm.barrier()
                    start = self._stamp(device)
                    pointers = batch.prepare_indices(weights, symm_comm)
                    symm_comm.push_packed(batch.sends, pointers)
                    push_bytes = len(batch.sends) * sum(symm_comm.row_bytes)
                    self.pending.append(
                        ("symm_ce_push", start, self._stamp(device), push_bytes)
                    )
                yield
                cutover = self._stamp(device)
                torch.cuda.current_stream(device).wait_stream(self.stream)
                symm_comm.barrier()
                self.pending.append(("cutover_wait", cutover, self._stamp(device), 0))
                start = self._stamp(device)
                batch.commit(weights, symm_comm.buffer)
                metadata.install_permutation(batch.layer_ids, new_map)
                if hasattr(recorder, "permute_physical_counts"):
                    recorder.permute_physical_counts(
                        batch.layer_ids,
                        _old_slots_for_layers(batch.layer_ids, old_map_np, new_map_np),
                    )
                commit_bytes = sum(
                    len(item.dst_rows) for item in batch.packed_layers
                ) * sum(symm_comm.row_bytes)
                self.pending.append(
                    ("symm_commit", start, self._stamp(device), commit_bytes)
                )
                self.report_ready()
        else:
            # NCCL fallback supporting arbitrary permutations, non-contiguous
            # transposed scales, CPU tests, and multi-node EP without SymmMem.
            transfers = []
            for ids in _perm_layer_groups(
                changed_layers, old_map_np, new_map_np, world, capacity, self.chunk
            ):
                send_sizes, send_slices, recv_sizes, recv_slices = (
                    _perm_transfer_layout(
                        ids, old_map_np, new_map_np, weights, capacity, rank, world
                    )
                )
                transfers.append(
                    (ids, send_sizes, send_slices, recv_sizes, recv_slices)
                )
            peak_send = max(sum(s) for _, s, _, _, _ in transfers)
            peak_recv = max(sum(r) for _, _, _, r, _ in transfers)
            logger.info(
                "Cov-EPLB moved=%d local_send_bytes=%d staging_bytes=%d",
                moved_total,
                sum(sum(s) for _, s, _, _, _ in transfers),
                peak_send + peak_recv,
            )
            with self._side(device):
                zero = self.transfer == "default" or any(
                    t.nbytes % 16
                    for _, _, s_parts, _, _ in transfers
                    for t, _ in s_parts
                )
                alloc = torch.zeros if zero else torch.empty
                send_buffer = alloc(peak_send, device=device, dtype=torch.uint8)
                recv_buffer = torch.empty(peak_recv, device=device, dtype=torch.uint8)
            for ids, send_sizes, send_slices, recv_sizes, recv_slices in transfers:
                with self._side(device):
                    start = self._stamp(device)
                    send = send_buffer[: sum(send_sizes)]
                    recv = recv_buffer[: sum(recv_sizes)]
                    send_local, send_fallback = (), send_slices
                    if self.transfer != "default":
                        send_local, outgoing, send_fallback = _wire_views(
                            send_slices, send
                        )
                        if send_local:
                            torch._foreach_copy_(outgoing, send_local)
                    for tensor, pos in send_fallback:
                        _packed_view(send, pos, tensor).copy_(tensor)
                    packed_at = self._stamp(device)
                    self.pending.append(("pack", start, packed_at, send.nbytes))
                    if self.transfer == "peer":
                        works = _post_peers(recv, send, recv_sizes, send_sizes)
                    else:
                        works = [
                            dist.all_to_all_single(
                                recv, send, recv_sizes, send_sizes, async_op=True
                            )
                        ]
                    if recv.is_cuda:
                        for work in works:
                            work.wait()
                        self.pending.append(
                            (
                                "weight_exchange",
                                packed_at,
                                self._stamp(device),
                                send.nbytes,
                            )
                        )
                yield
                cutover = self._stamp(device)
                if recv.is_cuda:
                    torch.cuda.current_stream(device).wait_stream(self.stream)
                    recv.record_stream(torch.cuda.current_stream(device))
                else:
                    for work in works:
                        work.wait()
                    self.pending.append(
                        (
                            "weight_exchange_window",
                            packed_at,
                            self._stamp(device),
                            send.nbytes,
                        )
                    )
                # All ranks (including uninvolved ones) must finish the old forward
                # and stage their bytes before any live tensor is overwritten.
                dist.all_reduce(torch.ones(1, device=device))
                self.pending.append(("cutover_wait", cutover, self._stamp(device), 0))
                start = self._stamp(device)
                recv_local, recv_fallback = (), recv_slices
                if self.transfer != "default":
                    recv_local, incoming, recv_fallback = _wire_views(recv_slices, recv)
                    if recv_local:
                        torch._foreach_copy_(recv_local, incoming)
                for tensor, pos in recv_fallback:
                    tensor.copy_(_packed_view(recv, pos, tensor))
                metadata.install_permutation(ids, new_map)
                if hasattr(recorder, "permute_physical_counts"):
                    recorder.permute_physical_counts(
                        ids, _old_slots_for_layers(ids, old_map_np, new_map_np)
                    )
                self.pending.append(
                    ("install", start, self._stamp(device), recv.nbytes)
                )
                del works, send, recv, send_slices, recv_slices
                self.report_ready()

        if self.ranks_per_node and rank == 0:
            node_slots = capacity * self.ranks_per_node
            cross_node = 0
            for lid in changed_layers:
                dst = np.flatnonzero(old_map_np[lid] != new_map_np[lid])
                src = source_slots_for_dst(old_map_np[lid], new_map_np[lid], dst)
                cross_node += int(
                    np.count_nonzero(src // node_slots != dst // node_slots)
                )
            logger.info(
                "Cov-EPLB installed_moves=%d cross_node_moves=%d",
                moved_total,
                cross_node,
            )
        if not hasattr(recorder, "permute_physical_counts"):
            recorder.reset_physical_counts()
        self.report_ready()
