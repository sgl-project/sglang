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

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.eplb.covariance import plan_swaps, transfer_groups

logger = logging.getLogger(__name__)
MAX_SWAPS = 4
PLAN_LEAD = 8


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


def _shard_counts(counts, rank, world, stats):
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
    transfer="default",
    routed_layers=None,
):
    if ready is not None:
        ready.synchronize()
    start = perf_counter()
    signature = _signature(metadata, weights, world, transfer, routed_layers)
    rows = metadata.physical_to_logical_map_cpu.numpy()
    layouts = rows[rank * len(host) : (rank + 1) * len(host)]
    result = torch.full((len(host), MAX_SWAPS, 2), -1, dtype=torch.int32)
    for i, layer in enumerate(host.numpy()[: len(layouts)]):
        if rank * len(host) + i not in weights:
            if layer.any():
                raise ValueError("Unexpected routing counts for a dense layer")
            continue
        pairs = plan_swaps(
            layer,
            world,
            block_m,
            interval,
            MAX_SWAPS,
            payback,
            layouts[i],
            recent=recent,
            ranks_per_node=ranks_per_node,
            cross_node_cost=cross_node_cost,
        )
        if pairs:
            result[i, : len(pairs)] = torch.tensor(pairs)
    return result, perf_counter() - start, signature


def _signature(metadata, weights, world, transfer="default", routed_layers=None):
    """Reject inconsistent layouts or incompatible split sizes before P2P."""
    capacity = metadata.num_local_physical_experts
    rows = metadata.physical_to_logical_map_cpu
    if (
        world != metadata.ep_size
        or metadata.logical_to_rank_dispatch_physical_map is None
        or any(
            not torch.equal(row.unique(), torch.arange(metadata.num_logical_experts))
            for row in rows
        )
    ):
        raise ValueError("Expected all logical experts with static dispatch")
    digest = hashlib.blake2b(rows.numpy().tobytes(), digest_size=8)
    if transfer != "default":
        # Peers must agree on the protocol and the raw order of dense scales.
        digest.update(transfer.encode())
    # Global layer IDs can include dense layers between routed layers.
    if routed_layers is None:
        routed_layers = range(len(rows))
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
        local = torch.full(
            ((metadata.num_layers + world - 1) // world, MAX_SWAPS, 2),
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
    plan = gathered[:, 2:].reshape(-1, MAX_SWAPS, 2)[: metadata.num_layers]
    return {
        i: [(a, b) for a, b in pairs if a >= 0]
        for i, pairs in enumerate(plan.tolist())
        if pairs[0][0] >= 0
    }


def _transfer_layout(ids, plan, weights, capacity, rank, world):
    # Iterate in identical layer/swap/tensor order on both ends of each link.
    # Swaps permit a symmetric variable-size all-to-all with no size exchange.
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
            # Align subsequent typed views even for mixed packed weights/scales.
            size = (tensor.nbytes + 15) // 16 * 16
            slices.append((tensor, offset))
            sizes[peer] += size
            offset += size
    return sizes, slices


def _packed_view(buffer, pos, tensor):
    return buffer.narrow(0, pos, tensor.nbytes).view(tensor.dtype).view(tensor.shape)


def _wire_views(slices, send, recv):
    # Use raw bytes for contiguous matrices and dense transposed scales.
    # Never flatten across padding in a non-dense tensor.
    local, outgoing, incoming, fallback = [], [], [], []
    for tensor, pos in slices:
        if not tensor.is_contiguous():
            if tensor.ndim != 2 or tensor.stride() != (1, tensor.size(0)):
                fallback.append((tensor, pos))
                continue
            tensor = tensor.t()
        local.append(tensor.view(-1).view(torch.uint8))
        outgoing.append(send.narrow(0, pos, tensor.nbytes))
        incoming.append(recv.narrow(0, pos, tensor.nbytes))
    return local, outgoing, incoming, fallback


def _post_peers(recv, send, sizes):
    # The initial count and plan collectives already initialized the group.
    # Swaps are symmetric, including when a rank participates in no swaps.
    ops = []
    offset = 0
    for peer, size in enumerate(sizes):
        if size:
            ops.append(dist.P2POp(dist.isend, send.narrow(0, offset, size), peer))
            ops.append(dist.P2POp(dist.irecv, recv.narrow(0, offset, size), peer))
            offset += size
    return dist.batch_isend_irecv(ops) if ops else []


class CovarianceRuntime:
    @classmethod
    def from_config(cls, model_config, moe, parallel):
        from sglang.srt.configs.moe_model_registry import model_supports_deepep_v2
        from sglang.srt.runtime_context import get_disagg
        from sglang.srt.weight_cache.utils import assert_weight_cache_inactive

        prefill = moe.moe_a2a_backend == "deepep_v2"
        routed_layers = None
        if prefill:
            role = get_disagg()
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
            model_config.hf_config.model_type == "deepseek_v41"
            and moe.moe_a2a_backend in ("megamoe", "deepep")
            and parallel.tp_size == parallel.attn_dp_size
        ):
            raise ValueError(
                "Cov-EPLB requires DeepEP v2 prefill or DeepSeek V4.1 "
                "with MegaMoE or DeepEP and TP=DP"
            )
        if not (
            moe.eplb_rebalance_num_iterations > 0
            and moe.ep_dispatch_algorithm == "static"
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
        if block_m < 1:
            raise ValueError("SGLANG_EPLB_COV_BLOCK_M must be positive")
        cross_node_cost = envs.SGLANG_EPLB_COV_CROSS_NODE_COST.get()
        if cross_node_cost and (
            parallel.nnodes < 1 or parallel.tp_size % parallel.nnodes
        ):
            raise ValueError("Cross-node costs require equally sized nodes")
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
            routed_layers=routed_layers,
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
        transfer="default",
        prefill=False,
        routed_layers=None,
    ):
        self.prefill = prefill
        self.routed_layers = routed_layers
        if transfer not in ("default", "batched", "peer"):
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
        with self._side(device):
            start = self._stamp(device)
            host, ready, phase, size = _shard_counts(counts, rank, world, stats)
            self.pending.append((phase, start, self._stamp(device), size))
        del counts
        future = self.worker.submit(
            _plan,
            host,
            ready,
            rank,
            world,
            self.block_m,
            self.interval,
            self.payback,
            metadata,
            weights,
            self.recent,
            self.ranks_per_node,
            self.cross_node_cost,
            self.transfer,
            self.routed_layers,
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
        plan = _read_plan(cpu_plan, metadata, world)
        logger.info(
            "Cov-EPLB plan_ms=%.3f planner_stall_ms=%.3f exchange_stall_ms=%.3f",
            elapsed * 1000,
            stall * 1000,
            exchange_stall * 1000,
        )
        del host
        if not plan:
            self.report_ready()
            return

        # Store views, not copies, of the selected slots. All chunks share
        # one pair of buffers. _side waits for the previous install before
        # reusing either buffer, including on ranks with a zero-byte chunk.
        transfers = []
        for ids in transfer_groups(
            plan, world, metadata.num_local_physical_experts, self.chunk
        ):
            sizes, slices = _transfer_layout(
                ids, plan, weights, metadata.num_local_physical_experts, rank, world
            )
            transfers.append((ids, sizes, slices))
        peak = max(sum(sizes) for _, sizes, _ in transfers)
        logger.info(
            "Cov-EPLB moved=%d local_send_bytes=%d staging_bytes=%d",
            2 * sum(map(len, plan.values())),
            sum(sum(sizes) for _, sizes, _ in transfers),
            2 * peak,
        )
        with self._side(device):
            # Every aligned payload byte is overwritten. Keep zeroed padding
            # for odd component sizes and the original mode.
            zero = self.transfer == "default" or any(
                t.nbytes % 16 for _, _, parts in transfers for t, _ in parts
            )
            alloc = torch.zeros if zero else torch.empty
            send_buffer = alloc(peak, device=device, dtype=torch.uint8)
            recv_buffer = torch.empty_like(send_buffer)
        for ids, sizes, slices in transfers:
            with self._side(device):
                start = self._stamp(device)
                send = send_buffer[: sum(sizes)]
                recv = recv_buffer[: sum(sizes)]
                local, fallback = (), slices
                if self.transfer != "default":
                    local, outgoing, incoming, fallback = _wire_views(
                        slices, send, recv
                    )
                    if local:
                        torch._foreach_copy_(outgoing, local)
                for tensor, pos in fallback:
                    # Write strided weights directly into the mixed-dtype
                    # buffer, avoiding a contiguous temporary per component.
                    _packed_view(send, pos, tensor).copy_(tensor)
                packed_at = self._stamp(device)
                self.pending.append(("pack", start, packed_at, send.nbytes))
                if self.transfer == "peer":
                    works = _post_peers(recv, send, sizes)
                else:
                    works = [
                        dist.all_to_all_single(recv, send, sizes, sizes, async_op=True)
                    ]
                if recv.is_cuda:
                    for work in works:
                        work.wait()
                    self.pending.append(
                        ("weight_exchange", packed_at, self._stamp(device), send.nbytes)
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
            if local:
                torch._foreach_copy_(local, incoming)
            for tensor, pos in fallback:
                tensor.copy_(_packed_view(recv, pos, tensor))
            metadata.install_slot_swaps(ids, plan)
            self.pending.append(("install", start, self._stamp(device), recv.nbytes))
            del works, send, recv, slices
            self.report_ready()
        if self.ranks_per_node and rank == 0:
            node_slots = metadata.num_local_physical_experts * self.ranks_per_node
            cross_node = sum(
                a // node_slots != b // node_slots
                for pairs in plan.values()
                for a, b in pairs
            )
            logger.info(
                "Cov-EPLB installed_pairs=%d cross_node_pairs=%d",
                sum(map(len, plan.values())),
                cross_node,
            )
        recorder.reset_physical_counts()
        self.report_ready()
