# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import msgspec
import torch
import torch.distributed

from sglang.srt.eplb.expert_location import EplbPlacement, ExpertLocationMetadata
from sglang.srt.runtime_context import get_device, get_parallel

logger = logging.getLogger(__name__)


class LayerPullPlan(msgspec.Struct):
    weight2buffer_copies: List[Tuple[int, int]]
    buffer2weight_copies: List[Tuple[int, int]]
    reads: Dict[int, List[Tuple[int, int]]]


def plan_layer_pull(
    old_physical_to_logical_map: List[int],
    new_physical_to_logical_map: List[int],
    num_local_physical_experts: int,
    num_gpu_per_node: int,
    rank: int,
) -> LayerPullPlan:
    lo = rank * num_local_physical_experts
    hi = lo + num_local_physical_experts
    node_of_rank = rank // num_gpu_per_node
    weight2buffer_copies: List[Tuple[int, int]] = []
    buffer2weight_copies: List[Tuple[int, int]] = []
    reads: Dict[int, List[Tuple[int, int]]] = {}

    for dst in range(lo, hi):
        logical_expert_id = new_physical_to_logical_map[dst]
        if old_physical_to_logical_map[dst] == logical_expert_id:
            continue

        src = next(
            (
                p
                for p in range(lo, hi)
                if old_physical_to_logical_map[p] == logical_expert_id
            ),
            None,
        )
        if src is not None:
            weight2buffer_copies.append((src - lo, dst - lo))
            buffer2weight_copies.append((dst - lo, dst - lo))
            continue

        src = next(
            (
                p
                for p in range(lo, dst)
                if new_physical_to_logical_map[p] == logical_expert_id
            ),
            None,
        )
        if src is not None:
            buffer2weight_copies.append((src - lo, dst - lo))
            continue

        holders = [
            p
            for p, e in enumerate(old_physical_to_logical_map)
            if e == logical_expert_id
        ]
        same_node = [
            p
            for p in holders
            if (p // num_local_physical_experts) // num_gpu_per_node == node_of_rank
        ]
        candidates = same_node or holders
        p = candidates[(dst - lo) % len(candidates)]
        reads.setdefault(p // num_local_physical_experts, []).append(
            (p % num_local_physical_experts, dst - lo)
        )
        buffer2weight_copies.append((dst - lo, dst - lo))

    return LayerPullPlan(
        weight2buffer_copies=weight2buffer_copies,
        buffer2weight_copies=buffer2weight_copies,
        reads=reads,
    )


class ExpertTransport:
    def prepare(
        self,
        routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]],
        staging: List[torch.Tensor],
    ) -> None:
        raise NotImplementedError

    def read_experts(
        self,
        src_rank: int,
        layer_id: int,
        slot_pairs: List[Tuple[int, int]],
        staging: List[torch.Tensor],
    ) -> None:
        raise NotImplementedError


class MooncakeExpertTransport(ExpertTransport):
    def __init__(self):
        from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine

        # Per-allocation registration can exceed Mooncake's 1 MiB handshake default.
        os.environ.setdefault("MC_HANDSHAKE_MAX_LENGTH", str(64 << 20))
        self._engine = get_mooncake_transfer_engine()
        if self._engine is None:
            raise RuntimeError(
                "--eplb-async-rebalance moves experts through the Mooncake "
                "transfer engine, which is not initialized in this process."
            )
        self._remote: List[
            Tuple[str, Dict[int, List[Tuple[int, int]]], List[Tuple[int, int]]]
        ] = []
        self._registered: Dict[int, int] = {}
        self._fabric_pool: Optional[torch.cuda.MemPool] = None

    def _register(self, tensor: torch.Tensor) -> None:
        if not is_expert_major_dense(tensor):
            raise ValueError(
                "--eplb-async-rebalance reads each expert as one byte range, so each "
                "expert's slice must be dense and the slices back to back; got shape "
                f"{tuple(tensor.shape)} with strides {tensor.stride()}."
            )
        # NVLink registers driver allocations; expandable segments split a tensor.
        for base, size in driver_allocation_ranges(
            tensor.data_ptr(), tensor.numel() * tensor.element_size()
        ):
            if base in self._registered:
                continue
            ret = self._engine.engine.register_memory(base, size)
            if ret != 0:
                raise RuntimeError(f"Mooncake register_memory failed (ret={ret})")
            self._registered[base] = size

    def prepare(self, routed_experts_weights_of_layer, staging):
        from sglang.srt.distributed.parallel_state import get_world_group

        if os.environ.get("MC_FORCE_MNNVL", "0").lower() in ("1", "true"):
            self._move_to_fabric_memory(routed_experts_weights_of_layer, staging)
        local: Dict[int, List[Tuple[int, int]]] = {}
        for layer_id, tensors in routed_experts_weights_of_layer.items():
            descs = []
            for tensor, buffer in zip(tensors, staging, strict=True):
                if tensor.stride() != buffer.stride():
                    raise ValueError(
                        f"layer {layer_id} expert weight strides {tensor.stride()} "
                        f"differ from the staging buffer's {buffer.stride()}."
                    )
                self._register(tensor)
                descs.append(
                    (tensor.data_ptr(), tensor[0].numel() * tensor.element_size())
                )
            local[layer_id] = descs
        for tensor in staging:
            self._register(tensor)

        cpu_group = get_world_group().cpu_group
        gathered = [None] * torch.distributed.get_world_size(cpu_group)
        torch.distributed.all_gather_object(
            gathered,
            (self._engine.get_session_id(), local, sorted(self._registered.items())),
            group=cpu_group,
        )
        self._remote = gathered
        self._map_remote_allocations(torch.distributed.get_rank(cpu_group), staging[0])

    def _move_to_fabric_memory(self, routed_experts_weights_of_layer, staging):
        # NVLink reads need fabric memory and map peers per allocation: one per layer.
        from mooncake.allocator import NVLinkAllocator

        device = staging[0].device
        time_start = time.perf_counter()
        with torch.cuda.device(device):
            self._fabric_pool = torch.cuda.MemPool(
                NVLinkAllocator.get_allocator(device).allocator()
            )
        move_storages_to_pool(
            [*routed_experts_weights_of_layer.values(), staging],
            self._fabric_pool,
            device,
        )
        logger.info(
            f"[EPLBManager] moved routed expert weights to fabric memory in "
            f"{time.perf_counter() - time_start:.1f}s"
        )

    def _map_remote_allocations(self, rank: int, scratch: torch.Tensor) -> None:
        # A peer allocation is mapped on its first read; map all now so rebalances only copy.
        time_start = time.perf_counter()
        nbytes = 256
        for src_rank, (session_id, _, ranges) in enumerate(self._remote):
            if src_rank == rank or not ranges:
                continue
            ret = self._engine.engine.batch_transfer_sync_read(
                session_id,
                [scratch.data_ptr()] * len(ranges),
                [base for base, _ in ranges],
                [nbytes] * len(ranges),
            )
            if ret != 0:
                raise RuntimeError(
                    f"Mooncake read to map rank {src_rank}'s allocations failed (ret={ret})"
                )
        logger.info(
            f"[EPLBManager] mapped {sum(len(r) for _, _, r in self._remote)} peer "
            f"allocations in {time.perf_counter() - time_start:.1f}s"
        )

    def read_experts(self, src_rank, layer_id, slot_pairs, staging):
        session_id, descs_of_layer, remote_ranges = self._remote[src_rank]
        descs = descs_of_layer[layer_id]
        local_ptrs, remote_ptrs, lengths = [], [], []
        for src_slot, dst_slot in slot_pairs:
            for tensor, (remote_base, nbytes) in zip(staging, descs, strict=True):
                local = tensor.data_ptr() + dst_slot * nbytes
                remote = remote_base + src_slot * nbytes
                for offset, length in split_at_ranges(remote, nbytes, remote_ranges):
                    local_ptrs.append(local + offset)
                    remote_ptrs.append(remote + offset)
                    lengths.append(length)
        time_start = time.perf_counter()
        ret = self._engine.engine.batch_transfer_sync_read(
            session_id, local_ptrs, remote_ptrs, lengths
        )
        elapsed = time.perf_counter() - time_start
        if elapsed > 1.0:
            logger.warning(
                f"[EPLBManager] slow expert read: {sum(lengths) / 2**20:.0f} MiB in "
                f"{len(lengths)} pieces from rank {src_rank} for layer {layer_id} took "
                f"{elapsed:.1f}s"
            )
        if ret != 0:
            raise RuntimeError(
                f"Mooncake batch_transfer_sync_read from rank {src_rank} "
                f"for layer {layer_id} failed (ret={ret})"
            )


def move_storages_to_pool(
    groups: List[List[torch.Tensor]], pool: torch.cuda.MemPool, device: torch.device
) -> None:
    """Move the storages of each group of tensors into one allocation from pool.

    Every live tensor viewing a moved storage (parameters, their .data views, kernel
    aliases such as MegaMoE's mega_l1_weights) is re-pointed with set_, so callers
    keep their tensor objects. A storage still referenced from outside Python would
    keep serving the old memory, so that raises instead.
    """
    import gc

    aliases = _tensors_viewing(
        {t.untyped_storage().data_ptr() for tensors in groups for t in tensors},
        device,
    )
    for tensors in groups:
        for t in tensors:
            aliases[t.untyped_storage().data_ptr()][id(t)] = t
    old_storages = []
    for tensors in groups:
        ptrs = sorted({t.untyped_storage().data_ptr() for t in tensors})
        old_storages += _move_group({p: aliases[p] for p in ptrs}, pool, device)
    del aliases
    gc.collect()
    torch.cuda.synchronize(device)
    stale = sum(not ref.expired() for ref in old_storages)
    if stale:
        raise RuntimeError(
            f"--eplb-async-rebalance moved the routed expert weights, but {stale} old "
            "storages are still referenced by something other than a tensor."
        )
    torch.cuda.empty_cache()


def _tensors_viewing(ptrs, device) -> Dict[int, Dict[int, torch.Tensor]]:
    import gc
    import warnings

    aliases: Dict[int, Dict[int, torch.Tensor]] = {ptr: {} for ptr in ptrs}
    gc.collect()
    with warnings.catch_warnings():
        # isinstance on deprecated module attributes warns.
        warnings.simplefilter("ignore")
        for obj in gc.get_objects():
            if not isinstance(obj, torch.Tensor) or obj.device != device:
                continue
            try:
                ptr = obj.untyped_storage().data_ptr()
            except (RuntimeError, NotImplementedError):
                continue
            if ptr in aliases:
                aliases[ptr][id(obj)] = obj
    return aliases


def _move_group(aliases_of_ptr, pool, device, align: int = 512):
    from torch.multiprocessing.reductions import StorageWeakRef

    storages = [
        next(iter(a.values())).untyped_storage() for a in aliases_of_ptr.values()
    ]
    offsets, total = [], 0
    for storage in storages:
        offsets.append(total)
        total += -(-storage.nbytes() // align) * align
    with torch.cuda.use_mem_pool(pool):
        buffer = torch.empty(total, dtype=torch.uint8, device=device)
    with torch.no_grad():
        for aliases, storage, offset in zip(aliases_of_ptr.values(), storages, offsets):
            old = torch.empty(0, dtype=torch.uint8, device=device).set_(storage)
            buffer[offset : offset + storage.nbytes()].copy_(old)
            for t in aliases.values():
                t.set_(
                    buffer.untyped_storage(),
                    offset // t.element_size() + t.storage_offset(),
                    t.size(),
                    t.stride(),
                )
    return [StorageWeakRef(storage) for storage in storages]


def driver_allocation_ranges(ptr: int, nbytes: int) -> List[Tuple[int, int]]:
    """The driver allocations (base, size) that cover [ptr, ptr + nbytes)."""
    import ctypes

    libcuda = ctypes.CDLL("libcuda.so.1")
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    ranges = []
    end = ptr + nbytes
    while ptr < end:
        ret = libcuda.cuMemGetAddressRange_v2(
            ctypes.byref(base), ctypes.byref(size), ctypes.c_uint64(ptr)
        )
        if ret != 0:
            raise RuntimeError(f"cuMemGetAddressRange failed (CUresult {ret})")
        ranges.append((base.value, size.value))
        ptr = base.value + size.value
    return ranges


def split_at_ranges(
    addr: int, nbytes: int, ranges: List[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """Split [addr, addr + nbytes) into (offset, length) pieces that each lie in one
    of the sorted, disjoint (base, size) ranges."""
    import bisect

    pieces = []
    offset = 0
    while offset < nbytes:
        i = bisect.bisect_right(ranges, (addr + offset, float("inf"))) - 1
        if i < 0 or addr + offset >= ranges[i][0] + ranges[i][1]:
            raise ValueError(f"address {addr + offset:#x} is not registered")
        length = min(nbytes - offset, ranges[i][0] + ranges[i][1] - addr - offset)
        pieces.append((offset, length))
        offset += length
    return pieces


def is_expert_major_dense(tensor: torch.Tensor) -> bool:
    """True when each dim-0 slice is one dense block (any inner dim order) and the
    blocks are back to back, so expert i is bytes [i * block, (i + 1) * block)."""
    expected = 1
    inner = [
        (st, sz) for sz, st in zip(tensor.shape[1:], tensor.stride()[1:]) if sz > 1
    ]
    for stride, size in sorted(inner):
        if stride != expected:
            return False
        expected *= size
    return tensor.shape[0] <= 1 or tensor.stride(0) == expected


def expert_balancedness(
    logical_count: torch.Tensor, physical_to_logical_map: torch.Tensor, ep_size: int
) -> float:
    """Mean over layers of mean / max rank load for the counted window under a
    placement; a replicated expert's count is split evenly over its copies."""
    num_layers, num_physical = physical_to_logical_map.shape
    count = logical_count.reshape(-1, num_layers, logical_count.shape[-1]).sum(0)
    count = count.to(torch.float64)
    p2l = physical_to_logical_map.to(torch.int64)
    copies = torch.zeros_like(count).scatter_add_(
        1, p2l, torch.ones_like(p2l, dtype=torch.float64)
    )
    load = torch.gather(count, 1, p2l) / torch.gather(copies, 1, p2l)
    rank_load = load.view(num_layers, ep_size, num_physical // ep_size).sum(-1)
    peak = rank_load.max(-1).values
    counted = peak > 0
    if not bool(counted.any()):
        return float("nan")
    return float((rank_load.mean(-1)[counted] / peak[counted]).mean())


class AsyncRebalanceAborted(RuntimeError):
    """Raised on every rank, at the same pass, once any rank's placement or read failed."""


class AsyncRebalanceJob(msgspec.Struct):
    layer_ids: List[int]
    old_metadata: ExpertLocationMetadata
    routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]]
    compute_placement: Callable[[torch.Tensor], Optional[EplbPlacement]]
    logical_count_host: torch.Tensor
    count_event: torch.Event
    time_start: float
    logical_count_device: Optional[torch.Tensor] = None
    placement_thread: Optional[threading.Thread] = None
    placement_error: Optional[BaseException] = None
    placement: Optional[EplbPlacement] = None
    plans: Dict[int, LayerPullPlan] = {}
    changed_layer_ids: List[int] = []
    new_metadata: Optional[ExpertLocationMetadata] = None
    layers_done: Dict[int, bool] = {}
    layers_installed: int = 0
    placement_s: float = 0.0
    balancedness_old: float = float("nan")
    balancedness_new: float = float("nan")
    read_s_total: float = 0.0
    read_s_max: float = 0.0
    read_s_of_layer: Dict[int, float] = {}


class AsyncExpertMigrator:
    def __init__(self, transport: ExpertTransport):
        self._device = get_device().device
        self._device_module = torch.get_device_module(self._device)
        self._transport = transport
        self._staging: Optional[List[torch.Tensor]] = None
        self._cpu_group = None
        self._install_event = self._device_module.Event()
        self._install_event.record()
        self._read_queue: queue.Queue[Optional[Tuple[AsyncRebalanceJob, int]]] = (
            queue.Queue()
        )
        self._read_thread: Optional[threading.Thread] = None
        self._read_error: Optional[BaseException] = None

    def prepare(
        self,
        routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]],
        cpu_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        if cpu_group is None:
            from sglang.srt.distributed.parallel_state import get_world_group

            cpu_group = get_world_group().cpu_group

        layer_ids = sorted(routed_experts_weights_of_layer.keys())
        first = routed_experts_weights_of_layer[layer_ids[0]]
        for layer_id in layer_ids:
            tensors = routed_experts_weights_of_layer[layer_id]
            if [(t.shape, t.stride(), t.dtype) for t in tensors] != [
                (t.shape, t.stride(), t.dtype) for t in first
            ]:
                raise ValueError(
                    "--eplb-async-rebalance stages one layer in buffers shaped like "
                    f"layer {layer_ids[0]}, but layer {layer_id}'s expert weights differ."
                )
        self._staging = [torch.empty_like(t) for t in first]
        self._transport.prepare(routed_experts_weights_of_layer, self._staging)
        self._cpu_group = cpu_group
        self._current_device = self._device_module.current_device()
        self._read_thread = threading.Thread(
            target=self._read_loop, name="eplb-async-reads", daemon=True
        )
        self._read_thread.start()

    @property
    def prepared(self) -> bool:
        return self._staging is not None

    def start(
        self,
        *,
        logical_count: torch.Tensor,
        old_metadata: ExpertLocationMetadata,
        routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]],
        compute_placement: Callable[[torch.Tensor], Optional[EplbPlacement]],
    ) -> AsyncRebalanceJob:
        assert self.prepared
        logical_count_host = torch.empty(
            logical_count.shape,
            dtype=logical_count.dtype,
            device="cpu",
            pin_memory=torch.device(self._device).type != "cpu",
        )
        logical_count_host.copy_(logical_count, non_blocking=True)
        count_event = self._device_module.Event()
        count_event.record()
        return AsyncRebalanceJob(
            layer_ids=sorted(routed_experts_weights_of_layer.keys()),
            old_metadata=old_metadata,
            routed_experts_weights_of_layer=routed_experts_weights_of_layer,
            compute_placement=compute_placement,
            logical_count_host=logical_count_host,
            count_event=count_event,
            time_start=time.time(),
            logical_count_device=logical_count,
        )

    def agree(self, local_ready: bool, local_error: Optional[BaseException]) -> bool:
        """All ranks ready -> True; any rank failed -> AsyncRebalanceAborted on every rank."""
        flags = torch.tensor(
            [int(local_error is not None), int(not local_ready)], dtype=torch.int32
        )
        torch.distributed.all_reduce(
            flags, op=torch.distributed.ReduceOp.MAX, group=self._cpu_group
        )
        if flags[0].item():
            raise AsyncRebalanceAborted(
                "EPLB async rebalance failed "
                + ("on this rank" if local_error is not None else "on another rank")
            ) from local_error
        return not flags[1].item()

    def placement_ready(self, job: AsyncRebalanceJob) -> bool:
        if job.placement_thread is None:
            if not job.count_event.query():
                return self.agree(False, None)
            job.logical_count_device = None
            job.placement_thread = threading.Thread(
                target=self._run_placement,
                args=(job,),
                name="eplb-async-placement",
                daemon=True,
            )
            job.placement_thread.start()
            return self.agree(False, None)
        local_ready = not job.placement_thread.is_alive()
        return self.agree(local_ready, job.placement_error if local_ready else None)

    def _run_placement(self, job: AsyncRebalanceJob):
        try:
            time_start = time.perf_counter()
            placement = job.compute_placement(job.logical_count_host)
            if placement is None:
                raise RuntimeError("EPLB produced no placement for this model")
            job.placement = placement
            new_map_cpu = placement.physical_to_logical_map.cpu()
            job.placement_s = time.perf_counter() - time_start
            job.balancedness_old = expert_balancedness(
                job.logical_count_host,
                job.old_metadata.physical_to_logical_map_cpu,
                job.old_metadata.ep_size,
            )
            job.balancedness_new = expert_balancedness(
                job.logical_count_host, new_map_cpu, job.old_metadata.ep_size
            )
            world_size = torch.distributed.get_world_size(self._cpu_group)
            rank = get_parallel().tp_rank
            num_gpu_per_node = world_size // get_parallel().nnodes
            for layer_id in job.layer_ids:
                old_map = job.old_metadata.physical_to_logical_map_cpu[
                    layer_id
                ].tolist()
                new_map = new_map_cpu[layer_id].tolist()
                # Every rank computes the same placement, so all skip the same layers.
                if old_map == new_map:
                    continue
                job.changed_layer_ids.append(layer_id)
                job.plans[layer_id] = plan_layer_pull(
                    old_physical_to_logical_map=old_map,
                    new_physical_to_logical_map=new_map,
                    num_local_physical_experts=job.old_metadata.num_local_physical_experts,
                    num_gpu_per_node=num_gpu_per_node,
                    rank=rank,
                )
        except BaseException as e:
            job.placement_error = e

    def build_metadata(self, job: AsyncRebalanceJob) -> ExpertLocationMetadata:
        assert job.placement is not None
        job.new_metadata = ExpertLocationMetadata.init_by_placement(
            job.placement, ep_size=job.old_metadata.ep_size
        )
        return job.new_metadata

    def issue_layer(self, job: AsyncRebalanceJob, layer_id: int):
        plan = job.plans[layer_id]
        weights = job.routed_experts_weights_of_layer[layer_id]
        for src_slot, dst_slot in plan.weight2buffer_copies:
            for weight, buffer in zip(weights, self._staging, strict=True):
                buffer[dst_slot].copy_(weight[src_slot])
        job.layers_done[layer_id] = False
        self._read_queue.put((job, layer_id))

    def _read_loop(self):
        self._device_module.set_device(self._current_device)
        while True:
            item = self._read_queue.get()
            if item is None:
                self._read_queue.task_done()
                return
            job, layer_id = item
            try:
                if self._read_error is not None:
                    continue
                self._install_event.synchronize()
                plan = job.plans[layer_id]
                time_start = time.perf_counter()
                for src_rank, slot_pairs in plan.reads.items():
                    self._transport.read_experts(
                        src_rank, layer_id, slot_pairs, self._staging
                    )
                elapsed = time.perf_counter() - time_start
                job.read_s_of_layer[layer_id] = elapsed
                job.read_s_total += elapsed
                job.read_s_max = max(job.read_s_max, elapsed)
                job.layers_done[layer_id] = True
            except BaseException as e:
                # A timed-out read may still write the staging buffers: no more reads.
                self._read_error = e
            finally:
                self._read_queue.task_done()

    def layer_ready(self, job: AsyncRebalanceJob, layer_id: int) -> bool:
        return self.agree(job.layers_done.get(layer_id, False), self._read_error)

    def install_layer(self, job: AsyncRebalanceJob, layer_id: int):
        plan = job.plans[layer_id]
        weights = job.routed_experts_weights_of_layer[layer_id]
        assert job.new_metadata is not None
        for src_slot, dst_slot in plan.buffer2weight_copies:
            for weight, buffer in zip(weights, self._staging, strict=True):
                weight[dst_slot].copy_(buffer[src_slot])
        job.old_metadata.update(job.new_metadata, update_layer_ids=[layer_id])
        self._install_event = self._device_module.Event()
        self._install_event.record()
        job.layers_installed += 1

    def cancel(self, job: Optional[AsyncRebalanceJob]):
        if job is not None and job.placement_thread is not None:
            job.placement_thread.join()
        while True:
            try:
                self._read_queue.get_nowait()
            except queue.Empty:
                break
            self._read_queue.task_done()
        # Wait out the read in flight: it writes the staging buffers.
        self._read_queue.join()
        self._device_module.synchronize()
