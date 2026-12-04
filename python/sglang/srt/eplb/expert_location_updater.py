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
import logging
from collections import defaultdict
from math import prod
from typing import Dict, List, Optional, Tuple

import einops
import torch
import torch.distributed
from torch.distributed import P2POp

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    get_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_transfer_plan import (
    RankTransferPlan,
    align_workspace,
    build_expert_transfer_plan,
    plan_transfer_tiles,
)
from sglang.srt.runtime_context import get_device
from sglang.srt.utils import get_bool_env_var, is_npu

_is_npu = is_npu()
if _is_npu:
    from sglang.srt.hardware_backend.npu.eplb import migrate_expert_weights


logger = logging.getLogger(__name__)


_LOG_INPUT = get_bool_env_var("SGLANG_EXPERT_LOCATION_UPDATER_LOG_INPUT")


class ExpertLocationUpdater:
    def __init__(self):
        self._first_execution = True

    def update(
        self,
        routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]],
        new_expert_location_metadata: ExpertLocationMetadata,
        update_layer_ids: List[int],
        nnodes: int,
        rank: int,
        use_flat_topology: bool = False,
    ):
        """
        Update experts' physical location after EPLB.

        Returns a map of layer_id to expert_ids that are missing due to rank
        failures during fault conditions when elastic EP is enabled.
        """
        if self._first_execution:
            self._first_execution = False
            torch.get_device_module().empty_cache()

        old_expert_location_metadata = get_global_expert_location_metadata()
        assert old_expert_location_metadata is not None
        topology_num_nodes = 1 if use_flat_topology else nnodes

        missing_logical_experts_by_layers = _update_expert_weights(
            routed_experts_weights_of_layer=routed_experts_weights_of_layer,
            old_expert_location_metadata=old_expert_location_metadata,
            new_expert_location_metadata=new_expert_location_metadata,
            update_layer_ids=update_layer_ids,
            nnodes=topology_num_nodes,
            rank=rank,
        )
        old_expert_location_metadata.update(
            new_expert_location_metadata,
            update_layer_ids=update_layer_ids,
        )

        return missing_logical_experts_by_layers


def _update_expert_weights(**kwargs):
    if get_bool_env_var("SGLANG_EXPERT_LOCATION_UPDATER_CANARY"):
        return _update_expert_weights_with_canary(**kwargs)
    else:
        return _update_expert_weights_raw(**kwargs)


# can add watchdog as well
def _update_expert_weights_with_canary(
    routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]],
    old_expert_location_metadata: ExpertLocationMetadata,
    new_expert_location_metadata: ExpertLocationMetadata,
    update_layer_ids: List[int],
    nnodes: int,
    rank: int,
):
    num_local_physical_experts = old_expert_location_metadata.num_local_physical_experts

    def _get_canary_value(meta: ExpertLocationMetadata, layer_id: int):
        return meta.physical_to_logical_map_cpu[
            layer_id,
            num_local_physical_experts * rank : num_local_physical_experts * (rank + 1),
        ]

    routed_experts_weights_of_layer = {
        k: [x for x in v] for k, v in routed_experts_weights_of_layer.items()
    }
    for layer_id in update_layer_ids:
        canary_tensor = (
            _get_canary_value(old_expert_location_metadata, layer_id)
            .clone()
            .to(device=get_device().device, non_blocking=True)
        )
        routed_experts_weights_of_layer[layer_id].append(canary_tensor)

    missing_logical_experts_by_layers = _update_expert_weights_raw(
        routed_experts_weights_of_layer=routed_experts_weights_of_layer,
        old_expert_location_metadata=old_expert_location_metadata,
        new_expert_location_metadata=new_expert_location_metadata,
        update_layer_ids=update_layer_ids,
        nnodes=nnodes,
        rank=rank,
    )

    for layer_id in update_layer_ids:
        # can optimize speed if needed
        expect_value = _get_canary_value(new_expert_location_metadata, layer_id)
        actual_value = routed_experts_weights_of_layer[layer_id][-1].cpu()
        assert torch.all(expect_value == actual_value), (
            f"{expect_value=} {actual_value=} {layer_id=} "
            f"{old_expert_location_metadata.physical_to_logical_map_cpu.tolist()=} "
            f"{new_expert_location_metadata.physical_to_logical_map_cpu.tolist()=} "
        )

    return missing_logical_experts_by_layers


def _update_expert_weights_raw(
    routed_experts_weights_of_layer: Dict[int, List[torch.Tensor]],
    old_expert_location_metadata: ExpertLocationMetadata,
    new_expert_location_metadata: ExpertLocationMetadata,
    update_layer_ids: List[int],
    nnodes: int,
    rank: int,
):
    log_metrics = get_bool_env_var("SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS")

    if _is_npu:
        return migrate_expert_weights(
            weights_by_layer=routed_experts_weights_of_layer,
            old_metadata=old_expert_location_metadata,
            new_metadata=new_expert_location_metadata,
            layer_ids=update_layer_ids,
            nnodes=nnodes,
            rank=rank,
            log_metrics=log_metrics,
            update_layer_fn=update_expert_weights_single_layer,
        )

    if not update_layer_ids:
        return {}
    workspace_mb = envs.SGLANG_EPLB_MIGRATION_WORKSPACE_MB.get()
    if workspace_mb < -1:
        raise ValueError("SGLANG_EPLB_MIGRATION_WORKSPACE_MB must be >= -1")
    # Owned by this update (including all its layers), never by serving state.
    workspace = (
        _MigrationWorkspace(workspace_mb * 1024 * 1024) if workspace_mb > 0 else None
    )
    temp_buffers = None

    world_size = torch.distributed.get_world_size()
    num_local_physical_experts = old_expert_location_metadata.num_local_physical_experts
    num_gpu_per_node = world_size // nnodes

    missing_logical_experts_by_layers: Dict[int, List[int]] = {}

    for layer_id in update_layer_ids:
        old_map = old_expert_location_metadata.physical_to_logical_map_cpu[
            layer_id
        ].tolist()
        new_map = new_expert_location_metadata.physical_to_logical_map_cpu[
            layer_id
        ].tolist()
        if old_map == new_map:
            continue
        if workspace_mb <= 0 and temp_buffers is None:
            temp_buffers = create_temp_buffers(
                routed_experts_weights_of_layer[layer_id]
            )
        missing_logical_experts_info: List[int] = []
        update_expert_weights_single_layer(
            routed_experts_weights=routed_experts_weights_of_layer[layer_id],
            temp_buffers=temp_buffers,
            old_physical_to_logical_map=old_map,
            new_physical_to_logical_map=new_map,
            num_local_physical_experts=num_local_physical_experts,
            num_gpu_per_node=num_gpu_per_node,
            rank=rank,
            world_size=world_size,
            missing_logical_experts_info=missing_logical_experts_info,
            log_metrics=log_metrics,
            workspace=workspace,
        )
        if len(missing_logical_experts_info) > 0:
            missing_logical_experts_by_layers[layer_id] = missing_logical_experts_info
    return missing_logical_experts_by_layers


def create_temp_buffers(sample_tensors):
    return [
        (
            torch.empty_like(t)
            if _is_dense(t[0])
            else torch.empty_like(t, memory_format=torch.contiguous_format)
        )
        for t in sample_tensors
    ]


def _is_dense(t: torch.Tensor) -> bool:
    """Whether `t` covers its memory without gaps, so P2P can move it as is."""
    expected = 1
    for stride, size in sorted(zip(t.stride(), t.shape)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True


def _int64_view(t: torch.Tensor) -> Optional[torch.Tensor]:
    size = t.element_size()
    if t.dim() == 0 or t.stride(-1) != 1 or t.shape[-1] * size % 8:
        return None
    if any(stride * size % 8 for stride in t.stride()[:-1]):
        return None
    if t.storage_offset() * size % 8:
        return None
    return t.view(torch.int64)


_P2P_DTYPES = {
    1: torch.uint8,
    2: torch.float16,
    4: torch.int32,
    8: torch.int64,
}


def _p2p_tensor_view(tensor: torch.Tensor) -> torch.Tensor:
    # P2P moves bit patterns, not values. Use equally sized NCCL-supported
    # dtypes; NCCL has no 16-bit integer type, so two-byte tensors use FP16.
    return tensor.view(_P2P_DTYPES[tensor.element_size()])


class _MigrationWorkspace:
    """One lazy byte allocation, reused across rounds, tensors and layers."""

    def __init__(self, budget_bytes: int):
        self.budget_bytes = budget_bytes
        self.buffer = None

    def reserve(self, nbytes: int, device: torch.device):
        assert nbytes <= self.budget_bytes
        if nbytes and (self.buffer is None or self.buffer.numel() < nbytes):
            # Drop the previous allocation before growing at a layer boundary.
            self.buffer = None
            self.buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)


def _copy_expert_tile(
    expert: torch.Tensor, buffer: torch.Tensor, start: int, *, writeback: bool = False
):
    """Copy a logical flattened interval without materializing a strided expert.

    Decompose only the two interval boundaries recursively; the middle of each
    dimension is one rectangular view. copy_ handles its strides in either
    direction, including transposed and domain-strided FP8 storage.
    """
    if expert.is_contiguous():
        view = expert.view(-1)[start : start + buffer.numel()]
        if writeback:
            view.copy_(buffer)
        else:
            buffer.copy_(view)
        return
    if start == 0 and buffer.numel() == expert.numel():
        view = buffer.view(expert.shape)
        if writeback:
            expert.copy_(view)
        else:
            view.copy_(expert)
        return

    row_size = expert[0].numel()
    end = start + buffer.numel()
    first, offset = divmod(start, row_size)
    if offset:
        count = min(row_size - offset, end - start)
        _copy_expert_tile(expert[first], buffer[:count], offset, writeback=writeback)
        buffer = buffer[count:]
        first += 1
    rows, tail = divmod(buffer.numel(), row_size)
    count = rows * row_size
    if rows:
        _copy_expert_tile(
            expert[first : first + rows], buffer[:count], 0, writeback=writeback
        )
    if tail:
        _copy_expert_tile(expert[first + rows], buffer[count:], 0, writeback=writeback)


def _copy_transfer_tile(
    weight, buffer, start, entries, indices, *, writeback=False, fanout=()
):
    """Gather/scatter a rectangular tile directly into/from workspace storage."""
    end = start + buffer.shape[1]
    rect = None
    if indices is not None:
        if weight[0].is_contiguous():
            rect = weight.view(weight.shape[0], -1)[:, start:end]
        else:
            row_size = weight[0][0].numel()
            if start % row_size == 0 and end % row_size == 0:
                rect = weight[:, start // row_size : end // row_size]
    if rect is not None:
        # Integer views preserve every bit (FP8 NaNs included) and support
        # indexing on CPU as well as CUDA, without dtype conversions.
        wide = _int64_view(rect)
        if wide is not None:
            rect = wide
        else:
            dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
                weight.element_size()
            ]
            rect = rect.view(dtype)
        staged = buffer.view(rect.dtype).view(len(entries), *rect.shape[1:])
        if writeback:
            rect.index_copy_(0, indices, staged)
            # Only replica fanout needs individual copies; primary destinations
            # above consume the staged rows directly, without index_select temps.
            for row, dst in fanout:
                rect[dst].copy_(staged[row])
        else:
            torch.index_select(rect, 0, indices, out=staged)
        return
    # Sub-row strided tiles (or a budget too small for GPU indices).
    for row, entry in enumerate(entries):
        slots = entry.dst_slots if writeback else [entry.src_slot]
        for slot in slots:
            _copy_expert_tile(weight[slot], buffer[row], start, writeback=writeback)


def update_expert_weights_single_layer(
    routed_experts_weights: List[torch.Tensor],
    temp_buffers: Optional[List[torch.Tensor]],
    old_physical_to_logical_map: List[int],
    new_physical_to_logical_map: List[int],
    num_local_physical_experts: int,
    num_gpu_per_node: int,
    rank: int,
    world_size: Optional[int] = None,
    missing_logical_experts_info: Optional[List[int]] = None,
    debug: bool = False,
    log_metrics: bool = False,
    group: Optional[torch.distributed.ProcessGroup] = None,
    workspace: Optional[_MigrationWorkspace] = None,
):
    """Migrate in place, snapshotting every input before publishing a round.

    All peers use identical logical coordinates. A scatter therefore cannot
    destroy a source needed by a later tile, even across rank/local cycles.
    The caller may supply legacy buffers; bounded migration does not use them.
    """
    # Keep the NPU adapter and the explicit A/B baseline on the original path.
    workspace_mb = envs.SGLANG_EPLB_MIGRATION_WORKSPACE_MB.get()
    if workspace_mb < -1:
        raise ValueError("SGLANG_EPLB_MIGRATION_WORKSPACE_MB must be >= -1")
    if old_physical_to_logical_map == new_physical_to_logical_map:
        return [] if debug else None
    if _is_npu or workspace_mb <= 0:
        return _update_expert_weights_single_layer_legacy(
            routed_experts_weights,
            (
                temp_buffers
                if temp_buffers is not None
                else create_temp_buffers(routed_experts_weights)
            ),
            old_physical_to_logical_map,
            new_physical_to_logical_map,
            num_local_physical_experts,
            num_gpu_per_node,
            rank,
            world_size,
            missing_logical_experts_info,
            debug,
            log_metrics,
            group,
        )

    assert all(t.shape[0] == num_local_physical_experts for t in routed_experts_weights)
    plan = build_expert_transfer_plan(
        old_physical_to_logical_map,
        new_physical_to_logical_map,
        num_local_physical_experts,
        num_gpu_per_node,
    )
    local = plan.ranks[rank]
    recvs, sends = local.remote_recvs, local.remote_sends
    elastic_state = ElasticEPStateManager.instance()
    if elastic_state is not None and missing_logical_experts_info is not None:
        active = elastic_state.active_ranks_cpu
        missing_logical_experts_info.extend(
            recv.logical_id for recv in recvs if not active[recv.src_rank]
        )
        recvs = [recv for recv in recvs if active[recv.src_rank]]
        sends = [send for send in sends if active[send.dst_rank]]
    if not (local.local_copies or recvs or sends):
        return [f"{local=}"] if debug else None

    if workspace is None:
        workspace = _MigrationWorkspace(workspace_mb * 1024 * 1024)
    sizes = [(t[0].numel(), t.element_size()) for t in routed_experts_weights]
    if not sizes:
        return [] if debug else None
    row_sizes = [
        prod(t.shape[2:]) if t.dim() >= 2 else 1 for t in routed_experts_weights
    ]
    counts_by_rank = [p.stage_counts for p in plan.ranks]
    index_bytes = max(p.index_bytes for p in plan.ranks)
    minimum = max(
        (
            sum(align_workspace(count * size) for count in counts)
            for counts in counts_by_rank
            for numel, size in sizes
            if numel
        ),
        default=0,
    )
    # Index storage is part of the hard budget. Decide from the GLOBAL plan so
    # ranks with different fanout/strides still use identical tile coordinates.
    if index_bytes + minimum > workspace.budget_bytes:
        index_bytes = 0
    rounds = plan_transfer_tiles(
        sizes,
        plan.max_staged_slots,
        workspace.budget_bytes - index_bytes,
        row_sizes=row_sizes,
        stage_counts=counts_by_rank,
    )
    local = RankTransferPlan(local.local_copies, recvs, sends)
    groups = (
        ([("local", rank, local.local_copies)] if local.local_copies else [])
        + [("recv", peer, entries) for peer, entries in local.recv_peers]
        + [("send", peer, entries) for peer, entries in local.send_peers]
    )
    compact_bytes = sum(
        align_workspace(len(entries) * numel * size)
        for _, _, entries in groups
        for numel, size in sizes
    )
    # Reserve once; neither tile views nor completed Work objects can pin an
    # older allocation while the workspace grows.
    workspace.reserve(
        min(workspace.budget_bytes, index_bytes + compact_bytes),
        routed_experts_weights[0].device,
    )
    indices = []
    cpu_indices = []
    for kind, _, entries in groups:
        gather = scatter = None
        if index_bytes:
            for is_gather in (True, False):
                if (is_gather and kind == "recv") or (not is_gather and kind == "send"):
                    continue
                first = len(cpu_indices)
                cpu_indices.extend(
                    entry.src_slot if is_gather else entry.dst_slots[0]
                    for entry in entries
                )
                view = workspace.buffer[first * 8 : len(cpu_indices) * 8].view(
                    torch.int64
                )
                if is_gather:
                    gather = view
                else:
                    scatter = view
        indices.append((gather, scatter))
    if cpu_indices:
        workspace.buffer[: len(cpu_indices) * 8].view(torch.int64).copy_(
            torch.tensor(cpu_indices, dtype=torch.int64, device="cpu")
        )
    fanouts = [
        (
            [
                (row, dst)
                for row, entry in enumerate(entries)
                for dst in entry.dst_slots[1:]
            ]
            if kind != "send"
            else []
        )
        for kind, _, entries in groups
    ]
    if _LOG_INPUT:
        logger.info("EPLB bounded migration rank=%s plan=%s", rank, local)
    batch_chunk_size = envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.get()
    if batch_chunk_size <= 0:
        raise ValueError("SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE must be positive")
    world_size = world_size or len(plan.ranks)
    nbytes_by_direction = defaultdict(lambda: [0] * world_size)
    for tiles in rounds:
        staged = []
        ops_by_chunk = defaultdict(list)
        offset = index_bytes
        for (kind, peer, entries), (gather, scatter), fanout in zip(
            groups, indices, fanouts
        ):
            first = offset
            buffers = []
            for i, start, end in tiles:
                weight = routed_experts_weights[i]
                nbytes = len(entries) * (end - start) * weight.element_size()
                buffer = (
                    workspace.buffer[offset : offset + nbytes]
                    .view(weight.dtype)
                    .view(len(entries), end - start)
                )
                offset += align_workspace(nbytes)
                buffers.append((i, start, buffer))
                if kind != "recv":
                    _copy_transfer_tile(weight, buffer, start, entries, gather)
            if kind != "send":
                staged.append((entries, scatter, buffers, fanout))
            if kind != "local":
                # All tensors for this peer share one aligned byte message,
                # including compact Tier A's entire layer. The padding/ordering
                # is identical on the sender and receiver, even after filtering.
                src, dst = (rank, peer) if kind == "send" else (peer, rank)
                distance = (dst - src) % world_size
                ops_by_chunk[(distance - 1) // batch_chunk_size].append(
                    P2POp(
                        (
                            torch.distributed.isend
                            if kind == "send"
                            else torch.distributed.irecv
                        ),
                        workspace.buffer[first:offset],
                        peer,
                        group,
                    )
                )
        # Each directed edge has the SAME distance on both endpoints. Every
        # rank traverses these chunks in global order before any writeback;
        # EP <= batch_chunk_size + 1 uses one NCCL batch per round.
        for chunk in range((world_size - 1 + batch_chunk_size - 1) // batch_chunk_size):
            ops = ops_by_chunk.get(chunk, ())
            if log_metrics:
                for op in ops:
                    nbytes_by_direction[_get_direction_from_op(op)][
                        op.peer
                    ] += op.tensor.nbytes
            if ops:
                for req in torch.distributed.batch_isend_irecv(ops):
                    req.wait()
        for entries, scatter, buffers, fanout in staged:
            for i, start, buffer in buffers:
                _copy_transfer_tile(
                    routed_experts_weights[i],
                    buffer,
                    start,
                    entries,
                    scatter,
                    writeback=True,
                    fanout=fanout,
                )

    if log_metrics:
        _log_p2p_nbytes(nbytes_by_direction, num_gpu_per_node, rank // num_gpu_per_node)
    return [f"{local=}"] if debug else None


def _update_expert_weights_single_layer_legacy(
    routed_experts_weights: List[torch.Tensor],
    temp_buffers: List[torch.Tensor],
    old_physical_to_logical_map: List[int],  # (num_physical_Experts,)
    new_physical_to_logical_map: List[int],  # (num_physical_Experts,)
    num_local_physical_experts: int,
    num_gpu_per_node: int,
    rank: int,
    world_size: Optional[int] = None,
    missing_logical_experts_info: Optional[List[int]] = None,
    debug: bool = False,
    log_metrics: bool = False,
    group: Optional[torch.distributed.ProcessGroup] = None,
):
    assert all(
        tensor.shape[0] == num_local_physical_experts
        for tensor in routed_experts_weights
    ), f"{num_local_physical_experts=} {[x.shape for x in routed_experts_weights]=}"
    assert isinstance(old_physical_to_logical_map, list)
    assert isinstance(new_physical_to_logical_map, list)

    if _LOG_INPUT:
        logger.info(
            "update_expert_weights_single_layer "
            f"{[x.shape for x in routed_experts_weights]=} "
            f"{[x.shape for x in temp_buffers]=} "
            f"{old_physical_to_logical_map=} "
            f"{new_physical_to_logical_map=} "
            f"{num_local_physical_experts=} "
            f"{num_gpu_per_node=} "
            f"{rank=} "
            f"{world_size=} "
        )

    output_logs = [] if debug else None

    num_physical_experts = len(old_physical_to_logical_map)
    num_tensors = len(routed_experts_weights)
    # Sends need each expert's slice dense; stage tensors whose slices are not
    # (e.g. Mega MoE weights localized across locality domains), moving them
    # through int64 views when every layout allows it.
    routed_experts_weights = list(routed_experts_weights)
    temp_buffers = list(temp_buffers)
    send_weights = list(routed_experts_weights)
    for i, weight in enumerate(routed_experts_weights):
        if _is_dense(weight[0]):
            continue
        send = torch.empty_like(weight, memory_format=torch.contiguous_format)
        views = [_int64_view(t) for t in (weight, temp_buffers[i], send)]
        if all(v is not None for v in views):
            routed_experts_weights[i], temp_buffers[i], send = views
        send_weights[i] = send.copy_(routed_experts_weights[i])

    self_node_id = rank // num_gpu_per_node

    local_expert_location_range = (
        rank * num_local_physical_experts,
        (rank + 1) * num_local_physical_experts,
    )

    # Destination slot per p2p recv entry, so dropping a recv drops its copy too.
    recv_dst_by_info_index: Dict[int, int] = {}

    def _entrypoint():
        # List[Tuple[logical_expert_id, List[P2POp]]]
        p2p_op_infos: List[Tuple[int, List[P2POp]]] = []
        # List[Tuple[temp_buffers_expert_location, routed_experts_weights_expert_location]]
        buffer2weight_copy_infos: List[Tuple[int, int]] = []

        _handle_recv(buffer2weight_copy_infos, p2p_op_infos)
        _create_isend_ops(p2p_op_infos)
        _filter_p2p_ops(p2p_op_infos, buffer2weight_copy_infos)
        _execute_p2p_ops(p2p_op_infos)
        _execute_buffer2weight_copies(buffer2weight_copy_infos)

        if log_metrics:
            _log_p2p_op_metrics(
                p2p_op_infos,
                world_size=world_size,
                num_gpu_per_node=num_gpu_per_node,
                self_node_id=self_node_id,
            )

        if debug:
            output_logs.append(f"{p2p_op_infos=}")
            output_logs.append(f"{buffer2weight_copy_infos=}")

    def _handle_recv(buffer2weight_copy_infos, p2p_op_infos):
        for dst_expert_location in range(*local_expert_location_range):
            _handle_recv_of_dst_expert_location(
                dst_expert_location, buffer2weight_copy_infos, p2p_op_infos
            )

    def _handle_recv_of_dst_expert_location(
        dst_expert_location: int, buffer2weight_copy_infos, p2p_op_infos
    ):
        logical_expert_id = new_physical_to_logical_map[dst_expert_location]

        # case 1: unchanged
        if old_physical_to_logical_map[dst_expert_location] == logical_expert_id:
            if debug:
                output_logs.append(
                    f"handle_recv_of_dst_expert_location {dst_expert_location=} case=unchanged"
                )
            return

        # case 2: same-gpu
        for src_expert_location in range(*local_expert_location_range):
            if old_physical_to_logical_map[src_expert_location] == logical_expert_id:
                for i in range(num_tensors):
                    _get_tensor(temp_buffers, i, dst_expert_location).copy_(
                        _get_tensor(routed_experts_weights, i, src_expert_location)
                    )
                buffer2weight_copy_infos.append(
                    (dst_expert_location, dst_expert_location)
                )
                if debug:
                    output_logs.append(
                        f"handle_recv_of_dst_expert_location {dst_expert_location=} case=same-gpu {src_expert_location=}"
                    )
                return

        # case 3: free-rider
        for src_expert_location in range(
            rank * num_local_physical_experts, dst_expert_location
        ):
            if new_physical_to_logical_map[src_expert_location] == logical_expert_id:
                buffer2weight_copy_infos.append(
                    (src_expert_location, dst_expert_location)
                )
                if debug:
                    output_logs.append(
                        f"handle_recv_of_dst_expert_location {dst_expert_location=} case=free-rider {src_expert_location=}"
                    )
                return

        same_node_mapping, cross_node_mapping, need_comm_self_node_dst_ranks = (
            _compute_comm_info(logical_expert_id=logical_expert_id)
        )

        # case 4: same-node
        if rank in need_comm_self_node_dst_ranks:
            chosen_src_rank = same_node_mapping.chunk_value_from_element_value(
                element_value=rank
            )
            _create_p2p_recv_and_buffer2weight_copy(
                buffer2weight_copy_infos,
                p2p_op_infos,
                src_rank=chosen_src_rank,
                logical_expert_id=logical_expert_id,
                dst_expert_location=dst_expert_location,
            )
            if debug:
                output_logs.append(
                    f"handle_recv_of_dst_expert_location {dst_expert_location=} case=same-node {chosen_src_rank=}"
                )
            return

        # case 5: cross-node
        # Future work: can optimize when there are multiple ranks in the same dst node that uses the same logical expert
        chosen_src_rank = cross_node_mapping.chunk_value_from_element_value(
            element_value=rank
        )
        _create_p2p_recv_and_buffer2weight_copy(
            buffer2weight_copy_infos,
            p2p_op_infos,
            src_rank=chosen_src_rank,
            logical_expert_id=logical_expert_id,
            dst_expert_location=dst_expert_location,
        )
        if debug:
            output_logs.append(
                f"handle_recv_of_dst_expert_location {dst_expert_location=} case=cross-node {chosen_src_rank=}"
            )
        return

    def _create_p2p_recv_and_buffer2weight_copy(
        buffer2weight_copy_infos,
        p2p_op_infos,
        *,
        logical_expert_id: int,
        src_rank: int,
        dst_expert_location: int,
    ):
        recv_dst_by_info_index[len(p2p_op_infos)] = dst_expert_location
        p2p_op_infos.append(
            (
                logical_expert_id,
                [
                    P2POp(
                        op=torch.distributed.irecv,
                        tensor=_p2p_tensor_view(
                            _get_tensor(temp_buffers, i, dst_expert_location)
                        ),
                        peer=src_rank,
                        group=group,
                    )
                    for i in range(num_tensors)
                ],
            )
        )
        buffer2weight_copy_infos.append((dst_expert_location, dst_expert_location))

    def _create_isend_ops(p2p_op_infos):
        handled_logical_expert_ids = set()
        for src_expert_location in range(*local_expert_location_range):
            logical_expert_id = old_physical_to_logical_map[src_expert_location]

            if logical_expert_id in handled_logical_expert_ids:
                continue
            handled_logical_expert_ids.add(logical_expert_id)

            _create_isend_ops_of_logical_expert_id(
                logical_expert_id, src_expert_location, p2p_op_infos
            )

    def _create_isend_ops_of_logical_expert_id(
        logical_expert_id, src_expert_location, p2p_op_infos
    ):
        same_node_mapping, cross_node_mapping, need_comm_self_node_dst_ranks = (
            _compute_comm_info(logical_expert_id=logical_expert_id)
        )

        same_node_dst_ranks = same_node_mapping.element_values_from_chunk_value(
            chunk_value=rank
        )
        cross_node_dst_ranks = cross_node_mapping.element_values_from_chunk_value(
            chunk_value=rank
        )
        all_dst_ranks = same_node_dst_ranks + cross_node_dst_ranks

        if debug:
            output_logs.append(
                f"create_isend_ops_of_logical_expert_id {logical_expert_id=} {src_expert_location=} {same_node_dst_ranks=} {cross_node_dst_ranks=}"
            )

        p2p_op_infos.append(
            (
                logical_expert_id,
                [
                    P2POp(
                        op=torch.distributed.isend,
                        tensor=_p2p_tensor_view(
                            _get_tensor(send_weights, i, src_expert_location)
                        ),
                        peer=dst_rank,
                        group=group,
                    )
                    for dst_rank in all_dst_ranks
                    for i in range(num_tensors)
                ],
            )
        )

    def _compute_comm_info(logical_expert_id: int):
        all_src_ranks = _deduplicate_ordered(
            [
                x // num_local_physical_experts
                for x in range(num_physical_experts)
                if old_physical_to_logical_map[x] == logical_expert_id
            ]
        )
        all_src_nodes = [x // num_gpu_per_node for x in all_src_ranks]
        self_node_src_ranks = [
            x for x in all_src_ranks if x // num_gpu_per_node == self_node_id
        ]

        need_comm_dst_ranks = _deduplicate_ordered(
            [
                x // num_local_physical_experts
                for x in range(num_physical_experts)
                if new_physical_to_logical_map[x] == logical_expert_id
                and x // num_local_physical_experts not in all_src_ranks
            ]
        )
        need_comm_self_node_dst_ranks = (
            [x for x in need_comm_dst_ranks if x // num_gpu_per_node == self_node_id]
            if len(self_node_src_ranks) > 0
            else []
        )
        need_comm_cross_node_dst_ranks = [
            x
            for x in need_comm_dst_ranks
            if (x // num_gpu_per_node) not in all_src_nodes
        ]

        same_node_mapping = _ChunkUtils(
            chunk_values=self_node_src_ranks,
            element_values=need_comm_self_node_dst_ranks,
        )

        cross_node_mapping = _ChunkUtils(
            chunk_values=all_src_ranks,
            element_values=need_comm_cross_node_dst_ranks,
        )

        return same_node_mapping, cross_node_mapping, need_comm_self_node_dst_ranks

    def _filter_p2p_ops(p2p_op_infos, buffer2weight_copy_infos):
        elastic_ep_state = ElasticEPStateManager.instance()
        if elastic_ep_state is not None and missing_logical_experts_info is not None:
            # Filter out inactive P2P ops and record missing expert IDs in missing_logical_experts_info
            is_active = elastic_ep_state.active_ranks_cpu
            unreceived_slots = set()
            for i, (logical_expert_id, ops) in enumerate(p2p_op_infos):
                has_isend = any(op.op == torch.distributed.isend for op in ops)
                has_irecv = any(op.op == torch.distributed.irecv for op in ops)
                assert not (has_isend and has_irecv), (
                    "Each p2p_op_infos entry is expected to contain only send "
                    "or only recv ops."
                )

                if has_isend:
                    p2p_op_infos[i] = (
                        logical_expert_id,
                        [op for op in ops if is_active[op.peer]],
                    )
                elif has_irecv:
                    if any(not is_active[op.peer] for op in ops):
                        missing_logical_experts_info.append(logical_expert_id)
                        p2p_op_infos[i] = (logical_expert_id, [])
                        unreceived_slots.add(recv_dst_by_info_index[i])

            # A dropped recv's copy would publish a stale reused buffer over a live
            # slot. Free-riders share the buffer, so key on the source.
            buffer2weight_copy_infos[:] = [
                (src, dst)
                for src, dst in buffer2weight_copy_infos
                if src not in unreceived_slots
            ]

    def _execute_p2p_ops(p2p_op_infos):
        sorted_infos = sorted(p2p_op_infos, key=lambda info: info[0])
        p2p_ops = [op for _, ops in sorted_infos for op in ops]
        if len(p2p_ops) == 0:
            return

        # Submit P2P ops in batches to prevent NCCL/RCCL GPU-side accumulation
        # hangs on large rebalances. All ranks use the same expert_id ranges
        # (based on num_physical_experts) so matching send/recv pairs land in
        # the same batch. Set batch_chunk_size >= num_physical_experts to disable.
        batch_chunk_size = envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.get()
        ops_by_expert = {eid: ops for eid, ops in sorted_infos}
        for start in range(0, num_physical_experts, batch_chunk_size):
            batch_ops = []
            for eid in range(
                start, min(start + batch_chunk_size, num_physical_experts)
            ):
                if eid in ops_by_expert:
                    batch_ops.extend(ops_by_expert[eid])
            if batch_ops:
                reqs = torch.distributed.batch_isend_irecv(batch_ops)
                for req in reqs:
                    req.wait()

    def _execute_buffer2weight_copies(buffer2weight_copy_infos):
        for (
            temp_buffers_expert_location,
            routed_experts_weights_expert_location,
        ) in buffer2weight_copy_infos:
            for i in range(num_tensors):
                _get_tensor(
                    routed_experts_weights, i, routed_experts_weights_expert_location
                ).copy_(_get_tensor(temp_buffers, i, temp_buffers_expert_location))

    def _get_tensor(tensors, tensor_index: int, expert_location: int) -> torch.Tensor:
        return tensors[tensor_index][_get_local_expert_location(expert_location)]

    def _get_local_expert_location(expert_location: int) -> int:
        assert (
            local_expert_location_range[0]
            <= expert_location
            < local_expert_location_range[1]
        )
        return expert_location % num_local_physical_experts

    _entrypoint()

    return output_logs


class _ChunkUtils:
    def __init__(self, *, chunk_values: List, element_values: List):
        self.chunk_values = chunk_values
        self.element_values = element_values

    def chunk_value_from_element_value(self, element_value):
        chunk_index = self._chunk_index_from_element_index(
            num_elements=len(self.element_values),
            num_chunks=len(self.chunk_values),
            element_index=self.element_values.index(element_value),
        )
        return self.chunk_values[chunk_index]

    def element_values_from_chunk_value(self, chunk_value) -> List:
        if len(self.element_values) == 0:
            return []
        element_slice = self._element_slice_from_chunk_index(
            num_elements=len(self.element_values),
            num_chunks=len(self.chunk_values),
            chunk_index=self.chunk_values.index(chunk_value),
        )
        return self.element_values[element_slice]

    @staticmethod
    def _chunk_index_from_element_index(
        num_elements: int, num_chunks: int, element_index: int
    ) -> int:
        short_chunk_size, num_long_chunks = divmod(num_elements, num_chunks)
        num_elements_for_long_chunks = num_long_chunks * (short_chunk_size + 1)
        if element_index < num_elements_for_long_chunks:
            return element_index // (short_chunk_size + 1)
        else:
            return (
                num_long_chunks
                + (element_index - num_elements_for_long_chunks) // short_chunk_size
            )

    @staticmethod
    def _element_slice_from_chunk_index(
        num_elements: int, num_chunks: int, chunk_index: int
    ) -> slice:
        short_chunk_size, num_long_chunks = divmod(num_elements, num_chunks)
        start = chunk_index * short_chunk_size + min(chunk_index, num_long_chunks)
        end = start + short_chunk_size + int(chunk_index < num_long_chunks)
        return slice(start, end)


def _deduplicate_ordered(arr: List[int]):
    output = []
    for item in arr:
        if len(output) == 0 or item != output[-1]:
            output.append(item)
    return output


def _log_p2p_op_metrics(
    p2p_op_infos: List[Tuple[int, List[P2POp]]],
    num_gpu_per_node: int,
    world_size: int,
    self_node_id: int,
):
    all_ops = [op for _, ops in p2p_op_infos for op in ops]
    nbytes_by_direction = {}
    for direction, ops in _group_by(all_ops, _get_direction_from_op).items():
        nbytes_of_gpu = [0] * world_size
        for op in ops:
            nbytes_of_gpu[op.peer] += op.tensor.nbytes
        nbytes_by_direction[direction] = nbytes_of_gpu
    _log_p2p_nbytes(nbytes_by_direction, num_gpu_per_node, self_node_id)


def _log_p2p_nbytes(nbytes_by_direction, num_gpu_per_node, self_node_id):
    text = ""
    for direction, nbytes_of_gpu in nbytes_by_direction.items():
        nbytes_of_gpu = torch.tensor(nbytes_of_gpu, dtype=torch.int64)

        nbytes_of_node = einops.reduce(
            nbytes_of_gpu,
            "(num_nodes num_gpu_per_node) -> num_nodes",
            num_gpu_per_node=num_gpu_per_node,
            reduction="sum",
        )

        nbytes_curr_node = nbytes_of_node[self_node_id]
        nbytes_cross_node = torch.sum(nbytes_of_node) - nbytes_curr_node

        text += (
            f"{direction}_nbytes_of_gpu={nbytes_of_gpu.tolist()} "
            f"{direction}_nbytes_of_node={nbytes_of_node.tolist()} "
            f"{direction}_nbytes_curr_node={nbytes_curr_node.item()} "
            f"{direction}_nbytes_cross_node={nbytes_cross_node.item()} "
        )

    logger.info(f"[ExpertLocationUpdater] {text}")


def _get_direction_from_op(op: P2POp):
    if op.op == torch.distributed.isend:
        return "isend"
    if op.op == torch.distributed.irecv:
        return "irecv"
    raise NotImplementedError


def _group_by(items, keyfunc):
    ans = defaultdict(list)
    for item in items:
        ans[keyfunc(item)].append(item)
    return dict(ans)
