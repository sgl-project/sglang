# Copyright 2023-2024 SGLang Team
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

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence

import torch
import torch.distributed
import torch.nn.functional as F

from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_parallel,
    get_resources,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


def _scale_published_ep_size() -> bool:
    from sglang.srt.runtime_context import get_context

    return any(
        src.startswith("elastic_ep.") and "ep_size" in fields
        for src, fields in get_context().overrides_log()
    )


def get_eplb_group() -> torch.distributed.ProcessGroup | None:
    """Reuse NPU TP for non-elastic, PP=1 EPLB when TP spans WORLD."""
    if get_device().device != "npu" or get_exec().moe.elastic_ep_backend is not None:
        return None
    parallel = get_parallel()
    # Statistics use global ranks and root 0, so TP must cover the whole WORLD.
    if parallel.pp_size != 1 or parallel.tp_size != torch.distributed.get_world_size():
        return None
    return parallel.tp_group.device_group


def _prefer_same_node_experts() -> bool:
    from sglang.srt.elastic_ep.elastic_ep import elastic_expanded_world_enabled

    # Offset joiners: single-rank subprocess -> divide-by-zero in _find_nearest_expert.
    # A scale-published width no longer tiles the launch nodes (ep_size // nnodes).
    if get_exec().moe.is_ep_offset_joiner or _scale_published_ep_size():
        return False
    return not elastic_expanded_world_enabled()


def _compute_elastic_expert_layout(
    base_num_physical_experts: int,
    initial_ep_size: int,
    effective_ep_size: int,
) -> tuple[int, int]:
    assert base_num_physical_experts % initial_ep_size == 0
    num_local_physical_experts = base_num_physical_experts // initial_ep_size
    return (
        num_local_physical_experts * effective_ep_size,
        num_local_physical_experts,
    )


@dataclass
class ExpertLocationMetadata:
    physical_to_logical_map: torch.Tensor  # (layers, num_physical_experts)
    physical_to_logical_map_cpu: torch.Tensor
    logical_to_all_physical_map: torch.Tensor  # (layers, num_logical_experts, X)
    logical_to_all_physical_map_cpu: torch.Tensor  # CPU copy for performance
    logical_to_all_physical_map_num_valid: torch.Tensor  # (layers, num_logical_experts)
    ep_size: int
    # (layers, num_logical_experts)
    logical_to_rank_dispatch_physical_map: Optional[torch.Tensor]
    # layer_id -> per-layer state an EvenMoE placement plan publishes for its
    # routing half (carried into PlacementSnapshot.metadata; see adapters.sglang).
    mlb_routing_metadata: dict = field(default_factory=dict)
    # dispatch algorithm -> int32 (map, replica count), built on first use by mega_gate_maps
    _mega_gate_maps: dict = field(default_factory=dict, init=False, repr=False)

    # -------------------------------- properties ------------------------------------

    @property
    def num_layers(self) -> int:
        return self.physical_to_logical_map.shape[0]

    @property
    def num_physical_experts(self) -> int:
        return self.physical_to_logical_map.shape[1]

    @property
    def num_local_physical_experts(self) -> int:
        ans, remainder = divmod(self.num_physical_experts, self.ep_size)
        assert remainder == 0
        return ans

    @property
    def num_logical_experts(self) -> int:
        return self.logical_to_all_physical_map.shape[1]

    def __post_init__(self):
        num_layers_0, num_physical_experts_0 = self.physical_to_logical_map.shape
        num_layers_1, num_logical_experts_0, num_physical_experts_1 = (
            self.logical_to_all_physical_map.shape
        )
        num_layers_2, num_logical_experts_1 = (
            self.logical_to_all_physical_map_num_valid.shape
        )
        assert num_layers_0 == num_layers_1 == num_layers_2
        assert num_logical_experts_0 == num_logical_experts_1
        assert num_physical_experts_1 >= num_physical_experts_0, (
            f"fan-out {num_physical_experts_1} narrower than the live width "
            f"{num_physical_experts_0}"
        )

    # -------------------------------- construction ------------------------------------

    @staticmethod
    def init_trivial(model_config: ModelConfig, moe_ep_rank: int):
        """Trivial location - logical expert i corresponds to physical expert i"""
        common = ExpertLocationMetadata._init_common(model_config)

        if common is None:
            return None

        num_physical_experts = common["num_physical_experts"]
        model_config_for_expert_location = common["model_config_for_expert_location"]
        num_layers = model_config_for_expert_location.num_layers
        num_logical_experts = model_config_for_expert_location.num_logical_experts

        physical_to_logical_map = build_trivial_physical_to_logical_map(
            base_num_physical_experts=common["base_num_physical_experts"],
            num_physical_experts=num_physical_experts,
            num_layers=num_layers,
            num_logical_experts=num_logical_experts,
        )

        return ExpertLocationMetadata.init_by_mapping(
            model_config,
            physical_to_logical_map=physical_to_logical_map,
            moe_ep_rank=moe_ep_rank,
        )

    @staticmethod
    def init_by_mapping(
        model_config: ModelConfig,
        physical_to_logical_map,
        moe_ep_rank: int = None,
    ):
        if not isinstance(physical_to_logical_map, torch.Tensor):
            physical_to_logical_map = torch.tensor(physical_to_logical_map)
        physical_to_logical_map = physical_to_logical_map.to(get_device().device)

        common = ExpertLocationMetadata._init_common(model_config)

        if common is None:
            return None

        model_config_for_expert_location = common["model_config_for_expert_location"]
        if common["num_physical_experts"] > common["base_num_physical_experts"]:
            if physical_to_logical_map.shape[-1] == common["base_num_physical_experts"]:
                physical_to_logical_map = append_trivial_expert_slots(
                    physical_to_logical_map,
                    common["num_physical_experts"]
                    - common["base_num_physical_experts"],
                    model_config_for_expert_location.num_logical_experts,
                )
            assert physical_to_logical_map.shape[-1] == common["num_physical_experts"]
        logical_to_all_physical_map = _compute_logical_to_all_physical_map(
            physical_to_logical_map=physical_to_logical_map,
            num_logical_experts=model_config_for_expert_location.num_logical_experts,
            ep_size=common["ep_size"],
            moe_ep_rank=moe_ep_rank,
        )

        return ExpertLocationMetadata._init_raw(
            ep_size=common["ep_size"],
            physical_to_logical_map=physical_to_logical_map,
            logical_to_all_physical_map=logical_to_all_physical_map,
            moe_ep_rank=moe_ep_rank,
            physical_capacity=common["physical_capacity"],
        )

    @staticmethod
    def init_by_eplb(
        model_config: ModelConfig,
        logical_count: torch.Tensor,
        *,
        use_flat_topology: bool = False,
        moe_load_balancer=None,
    ):
        if not isinstance(logical_count, torch.Tensor):
            logical_count = torch.tensor(logical_count)
        if len(logical_count.shape) == 2:
            logical_count = logical_count.unsqueeze(0)
        logical_count = logical_count.to(get_device().device)

        common = ExpertLocationMetadata._init_common(model_config)

        if common is None:
            return None

        model_config_for_expert_location = common["model_config_for_expert_location"]
        num_physical_experts = common["num_physical_experts"]
        num_groups = model_config_for_expert_location.num_groups
        num_nodes = 1 if use_flat_topology else get_parallel().nnodes

        mlb_routing_metadata = None
        if moe_load_balancer is None:
            from sglang.srt.eplb import eplb_algorithms

            physical_to_logical_map, logical_to_all_physical_map, expert_count = (
                eplb_algorithms.rebalance_experts(
                    tokens_per_expert=logical_count,
                    num_physical_experts=num_physical_experts,
                    num_local_physical_experts=num_physical_experts
                    // common["ep_size"],
                    num_groups=num_groups,
                    num_nodes=num_nodes,
                    algorithm=eplb_algorithms.compute_algorithm(
                        raw_algorithm=get_exec().moe.eplb_algorithm,
                        num_groups=num_groups,
                        num_nodes=num_nodes,
                    ),
                )
            )
        else:
            from evenmoe.adapters.sglang import (
                to_placement_request,
                to_sglang_maps,
            )

            from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
            from sglang.srt.runtime_context import get_context

            elastic_state = ElasticEPStateManager.instance()
            request = to_placement_request(
                logical_count,
                context=get_context(),
                num_nodes=1 if use_flat_topology else None,
                # The mask can reserve space for future ranks. Before Elastic EP
                # initializes, all ranks in this placement are healthy.
                active_ranks=(
                    elastic_state.active_ranks[: common["ep_size"]]
                    if elastic_state is not None
                    else ElasticEPStateManager.healthy_rank_state(
                        ep_size=common["ep_size"], device=get_device().device
                    )
                ),
            )
            plan = moe_load_balancer.plan_placement(request)
            maps = to_sglang_maps(plan)
            physical_to_logical_map = maps.physical_to_logical_map
            logical_to_all_physical_map = maps.logical_to_all_physical_map
            mlb_routing_metadata = maps.routing_metadata

        return ExpertLocationMetadata._init_raw(
            ep_size=common["ep_size"],
            physical_to_logical_map=physical_to_logical_map.to(get_device().device),
            logical_to_all_physical_map=logical_to_all_physical_map.to(
                get_device().device
            ),
            mlb_routing_metadata=mlb_routing_metadata,
            physical_capacity=common["physical_capacity"],
        )

    @staticmethod
    def _init_common(model_config: ModelConfig):
        model_config_for_expert_location = (
            ModelConfigForExpertLocation.from_model_config(model_config)
        )

        if model_config_for_expert_location is None:
            return None

        base_num_physical_experts = (
            model_config_for_expert_location.num_logical_experts
            + get_exec().moe.ep_num_redundant_experts
        )
        # elastic-EP scale-up rewrites ep_size on the published config
        ep_size = get_parallel().ep_size
        num_physical_experts = base_num_physical_experts
        initial_ep_size = get_parallel().elastic_ep_initial_size
        if initial_ep_size is not None:
            # Offset joiners size to the post-join cohort until a scale publishes a
            # width: its launch floor clamps a shrink, leaving the map indivisible.
            if get_exec().moe.is_ep_offset_joiner and not _scale_published_ep_size():
                ep_size = max(
                    ep_size,
                    get_parallel().ep_join_rank_offset + get_parallel().tp_size,
                )
            num_physical_experts, num_local_physical_experts = (
                _compute_elastic_expert_layout(
                    base_num_physical_experts,
                    initial_ep_size,
                    ep_size,
                )
            )
            # Fixed per process: captured graphs hold the dispatch tensors' pointers.
            physical_capacity = num_local_physical_experts * get_parallel().max_ep_size
        else:
            assert num_physical_experts % ep_size == 0
            num_local_physical_experts = num_physical_experts // ep_size
            physical_capacity = num_physical_experts

        return dict(
            model_config_for_expert_location=model_config_for_expert_location,
            base_num_physical_experts=base_num_physical_experts,
            num_physical_experts=num_physical_experts,
            num_local_physical_experts=num_local_physical_experts,
            physical_capacity=physical_capacity,
            ep_size=ep_size,
        )

    @staticmethod
    def _init_raw(
        ep_size: int,
        physical_to_logical_map: torch.Tensor,
        logical_to_all_physical_map: torch.Tensor,
        physical_capacity: Optional[int] = None,
        moe_ep_rank: Optional[int] = None,
        mlb_routing_metadata: Optional[dict] = None,
        layer_ids: Optional[Sequence[int]] = None,
    ):
        """``layer_ids`` names the model layer of each row of the maps; it
        defaults to every layer in order and is set only for a partial plan
        (a one-layer refresh)."""

        from sglang.srt.eplb.moe_load_balancer_glue import (
            get_configured_moe_load_balancer_pipeline,
            uses_coupled_placement,
        )

        num_layers, num_physical_experts = physical_to_logical_map.shape
        if physical_capacity is None:
            physical_capacity = num_physical_experts

        # Pad the fan-out, not physical_to_logical_map: a -1 there faults the gather.
        logical_to_all_physical_map_padded = F.pad(
            logical_to_all_physical_map,
            (0, physical_capacity - logical_to_all_physical_map.shape[-1]),
            value=-1,
        )

        logical_to_all_physical_map_num_valid = torch.count_nonzero(
            logical_to_all_physical_map != -1, dim=-1
        )

        pipeline = get_configured_moe_load_balancer_pipeline()
        # Only stateful physical routers need the complete replica tables.
        # Shared routing can require a placement callback (e.g. Tile Waterfill
        # sets up P2P) without changing the physical router's local candidates.
        if (
            pipeline is not None
            and not uses_coupled_placement(pipeline)
            and _needs_replica_tables(pipeline)
        ):
            mlb_routing_metadata = _with_replica_tables(
                mlb_routing_metadata,
                physical_to_logical_map,
                logical_to_all_physical_map.shape[1],
                layer_ids if layer_ids is not None else range(num_layers),
            )

        return ExpertLocationMetadata(
            physical_to_logical_map=physical_to_logical_map,
            physical_to_logical_map_cpu=physical_to_logical_map.cpu(),
            logical_to_all_physical_map=logical_to_all_physical_map_padded,
            logical_to_all_physical_map_cpu=logical_to_all_physical_map_padded.cpu(),
            logical_to_all_physical_map_num_valid=logical_to_all_physical_map_num_valid,
            ep_size=ep_size,
            logical_to_rank_dispatch_physical_map=(
                compute_logical_to_rank_dispatch_physical_map(
                    logical_to_all_physical_map=logical_to_all_physical_map,
                    ep_size=ep_size,
                    num_physical_experts=num_physical_experts,
                    ep_rank=(
                        moe_ep_rank
                        if moe_ep_rank is not None
                        else torch.distributed.get_rank() % ep_size
                    ),
                )
                if get_exec().moe.ep_dispatch_algorithm == "static"
                or (
                    pipeline is not None
                    and pipeline.capabilities.requires_rank_dispatch_map
                )
                else None
            ),
            mlb_routing_metadata=mlb_routing_metadata or {},
        )

    # -------------------------------- mutation ------------------------------------

    def update(
        self,
        other: ExpertLocationMetadata,
        update_layer_ids: List[int],
    ):
        for field in [
            "ep_size",
        ]:
            assert getattr(self, field) == getattr(other, field)

        for field in [
            "physical_to_logical_map",
            "physical_to_logical_map_cpu",
            "logical_to_all_physical_map",
            "logical_to_all_physical_map_cpu",
            "logical_to_all_physical_map_num_valid",
            "logical_to_rank_dispatch_physical_map",
        ]:
            other_field = getattr(other, field)
            self_field = getattr(self, field)
            assert (other_field is not None) == (self_field is not None)
            if self_field is not None:
                if other.num_layers == 1:
                    # A one-layer plan (per-layer refresh): copy rows, do not
                    # rebuild every layer's tensors on each refresh.
                    for layer_id in update_layer_ids:
                        self_field[layer_id].copy_(other_field[0])
                    continue
                mask_update = torch.tensor(
                    [i in update_layer_ids for i in range(self.num_layers)]
                )
                mask_update = mask_update.view(*([-1] + [1] * (self_field.dim() - 1)))
                mask_update = mask_update.to(self_field.device, non_blocking=True)
                self_field[...] = torch.where(mask_update, other_field, self_field)
        for layer_id in update_layer_ids:
            if layer_id in other.mlb_routing_metadata:
                self.mlb_routing_metadata[layer_id] = other.mlb_routing_metadata[
                    layer_id
                ]
            else:
                self.mlb_routing_metadata.pop(layer_id, None)

        self._refresh_mega_gate_maps()

    def _refresh_mega_gate_maps(self) -> None:
        for algorithm, (to_physical_map, logical_count) in self._mega_gate_maps.items():
            if algorithm == "static":
                to_physical_map[..., 0].copy_(
                    self.logical_to_rank_dispatch_physical_map
                )
            else:
                to_physical_map.copy_(self.logical_to_all_physical_map)
                logical_count.copy_(self.logical_to_all_physical_map_num_valid)

    def adopt_scaled_in_place(self, other: ExpertLocationMetadata) -> None:
        """Adopt ``other``'s layout and ep_size; dispatch tensors stay in place."""
        # Held still: a captured graph replays against exactly these.
        for field in [
            "logical_to_all_physical_map",
            "logical_to_all_physical_map_cpu",
            "logical_to_all_physical_map_num_valid",
            "logical_to_rank_dispatch_physical_map",
        ]:
            self_field = getattr(self, field)
            other_field = getattr(other, field)
            assert (self_field is not None) == (other_field is not None), field
            if self_field is not None:
                self_field.copy_(other_field)

        # Rebound rather than written: these index expert weights at the live
        # width, and nothing inside a graph holds a pointer to them.
        self.physical_to_logical_map = other.physical_to_logical_map
        self.physical_to_logical_map_cpu = other.physical_to_logical_map_cpu
        self.ep_size = other.ep_size
        # MegaGate's cached int32 copies are not aliases; graphs replay them too.
        self._refresh_mega_gate_maps()

    # -------------------------------- usage ------------------------------------

    def mega_gate_maps(self, algorithm: str) -> tuple[torch.Tensor, torch.Tensor]:
        """MegaGate's int32 ``(layers, num_logical_experts, dup)`` physical map and
        ``(layers, num_logical_experts)`` replica count for ``algorithm``."""
        maps = self._mega_gate_maps.get(algorithm)
        if maps is not None:
            return maps
        if algorithm == "static":
            rank_map = self.logical_to_rank_dispatch_physical_map
            maps = (
                rank_map.to(torch.int32)[..., None],
                torch.ones_like(rank_map, dtype=torch.int32),
            )
        else:
            maps = (
                self.logical_to_all_physical_map.to(torch.int32),
                self.logical_to_all_physical_map_num_valid.to(torch.int32),
            )
        # A cast recorded during graph capture has not run yet, so it is not cached.
        if not (maps[0].is_cuda and torch.cuda.is_current_stream_capturing()):
            self._mega_gate_maps[algorithm] = maps
        return maps

    def logical_to_all_physical(
        self,
        layer_id: int,
        logical_expert_id: int,
        require_global_experts: bool = False,
    ) -> List[int]:
        # Use CPU copy to avoid GPU-to-CPU sync on every call, which is expensive in update weights scenario
        cpu_map = self.physical_to_logical_map_cpu
        # Draft workers can query MoE layers whose layer_id lies beyond the
        # target-sized expert map; fall back to the identity mapping (no EPLB
        # rebalancing for those layers) instead of indexing out of range.
        if layer_id >= cpu_map.shape[0]:
            if require_global_experts:
                num_physical_experts = self.num_physical_experts
                return list(
                    range(
                        logical_expert_id,
                        num_physical_experts,
                        self.num_logical_experts,
                    )
                )
            return [logical_expert_id]
        if require_global_experts:
            # Live width, not cpu_map.shape[-1]: the fan-out is padded to capacity.
            num_physical_experts = self.num_physical_experts
            return list(
                range(logical_expert_id, num_physical_experts, self.num_logical_experts)
            )
        if not 0 <= logical_expert_id < self.num_logical_experts:
            raise IndexError(
                f"{logical_expert_id=} is not one of the "
                f"{self.num_logical_experts} logical experts"
            )
        # Every replica on every rank: logical_to_all_physical_map may narrow the
        # dispatch candidates to one replica, but the loaders must fill every slot.
        return (cpu_map[layer_id] == logical_expert_id).nonzero().flatten().tolist()


def format_expert_location_layout(
    metadata: Optional[ExpertLocationMetadata],
    layer_ids: Optional[Iterable[int]] = None,
) -> str:
    if metadata is None:
        return "<none>"

    return format_physical_to_logical_map(
        metadata.physical_to_logical_map_cpu,
        ep_size=metadata.ep_size,
        layer_ids=layer_ids,
    )


def format_expert_location_layout_diff(
    old_metadata: Optional[ExpertLocationMetadata],
    new_metadata: Optional[ExpertLocationMetadata],
    layer_ids: Optional[Iterable[int]] = None,
) -> str:
    if old_metadata is None or new_metadata is None:
        return "<none>"

    old_map = old_metadata.physical_to_logical_map_cpu
    new_map = new_metadata.physical_to_logical_map_cpu
    if old_map.shape != new_map.shape:
        return f"shape_changed old_shape={tuple(old_map.shape)} new_shape={tuple(new_map.shape)}"

    layer_ids = _normalize_layer_ids(layer_ids, num_layers=old_map.shape[0])
    num_physical_experts = old_map.shape[1]

    changed_by_layer = []
    for layer_id in layer_ids:
        num_changed = torch.count_nonzero(old_map[layer_id] != new_map[layer_id]).item()
        if num_changed > 0:
            changed_by_layer.append((layer_id, num_changed))

    total_changed = sum(num_changed for _, num_changed in changed_by_layer)
    total_slots = len(layer_ids) * num_physical_experts
    lines = [f"changed_physical_slots={total_changed}/{total_slots}"]
    if not changed_by_layer:
        lines.append("changed_layers=[]")
        return "\n".join(lines)

    for layer_id, num_changed in changed_by_layer:
        lines.append(f"layer={layer_id}: changed={num_changed}/{num_physical_experts}")
    return "\n".join(lines)


def format_physical_to_logical_map(
    physical_to_logical_map: torch.Tensor,
    ep_size: int,
    layer_ids: Optional[Iterable[int]] = None,
) -> str:
    physical_to_logical_map = physical_to_logical_map.cpu()
    if physical_to_logical_map.numel() == 0:
        return "<empty>"

    layer_ids = _normalize_layer_ids(
        layer_ids, num_layers=physical_to_logical_map.shape[0]
    )
    num_physical_experts = physical_to_logical_map.shape[1]
    num_local_physical_experts, remainder = divmod(num_physical_experts, ep_size)

    lines = [
        "physical_to_logical_map "
        f"num_layers={physical_to_logical_map.shape[0]} "
        f"num_physical_experts={num_physical_experts} "
        f"ep_size={ep_size}"
    ]
    for layer_id in layer_ids:
        row = physical_to_logical_map[layer_id].tolist()
        if remainder != 0:
            lines.append(
                f"layer={layer_id}: physical={json.dumps(row, separators=(',', ':'))}"
            )
            continue

        rank_chunks = []
        for ep_rank in range(ep_size):
            start = ep_rank * num_local_physical_experts
            end = start + num_local_physical_experts
            rank_chunks.append(
                f"ep{ep_rank}={json.dumps(row[start:end], separators=(',', ':'))}"
            )
        lines.append(f"layer={layer_id}: " + " ".join(rank_chunks))

    return "\n".join(lines)


def _normalize_layer_ids(
    layer_ids: Optional[Iterable[int]],
    num_layers: int,
) -> List[int]:
    if layer_ids is None:
        return list(range(num_layers))

    normalized_layer_ids = [int(layer_id) for layer_id in layer_ids]
    for layer_id in normalized_layer_ids:
        assert 0 <= layer_id < num_layers, f"{layer_id=} {num_layers=}"
    return normalized_layer_ids


def get_global_expert_location_metadata():

    return get_resources().expert_location_metadata


def set_global_expert_location_metadata(value, allow_overwrite=False):

    resources = get_resources()
    if not allow_overwrite:
        assert resources.expert_location_metadata is None
    resources.expert_location_metadata = value


def append_trivial_expert_slots(
    physical_to_logical_map: torch.Tensor,
    count: int,
    num_logical_experts: int,
    start: int = 0,
) -> torch.Tensor:
    if count <= 0:
        return physical_to_logical_map
    new_slots = torch.arange(
        start,
        start + count,
        dtype=physical_to_logical_map.dtype,
        device=physical_to_logical_map.device,
    ).unsqueeze(0)
    new_slots = new_slots.expand(physical_to_logical_map.shape[0], -1)
    return torch.cat([physical_to_logical_map, new_slots % num_logical_experts], dim=1)


def build_trivial_physical_to_logical_map(
    *,
    base_num_physical_experts: int,
    num_physical_experts: int,
    num_layers: int,
    num_logical_experts: int,
) -> torch.Tensor:
    """Trivial layout at ``num_physical_experts``, which may be below the base width."""
    base = min(base_num_physical_experts, num_physical_experts)
    p2l = torch.arange(base).repeat(num_layers, 1) % num_logical_experts
    return append_trivial_expert_slots(
        p2l, num_physical_experts - base, num_logical_experts
    )


def broadcast_global_expert_location_metadata(
    model_config: ModelConfig,
    moe_ep_rank: int,
    src_rank: int = 0,
    group: Optional[torch.distributed.ProcessGroup] = None,
) -> ExpertLocationMetadata:
    metadata = get_global_expert_location_metadata()
    assert metadata is not None

    from sglang.srt.elastic_ep.elastic_ep import share_expert_map_via_store

    metadata.physical_to_logical_map = metadata.physical_to_logical_map.contiguous()
    # A group broadcast can wedge an elastic cohort; see share_expert_map_via_store.
    rank_in_group = torch.distributed.get_rank(group=group)
    if not share_expert_map_via_store(
        metadata.physical_to_logical_map,
        is_src=rank_in_group == src_rank,
        # Group ranks are dense by construction, so here the ids are the whole range.
        cohort_ranks=range(torch.distributed.get_world_size(group=group)),
        group_rank=rank_in_group,
    ):
        torch.distributed.broadcast(
            metadata.physical_to_logical_map, src=src_rank, group=group
        )

    # Src already rebuilt: skip redundant O(layers*experts*ep_size) recomputation.
    if rank_in_group == src_rank:
        return metadata

    metadata = ExpertLocationMetadata.init_by_mapping(
        model_config,
        metadata.physical_to_logical_map,
        moe_ep_rank=moe_ep_rank,
    )
    set_global_expert_location_metadata(metadata, allow_overwrite=True)
    return metadata


def compute_replica_tables(
    physical_to_logical_map: torch.Tensor, num_logical_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every physical replica of every logical expert, the same on every EP rank.

    Returns ``(candidates, count)``: ``candidates`` is ``(layers, logical,
    max_replicas)`` holding the replicas' physical ids in ascending order, padded
    with -1, and ``count`` is ``(layers, logical)``. They depend only on the
    placement, unlike ``logical_to_all_physical_map``, whose rows
    ``_compute_logical_to_all_physical_map`` narrows to the local replica on each
    rank. A policy that decides from the replica counts, or runs a collective
    only when some expert has several replicas, must see these tables: from the
    narrowed ones ranks disagree and some skip the collective the others enter.
    """
    p2l = physical_to_logical_map.to(torch.int64)
    num_layers, num_physical = p2l.shape
    count = torch.zeros(
        (num_layers, num_logical_experts), dtype=torch.int64, device=p2l.device
    ).scatter_add_(1, p2l, torch.ones_like(p2l))
    # Physical ids grouped by logical expert, ascending within a group.
    order = torch.argsort(p2l, dim=1, stable=True)
    start = count.cumsum(dim=1) - count
    max_replicas = max(int(count.max()), 1)
    slot = torch.arange(max_replicas, device=p2l.device)
    index = (start.unsqueeze(-1) + slot).clamp(max=num_physical - 1)
    candidates = order.gather(1, index.flatten(1)).view(index.shape)
    candidates = torch.where(slot < count.unsqueeze(-1), candidates, -1)
    return candidates, count


def _needs_replica_tables(pipeline) -> bool:
    from evenmoe import RoutingPhase

    return any(
        step.spec.phase is RoutingPhase.PHYSICAL_ROUTING
        and step.spec.requires_placement_state
        for step in pipeline.steps
    )


def _with_replica_tables(
    mlb_routing_metadata: Optional[dict],
    physical_to_logical_map: torch.Tensor,
    num_logical_experts: int,
    layer_ids: Iterable[int],
) -> dict:
    """Fill in complete replica tables for layers without plan-provided tables."""
    routing = dict(mlb_routing_metadata or {})
    candidates, count = compute_replica_tables(
        physical_to_logical_map, num_logical_experts
    )
    for row, layer_id in enumerate(layer_ids):
        layer = dict(routing.get(layer_id, {}))
        layer.setdefault("logical_to_physical_candidates", candidates[row])
        layer.setdefault("logical_to_physical_count", count[row])
        routing[layer_id] = layer
    return routing


def _compute_logical_to_all_physical_map(
    physical_to_logical_map: torch.Tensor,
    num_logical_experts: int,
    ep_size: int,
    moe_ep_rank: int,
):

    # This is rarely called, so we use for loops for maximum clarity

    num_layers, num_physical_experts = physical_to_logical_map.shape

    logical_to_all_physical_map = [
        [[] for _ in range(num_logical_experts)] for _ in range(num_layers)
    ]

    # Find out the candidate physical experts for each logical expert on each layer
    for layer_id in range(num_layers):
        for physical_expert_id in range(num_physical_experts):
            logical_expert_id = physical_to_logical_map[
                layer_id, physical_expert_id
            ].item()
            if not (0 <= logical_expert_id < num_logical_experts):
                raise IndexError(
                    f"p2l[{layer_id},{physical_expert_id}]={logical_expert_id} "
                    f"not in [0,{num_logical_experts}); ep_size={ep_size} rank={moe_ep_rank}"
                )
            logical_to_all_physical_map[layer_id][logical_expert_id].append(
                physical_expert_id
            )

    # Replace by the physical expert on local GPU or node if possible. Skipped
    # without an a2a backend, where all EP ranks must agree on the pick: this
    # collapse is per-rank, and the full candidate list is what lets the dispatch
    # spread a hot expert over its replicas. See ExpertLocationDispatchInfo.
    if moe_ep_rank is not None and get_exec().moe.moe_a2a_backend != "none":
        num_local_gpu_physical_experts = num_physical_experts // ep_size
        prefer_same_node = _prefer_same_node_experts()
        num_gpus_per_node = (
            get_parallel().ep_size // get_parallel().nnodes
            if prefer_same_node
            else None
        )
        num_local_node_physical_experts = (
            num_local_gpu_physical_experts * num_gpus_per_node
            if num_gpus_per_node is not None
            else None
        )
        for layer_id in range(num_layers):
            for logical_expert_id in range(num_logical_experts):
                # Try to find the nearest physical expert
                nearest_expert = _find_nearest_expert(
                    candidate_physical_expert_ids=logical_to_all_physical_map[layer_id][
                        logical_expert_id
                    ],
                    num_local_gpu_physical_experts=num_local_gpu_physical_experts,
                    moe_ep_rank=moe_ep_rank,
                    num_gpus_per_node=num_gpus_per_node,
                    num_local_node_physical_experts=num_local_node_physical_experts,
                )

                # Replace by the nearest physical expert
                if nearest_expert != -1:
                    logical_to_all_physical_map[layer_id][logical_expert_id] = [
                        nearest_expert
                    ]

    logical_to_all_physical_map = _pad_nested_array(
        logical_to_all_physical_map, pad_value=-1
    )

    return torch.tensor(
        logical_to_all_physical_map, device=physical_to_logical_map.device
    )


def _pad_nested_array(arr, pad_value):
    max_len = max(len(inner) for outer in arr for inner in outer)
    padded = [
        [inner + [pad_value] * (max_len - len(inner)) for inner in outer]
        for outer in arr
    ]
    return padded


# TODO run off the forward thread, overlapped with decode
def compute_logical_to_rank_dispatch_physical_map(
    logical_to_all_physical_map: torch.Tensor,
    ep_size: int,
    num_physical_experts: int,
    ep_rank: int,
    seed: int = 42,
):

    r = random.Random(seed)

    device = logical_to_all_physical_map.device
    logical_to_all_physical_map = logical_to_all_physical_map.cpu()

    num_local_gpu_physical_experts = num_physical_experts // ep_size
    prefer_same_node = _prefer_same_node_experts()
    num_gpus_per_node = (
        get_parallel().ep_size // get_parallel().nnodes if prefer_same_node else None
    )
    num_local_node_physical_experts = (
        num_local_gpu_physical_experts * num_gpus_per_node
        if num_gpus_per_node is not None
        else None
    )
    dtype = logical_to_all_physical_map.dtype

    candidates, num_valid = _compact_candidates(logical_to_all_physical_map)
    # [layer, logical expert, rank]; -1 where no same-GPU / narrowing same-node replica exists.
    result = _nearest_expert_dispatch(
        candidates,
        num_valid,
        ep_size=ep_size,
        num_local_gpu_physical_experts=num_local_gpu_physical_experts,
        num_gpus_per_node=num_gpus_per_node,
        num_local_node_physical_experts=num_local_node_physical_experts,
    )

    # Row-major order keeps the (layer, expert) order of the draws from ``r``.
    unresolved = (result == -1).any(dim=-1).nonzero()
    if unresolved.numel() > 0:
        layer_ids, expert_ids = unresolved[:, 0], unresolved[:, 1]
        rows = result[layer_ids, expert_ids].tolist()
        cand_rows = candidates[layer_ids, expert_ids].tolist()
        counts = num_valid[layer_ids, expert_ids].tolist()
        for row, cand_row, count in zip(rows, cand_rows, counts, strict=True):
            remaining_ranks = [rank for rank, val in enumerate(row) if val == -1]
            choices = _fair_choices(cand_row[:count], k=len(remaining_ranks), r=r)
            for rank, choice in zip(remaining_ranks, choices, strict=True):
                row[rank] = choice
        result[layer_ids, expert_ids] = torch.tensor(
            rows, dtype=result.dtype, device=result.device
        )

    assert torch.all(result != -1)
    return result[:, :, ep_rank].contiguous().to(dtype=dtype, device=device)


def _compact_candidates(
    logical_to_all_physical_map: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move each row's valid physical ids to the front in their original order."""
    valid = logical_to_all_physical_map != -1
    num_valid = valid.sum(dim=-1)
    width = max(int(num_valid.max()), 1)
    slot = torch.where(valid, valid.cumsum(dim=-1) - 1, width)
    candidates = torch.zeros(
        (*valid.shape[:-1], width + 1),
        dtype=torch.int64,
        device=logical_to_all_physical_map.device,
    ).scatter_(-1, slot, logical_to_all_physical_map.to(torch.int64))
    return candidates[..., :width], num_valid


def _first_match(
    candidates: torch.Tensor,
    valid: torch.Tensor,
    owner_of_candidate: torch.Tensor,
    owner_of_rank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """For every rank, count the valid candidates whose owner is the rank's owner
    and pick the earliest of them (-1 when there is none).

    candidates, valid, owner_of_candidate: [..., width]; owner_of_rank: [ep_size].
    Returns (count, picked), both [..., ep_size].
    """
    width = candidates.shape[-1]
    num_owners = int(torch.maximum(owner_of_candidate.max(), owner_of_rank.max())) + 1
    # Column num_owners collects the invalid slots.
    owner = torch.where(valid, owner_of_candidate, num_owners)
    first_slot = torch.full(
        (*candidates.shape[:-1], num_owners + 1),
        width,
        dtype=torch.int64,
        device=candidates.device,
    ).scatter_reduce_(
        -1,
        owner,
        torch.arange(width, device=candidates.device).expand_as(owner),
        reduce="amin",
    )
    count = torch.zeros_like(first_slot).scatter_add_(-1, owner, torch.ones_like(owner))
    first_slot = first_slot[..., owner_of_rank]
    count = count[..., owner_of_rank]
    picked = torch.where(
        first_slot < width,
        candidates.gather(-1, first_slot.clamp(max=width - 1)),
        -1,
    )
    return count, picked


def _nearest_expert_dispatch(
    candidates: torch.Tensor,
    num_valid: torch.Tensor,
    ep_size: int,
    num_local_gpu_physical_experts: int,
    num_gpus_per_node: Optional[int],
    num_local_node_physical_experts: Optional[int],
) -> torch.Tensor:
    """Vectorized _find_nearest_expert for every (layer, logical expert, rank)."""
    width = candidates.shape[-1]
    device = candidates.device
    valid = torch.arange(width, device=device) < num_valid[..., None]
    ranks = torch.arange(ep_size, device=device)

    _, result = _first_match(
        candidates, valid, candidates // num_local_gpu_physical_experts, ranks
    )
    if num_gpus_per_node is not None and num_local_node_physical_experts is not None:
        node_count, node_pick = _first_match(
            candidates,
            valid,
            candidates // num_local_node_physical_experts,
            ranks // num_gpus_per_node,
        )
        narrows = (node_count > 0) & (node_count < num_valid[..., None])
        result = torch.where((result == -1) & narrows, node_pick, result)
    single = (num_valid == 1)[..., None]
    return torch.where(single, candidates[..., :1].expand_as(result), result)


def _compute_gpu_id_of_physical_expert(
    physical_expert_id: int, num_local_gpu_physical_experts: int
) -> int:
    return physical_expert_id // num_local_gpu_physical_experts


def _compute_node_id_of_physical_expert(
    physical_expert_id: int, num_local_host_physical_experts: int
) -> int:
    return physical_expert_id // num_local_host_physical_experts


def _find_nearest_expert(
    candidate_physical_expert_ids: List[int],
    num_local_gpu_physical_experts: int,
    moe_ep_rank: int,
    num_gpus_per_node: Optional[int],
    num_local_node_physical_experts: Optional[int],
) -> int:
    # 1. If only one candidate, return it directly
    if len(candidate_physical_expert_ids) == 1:
        return candidate_physical_expert_ids[0]

    # 2. Prefer same-GPU experts
    same_gpu_physical_expert_ids = [
        physical_expert_id
        for physical_expert_id in candidate_physical_expert_ids
        if _compute_gpu_id_of_physical_expert(
            physical_expert_id, num_local_gpu_physical_experts
        )
        == moe_ep_rank
    ]
    if len(same_gpu_physical_expert_ids) > 0:
        return same_gpu_physical_expert_ids[0]

    # Prefer same-node experts only when it narrows the candidate set.
    if num_gpus_per_node is not None and num_local_node_physical_experts is not None:
        node_rank = moe_ep_rank // num_gpus_per_node
        same_node_physical_expert_ids = [
            physical_expert_id
            for physical_expert_id in candidate_physical_expert_ids
            if _compute_node_id_of_physical_expert(
                physical_expert_id, num_local_node_physical_experts
            )
            == node_rank
        ]
        if 0 < len(same_node_physical_expert_ids) < len(candidate_physical_expert_ids):
            return same_node_physical_expert_ids[0]

    # 4. At last, leave it as -1 to indicate not found.
    return -1


def _fair_choices(arr: List, k: int, r: random.Random) -> List:
    quotient, remainder = divmod(k, len(arr))
    ans = arr * quotient + r.sample(arr, k=remainder)
    r.shuffle(ans)
    return ans


@dataclass
class ModelConfigForExpertLocation:
    num_layers: int
    num_logical_experts: int
    num_groups: Optional[int] = None

    @staticmethod
    def from_model_config(model_config: ModelConfig):
        from sglang.srt.model_loader import get_model_architecture

        model_class, _ = get_model_architecture(model_config)
        if hasattr(model_class, "get_model_config_for_expert_location"):
            return model_class.get_model_config_for_expert_location(
                model_config.hf_config
            )
        else:
            return None


def compute_initial_expert_location_metadata(
    model_config: ModelConfig,
    moe_ep_rank: int,
    moe_load_balancer=None,
) -> Optional[ExpertLocationMetadata]:
    from sglang.srt.eplb.moe_load_balancer_glue import uses_coupled_placement

    data = get_exec().moe.init_expert_location
    coupled = uses_coupled_placement(moe_load_balancer)
    if data == "trivial":
        if moe_load_balancer is not None:
            # A placement policy with a layout of its own (UltraEP: each rank's
            # masters, then its redundant slots) supplies it; otherwise trivial.
            policy_layout = _init_policy_layout(
                model_config, moe_ep_rank, moe_load_balancer
            )
            if policy_layout is not None:
                return policy_layout
        return ExpertLocationMetadata.init_trivial(model_config, moe_ep_rank)

    # TODO unify with the utils function
    if data.endswith(".pt"):
        data_dict = torch.load(data, weights_only=True, map_location="cpu")
    elif data.endswith(".json"):
        data_dict = json.loads(Path(data).read_text())
    else:
        data_dict = json.loads(data)

    if "physical_to_logical_map" in data_dict:
        if coupled:
            raise ValueError(
                "Coupled EvenMoE placement keeps each rank's master experts fixed; "
                "an arbitrary physical_to_logical_map may not follow that layout."
            )
        logger.info(
            "init_expert_location from init_by_mapping using ServerArgs.init_expert_location"
        )
        return ExpertLocationMetadata.init_by_mapping(
            model_config,
            **data_dict,
            moe_ep_rank=moe_ep_rank,
        )
    elif "logical_count" in data_dict:
        if (
            moe_load_balancer is not None
            and moe_load_balancer.placement_logical_count() == "per_source_rank"
            and data_dict.get("logical_count_layout") != "rank_layer_expert"
        ):
            raise ValueError(
                "This EvenMoE placement policy needs statistics recorded per source EP rank "
                "(logical_count_layout='rank_layer_expert'); record them with the "
                "same --moe-load-balancer-algorithm."
            )
        logger.info(
            "init_expert_location from init_by_eplb using ServerArgs.init_expert_location"
        )
        return ExpertLocationMetadata.init_by_eplb(
            model_config,
            logical_count=data_dict["logical_count"],
            moe_load_balancer=moe_load_balancer,
        )
    else:
        raise NotImplementedError(
            f"Unknown init_expert_location format ({list(data_dict.keys())=})"
        )


def _init_policy_layout(model_config: ModelConfig, moe_ep_rank: int, moe_load_balancer):
    """The configured EvenMoE placement policy's layout before any traffic, or
    None when the policy has none of its own. Built raw so the policy's routing
    state (UltraEP's quotas) is committed with it."""
    common = ExpertLocationMetadata._init_common(model_config)
    if common is None:
        return None
    from evenmoe.adapters.sglang import plan_initial_placement

    from sglang.srt.runtime_context import get_context

    maps = plan_initial_placement(
        moe_load_balancer,
        get_context(),
        num_layers=common["model_config_for_expert_location"].num_layers,
    )
    if maps is None:
        return None
    device = get_device().device
    return ExpertLocationMetadata._init_raw(
        ep_size=common["ep_size"],
        physical_to_logical_map=maps.physical_to_logical_map.to(device),
        logical_to_all_physical_map=maps.logical_to_all_physical_map.to(device),
        moe_ep_rank=moe_ep_rank,
        # Routing reads the policy's state on device.
        mlb_routing_metadata={
            layer_id: {name: value.to(device) for name, value in state.items()}
            for layer_id, state in maps.routing_metadata.items()
        },
    )
