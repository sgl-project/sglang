"""Stage Ascend expert weights and publish routing at a forward boundary."""

from __future__ import annotations

import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import islice
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    get_eplb_group,
)
from sglang.srt.eplb.expert_location_updater import update_expert_weights_single_layer
from sglang.srt.hardware_backend.npu.eplb.bounded import split_placement
from sglang.srt.hardware_backend.npu.eplb.coordinator import WeightWriteback
from sglang.srt.hardware_backend.npu.eplb.exchange import (
    ExchangePlan,
    PackedExchange,
    RotationBatch,
    RotationBuffers,
    SingleRowRotation,
    _plan_exchange,
    plan_rotation,
    stage_exchange,
    warm_up_exchange,
)
from sglang.srt.hardware_backend.npu.eplb.placement import (
    PlanningSpec,
    RecordedWindow,
    plan_migration,
)
from sglang.srt.hardware_backend.npu.eplb.plan_exchange import (
    PlacementRows,
    allocate_plan_buffer,
    broadcast_placement,
    populated_replica_width,
)
from sglang.srt.hardware_backend.npu.eplb.transport import (
    _allocate_migration_warmup_buffers,
    _hccl_batch_plan,
    _hccl_batch_size,
    _make_comm_rank_lookup,
    _prefer_exchange,
    _submit_hccl_batches,
    _use_layer_batches,
    _warm_migration_group,
)
from sglang.srt.hardware_backend.npu.eplb.weights import (
    _ExpertWeightAdapter,
    _make_weight_writeback,
    _PackedExpertFields,
)
from sglang.srt.utils import get_bool_env_var

# Larger bursts can delay the forward running alongside HCCL. Allow two
# layers of lookahead after the first pair, even with a larger weight buffer.
_MAX_PREFETCH_LAYERS = 2


class _RoutingTensors(NamedTuple):
    """The routing fields carried by both pinned host rows and device staging."""

    physical_to_logical: torch.Tensor
    logical_to_physical: torch.Tensor
    replica_counts: torch.Tensor
    static_dispatch: torch.Tensor | None = None

    @classmethod
    def allocate_layer(cls, metadata: ExpertLocationMetadata) -> _RoutingTensors:
        def allocate(table: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(table[0], memory_format=torch.contiguous_format)

        static_dispatch = metadata.logical_to_rank_dispatch_physical_map
        return cls(
            physical_to_logical=allocate(metadata.physical_to_logical_map),
            logical_to_physical=allocate(metadata.logical_to_all_physical_map),
            replica_counts=allocate(metadata.logical_to_all_physical_map_num_valid),
            static_dispatch=allocate(static_dispatch)
            if static_dispatch is not None
            else None,
        )

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self if t is not None)

    def with_width(self, width: int) -> _RoutingTensors:
        buffer = self.logical_to_physical
        logical = buffer.size(0)
        return self._replace(
            logical_to_physical=buffer.view(-1)[: logical * width].view(logical, width)
        )

    def borrow_prefetch_rows(self, send: torch.Tensor) -> list[_RoutingTensors]:
        """Use packed send storage only after the last send has completed."""
        # Align the start of every field even when counts and IDs use different dtypes.
        sizes = [((t.nbytes + 7) // 8) * 8 if t is not None else 0 for t in self]
        stride = sum(sizes)
        count = min(_MAX_PREFETCH_LAYERS, send.size(0) - 1, send.numel() // stride)
        storage = send.view(-1)[: count * stride].view(count, stride)
        return [
            _RoutingTensors(
                *(
                    part[: t.nbytes].view(t.dtype).view_as(t) if t is not None else None
                    for t, part in zip(self, row.split(sizes), strict=True)
                )
            )
            for row in storage
        ]

    def pin_memory(self) -> _RoutingTensors:
        return _RoutingTensors(
            *(
                table.contiguous().pin_memory() if table is not None else None
                for table in self
            )
        )

    def copy_from(self, host: _RoutingTensors) -> None:
        for destination, source in zip(self, host, strict=True):
            if destination is not None:
                assert source is not None
                destination.copy_(source, non_blocking=True)

    def row_at(self, row: int) -> _RoutingTensors:
        return _RoutingTensors(
            *(table[row] if table is not None else None for table in self)
        )


def _make_layer_writeback(
    current: ExpertLocationMetadata,
    layer: int,
    host_rows: _RoutingTensors,
    staged_rows: _RoutingTensors,
    write_weights: WeightWriteback,
) -> WeightWriteback:
    """Slice the live tables on the worker, leaving only copies for the owner."""
    width = staged_rows.logical_to_physical.size(-1)
    physical = current.physical_to_logical_map[layer]
    replica_slots = current.logical_to_all_physical_map[layer, :, :width]
    replica_counts = current.logical_to_all_physical_map_num_valid[layer]
    dispatch = current.logical_to_rank_dispatch_physical_map
    static_row = dispatch[layer] if dispatch is not None else None
    host_physical = current.physical_to_logical_map_cpu[layer]
    host_slots = current.logical_to_all_physical_map_cpu[layer, :, :width]

    def writeback():
        write_weights()
        physical.copy_(staged_rows.physical_to_logical)
        replica_slots.copy_(staged_rows.logical_to_physical)
        replica_counts.copy_(staged_rows.replica_counts)
        if static_row is not None:
            assert staged_rows.static_dispatch is not None
            static_row.copy_(staged_rows.static_dispatch)
        host_physical.copy_(host_rows.physical_to_logical)
        host_slots.copy_(host_rows.logical_to_physical)

        # A forward can create a gate cache while this layer is in flight.
        for algorithm, (slots, count) in current._mega_gate_maps.items():
            if algorithm == "static":
                assert static_row is not None
                slots[layer, ..., 0].copy_(static_row)
            else:
                slots[layer, :, :width].copy_(replica_slots)
                count[layer].copy_(replica_counts)

    return writeback


class _P2PPlan(NamedTuple):
    old: list[int]
    new: list[int]
    comm_ranks: dict[int, tuple[list[int], list[int]]]


@dataclass
class _RoutingPlan:
    """Pinned host tables and views of the reusable one-layer device buffers."""

    host_rows: deque[tuple[int, _RoutingTensors]]
    device_rows: _RoutingTensors
    next_weights: ExchangePlan | _P2PPlan | None = None
    batch: RotationBatch | None = None


class NpuEplbRuntime:
    def __init__(
        self,
        weights: dict[int, list[torch.Tensor]],
        metadata: ExpertLocationMetadata,
        spec: PlanningSpec,
        rank: int,
        world_size: int,
        ranks_per_node: int,
        *,
        order_submissions: bool = False,
        pack_small_fields: bool = False,
        use_prefill_admission: bool = False,
        single_layer_updates: bool = False,
    ):
        # Peer batches must use the size checked across ranks at startup.
        self.p2p_batch_size = _hccl_batch_size(
            world_size, ranks_per_node, spec.physical_experts
        )
        self.metadata = metadata
        self.spec = spec
        self.rank = rank
        self.world_size = world_size
        self.ranks_per_node = ranks_per_node
        # Opened together after all ranks agree on the startup configuration.
        self.plan_group: dist.ProcessGroup
        self.migration_group: dist.ProcessGroup
        # Reused only by the single planner worker. Allocate it before the startup vote.
        self._plan_buffer = allocate_plan_buffer()
        self.log_metrics = get_bool_env_var(
            "SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS"
        )
        self.layer_ids = tuple(sorted(weights.keys()))
        adapter = _ExpertWeightAdapter(
            weights, list(self.layer_ids), rank, compute_format_digest=True
        )
        self.weight_format_digest = adapter.weight_format_digest
        self.weights = {
            layer: adapter.make_weight_views(weights[layer]) for layer in self.layer_ids
        }
        if any(
            field.size(0) != spec.local_experts
            for field in self.weights[self.layer_ids[0]]
        ):
            raise ValueError(
                "Async EPLB weight rows do not match the local expert count"
            )
        limit = envs.SGLANG_NPU_EPLB_STAGING_ROWS.get()
        if limit != 0 and limit < 2:
            raise ValueError("SGLANG_NPU_EPLB_STAGING_ROWS must be 0 or at least 2")
        self.staging_rows = min(limit or spec.local_experts, spec.local_experts)

        from sglang.srt.hardware_backend.npu.utils import ASCEND_950_SOC_VERSION

        can_exchange = not self.log_metrics and _use_layer_batches(
            world_size, ranks_per_node
        )
        soc = torch.npu.get_soc_version() if can_exchange else 0
        # torch_npu assigns the Ascend 910C family SoC versions starting at 250.
        self.use_grouped_p2p = 250 <= soc < ASCEND_950_SOC_VERSION
        if self.use_grouped_p2p:
            self._weight_staging, self._rotation_buffers = RotationBuffers.allocate_p2p(
                self.weights[self.layer_ids[0]],
                self.staging_rows,
                ordered=order_submissions,
            )
        else:
            self._weight_staging = adapter.create_temp_buffers(self.staging_rows)
            self._rotation_buffers = None
        self.device = self._weight_staging[0].device
        self._packed_fields = (
            _PackedExpertFields.create(
                self._weight_staging,
                ordered=order_submissions,
                send_rows=spec.local_experts,
            )
            if pack_small_fields and not self.use_grouped_p2p
            else None
        )
        self.use_all_to_all = (
            soc >= ASCEND_950_SOC_VERSION and self._packed_fields is None
        )
        if self.use_all_to_all and order_submissions:
            self._rotation_buffers = RotationBuffers.create(self._weight_staging)
        self._warm_rotation = self._rotation_buffers is not None
        # Each send or local gather serves a distinct destination slot.
        # Avoid the first device allocation on the migration stream in decode.
        self._gather_indices = (
            torch.empty(spec.physical_experts, dtype=torch.int32, device=self.device)
            if self._use_exchange
            else None
        )
        # Each prefetched layer needs an independent route until its install vote.
        self._routing_buffers = _RoutingTensors.allocate_layer(metadata)
        buffers = self._rotation_buffers
        self.prefetch_routes: list[_RoutingTensors] = []
        if buffers is not None and buffers.send.size(0) >= 2:
            if self.use_grouped_p2p:
                self.prefetch_routes = self._routing_buffers.borrow_prefetch_rows(
                    buffers.send
                )
            else:
                self.prefetch_routes = [_RoutingTensors.allocate_layer(metadata)]
        self._prefetched: deque[tuple[int, WeightWriteback]] = deque()
        # A loaded placement can have holes before the last populated slot.
        initial_replicas = metadata.logical_to_all_physical_map_cpu
        self._replica_width = populated_replica_width(initial_replicas)
        # Warm the strided copy used to install a narrow inverse map. Its
        # first launch can otherwise stall the forward thread for milliseconds.
        staged_slots = self._routing_buffers.logical_to_physical
        if self._replica_width < staged_slots.size(-1):
            staged_slots[:, :1].copy_(
                metadata.logical_to_all_physical_map_num_valid[0, :, None]
            )
        # An initial mapping may expose only nearby replicas on this rank.
        # Startup takes the union across ranks; install clears one layer at a time.
        self.narrowed_replica_layers: set[int] = set()
        if spec.dispatch_mode == "random":
            visible_slots = (initial_replicas[..., : self._replica_width] >= 0).sum(
                dim=(1, 2)
            )
            narrowed = (visible_slots < spec.physical_experts).nonzero().flatten()
            self.narrowed_replica_layers.update(narrowed.tolist())
        self.device_module = torch.get_device_module(self.device)
        self._migration_stream = self.device_module.Stream(device=self.device)
        self._owner_stream = self.device_module.current_stream()
        self._owner_ready = self.device_module.Event()
        self.order_submissions = order_submissions
        self.single_layer_updates = single_layer_updates
        self.use_prefill_admission = use_prefill_admission
        self._routing_plan: _RoutingPlan | None = None
        self.stage_seconds = self.install_enqueue_seconds = 0.0
        self.interleaved_layers = 0

    def initialize_worker(self) -> None:
        # Planning and staging share one thread for the lifetime of the runtime.
        self.device_module.set_device(self.device)

    def planner(self, window: RecordedWindow):
        self.stage_seconds = self.install_enqueue_seconds = 0.0
        self.interleaved_layers = 0
        self._owner_stream = self.device_module.current_stream()
        # Only the root needs the reduced counts, until its D2H copy completes.
        event_error = None
        if self.rank == 0:
            try:
                self._owner_ready.record(self._owner_stream)
            except Exception as error:
                event_error = str(error)

        device_window: RecordedWindow | None = window

        def compute() -> PlacementRows | None:
            nonlocal device_window
            error = event_error
            placement = None
            try:
                # Startup releases cached workspace. Warm cat on the migration
                # stream while waiting for counts or the first placement.
                if self._warm_rotation:
                    buffers = self._rotation_buffers
                    with self.device_module.stream(self._migration_stream):
                        # One packed row warms the kernel without touching
                        # the entire rotation capacity during the first plan.
                        torch.cat(
                            [field[:1] for field in buffers.fields],
                            dim=1,
                            out=buffers.send[:1],
                        )
                    self._warm_rotation = False
                if self.rank == 0 and error is None:
                    assert device_window is not None
                    host_window = self._copy_window_to_host(device_window)
                    device_window = None
                    current = self.metadata.physical_to_logical_map_cpu
                    placement = plan_migration(
                        host_window,
                        current,
                        self.spec,
                        self.ranks_per_node,
                        self.layer_ids,
                        num_logical_experts=self.metadata.num_logical_experts,
                        narrowed_layers=self.narrowed_replica_layers,
                    )
                    if (
                        placement is not None
                        and self.staging_rows < self.spec.local_experts
                    ):
                        placement = split_placement(
                            placement,
                            current,
                            self.spec.local_experts,
                            self.staging_rows,
                            use_layer_exchange=self._use_exchange,
                        )
            except Exception as exc:
                error = str(exc)
            rows = broadcast_placement(
                placement,
                error,
                self.rank,
                self.plan_group,
                self.metadata.physical_to_logical_map_cpu.shape,
                self.metadata.num_logical_experts,
                buffer=self._plan_buffer,
            )
            # A non-root failure must still participate in the broadcast.
            # The planning vote aborts all ranks before any weight transfer.
            if error is not None:
                raise RuntimeError(error)
            return rows

        return compute

    def _copy_window_to_host(self, window: RecordedWindow) -> RecordedWindow:
        assert window.slot_counts is not None
        with self.device_module.stream(self._migration_stream):
            self._migration_stream.wait_event(self._owner_ready)
            return window.map_counts(torch.Tensor.cpu)

    def prepare(self, placement: PlacementRows | None) -> tuple[int, ...]:
        if placement is None:
            return ()
        replica_table = placement.logical_to_physical
        incoming_width = replica_table.size(-1)
        # Include the previous populated columns so shrinking the active width
        # overwrites stale replicas. The graph still points to the full table.
        install_width = max(self._replica_width, incoming_width)
        self._replica_width = install_width
        device_rows = self._routing_buffers.with_width(install_width)
        host_replica_table = replica_table
        if incoming_width < install_width:
            host_replica_table = torch.nn.functional.pad(
                replica_table, (0, install_width - incoming_width), value=-1
            )
        static_dispatch = None
        if device_rows.static_dispatch is not None:
            # Without replicas the inverse table already gives the static pick.
            static_dispatch = placement.local_dispatch
            if static_dispatch is None:
                static_dispatch = replica_table[..., 0]
        # Pageable H2D blocks the worker on the current stream. Keep the plan
        # pinned until the asynchronous routing copies have drained.
        pinned = _RoutingTensors(
            physical_to_logical=placement.physical_to_logical,
            logical_to_physical=host_replica_table,
            replica_counts=(replica_table != -1).sum(dim=-1),
            static_dispatch=static_dispatch,
        ).pin_memory()
        # Give successive installs of one layer distinct control votes. The
        # low component (modulo num_layers) is the actual model layer.
        steps = placement.layers
        if self.staging_rows < self.spec.local_experts:
            steps = tuple(
                i * self.metadata.num_layers + layer for i, layer in enumerate(steps)
            )
        self._routing_plan = _RoutingPlan(
            host_rows=deque((step, pinned.row_at(i)) for i, step in enumerate(steps)),
            device_rows=device_rows,
        )
        # Prepare the first exchange before the vote, including any paired rotation.
        if steps and (
            self._rotation_buffers is not None
            or (self.order_submissions and self._use_exchange)
        ):
            self._plan_next(self._routing_plan)
        return steps

    @property
    def _use_exchange(self) -> bool:
        return self.use_all_to_all or self.use_grouped_p2p

    def _plan_next(
        self,
        routing: _RoutingPlan,
        previous_layer: int | None = None,
        previous: _RoutingTensors | None = None,
        *,
        lookahead: bool = False,
    ) -> None:
        step, target = routing.host_rows[0]
        n = self.metadata.num_layers
        layer = step % n
        current = self.metadata.physical_to_logical_map_cpu
        # Split steps are consecutive. The live map still predates the
        # previous install, so continue from its target on the same layer.
        source = (
            previous.physical_to_logical
            if previous is not None and layer == previous_layer
            else current[layer]
        )
        plan = self._plan_weights(
            source, target.physical_to_logical, lookahead=lookahead
        )
        routing.next_weights = plan
        if not isinstance(plan, SingleRowRotation) or not self.prefetch_routes:
            return

        # Keep the initial pair small so the highest-priority layer goes live
        # early. All ranks count layers, including those locally idle.
        limit = 1 if previous_layer is None else len(self.prefetch_routes)
        plans = [plan]
        weights = [self.weights[layer]]
        # A split update must see the preceding install of that layer.
        seen = {layer, previous_layer}
        for step, target in islice(routing.host_rows, 1, limit + 1):
            partner = step % n
            if partner in seen:
                break
            rotation = plan_rotation(
                current[partner],
                target.physical_to_logical,
                self.rank,
                self.world_size,
                self.spec.local_experts,
                grouped_p2p=self.use_grouped_p2p,
            )
            if not isinstance(rotation, SingleRowRotation):
                break
            plans.append(rotation)
            weights.append(self.weights[partner])
            seen.add(partner)
        if len(plans) > 1:
            routing.batch = RotationBatch.prepare(weights, plans)

    def next_install_count(self) -> int:
        """Group only distinct layers already sharing one P2P transfer."""
        plan = self._routing_plan
        if (
            self.single_layer_updates
            or not self.use_grouped_p2p
            or self._prefetched
            or plan is None
            or plan.batch is None
        ):
            return 1
        count = len(plan.batch.rows)
        # Keep the boundary that also submits the next exchange light. The
        # last transfer can publish all its rows without starting another one.
        return count - 1 if len(plan.host_rows) > count else count

    def take_prefetched(self, step: int) -> WeightWriteback | None:
        """Called after the preceding worker finished and its layer was installed."""
        if not self._prefetched:
            return None
        expected, writeback = self._prefetched[0]
        if expected != step:
            raise RuntimeError("EPLB prefetch does not match the next install")
        self._prefetched.popleft()
        return writeback

    def _check_stream(self):
        # Check identity without constructing another torch_npu Stream wrapper.
        # Event.record still needs the native stream captured by the planner.
        current = torch.accelerator.current_stream()
        if (
            current.device != self._owner_stream.device
            or current.stream_id != self._owner_stream.stream_id
        ):
            raise RuntimeError("EPLB target forwards changed their owning stream")

    def record_source_ready(self) -> None:
        self._check_stream()
        # Reuse the event after the previous transfers finish and their writes
        # are on the owner stream.
        self._owner_ready.record(self._owner_stream)

    def stage(
        self, layer: int, submitted: Future[None] | None = None
    ) -> WeightWriteback:
        """Run on the migration worker. The forward thread owns the writeback."""
        start = time.perf_counter()
        routing = self._routing_plan
        assert routing is not None
        step, host_rows = routing.host_rows.popleft()
        if layer != step:
            raise RuntimeError("EPLB staging steps must follow the prepared order")
        layer = step % self.metadata.num_layers

        # Keep the Work handles alive through stream completion.
        work_handles: list[dist.Work] = []
        with self.device_module.stream(self._migration_stream):
            self._migration_stream.wait_event(self._owner_ready)
            plan = routing.next_weights or self._plan_weights(
                self.metadata.physical_to_logical_map_cpu[layer],
                host_rows.physical_to_logical,
            )
            try:
                if isinstance(plan, ExchangePlan):
                    write_weights = self._stage_exchange(
                        self.weights[layer],
                        plan,
                        routing,
                        host_rows,
                        submitted,
                    )
                else:
                    routing.device_rows.copy_from(host_rows)
                    write_weights = self._stage_p2p(
                        self.weights[layer], plan, work_handles
                    )
                    if submitted is not None:
                        submitted.set_result(None)
                writeback = _make_layer_writeback(
                    self.metadata, layer, host_rows, routing.device_rows, write_weights
                )
                # Only the last staged row can precede a split step. The live
                # layout of that layer has not yet been updated by the owner.
                for _ in self._prefetched:
                    step, host_rows = routing.host_rows.popleft()
                    layer = step % self.metadata.num_layers
                if self._use_exchange and routing.host_rows:
                    self._plan_next(
                        routing,
                        layer,
                        host_rows,
                        lookahead=isinstance(plan, ExchangePlan)
                        and len(plan.rounds) > 1,
                    )
            finally:
                self._migration_stream.synchronize()
        if not routing.host_rows:
            self._routing_plan = None
        self.stage_seconds += time.perf_counter() - start
        return writeback

    def _plan_weights(
        self, source: torch.Tensor, target: torch.Tensor, *, lookahead: bool = False
    ) -> ExchangePlan | _P2PPlan:
        local = self.spec.local_experts
        buffers = self._rotation_buffers
        if self._use_exchange:
            rotation = plan_rotation(
                source,
                target,
                self.rank,
                self.world_size,
                local,
                packed_rows=buffers.send.size(0) if buffers is not None else 0,
                grouped_p2p=self.use_grouped_p2p and buffers is not None,
            )
            if rotation is not None:
                return rotation

        old, new = source.tolist(), target.tolist()
        if old == new:
            return _P2PPlan(old, new, {})

        comm_ranks = _make_comm_rank_lookup(old, new, local)
        if self._use_exchange and _prefer_exchange(comm_ranks, self.world_size):
            first = self.rank * local
            slots = slice(first, first + local)
            plan = _plan_exchange(
                old[slots],
                new[slots],
                comm_ranks,
                self.rank,
                self.world_size,
                self.staging_rows,
                lookahead=lookahead,
            )
            if (
                self.use_grouped_p2p
                and buffers is not None
                and len(plan.rounds) == 1
                and buffers.fits(source, target, comm_ranks, self.world_size)
            ):
                return PackedExchange(*plan)
            return plan
        return _P2PPlan(old, new, comm_ranks)

    def _stage_exchange(
        self,
        weights,
        plan: ExchangePlan,
        routing: _RoutingPlan,
        host_rows: _RoutingTensors,
        submitted: Future[None] | None,
    ) -> WeightWriteback:
        def on_submitted():
            # Dispatch only needs local HCCL enqueue order. Publishing still
            # waits for stream completion and the all-rank readiness vote.
            if submitted is not None:
                submitted.set_result(None)
            routing.device_rows.copy_from(host_rows)

        buffers = self._rotation_buffers
        if isinstance(plan, PackedExchange) and buffers is not None:
            if routing.batch is None:
                rows = buffers.stage(weights, plan, self.migration_group, on_submitted)
            else:
                rows, *later = buffers.stage_rotations(
                    routing.batch, self.migration_group, on_submitted
                )
                routing.batch = None
                # All sends have completed on the migration stream. Only the
                # receive half still holds weights needed by later installs.
                for i, updates in enumerate(later):
                    step, host = routing.host_rows[i]
                    layer = step % self.metadata.num_layers
                    device = self.prefetch_routes[i].with_width(
                        host.logical_to_physical.size(-1)
                    )
                    device.copy_from(host)
                    write = _make_weight_writeback(
                        self.weights[layer],
                        buffers.fields,
                        updates,
                        grouped_p2p=self.use_grouped_p2p,
                    )
                    install = _make_layer_writeback(
                        self.metadata, layer, host, device, write
                    )
                    self._prefetched.append((step, install))

            return _make_weight_writeback(
                weights, buffers.fields, rows, grouped_p2p=self.use_grouped_p2p
            )

        rows = stage_exchange(
            weights,
            self._weight_staging,
            plan,
            self.migration_group,
            gather_indices=self._gather_indices,
            use_all_to_all=self.use_all_to_all,
            on_submitted=on_submitted,
        )
        return _make_weight_writeback(
            weights, self._weight_staging, rows, grouped_p2p=self.use_grouped_p2p
        )

    def _stage_p2p(self, weights, plan: _P2PPlan, work_handles) -> WeightWriteback:
        """Pack narrow fields and submit matching batches through the shared updater."""
        old_layout, new_layout, comm_ranks = plan
        if old_layout == new_layout:
            # A replica-order update only publishes the staged routing rows.
            return lambda: None
        staging = self._weight_staging
        writeback_rows = []
        send_fields, receive_buffers = weights, staging
        packed = self._packed_fields
        packed_for_local_copy = False
        if packed is not None:
            first = self.rank * self.spec.local_experts
            local_slots = slice(first, first + self.spec.local_experts)
            packed_for_local_copy = packed.pack_for_local_copies(
                weights, old_layout[local_slots], new_layout[local_slots]
            )
            send_fields = [weights[i] for i in packed.direct_indices] + [
                packed.send_buffer
            ]
            receive_buffers = packed.receive_buffers

        batch_size = self.p2p_batch_size
        order = None
        if self.world_size == self.ranks_per_node:
            order, batch_size = _hccl_batch_plan(
                old_layout,
                new_layout,
                self.metadata.num_logical_experts,
                self.world_size,
                batch_size,
                len(send_fields),
                num_moving=len(comm_ranks),
            )
        self.interleaved_layers += order is not None
        expert_order = order or range(len(old_layout))

        def stage_transfers(p2p_op_infos, rows):
            writeback_rows.extend(rows)
            # A sender that had no local copies can defer packing until it has an isend.
            if (
                packed is not None
                and not packed_for_local_copy
                and any(op.op == dist.isend for _, ops in p2p_op_infos for op in ops)
            ):
                packed.pack(weights)
            _submit_hccl_batches(p2p_op_infos, expert_order, batch_size, work_handles)

        update_expert_weights_single_layer(
            routed_experts_weights=send_fields,
            temp_buffers=receive_buffers,
            old_physical_to_logical_map=old_layout,
            new_physical_to_logical_map=new_layout,
            num_local_physical_experts=self.spec.local_experts,
            num_gpu_per_node=self.ranks_per_node,
            rank=self.rank,
            world_size=self.world_size,
            log_metrics=self.log_metrics,
            group=self.migration_group,
            comm_ranks=comm_ranks,
            stage_transfers=stage_transfers,
        )
        return _make_weight_writeback(weights, staging, writeback_rows)

    def install(self, layer: int, writeback: WeightWriteback) -> None:
        self._check_stream()
        start = time.perf_counter()
        layer %= self.metadata.num_layers
        get_global_expert_distribution_recorder().before_layer_install(layer)
        writeback()
        self.narrowed_replica_layers.discard(layer)
        self.install_enqueue_seconds += time.perf_counter() - start

    def synchronize(self):
        # The coordinator joins the worker before draining both streams.
        self._migration_stream.synchronize()
        self._owner_stream.synchronize()
        self._routing_plan = None
        self._prefetched.clear()

    def staging_memory(self) -> tuple[int, int, int]:
        """Return weight bytes, routing bytes, and the number of packed fields."""
        weight_bytes = sum(tensor.nbytes for tensor in self._weight_staging)
        routing_bytes = self._routing_buffers.nbytes
        if not self.use_grouped_p2p:
            routing_bytes += sum(route.nbytes for route in self.prefetch_routes)
        if self._gather_indices is not None:
            routing_bytes += self._gather_indices.nbytes
        packed = self._packed_fields
        if packed is None:
            return weight_bytes, routing_bytes, 0
        return (
            weight_bytes + packed.send_buffer.nbytes,
            routing_bytes,
            len(packed.packed_indices),
        )

    def allocate_warmup_buffers(self):
        return _allocate_migration_warmup_buffers(self.world_size, self._weight_staging)

    def open_transport(
        self, cpu_timeout, hccl_timeout, hccl_options, tp_probe, warmup_buffers
    ) -> None:
        self.plan_group = dist.new_group(backend="gloo", timeout=cpu_timeout)
        # Migration and foreground TP can be submitted in different orders.
        self.migration_group = dist.new_group(
            backend="hccl", timeout=hccl_timeout, pg_options=hccl_options
        )
        # Snapshots are submitted between epochs, after the previous transfers
        # drain and before the next layer starts.
        self.snapshot_group = self.migration_group
        if tp_probe is not None:
            self.snapshot_group = get_eplb_group()
            dist.all_reduce(tp_probe, group=self.snapshot_group)
        if warmup_buffers is not None:
            # HCCL initializes each collective separately. Reuse the migration
            # buffers before the first exchange, without reserving more HBM.
            send, recv = warmup_buffers
            if self.spec.source_groups == self.world_size:
                all_gather_single(
                    recv.view(torch.int64).flatten()[: self.world_size],
                    send.view(torch.int64)[:1],
                    group=self.snapshot_group,
                )
            dist.reduce(send.view(torch.int32), dst=0, group=self.snapshot_group)
            if self._use_exchange:
                warm_up_exchange(
                    *warmup_buffers,
                    self.world_size,
                    self.migration_group,
                    use_all_to_all=self.use_all_to_all,
                )
            _warm_migration_group(self.migration_group, *warmup_buffers)

    def close(self) -> None:
        dist.destroy_process_group(self.migration_group)
        dist.destroy_process_group(self.plan_group)
