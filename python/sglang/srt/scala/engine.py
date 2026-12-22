# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SCALA engine: membership snapshot -> cached per-layer copies -> arenas.

One instance per model runner.  Per scheduling unit it reads the immutable
``MembershipSnapshot`` SGLang attached to the forward batch, rebuilds only the
family blocks whose membership version changed (H2D pages / request slots) or
whose payload is inherently per-unit (exact append rows), and hands the
per-layer copies to the arena machine: as one native transfer program for a
decode unit, or as the event-pipelined per-layer submission for a prefill unit.

Enqueue timing is load-bearing for decode: the program's per-slot
``wait CONSUMED`` parks the transfer stream until the graph runs, and while any
stream is parked on a memory-op wait, the first launch of a not-yet-loaded
(JIT or lazily loaded) kernel synchronizes with the device and deadlocks the
host.  The decode graph runner therefore calls ``launch_unit`` only after batch
loading, right before the graph launch.  Once a program is enqueued the unit
must run to completion: any failure poisons the engine (fail-stop).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    get_breakable_capture_recorder,
)
from sglang.srt.model_executor.runner_backend_utils.replay_hooks import (
    has_replay_hooks,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.scala.arena import ArenaTransferMachine, LayerCopies
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    check_families,
)
from sglang.srt.scala.membership import MembershipSnapshot
from sglang.srt.scala.program import TransferProgram, coalesce_rows, family_block

_MODES = ("prefill", "decode")


class ScalaStats(msgspec.Struct):
    units: int = 0
    programs: dict[str, int] = {}
    h2d_bytes: dict[str, int] = {}
    d2h_bytes: dict[str, int] = {}
    h2d_descriptors: int = 0  # last unit
    d2h_descriptors: int = 0
    h2d_copies: int = 0  # cumulative descriptors
    d2h_copies: int = 0
    block_rebuilds: dict[str, int] = {}
    fresh_slot_units: int = 0
    cow_slot_units: int = 0  # units seeding a slot from a radix prefix's donated state
    cow_duplicate_slots: int = (
        0  # slots that shared a donor with another slot in their unit
    )
    tracked_slot_units: int = 0  # units writing back ping-pong checkpoint slots
    build_ns: int = 0
    enqueue_ns: int = 0
    decode_batch_sizes: dict[str, int] = {}
    family_arena_bytes: dict[str, int] = {}
    family_canonical_bytes: dict[str, int] = {}
    state_bytes: int = 0
    # Explicitly resident layers own native HBM state and never enter the
    # transfer machine: KDA keeps its full native pool, MLA one arena per layer.
    resident_layer_ids: tuple[int, ...] = ()
    resident_mla_layer_ids: tuple[int, ...] = ()
    resident_state_bytes: int = 0
    resident_mla_bytes: int = 0

    def to_dict(self) -> dict:
        """Flat counters for /server_info (keys shared with the workload harness)."""
        out = {
            "units": self.units,
            "h2d_descriptors": self.h2d_descriptors,
            "d2h_descriptors": self.d2h_descriptors,
            "h2d_copies": self.h2d_copies,
            "d2h_copies": self.d2h_copies,
            "fresh_slot_units": self.fresh_slot_units,
            "cow_slot_units": self.cow_slot_units,
            "cow_duplicate_slots": self.cow_duplicate_slots,
            "tracked_slot_units": self.tracked_slot_units,
            "build_ns": self.build_ns,
            "enqueue_ns": self.enqueue_ns,
            "decode_batch_sizes": dict(self.decode_batch_sizes),
            "state_bytes": self.state_bytes,
            "resident_layer_ids": list(self.resident_layer_ids),
            "resident_mla_layer_ids": list(self.resident_mla_layer_ids),
            "resident_state_bytes": self.resident_state_bytes,
            "resident_mla_bytes": self.resident_mla_bytes,
            "arena_bytes": sum(self.family_arena_bytes.values()),
        }
        out["device_bytes"] = (
            out["arena_bytes"]
            + self.state_bytes
            + self.resident_state_bytes
            + self.resident_mla_bytes
        )
        for mode in _MODES:
            out[f"{mode}_programs"] = self.programs.get(mode, 0)
            out[f"{mode}_h2d_bytes"] = self.h2d_bytes.get(mode, 0)
            out[f"{mode}_d2h_bytes"] = self.d2h_bytes.get(mode, 0)
        for name, nbytes in self.family_arena_bytes.items():
            out[f"{name}_arena_bytes"] = nbytes
            out[f"{name}_block_rebuilds"] = self.block_rebuilds.get(name, 0)
        for name, nbytes in self.family_canonical_bytes.items():
            out[f"{name}_canonical_bytes"] = nbytes
        return out


def _endpoints(
    tensors: Sequence[TensorGeometry],
    *,
    runs: tuple[int, ...],
    ordinal: int,
    arena: int,
    h2d: bool,
):
    """Expand validated tensor geometry in family_block order, before replay."""
    sources, destinations = [], []
    bounds = np.empty((4, len(tensors) * sum(runs)), dtype=np.int64)
    start = 0
    for group, count in enumerate(runs):
        if not count:
            continue
        zero = group == 1  # canonical, fresh, COW
        for tensor in tensors:
            host = tensor.zero_rows if zero else tensor.host_tensors[ordinal]
            device = tensor.arena_tensors[arena]
            sources.extend([host if h2d else device] * count)
            destinations.extend([device if h2d else host] * count)
            size = tensor.rows * tensor.row_bytes
            host_base = tensor.zero_base if zero else tensor.host_base[ordinal]
            host_size = tensor.row_bytes if zero else size
            device_base = tensor.arena_base[arena]
            bounds[:, start : start + count] = np.asarray(
                (host_base, host_size, device_base, size)
                if h2d
                else (device_base, size, host_base, host_size)
            )[:, None]
            start += count
    return sources, destinations, (torch.from_numpy(bounds), tensors[0].device_id)


class _FamilyBlocks:
    """Cached per-family descriptor blocks keyed by membership version."""

    def __init__(self, family: StateFamily) -> None:
        self.family = family
        self.h2d_key: Optional[tuple] = None
        self.h2d = np.empty((family.layer_count, 3, 0), dtype=np.uint64)
        self.h2d_runs: tuple[int, int, int] = (
            0,
            0,
            0,
        )  # canonical, zero-source, redirected runs
        self.h2d_bytes = 0
        self.d2h = self.h2d
        self.d2h_runs = 0
        self.d2h_bytes = 0
        self.row_bytes = sum(tensor.row_bytes for tensor in family.tensors)

    def update(self, snapshot: MembershipSnapshot) -> bool:
        """Refresh blocks for this unit; return whether the H2D block was rebuilt."""
        family = self.family
        if family.ownership is Ownership.TOKEN_PAGES:
            # Prefill publishes its own prefix union without changing the
            # running decode union. Their versions can coincide across a
            # phase transition even though their physical pages differ.
            key = (snapshot.mode, snapshot.pages_version)
            rebuilt = key != self.h2d_key
            if rebuilt:
                starts, lengths = coalesce_rows(
                    snapshot.pages, granule=family.page_size
                )
                self.h2d = family_block(
                    family, h2d=True, run_starts=starts, run_lengths=lengths
                )
                self.h2d_runs = (starts.size, 0, 0)
                self.h2d_bytes = (
                    int(lengths.sum()) * self.row_bytes * family.layer_count
                )
            self._update_append_rows(snapshot.rows)
        else:
            key = (
                snapshot.slots_version,
                snapshot.fresh_request_slots,
                snapshot.cow_request_slots,
                snapshot.tracked_request_slots,
            )
            rebuilt = key != self.h2d_key
            if rebuilt:
                self._update_request_slots(snapshot)
        self.h2d_key = key
        return rebuilt

    def _update_append_rows(self, rows: np.ndarray) -> None:
        family = self.family
        rows = np.unique(rows[rows >= family.page_size])  # never the reserved page
        starts, lengths = coalesce_rows(rows, granule=1)
        self.d2h = family_block(
            family, h2d=False, run_starts=starts, run_lengths=lengths
        )
        self.d2h_runs = starts.size
        self.d2h_bytes = int(lengths.sum()) * self.row_bytes * family.layer_count

    def _update_request_slots(self, snapshot: MembershipSnapshot) -> None:
        """Full-state families.

        H2D: every active request slot, read from its canonical rows, from the
        pinned zero rows (fresh slot) or from the radix donor's canonical rows
        (COW).  D2H: every active slot plus the checkpoint slots the kernels
        write this unit, so donated checkpoints survive in canonical DRAM.
        """
        family = self.family
        slots = snapshot.request_slots
        tracked = np.fromiter(
            snapshot.tracked_request_slots,
            dtype=np.int64,
            count=len(snapshot.tracked_request_slots),
        )
        written = np.union1d(slots, tracked) if tracked.size else slots
        starts, lengths = coalesce_rows(written, granule=1)
        self.d2h = family_block(
            family, h2d=False, run_starts=starts, run_lengths=lengths
        )
        self.d2h_runs = starts.size
        self.d2h_bytes = int(lengths.sum()) * self.row_bytes * family.layer_count
        fresh = np.fromiter(
            snapshot.fresh_request_slots,
            dtype=np.int64,
            count=len(snapshot.fresh_request_slots),
        )
        cow = np.array(snapshot.cow_request_slots, dtype=np.int64).reshape(-1, 2)
        resident = np.setdiff1d(
            slots, np.concatenate((fresh, cow[:, 0])), assume_unique=True
        )
        starts, lengths = coalesce_rows(resident, granule=1)
        blocks = [
            family_block(family, h2d=True, run_starts=starts, run_lengths=lengths)
        ]
        if fresh.size:
            blocks.append(
                family_block(
                    family,
                    h2d=True,
                    run_starts=fresh,
                    run_lengths=np.ones_like(fresh),
                    zero_source=True,
                )
            )
        if cow.size:
            blocks.append(
                family_block(
                    family,
                    h2d=True,
                    run_starts=cow[:, 0],
                    run_lengths=np.ones(cow.shape[0], dtype=np.int64),
                    source_rows=cow[:, 1],
                )
            )
        self.h2d = np.concatenate(blocks, axis=2) if len(blocks) > 1 else blocks[0]
        self.h2d_runs = (starts.size, fresh.size, cow.shape[0])
        self.h2d_bytes = slots.size * self.row_bytes * family.layer_count

    def layer_copies(self, ordinal: int) -> LayerCopies:
        """Per-layer copy batches with the tensors backing every descriptor."""
        family = self.family
        arena = family.arena_of_ordinal(ordinal)
        h2d_src, h2d_dst, h2d_bounds = _endpoints(
            family.tensors, runs=self.h2d_runs, ordinal=ordinal, arena=arena, h2d=True
        )
        d2h_src, d2h_dst, d2h_bounds = _endpoints(
            family.tensors,
            runs=(self.d2h_runs,),
            ordinal=ordinal,
            arena=arena,
            h2d=False,
        )
        return LayerCopies(
            h2d=self.h2d[ordinal],
            h2d_sources=h2d_src,
            h2d_destinations=h2d_dst,
            d2h=self.d2h[ordinal],
            d2h_sources=d2h_src,
            d2h_destinations=d2h_dst,
            h2d_bounds=h2d_bounds,
            d2h_bounds=d2h_bounds,
        )


class ScalaEngine:
    def __init__(
        self,
        *,
        families: Sequence[StateFamily],
        machine: ArenaTransferMachine,
        requires_prefill_graph: bool = True,
    ) -> None:
        self.families = tuple(families)
        consumer_order = check_families(self.families)
        if tuple(machine.consumer_order) != consumer_order:
            raise ValueError("SCALA arena machine and families disagree on layers")
        self.machine = machine
        self.requires_prefill_graph = requires_prefill_graph
        self._blocks = {family.name: _FamilyBlocks(family) for family in self.families}
        self._layer_owner: dict[int, tuple[str, int]] = {
            layer_id: (family.name, ordinal)
            for family in self.families
            for ordinal, layer_id in enumerate(family.layer_ids)
        }
        self.program = TransferProgram(
            state_slots=tuple(machine.slot_of_layer[l] for l in consumer_order)
        )
        self._single_family = len(self.families) == 1
        self._h2d_signature: Optional[tuple] = None
        self.unit_mode: Optional[str] = None
        self._launched = False
        self._poisoned = False
        self.pd_enabled = False
        # At most one completion reference per physical recurrent slot.
        slot_count = max(
            (f.rows for f in self.families if f.ownership is Ownership.REQUEST_SLOTS),
            default=0,
        )
        self._slot_writers = np.empty(slot_count, dtype=object)
        self.profile_nvtx = envs.SGLANG_SCALA_PROFILE_NVTX.get()
        self._profiler_started = False
        self.stats = ScalaStats(
            family_arena_bytes={f.name: f.arena_bytes for f in self.families},
            family_canonical_bytes={f.name: f.canonical_bytes for f in self.families},
            state_bytes=machine.arena_state.numel()
            * machine.arena_state.element_size(),
        )

    # -- SGLang-facing properties --------------------------------------------

    @property
    def arena_state(self) -> torch.Tensor:
        return self.machine.arena_state

    @property
    def unit_active(self) -> bool:
        return self.unit_mode is not None

    # -- unit lifecycle -------------------------------------------------------

    @contextmanager
    def unit_scope(self):
        """Bracket one forward: abort the unit if it raises, finish it otherwise."""
        try:
            yield
        except BaseException:
            self.abort_unit()
            raise
        self.finish_unit()

    def begin_unit_checked(
        self,
        forward_batch,
        *,
        decode_can_run_graph: Optional[bool],
        prefill_can_run_graph: Optional[bool],
    ) -> ScalaEngine:
        """Validate graph replay before the runtime can submit any transfer."""
        if forward_batch.forward_mode.is_decode_or_idle() and not decode_can_run_graph:
            raise RuntimeError(
                "SCALA decode requires one full-model CUDA graph replay; "
                "eager decode fallback is unsupported"
            )
        # A replay hook may replay the decode graph again, and the unit has one
        # transfer program: the second replay would wait for READY words that
        # nothing writes.
        if decode_can_run_graph and has_replay_hooks():
            raise RuntimeError("SCALA decode requires single-replay CUDA graph steps")
        if (
            forward_batch.forward_mode.is_extend()
            and not prefill_can_run_graph
            and self.requires_prefill_graph
        ):
            prefix_lens = forward_batch.extend_prefix_lens_cpu
            extend_lens = forward_batch.extend_seq_lens_cpu
            raise RuntimeError(
                "SCALA prefill requires native breakable CUDA graph replay; "
                "eager prefill fallback is unsupported "
                f"(tokens={forward_batch.input_ids.numel()}, batch={forward_batch.batch_size}, "
                f"prefix_lens={None if prefix_lens is None else list(prefix_lens)}, "
                f"extend_lens={None if extend_lens is None else list(extend_lens)}, "
                f"return_logprob={forward_batch.return_logprob})"
            )
        self.begin_unit(forward_batch)
        return self

    def begin_unit(self, forward_batch) -> None:
        if self._poisoned:
            raise RuntimeError(
                "SCALA engine is poisoned: a transfer program was enqueued whose unit failed"
            )
        if self.unit_mode is not None:
            raise RuntimeError("SCALA scheduling units may not overlap")
        if (
            torch.cuda.is_current_stream_capturing()
            or get_breakable_capture_recorder() is not None
            or get_is_capture_mode()
        ):
            raise RuntimeError("SCALA units are never begun during graph capture")
        mode = forward_batch.forward_mode
        is_decode = mode.is_decode()
        if not is_decode and not mode.is_extend():
            raise ValueError(f"SCALA does not support forward mode {mode}")
        snapshot: Optional[MembershipSnapshot] = forward_batch.scala_membership
        if snapshot is None:
            raise RuntimeError("SCALA unit has no membership snapshot")
        if self.profile_nvtx:
            if is_decode and not self._profiler_started:
                # nsys --capture-range=cudaProfilerApi: collect decode only.
                torch.cuda.cudart().cudaProfilerStart()
                self._profiler_started = True
                # Profiling only: with nsys --capture-range=cudaProfilerApi
                # --capture-range-end=stop-shutdown, a bounded Stop lets nsys
                # end collection and shut the app down cleanly instead of
                # waiting on SGLang's process tree forever.
                self._profile_stop_after = (
                    envs.SGLANG_SCALA_PROFILE_STOP_AFTER_UNITS.get()
                )
                self._profiled_units = 0
            if is_decode and self._profiler_started and self._profile_stop_after:
                self._profiled_units += 1
                if self._profiled_units == self._profile_stop_after:
                    torch.cuda.cudart().cudaProfilerStop()
            torch.cuda.nvtx.range_push(f"scala.unit.{snapshot.mode}")
        started = time.perf_counter_ns()
        rebuilt = self._update_blocks(snapshot)
        if is_decode:
            self._build_program(rebuilt)
        else:
            self.machine.begin_prefill_unit(self._layer_copies())
        self.stats.build_ns += time.perf_counter_ns() - started
        if self.profile_nvtx:
            torch.cuda.nvtx.range_pop()
        if self.pd_enabled and is_decode and self._slot_writers.size:
            self._write_slots = snapshot.request_slots
            self._track_slots = snapshot.tracked_request_slots
        self.unit_mode = snapshot.mode
        self._launched = not is_decode  # prefill submits from the layer breaks
        self._account(snapshot, forward_batch.batch_size)

    def launch_unit(self) -> None:
        """Decode: enqueue the program; must be immediately followed by the graph launch."""
        if self.unit_mode is None:
            raise RuntimeError("SCALA launch_unit without a prepared unit")
        if self.unit_mode == "decode":
            if self._launched:
                raise RuntimeError("SCALA unit program enqueued twice")
            started = time.perf_counter_ns()
            self.machine.enqueue(self.program)
            self.stats.enqueue_ns += time.perf_counter_ns() - started
        self._launched = True

    def finish_unit(self) -> None:
        """The unit's graph replay was launched; the transfers will be consumed."""
        if self.unit_mode is None:
            return
        if not self._launched:
            self._poisoned = True
            raise RuntimeError("SCALA unit ran without its transfer program")
        if self.unit_mode == "prefill":
            self.machine.end_prefill_unit()
        if self.pd_enabled:
            # Decode too: the graph's own join covers the branch that writes
            # CONSUMED, not the D2H the transfer program issues after it.
            self._join_canonical_writeback()
        self.unit_mode = None

    def _join_canonical_writeback(self) -> None:
        """Include D2H in native forward/result completion without a host wait.

        SGLang records its completion/copy events after the forward returns.
        Joining here covers this unit, before the overlap loop launches another.
        """
        if self._poisoned:
            raise RuntimeError("Cannot export state from a poisoned SCALA engine")
        compute_stream = torch.cuda.current_stream(self.machine.device)
        for stream in self.machine.transfer_streams:
            compute_stream.wait_stream(stream)
        if self.unit_mode == "decode" and self._slot_writers.size:
            # The join covers every layer, including checkpoint writes. A later
            # writer of the same slot subsumes earlier ones by transfer FIFO.
            done = compute_stream.record_event()
            self._slot_writers[self._write_slots] = done
            if self._track_slots:
                self._slot_writers[list(self._track_slots)] = done

    def wait_for_recurrent_slot(self, slot: int) -> None:
        """Fence only this slot's last write before exposing it to a PD peer."""
        if self._poisoned or self.unit_active:
            raise RuntimeError(
                "Cannot export a slot from a poisoned or active SCALA engine"
            )
        done = self._slot_writers[slot]
        if done is not None:
            done.synchronize()
            self._slot_writers[slot] = None

    def drain_canonical_writeback(self) -> None:
        """Host wait until no queued transfer can still write canonical rows.

        For host-thread and peer access to canonical memory that the per-unit
        join cannot order: a step still in flight in the overlap loop.
        """
        if self._poisoned:
            # A poisoned engine may have a stream parked on a wait forever.
            raise RuntimeError(
                "Cannot read canonical state from a poisoned SCALA engine"
            )
        for stream in self.machine.transfer_streams:
            stream.synchronize()

    def abort_unit(self) -> None:
        """The unit failed after its transfers were submitted: fail-stop."""
        if self.unit_mode is not None and self._launched:
            self._poisoned = True
        self.unit_mode = None

    def _update_blocks(self, snapshot: MembershipSnapshot) -> bool:
        rebuilt = False
        for name, blocks in self._blocks.items():
            if blocks.update(snapshot):
                rebuilt = True
                self.stats.block_rebuilds[name] = (
                    self.stats.block_rebuilds.get(name, 0) + 1
                )
        return rebuilt

    def _build_program(self, rebuilt: bool) -> None:
        if any(blocks.h2d_runs[2] for blocks in self._blocks.values()):
            raise RuntimeError(
                "SCALA radix COW slots are admitted by prefill units only"
            )
        signature = tuple(blocks.h2d_key for blocks in self._blocks.values())
        if rebuilt or signature != self._h2d_signature:
            self._install(h2d=True)
            self._h2d_signature = signature
        self._install(h2d=False)

    def _install(self, *, h2d: bool) -> None:
        if self._single_family:
            blocks = next(iter(self._blocks.values()))
            self.program.set_direction_block(
                h2d=h2d, block=blocks.h2d if h2d else blocks.d2h
            )
            return
        jobs = []
        for layer_id in self.machine.consumer_order:
            name, ordinal = self._layer_owner[layer_id]
            blocks = self._blocks[name]
            jobs.append((blocks.h2d if h2d else blocks.d2h)[ordinal])
        self.program.set_direction(h2d=h2d, jobs=jobs)

    def _layer_copies(self) -> dict[int, LayerCopies]:
        copies = {}
        for layer_id in self.machine.consumer_order:
            name, ordinal = self._layer_owner[layer_id]
            copies[layer_id] = self._blocks[name].layer_copies(ordinal)
        return copies

    def _account(self, snapshot: MembershipSnapshot, batch_size: int) -> None:
        stats = self.stats
        mode = snapshot.mode
        stats.units += 1
        stats.programs[mode] = stats.programs.get(mode, 0) + 1
        stats.h2d_bytes[mode] = stats.h2d_bytes.get(mode, 0) + sum(
            b.h2d_bytes for b in self._blocks.values()
        )
        stats.d2h_bytes[mode] = stats.d2h_bytes.get(mode, 0) + sum(
            b.d2h_bytes for b in self._blocks.values()
        )
        h2d = sum(b.h2d.shape[0] * b.h2d.shape[2] for b in self._blocks.values())
        d2h = sum(b.d2h.shape[0] * b.d2h.shape[2] for b in self._blocks.values())
        stats.h2d_descriptors, stats.d2h_descriptors = h2d, d2h
        stats.h2d_copies += h2d
        stats.d2h_copies += d2h
        if snapshot.fresh_request_slots:
            stats.fresh_slot_units += 1
        if snapshot.cow_request_slots:
            stats.cow_slot_units += 1
            donors = [src for _, src in snapshot.cow_request_slots]
            stats.cow_duplicate_slots += len(donors) - len(set(donors))
        if snapshot.tracked_request_slots:
            stats.tracked_slot_units += 1
        if mode == "decode":
            key = str(batch_size)
            stats.decode_batch_sizes[key] = stats.decode_batch_sizes.get(key, 0) + 1

    # -- layer consumer hooks -------------------------------------------------

    def _explicitly_resident(self, layer_id: int) -> bool:
        """Native HBM state (resident KDA pool or MLA arena): no transfer to gate."""
        return (
            layer_id in self.stats.resident_layer_ids
            or layer_id in self.stats.resident_mla_layer_ids
        )

    def begin_state_consumer(self, layer_id: int, *, decode: bool) -> None:
        if self._explicitly_resident(layer_id):
            return
        if decode:
            if torch.cuda.is_current_stream_capturing():
                self.machine.capture_begin_consumer(layer_id)
            elif self.unit_mode is not None:
                raise RuntimeError(
                    "SCALA decode consumers must execute inside one CUDA graph"
                )
            return
        self.machine.prefill_wait_ready(layer_id)

    def end_state_consumer(self, layer_id: int, *, decode: bool) -> None:
        if self._explicitly_resident(layer_id):
            return
        if decode:
            if torch.cuda.is_current_stream_capturing():
                self.machine.capture_end_consumer(layer_id)
            elif self.unit_mode is not None:
                raise RuntimeError(
                    "SCALA decode consumers must execute inside one CUDA graph"
                )
            return
        self.machine.prefill_mark_consumed(layer_id)

    def finish_decode_graph_capture(self, *_args) -> None:
        """Model-runner capture tail hook: join the fixed state side branches."""
        if torch.cuda.is_current_stream_capturing():
            self.machine.finish_capture()
