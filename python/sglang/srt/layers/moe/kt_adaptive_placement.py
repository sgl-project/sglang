# SPDX-License-Identifier: Apache-2.0
"""Moves experts between the GPU slots and the CPU of the KTransformers hybrid MoE as routing shifts.

kt-kernel holds every expert of every layer on the CPU; the GPU holds ``num_slots`` of them per
layer. One device table per layer, ``slot_of[expert] -> GPU slot or -1``, is the only record of
which side computes an expert: every forward derives both the GPU's slot ids and the CPU's expert
ids from one read of it, so each routed (token, expert) pair is computed exactly once.

A move (expert A leaves slot s, expert B takes it) never makes the host wait for the device:

    evict    the compute stream writes slot_of[A] = -1, then records event E. A now runs on the CPU.
    copy     a side stream waits for E, which follows every kernel that can still read slot s for A,
             copies B's weights from pinned host memory into slot s and records event C.
    publish  at a later forward, once the host has seen C complete, the compute stream waits on C
             (ordering the copy before the write on the device) and writes slot_of[B] = s.

Between evict and publish both A and B run on the CPU, which always holds them.

With tensor parallelism every rank holds a shard of each slot and its own tables. Every
``tp_every`` forwards the ranks agree, with one small all-reduce on the CPU group, on how many
moves (in plan order) all of them have staged and copied; each rank then evicts and publishes
exactly those, so all ranks write their tables at the same forward.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from typing import Optional

import msgspec
import torch

from sglang.srt.runtime_context import get_buffer
from sglang.srt.utils import (
    create_device_stream,
    get_compiler_backend,
    is_device_stream_capturing,
    is_pin_memory_available,
)

logger = logging.getLogger(__name__)

_ENGINE_SLOT = "kt_adaptive_placement"
# Arbitrary; often enough to see the placement follow a traffic shift.
_LOG_INTERVAL_S = 60.0


class _Move(msgspec.Struct, kw_only=True):
    layer: int
    slot: int
    out_expert: int
    in_expert: int
    # Position in the plan order, the same on every TP rank.
    seq: int = -1
    # Pinned host staging, [2I, H] and [H, I]; None after a failed load.
    w13: Optional[torch.Tensor] = None
    w2: Optional[torch.Tensor] = None
    # Device event recorded after the copy into the slot.
    copy_done: Optional[object] = None


class _Layer(msgspec.Struct, kw_only=True):
    # Device int32 [E]: the GPU slot of each expert, -1 where the CPU computes it.
    slot_of: torch.Tensor
    # Host mirror of the slots; -1 while a slot is being filled.
    logical_of_slot: list[int]
    w13: torch.Tensor  # device [S, 2I, H]
    w2: torch.Tensor  # device [S, H, I]
    # Device float32 [E]: routed pairs per expert since the last read, and those the GPU computed.
    routed_counts: torch.Tensor
    gpu_counts: torch.Tensor
    # Single GPU only: staged moves, evicted at this layer's next forward, then copying.
    ready: list[_Move] = []
    copying: list[_Move] = []
    # Experts of planned moves that are not published yet; no other move may touch them.
    busy_experts: set[int] = set()


class ExpertWeightSource:
    """Reads one expert from a Hugging Face safetensors checkpoint into the GPU slot layout of the
    unquantized fused MoE: w13 = [gate; up] as [2I, H] and w2 = down as [H, I], restricted to this
    rank's shard of the intermediate dimension."""

    def __init__(
        self,
        model_dir: str,
        *,
        tp_rank: int = 0,
        key_format: str = "model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
    ):
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path) as f:
                self._weight_map = json.load(f)["weight_map"]
        else:
            self._weight_map = None  # a single model.safetensors
        self._model_dir = model_dir
        self._tp_rank = tp_rank
        self._key_format = key_format
        self._handles: dict[str, object] = {}

    def _tensor(self, *, layer: int, expert: int, proj: str) -> torch.Tensor:
        from safetensors import safe_open

        name = self._key_format.format(layer=layer, expert=expert, proj=proj)
        file_name = (
            "model.safetensors" if self._weight_map is None else self._weight_map[name]
        )
        handle = self._handles.get(file_name)
        if handle is None:
            path = os.path.join(self._model_dir, file_name)
            handle = safe_open(path, framework="pt")
            self._handles[file_name] = handle
        return handle.get_tensor(name)

    def load(
        self, *, layer: int, expert: int, w13_out: torch.Tensor, w2_out: torch.Tensor
    ) -> None:
        shard = w2_out.shape[1]
        rows = slice(self._tp_rank * shard, (self._tp_rank + 1) * shard)
        w13_out[:shard].copy_(
            self._tensor(layer=layer, expert=expert, proj="gate_proj")[rows]
        )
        w13_out[shard:].copy_(
            self._tensor(layer=layer, expert=expert, proj="up_proj")[rows]
        )
        w2_out.copy_(
            self._tensor(layer=layer, expert=expert, proj="down_proj")[:, rows]
        )


class PlacementEngine:
    """Chooses which experts occupy the GPU slots of every hybrid MoE layer and moves them there.

    Every ``interval_s`` the routing counts of all layers are read without a host wait and folded
    into a moving average with weight ``decay`` per read. A CPU expert replaces the coldest GPU
    resident when its average is at least ``min_count`` and more than ``1 + hysteresis`` times the
    resident's. One decision starts at most ``max_moves`` moves and at most ``max_inflight`` are
    unpublished at any time; a loader thread stages each incoming expert from the checkpoint.
    """

    def __init__(
        self,
        *,
        source: ExpertWeightSource,
        interval_s: float = 1.0,
        max_moves: int = 64,
        decay: float = 0.9,
        hysteresis: float = 0.5,
        min_count: float = 8.0,
        max_inflight: int = 32,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Optional[object] = None,
        tp_every: int = 4,
    ):
        self._source = source
        self._interval_s = interval_s
        self._max_moves = max_moves
        self._decay = decay
        self._hysteresis = hysteresis
        self._min_count = min_count
        self._max_inflight = max_inflight
        self._tp_rank = tp_rank
        self._tp_size = tp_size
        self._tp_group = tp_group
        self._tp_every = tp_every

        self._layers: dict[int, _Layer] = {}
        self._layer_order: list[int] = []
        self._first_layer: Optional[int] = None
        self._device: Optional[torch.device] = None
        self._device_module = None
        self._side_stream = None

        self._ema: Optional[torch.Tensor] = None  # host float64 [L, E]
        self._host_counts: Optional[torch.Tensor] = None  # host [L, 2, E]
        self._read_done = None  # device event of the pending counts read
        self._t_last_read = time.monotonic()
        self._forwards = 0
        self._planned = 0
        self._inflight = 0
        self._moves_done = 0

        self._to_stage: queue.Queue[_Move] = queue.Queue()
        self._staged: queue.Queue[_Move] = queue.Queue()
        self._pool: queue.Queue[tuple[torch.Tensor, torch.Tensor]] = queue.Queue()

        # TP bookkeeping, the same on every rank: moves [0, n) evicted / published.
        self._tp_staged: dict[int, _Move] = {}
        self._tp_evicted = 0
        self._tp_published = 0
        self._tp_inflight: list[_Move] = []  # evicted, not yet published, in plan order

        self._log_t = time.monotonic()
        self._log_moves = 0
        self._log_routed = 0.0
        self._log_gpu = 0.0

    # ------------------------------------------------------------------ setup

    def register_layer(
        self, *, layer: int, w13: torch.Tensor, w2: torch.Tensor, num_experts: int
    ) -> None:
        """Adds a layer whose slot s holds expert s, as the KT weight loader leaves it."""
        num_slots = w13.shape[0]
        slot_of = torch.full((num_experts,), -1, dtype=torch.int32)
        slot_of[:num_slots] = torch.arange(num_slots, dtype=torch.int32)
        self._layers[layer] = _Layer(
            slot_of=slot_of.to(w13.device),
            logical_of_slot=list(range(num_slots)),
            w13=w13,
            w2=w2,
            routed_counts=torch.zeros(
                num_experts, dtype=torch.float32, device=w13.device
            ),
            gpu_counts=torch.zeros(num_experts, dtype=torch.float32, device=w13.device),
        )
        self._layer_order = sorted(self._layers)
        self._first_layer = self._layer_order[0]
        if self._device is None:
            self._start(layer=layer, w13=w13, w2=w2)

    def _start(self, *, layer: int, w13: torch.Tensor, w2: torch.Tensor) -> None:
        self._check_source(layer=layer, w13=w13, w2=w2)
        self._device = w13.device
        self._device_module = torch.get_device_module(w13.device)
        self._side_stream = create_device_stream(w13.device)
        pin = is_pin_memory_available(w13.device)
        for _ in range(max(8, self._max_inflight // 2)):
            self._pool.put(
                (
                    torch.empty(w13.shape[1:], dtype=w13.dtype, pin_memory=pin),
                    torch.empty(w2.shape[1:], dtype=w2.dtype, pin_memory=pin),
                )
            )
        loader = threading.Thread(
            target=self._load_loop, name="kt-placement-loader", daemon=True
        )
        loader.start()
        logger.info(
            "KT adaptive placement: %d GPU slots per MoE layer, the CPU holds every expert",
            w13.shape[0],
        )

    def _check_source(self, *, layer: int, w13: torch.Tensor, w2: torch.Tensor) -> None:
        # A move copies the checkpoint's bytes into a slot; they must be what the weight loader put there.
        w13_ref = torch.empty(w13.shape[1:], dtype=w13.dtype)
        w2_ref = torch.empty(w2.shape[1:], dtype=w2.dtype)
        try:
            self._source.load(layer=layer, expert=0, w13_out=w13_ref, w2_out=w2_ref)
            same = torch.equal(w13_ref, w13[0].cpu()) and torch.equal(
                w2_ref, w2[0].cpu()
            )
        except (KeyError, OSError, RuntimeError) as e:
            raise RuntimeError(
                f"KT adaptive placement cannot read layer {layer} expert 0 from the checkpoint "
                f"in the GPU slot layout: {e}"
            ) from e
        if not same:
            raise RuntimeError(
                f"KT adaptive placement: the checkpoint's layer {layer} expert 0 differs from "
                "GPU slot 0; it needs unquantized GPU experts loaded from --kt-weight-path"
            )

    def _load_loop(self) -> None:
        while True:
            move = self._to_stage.get()
            w13, w2 = self._pool.get()
            try:
                self._source.load(
                    layer=move.layer, expert=move.in_expert, w13_out=w13, w2_out=w2
                )
            except Exception:
                logger.exception(
                    "KT adaptive placement: loading layer %d expert %d failed",
                    move.layer,
                    move.in_expert,
                )
                self._pool.put((w13, w2))
            else:
                move.w13, move.w2 = w13, w2
            self._staged.put(move)

    # ------------------------------------------------------------------ per forward

    def route(
        self, layer: int, topk_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Issues this layer's due table writes, then returns (GPU slot ids, CPU expert ids) for
        ``topk_ids``, each -1 where the other side computes the pair."""
        if layer == self._first_layer:
            self._tick()
        st = self._layers[layer]
        if self._tp_size == 1:
            self._apply_due(st)
        return _route_ops(st.slot_of, topk_ids, st.routed_counts, st.gpu_counts)

    def _tick(self) -> None:
        if is_device_stream_capturing(self._device):
            raise RuntimeError(
                "KT adaptive placement changes the slot tables from the host between forwards, "
                "so its MoE step cannot be recorded into a full device graph; use "
                "--cuda-graph-backend-decode breakable or run decode eagerly"
            )
        self._forwards += 1
        if self._tp_size > 1:
            self._tick_tp()
        else:
            self._tick_single()

    def _tick_single(self) -> None:
        for move in self._drain_staged():
            st = self._layers[move.layer]
            if move.w13 is None:
                self._finish(st=st, move=move, published=False)
            else:
                st.ready.append(move)
        if self._read_done is not None and self._read_done.query():
            self._consume_read()
        if self._read_done is None and self._read_due():
            self._start_read()

    def _apply_due(self, st: _Layer) -> None:
        cur = self._device_module.current_stream(self._device)
        copying = []
        for move in st.copying:
            if move.copy_done.query():
                self._publish(move=move, cur=cur)
            else:
                copying.append(move)
        st.copying = copying
        for move in st.ready:
            self._evict_and_copy(move=move, cur=cur)
            st.copying.append(move)
        st.ready = []

    def _tick_tp(self) -> None:
        for move in self._drain_staged():
            if move.w13 is None:
                raise RuntimeError(
                    f"KT adaptive placement: staging layer {move.layer} expert "
                    f"{move.in_expert} failed; with tensor parallelism every rank must make "
                    "every move"
                )
            self._tp_staged[move.seq] = move
        if self._forwards % self._tp_every:
            return
        staged, copied, want_read, read_done = self._tp_agree()
        cur = self._device_module.current_stream(self._device)
        # Publish what every rank has copied, then evict what every rank has staged.
        while self._tp_published < copied:
            move = self._tp_inflight.pop(0)
            self._publish(move=move, cur=cur)
            self._tp_published += 1
        while self._tp_evicted < staged:
            move = self._tp_staged.pop(self._tp_evicted)
            self._evict_and_copy(move=move, cur=cur)
            self._tp_inflight.append(move)
            self._tp_evicted += 1
        if read_done:
            self._consume_read()
        elif want_read and self._read_done is None:
            self._start_read()

    def _tp_agree(self) -> list[int]:
        # Each count is a prefix of the plan order, so its minimum over the ranks is what all have.
        staged = self._tp_evicted
        while staged in self._tp_staged:
            staged += 1
        copied = self._tp_published
        for move in self._tp_inflight:
            if not move.copy_done.query():
                break
            copied += 1
        want_read = self._read_done is None and self._read_due()
        read_done = self._read_done is not None and self._read_done.query()
        local = torch.tensor(
            [staged, copied, int(want_read), int(read_done)], dtype=torch.int64
        )
        torch.distributed.all_reduce(
            local, op=torch.distributed.ReduceOp.MIN, group=self._tp_group
        )
        return local.tolist()

    def _drain_staged(self) -> list[_Move]:
        moves = []
        while True:
            try:
                moves.append(self._staged.get_nowait())
            except queue.Empty:
                return moves

    def _evict_and_copy(self, *, move: _Move, cur) -> None:
        st = self._layers[move.layer]
        st.slot_of[move.out_expert] = -1
        st.logical_of_slot[move.slot] = -1
        evicted = self._device_module.Event()
        evicted.record(cur)
        with self._device_module.stream(self._side_stream):
            self._side_stream.wait_event(evicted)
            st.w13[move.slot].copy_(move.w13, non_blocking=True)
            st.w2[move.slot].copy_(move.w2, non_blocking=True)
            move.copy_done = self._device_module.Event()
            move.copy_done.record(self._side_stream)

    def _publish(self, *, move: _Move, cur) -> None:
        # The host has seen the copy complete; the wait also orders it before the write on the device.
        cur.wait_event(move.copy_done)
        st = self._layers[move.layer]
        st.slot_of[move.in_expert] = move.slot
        st.logical_of_slot[move.slot] = move.in_expert
        self._finish(st=st, move=move, published=True)

    def _finish(self, *, st: _Layer, move: _Move, published: bool) -> None:
        st.busy_experts.discard(move.in_expert)
        st.busy_experts.discard(move.out_expert)
        if move.w13 is not None:
            self._pool.put((move.w13, move.w2))
        self._inflight -= 1
        self._moves_done += int(published)

    # ------------------------------------------------------------------ decisions

    def _read_due(self) -> bool:
        return time.monotonic() - self._t_last_read >= self._interval_s

    def _start_read(self) -> None:
        cur = self._device_module.current_stream(self._device)
        counts = torch.stack(
            [
                torch.stack([self._layers[l].routed_counts, self._layers[l].gpu_counts])
                for l in self._layer_order
            ]
        )
        if self._host_counts is None:
            self._host_counts = torch.empty(
                counts.shape,
                dtype=counts.dtype,
                pin_memory=is_pin_memory_available(self._device),
            )
        self._host_counts.copy_(counts, non_blocking=True)
        for l in self._layer_order:  # after the copy on the same stream
            self._layers[l].routed_counts.zero_()
            self._layers[l].gpu_counts.zero_()
        self._read_done = self._device_module.Event()
        self._read_done.record(cur)
        self._t_last_read = time.monotonic()

    def _consume_read(self) -> None:
        self._read_done = None
        counts = self._host_counts.double()
        if self._tp_size > 1:
            # The ranks route the same tokens; summing makes every rank plan from the same numbers.
            torch.distributed.all_reduce(counts, group=self._tp_group)
            counts /= self._tp_size
        routed = counts[:, 0]
        self._ema = routed if self._ema is None else self._decay * self._ema + routed
        self._plan()
        self._log_progress(routed=float(routed.sum()), gpu=float(counts[:, 1].sum()))

    def _plan(self) -> None:
        budget = min(self._max_moves, self._max_inflight - self._inflight)
        if budget <= 0:
            return
        candidates = []
        for row, layer in enumerate(self._layer_order):
            st = self._layers[layer]
            swaps = _plan_layer(
                score=self._ema[row].tolist(),
                logical_of_slot=st.logical_of_slot,
                busy=st.busy_experts,
                min_count=self._min_count,
                hysteresis=self._hysteresis,
            )
            candidates += [
                (gain, layer, slot, out, inc) for gain, slot, out, inc in swaps
            ]
        candidates.sort(reverse=True)
        for _, layer, slot, out_expert, in_expert in candidates[:budget]:
            self._layers[layer].busy_experts.update((out_expert, in_expert))
            move = _Move(
                layer=layer,
                slot=slot,
                out_expert=out_expert,
                in_expert=in_expert,
                seq=self._planned,
            )
            self._planned += 1
            self._inflight += 1
            self._to_stage.put(move)

    def _log_progress(self, *, routed: float, gpu: float) -> None:
        self._log_routed += routed
        self._log_gpu += gpu
        now = time.monotonic()
        if now - self._log_t < _LOG_INTERVAL_S:
            return
        if self._tp_rank == 0 and self._log_routed > 0:
            logger.info(
                "KT adaptive placement: %d experts moved in the last %.0f s, %d in flight; "
                "the GPU computed %.1f%% of %d routed pairs",
                self._moves_done - self._log_moves,
                now - self._log_t,
                self._inflight,
                100.0 * self._log_gpu / self._log_routed,
                self._log_routed,
            )
        self._log_t = now
        self._log_moves = self._moves_done
        self._log_routed = self._log_gpu = 0.0


def _plan_layer(
    *,
    score: list[float],
    logical_of_slot: list[int],
    busy: set[int],
    min_count: float,
    hysteresis: float,
) -> list[tuple[float, int, int, int]]:
    """Swaps (gain, slot, out_expert, in_expert) for one layer: the hottest experts the GPU lacks,
    in turn against its coldest residents, while each is above ``min_count`` and more than
    ``1 + hysteresis`` times as hot as the resident it replaces."""
    resident = sorted(
        (score[e], s, e)
        for s, e in enumerate(logical_of_slot)
        if e >= 0 and e not in busy
    )
    on_gpu = {e for e in logical_of_slot if e >= 0}
    hottest = sorted(range(len(score)), key=lambda e: -score[e])[: len(logical_of_slot)]
    incoming = [e for e in hottest if e not in on_gpu and e not in busy]
    swaps = []
    for (out_score, slot, out_expert), in_expert in zip(resident, incoming):
        in_score = score[in_expert]
        if in_score < min_count or in_score <= (1.0 + hysteresis) * out_score:
            break
        swaps.append((in_score - out_score, slot, out_expert, in_expert))
    return swaps


def _route_ops_eager(
    slot_of: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_counts: torch.Tensor,
    gpu_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = topk_ids.reshape(-1)
    # Padded rows carry -1: they are counted nowhere and go to neither side.
    routed = flat >= 0
    experts = flat.clamp(min=0)
    slots = torch.where(routed, slot_of.index_select(0, experts), -1)
    on_gpu = slots >= 0
    routed_counts.index_add_(0, experts, routed.to(torch.float32))
    gpu_counts.index_add_(0, experts, on_gpu.to(torch.float32))
    gpu_ids = slots.view(topk_ids.shape).to(topk_ids.dtype)
    cpu_ids = torch.where(on_gpu.view(topk_ids.shape), -1, topk_ids)
    return gpu_ids, cpu_ids


# One fused kernel instead of about seven launches per layer and forward.
_route_ops = torch.compile(
    _route_ops_eager, dynamic=True, backend=get_compiler_backend()
)


def get_engine(*, model_dir: str) -> PlacementEngine:
    """The process's engine; the first hybrid MoE layer to register creates it."""
    return get_buffer(_ENGINE_SLOT, lambda: _create_engine(model_dir=model_dir))


def _create_engine(*, model_dir: str) -> PlacementEngine:
    from sglang.srt.distributed.parallel_state import get_moe_tp_group
    from sglang.srt.environ import envs

    group = get_moe_tp_group()
    return PlacementEngine(
        source=ExpertWeightSource(model_dir, tp_rank=group.rank_in_group),
        interval_s=envs.SGLANG_KT_ADAPTIVE_PLACEMENT_INTERVAL_S.get(),
        max_moves=envs.SGLANG_KT_ADAPTIVE_PLACEMENT_MAX_MOVES.get(),
        tp_rank=group.rank_in_group,
        tp_size=group.world_size,
        tp_group=group.cpu_group if group.world_size > 1 else None,
    )
