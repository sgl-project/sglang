"""Dynamic expert placement for Inkling-2 (EPLB: swap-only, no redundant experts) on the ROCm AITER MoE path.

Under expert parallelism every rank runs its local experts over all routed rows, and the MoE all-reduce waits for the
rank with the most rows. Which experts are popular depends on the served content, so the placement follows the
traffic: the gate counts routed rows per physical slot in large prefill steps (route_topk's counts; group rank 0
counts every row, or, when the caller passes the step's token count under sequence-parallel prefill, every rank
counts its own block), and every REFIT_TOKENS counted tokens, up to MAX_REFITS times, each layer swaps expert slots
between ranks (sglang.srt.eplb.swap_planner, shared with Muse Spark), moving its heaviest rank toward the mean. A
swap moves the two experts' weights between their ranks, renumbers the gate's rows in place and rebinds
expert_slots, so the model computes the same function and captured graphs keep their addresses. The router breaks
ties by logical expert id (the gate's slot map, updated in place), so a move cannot change which experts a row picks.
Only a step's real rows count: the padding rows of a captured graph's bucket are no traffic.

Refits stay off the serving thread's critical path: the counts are all-reduced at the trigger step and planned on a
background thread; every rank applies the identical plan at the same forward index (checked across ranks); one layer
moves per forward, its point-to-point copies on a side stream overlapping the next forward. Runs from the model
runner's on_forward_end, outside graphs, the same forward on every rank.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb.swap_planner import MAX_SWAPS, plan_swaps, source_slots
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Counted tokens between refits; each refit halves the counts, so up to MAX_REFITS the placement follows a drifting mix.
REFIT_TOKENS = 524288
# Refits per server. A refit's moves slow the decode steps they overlap, and the first refits already bring the
# heaviest rank near the mean, so the placement stays as the last refit left it; the gate keeps counting.
MAX_REFITS = 4
# Forwards between a refit's trigger and its application: the background planner's budget.
APPLY_DELAY = 64
# Only prefill steps of at least this many tokens are counted (decode steps do not set the prefill imbalance).
COUNT_MIN_TOKENS = 8192
# A direct weight update writes in place, skipping load_weights (which quiesces and loads into the current slots).
_DIRECT_UPDATE_ERROR = (
    "Inkling-2 --enable-eplb moves experts between slots at runtime, so a direct weight update cannot match the "
    "current placement; update through load_weights (load_format=None or from disk)."
)


def _expert_tensors(experts):
    """Every tensor holding per-slot expert data on the AITER path, as [num_local, bytes] uint8 views of its storage
    (in-place copies keep the AITER state's views and captured graphs valid). Each expert's rows of the shuffled 2-D
    scales are one contiguous slice."""
    n = experts.w13_weight.shape[0]
    tensors = [
        experts.w13_weight,
        experts.w13_scale,
        experts.w2_weight,
        experts.w2_scale,
    ]
    if experts.w13_weight.dtype == torch.uint8:
        # NVFP4 experts keep a per-expert amax; unused after AITER's requantization but kept with its expert.
        tensors += [experts.w13_amax, experts.w2_amax]
    return [t.data.view(torch.uint8).view(n, -1) for t in tensors]


def _slot_map(expert_slots) -> torch.Tensor:
    """route_topk's slot_map for a placement: the logical expert in each slot, then each expert's slot."""
    return torch.stack([expert_slots, torch.argsort(expert_slots)]).to(torch.int32)


class InklingExpertPlacement:
    def __init__(self, moes, group):
        self.moes = moes
        self.group = group
        self.num_local = moes[0].experts.w13_weight.shape[0]
        self.num_experts = moes[0].experts.num_global_experts
        self.device = moes[0].gate.weight.device
        # Without SP every rank routes every row, so one rank's counts are the global counts. Under SP each rank
        # routes its own block and every rank counts (Inkling2Gate.forward's sp_tokens); _start_plan sums the ranks.
        counting = group.rank_in_group == 0
        for moe in moes:
            moe._direct_weight_update_error = _DIRECT_UPDATE_ERROR
            moe.gate.eplb_counts = torch.zeros(
                self.num_experts, dtype=torch.int32, device=self.device
            )
            moe.gate.eplb_counting = counting
            logical = moe.experts.expert_slots
            if logical is None:
                logical = torch.arange(self.num_experts)
            moe.gate.eplb_slot_map = _slot_map(logical).to(self.device)
        self._open_transfers()
        self.started = False
        self.passes = 0
        self.tokens = 0
        self.planning = None  # (thread, result, forward index to apply at)
        self.pending = []  # (moe, src) planned, not yet moved
        self.inflight = None  # (moe, src, fills, done event)
        self.refits = 0
        logger.info(
            f"Inkling2 EPLB on: {len(moes)} MoE layers, {self.num_local} slots x {group.world_size} ranks, refit "
            f"every {REFIT_TOKENS} counted tokens (steps >= {COUNT_MIN_TOKENS}) up to {MAX_REFITS} times, staging "
            f"{self.staging.numel() / 2**20:.0f} MiB"
        )

    def _open_transfers(self) -> None:
        """The device side of the moves: staging, the pinned counts buffer, the side stream and the communicator,
        then the warm-up. Kept apart so tests build the controller through its constructor without devices."""
        # A rank receives at most one expert per slot that changes on it: <= 2 per swap.
        slot_bytes = max(
            sum(t.shape[1] for t in _expert_tensors(m.experts)) for m in self.moes
        )
        self.staging = torch.empty(
            (2 * MAX_SWAPS, slot_bytes), dtype=torch.uint8, device=self.device
        )
        self.pinned = torch.empty(
            (len(self.moes), self.num_experts), dtype=torch.int64, pin_memory=True
        )
        self.side = torch.cuda.Stream(device=self.device)
        self.p2p = self._p2p_group()
        self._warm()

    def _p2p_group(self):
        """A dedicated NCCL communicator for the moves, so they never order against the TP group's collectives."""
        ranks = list(self.group.ranks)
        group = dist.new_group(ranks=ranks, backend="nccl")
        return group

    def _slot_views(self, row, widths):
        out, off = [], 0
        for w in widths:
            out.append(self.staging[row][off : off + w])
            off += w
        return out

    @torch.no_grad()
    def _warm(self) -> None:
        """A dry refit at load: the TP device group's first collective (a lazy NCCL communicator init, seconds at
        TP8), both specializations of the gates' counting router kernel, P2P setup with every peer at slot size,
        and the planner import, so none of it lands on a request. Weights and counts are untouched."""

        start = time.perf_counter()
        counts = torch.zeros(
            (len(self.moes), self.num_experts), dtype=torch.int64, device=self.device
        )
        dist.all_reduce(counts, group=self.group.device_group)
        self._warm_counting()
        source_slots(
            swaps=plan_swaps(
                load=np.ones(self.num_experts, dtype=np.int64), num_local=self.num_local
            ),
            num_experts=self.num_experts,
        )
        me, ranks = self.group.rank_in_group, self.group.ranks
        widths = [x.shape[1] for x in _expert_tensors(self.moes[0].experts)]
        ops, row = [], 1
        for peer in range(len(ranks)):
            if peer == me:
                continue
            ops += [
                dist.P2POp(dist.isend, v, ranks[peer], self.p2p)
                for v in self._slot_views(0, widths)
            ]
            recv = self._slot_views(row % self.staging.shape[0], widths)
            ops += [dist.P2POp(dist.irecv, v, ranks[peer], self.p2p) for v in recv]
            row += 1
        with torch.cuda.stream(self.side):
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        torch.cuda.synchronize()
        logger.info(
            f"Inkling2 EPLB warm-up at load: {(time.perf_counter() - start) * 1e3:.0f} ms"
        )

    def _warm_counting(self) -> None:
        # Triton specializes the router kernel's row count on M % 16, and on whether the forward carries the step's
        # real rows (the gate then reads them on device); counted steps hit every case.
        seen = set()
        real = torch.full((1,), COUNT_MIN_TOKENS, dtype=torch.int32, device=self.device)
        for moe in self.moes:
            gate = moe.gate
            signature = (gate.topk, gate.bias is None, tuple(gate.weight.shape))
            if signature in seen:
                continue
            seen.add(signature)
            saved = gate.eplb_counts, gate.eplb_counting
            gate.eplb_counts, gate.eplb_counting = torch.zeros_like(saved[0]), True
            try:
                for carries_real_rows in (False, True):
                    ctx = ForwardContext(
                        attn_backend=None,
                        moe_num_token_non_padded=(lambda: real)
                        if carries_real_rows
                        else None,
                    )
                    with forward_context(ctx):
                        for rows in (COUNT_MIN_TOKENS, COUNT_MIN_TOKENS + 1):
                            gate(
                                torch.zeros(
                                    rows,
                                    gate.weight.shape[1],
                                    dtype=gate.weight.dtype,
                                    device=self.device,
                                )
                            )
            finally:
                gate.eplb_counts, gate.eplb_counting = saved

    def quiesce(self) -> None:
        """Before weights are rewritten in place: finish the layer in flight and drop the plan and the moves not
        started, so no transfer runs against, or copies stale bytes over, the reloaded experts."""
        if self.inflight is not None:
            self._finish_layer()
        if self.planning is not None:
            self.planning[0].join()
            self.planning = None
        self.pending = []

    def on_forward_end(self, forward_batch) -> None:
        self.passes += 1
        if not self.started:
            # Graph capture and the server warm-up counted dummy rows.
            self.started = True
            for moe in self.moes:
                moe.gate.eplb_counts.zero_()
            return
        if self.inflight is not None:
            self._finish_layer()
        if self.planning is not None and self.passes >= self.planning[2]:
            self._collect_plan()
        if self.pending:
            self._launch_layer(*self.pending.pop(0))
            return
        if self.inflight is not None or self.planning is not None:
            return
        # The gate counts the real rows of every prefill-carrying step with at least COUNT_MIN_TOKENS of them (on
        # device, so a graph's padding rows are no traffic), mixed-chunk ones included: these tokens, row for row.
        if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            return
        # input_ids may be padded (e.g. by MLP sync); the global count holds the step's real tokens.
        tokens = forward_batch.global_num_token_non_padded_cpu
        if tokens < COUNT_MIN_TOKENS:
            return
        self.tokens += tokens
        if self.tokens >= REFIT_TOKENS:
            self.tokens = 0
            if self.refits >= MAX_REFITS:
                return
            self._start_plan()

    @torch.no_grad()
    def _start_plan(self) -> None:
        counts = torch.stack([m.gate.eplb_counts for m in self.moes]).to(torch.int64)
        # Summed over ranks: the rows per slot counted since the first served forward, halved at each plan start,
        # whether rank 0 counted every row or each rank its SP block.
        dist.all_reduce(counts, group=self.group.device_group)
        for moe in self.moes:
            moe.gate.eplb_counts.div_(2, rounding_mode="floor")
        self.pinned.copy_(counts, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        result = {}

        def plan():

            try:
                ready.synchronize()
                loads = self.pinned.numpy().copy()
                srcs = [
                    source_slots(
                        swaps=plan_swaps(load=load, num_local=self.num_local),
                        num_experts=self.num_experts,
                    )
                    for load in loads
                ]
                result.update(loads=loads, srcs=srcs)
            except BaseException as exc:  # surfaced on the serving thread at collect
                result["error"] = exc

        thread = threading.Thread(target=plan, name="inkling2-eplb-plan", daemon=True)
        thread.start()
        self.planning = (thread, result, self.passes + APPLY_DELAY)

    def _collect_plan(self) -> None:
        thread, result, _ = self.planning
        self.planning = None
        thread.join()
        # Every rank must apply the identical plan: the P2P pairs and the gate renumbering depend on it. A rank whose
        # planner failed still joins the check (digest -1, never a real one), so every rank raises instead of hanging.
        digest = -1
        if "error" not in result:
            digest = 0
            for i, src in enumerate(result["srcs"]):
                digest = (digest * 1000003 + hash(tuple(src)) + i) & 0x7FFFFFFFFFFFFFFF
        # MAX over (d, -d) yields the largest and the smallest digest; both equal this rank's only if all agree.
        check = torch.tensor([digest, -digest], dtype=torch.int64, device=self.device)
        dist.all_reduce(check, op=dist.ReduceOp.MAX, group=self.group.device_group)
        if "error" in result:
            raise RuntimeError("Inkling2 EPLB planning failed") from result["error"]
        if int(check[0]) != digest or -int(check[1]) != digest:
            raise RuntimeError(
                "Inkling2 EPLB: ranks planned different placements; refusing to move experts"
            )
        loads, srcs = result["loads"], result["srcs"]
        n = self.num_local
        before = after = moved = 0.0
        for moe, load, src in zip(self.moes, loads, srcs):
            mean = max(load.sum() / self.group.world_size, 1)
            before += load.reshape(-1, n).sum(1).max() / mean
            after += load[src].reshape(-1, n).sum(1).max() / mean
            changed = sum(s != p for p, s in enumerate(src))
            if changed:
                self.pending.append((moe, src))
                moved += changed
        self.refits += 1
        layers = len(self.moes)
        # Counted (row, expert) pairs per layer, top-k per counted row: about top-k x REFIT_TOKENS at the first refit.
        logger.info(
            f"Inkling2 EPLB refit {self.refits}: heaviest rank {before / layers:.3f}x -> {after / layers:.3f}x the "
            f"mean (counted rows), {int(moved)} slots to move in {len(self.pending)} layers, "
            f"{loads.sum() / layers:.0f} counted (row, expert) pairs per layer"
        )

    @torch.no_grad()
    def _launch_layer(self, moe, src) -> None:
        """One layer's transfers on the side stream, after everything queued on the main stream so far."""
        n = self.num_local
        me = self.group.rank_in_group
        ranks = self.group.ranks
        slots = _expert_tensors(moe.experts)
        widths = [x.shape[1] for x in slots]
        ops, fills, used = [], [], 0
        done = torch.cuda.Event()
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            for p, s in enumerate(src):
                if s == p or (p // n != me and s // n != me):
                    continue
                if p // n == me:
                    views = self._slot_views(used, widths)
                    used += 1
                    if s // n == me:
                        for v, x in zip(views, slots):
                            v.copy_(x[s % n])
                    else:
                        ops += [
                            dist.P2POp(dist.irecv, v, ranks[s // n], self.p2p)
                            for v in views
                        ]
                    fills.append((p % n, views))
                else:
                    ops += [
                        dist.P2POp(dist.isend, x[s % n], ranks[p // n], self.p2p)
                        for x in slots
                    ]
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            done.record()
        self.inflight = (moe, src, fills, done)

    @torch.no_grad()
    def _finish_layer(self) -> None:
        """Main stream: wait (device-side) for the layer's transfers, copy staging into the weights, renumber."""
        moe, src, fills, done = self.inflight
        self.inflight = None
        torch.cuda.current_stream().wait_event(done)
        slots = _expert_tensors(moe.experts)
        for k, views in fills:
            for x, v in zip(slots, views):
                x[k].copy_(v)
        _renumber(moe=moe, src=src, num_experts=self.num_experts)


def _renumber(moe, src, num_experts) -> None:
    """Slot p now holds the expert that was in slot src[p]: permute the gate's rows, counts and expert_slots, and
    update the slot map."""
    perm_cpu = torch.tensor(src, dtype=torch.int64)
    gate = moe.gate
    perm = perm_cpu.pin_memory().to(gate.weight.device, non_blocking=True)
    gate.weight.data.copy_(gate.weight.data[perm])
    if gate.bias is not None:
        gate.bias.data.copy_(gate.bias.data[perm])
    gate.eplb_counts.copy_(gate.eplb_counts[perm])
    experts = moe.experts
    logical = (
        experts.expert_slots
        if experts.expert_slots is not None
        else torch.arange(num_experts)
    )
    experts.expert_slots = logical.cpu()[perm_cpu]
    gate.expert_slots = experts.expert_slots
    slot_map = _slot_map(experts.expert_slots).pin_memory()
    gate.eplb_slot_map.copy_(slot_map, non_blocking=True)


def create(moes):
    """The placement controller for --enable-eplb; raises where it cannot run, so the flag never silently does nothing."""
    parallel = get_parallel()
    group = parallel.tp_group
    unmet = [
        (not moes, "the model has MoE layers"),
        (
            any(moe.experts.aiter_moe is None for moe in moes),
            "every MoE layer runs on the AITER path",
        ),
        (
            parallel.moe_tp_size != 1 or parallel.moe_ep_size != parallel.tp_size,
            "pure expert parallelism (ep = tp)",
        ),
        (parallel.moe_ep_size < 2, "at least two expert-parallel ranks"),
        (
            not dist.is_initialized() or dist.get_world_size() != group.world_size,
            "the TP group is the whole world",
        ),
    ]
    missing = [need for failed, need in unmet if failed]
    if missing:
        raise ValueError(f"--enable-eplb on Inkling-2 needs {'; '.join(missing)}")
    return InklingExpertPlacement(moes=moes, group=group)
