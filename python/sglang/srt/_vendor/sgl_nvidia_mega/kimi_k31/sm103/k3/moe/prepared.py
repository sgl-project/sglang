# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project

"""Prepared MoE provider: one model owner serializes its scratch, no tensor pointers
are rebound at execution, and the side stream joins before the tail."""

import logging
import os

import torch

from ..common.policy import batch_table
from .experts import PREFETCH_ROWS
from .experts_runtime import scratch as expert_scratch
from .shared import scratch as shared_scratch


class MoEScratch:
    def __init__(self, tp, device, batches):
        self.tp, self.device, self.batches = tp, torch.device(device), tuple(batches)
        cap, h = max(batches), 6144 // tp
        with torch.accelerator.device_index(self.device.index):
            self.stream = torch.cuda.Stream(device=self.device)
            # ``SharedFront.gated`` batches: their tail Lamport-polls the shared rows
            # instead of joining the side stream, so the shared expert runs at the
            # greatest priority (its CTAs take freed SMs first) and never trails.
            top = torch.cuda.Stream.priority_range()[1]
            self.urgent = torch.cuda.Stream(device=self.device, priority=top)
            self.pending = False  # ``urgent`` work the main stream has not joined
            self.begin, self.shared_done = torch.cuda.Event(), torch.cuda.Event()
            self.gate_done = torch.cuda.Event()  # the split shared expert's front half
            f32, i32, bf16 = torch.float32, torch.int32, torch.bfloat16
            empty = lambda s, t=bf16: torch.empty(s, dtype=t, device=self.device)
            self.latent = empty((cap, 3584), f32 if tp == 8 else bf16)
            self.front: tuple = (empty((cap, 896), f32), empty((cap, 2 * h), f32))
            self.front += (empty((cap, 16), i32), empty((cap, 16)), empty((cap, h)))
            self.front += (empty((cap, 7168)), self.latent)
            self.expanded = empty((cap * 16, 3584))
            self.experts = expert_scratch(tp, self.device)
            # The experts' plan (MXFP8 x), written by the routing kernel at B>8.
            self.plan = self.experts["plan"]
            self.shared = shared_scratch(self.device)  # fused shared-expert counters
        self.views = {}
        for b in batches:
            self.views[b] = (self.latent[:b], self.expanded[: b * 16], self.experts)

    def join(self):
        """The main stream waits for the urgent side stream (once per step)."""
        if self.pending:
            torch.cuda.current_stream(self.device).wait_stream(self.urgent)
            self.pending = False


# Split batches whose routed experts wait for the shared expert's gate/up half, per TP
# for (q = 1, verify steps). TP8 B16: the experts start beside the split gate/up half
# (+1% E2E). TP8 verify 9-40 rows: the routing kernel releases the experts at entry
# (``front.EARLY_ROUTE``); the gate/up kernel has taken its SMs by then.
JOIN = {8: ("9-16:0", "9-40:0"), 16: ("", "")}
# Opt-in order of the split-K shared-expert chain (gate/up, SiTU, down, push): "side"
# (default) beside the front and the routed experts; "oproj": on the main stream right
# after the o-proj, with the front GEMM and routing beside it (vLLM's GB300 TP16 order);
# "after": gate/up + SiTU beside the front as in "side", the down rows and
# push on the main stream after the routed experts (every SM to the experts, then the
# down alone), before the tail. Same kernels and inputs in every order, so the same bits.
SHARED_ORDER = "SGLANG_NVIDIA_MEGAKERNEL_SHARED_ORDER"
logger = logging.getLogger(__name__)
_ORDER_LOGGED = []


# Per TP, rows -> MiB cap of the next weights the routed experts L2-prefetch in-kernel
# (``ExpertsKernel`` ``prefetch``, vLLM's ``EXPERTS_AHEAD``): this layer's MoE-tail
# up-projection shard (read right after the experts), then the first cap MiB of the next
# layer's attention projection (read after the tail and AttnRes). Each CTA's producer
# issues its share once its last weight stage is issued, in the experts' drain where HBM
# is idle; no side stream or extra launch. L2 only: bitwise. The incremental producer
# (TP8 4-8 rows) and the claimed work list (TP8 9-64 rows: once the list is exhausted).
# Static: 16 MiB at the verify widths of the served K5 / K7 blocks at 1-5 requests:
# 6 / 8 rows (K5 / K7 b1; serving A/B -0.151 / -0.156 ms), 12 / 16 rows (K5 / K7 b2,
# claimed; -0.213 ms at K5 b2) and 18 / 24 / 30 rows (K5 b3-b5, 24 = K7 b3; claimed).
# Other widths, TP16 included, run the experts without it.
EXPERTS_AHEAD = {8: "6:16,8:16,12:16,16:16,18:16,24:16,30:16", 16: ""}
_AHEAD_LOGGED = []


def ahead_caps(tp):
    """Rows -> MiB cap of the experts' in-kernel next-weights prefetch."""
    spec = EXPERTS_AHEAD.get(tp, "")
    return {b: cap for b, cap in batch_table(spec).items() if cap > 0}


def weight_ranges(weights, byte_cap=0):
    """(address, bytes) of each weight's span in order, the total capped at
    ``byte_cap`` bytes (0: uncapped)."""
    ranges, remaining = [], byte_cap
    for weight in weights:
        if weight.numel() == 0:
            continue
        if weight.data_ptr() % 16:  # the kernels walk 16-byte aligned chunks
            raise ValueError("L2 prefetch ranges must start 16-byte aligned")
        span = 1 + sum((n - 1) * s for n, s in zip(weight.shape, weight.stride()))
        size = span * weight.element_size()
        if byte_cap:
            size = min(size, remaining) // 16 * 16
            remaining -= size
        if size:
            ranges.append((weight.data_ptr(), size))
        if byte_cap and remaining < 16:
            break
    return ranges


def joins(tp, verify):
    """Per split batch, whether its routed experts wait for the gate/up half (default 1)."""
    return batch_table(JOIN[tp][verify])


class PreparedMoE:
    def __init__(
        self, front, experts, tail, state, *, prefetch=None, layer_idx=None, ahead=None
    ):  # fmt: skip
        """``ahead``: rows -> MiB cap of the experts' in-kernel next-weights prefetch
        (``EXPERTS_AHEAD``; None: the table's); ``bind_ahead`` fills the tables."""
        self.front, self.experts, self.tail, self.state = front, experts, tail, state
        self.prefetch, self.layer_idx = prefetch, layer_idx
        caps = ahead_caps(state.tp) if ahead is None else dict(ahead)
        self.ahead_caps = {b: c for b, c in caps.items() if b in state.batches}
        self.ahead = {}  # rows -> the [PREFETCH_ROWS, 2] int64 device table
        for b in self.ahead_caps:
            table = torch.zeros((PREFETCH_ROWS, 2), dtype=torch.int64)
            self.ahead[b] = table.to(state.device)
        self.small_batch = None  # optional small-batch chain
        # Split batches whose routed experts launch beside the shared expert's
        # gate/up half instead of after it.
        self.join = joins(state.tp, front.verify)
        self.order = os.environ.get(SHARED_ORDER, "side") or "side"
        if self.order not in ("side", "oproj", "after"):
            raise ValueError(f"{SHARED_ORDER}={self.order!r}: unknown order")
        self.sms = torch.cuda.get_device_properties(state.device).multi_processor_count
        for b, sms in front.split.items():  # the split's down CTAs take the SMs left
            # The claimed experts' FC1 K split: the grid SPLITS leaves (``front.cut``).
            experts.cuts[b] = min(experts.grid_for(b), self.sms - front.cut[b])
            experts.grids[b] = min(experts.grid_for(b), self.sms - sms)
        if (
            self.order == "after"
        ):  # the down rows run after the experts: every SM to them
            for b in state.batches:
                if front.chained(b):
                    experts.grids[b] = experts.grid
        if self.order != "side" and not _ORDER_LOGGED:  # once, not per layer
            _ORDER_LOGGED.append(True)
            grids = {b: experts.grid_for(b) for b in state.batches}
            logger.info(
                "NVIDIA megakernel: shared expert order %s (%s), experts grids %s",
                self.order, SHARED_ORDER, grids,
            )  # fmt: skip
        for b in state.batches:
            _, expanded, buffers = state.views[b]
            publish, planned = tail.publish.get(b, ()), front.planned(b)
            twoshot = b in tail.twoshots
            experts.prepare(
                b, buffers, expanded, publish, planned, twoshot, True, front.verify,
                released=b in front.released, ahead=b in self.ahead,
            )  # fmt: skip
        live = sorted(b for b in self.ahead if experts.ahead.get(b))
        if live and not _AHEAD_LOGGED:  # once, not per layer
            _AHEAD_LOGGED.append(True)
            logger.info(
                "NVIDIA megakernel: routed experts L2-prefetch the next weights in-kernel "
                "(ahead) at rows %s, MiB caps %s",
                live, {b: self.ahead_caps[b] for b in live},
            )  # fmt: skip

    def bind_ahead(self, first, following):
        """Fill each ahead batch's table: ``first`` whole (this layer's tail up shard),
        then ``following`` (the next layer's attention weights in consumption order)
        capped at the batch's MiB; truncated to PREFETCH_ROWS rows."""
        for b, cap in self.ahead_caps.items():
            ranges = weight_ranges(first) + weight_ranges(following, cap * 1024**2)
            ranges = ranges[:PREFETCH_ROWS]
            table = torch.zeros((PREFETCH_ROWS, 2), dtype=torch.int64)
            if ranges:
                table[: len(ranges)] = torch.tensor(ranges, dtype=torch.int64)
            self.ahead[b].copy_(table)

    def run_experts(self, latent, ids, weights):
        return self.experts.run(latent, ids, weights, self.ahead.get(latent.shape[0]))

    def run(self, x, out, *, consume=None):
        state, b = self.state, x.shape[0]
        if self.small_batch is not None and b in self.small_batch.batches:
            return self.small_batch.run(out, consume)
        main = torch.cuda.current_stream(state.device)
        if self.order == "oproj" and self.front.chained(b):  # merged batches are fused
            return self.run_oproj(x, out, consume)
        if self.order == "after" and self.front.chained(b):
            return self.run_after(x, out, consume)
        # The shared expert runs on the side stream beside the routed experts, or, when
        # the persistent expert grid spans every SM, beside the front only. Split: its
        # gate/up half beside the front, its down rows beside the experts.
        before = self.experts.grid_for(b) >= self.sms
        if self.front.merged_batch(b):
            # One kernel publishes the routing logits and leaves h; the down rows then
            # run beside the experts.
            ids, weights, latent = self.front.route(x)
            state.begin.record(main)
            with torch.cuda.stream(state.stream):
                state.stream.wait_event(state.begin)
                shared, beside = self.front.shared_expert(x, self.tail)
                beside()
                state.shared_done.record(state.stream)
            self.experts.group(ids)
            return self.finish(b, out, latent, ids, weights, shared, consume)
        state.begin.record(main)
        side = state.urgent if self.front.gated(b) else state.stream
        with torch.cuda.stream(side):
            side.wait_event(state.begin)
            shared, beside = self.front.shared_expert(x, self.tail)
            if beside is not None:
                state.gate_done.record(side)
                beside()
            state.shared_done.record(side)
        ids, weights, latent = self.front.route(x)
        self.experts.group(ids)  # pregrouped unit table, beside the shared expert
        if before or (beside is not None and self.join.get(b, 1)):
            main.wait_event(state.shared_done if before else state.gate_done)
        return self.finish(b, out, latent, ids, weights, shared, consume, before)

    def run_oproj(self, x, out, consume):
        """The shared expert's split-K chain on the main stream after the o-proj; the front
        GEMM, routing and the experts' unit table beside it, joined before the experts."""
        state, b = self.state, x.shape[0]
        main = torch.cuda.current_stream(state.device)
        state.begin.record(main)
        with torch.cuda.stream(state.stream):
            state.stream.wait_event(state.begin)
            ids, weights, latent = self.front.route(x)
            self.experts.group(ids)
            # gate_done is otherwise only the fused split batches' (never chained ones).
            state.gate_done.record(state.stream)
        shared, _ = self.front.shared_expert(x, self.tail)
        main.wait_event(state.gate_done)
        return self.finish(b, out, latent, ids, weights, shared, consume, True)

    def run_after(self, x, out, consume):
        """The shared expert's gate/up + SiTU on the side stream beside the front; the
        routed experts alone, then its down rows and push on the main stream once SiTU
        is done, then the tail."""
        state, b = self.state, x.shape[0]
        main = torch.cuda.current_stream(state.device)
        shared, gate, down = self.front.shared_halves(x, self.tail)
        state.begin.record(main)
        with torch.cuda.stream(state.stream):
            state.stream.wait_event(state.begin)
            gate()
            state.gate_done.record(state.stream)
        ids, weights, latent = self.front.route(x)
        self.experts.group(ids)
        expanded = self.run_experts(latent, ids, weights)
        if self.prefetch is not None:
            self.prefetch.fork("next_attention", self.layer_idx, b)
        main.wait_event(state.gate_done)
        down()
        return self.tail.run(expanded, weights, shared, out, consume=consume)

    def finish(self, b, out, latent, ids, weights, shared, consume, before=False):
        """The routed experts, the next layer's prefetch fork, then the tail once the
        shared expert's side stream is done. Gated batches skip that join: their tail
        Lamport-polls the shared rows the side stream's push kernel peer-stores after
        the chain's GEMMs have read x and h, so it keeps its single programmatic
        dependency on the experts; the step joins the urgent stream at its end
        (``join_moe``)."""
        main = torch.cuda.current_stream(self.state.device)
        expanded = self.run_experts(latent, ids, weights)
        if self.prefetch is not None:
            self.prefetch.fork("next_attention", self.layer_idx, b)
        if self.front.gated(b):
            self.state.pending = True
        elif not before:
            main.wait_event(self.state.shared_done)
        return self.tail.run(expanded, weights, shared, out, consume=consume)


def join_moe(resources):
    """Join the prepared MoE's urgent side stream, which gated batches leave unjoined
    until the step's end (``MoEScratch.join``); every layer shares one scratch."""
    seen = set()
    for feed in resources.feed_forward.values():
        state = getattr(feed, "state", None)
        if isinstance(state, MoEScratch) and id(state) not in seen:
            seen.add(id(state))
            state.join()
