"""Model-owned asynchronous transfer manager for Ascend eager expert paging."""

import logging
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from weakref import finalize

import torch

logger = logging.getLogger(__name__)


def next_gate_candidates(
    hidden, weight, top_k, *, max_candidates=None, margin=0.0, multi_row=False
):
    rows = hidden if multi_row else hidden[:1]
    logits = torch.nn.functional.linear(rows, weight)
    num_experts = logits.size(-1)
    if logits.size(0) > 1:
        # Multi-request batch: score each expert by its strongest activation across active requests.
        scores = logits.max(dim=0).values
        k_out = (
            min(num_experts, top_k * logits.size(0))
            if max_candidates is None
            else min(num_experts, max_candidates)
        )
        if margin > 0.0 and k_out < num_experts:
            vals, idx = scores.topk(k_out + 1)
            cutoff = vals[k_out] + margin
            selected = idx[:k_out]
            return torch.where(
                vals[:k_out] >= cutoff, selected, selected.new_full((), -1)
            )
        return scores.topk(k_out).indices
    k_out = top_k if max_candidates is None else min(top_k, max_candidates)
    if margin > 0.0 and top_k < num_experts:
        vals, idx = logits.topk(top_k + 1)
        cutoff = vals[0, top_k] + margin
        selected = idx[0, :k_out]
        return torch.where(
            vals[0, :k_out] >= cutoff, selected, selected.new_full((), -1)
        )
    return logits.topk(k_out).indices[0]


class RouteHistory:
    """Pluggable transition-table predictor from observed router choices."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.routes = OrderedDict()
        self.source = None

    def candidate(self, source, resident):
        self.source = source
        for previous in source:
            for expert in self.routes.get(previous, ()):
                if expert not in resident:
                    return expert
        return None

    def observe(self, experts):
        context, self.source = self.source, None
        if context is None:
            return
        for expert in context:
            self.routes[expert] = experts
            self.routes.move_to_end(expert)
            if len(self.routes) > self.capacity:
                self.routes.popitem(last=False)


class Transfers:
    def __init__(self, device, layers, predict=None, rotate_slots=True):
        self.device = device
        self.layers = layers
        self.predict = predict
        self.rotate_slots = rotate_slots
        with torch.npu.device(device):
            self.demand = torch.npu.Stream()
            # Keep demand and inline prefetch ordered on one async transfer stream;
            # background worker prediction uses a dedicated side stream.
            self.side = torch.npu.Stream() if predict is not None else self.demand
        self.pool = ThreadPoolExecutor(max_workers=1) if predict is not None else None
        self._lock_required = self.pool is not None
        if self.pool:
            finalize(self, self.pool.shutdown, wait=True)
        self.pending = None
        self.prefetch_max = None
        self.last_demand_event = None
        self.stats = Counter()
        self.stats_lock = Lock()
        self.timings = deque()
        self.wait_sample = 16
        self.wait_events = 0
        self.wait_samples = 0

    def add(self, **counts):
        if self._lock_required:
            with self.stats_lock:
                self.stats.update(counts)
        else:
            self.stats.update(counts)

    def _reap_pending(self, *, wait=False):
        pending = self.pending
        if pending is None:
            return True
        if not wait and not pending.done():
            return False
        self.pending = None
        try:
            pending.result()
        except Exception:
            logger.warning(
                "Background expert prefetch failed; falling back to on-demand loads",
                exc_info=True,
            )
        return True

    def predict_next(self, hidden, weight, target, after_event=None):
        # One speculative job per device, no backlog.
        if not self._reap_pending(wait=False):
            return
        epoch = target.epoch
        hidden = hidden[:1].clone()
        input_ready = torch.npu.Event()
        input_ready.record(torch.npu.current_stream(self.device))
        self.pending = self.pool.submit(
            self._predict, hidden, weight, target, epoch, input_ready, after_event
        )

    @torch.inference_mode()
    def _predict(self, hidden, weight, target, epoch, ready, after_event=None):
        with torch.npu.device(self.device), torch.npu.stream(self.side):
            self.side.wait_event(ready)
            hidden.record_stream(self.side)
            margin = getattr(target, "prefetch_margin", 0.0)
            if margin > 0.0:
                candidates = self.predict(
                    hidden, weight, target.top_k, margin=margin
                ).tolist()
            else:
                candidates = self.predict(hidden, weight, target.top_k).tolist()
            with target.lock:
                if (
                    target.epoch != epoch
                    or target.staged is not None
                    or getattr(target, "staged_pages", None)
                ):
                    return
                cold = self._cold_candidates(candidates, target)
                if cold:
                    if self.rotate_slots:
                        self._stage_rotated(((target, cold),), after_event=after_event)
                    else:
                        if after_event is not None:
                            self.side.wait_event(after_event)
                        self._stage(target, cold)

    def predict_from_routes(self, routes, target):
        expert = target.history.candidate(routes[:2], target.policy.resident)
        if expert is not None:
            with torch.npu.stream(self.side):
                self._stage(target, (expert,))

    def predict_from_candidates(self, candidates, target):
        cold = self._cold_candidates(candidates, target)
        if cold:
            with torch.npu.stream(self.side):
                self._stage(target, cold)

    def _cold_candidates(self, candidates, target):
        if self.rotate_slots:
            count = target.staging_count
            if self.prefetch_max is not None:
                count = min(count, self.prefetch_max)
        else:
            count = 1
        resident = target.policy.resident
        cold = []
        for expert in candidates:
            if expert >= 0 and expert not in resident:
                cold.append(expert)
                if len(cold) >= count:
                    break
        return tuple(cold)

    def _stage(self, target, candidates):
        if not candidates:
            return
        if self.rotate_slots:
            self._stage_rotated(((target, candidates),))
            return
        if target.stage_release is not None:
            self.side.wait_event(target.stage_release)
        target.copy_host(candidates[0], target.slots)
        finished = torch.npu.Event()
        finished.record(self.side)
        target.staged = (candidates[0], finished)
        self.add(prefetches=1, h2d_bytes=target.page_bytes)

    def _stage_rotated(self, batch, after_event=None):
        pending, src, dst = [], [], []
        side = self.side
        if after_event is not None:
            side.wait_event(after_event)
        for target, candidates in batch:
            if not candidates or target.staged_pages:
                continue
            table_views = getattr(target, "table_views", None)
            host_views = getattr(target, "host_views", None)
            for expert, slot in zip(candidates, target.stage_slots):
                previous = target.last_use[slot]
                if previous is not None:
                    side.wait_event(previous)
                if table_views is not None and host_views is not None:
                    for tv, hv in zip(table_views, host_views):
                        src.append(hv[expert])
                        dst.append(tv[slot])
                else:
                    src.extend(host[expert] for host in target.host)
                    dst.extend(table[slot] for table in target.tables)
            pending.append((target, candidates))
        if not pending:
            return
        torch._foreach_copy_(dst, src, non_blocking=True)
        finished = torch.npu.Event()
        finished.record(side)
        for target, candidates in pending:
            target.staged_pages.update(
                (expert, (i, finished)) for i, expert in enumerate(candidates)
            )
        self.add(
            prefetches=sum(len(experts) for _, experts in pending),
            h2d_bytes=sum(
                len(experts) * target.page_bytes for target, experts in pending
            ),
        )
        return finished

    def promote(self, layer, wave):
        """Swap physical slot roles. Logical LRU placement stays deterministic."""
        promoted = {}
        for expert, logical in wave.loads:
            page = layer.staged_pages.pop(expert, None)
            if page is not None:
                stage_index, ready = page
                layer.slot_map[logical], layer.stage_slots[stage_index] = (
                    layer.stage_slots[stage_index],
                    layer.slot_map[logical],
                )
                promoted[logical] = ready
        if promoted:
            self.add(useful_prefetches=len(promoted))
        return promoted

    def demand_wave(self, layer, wave, current, staged=None):
        self.last_demand_event = None
        self.add(
            demand_pages=len(wave.experts),
            demand_hits=len(wave.experts) - len(wave.loads),
        )
        if not wave.loads:
            return
        staged = staged or {}
        remaining = [(expert, slot) for expert, slot in wave.loads if slot not in staged]
        staged_ready = ()
        if not (remaining and self.side is self.demand):
            staged_ready = tuple(dict.fromkeys(staged.values()))
        if not remaining:
            if staged_ready:
                self._wait_for_pages(current, *staged_ready)
            return
        with torch.npu.stream(self.demand):
            host_loads = []
            for expert, slot in remaining:
                slot = layer.slot_map[slot] if self.rotate_slots else slot
                previous = layer.last_use[slot]
                if previous is not None:
                    self.demand.wait_event(previous)
                if layer.staged is not None and layer.staged[0] == expert:
                    self.demand.wait_event(layer.staged[1])
                    for table in layer.tables:
                        table[slot].copy_(table[layer.slots], non_blocking=True)
                    layer.stage_release = torch.npu.Event()
                    layer.stage_release.record(self.demand)
                    layer.staged = None
                    self.add(useful_prefetches=1, d2d_bytes=layer.page_bytes)
                else:
                    host_loads.append((expert, slot))
            if host_loads:
                layer.copy_host_pages(host_loads)
                self.add(h2d_bytes=len(host_loads) * layer.page_bytes)
            loaded = torch.npu.Event()
            loaded.record(self.demand)
            self.last_demand_event = loaded
        self._wait_for_pages(current, *staged_ready, loaded)

    def _wait_for_pages(self, current, *events):
        """Record only the uncovered transfer tail on the compute stream."""
        self.wait_events += 1
        if (self.wait_events - 1) % self.wait_sample:
            for event in events:
                current.wait_event(event)
            return
        self.wait_samples += 1
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record(current)
        for event in events:
            current.wait_event(event)
        end.record(current)
        self.timings.append((start, end))
        if len(self.timings) >= 32:
            self._drain()

    def _drain(self):
        while self.timings and self.timings[0][1].query():
            start, end = self.timings.popleft()
            self.add(exposed_wait_ms=start.elapsed_time(end) * self.wait_sample)

    def snapshot(self):
        """Diagnostic snapshot outside the decode loop; drains pending samples."""
        self._reap_pending(wait=True)
        if self.timings:
            self.timings[-1][1].synchronize()
        self._drain()
        with self.stats_lock:
            stats = {
                k: self.stats[k]
                for k in (
                    "demand_pages",
                    "demand_hits",
                    "prefetches",
                    "useful_prefetches",
                    "useless_prefetches",
                    "h2d_bytes",
                    "d2d_bytes",
                    "exposed_wait_ms",
                )
            }
        stats["demand_hit_rate"] = stats["demand_hits"] / max(1, stats["demand_pages"])
        stats["prefetch_accuracy"] = stats["useful_prefetches"] / max(
            1, stats["prefetches"]
        )
        stats["wait_events"] = self.wait_events
        stats["wait_samples"] = self.wait_samples
        stats["wait_sample_period"] = self.wait_sample
        stats["expert_hbm_bytes"] = sum(
            (m.slots + m.staging_count) * m.page_bytes for m in self.layers
        )
        stats["peak_allocated_bytes"] = torch.npu.max_memory_allocated(self.device)
        stats["peak_reserved_bytes"] = torch.npu.max_memory_reserved(self.device)
        return stats
