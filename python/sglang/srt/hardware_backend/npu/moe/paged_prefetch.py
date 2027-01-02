"""Thin Ascend eager prefetch/transfer backend for the shared Paged Experts executor.

The shared ``PagedExpertsMoEMethod`` / ``EagerExecutor`` / ``AscendRunnerContract``
owns host storage, resident slots, LRU residency, wave planning, and MoE runner
execution. This module contributes only the Ascend-specific prefetch extension:

1. asynchronous H2D/D2D transfer stream management with pre-built tensor views,
2. staging-slot allocation and promotion outside the demand LRU table,
3. pluggable next-layer expert prediction (default ``inline`` with zero extra syncs),
4. prefetch completion, failure fallback, budget validation, and metrics reporting.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple
from weakref import finalize

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.paged_experts.prefetch import (
    EagerPrefetchBackend,
    register_prefetch_installer,
)

logger = logging.getLogger(__name__)


def fixed_layer_budget(
    device, total_bytes: int, num_layers: int, *, heat=None, load=None
) -> Optional[int]:
    """Policy hook: per-layer expert HBM budget (resident + staging) on ``device``.

    A multi-device coordinator can replace this hook to allocate cache budgets
    dynamically from expert heat and device load samples.
    """
    if total_bytes < 0 or num_layers < 1:
        raise ValueError("Invalid paged expert budget or layer count")
    return total_bytes // num_layers if total_bytes else None


def next_gate_candidates(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    *,
    max_candidates: Optional[int] = None,
    margin: float = 0.0,
    multi_row: bool = False,
) -> torch.Tensor:
    """Predict next-layer routed experts from the current layer's hidden states."""
    rows = hidden if multi_row else hidden[:1]
    logits = torch.nn.functional.linear(rows, weight)
    num_experts = logits.size(-1)
    if logits.size(0) > 1:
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

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.routes: OrderedDict = OrderedDict()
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


class _LayerPrefetchState:
    """Per-layer views, staging slots, and event fences attached to an EagerExecutor."""

    def __init__(
        self,
        layer,
        method,
        staging_count: int,
        top_k: int,
        *,
        rotate_slots: bool = False,
    ):
        self.layer = layer
        self.method = method
        self.store = method.store
        self.policy = method.policy
        self.num_experts = method.num_experts
        self.num_resident = method.num_resident
        self.staging_count = staging_count if rotate_slots else 0
        self.rotate_slots = rotate_slots
        self.top_k = top_k
        self.lock = threading.RLock()
        self.epoch = 0

        self.param_names: Tuple[str, ...] = tuple(self.store.host.keys())
        self.host_tables: Tuple[torch.Tensor, ...] = tuple(
            self.store.host[name] for name in self.param_names
        )
        self.page_bytes: int = sum(
            h[0].numel() * h.element_size() for h in self.host_tables
        )
        total_slots = self.num_resident + self.staging_count
        if rotate_slots:
            for name in self.param_names:
                param = getattr(layer, name)
                old = param.data
                expanded = torch.empty(
                    (total_slots, *old.shape[1:]), dtype=old.dtype, device=old.device
                )
                expanded[: self.num_resident].copy_(old)
                param.data = expanded
            base_method = getattr(method, "base_method", None)
            contract = getattr(method, "contract", None)
            runner_cfg = getattr(method, "moe_runner_config", None)
            if (
                base_method is not None
                and contract is not None
                and runner_cfg is not None
            ):
                base_method.create_moe_runner(
                    layer, contract.runner_config(runner_cfg, total_slots)
                )

        self.device_tables: Tuple[torch.Tensor, ...] = tuple(
            getattr(layer, name).data for name in self.param_names
        )
        self.device_views: Tuple[Tuple[torch.Tensor, ...], ...] = tuple(
            tuple(t[s] for s in range(total_slots)) for t in self.device_tables
        )
        self.host_views: Tuple[Tuple[torch.Tensor, ...], ...] = tuple(
            tuple(h[e] for e in range(self.num_experts)) for h in self.host_tables
        )
        self.slot_map: List[int] = list(range(self.num_resident))
        self.stage_slots: List[int] = list(
            range(self.num_resident, total_slots)
        )
        self.last_use: List[Any] = [None] * total_slots
        self.staged_pages: Dict[int, Tuple[int, Any]] = {}
        self._wave_plan: deque = deque()
        self._active_phys_slots: Optional[List[int]] = None
        self.next_gate: Optional[Tuple[torch.Tensor, "_LayerPrefetchState"]] = None
        self.history = RouteHistory(self.num_experts)


class AscendEagerPrefetchBackend(EagerPrefetchBackend):
    """Ascend NPU eager prefetch backend plugged into the shared EagerExecutor."""

    def __init__(
        self,
        device: torch.device,
        states: Sequence[_LayerPrefetchState],
        *,
        prefetch: bool = False,
        predictor: str = "inline",
        prefetch_max: int = 2,
        prefetch_margin: float = 0.0,
        wait_sample: int = 16,
    ):
        self.device = device
        self.states = list(states)
        self._by_layer: Dict[int, _LayerPrefetchState] = {
            id(s.layer): s for s in self.states
        }
        self.prefetch = prefetch
        self.predictor = predictor if prefetch else None
        self.prefetch_max = prefetch_max
        self.prefetch_margin = prefetch_margin
        self.wait_sample = wait_sample
        self.wait_events = 0
        self.wait_samples = 0

        use_worker = prefetch and predictor == "gate"
        with torch.npu.device(device):
            self.demand = torch.npu.Stream()
            self.side = torch.npu.Stream() if use_worker else self.demand
        self.pool = ThreadPoolExecutor(max_workers=1) if use_worker else None
        self._lock_required = self.pool is not None
        if self.pool is not None:
            finalize(self, self.pool.shutdown, wait=True)
        self.pending = None
        self.last_demand_event = None
        self.stats = Counter()
        self.stats_lock = threading.Lock()
        self.timings: deque = deque()

    def add(self, **counts) -> None:
        if self._lock_required:
            with self.stats_lock:
                self.stats.update(counts)
        else:
            self.stats.update(counts)

    def _reap_pending(self, *, wait: bool = False) -> bool:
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

    def prepare_step(
        self,
        layer,
        hidden_states: torch.Tensor,
        counts: torch.Tensor,
        num_experts: int,
    ) -> Tuple[List[int], Any]:
        self._assert_not_capturing(counts.device)
        state = self._by_layer[id(layer)]
        candidates = None
        if (
            self.predictor == "inline"
            and state.next_gate is not None
            and 0 < hidden_states.size(0) <= 8
        ):
            weight, target = state.next_gate
            cand = next_gate_candidates(
                hidden_states,
                weight,
                target.top_k,
                margin=self.prefetch_margin,
                multi_row=True,
            )
            if cand.dtype != counts.dtype:
                cand = cand.to(counts.dtype)
            merged = torch.cat((counts, cand)).tolist()
            routed = merged[: num_experts + 1]
            candidates = merged[num_experts + 1 :]
        else:
            routed = counts.tolist()

        if self._lock_required:
            with state.lock:
                state.epoch += 1
        else:
            state.epoch += 1

        if self.predictor == "history":
            active = tuple(e for e in range(num_experts) if routed[e])
            state.history.observe(active)
            candidates = active
        return routed, candidates

    def promote_waves(self, layer, waves) -> Optional[List[List[int]]]:
        state = self._by_layer[id(layer)]
        if not state.rotate_slots:
            return None
        if self._lock_required:
            with state.lock:
                return self._promote_waves_locked(state, waves)
        return self._promote_waves_locked(state, waves)

    def _promote_waves_locked(
        self, state: _LayerPrefetchState, waves
    ) -> List[List[int]]:
        state._wave_plan.clear()
        phys_waves: List[List[int]] = []
        useful = 0
        for wave in waves:
            promoted_events = []
            remaining: List[Tuple[int, int]] = []
            for expert, logical in wave.loads:
                page = state.staged_pages.pop(expert, None)
                if page is not None:
                    stage_idx, ready = page
                    state.slot_map[logical], state.stage_slots[stage_idx] = (
                        state.stage_slots[stage_idx],
                        state.slot_map[logical],
                    )
                    promoted_events.append(ready)
                    useful += 1
                else:
                    remaining.append((expert, state.slot_map[logical]))
            phys_slots = [state.slot_map[s] for s in wave.slots]
            phys_waves.append(phys_slots)
            state._wave_plan.append((promoted_events, remaining, phys_slots))
        if useful:
            self.add(useful_prefetches=useful)
        return phys_waves

    def page_in_wave(self, layer, wave, store) -> None:
        self._assert_not_capturing(self.device)
        state = self._by_layer[id(layer)]
        self.last_demand_event = None
        self.add(
            demand_pages=len(wave.experts),
            demand_hits=len(wave.experts) - len(wave.loads),
        )
        current = torch.npu.current_stream(self.device)
        if self._lock_required:
            with state.lock:
                self._page_in_wave_locked(state, wave, current)
        else:
            self._page_in_wave_locked(state, wave, current)

    def _page_in_wave_locked(self, state: _LayerPrefetchState, wave, current) -> None:
        if state.rotate_slots and state._wave_plan:
            promoted_events, remaining, phys_slots = state._wave_plan.popleft()
            state._active_phys_slots = phys_slots
        else:
            promoted_events = []
            remaining = [
                (expert, state.slot_map[logical] if state.rotate_slots else logical)
                for expert, logical in wave.loads
            ]
            state._active_phys_slots = (
                [state.slot_map[s] for s in wave.slots]
                if state.rotate_slots
                else list(wave.slots)
            )

        staged_ready = ()
        if promoted_events and not (remaining and self.side is self.demand):
            staged_ready = tuple(dict.fromkeys(promoted_events))

        if not remaining:
            if staged_ready:
                self._wait_for_pages(current, *staged_ready)
            return

        h2d_dst: List[torch.Tensor] = []
        h2d_src: List[torch.Tensor] = []
        seen_prev = set()
        for expert, phys_slot in remaining:
            previous = state.last_use[phys_slot]
            if previous is not None and id(previous) not in seen_prev:
                seen_prev.add(id(previous))
                self.demand.wait_event(previous)
            for dv, hv in zip(state.device_views, state.host_views):
                h2d_dst.append(dv[phys_slot])
                h2d_src.append(hv[expert])

        with torch.npu.stream(self.demand):
            torch._foreach_copy_(h2d_dst, h2d_src, non_blocking=True)
            loaded = torch.npu.Event()
            loaded.record(self.demand)
            self.last_demand_event = loaded

        self.add(h2d_bytes=len(remaining) * state.page_bytes)
        self._wait_for_pages(current, *staged_ready, loaded)

    def launch_next(
        self, layer, hidden_states: torch.Tensor, candidates: Any
    ) -> None:
        if not self.prefetch or not (0 < hidden_states.size(0) <= 8):
            return
        state = self._by_layer[id(layer)]
        if state.next_gate is None:
            return
        weight, target = state.next_gate
        if self.predictor == "inline":
            if candidates:
                cold = self._cold_candidates(candidates, target)
                if cold:
                    with torch.npu.stream(self.side):
                        self._stage(target, cold)
        elif self.predictor == "history":
            if candidates:
                expert = target.history.candidate(
                    candidates[:2], target.policy.resident
                )
                if expert is not None:
                    with torch.npu.stream(self.side):
                        self._stage(target, (expert,))
        elif self.predictor == "gate":
            self._submit_gate_worker(
                hidden_states, weight, target, after_event=self.last_demand_event
            )

    def _submit_gate_worker(self, hidden, weight, target, after_event=None) -> None:
        if not self._reap_pending(wait=False):
            return
        epoch = target.epoch
        hidden_copy = hidden[:1].clone()
        input_ready = torch.npu.Event()
        input_ready.record(torch.npu.current_stream(self.device))
        self.pending = self.pool.submit(
            self._predict_worker,
            hidden_copy,
            weight,
            target,
            epoch,
            input_ready,
            after_event,
        )

    @torch.inference_mode()
    def _predict_worker(
        self, hidden, weight, target: _LayerPrefetchState, epoch, ready, after_event
    ) -> None:
        with torch.npu.device(self.device), torch.npu.stream(self.side):
            self.side.wait_event(ready)
            hidden.record_stream(self.side)
            candidates = next_gate_candidates(
                hidden, weight, target.top_k, margin=self.prefetch_margin
            ).tolist()
            with target.lock:
                if target.epoch != epoch or target.staged_pages:
                    return
                cold = self._cold_candidates(candidates, target)
                if cold:
                    if after_event is not None:
                        self.side.wait_event(after_event)
                    self._stage(target, cold)

    def _cold_candidates(
        self, candidates: Sequence[int], target: _LayerPrefetchState
    ) -> Tuple[int, ...]:
        limit = min(target.staging_count, self.prefetch_max)
        resident = target.policy.resident
        cold: List[int] = []
        seen = set()
        for expert in candidates:
            if expert >= 0 and expert not in resident and expert not in seen:
                seen.add(expert)
                cold.append(expert)
                if len(cold) >= limit:
                    break
        return tuple(cold)

    def _stage(
        self, target: _LayerPrefetchState, candidates: Sequence[int]
    ) -> None:
        if not candidates or target.staged_pages or not target.stage_slots:
            return
        src: List[torch.Tensor] = []
        dst: List[torch.Tensor] = []
        seen_prev = set()
        for idx, (expert, phys_slot) in enumerate(zip(candidates, target.stage_slots)):
            previous = target.last_use[phys_slot]
            if previous is not None and id(previous) not in seen_prev:
                seen_prev.add(id(previous))
                self.side.wait_event(previous)
            for dv, hv in zip(target.device_views, target.host_views):
                dst.append(dv[phys_slot])
                src.append(hv[expert])
        torch._foreach_copy_(dst, src, non_blocking=True)
        finished = torch.npu.Event()
        finished.record(self.side)
        for idx, expert in enumerate(candidates[: len(target.stage_slots)]):
            target.staged_pages[expert] = (idx, finished)
        self.add(
            prefetches=min(len(candidates), len(target.stage_slots)),
            h2d_bytes=min(len(candidates), len(target.stage_slots)) * target.page_bytes,
        )

    def after_wave_compute(self, layer, wave) -> None:
        state = self._by_layer[id(layer)]
        current = torch.npu.current_stream(self.device)
        used = torch.npu.Event()
        used.record(current)
        phys_slots = state._active_phys_slots
        state._active_phys_slots = None
        if phys_slots is None:
            phys_slots = (
                [state.slot_map[s] for s in wave.slots]
                if state.rotate_slots
                else wave.slots
            )
        for slot in phys_slots:
            state.last_use[slot] = used

    def finish_step(self, layer) -> None:
        state = self._by_layer[id(layer)]
        if self._lock_required:
            with state.lock:
                unused = len(state.staged_pages)
                state.staged_pages.clear()
        else:
            unused = len(state.staged_pages)
            state.staged_pages.clear()
        if unused:
            self.add(useless_prefetches=unused)

    def _wait_for_pages(self, current, *events) -> None:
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

    def _drain(self) -> None:
        while self.timings and self.timings[0][1].query():
            start, end = self.timings.popleft()
            self.add(exposed_wait_ms=start.elapsed_time(end) * self.wait_sample)

    def snapshot(self) -> Dict[str, Any]:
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
            (s.num_resident + s.staging_count) * s.page_bytes for s in self.states
        )
        stats["peak_allocated_bytes"] = torch.npu.max_memory_allocated(self.device)
        stats["peak_reserved_bytes"] = torch.npu.max_memory_reserved(self.device)
        return stats


def install_ascend_prefetch(
    model: torch.nn.Module,
    budget_policy=fixed_layer_budget,
) -> Optional[AscendEagerPrefetchBackend]:
    """Attach the thin Ascend eager prefetch backend to the shared PagedExperts executors."""
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    blocks = []
    for mod in model.modules():
        experts = getattr(mod, "experts", None)
        method = getattr(experts, "quant_method", None)
        if (
            isinstance(method, PagedExpertsMoEMethod)
            and getattr(method, "executor", None) is not None
        ):
            blocks.append((mod, experts, method))
    if not blocks:
        return None

    staging_count = envs.SGLANG_NPU_PAGED_EXPERTS_STAGING_SLOTS.get()
    if not 1 <= staging_count <= 8:
        raise ValueError("Paged expert staging must reserve one to eight slots")
    prefetch = envs.SGLANG_NPU_PAGED_EXPERTS_PREFETCH.get()
    predictor = envs.SGLANG_NPU_PAGED_EXPERTS_PREDICTOR.get()
    if predictor not in ("inline", "gate", "history"):
        raise ValueError(f"Unknown paged expert predictor {predictor!r}")
    prefetch_max = envs.SGLANG_NPU_PAGED_EXPERTS_PREFETCH_MAX.get()
    if prefetch_max < 1:
        raise ValueError("Paged-expert prefetch limit must be positive")
    prefetch_margin = envs.SGLANG_NPU_PAGED_EXPERTS_PREFETCH_MARGIN.get()
    if prefetch_margin < 0.0:
        raise ValueError("Paged-expert prefetch margin must be non-negative")
    wait_sample = envs.SGLANG_NPU_PAGED_EXPERTS_WAIT_SAMPLE.get()
    if wait_sample < 1:
        raise ValueError("Paged-expert wait sampling period must be positive")

    states: List[_LayerPrefetchState] = []
    for block, experts, method in blocks:
        tk = getattr(getattr(block, "topk", None), "topk_config", None)
        top_k = int(getattr(tk, "top_k", 0) or getattr(experts, "top_k", 1))
        states.append(
            _LayerPrefetchState(
                experts, method, staging_count, top_k, rotate_slots=True
            )
        )

    device = states[0].device_tables[0].device
    cap = envs.SGLANG_NPU_PAGED_EXPERTS_MB.get() * 2**20
    per_layer_cap = budget_policy(device, cap, len(states))
    if per_layer_cap is not None:
        total_hbm = sum(
            (s.num_resident + s.staging_count) * s.page_bytes for s in states
        )
        if total_hbm > per_layer_cap * len(states):
            raise ValueError(
                f"Total expert slots ({total_hbm} B) exceed the per-device HBM budget "
                f"({per_layer_cap * len(states)} B)"
            )

    if prefetch:
        for (before_blk, before_exp, _), (after_blk, after_exp, _), before_st, after_st in zip(
            blocks, blocks[1:], states, states[1:]
        ):
            gate = getattr(after_blk, "gate", None)
            tk = getattr(getattr(after_blk, "topk", None), "topk_config", None)
            if (
                getattr(after_exp, "layer_id", None)
                == getattr(before_exp, "layer_id", None) + 1
                and tk is not None
                and tk.scoring_func == "softmax"
                and not tk.use_grouped_topk
                and tk.custom_routing_function is None
                and getattr(tk, "correction_bias", None) is None
                and getattr(gate, "weight", None) is not None
                and gate.weight.shape[0] == after_st.num_experts
            ):
                before_st.next_gate = (gate.weight, after_st)

    backend = AscendEagerPrefetchBackend(
        device,
        states,
        prefetch=prefetch,
        predictor=predictor,
        prefetch_max=prefetch_max,
        prefetch_margin=prefetch_margin,
        wait_sample=wait_sample,
    )
    for _, _, method in blocks:
        method.executor.prefetch_backend = backend
    return backend


register_prefetch_installer("npu", install_ascend_prefetch)
