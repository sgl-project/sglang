"""Invariants at the rank barriers. Keep checks local until all ranks vote."""

from __future__ import annotations

import gc
import sys
import types

from sglang.srt.live_update import recorder
from sglang.srt.live_update.recorder import Stage


class WeightCorruptedError(RuntimeError):
    """A model tensor changed and any shared snapshot must be retired."""


class ResetRegistry:
    def __init__(self):
        self.resets = {}
        self.checks = {}
        self._managed = {}
        self._required = frozenset()
        self.generation = 0
        self._verified = None
        self._values = {}

    def derived(self, key, build):
        """Lazy values belong to this rank's current generation only."""
        current = self._values
        if key not in current:
            current[key] = build()
        if current is not self._values:
            raise RuntimeError("Derived state crossed a generation")
        return current[key]

    def register_reset(self, name, fn, *, graph_only=False):
        if self.generation or name in self.resets:
            raise ValueError(
                "Reset registration must be unique and precede live updates"
            )
        self.resets[name] = (fn, graph_only)

    def register_derived_check(self, name, recompute, current):
        if self.generation or name in self.checks:
            raise ValueError("Derived check must be unique and precede live updates")
        self.checks[name] = recompute, current

    @property
    def managed(self):
        return frozenset(key for key, valid in self._managed.items() if valid())

    def register_lazy(self, key, owners, compute):
        """Trusted, exhaustive owners of a scalar field. None means a cache miss."""
        field = key.rsplit(".", 1)[1]
        owners = tuple(owners)
        if not owners or any(field not in vars(owner) for owner in owners):
            raise ValueError(f"Missing instance field: {key}")
        if key in self.checks or not callable(compute):
            raise ValueError(f"Invalid derived check: {key}")

        def valid():
            return all(
                type(vars(obj).get(field, ...)) in (type(None), bool, int, float, str)
                for obj in owners
            )

        def clear():
            for owner in owners:
                vars(owner)[field] = None

        def agrees():
            # Never build a value on behalf of a future request. Recheck only
            # materialized scalars, including their type (False == 0).
            for obj in owners:
                if (value := vars(obj)[field]) is not None:
                    expected = compute(obj)
                    if type(value) is not type(expected) or value != expected:
                        return False
            return True

        self.register_reset(key, clear)
        self.register_derived_check(key, lambda: True, agrees)
        self._managed[key] = valid

    def run_resets(self, *, graph=True, slots=()):
        # The gate is closed. Rotate even on inverse edits, never restore an
        # old generation number. Only explicit graph state may survive Runtime.
        requested = frozenset(slots)
        if requested and not requested <= self.managed:
            raise RuntimeError("Missing lazy field reset")
        self._required = requested
        self.generation += 1
        self._values = {}
        for key, (fn, graph_only) in self.resets.items():
            if (key not in self._managed or key in self._required) and (
                graph or not graph_only
            ):
                fn()
        return self.generation

    def verify(self, generation):
        if self._required and not self._required <= self.managed:
            raise RuntimeError("Invalid lazy field after rebuild")
        if drift := self.verify_derived():
            raise RuntimeError(f"Derived state drifted: {drift}")
        if not generation or generation != self.generation:
            raise RuntimeError("Stale resource generation")
        self._verified = generation

    def require_verified(self, generation):
        if generation != self.generation or generation != self._verified:
            raise RuntimeError("Unverified resource generation")

    def verify_derived(self):
        return tuple(
            k
            for k, (expected, actual) in self.checks.items()
            if (k not in self._managed or k in self._required)
            and expected() != actual()
        )


def _storage(t):
    return (
        t.data_ptr(),
        t.storage_offset(),
        tuple(t.shape),
        tuple(t.stride()),
        str(t.dtype),
        str(t.device),
    )


def capture_module_tree_signature(model) -> bytes:
    # The existing batched GPU digest reads every logical byte, including
    # non-contiguous views. Only the 32-byte digests cross the PCIe boundary.
    from sglang.srt.multimodal.cache.digest import structured_digest

    return structured_digest(
        [
            [(name, _storage(t), t.detach()) for name, t in named()]
            for named in (model.named_parameters, model.named_buffers)
        ]
    )


def verify_module_tree_signature(model, baseline) -> None:
    if capture_module_tree_signature(model) != baseline:
        raise WeightCorruptedError(
            "Parameter or buffer storage, layout or content changed"
        )


def _pool_signature(pool, depth=0):
    if pool is None:
        return ()
    parts = [id(pool), getattr(pool, "size", None), getattr(pool, "page_size", None)]
    for name in (
        "req_to_token",
        "k_buffer",
        "v_buffer",
        "kv_buffer",
        "_kv_fused",
        "conv",
        "temporal",
    ):
        data = (
            vars(pool).get(name)
            if hasattr(pool, "__dict__")
            else getattr(pool, name, None)
        )
        for t in data if isinstance(data, (tuple, list)) else (data,):
            if hasattr(t, "data_ptr"):
                parts.append((name, _storage(t)))
    if depth < 2:
        for name in (
            "full_kv_pool",
            "swa_kv_pool",
            "mamba_pool",
            "mamba_cache",
            "kv_pool",
        ):
            if (child := getattr(pool, name, None)) is not None and child is not pool:
                parts.append((name, _pool_signature(child, depth + 1)))
    return tuple(parts)


_LIMITS = (
    "max_total_num_tokens",
    "max_prefill_tokens",
    "max_running_requests",
    "max_queued_requests",
    "max_req_len",
    "max_req_input_len",
    "chunked_prefill_size",
    "full_max_total_num_tokens",
    "swa_max_total_num_tokens",
    "unified_memory_pool_bytes",
)


def _coverage(graph, buckets):
    backend = getattr(graph, "backend", graph)
    captured = getattr(backend, "_graphs", getattr(backend, "graphs", {}))
    return frozenset(getattr(graph, buckets, ()) or ()), frozenset(captured or ())


def capture_scheduler_invariants(scheduler):
    runner = scheduler.tp_worker.model_runner
    return {
        # Post-capture sizing publishes the same decision to multiple owners.
        # A graph rebuild may keep those capacities, never resize them in place.
        "limits": tuple(
            getattr(owner, key, None)
            for owner in (
                scheduler,
                runner,
                getattr(runner, "memory_pool_config", None),
            )
            for key in _LIMITS
        ),
        "pools": (
            _pool_signature(runner.req_to_token_pool),
            _pool_signature(runner.token_to_kv_pool),
            id(runner.token_to_kv_pool_allocator),
        ),
        "decode": _coverage(runner.decode_cuda_graph_runner, "capture_bs"),
        "prefill": _coverage(runner.prefill_cuda_graph_runner, "capture_num_tokens"),
    }


def verify_scheduler_invariants(before, after, *, graph_changed):
    if (
        not before
        or before["limits"] != after["limits"]
        or before["pools"] != after["pools"]
    ):
        raise RuntimeError("KV/request pool storage or scheduler capacity changed")
    for kind in ("decode", "prefill"):
        for old, new in zip(before[kind], after[kind], strict=True):
            if not old <= new or (not graph_changed and old != new):
                raise RuntimeError(
                    f"{kind} graph coverage changed: missing {old - new}"
                )


def named_buffers_signature():
    from sglang.srt.runtime_context import get_resources

    return {
        k: _storage(t)
        for k, t in get_resources().buffers.items()
        if hasattr(t, "data_ptr")
    }


def serving_reserve(runner):
    from sglang.srt.environ import envs
    from sglang.srt.model_executor.runner_utils.pool import graph_pool_borrow_enabled

    floor = envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.get()
    if floor < 0:
        raise ValueError("SGLANG_LIVE_UPDATE_MIN_FREE_MIB must be non-negative")
    sampling = getattr(runner, "sampling_prewarm_result", None)
    sampling_bytes = (
        0
        if graph_pool_borrow_enabled()
        else getattr(sampling, "sampling_headroom_bytes", 0)
    )
    return max(
        floor << 20,
        sampling_bytes or 0,
        getattr(runner, "post_capture_transient_bytes", 0) or 0,
    )


def verify_serving_headroom(scheduler, *, before_capture=False):
    import torch

    if not torch.cuda.is_available():
        return 0, False
    from sglang.srt.environ import envs

    reserve = serving_reserve(scheduler.tp_worker.model_runner)
    if before_capture:
        reserve += max(0, envs.SGLANG_LIVE_UPDATE_CAPTURE_MIB.get()) << 20
    free = torch.cuda.mem_get_info()[0]
    if free < reserve:
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        if free < reserve:
            phase = "capture" if before_capture else "serving"
            raise RuntimeError(f"GPU {phase} headroom short by {reserve - free} bytes")
    setup = sys.modules.get(
        "sglang.srt.model_executor.model_runner_components.cuda_graph_setup"
    )
    refresh = getattr(setup, "_deep_gemm_layout_memory_budget_initialized", False)
    return (
        free,
        refresh and envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.get().lower() == "auto",
    )


def refresh_deepgemm_budget(min_free_bytes):
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        set_masked_standard_layout_memory_budget,
    )

    set_masked_standard_layout_memory_budget(min_free_bytes, all_rank=True)


def register_builtin_resets(resets, scheduler):
    def clear_dispatch_plans():
        # Include groups outside the two graph-capture groups (e.g. MoE TP).
        # Look them up at the barrier so we neither pin nor miss late owners.
        parallel = sys.modules.get("sglang.srt.distributed.parallel_state")
        groups = [ref() for ref in getattr(parallel, "_groups", {}).values()]
        groups.extend(
            getattr(scheduler, k, None) for k in ("tp_group", "attn_tp_group")
        )
        for group in groups:
            comm = getattr(group, "ca_comm", None)
            if (cache := getattr(comm, "_eager_plan_cache", None)) is not None:
                cache.clear()
        copy = sys.modules.get("sglang.kernels.ops.memory.small_field_copy")
        if copy is not None:
            copy._PLANS.clear()

    def clear_budget():
        dsa = sys.modules.get("sglang.srt.layers.attention.dsa.dsa_indexer")
        cache = getattr(getattr(dsa, "Indexer", None), "_mqa_logits_budget_bytes", None)
        if isinstance(cache, dict):
            cache.clear()

    def reset():
        beam = getattr(
            getattr(scheduler, "beam_coordinator", None),
            "_trie_selection_graph_cache",
            None,
        )
        model = scheduler.tp_worker.model_runner.model
        tail = getattr(
            model,
            "decoder_replay_tail",
            getattr(getattr(model, "model", None), "decoder_replay_tail", None),
        )
        runner = getattr(tail, "runner", None)
        for obj, key in [
            (beam, "graphs"),
            (runner, "_graphs"),
            (runner, "_static"),
            (runner, "_outputs"),
        ]:
            if isinstance(cache := getattr(obj, key, None), dict):
                cache.clear()
        if hasattr(runner, "_warm"):
            runner._warm = False

    # Resolve module owners once. Reset on both forward and inverse edits,
    # including graph restore, which skips the usual graph rebuild.
    model = scheduler.tp_worker.model_runner.model
    if hasattr(model, "modules"):
        for i, module in enumerate(model.modules()):
            if callable(clear := getattr(module, "clear_geometry_cache", None)):
                resets.register_reset(f"vision_geometry:{i}", clear, graph_only=True)

    # The flag is memoized on the layer, outside nn.Module buffers and KV state.
    ds = sys.modules.get("sglang.srt.models.deepseek_v2")
    moe = getattr(ds, "DeepseekV2MoE", None)
    if moe is not None:
        owners = [m for m in model.modules() if isinstance(m, moe)]
        if owners and all("_moe_quant_once" in vars(m) for m in owners):
            resets.register_lazy(
                "srt/models/deepseek_v2.py::DeepseekV2MoE._moe_quant_once",
                owners,
                lambda m: m._compute_moe_quant_once_enabled()[0],
            )

    resets.register_reset("attention_budget", clear_budget)
    resets.register_reset("dispatch_plans", clear_dispatch_plans)
    resets.register_reset("derived_graphs", reset, graph_only=True)


def sglang_objects():
    """Only module and class dictionaries, without descriptor or lazy import execution."""
    for name, module in sys.modules.copy().items():
        if not name.startswith("sglang.") or type(module) is not types.ModuleType:
            continue
        for value in list(vars(module).values()):
            yield value
            if isinstance(value, type) and value.__module__ == name:
                for obj in list(vars(value).values()):
                    yield (
                        obj.__func__
                        if isinstance(obj, (staticmethod, classmethod))
                        else obj
                    )


def _cuda_refs(value, depth=0):
    if type(value).__name__ in ("Tensor", "Parameter") and value.is_cuda:
        yield value
    elif depth < 5 and isinstance(value, (tuple, list, dict, set, frozenset)):
        for part in value.values() if isinstance(value, dict) else value:
            yield from _cuda_refs(part, depth + 1)


def clear_sglang_lru_caches(*, preserve_cuda_tensors=False, pinned_cuda_tensors=None):
    from sglang.srt.live_update.dependencies import SCHEDULE_CACHES
    from sglang.srt.live_update.source_tree import _module

    for path, names in SCHEDULE_CACHES.items():
        if module := sys.modules.get(_module(path)):
            for name in names:
                if fn := vars(module).get(name):
                    fn._sglang_cache_clear()

    wrappers = {v for v in sglang_objects() if type(v).__name__ == "_lru_cache_wrapper"}
    cleared = 0
    for wrapper in wrappers:
        if pinned_cuda_tensors is not None or preserve_cuda_tensors:
            refs = list(_cuda_refs(gc.get_referents(wrapper)))
            if refs and preserve_cuda_tensors:
                continue
            if pinned_cuda_tensors is not None:
                pinned_cuda_tensors.extend(refs)
        wrapper.cache_clear()
        cleared += 1
    return cleared


def rounding_tables():
    module = sys.modules.get("sglang.kernels.ops.activation.activation")
    return getattr(module, "_silu_rounding_tables", {})


def teardown_before_swap(scheduler, invalidate_archive=False, release_graphs=True):
    baseline = scheduler.capture_model_signature()
    if invalidate_archive:
        scheduler.invalidate_cuda_graph_archive()
    if release_graphs:
        scheduler.release_cuda_graphs()
        rounding_tables().clear()
        clear_sglang_lru_caches()
    return baseline


def rebuild(scheduler, rerun, baseline_signature, resets=None):
    if Stage.BACKENDS in rerun:
        with recorder.capture_scope(Stage.BACKENDS):
            scheduler.init_all_attention_backends()
    if Stage.GRAPHS in rerun:
        with recorder.capture_scope(Stage.GRAPHS):
            scheduler.init_all_cuda_graphs()
    if resets:
        # Check derived values before taking the final model integrity reading.
        resets.verify(resets.generation)
    scheduler.verify_model_signature(baseline_signature)
