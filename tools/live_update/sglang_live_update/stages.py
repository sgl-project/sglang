"""Invariants and stage rebuild helpers at TP rank barriers."""

from __future__ import annotations

import gc
import hashlib
import sys
import types
from contextlib import nullcontext

import msgspec

from sglang.srt.live_update.lifecycle import Stage


class WeightCorruptedError(RuntimeError):
    """A model parameter or buffer changed unexpectedly during live update."""


class ResetRegistry:
    def __init__(self):
        self.resets: dict[str, tuple[object, bool]] = {}
        self.checks: dict[str, tuple[object, object]] = {}
        self.generation = 0
        self._verified: int | None = None
        self._values: dict[str, object] = {}

    def derived(self, key: str, build):
        current = self._values
        if key not in current:
            current[key] = build()
        if current is not self._values:
            raise RuntimeError("Derived state crossed a generation")
        return current[key]

    def register_reset(self, name: str, fn, *, graph_only: bool = False) -> None:
        if self.generation or name in self.resets:
            raise ValueError(
                "Reset registration must be unique and precede live updates"
            )
        self.resets[name] = (fn, graph_only)

    def register_derived_check(self, name: str, recompute, current) -> None:
        if self.generation or name in self.checks:
            raise ValueError("Derived check must be unique and precede live updates")
        self.checks[name] = (recompute, current)

    def run_resets(self, *, graph: bool = True) -> int:
        self.generation += 1
        self._values = {}
        for fn, graph_only in self.resets.values():
            if graph or not graph_only:
                fn()
        return self.generation

    def verify(self, generation: int) -> None:
        if drift := self.verify_derived():
            raise RuntimeError(f"Derived state drifted: {drift}")
        if not generation or generation != self.generation:
            raise RuntimeError("Stale resource generation")
        self._verified = generation

    def require_verified(self, generation: int) -> None:
        if generation != self.generation or generation != self._verified:
            raise RuntimeError("Unverified resource generation")

    def verify_derived(self) -> tuple[str, ...]:
        return tuple(
            k for k, (expected, actual) in self.checks.items() if expected() != actual()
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


def _verify_weight_bytes_enabled() -> bool:
    if registry := sys.modules.get("sglang.srt.environ"):
        env = getattr(registry.envs, "SGLANG_LIVE_UPDATE_VERIFY_WEIGHT_BYTES", None)
        if env is not None:
            return bool(env.get())
    return False


def _digest_input(t):
    # A size-one view can be contiguous with a non-unit final stride.
    import torch

    value = t.detach()
    if value.numel() == 0:
        return b""
    if value.numel() == 1:
        return value.reshape(1).clone(memory_format=torch.contiguous_format)
    return value


def capture_module_tree_signature(model) -> bytes:
    """Check storage and layout. Inspect values only in explicit diagnostic mode."""
    groups = (list(model.named_parameters()), list(model.named_buffers()))
    layout = [[(name, _storage(t)) for name, t in group] for group in groups]
    if _verify_weight_bytes_enabled():
        from sglang.srt.multimodal.cache.digest import structured_digest

        tensors = [_digest_input(t) for group in groups for _, t in group]
        return structured_digest((layout, tensors))
    return hashlib.sha256(msgspec.json.encode(layout)).digest()


def verify_module_tree_signature(model, baseline: bytes) -> None:
    if capture_module_tree_signature(model) != baseline:
        raise WeightCorruptedError(
            "Parameter or buffer storage, layout or content changed"
        )


def _pool_signature(pool):
    # Pool replacement and resizing change the serving contract. Backends
    # own any private sub-allocations and should be restarted to change them.
    return id(pool), getattr(pool, "size", None), getattr(pool, "page_size", None)


def _coverage(graph, buckets: str):
    backend = getattr(graph, "backend", graph)
    captured = getattr(backend, "_graphs", getattr(backend, "graphs", {}))
    return frozenset(getattr(graph, buckets, ()) or ()), frozenset(captured or ())


def capture_scheduler_invariants(scheduler):
    runner = scheduler.tp_worker.model_runner
    requests = getattr(runner.req_to_token_pool, "req_to_token", None)
    return {
        "limits": tuple(
            getattr(owner, key, None)
            for owner in (
                scheduler,
                runner,
                getattr(runner, "memory_pool_config", None),
            )
            for key in (
                "max_total_num_tokens",
                "max_running_requests",
                "chunked_prefill_size",
                "unified_memory_pool_bytes",
            )
        ),
        "pools": (
            _pool_signature(runner.req_to_token_pool),
            _storage(requests) if requests is not None else None,
            _pool_signature(runner.token_to_kv_pool),
            id(runner.token_to_kv_pool_allocator),
        ),
        "decode": _coverage(runner.decode_cuda_graph_runner, "capture_bs"),
        "prefill": _coverage(runner.prefill_cuda_graph_runner, "capture_num_tokens"),
    }


def verify_scheduler_invariants(
    before, after, *, graph_changed: bool, graph_target=None
) -> None:
    if (
        not before
        or before["limits"] != after["limits"]
        or before["pools"] != after["pools"]
    ):
        raise RuntimeError("KV/request pool storage or scheduler capacity changed")
    for kind in ("decode", "prefill"):
        if graph_target is not None:
            phase = graph_target[kind]
            expected = set() if phase["backend"] == "disabled" else set(phase["bs"])
            buckets, captured = after[kind]
            if buckets != expected or {k.size for k in captured} != expected:
                raise RuntimeError(
                    f"{kind} graph coverage does not match configuration"
                )
            continue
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


def serving_reserve(runner) -> int:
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


def verify_serving_headroom(scheduler, *, before_capture: bool = False):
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


def refresh_deepgemm_budget(min_free_bytes: int) -> None:
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        set_masked_standard_layout_memory_budget,
    )

    set_masked_standard_layout_memory_budget(min_free_bytes, all_rank=True)


def register_builtin_resets(resets: ResetRegistry, scheduler) -> None:
    def clear_dispatch():
        parallel = sys.modules.get("sglang.srt.distributed.parallel_state")
        groups = [ref() for ref in getattr(parallel, "_groups", {}).values()]
        groups += [
            getattr(scheduler, attr, None) for attr in ("tp_group", "attn_tp_group")
        ]
        for group in groups:
            getattr(getattr(group, "ca_comm", None), "_eager_plan_cache", {}).clear()
        copy = sys.modules.get("sglang.kernels.ops.memory.small_field_copy")
        getattr(copy, "_PLANS", {}).clear()

    def clear_budget():
        dsa = sys.modules.get("sglang.srt.layers.attention.dsa.dsa_indexer")
        cache = getattr(getattr(dsa, "Indexer", None), "_mqa_logits_budget_bytes", None)
        if isinstance(cache, dict):
            cache.clear()

    def reset_derived_graphs():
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

    model = scheduler.tp_worker.model_runner.model
    for i, layer in enumerate(getattr(model, "modules", lambda: ())()):
        if callable(clear := getattr(layer, "clear_geometry_cache", None)):
            resets.register_reset(f"geometry:{i}", clear, graph_only=True)
        if "_moe_quant_once" in vars(layer):
            resets.register_reset(
                f"moe:{i}", lambda m=layer: setattr(m, "_moe_quant_once", None)
            )
    resets.register_reset("dispatch", clear_dispatch)
    resets.register_reset("attention_budget", clear_budget)
    resets.register_reset("derived_graphs", reset_derived_graphs, graph_only=True)


def sglang_objects():
    """Yield module and class dict values without triggering descriptors."""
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


def _cuda_refs(value, depth: int = 0):
    if type(value).__name__ in ("Tensor", "Parameter") and value.is_cuda:
        yield value
    elif depth < 5 and isinstance(value, (tuple, list, dict, set, frozenset)):
        for part in value.values() if isinstance(value, dict) else value:
            yield from _cuda_refs(part, depth + 1)


def clear_sglang_lru_caches(*, preserve_cuda_tensors=False, pinned_cuda_tensors=None):
    # Invalidate the schedule and its consumer without dropping JIT factories.
    norm = sys.modules.get("sglang.kernels.ops.layernorm.norm")
    for name in ("_schedule_rmsnorm", "precompile_rmsnorm"):
        clear = getattr(getattr(norm, name, None), "_sglang_cache_clear", None)
        if clear:
            clear()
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


def rebuild(
    scheduler, rerun, baseline_signature, resets=None, *, capture_scope=nullcontext
) -> None:
    if Stage.BACKENDS in rerun:
        with capture_scope(Stage.BACKENDS):
            scheduler.init_all_attention_backends()
    if Stage.GRAPHS in rerun:
        with capture_scope(Stage.GRAPHS):
            scheduler.init_all_cuda_graphs()
    if resets:
        resets.verify(resets.generation)
    scheduler.verify_model_signature(baseline_signature)
