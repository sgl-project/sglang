# SPDX-License-Identifier: Apache-2.0
"""Explicit resource checks and built-in state resets at live-update barriers.

No forward passes or KV pool resizing. Only scalar observations cross ranks.
The current free-memory reading cannot predict allocations in arbitrary new code.
"""

from __future__ import annotations

import ast
import sys
from typing import Any

import msgspec

# Matches TpModelWorker.get_worker_info() slots 0..5.
_LIMITS = (
    "max_total_num_tokens",
    "max_prefill_tokens",
    "max_running_requests",
    "max_queued_requests",
    "max_req_len",
    "max_req_input_len",
)
_SIZING_FIELDS = frozenset(
    (
        *_LIMITS,
        "chunked_prefill_size",
        "chunk_size",
        "max_batch_size",
        "page_size",
        "max_num_tokens",
    )
)
_PERSISTENT_CLASS_SUBSTRINGS = (
    "Scheduler",
    "ModelRunner",
    "Pool",
    "Allocator",
    "Configurator",
)


def _is_persistent_owner_class(class_name: str) -> bool:
    return any(tok in class_name for tok in _PERSISTENT_CLASS_SUBSTRINGS)


def changed_capacity_writes(path: str, old: str, new: str) -> tuple[str, ...]:
    """Detect edited persistent-object sizing writes in scheduler/pool classes.

    Intentionally excludes function keyword arguments and local variables to
    avoid false-positive escalations on ordinary runtime edits.
    """
    if not path.startswith(("srt/managers/", "srt/mem_cache/")):
        return ()

    def effects(src: str) -> dict[str, list[str]]:
        writes: dict[str, list[str]] = {}

        def note(name: str, node: ast.AST) -> None:
            if name in _SIZING_FIELDS:
                writes.setdefault(name, []).append(
                    ast.dump(node, include_attributes=False)
                )

        def scan_persistent_class(cls_node: ast.ClassDef) -> None:
            for node in ast.walk(cls_node):
                if isinstance(
                    node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)
                ):
                    targets = (
                        node.targets
                        if isinstance(node, ast.Assign)
                        else [node.target]
                    )
                    for target in targets:
                        for part in ast.walk(target):
                            if (
                                isinstance(part, ast.Attribute)
                                and isinstance(part.ctx, ast.Store)
                                and isinstance(part.value, ast.Name)
                                and part.value.id == "self"
                            ):
                                note(part.attr, node)
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "setattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "self"
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    note(node.args[1].value, node)

        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and _is_persistent_owner_class(
                node.name
            ):
                scan_persistent_class(node)
        return writes

    try:
        before, after = effects(old), effects(new)
    except SyntaxError:
        return ("invalid scheduler syntax",)
    return tuple(
        sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    )


class ResourceReport(msgspec.Struct, frozen=True, kw_only=True):
    limits: tuple[int | None, ...]
    graph_tokens: int | None
    graph_batch: int | None
    free_bytes: int
    reserve_bytes: int
    graph_bytes: int
    refresh_budget: bool
    capture_min_bytes: int = 0


class Snapshot(msgspec.Struct, frozen=True):
    report: ResourceReport
    # Process-local scalar identities only; never retain tensors or graph runners.
    bindings: tuple[Any, ...]
    named_buffers: tuple[
        tuple[str, int, int, str, str, tuple[int, ...], tuple[int, ...]], ...
    ] = ()


def _pool_signature(pool: Any, *, depth: int = 0) -> tuple[Any, ...]:
    result: list[Any] = [
        id(pool),
        getattr(pool, "size", None),
        getattr(pool, "page_size", None),
    ]
    pool_vars = vars(pool) if hasattr(pool, "__dict__") else {}
    for key in (
        "req_to_token",
        "k_buffer",
        "v_buffer",
        "kv_buffer",
        "_kv_fused",
        "k_data_ptrs",
        "v_data_ptrs",
        "data_ptrs",
        "conv",
        "temporal",
    ):
        data = pool_vars.get(key)
        for tensor in data if isinstance(data, (list, tuple)) else (data,):
            if hasattr(tensor, "data_ptr"):
                result.append(
                    (
                        key,
                        int(tensor.data_ptr()),
                        tuple(tensor.shape),
                        str(tensor.dtype),
                        tuple(tensor.stride()),
                    )
                )
    if depth < 2:
        for sub_key in (
            "full_kv_pool",
            "swa_kv_pool",
            "mamba_pool",
            "mamba_cache",
            "kv_pool",
        ):
            sub_pool = getattr(pool, sub_key, None)
            if sub_pool is not None and sub_pool is not pool:
                result.append((sub_key, _pool_signature(sub_pool, depth=depth + 1)))
    return tuple(result)


def _named_buffers_signature() -> tuple[
    tuple[str, int, int, str, str, tuple[int, ...], tuple[int, ...]], ...
]:
    """Read-only scalar snapshot of Tensor entries in RuntimeContext.resources.buffers."""
    rc_mod = sys.modules.get("sglang.srt.runtime_context")
    if rc_mod is None:
        return ()
    get_res = getattr(rc_mod, "get_resources", None)
    if not callable(get_res):
        return ()
    try:
        resources = get_res()
    except Exception:
        return ()
    bufs = getattr(resources, "buffers", None)
    if not isinstance(bufs, dict):
        return ()
    out: list[tuple[str, int, int, str, str, tuple[int, ...], tuple[int, ...]]] = []
    for name in sorted(bufs):
        val = bufs[name]
        if (
            type(val).__name__ == "Tensor"
            and hasattr(val, "data_ptr")
            and hasattr(val, "shape")
        ):
            nbytes = int(val.numel() * val.element_size())
            out.append(
                (
                    str(name),
                    int(val.data_ptr()),
                    nbytes,
                    str(val.dtype),
                    str(val.device),
                    tuple(val.shape),
                    tuple(val.stride()),
                )
            )
    return tuple(out)


def read_limits(scheduler: Any) -> tuple[int | None, ...]:
    info = scheduler.tp_worker.get_worker_info()
    for pos, name in enumerate(_LIMITS):
        actual = getattr(scheduler, name)
        if actual != info[pos]:
            raise RuntimeError(
                f"{name} differs: Scheduler={actual}, worker={info[pos]}; warm restart required"
            )
    return (*info[:6], scheduler.chunked_prefill_size)


def local_bindings(scheduler: Any) -> tuple[Any, ...]:
    runner = scheduler.tp_worker.model_runner
    return (
        _pool_signature(runner.req_to_token_pool),
        _pool_signature(runner.token_to_kv_pool),
        id(getattr(scheduler, "req_to_token_pool", runner.req_to_token_pool)),
        id(runner.token_to_kv_pool_allocator),
        id(scheduler.token_to_kv_pool_allocator),
        getattr(runner.req_to_token_pool, "row_width", None),
    )


def _largest(runner: Any, eager: Any, name: str) -> int | None:
    if runner is None or runner is eager:
        return None
    sizes = getattr(runner, name, None)
    return max(sizes) if sizes else None


def validate_report(report: ResourceReport) -> None:
    if (
        min(
            report.free_bytes,
            report.reserve_bytes,
            report.capture_min_bytes,
            report.graph_bytes,
        )
        < 0
    ):
        raise RuntimeError("invalid memory observation")
    if report.free_bytes < report.reserve_bytes:
        missing = report.reserve_bytes - report.free_bytes
        raise RuntimeError(
            f"GPU headroom short by {missing} bytes (free={report.free_bytes}, "
            f"reserve={report.reserve_bytes}); keep current KV allocation unchanged"
        )


def validate_snapshot(
    before: Snapshot,
    after: Snapshot,
    *,
    graph_changed: bool,
    restoring_prior_graph: bool = False,
) -> None:
    validate_report(after.report)
    if before.report.limits != after.report.limits:
        raise RuntimeError("worker capacity changed; warm restart required")
    if before.bindings != after.bindings:
        raise RuntimeError(
            "KV/request pool storage or layout changed; warm restart required"
        )
    if (not graph_changed or restoring_prior_graph) and before.named_buffers:
        after_map = {entry[0]: entry for entry in after.named_buffers}
        for entry in before.named_buffers:
            cur = after_map.get(entry[0])
            if cur is None or cur != entry:
                raise RuntimeError(
                    f"named GPU buffer {entry[0]!r} changed while prior CUDA graphs remain bound"
                )
    old, new = before.report, after.report
    if not graph_changed and (new.graph_tokens, new.graph_batch) != (
        old.graph_tokens,
        old.graph_batch,
    ):
        raise RuntimeError("runtime edit changed graph coverage without a rebuild")
    if (old.graph_tokens is not None and new.graph_tokens is None) or (
        old.graph_batch is not None and new.graph_batch is None
    ):
        raise RuntimeError("expected CUDA graph missing after rebuild")


def agree(
    reports: list[ResourceReport | None], *, required: bool = False
) -> ResourceReport | None:
    """Validate each rank independently and return the report with min free_bytes."""
    if not reports or all(r is None for r in reports):
        if required:
            raise RuntimeError("missing resource reports")
        return None
    first = reports[0]
    if first is None or any(r is None for r in reports):
        raise RuntimeError("incomplete resource reports across TP ranks")
    for r in reports:
        assert r is not None
        validate_report(r)
        if (
            r.limits,
            r.graph_tokens,
            r.graph_batch,
            r.refresh_budget,
            r.capture_min_bytes,
        ) != (
            first.limits,
            first.graph_tokens,
            first.graph_batch,
            first.refresh_budget,
            first.capture_min_bytes,
        ):
            raise RuntimeError("TP ranks disagree on resource limits or graph coverage")
    return min((r for r in reports if r is not None), key=lambda x: x.free_bytes)


def coverage_gaps(r: ResourceReport) -> tuple[str, ...]:
    _, prefill, running, _queued, _length, _input, chunk = r.limits
    if chunk and prefill:
        prefill = min(chunk, prefill)
    gaps = []
    for name, captured, configured in (
        ("prefill tokens", r.graph_tokens, prefill),
        ("decode batch", r.graph_batch, running),
    ):
        if captured is not None and configured and captured < configured:
            gaps.append(f"{name}: captured={captured}, configured={configured}")
    return tuple(gaps)


def register_builtin_resets(resets: Any, scheduler: Any) -> None:
    """Register known cross-class budget caches and auxiliary graph owners on ResetRegistry."""

    def _clear_dsa_mqa_budget() -> None:
        mod = sys.modules.get("sglang.srt.layers.attention.dsa.dsa_indexer")
        if mod is None:
            return
        indexer_cls = getattr(mod, "Indexer", None)
        cache = getattr(indexer_cls, "_mqa_logits_budget_bytes", None)
        if isinstance(cache, dict):
            cache.clear()

    def _clear_beam_trie_graphs() -> None:
        coord = getattr(scheduler, "beam_coordinator", None)
        cache = getattr(coord, "_trie_selection_graph_cache", None)
        graphs = getattr(cache, "graphs", None)
        if isinstance(graphs, dict) and graphs:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            graphs.clear()

    def _clear_dsv4_replay_tail() -> None:
        tp_worker = getattr(scheduler, "tp_worker", None)
        runner = getattr(tp_worker, "model_runner", None)
        model = getattr(runner, "model", None)
        # DeepseekV4ForCausalLM stores decoder_replay_tail on runner.model.model.
        tail = getattr(model, "decoder_replay_tail", None)
        if tail is None:
            inner = getattr(model, "model", None)
            tail = getattr(inner, "decoder_replay_tail", None)
        tail_runner = getattr(tail, "runner", None)
        if tail_runner is None:
            return
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
        for attr in ("_graphs", "_static", "_outputs"):
            bucket = getattr(tail_runner, attr, None)
            if isinstance(bucket, dict):
                bucket.clear()
        if hasattr(tail_runner, "_warm"):
            tail_runner._warm = False

    resets.register_reset("dsa_mqa_logits_budget", _clear_dsa_mqa_budget)
    resets.register_reset("beam_trie_selection_graph", _clear_beam_trie_graphs)
    resets.register_reset("dsv4_decoder_replay_tail", _clear_dsv4_replay_tail)


def validate_chunked_prefill_size(
    launch_chunk: int | None,
    cur_chunk: int | None,
    *,
    page_size: int | None = None,
    truncation_align_size: int | None = None,
    min_encoder_replay_chunk: int | None = None,
) -> None:
    """Allow safe downward chunked_prefill_size tuning within the launch envelope (#55043)."""
    if launch_chunk is None:
        if cur_chunk is not None:
            raise RuntimeError(
                f"chunked_prefill_size enabled after launch ({cur_chunk}); warm restart required"
            )
        return
    if type(cur_chunk) is not int or cur_chunk <= 0 or cur_chunk > launch_chunk:
        raise RuntimeError(
            f"chunked_prefill_size={cur_chunk!r} outside launch envelope (0, {launch_chunk}]; "
            "warm restart required"
        )
    if page_size is not None and page_size > 0 and cur_chunk % page_size != 0:
        raise RuntimeError(
            f"chunked_prefill_size={cur_chunk} is not aligned to page_size={page_size}"
        )
    if truncation_align_size is not None and cur_chunk < truncation_align_size:
        raise RuntimeError(
            f"chunked_prefill_size={cur_chunk} is below truncation_align_size={truncation_align_size}"
        )
    if min_encoder_replay_chunk is not None and cur_chunk < min_encoder_replay_chunk:
        raise RuntimeError(
            f"chunked_prefill_size={cur_chunk} is below encoder replay minimum={min_encoder_replay_chunk}"
        )


class StateGuard:
    """Fixed-pool resource verifier for the production TP adapter."""

    def __init__(self, scheduler: Any):
        self.scheduler = scheduler
        self.initial_bindings = local_bindings(scheduler)
        self.initial_limits = read_limits(scheduler)
        runner = scheduler.tp_worker.model_runner
        self.page_size: int | None = getattr(scheduler, "page_size", None) or getattr(
            runner.token_to_kv_pool, "page_size", None
        )

    def snapshot(self) -> Snapshot:
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
        from sglang.srt.model_executor.runner_utils.pool import (
            graph_pool_borrow_enabled,
        )

        scheduler = self.scheduler
        runner = scheduler.tp_worker.model_runner
        limits = read_limits(scheduler)
        bindings = local_bindings(scheduler)
        if limits[:6] != self.initial_limits[:6] or bindings != self.initial_bindings:
            raise RuntimeError(
                "startup capacity or pool binding changed; warm restart required"
            )
        if limits[6] != self.initial_limits[6]:
            min_enc_chunk: int | None = None
            rc_mod = sys.modules.get("sglang.srt.runtime_context")
            get_exec_fn = getattr(rc_mod, "get_exec", None) if rc_mod is not None else None
            if callable(get_exec_fn):
                try:
                    if get_exec_fn().features.enable_decoder_swa_bounded_replay:
                        min_enc_chunk = 128 + int(self.page_size or 1)
                except Exception:
                    pass
            validate_chunked_prefill_size(
                self.initial_limits[6],
                limits[6],
                page_size=self.page_size,
                truncation_align_size=getattr(scheduler, "truncation_align_size", None),
                min_encoder_replay_chunk=min_enc_chunk,
            )
            check_align = getattr(scheduler, "check_truncation_align_fits_chunk", None)
            if callable(check_align):
                check_align()
        floor = envs.SGLANG_LIVE_UPDATE_MIN_FREE_MIB.get()
        cap_min = envs.SGLANG_LIVE_UPDATE_CAPTURE_MIB.get()
        if floor < 0 or cap_min < 0:
            raise ValueError("live-update memory thresholds must be non-negative")
        sampling = getattr(runner, "sampling_prewarm_result", None)
        sampling_bytes = (
            0
            if graph_pool_borrow_enabled()
            else getattr(sampling, "sampling_headroom_bytes", 0)
        )
        reserve = max(
            floor << 20,
            int(sampling_bytes or 0),
            int(getattr(runner, "post_capture_transient_bytes", 0)),
        )
        usage = getattr(runner, "graph_memory_usage", None) or {}
        graph_bytes = int(sum(max(0.0, v) for v in usage.values()) * (1 << 30))
        refresh = (
            cuda_graph_setup._deep_gemm_layout_memory_budget_initialized
            and envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.get().lower() == "auto"
        )
        report = ResourceReport(
            limits=limits,
            free_bytes=self.available_bytes(),
            capture_min_bytes=cap_min << 20,
            reserve_bytes=reserve,
            graph_bytes=graph_bytes,
            refresh_budget=refresh,
            graph_tokens=_largest(
                runner.prefill_cuda_graph_runner,
                runner.eager_runner,
                "capture_num_tokens",
            ),
            graph_batch=_largest(
                runner.decode_cuda_graph_runner, runner.eager_runner, "capture_bs"
            ),
        )
        validate_report(report)
        return Snapshot(
            report=report,
            bindings=bindings,
            named_buffers=_named_buffers_signature(),
        )

    def available_bytes(self) -> int:
        import torch

        return int(torch.cuda.mem_get_info()[0])

    def after_rebuild(
        self,
        before: Snapshot,
        *,
        graph_changed: bool,
        restoring_prior_graph: bool = False,
    ) -> ResourceReport:
        if graph_changed:
            import torch
            from sglang.srt.model_executor.runner_utils.pool import (
                prewarm_graph_pool_borrow,
            )

            with torch.cuda.stream(self.scheduler.forward_stream):
                prewarm_graph_pool_borrow()
            torch.cuda.synchronize()
        after = self.snapshot()
        validate_snapshot(
            before,
            after,
            graph_changed=graph_changed,
            restoring_prior_graph=restoring_prior_graph,
        )
        return after.report

    def refresh(self, available_bytes: int) -> None:
        # Parent already aggregated min(free_bytes) across all ranks; avoid
        # launching a GPU collective that could deadlock on a rank-local failure.
        from sglang.srt.layers.moe.moe_runner.deep_gemm import (
            set_masked_standard_layout_memory_budget,
        )

        set_masked_standard_layout_memory_budget(available_bytes, all_rank=True)
