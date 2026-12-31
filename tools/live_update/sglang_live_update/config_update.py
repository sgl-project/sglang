"""Configuration changes use the same exclusive writer and failure recovery as code."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from typing import Annotated, Literal

import msgspec

from sglang.srt.live_update.lifecycle import Level, ProcessRole, Stage
from sglang.srt.live_update.plan import Plan

_GRAPH_KEYS = {
    "cuda_graph_max_bs_decode",
    "cuda_graph_max_bs_prefill",
    "disable_decode_cuda_graph",
    "disable_prefill_cuda_graph",
}


class GraphPlan(Plan, frozen=True, kw_only=True):
    graph_settings: dict


def install_graph_settings(plan):
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
    from sglang.srt.runtime_context import get_context

    settings = dict(plan.graph_settings)
    settings["cuda_graph_config"] = msgspec.convert(
        settings["cuda_graph_config"], type=CudaGraphConfig
    )
    get_context().override("live_update.graph", **settings)


def _graph_plan(launch, resolved, effects):
    from sglang.srt.model_executor.cuda_graph_config import Backend

    # Stay inside the shape and backend envelope of the running workers.
    for phase in ("decode", "prefill"):
        new, old = resolved[phase], launch[phase]
        if new.backend != Backend.DISABLED and (
            old.backend != new.backend
            or not new.bs
            or not set(new.bs) <= set(old.bs or ())
        ):
            return None
    return GraphPlan(
        level=Level.MODEL_FORWARD,
        target_roles=(ProcessRole.RANK,),
        rerun=(Stage.GRAPHS,),
        rebuild_graphs=True,
        live_eligible=True,
        graph_settings=msgspec.to_builtins(dict(effects, cuda_graph_config=resolved)),
    )


_Positive = Annotated[int, msgspec.Meta(gt=0)]
_Ratio = Annotated[float, msgspec.Meta(gt=0, le=sys.float_info.max)]


class _Settings(msgspec.Struct, forbid_unknown_fields=True):
    disable_overlap_schedule: bool | None = None
    chunked_prefill_size: _Positive | None = None
    context_length: _Positive | None = None
    mem_fraction_static: Annotated[float, msgspec.Meta(gt=0, lt=1)] | None = None
    page_size: _Positive | None = None
    mamba_ssm_dtype: Literal["float32", "bfloat16", "float16"] | None = None
    max_running_requests: _Positive | None = None
    max_total_tokens: _Positive | None = None
    max_prefill_tokens: _Positive | None = None
    disable_radix_cache: bool | None = None
    attention_backend: Literal["flashinfer", "triton"] | None = None
    cuda_graph_max_bs_decode: _Positive | None = None
    cuda_graph_max_bs_prefill: _Positive | None = None
    disable_decode_cuda_graph: bool | None = None
    disable_prefill_cuda_graph: bool | None = None
    max_mamba_cache_size: _Positive | None = None
    mamba_full_memory_ratio: _Ratio | None = None
    mamba_track_interval: _Positive | None = None


class ConfigUpdate(msgspec.Struct, frozen=True):
    args: object
    values: dict
    effects: dict
    restart: bool
    graph_plan: GraphPlan | None = None

    def environment(self):
        from sglang.srt.environ import envs

        # The Mamba loader reads this process setting when a new worker starts.
        if "mamba_ssm_dtype" in self.values:
            return envs.SGLANG_MAMBA_SSM_DTYPE.override(self.values["mamba_ssm_dtype"])
        return nullcontext()

    def publish(self, tokenizer):
        tokenizer.record_config_updates("live_update.config", **self.effects)
        if "context_length" in self.values:
            tokenizer.model_config.context_len = self.values["context_length"]
            tokenizer.model_config.hf_config.context_len = self.values["context_length"]


def _restart_needed(host, config):
    from sglang.srt.arg_groups.overrides import resolution_result

    if config.keys() != {"chunked_prefill_size"}:
        return True
    size = config["chunked_prefill_size"]
    current = host.handles.server_args
    limit = resolution_result(current, "chunked_prefill_size")
    return (
        not limit
        or size > limit
        or resolution_result(current, "enable_dynamic_chunking")
        or size % host.tm.config_value("page_size") != 0
    )


def prepare(host, config, *, restart: bool | None, allow_graph=False):
    from sglang.srt.arg_groups.overrides import resolution_result

    msgspec.convert(config, type=_Settings)
    if not config or None in config.values():
        raise ValueError("Expected non-empty configuration with no null values")
    graph = allow_graph and restart is not True and config.keys() <= _GRAPH_KEYS
    warm = restart is True or _restart_needed(host, config)
    if warm and not graph and restart is False:
        raise ValueError("Settings require a worker restart")
    values = (host.active_config.values if host.active_config else {}) | config
    # Re-resolve from launch inputs so derived sizes follow cumulative changes.
    original = host.tm.server_args
    inputs = msgspec.structs.asdict(original)
    inputs["random_seed"] = host.tm.config_value("random_seed")
    args = type(original)(**(inputs | values))
    update = ConfigUpdate(args, values, dict(values), warm)
    with update.environment():
        args.resolve_once()
        args.check_server_args()
    for name, value in values.items():
        if resolution_result(args, name) != value:
            raise ValueError(f"Startup resolution overrides {name}")
    if warm:
        launch = host.handles.server_args
        previous = host.active_config.args if host.active_config else launch
        _check_effects(previous, update, config)
        if graph:
            delta = {
                k: v
                for k, v in update.effects.items()
                if v != resolution_result(previous, k)
            }
            if not delta:
                return None
            if delta.keys() <= _GRAPH_KEYS | {
                "cuda_graph_config",
                "torch_compile_max_bs",
            }:
                plan = _graph_plan(
                    resolution_result(launch, "cuda_graph_config"),
                    resolution_result(args, "cuda_graph_config"),
                    delta,
                )
                if plan is not None:
                    return msgspec.structs.replace(
                        update, restart=False, graph_plan=plan
                    )
            if restart is False:
                raise ValueError("Graph exceeds worker launch settings. Use restart")
    return update


def _check_effects(previous, update, requested):
    from sglang.srt.arg_groups.model_override_base import (
        attention_backends_of,
        resolving_view,
    )
    from sglang.srt.arg_groups.overrides import resolution_result
    from sglang.srt.model_executor.cuda_graph_config import Backend

    # Split backends, explicit shape lists and graph JSON take precedence over CLI shortcuts.
    resolved = resolving_view(update.args)
    if "attention_backend" in requested:
        if attention_backends_of(resolved) != (requested["attention_backend"],) * 2:
            raise ValueError("Split attention backends override attention_backend")
    graph = resolved.cuda_graph_config
    if graph is not None:
        for phase, cfg in (("decode", graph.decode), ("prefill", graph.prefill)):
            off = f"disable_{phase}_cuda_graph"
            limit = f"cuda_graph_max_bs_{phase}"
            disabled = cfg.backend == Backend.DISABLED
            if off in requested and requested[off] != disabled:
                raise ValueError(f"Graph backend overrides {off}")
            if limit in requested and (disabled or cfg.max_bs != requested[limit]):
                raise ValueError(
                    f"Graph disabled or resolved limit differs from {limit}"
                )

    # A whitelisted input can also change derived fields during startup resolution.
    derived = {"_max_running_requests_explicitly_set", "torch_compile_max_bs"}
    # Linear attention can select a different decoder when the SSM dtype changes.
    if (
        "mamba_ssm_dtype" in requested
        and previous.linear_attn_decode_backend is None
        and update.args.linear_attn_decode_backend is None
    ):
        derived.add("linear_attn_decode_backend")
    for name in type(previous).__struct_fields__:
        value = resolution_result(update.args, name)
        if value == resolution_result(previous, name):
            continue
        if name == "cuda_graph_config":
            if value.decode.backend not in (
                Backend.FULL,
                Backend.DISABLED,
            ) or value.prefill.backend not in (Backend.BREAKABLE, Backend.DISABLED):
                raise ValueError("Unsupported graph backend for worker restart")
        elif name not in _Settings.__struct_fields__ and name not in derived:
            raise ValueError(f"Resolution changed protected field {name}")
        if not name.startswith("_"):
            update.effects[name] = value


def apply_chunk(adapter, size):
    from sglang.srt.runtime_context import get_context

    scheduler = adapter.scheduler
    if not scheduler.chunked_prefill_size or scheduler.dynamic_chunk_sizer is not None:
        raise ValueError("Requires a fixed prefill budget")
    if size % scheduler.page_size:
        raise ValueError("Chunk is not aligned to the active page size")
    if not adapter.flush_cache():
        raise RuntimeError("Could not clear the prefix cache")
    get_context().override("live_update.config", chunked_prefill_size=size)
    scheduler.chunked_prefill_size = size
