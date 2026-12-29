"""Configuration changes use the same exclusive writer and failure recovery as code."""

from __future__ import annotations

from typing import Annotated, Literal

import msgspec

_Positive = Annotated[int, msgspec.Meta(gt=0)]


class _Settings(msgspec.Struct, forbid_unknown_fields=True):
    disable_overlap_schedule: bool | None = None
    chunked_prefill_size: _Positive | None = None
    context_length: _Positive | None = None
    mem_fraction_static: Annotated[float, msgspec.Meta(gt=0, lt=1)] | None = None
    page_size: _Positive | None = None
    mamba_ssm_dtype: Literal["float32", "bfloat16", "float16"] | None = None


class ConfigUpdate(msgspec.Struct, frozen=True):
    args: object
    values: dict

    def publish(self, tokenizer):
        tokenizer.record_config_updates("live_update.config", **self.values)
        if "context_length" in self.values:
            tokenizer.model_config.context_len = self.values["context_length"]
            tokenizer.model_config.hf_config.context_len = self.values["context_length"]


def prepare(host, config, *, restart):
    from sglang.srt.arg_groups.overrides import resolution_result

    msgspec.convert(config, type=_Settings)
    if not config or None in config.values():
        raise ValueError("Expected non-empty configuration with no null values")
    if not restart:
        if config.keys() != {"chunked_prefill_size"}:
            raise ValueError("Only chunked_prefill_size supports a live commit")
        limit = resolution_result(host.handles.server_args, "chunked_prefill_size")
        if config["chunked_prefill_size"] % host.tm.config_value("page_size"):
            raise ValueError("Chunk must be aligned to the current page size")
        if not limit or config["chunked_prefill_size"] > limit:
            raise ValueError("Chunk exceeds the worker allocation. Use phase=restart")
    values = (host.active_config.values if host.active_config else {}) | config
    # Re-resolve from launch inputs so derived sizes follow cumulative changes.
    original = host.tm.server_args
    inputs = msgspec.structs.asdict(original)
    inputs["random_seed"] = host.tm.config_value("random_seed")
    args = type(original)(**(inputs | values))
    args.resolve_once()
    args.check_server_args()
    for name, value in values.items():
        if resolution_result(args, name) != value:
            raise ValueError(f"Startup resolution overrides {name}")
    return ConfigUpdate(args, values)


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
