"""Per-model codec adapters. One file per model family; each declares the
handoff component set, sizing, valid-range rules and snapshot boundaries."""

from sglang.srt.disaggregation.codec.adapters.base import (
    ENTRY_POINT_GROUP,
    ComponentKind,
    ComponentSpec,
    FramePlan,
    MessagePlan,
    ModelCodecAdapter,
    capability_query,
    plan_chunk_frames,
    pool_payload_capacity,
    register_builtin_adapters,
    register_model_adapter,
    reset_adapter_registry_for_tests,
    resolve_model_adapter,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "ComponentKind",
    "capability_query",
    "ComponentSpec",
    "FramePlan",
    "MessagePlan",
    "ModelCodecAdapter",
    "plan_chunk_frames",
    "pool_payload_capacity",
    "register_builtin_adapters",
    "register_model_adapter",
    "reset_adapter_registry_for_tests",
    "resolve_model_adapter",
]
