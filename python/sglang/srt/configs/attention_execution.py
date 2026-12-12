from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


def attention_dcp_size(
    *,
    backend: str,
    model_config: ModelConfig,
    dcp_size: int,
    is_draft_worker: bool,
    is_dspark: bool,
    is_hip: bool,
) -> int:
    """Execution width, shared by attention construction and KV planning."""
    if backend == "triton":
        return 1 if is_hip and is_draft_worker and is_dspark else dcp_size

    from sglang.srt.configs.model_config import AttentionArch, mla_attention_dcp_size

    if model_config.attention_arch == AttentionArch.MLA:
        return mla_attention_dcp_size(
            model_config.hf_config, dcp_size=dcp_size, is_nextn=is_draft_worker
        )
    return 1


def backend_supports_dcp_decode(
    backend: str,
    model_config: ModelConfig,
    *,
    dcp_size: int,
    is_draft_worker: bool = False,
    is_dspark: bool = False,
    is_hip: bool = False,
) -> bool:
    """Whether ``backend`` runs DCP decode at width > 1 for this model.

    Single source of truth shared by the startup guard
    (arg_groups.attention_hook), the unified-memory DCP allow-list
    (arg_groups.kv_cache_hook) and the execution-width planner above. It is
    defined as ``attention_dcp_size(...) > 1`` so the three can never disagree:
    a backend that returns False here executes decode at width 1 while the KV
    pool/allocator would still widen to ``dcp_size`` logical ids per stored row
    (mem_cache.kv_cache_configurator.logical_token_capacity reads
    ``get_parallel().attn_dcp_size``), so it reads wrong/uninitialized rows and
    emits silently wrong output. On CUDA the only non-MLA backend that
    implements DCP decode is ``triton``; MLA models carry DCP through the arch
    path. Platforms with their own DCP contract (XPU/NPU/ROCm aiter) are gated
    by their own validation, not this predicate.
    """
    return (
        attention_dcp_size(
            backend=backend,
            model_config=model_config,
            dcp_size=dcp_size,
            is_draft_worker=is_draft_worker,
            is_dspark=is_dspark,
            is_hip=is_hip,
        )
        > 1
    )
