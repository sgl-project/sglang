"""Opt-in GLM-5.3 MXFP4 admission; all other main routes stay unchanged."""

from __future__ import annotations

from typing import Any

import msgspec

from sglang.srt.arg_groups.overrides import (
    attention_backends_of,
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform


def _mxfp4_model_architecture(architecture):
    return (
        "GlmMoeDsaForCausalLM"
        if architecture == "GlmMoeDsaForCausalLMNextN"
        else architecture
    )


def _mxfp4_runtime_features(
    architecture, speculative_algorithm=None, *, enable_hierarchical_cache=False
):
    if architecture != "GlmMoeDsaForCausalLM":
        return frozenset()
    if speculative_algorithm == "EAGLE":
        return (
            _GLM53_MXFP4_EAGLE_HICACHE_FEATURES
            if enable_hierarchical_cache
            else _GLM53_MXFP4_EAGLE_FEATURES
        )
    return (
        _GLM53_MXFP4_HICACHE_FEATURES
        if enable_hierarchical_cache
        else _GLM53_MXFP4_FEATURES
    )


def _mxfp4_cache_layout(architecture):
    if architecture != "GlmMoeDsaForCausalLM":
        raise ValueError("unsupported GLM-5.3 MXFP4 architecture")
    return _GLM53_MXFP4_LAYOUT


def _mxfp4_runtime_violations(cfg, model_architecture=None):
    violations = []
    if cfg.disable_cuda_graph:
        violations.append("global graph disable")
    graph = cfg.cuda_graph_config
    if graph.decode.backend != "full" or graph.prefill.backend != "disabled":
        violations.append("requires full decode graph and disabled prefill graph")
    algorithm = _mxfp4_speculative_algorithm(cfg)
    if algorithm not in (None, "EAGLE"):
        violations.append("unsupported speculative algorithm")
    if cfg.dcp_size != 1 or cfg.attn_cp_size != 1 or cfg.enable_prefill_cp:
        violations.append("context parallelism")
    if cfg.disaggregation_mode != "null":
        violations.append("disaggregation")
    if attn_dp_enabled_of(cfg):
        violations.append("DP attention")
    if cfg.pp_size != 1:
        violations.append("pipeline parallelism")
    if cfg.hicache_storage_backend not in (None, "nixl"):
        # Only NIXL has been validated with 400-byte MXFP4 host pages.
        violations.append(f"HiCache L3 backend {cfg.hicache_storage_backend}")
    for flag in (
        "enable_torch_compile",
        "enable_mixed_chunk",
        "enable_lmcache",
        "enable_unified_cache_external_linker",
        "enable_flexkv",
        "enable_memory_saver",
        "enable_unified_memory",
        "enable_hisparse",
        "enable_page_major_kv_layout",
        "enable_kv_cache_sharding",
    ):
        if getattr(cfg, flag):
            violations.append(flag)
    if cfg.radix_cache_backend == "flexkv":
        violations.append("FlexKV")
    return tuple(violations)


def _reject_mxfp4_without_a_model(cfg) -> None:
    if cfg.kv_cache_dtype == "mxfp4_ds_mla" and cfg.model_path.lower() in (
        "none",
        "dummy",
    ):
        raise ValueError(
            "mxfp4 requires a resolved GLM-5.3 model and gfx950 DSA capability"
        )


def handle_pre_model_mxfp4_compatibility(server_args):
    _reject_mxfp4_without_a_model(resolving_view(server_args))


def handle_mxfp4_kv_cache_compatibility(server_args):
    cfg = resolving_view(server_args)
    if cfg.kv_cache_dtype != "mxfp4_ds_mla":
        return
    _reject_mxfp4_without_a_model(cfg)
    if cfg.speculative_draft_kv_cache_dtype is not None:
        raise ValueError(
            "--speculative-draft-kv-cache-dtype must not be set with MXFP4: the GLM-5.3 "
            "EAGLE draft cache always uses --kv-cache-dtype so target and draft share the "
            "mxfp4_ds_mla row layout; remove the flag"
        )
    try:
        capability = _mxfp4_capability_of(server_args, role="target")
    except (AttributeError, IndexError, TypeError):
        capability = None
    if capability is None:
        raise ValueError(
            "mxfp4 has no GLM-5.3 DSA/gfx950 capability entry; no dtype/backend fallback is allowed"
        )


class MXFP4KVCacheCapability(msgspec.Struct, frozen=True):
    """The complete contract an MXFP4 runtime path must validate."""

    model_architecture: str
    role: str
    prefill_backend: str
    decode_backend: str
    dsa_prefill_backend: str | None
    dsa_decode_backend: str | None
    gpu_architecture: str
    runtime_features: frozenset[str]
    page_size: int
    head_dim: int
    kv_row_width: int
    cache_layout: str
    speculative_algorithm: str | None = None


# One 400-byte row per token: E2M1 NoPE, E8M0 block32 scales, BF16 RoPE.
_GLM53_MXFP4_LAYOUT = "mxfp4_ds_mla"

_GLM53_MXFP4_FEATURES = frozenset(
    {"eager_plain_decode", "eager_plain_extend", "graph_plain_decode"}
)

_GLM53_MXFP4_EAGLE_FEATURES = _GLM53_MXFP4_FEATURES | frozenset(
    {"eagle_target_verify", "eagle_draft_extend_v2"}
)

_GLM53_MXFP4_EAGLE_HICACHE_FEATURES = _GLM53_MXFP4_EAGLE_FEATURES | frozenset(
    {"hicache_packed_mtp"}
)

# Target-only HiCache: the MLA host pool without draft layers.
_GLM53_MXFP4_HICACHE_FEATURES = _GLM53_MXFP4_FEATURES | frozenset({"hicache_target"})

_GLM53_EAGLE_DRAFT_ARCHITECTURE = "GlmMoeDsaForCausalLMNextN"


def _mxfp4_gpu_architecture() -> str:
    """Return the only hardware recipe accepted by the MXFP4 HIP kernels."""
    if not get_platform().is_hip:
        return "unsupported"
    import torch

    architecture = torch.cuda.get_device_properties(0).gcnArchName
    return (
        "gfx950" if architecture.split(":", 1)[0].lower() == "gfx950" else "unsupported"
    )


def _mxfp4_speculative_algorithm(cfg: Any) -> str | None:
    """Canonical upper-case speculative algorithm, or None when disabled."""
    algorithm = cfg.speculative_algorithm
    if isinstance(algorithm, str):
        return algorithm.upper()
    return None


def _mxfp4_dsa_implementations(
    model_architecture: str, cfg: Any
) -> tuple[str | None, str | None]:
    """Return the resolved DSA implementations relevant to the MXFP4 KV layout.

    On HIP the DSA resolver defaults omitted sub-backends to TileLang, so the
    GLM row matches only when both explicitly select mxfp4_sparse_mla.
    """
    if model_architecture == "GlmMoeDsaForCausalLM":
        return cfg.dsa_prefill_backend, cfg.dsa_decode_backend
    return None, None


def _mxfp4_kv_row_width(model_architecture: str, model_config: Any) -> int | None:
    """Bytes per stored KV row, independent of the model QK head."""
    if model_architecture != "GlmMoeDsaForCausalLM":
        return model_config.head_dim

    kv_lora_rank = model_config.kv_lora_rank
    qk_rope_head_dim = model_config.qk_rope_head_dim
    if (
        type(kv_lora_rank) is not int
        or type(qk_rope_head_dim) is not int
        or kv_lora_rank != 512
        or qk_rope_head_dim != 64
    ):
        return None
    # 512 E2M1 values (256 B) + 16 E8M0 scales (16 B) + 64 BF16 RoPE values (128 B).
    return kv_lora_rank // 2 + kv_lora_rank // 32 + qk_rope_head_dim * 2


def _mxfp4_capability_of(
    server_args: Any, *, role: str = "target"
) -> MXFP4KVCacheCapability | None:
    """The capability-matrix entry this resolved runtime activates, else None.

    Each matrix field must equal a concrete resolved value; a None left for a
    later resolution pass fails closed instead of matching a wildcard.
    """
    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config
    hf_archs = hf_config.architectures
    model_architecture = _mxfp4_model_architecture(hf_archs[0] if hf_archs else None)
    if hf_archs and model_architecture not in ("GlmMoeDsaForCausalLM",):
        raise ValueError(f"unsupported MXFP4 model architecture: {model_architecture}")
    if _mxfp4_runtime_violations(cfg, model_architecture):
        return None
    if not hf_archs:
        return None
    # HF configs only define learnable_sink for models that have it.
    if getattr(hf_config, "learnable_sink", False):
        return None
    prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
    model_architecture = _mxfp4_model_architecture(hf_archs[0])
    speculative_algorithm = _mxfp4_speculative_algorithm(cfg)
    dsa_prefill_backend, dsa_decode_backend = _mxfp4_dsa_implementations(
        model_architecture, cfg
    )
    candidate = MXFP4KVCacheCapability(
        model_architecture=model_architecture,
        role=role,
        prefill_backend=prefill_backend,
        decode_backend=decode_backend,
        dsa_prefill_backend=dsa_prefill_backend,
        dsa_decode_backend=dsa_decode_backend,
        gpu_architecture=_mxfp4_gpu_architecture(),
        runtime_features=_mxfp4_runtime_features(
            model_architecture,
            speculative_algorithm,
            enable_hierarchical_cache=cfg.enable_hierarchical_cache,
        ),
        page_size=cfg.page_size,
        head_dim=model_config.head_dim,
        kv_row_width=_mxfp4_kv_row_width(model_architecture, model_config),
        cache_layout=_mxfp4_cache_layout(model_architecture),
        speculative_algorithm=speculative_algorithm,
    )
    return candidate if candidate in MXFP4_KV_CACHE_CAPABILITY_MATRIX else None


def _glm53_capability(role, runtime_features, page_size, speculative_algorithm=None):
    return MXFP4KVCacheCapability(
        model_architecture="GlmMoeDsaForCausalLM",
        role=role,
        prefill_backend="dsa",
        decode_backend="dsa",
        dsa_prefill_backend="mxfp4_sparse_mla",
        dsa_decode_backend="mxfp4_sparse_mla",
        gpu_architecture="gfx950",
        runtime_features=runtime_features,
        page_size=page_size,
        head_dim=256,
        kv_row_width=400,
        cache_layout=_GLM53_MXFP4_LAYOUT,
        speculative_algorithm=speculative_algorithm,
    )


MXFP4_KV_CACHE_CAPABILITY_MATRIX: frozenset[MXFP4KVCacheCapability] = frozenset(
    {
        _glm53_capability("target", _GLM53_MXFP4_FEATURES, 1),
        _glm53_capability("target", _GLM53_MXFP4_FEATURES, 64),
        _glm53_capability("target", _GLM53_MXFP4_HICACHE_FEATURES, 64),
        *(
            _glm53_capability(role, features, 64, "EAGLE")
            for role in ("target", "draft")
            for features in (
                _GLM53_MXFP4_EAGLE_FEATURES,
                _GLM53_MXFP4_EAGLE_HICACHE_FEATURES,
            )
        ),
    }
)
