# SPDX-License-Identifier: Apache-2.0
"""Resolution and validation for logical-page KV cache sharding."""

from __future__ import annotations

import logging
from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.model_config import (
    dsa_shared_kv_providers,
    get_dsa_index_kpool,
    get_dsa_index_kpool_compress,
    is_deepseek_dsa,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.device import get_device_memory_capacity

logger = logging.getLogger(__name__)

# GQA prefill attention backends that implement the logical-page KV-shard
# contract of layers/attention/kv_shard_hooks.py.
_KV_SHARD_PREFILL_BACKENDS = {"fa3"}
# Transfer backends whose prefill senders send only their own pages
# (filter_kv_indices_for_shard_rank) and pair destinations by position.
_KV_SHARD_TRANSFER_BACKENDS = {"mooncake", "nixl", "mori"}


def register_kv_shard_prefill_backend(name: str) -> None:
    """Admit an out-of-tree prefill attention backend for KV sharding."""
    _KV_SHARD_PREFILL_BACKENDS.add(name)


def register_kv_shard_transfer_backend(name: str) -> None:
    """Admit an out-of-tree disaggregation transfer backend for KV sharding."""
    _KV_SHARD_TRANSFER_BACKENDS.add(name)


# Built-in HiCache storage backends that use ownership-filtered unified keys.
KV_SHARD_NATIVE_STORAGE_BACKENDS = frozenset({"file", "mooncake"})
_KV_SHARD_STORAGE_BACKENDS: set[str] = set(KV_SHARD_NATIVE_STORAGE_BACKENDS)


def register_kv_shard_storage_backend(name: str) -> None:
    """Admit an out-of-tree HiCache storage backend for KV sharding."""
    _KV_SHARD_STORAGE_BACKENDS.add(name)


def kv_shard_storage_backend_supported(name: Optional[str]) -> bool:
    return name in _KV_SHARD_STORAGE_BACKENDS


def validate_kv_shard_attention_backend(server_args: Any, cfg: Any = None) -> None:
    cfg = cfg or resolving_view(server_args)
    if is_qwen_qsa(model_config_of(server_args).hf_config):
        # QwenSparseAttnBackend serves every full-attention layer whatever
        # --attention-backend says; it reads the prefix through the shard
        # scratch only on the CP-TP group sharing path.
        if not cfg.enable_cp_tp_group_sharing:
            raise ValueError(
                "KV sharding for compressed-QSA models (Qwen4-Exp) requires "
                "CP-TP group sharing: --enable-prefill-cp with --attn-cp-size "
                "equal to --tp-size."
            )
        if cfg.disaggregation_transfer_backend == "mori":
            # MoRI sends the request state from every prefill rank, not only
            # the rank-matched peer (CommonKVManager._is_request_peer).
            raise ValueError(
                "KV sharding for compressed-QSA models (Qwen4-Exp) does not "
                "support the mori transfer backend."
            )
        return
    prefill_backend, _ = attention_backends_of(resolved_view(server_args))
    if prefill_backend == "dsa":
        hf_config = model_config_of(server_args).hf_config
        if get_platform().is_hip:
            # Attention TP is the shard axis; the latent and indexer projections
            # are replicated across it.
            if cfg.attn_cp_size > 1 or cfg.pp_size != 1:
                raise ValueError(
                    "DSA KV sharding on ROCm shards across attention TP and "
                    "requires attn_cp_size 1 and PP1."
                )
            if cfg.page_size != 64:
                raise ValueError(
                    "DSA KV sharding on ROCm requires page size 64, which needs "
                    "aiter's preshuffle paged-MQA path (Triton>=3.5.0 or "
                    "AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1, and "
                    "SGLANG_DSA_HIP_DISABLE_PRESHUFFLE unset); "
                    f"got page size {cfg.page_size}."
                )
            dsa_backends = ("tilelang", "triton")
            transfer_backends = ("mori",)
        else:
            if (
                cfg.device != "cuda"
                or not cfg.enable_prefill_cp
                or cfg.attn_cp_size <= 1
                or cfg.cp_strategy != "interleave"
                or cfg.pp_size != 1
            ):
                raise ValueError(
                    "DSA KV sharding requires CUDA interleave prefill CP > 1 and PP1."
                )
            dsa_backends = ("trtllm",)
            transfer_backends = ("mooncake", "nixl")
        if (
            cfg.dsa_prefill_backend not in dsa_backends
            or cfg.dsa_decode_backend not in dsa_backends
            or cfg.kv_cache_dtype != "fp8_e4m3"
            or cfg.page_size != 64
        ):
            raise ValueError(
                f"DSA KV sharding requires {'/'.join(dsa_backends)} prefill/decode "
                "with fp8_e4m3 KV and page size 64."
            )
        if (
            cfg.disaggregation_transfer_backend not in transfer_backends
            or cfg.enable_dsa_cache_layer_split
            or get_dsa_index_kpool(hf_config) != 1
            or get_dsa_index_kpool_compress(hf_config)
        ):
            raise ValueError(
                f"DSA KV sharding requires {'/'.join(transfer_backends)}, "
                "uncompressed index_kpool=1 and no DSA cache layer splitting."
            )
        # Reader layers read their provider's latent KV, but the two-slot
        # prefix scratch only keeps the current and next layer resident.
        if dsa_shared_kv_providers(hf_config):
            raise ValueError(
                "DSA KV sharding does not support cross-layer KV sharing "
                "(kv_sharing_config with non-identity source layers)."
            )
        return
    if is_deepseek_dsa(model_config_of(server_args).hf_config):
        raise ValueError("DSA KV sharding requires the dsa attention backend.")
    if prefill_backend in _KV_SHARD_PREFILL_BACKENDS:
        return
    if prefill_backend not in ("trtllm_mla", "aiter"):
        raise ValueError(
            "--enable-kv-cache-sharding currently requires the fa3 prefill "
            "attention backend, or trtllm_mla / aiter for plain-TP MLA; "
            f"got {prefill_backend!r}."
        )
    if not use_mla_backend(server_args):
        raise ValueError(f"KV sharding with {prefill_backend} requires an MLA model.")
    if cfg.attn_cp_size > 1:
        raise ValueError(
            f"KV sharding with {prefill_backend} only supports plain-TP MLA "
            "(attn_cp_size must be 1)."
        )
    if prefill_backend == "trtllm_mla" and cfg.disable_chunked_prefix_cache:
        raise ValueError("KV sharding with trtllm_mla requires chunked prefix caching.")


def check_kv_shard_storage(
    *,
    storage_backend: str,
    host_memory_mode: str,
    key_scheme: str,
) -> None:
    """Validate KV-sharded storage at launch and at runtime attach."""
    if not kv_shard_storage_backend_supported(storage_backend):
        raise ValueError(
            f"HiCache storage backend {storage_backend!r} does not support KV sharding."
        )
    if storage_backend not in KV_SHARD_NATIVE_STORAGE_BACKENDS:
        return
    if host_memory_mode != "cache":
        raise ValueError(
            "--enable-kv-cache-sharding requires --hicache-host-memory-mode "
            "cache with a storage backend."
        )
    if key_scheme != "unified":
        raise ValueError(
            "--enable-kv-cache-sharding requires --hicache-storage-key-scheme "
            f"unified with the {storage_backend} storage backend."
        )


def handle_kv_cache_sharding(server_args: Any, gpu_mem: Optional[float] = None) -> None:
    """Validate KV sharding and declare its derived eager-prefill settings."""
    cfg = resolving_view(server_args)
    if not cfg.enable_kv_cache_sharding:
        return

    if gpu_mem is None:
        # `handle_gpu_memory_settings` resolves capacity internally now, so the
        # pipeline no longer threads it through. Only the chunk-size rounding
        # below reads it, and only when mem_fraction_static was left unset.
        gpu_mem = get_device_memory_capacity(cfg.device)

    if cfg.disaggregation_mode != "prefill":
        raise ValueError(
            "--enable-kv-cache-sharding is only supported on PD prefill "
            "workers: a rank's pool holds only its stripe of every cached "
            "page, which is incompatible with local decode."
        )
    if cfg.enable_pd_role_switch:
        raise ValueError(
            "--enable-kv-cache-sharding does not support --enable-pd-role-switch: "
            "the sharded pool and allocator cannot serve decode after a role switch."
        )
    if cfg.speculative_algorithm is not None:
        model_config = model_config_of(server_args)
        # PP1 is checked once by the DSA backend gate below.
        if (
            cfg.speculative_algorithm != "EAGLE"
            or model_config.hf_config.architectures[0] != "GlmMoeDsaForCausalLM"
            or model_config.num_nextn_predict_layers != 1
            or cfg.speculative_eagle_topk != 1
            or cfg.enable_multi_layer_eagle
        ):
            raise ValueError(
                "KV sharding supports speculative decoding only for GLM DSA "
                "single-layer NextN MTP with EAGLE and topk=1."
            )
    if cfg.dllm_algorithm is not None:
        raise ValueError(
            "--enable-kv-cache-sharding does not support diffusion language "
            "models: DLLM admission bypasses the shard-scratch budget and "
            "resolves out of PD-prefill mode."
        )
    if cfg.radix_cache_backend is not None:
        raise ValueError(
            "--enable-kv-cache-sharding requires the built-in "
            "UnifiedRadixCache with a rotation-aware UnifiedTreeCore and does "
            "not support "
            f"--radix-cache-backend={cfg.radix_cache_backend!r}."
        )
    if (
        cfg.enable_unified_cache_external_linker
        and cfg.unified_cache_external_linker_backend != "mooncake"
    ):
        raise ValueError(
            "--enable-kv-cache-sharding supports only the Mooncake external linker."
        )
    if cfg.enable_streaming_session:
        raise ValueError(
            "--enable-kv-cache-sharding does not support streaming sessions: "
            "their virtual nodes do not carry KV-shard rotation metadata."
        )
    if cfg.enable_session_radix_cache:
        raise ValueError(
            "--enable-kv-cache-sharding does not support session radix cache yet."
        )
    if cfg.enable_flexkv:
        raise ValueError(
            "--enable-kv-cache-sharding does not support --enable-flexkv: "
            "FlexKV load-back allocates through the stock flat allocator API."
        )
    if cfg.enable_unified_memory:
        raise ValueError(
            "--enable-kv-cache-sharding does not support --enable-unified-memory: "
            "the unified pool uses a different virtual-id allocator and layout."
        )
    if cfg.dcp_size > 1:
        raise ValueError(
            "--enable-kv-cache-sharding and decode context parallelism "
            "(--dcp-size) are mutually exclusive users of the widened "
            "allocator index space."
        )
    if cfg.enable_prefill_cp and cfg.attn_cp_size > 1 and cfg.cp_kv_layout is not None:
        raise ValueError(
            "--enable-kv-cache-sharding and --cp-kv-layout cannot be combined: "
            "each sets the KV cache layout across the prefill CP ranks."
        )
    storage_backend = cfg.hicache_storage_backend
    if cfg.enable_hierarchical_cache and storage_backend is not None:
        check_kv_shard_storage(
            storage_backend=storage_backend,
            host_memory_mode=cfg.hicache_host_memory_mode,
            key_scheme=cfg.hicache_storage_key_scheme,
        )
    if cfg.enable_hierarchical_cache and is_deepseek_dsa(
        model_config_of(server_args).hf_config
    ):
        if storage_backend in KV_SHARD_NATIVE_STORAGE_BACKENDS:
            raise ValueError(
                "--enable-kv-cache-sharding does not support "
                "--hicache-storage-backend for DSA models: sharded storage "
                "I/O covers only the KV host pool, not the indexer pool."
            )
        if cfg.hicache_host_memory_mode != "cache":
            raise ValueError("Sharded DSA HiCache requires host memory mode cache")
        if cfg.hicache_io_backend != "kernel" or cfg.hicache_mem_layout not in (
            "layer_first",
            "page_first",
        ):
            raise ValueError(
                "Sharded DSA HiCache requires kernel I/O with layer_first or page_first"
            )
    if cfg.enable_lmcache:
        raise ValueError(
            "--enable-kv-cache-sharding does not support --enable-lmcache."
        )
    if cfg.enable_hisparse:
        raise ValueError(
            "--enable-kv-cache-sharding does not support --enable-hisparse: "
            "HiSparse selects a non-sharded allocator and assumes each rank "
            "owns complete KV pages."
        )
    if cfg.disaggregation_enable_kv_checksum:
        raise ValueError(
            "--enable-kv-cache-sharding does not support "
            "--disaggregation-enable-kv-checksum: the checksum reads every "
            "logical page from the local (sharded) pool."
        )
    # The dynamic sizer only runs with pipeline parallelism. Its profiling
    # and predicted chunks can exceed the fixed shard-scratch capacity.
    if cfg.enable_dynamic_chunking and cfg.pp_size > 1:
        raise ValueError(
            "--enable-kv-cache-sharding does not support dynamic chunk sizing "
            "with pipeline parallelism: profiling and predicted chunks can "
            "exceed the fixed sharded scratch capacity. Disable "
            "--enable-dynamic-chunking."
        )
    if cfg.enable_two_batch_overlap:
        raise ValueError(
            "--enable-kv-cache-sharding does not support "
            "--enable-two-batch-overlap: the sharded pool's per-batch gather "
            "plan is a process-wide singleton, but TBO rebuilds attention "
            "metadata multiple times per extend forward and clobbers the plan."
        )

    model_config = model_config_of(server_args)
    if model_config.is_encoder_decoder:
        raise ValueError(
            "--enable-kv-cache-sharding does not support encoder-decoder "
            "models: cross-attention uses a separate encoder page table that "
            "is not part of the sharded gather plan."
        )
    if model_config.attention_chunk_size is not None:
        raise ValueError(
            "--enable-kv-cache-sharding does not support chunked/local-attention "
            "models yet: local-attention metadata is built from the page table "
            "before the scratch translation."
        )

    validate_kv_shard_attention_backend(server_args, cfg)
    if cfg.disaggregation_transfer_backend not in _KV_SHARD_TRANSFER_BACKENDS:
        raise ValueError(
            "--enable-kv-cache-sharding currently only supports the mooncake, "
            "nixl and mori transfer backends: they route sends through "
            "CommonKVSender._prepare_send_indices and pair destinations by "
            "fancy index. Got --disaggregation-transfer-backend "
            f"{cfg.disaggregation_transfer_backend!r}."
        )
    if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
        raise ValueError(
            "--enable-kv-cache-sharding is incompatible with "
            "SGLANG_DISAGG_STAGING_BUFFER (the staging path assumes "
            "contiguous send slices)."
        )

    if use_mla_backend(server_args):
        if cfg.attn_cp_size <= 1:
            if attn_dp_enabled_of(cfg):
                raise ValueError(
                    "--enable-kv-cache-sharding for MLA models without "
                    "prefill CP shards across attention-TP and requires plain "
                    "TP attention; set --attn-dp-size=1."
                )
            if cfg.tp_size <= 1:
                raise ValueError(
                    "--enable-kv-cache-sharding for MLA models without "
                    "prefill CP shards across attention-TP ranks and needs "
                    "tp_size > 1."
                )
    elif not cfg.enable_prefill_cp or cfg.attn_cp_size <= 1:
        raise ValueError(
            "--enable-kv-cache-sharding for GQA models shards across "
            "attention-CP ranks and requires --enable-prefill-cp with "
            "attn_cp_size > 1."
        )

    page_size = cfg.page_size if cfg.page_size is not None else 1
    if page_size <= 1:
        raise ValueError(
            "--enable-kv-cache-sharding requires a real page size "
            "(--page-size 64 recommended): the physical page is the P/D "
            "transfer descriptor and gather-copy unit; page_size=1 "
            "degenerates both into per-token operations."
        )
    chunk_size = cfg.chunked_prefill_size
    if chunk_size is None or chunk_size <= 0:
        raise ValueError(
            "--enable-kv-cache-sharding requires chunked prefill "
            "(--chunked-prefill-size > 0)."
        )

    declarations = {}
    # Chunk boundaries must stay on physical pages. Uneven ownership across
    # ranks is supported; only the prefix gather pads to a full-group span.
    if chunk_size % page_size != 0:
        rounded = (chunk_size + page_size - 1) // page_size * page_size
        declarations["chunked_prefill_size"] = rounded

        # The raw input, deliberately not the resolving view: the question is
        # whether the user pinned mem_fraction_static, and the resolved value
        # would answer yes for every run.
        raw_mem_fraction = (getattr(server_args, "_raw_input", None) or {}).get(
            "mem_fraction_static"
        )
        activation_delta_mb = 1.5 * (max(rounded, 2048) - max(chunk_size, 2048))
        if raw_mem_fraction is None and activation_delta_mb > 0:
            if not gpu_mem or cfg.mem_fraction_static is None:
                raise ValueError(
                    "Cannot safely auto-round --chunked-prefill-size for KV "
                    "sharding without a known device-memory capacity; pass a "
                    f"multiple of page_size ({page_size})."
                )
            corrected_mem_fraction = (
                float(cfg.mem_fraction_static) - activation_delta_mb / gpu_mem
            )
            if corrected_mem_fraction <= 0:
                raise ValueError(
                    "Auto-rounding --chunked-prefill-size for KV sharding "
                    "would consume all automatically reserved GPU memory; "
                    f"pass a smaller multiple of {page_size}."
                )
            declarations["mem_fraction_static"] = corrected_mem_fraction

        logger.warning(
            "Rounding --chunked-prefill-size up from %d to %d "
            "(a multiple of page_size = %d) for KV sharding.",
            chunk_size,
            rounded,
            page_size,
        )

    graph_config = cfg.cuda_graph_config
    if graph_config.prefill.backend != Backend.DISABLED:
        logger.warning(
            "Prefill CUDA graph (%s) is incompatible with "
            "--enable-kv-cache-sharding; disabling it.",
            cfg.cuda_graph_config.prefill.backend,
        )
        graph_config = with_phase(graph_config, Phase.PREFILL, backend=Backend.DISABLED)
    if cfg.speculative_algorithm is not None:
        # P-side draft-extend uses the request's shard plan; ordinary speculative
        # graph capture has neither that plan nor logical-page allocations.
        graph_config = with_phase(graph_config, Phase.DECODE, backend=Backend.DISABLED)
    if graph_config != cfg.cuda_graph_config:
        declarations["cuda_graph_config"] = graph_config

    if declarations:
        declare_resolution(
            server_args,
            "handle_kv_cache_sharding",
            **declarations,
        )
