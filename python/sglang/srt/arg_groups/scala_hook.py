# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA-specific server argument policy.

This module owns SCALA's startup contract. The resolution pipeline in
``sglang.srt.arg_groups`` owns parsing and the general resolution order; it
delegates SCALA validation and CUDA-graph configuration through the narrow
lifecycle functions below.

The record is sealed while resolution runs: every read goes through the
resolving view, so a check sees what earlier steps declared and not only the
operator's input, and every decision is a declaration.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.utils.device import is_cuda

logger = logging.getLogger(__name__)

_ScalaModel = Literal["qwen3_dense", "qwen38_27b", "kimi_linear_48b", "kimi_k3"]
_QWEN3_DENSE = "qwen3_dense"
_QWEN38_27B = "qwen38_27b"
_KIMI_LINEAR_48B = "kimi_linear_48b"
_KIMI_K3 = "kimi_k3"

# The name sglang.srt.scala.tree_cache registers its prefix cache under. Kept
# as a literal: the launcher resolves arguments without loading the cache.
_SCALA_RADIX_BACKEND = "scala"


def scala_prefill_bucket_gaps(
    buckets: list[int], *, max_tokens: int
) -> list[tuple[int, int]]:
    """Return extend sizes with no captured bucket within twice their size."""
    gaps: list[tuple[int, int]] = []
    previous = 0
    for bucket in sorted(buckets):
        low, high = previous + 1, min((bucket - 1) // 2, max_tokens)
        if low <= high:
            gaps.append((low, high))
        previous = bucket
        if bucket >= max_tokens:
            break
    return gaps


def _prefill_capture_tokens(cfg, chunked_prefill_size: int) -> int:
    """The prefill batch size the capture range has to reach."""
    if chunked_prefill_size > 0:
        return chunked_prefill_size
    # Without chunking, batches of several requests stay below the input cap;
    # admission checks a longer singleton against the actual captured buckets.
    return cfg.max_prefill_tokens


def check_scala_prefill_capture(
    *, chunked_prefill_size: int, capture_tokens: int, prefill_bs: Optional[list[int]]
) -> None:
    """Fail when prefill cannot replay through the configured CUDA graphs."""
    buckets = sorted(prefill_bs or ())
    top = buckets[-1] if buckets else 0
    if chunked_prefill_size > 0 and top < capture_tokens:
        raise ValueError(
            "SCALA needs prefill CUDA graphs up to --chunked-prefill-size "
            f"({chunked_prefill_size}); the prefill capture configuration stops at "
            f"{top}. Drop --cuda-graph-bs-prefill / --cuda-graph-max-bs-prefill so "
            "SCALA sizes the capture range from the chunk, or extend it to the chunk"
        )
    if top < capture_tokens:
        raise ValueError(
            "SCALA with chunked prefill disabled (--chunked-prefill-size "
            f"{chunked_prefill_size}) needs prefill CUDA graphs up to "
            f"--max-prefill-tokens ({capture_tokens}); the prefill capture "
            f"configuration stops at {top}. Drop --cuda-graph-bs-prefill / "
            "--cuda-graph-max-bs-prefill so SCALA sizes the capture range, extend "
            "it to --max-prefill-tokens, or set a positive --chunked-prefill-size"
        )
    gaps = scala_prefill_bucket_gaps(buckets, max_tokens=capture_tokens)
    if gaps:
        logger.warning(
            "SCALA prefill CUDA graphs %s leave %d extend-size range(s) without a "
            "bucket within the 2x padding limit (first: %d..%d tokens); SCALA has no "
            "eager prefill fallback, so admission may reject such requests.",
            buckets,
            len(gaps),
            gaps[0][0],
            gaps[0][1],
        )


def _validate_model(cfg) -> _ScalaModel:
    """Validate and identify the model-specific SCALA contract."""
    from sglang.srt.scala.kimi import (
        check_kimi_linear_48b_config,
        is_kimi_linear_48b_architecture,
    )
    from sglang.srt.scala.kimi_k3 import (
        check_kimi_k3_config,
        is_kimi_k3_architecture,
    )
    from sglang.srt.scala.qwen import is_qwen3_dense_architecture
    from sglang.srt.scala.qwen38 import (
        check_qwen38_27b_config,
        is_qwen38_27b_architecture,
    )

    hf_config = model_config_of(cfg).hf_config
    if is_kimi_linear_48b_architecture(hf_config):
        check_kimi_linear_48b_config(hf_config)
        return _KIMI_LINEAR_48B
    if is_kimi_k3_architecture(hf_config):
        check_kimi_k3_config(hf_config)
        return _KIMI_K3
    if is_qwen38_27b_architecture(hf_config):
        check_qwen38_27b_config(hf_config)
        return _QWEN38_27B
    if is_qwen3_dense_architecture(hf_config):
        return _QWEN3_DENSE
    raise ValueError(
        "SCALA supports only Qwen3 dense, Qwen3.8-27B, and Kimi models "
        "(Kimi-Linear-48B or Kimi K3)"
    )


def _validate_model_layer(cfg) -> Optional[_ScalaModel]:
    """Validate model topology and model-specific residency selection."""
    if cfg.scala_resident_layers is None:
        return _validate_model(cfg) if cfg.enable_scala else None
    from sglang.srt.scala.kimi import (
        KIMI_LINEAR_48B_KDA_LAYER_IDS,
        KIMI_LINEAR_48B_MLA_LAYER_IDS,
        kda_resident_layer_ids,
    )
    from sglang.srt.scala.kimi_k3 import (
        KIMI_K3_KDA_LAYER_IDS,
        KIMI_K3_MLA_LAYER_IDS,
        kimi_k3_resident_layer_ids,
    )

    selection = f"--scala-resident-layers {cfg.scala_resident_layers}"
    supported = (
        "only Kimi Linear 48B-A3B global IDs (KDA "
        f"{KIMI_LINEAR_48B_KDA_LAYER_IDS}, MLA {KIMI_LINEAR_48B_MLA_LAYER_IDS}) or "
        f"Kimi K3 global IDs (KDA {KIMI_K3_KDA_LAYER_IDS}, MLA "
        f"{KIMI_K3_MLA_LAYER_IDS}) are supported"
    )
    if not cfg.enable_scala:
        raise ValueError(f"{selection} requires --enable-scala; {supported}.")
    try:
        model = _validate_model(cfg)
    except ValueError as error:
        raise ValueError(f"{selection}: {error}; {supported}.") from error
    hf_config = model_config_of(cfg).hf_config
    if model == _KIMI_LINEAR_48B:
        kda_resident_layer_ids(cfg.scala_resident_layers)
    elif model == _KIMI_K3:
        kimi_k3_resident_layer_ids(cfg.scala_resident_layers)
    else:
        raise ValueError(
            f"{selection} is unsupported for model type {hf_config.model_type!r}; "
            f"{supported}. Omit this option for other models."
        )
    if cfg.enable_linear_replayssm or cfg.enable_linear_replayssm_spec:
        raise ValueError(
            f"{selection} does not support --enable-linear-replayssm or "
            f"--enable-linear-replayssm-spec; {supported} "
            "with native KDA checkpoints (without ReplaySSM)."
        )
    if (
        cfg.speculative_num_draft_tokens is not None
        or cfg.speculative_eagle_topk is not None
    ):
        raise ValueError(
            f"{selection} does not support speculative KDA state; remove "
            "--speculative-num-draft-tokens and --speculative-eagle-topk; "
            f"{supported}."
        )
    return model


def validate_scala_resident_layers(server_args) -> None:
    """Compatibility entry point for validating only an explicit selection."""
    cfg = resolving_view(server_args)
    if cfg.scala_resident_layers is not None:
        _validate_model_layer(cfg)


def _validate_parallelism(cfg, model: _ScalaModel, *, attn_cp_size: int) -> None:
    """Validate every supported parallelism axis in one layer."""
    if model == _KIMI_LINEAR_48B:
        from sglang.srt.scala.kimi import check_kimi_linear_48b_parallelism

        check_kimi_linear_48b_parallelism(
            model_config_of(cfg).hf_config,
            tp_size=cfg.tp_size,
            dcp_size=cfg.dcp_size,
        )
    elif model == _KIMI_K3:
        from sglang.srt.scala.kimi_k3 import check_kimi_k3_parallelism

        check_kimi_k3_parallelism(
            model_config_of(cfg).hf_config,
            tp_size=cfg.tp_size,
            dcp_size=cfg.dcp_size,
        )
    elif cfg.tp_size != 1:
        name = "Qwen3.8-27B" if model == _QWEN38_27B else "Qwen3 dense"
        raise ValueError(f"SCALA {name} requires TP1")

    if cfg.pp_size != 1:
        raise ValueError("SCALA requires PP1")
    if model not in (_KIMI_LINEAR_48B, _KIMI_K3) and cfg.dcp_size != 1:
        raise ValueError("SCALA requires decode context parallel size 1")
    if attn_cp_size != 1 or cfg.enable_prefill_cp:
        raise ValueError("SCALA does not support context parallelism")


def _validate_initial_runtime(cfg) -> None:
    """Validate constraints needed before configuring CUDA graphs."""
    if not is_cuda():
        raise ValueError("SCALA requires NVIDIA CUDA")
    if cfg.kv_cache_dtype not in (
        "auto",
        "bf16",
        "bfloat16",
        "fp8_e4m3",
        "fp8_e5m2",
        "fp4_mx_block16",
    ):
        raise ValueError("SCALA requires BF16, FP8 or FP4-MX KV")
    if cfg.page_size == 1:
        raise ValueError("SCALA requires the paged KV allocator")
    if cfg.speculative_algorithm is not None:
        raise ValueError("SCALA does not support speculative decoding")
    # Checked here: the SCALA declaration then replaces the operator's choice.
    if cfg.radix_cache_backend not in (None, _SCALA_RADIX_BACKEND):
        raise ValueError(
            "SCALA requires its own prefix-cache backend; remove "
            f"--radix-cache-backend {cfg.radix_cache_backend}"
        )


def _generated_prefill_buckets(max_bs: int) -> list[int]:
    # The native grid may end below the largest batch SCALA has to replay.
    buckets = generate_prefill_cuda_graph_batch_sizes(max_bs)
    if max_bs > 0 and (not buckets or buckets[-1] != max_bs):
        buckets.append(max_bs)
    return buckets


def _configure_cuda_graph(server_args, cfg, model: _ScalaModel) -> None:
    """Declare the graph defaults required by SCALA's transfer lifecycle."""
    locked = server_args._cuda_graph_config_locked
    declared = {
        "disable_cuda_graph_padding": True,
        "radix_cache_backend": _SCALA_RADIX_BACKEND,
    }
    # One transfer program has exactly one state cycle per real decode unit.
    # Leave the unused PD phase to the native role resolver.
    graph = cfg.cuda_graph_config
    if cfg.disaggregation_mode != "prefill":
        graph = with_phase(graph, Phase.DECODE, backend=Backend.FULL)
        locked.add((Phase.DECODE, "backend"))
        if cfg.max_running_requests is not None:
            decode_max_bs = cfg.max_running_requests
            graph = with_phase(
                graph,
                Phase.DECODE,
                max_bs=decode_max_bs,
                bs=list(range(1, decode_max_bs + 1)),
            )
            locked.update({(Phase.DECODE, "max_bs"), (Phase.DECODE, "bs")})
    serves_prefill = cfg.disaggregation_mode != "decode"
    eager_dcp_prefill = model in (_KIMI_LINEAR_48B, _KIMI_K3) and cfg.dcp_size > 1
    if serves_prefill and eager_dcp_prefill:
        # Native SGLang's eager extend path builds live DCP metadata. Its
        # prefill graph capture still uses a dummy batch without that metadata.
        graph = with_phase(graph, Phase.PREFILL, backend=Backend.DISABLED)
        locked.add((Phase.PREFILL, "backend"))
    elif serves_prefill and not cfg.disable_prefill_cuda_graph:
        graph = with_phase(graph, Phase.PREFILL, backend=Backend.BREAKABLE)
        locked.add((Phase.PREFILL, "backend"))
    chunked_prefill_size = cfg.chunked_prefill_size
    if chunked_prefill_size is None:
        chunked_prefill_size = 4096
        declared["chunked_prefill_size"] = chunked_prefill_size
    if serves_prefill and not eager_dcp_prefill:
        if (Phase.PREFILL, "max_bs") not in locked:
            prefill_max_bs = max(
                graph.prefill.max_bs or 0,
                _prefill_capture_tokens(cfg, chunked_prefill_size),
            )
            graph = with_phase(graph, Phase.PREFILL, max_bs=prefill_max_bs)
        # A locked maximum still needs buckets before generic memory sizing.
        if (Phase.PREFILL, "bs") not in locked and graph.prefill.max_bs is not None:
            graph = with_phase(
                graph,
                Phase.PREFILL,
                bs=_generated_prefill_buckets(graph.prefill.max_bs),
            )
    if (
        cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_decode_retraction_backup is None
    ):
        # Left unset, the backup resolves from the pool class at build time,
        # and a dense SCALA pool would get a host pool over its aliased arenas.
        declared["disaggregation_decode_retraction_backup"] = "cpu_tensor"
    declare_resolution(
        server_args,
        "configure_scala_cuda_graph",
        cuda_graph_config=graph,
        **declared,
    )


def configure_scala_cuda_graph(server_args) -> None:
    """Validate the initial contract, then configure SCALA CUDA graphs."""
    cfg = resolving_view(server_args)
    model = _validate_model_layer(cfg)
    if model is None:
        return
    _validate_parallelism(cfg, model, attn_cp_size=cfg.attn_cp_size)
    _validate_initial_runtime(cfg)
    _configure_cuda_graph(server_args, cfg, model)


def apply_scala_prefill_buckets(server_args) -> None:
    """Materialize SCALA prefill buckets and always cover two-token extends."""
    cfg = resolving_view(server_args)
    if not cfg.enable_scala:
        return
    prefill = cfg.cuda_graph_config.prefill
    if prefill.backend == Backend.DISABLED:
        return
    buckets = prefill.bs
    if buckets is None and prefill.max_bs is not None:
        buckets = _generated_prefill_buckets(prefill.max_bs)
    if buckets is not None and 2 not in buckets:
        buckets = sorted(set(buckets) | {2})
    if buckets is not prefill.bs:
        declare_resolution(
            server_args,
            "apply_scala_prefill_buckets",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, bs=buckets
            ),
        )


def _validate_model_features(cfg, model: _ScalaModel) -> None:
    """Validate final options whose meaning is model-specific."""
    if model not in (_KIMI_LINEAR_48B, _KIMI_K3, _QWEN38_27B):
        return
    if not cfg.disable_radix_cache:
        if cfg.mamba_radix_cache_strategy != "extra_buffer":
            raise ValueError(
                "SCALA hybrid models with the radix cache require "
                "--mamba-radix-cache-strategy extra_buffer"
            )
        if cfg.enable_hierarchical_cache:
            raise ValueError(
                "SCALA hybrid models do not support hierarchical Mamba caching"
            )
    if cfg.enable_int8_mamba_checkpoint:
        raise ValueError("SCALA hybrid models do not support int8 Mamba checkpoints")


def _validate_pd_configuration(cfg) -> None:
    """Fail closed on canonical PD placement and lifetime restrictions."""
    if cfg.disaggregation_mode == "null":
        return
    from sglang.srt.environ import envs

    if cfg.disaggregation_transfer_backend != "nixl":
        raise ValueError("SCALA PD requires the NIXL transfer backend")
    if cfg.scala_resident_layers:
        raise ValueError("SCALA PD requires fully streamed state (no resident layers)")
    if cfg.kv_cache_dtype == "fp4_mx_block16":
        raise ValueError("SCALA PD does not support FP4 KV transfer")
    if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
        raise ValueError("SCALA PD does not support HBM transfer staging")
    if cfg.disaggregation_enable_kv_checksum:
        # The checksum reads device rows, which are arena rows under SCALA.
        raise ValueError("SCALA PD does not support KV checksums")
    if cfg.disaggregation_mode == "decode" and not cfg.disable_radix_cache:
        raise ValueError("SCALA PD decode does not yet support the radix cache")
    if (
        cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_decode_retraction_backup == "host_pool"
    ):
        raise ValueError("SCALA PD decode retraction requires the CPU tensor backend")
    if cfg.disaggregation_decode_enable_offload_kvcache:
        # Offload builds a host pool and a HiCache controller over the arenas.
        raise ValueError("SCALA PD decode does not support KV cache offload")


def _validate_unsupported_features(cfg) -> None:
    """Reject upstream features that no SCALA mechanism can serve."""
    # The resolved value: an omitted --page-size becomes 1 on CUDA.
    if cfg.page_size == 1:
        raise ValueError("SCALA requires the paged KV allocator")
    if cfg.enable_unified_memory:
        raise ValueError("SCALA does not support the unified memory pool")
    if cfg.enable_kv_cache_sharding:
        raise ValueError("SCALA does not support KV cache sharding")
    if cfg.kv_canary != "none":
        raise ValueError(
            "SCALA does not support --kv-canary because layers share KV arenas"
        )
    if cfg.enable_megakernel or cfg.enable_amd_monokernel:
        # Both replace the model forward, so no layer brackets its state.
        raise ValueError("SCALA does not support megakernel or monokernel forwards")
    if cfg.enable_hisparse:
        # HiSparse frees device rows without naming their host pages.
        raise ValueError("SCALA does not support HiSparse")
    if cfg.enable_streaming_session:
        raise ValueError("SCALA does not support streaming sessions")
    if cfg.enable_pd_role_switch:
        # A role switch captures decode graphs again after startup.
        raise ValueError("SCALA does not support PD role switching")
    if cfg.enable_paged_experts:
        # The disk tier replays a decode graph more than once per step.
        raise ValueError("SCALA does not support paged experts")


def _validate_final_runtime(cfg) -> None:
    """Validate final feature combinations outside model and graph policy."""
    if cfg.attn_dp_size > 1:
        raise ValueError("SCALA does not support DP attention (idle units)")
    if cfg.enable_mixed_chunk:
        raise ValueError("SCALA does not support mixed prefill/decode chunks")
    if (
        cfg.enable_deterministic_inference
        and not cfg.disable_radix_cache
        and cfg.chunked_prefill_size is not None
        and cfg.chunked_prefill_size < 4096
    ):
        raise ValueError(
            "SCALA with deterministic inference and the radix cache requires "
            "--chunked-prefill-size >= 4096"
        )
    if cfg.elastic_ep_backend is not None:
        raise ValueError("SCALA does not support elastic EP replay")
    _validate_pd_configuration(cfg)
    if cfg.enable_two_batch_overlap:
        raise ValueError("SCALA does not support two-batch overlap")
    if cfg.lora_paths or cfg.enable_lora:
        raise ValueError("SCALA does not support LoRA graph variants")
    if cfg.dllm_algorithm is not None:
        raise ValueError("SCALA does not support diffusion decode")
    if (
        cfg.enable_hierarchical_cache
        or cfg.enable_lmcache
        or cfg.enable_flexkv
        or cfg.enable_unified_cache_external_linker
    ):
        raise ValueError("SCALA does not support external KV cache backends")
    _validate_unsupported_features(cfg)


def _validate_prefill_graph(cfg, model: _ScalaModel) -> None:
    eager_dcp_prefill = model in (_KIMI_LINEAR_48B, _KIMI_K3) and cfg.dcp_size > 1
    prefill = cfg.cuda_graph_config.prefill
    if eager_dcp_prefill:
        if prefill.backend != Backend.DISABLED:
            raise ValueError(
                "SCALA DCP requires eager prefill until native DCP metadata "
                "is capture-stable"
            )
    else:
        check_scala_prefill_capture(
            chunked_prefill_size=cfg.chunked_prefill_size,
            capture_tokens=_prefill_capture_tokens(cfg, cfg.chunked_prefill_size),
            prefill_bs=prefill.bs,
        )
        if cfg.disable_cuda_graph or cfg.disable_prefill_cuda_graph:
            raise ValueError("SCALA requires prefill CUDA graphs to remain enabled")
        if prefill.backend != Backend.BREAKABLE:
            raise ValueError("SCALA requires the breakable prefill CUDA graph backend")
        if prefill.max_seq_len is not None or prefill.max_context_size is not None:
            # A batch above either limit replays eagerly.
            raise ValueError(
                "SCALA does not support prefill CUDA graph sequence-length or "
                "context-size limits"
            )


def _validate_final_cuda_graph(cfg, model: _ScalaModel) -> None:
    """Validate graph coverage after all generic resolvers have run."""
    if cfg.debug_cuda_graph:
        raise ValueError("SCALA does not support CUDA graph debug mode")
    if cfg.disaggregation_mode != "decode":
        _validate_prefill_graph(cfg, model)
    if cfg.disaggregation_mode == "prefill":
        return
    if cfg.disable_cuda_graph or cfg.disable_decode_cuda_graph:
        raise ValueError("SCALA requires decode CUDA graphs to remain enabled")
    if cfg.cuda_graph_config.decode.backend != Backend.FULL:
        raise ValueError("SCALA requires the full decode CUDA graph backend")
    if not cfg.disable_cuda_graph_padding:
        raise ValueError("SCALA requires exact decode CUDA graph batch sizes")
    decode_batch_sizes = cfg.cuda_graph_config.decode.bs
    if not decode_batch_sizes:
        raise ValueError("SCALA requires explicit decode CUDA graph batch sizes")
    expected = list(range(1, max(decode_batch_sizes) + 1))
    if sorted(set(decode_batch_sizes)) != expected:
        raise ValueError(
            "SCALA requires every decode CUDA graph batch size through "
            f"{max(decode_batch_sizes)}"
        )
    required_max_bs = cfg.max_running_requests
    if required_max_bs is None:
        raise ValueError("SCALA requires a resolved --max-running-requests limit")
    if max(decode_batch_sizes) < required_max_bs:
        raise ValueError(
            "SCALA decode CUDA graph coverage ends at "
            f"{max(decode_batch_sizes)}, below max running requests "
            f"{required_max_bs}"
        )


def _validate_declarations(cfg) -> None:
    """Assert the declarations that stand in for shared-code hooks."""
    # A plugin may replace the CUDA-graph step that makes them,
    # and a later declaration wins over an earlier one.
    if cfg.radix_cache_backend != _SCALA_RADIX_BACKEND:
        raise ValueError("SCALA requires its own prefix-cache backend")
    if (
        cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_decode_retraction_backup not in ("cpu_tensor", "none")
    ):
        raise ValueError("SCALA PD decode retraction requires the CPU tensor backend")


def validate_scala_final_configuration(server_args) -> None:
    """Run layered validation after all generic resolvers have completed."""
    cfg = resolving_view(server_args)
    model = _validate_model_layer(cfg)
    if model is None:
        return
    _validate_parallelism(cfg, model, attn_cp_size=cfg.attn_cp_size)
    _validate_model_features(cfg, model)
    _validate_final_runtime(cfg)
    _validate_final_cuda_graph(cfg, model)
    _validate_declarations(cfg)
