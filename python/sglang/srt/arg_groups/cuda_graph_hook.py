# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the CUDA-graph capture configuration."""

from __future__ import annotations

import logging
from typing import Any, Sequence, Optional

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    ALLOWED_BACKENDS_PER_PHASE,
    Backend,
    CudaGraphConfig,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.utils.common import (
    parse_connector_type,
)

logger = logging.getLogger(__name__)


def parse_cuda_graph_config(server_args: Any):
    """Resolve cuda_graph_config from explicit JSON, per-phase
    convenience flags, legacy global flags, and defaults.
    Precedence (highest first): explicit JSON > convenience > legacy > defaults.
    Also populates server_args._cuda_graph_config_locked — the set of
    (phase, key) tuples that came from non-default sources; the
    auto-disable cascade respects this lock (an explicitly supplied prefill
    backend skips the cascade, whichever value it is).
    """
    cfg = resolving_view(server_args)
    raw_input = cfg.cuda_graph_config
    if isinstance(raw_input, CudaGraphConfig):
        explicit_input = raw_input.to_dict()
    else:
        explicit_input = raw_input or {}
    config = default_cuda_graph_config()
    locked: set = set()

    def _set(phase: str, key: str, value: Any) -> None:
        setattr(getattr(config, phase), key, value)
        locked.add((phase, key))

    # ---- Legacy global flags (lowest precedence above defaults) ----
    if cfg.disable_cuda_graph:
        _set(Phase.DECODE, "backend", Backend.DISABLED)
        _set(Phase.PREFILL, "backend", Backend.DISABLED)

    # ---- Boolean per-phase off-switches ----
    # Below the explicit backend selectors so --cuda-graph-backend-*
    # wins if both are given.
    if cfg.disable_prefill_cuda_graph:
        _set(Phase.PREFILL, "backend", Backend.DISABLED)
    if cfg.disable_decode_cuda_graph:
        _set(Phase.DECODE, "backend", Backend.DISABLED)

    # ---- Per-phase convenience flags ----
    if cfg.cuda_graph_backend_decode is not None:
        _set(Phase.DECODE, "backend", cfg.cuda_graph_backend_decode)
    if cfg.cuda_graph_backend_prefill is not None:
        _set(Phase.PREFILL, "backend", cfg.cuda_graph_backend_prefill)
    if cfg.cuda_graph_max_bs_decode is not None:
        _set(Phase.DECODE, "max_bs", cfg.cuda_graph_max_bs_decode)
    if cfg.cuda_graph_max_bs_prefill is not None:
        _set(Phase.PREFILL, "max_bs", cfg.cuda_graph_max_bs_prefill)
    if cfg.cuda_graph_max_seq_len_prefill is not None:
        _set(Phase.PREFILL, "max_seq_len", cfg.cuda_graph_max_seq_len_prefill)
    if cfg.cuda_graph_bs_decode is not None:
        _set(Phase.DECODE, "bs", cfg.cuda_graph_bs_decode)
    if cfg.cuda_graph_bs_prefill is not None:
        _set(Phase.PREFILL, "bs", cfg.cuda_graph_bs_prefill)
    if cfg.cuda_graph_prefill_max_context is not None:
        _set(
            Phase.PREFILL,
            "max_context_size",
            cfg.cuda_graph_prefill_max_context,
        )

    # ---- Explicit JSON config (highest precedence) ----
    for phase, phase_config in explicit_input.items():
        if not isinstance(phase_config, dict):
            continue
        for key, value in phase_config.items():
            _set(phase, key, value)

    declare_resolution(
        server_args,
        "_parse_cuda_graph_config",
        cuda_graph_config=config,
    )
    server_args._cuda_graph_config_locked = locked


def apply_prefill_cp_cuda_graph_default(server_args: Any):
    """Select BCG for supported CP after the backend and topology resolve."""
    from sglang.srt.layers.cp.bcg import supports_prefill_cp_bcg

    cfg = resolving_view(server_args)
    # Preserve explicit graph choices, but enable supported CP paths even if
    # an earlier default disabled capture before CP/backend resolution.
    if (Phase.PREFILL, "backend") not in getattr(
        server_args, "_cuda_graph_config_locked", set()
    ) and supports_prefill_cp_bcg(server_args):
        declare_resolution(
            server_args,
            "apply_prefill_cp_cuda_graph_default",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.BREAKABLE
            ),
        )
        # Keep unrelated incompatibilities and DeepEP bucket alignment intact
        # when restoring a graph disabled before CP/backend resolution.
        apply_cuda_graph_compatibility(server_args)
        apply_cuda_graph_disaggregation_roles(server_args)
        apply_deepep_adjustments(server_args)
        if cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE:
            logger.info(
                "Enabling breakable prefill CUDA graph for supported prefill CP."
            )
    if cfg.cuda_graph_config.prefill.backend != Backend.BREAKABLE:
        logger.warning(
            "Breakable prefill CUDA graph is not enabled for this prefill CP configuration."
        )


def apply_cuda_graph_compatibility(server_args: Any):
    """Auto-disable prefill cuda graph for incompatible configs.
    Breakable and Full have different constraints. Skip automatic selection
    when the user explicitly sets the prefill backend.
    """

    cfg = resolving_view(server_args)
    if (Phase.PREFILL, "backend") in server_args._cuda_graph_config_locked:
        return

    # PP prefill graph replay is opt-in. It is most useful for small
    # aggregate forwards, while enabling it implicitly would also capture
    # large buckets that can be slower than eager. An explicit backend
    # selection bypasses this default policy.
    if cfg.pp_size > 1 and cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE:
        logger.info(
            "Disabling breakable prefill CUDA graph by default for pipeline "
            "parallelism. Set --cuda-graph-backend-prefill=breakable to opt in."
        )
        declare_resolution(
            server_args,
            "_apply_cuda_graph_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )
        return

    if cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE:
        disable_breakable_cudagraph_if_incompatible(server_args)
    elif cfg.cuda_graph_config.prefill.backend == Backend.FULL:
        disable_full_prefill_cudagraph_if_incompatible(server_args)


def disable_breakable_cudagraph_if_incompatible(server_args: Any):
    """Breakable (segmented capture, no torch.compile). Breakable enforces
    memory-saver rejection in its own __init__; config-time rules can be
    added here as they're discovered.
    """

    cfg = resolving_view(server_args)
    from sglang.srt.configs.model_config import (
        uses_compressed_kv_attention,
        uses_kda_attention,
    )
    from sglang.srt.layers.cp.bcg import supports_prefill_cp_bcg

    rules = [
        (
            "KDA hybrid linear attention",
            # GLM-5.3 Flash is BCG-validated; other KDA models stay off by default.
            lambda: (
                uses_kda_attention(model_config_of(server_args).hf_config)
                and "Glm5NextForConditionalGeneration"
                not in model_config_of(server_args).hf_config.architectures
            ),
        ),
        # DSV4 is BCG-compatible but introduces heavy memory pressure: the
        # c4 indexer scratch is pinned in the capture pool and OOMs. The
        # supported CP path captures a smaller rank-local body.
        (
            "compressed-KV attention (DeepSeek-V4, ERNIE 5.5 Flash)",
            lambda: (
                uses_compressed_kv_attention(model_config_of(server_args).hf_config)
                and not supports_prefill_cp_bcg(server_args)
            ),
        ),
        # CP all_gather replay size mismatch under BCG. Defer the warning until
        # apply_prefill_cp_cuda_graph_default has resolved the final CP default.
        (
            None,
            lambda: (
                resolved_view(server_args).attn_cp_size > 1
                and not supports_prefill_cp_bcg(server_args)
            ),
        ),
        # Capture builds a dummy extend forward with attn_dcp_metadata=None.
        (
            "decode context parallel (dcp_size > 1)",
            lambda: cfg.dcp_size > 1,
        ),
        # TBO capture is unsupported.
        (
            "two-batch overlap",
            lambda: cfg.enable_two_batch_overlap,
        ),
        (
            "unvalidated a2a backend",
            lambda: (
                resolved_view(server_args).moe_a2a_backend
                not in (
                    None,
                    "none",
                    "deepep",
                    "deepep_v2",
                    "megamoe",
                    "flashinfer_nvlink_one_sided",
                    "flashinfer_megamoe",
                )
            ),
        ),
        # Multimodal prefill replay faults under BCG; allowlisted archs opt back in.
        (
            "multimodal model",
            lambda: (
                model_config_of(server_args).is_multimodal
                and not model_config_of(
                    server_args
                ).is_multimodal_breakable_cuda_graph_supported
            ),
        ),
    ]
    for name, predicate in rules:
        if predicate():
            if name is not None:
                logger.warning(
                    "Breakable CUDA graph is incompatible with %s; "
                    "disabling prefill CUDA graph.",
                    name,
                )
            declare_resolution(
                server_args,
                "_disable_breakable_cudagraph_if_incompatible",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
            return


def disable_full_prefill_cudagraph_if_incompatible(server_args: Any):
    """Full prefill CG: empty rule list today; see the experimental warning."""
    cfg = resolving_view(server_args)
    rules = []
    for name, predicate in rules:
        if predicate():
            logger.warning(
                "Full prefill CUDA graph is incompatible with %s; "
                "disabling prefill CUDA graph.",
                name,
            )
            declare_resolution(
                server_args,
                "_disable_full_prefill_cudagraph_if_incompatible",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
            return


def disable_prefill_cuda_graph_for_deepseek_trtllm_mla(server_args: Any):
    """Disable prefill CUDA graph for dsr1 by default when using the trtllm_mla
    attention backend. Under any captured prefill CUDA graph trtllm_mla falls back to FlashAttention for prefill and regresses
    performance, so disable whichever prefill graph backend is in effect.
    """

    cfg = resolving_view(server_args)

    if (Phase.PREFILL, "backend") in server_args._cuda_graph_config_locked:
        return
    if cfg.cuda_graph_config.prefill.backend == Backend.DISABLED:
        return
    if (
        "DeepseekV3ForCausalLM"
        not in model_config_of(server_args).hf_config.architectures
    ):
        return
    prefill_attention_backend, _ = attention_backends_of(resolved_view(server_args))
    if prefill_attention_backend != "trtllm_mla":
        return
    logger.warning(
        "Disabling prefill CUDA graph (%s) by default for the DeepSeek-V3 arch on "
        "the trtllm_mla attention backend (a captured prefill graph forces a "
        "FlashAttention fallback that regresses prefill). Set the prefill cuda graph "
        "backend explicitly (e.g. --cuda-graph-backend-prefill breakable) to override.",
        cfg.cuda_graph_config.prefill.backend,
    )
    declare_resolution(
        server_args,
        "_disable_prefill_cuda_graph_for_deepseek_trtllm_mla",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        ),
    )


def apply_deepep_adjustments(server_args: Any):
    """Config adjustments required by the DeepEP a2a backend."""
    cfg = resolving_view(server_args)
    if resolved_view(server_args).moe_a2a_backend != "deepep":
        return

    # Non-multiple-of-8 prefill buckets can hang DeepEP a2a capture under
    # breakable CUDA graph
    if cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE:
        bs = cfg.cuda_graph_config.prefill.bs
        if bs is None:
            # 2048 = documented prefill default; max_bs unresolved here.
            max_bs = cfg.cuda_graph_config.prefill.max_bs or 2048
            bs = generate_prefill_cuda_graph_batch_sizes(max_bs)
        aligned = sorted({((b + 7) // 8) * 8 for b in bs})
        if aligned != sorted(bs):
            logger.info(
                "Breakable prefill CUDA graph with DeepEP requires bucket "
                "sizes divisible by 8; aligning %s -> %s.",
                sorted(bs),
                aligned,
            )
            declare_resolution(
                server_args,
                "_apply_deepep_adjustments",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config,
                    Phase.PREFILL,
                    bs=aligned,
                    max_bs=aligned[-1],
                ),
            )


def handle_cuda_graph_persistence(server_args: Any):
    """Activate Foundry and pin what a restored graph cannot replay;
    runs before the prefill defaults, a contrary explicit value falls back natively."""
    cfg = resolving_view(server_args)
    if cfg.cuda_graph_persistence is None:
        if cfg.cuda_graph_persistence_config is not None:
            raise ValueError(
                "--cuda-graph-persistence-config requires --cuda-graph-persistence "
                "{save,load}"
            )
        return
    # Decided before Foundry is activated: activation pins this process's environment.
    if (
        cfg.disable_cuda_graph
        or cfg.disable_decode_cuda_graph
        or cfg.cuda_graph_backend_decode == Backend.DISABLED
    ):
        logger.info(
            "--cuda-graph-persistence is inactive: decode CUDA graphs are disabled, "
            "so there is nothing to persist."
        )
        _drop_cuda_graph_persistence(server_args)
        return
    unpersisted = _unpersisted_feature(cfg)
    if unpersisted is not None:
        logger.warning(
            "--cuda-graph-persistence does not support %s; "
            "persistence is disabled and the server initializes natively.",
            unpersisted,
        )
        _drop_cuda_graph_persistence(server_args)
        return
    from sglang.srt.utils.foundry_adapter import activate_foundry

    activate_foundry(server_args).pin_server_args(server_args)


def _unpersisted_feature(cfg: Any) -> Optional[str]:
    if cfg.enable_unified_memory:
        return "--enable-unified-memory"
    if cfg.is_embedding:
        return "embedding models (--is-embedding)"
    if cfg.enable_hierarchical_cache:
        return "--enable-hierarchical-cache"
    if cfg.enable_unified_cache_external_linker:
        return "--enable-unified-cache-external-linker"
    if cfg.debug_cuda_graph:
        return "--debug-cuda-graph"
    if envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.get():
        return "graph dedup (SGLANG_ENABLE_CUDA_GRAPH_DEDUP)"
    if envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.get():
        # It runs its own FlashInfer tuning pass.
        return "the PCIe IPC all-reduce (SGLANG_ENABLE_PCIE_IPC_ALLREDUCE)"
    return None


def _drop_cuda_graph_persistence(server_args: Any) -> None:
    # The record then resolves as without the flag, in this process and its spawns.
    declare_resolution(
        server_args,
        "handle_cuda_graph_persistence",
        cuda_graph_persistence=None,
        cuda_graph_persistence_config=None,
    )


def validate_cuda_graph_persistence(server_args: Any):
    """After handle_other_validations: reject features Foundry cannot persist,
    re-check the pins and the resolved graph config."""
    cfg = resolving_view(server_args)
    if cfg.cuda_graph_persistence is None:
        return
    from sglang.srt.utils.foundry_adapter import get_foundry_adapter

    get_foundry_adapter().validate_resolved_server_args(
        server_args, unpersisted=_unpersisted_resolved_feature(cfg)
    )


def _unpersisted_resolved_feature(cfg: Any) -> Optional[str]:
    # Resolved after handle_cuda_graph_persistence ran, so not in its list.
    if cfg.enable_decoder_swa_bounded_replay:
        # Its prefill-graph tail needs a warm-up forward before capture.
        return "--enable-decoder-swa-bounded-replay"
    return None


def apply_inkling_prefill_cuda_graph_default(server_args: Any):
    """Inkling opts into full-graph prefill CUDA-graph capture. Must run
    before _handle_cuda_graph_config: the generic breakable default is
    auto-disabled for this multimodal arch, and declarative model overrides
    materialize too late to steer cuda-graph resolution. Honors an explicit
    --cuda-graph-backend-prefill / --disable-prefill-cuda-graph."""

    cfg = resolving_view(server_args)
    if (
        cfg.cuda_graph_backend_prefill is not None
        or cfg.disable_prefill_cuda_graph
        or parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE
    ):
        return
    from sglang.srt.configs.inkling2 import INKLING2_ARCHS

    arch = model_config_of(server_args).hf_config.architectures[0]
    if arch in (
        "InklingForConditionalGeneration",
        "InklingForConditionalGenerationMTP",
        *INKLING2_ARCHS,
    ):
        declare_resolution(
            server_args,
            "_apply_inkling_prefill_cuda_graph_default",
            cuda_graph_backend_prefill=Backend.FULL,
        )


def apply_muse_glimmer_prefill_cuda_graph_max_bs_default(server_args: Any):

    cfg = resolving_view(server_args)
    if (
        cfg.cuda_graph_max_bs_prefill is not None
        or parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE
    ):
        return
    arch = model_config_of(server_args).hf_config.architectures[0]
    if arch in ("MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"):
        declare_resolution(
            server_args,
            "_apply_muse_glimmer_prefill_cuda_graph_max_bs_default",
            cuda_graph_max_bs_prefill=512,
        )


def apply_unlimited_ocr_v2_cuda_graph_default(server_args: Any):
    """Disable prefill graphs; leave decode graphs opt-in.

    Runs before CUDA graph parsing; prefill block-table width varies per request.
    """
    cfg = resolving_view(server_args)
    if cfg.disable_cuda_graph or parse_connector_type(cfg.model_path) == (
        ConnectorType.INSTANCE
    ):
        return
    from sglang.srt.configs.model_config import UNLIMITED_OCR_V2_ARCH

    if model_config_of(server_args).hf_config.architectures[0] != UNLIMITED_OCR_V2_ARCH:
        return
    if cfg.cuda_graph_backend_decode is None and not cfg.disable_decode_cuda_graph:
        logger.warning(
            "Unlimited-OCR v2: decode CUDA graphs are opt-in. Pass "
            "--cuda-graph-backend-decode full to enable them, and validate with "
            "a run whose decode batch SHRINKS mid-flight (a fixed batch hides "
            "cross-graph buffer reuse)."
        )
        declare_resolution(
            server_args,
            "_apply_unlimited_ocr_v2_cuda_graph_default",
            cuda_graph_backend_decode=Backend.DISABLED,
        )
    if cfg.cuda_graph_backend_prefill is None:
        declare_resolution(
            server_args,
            "_apply_unlimited_ocr_v2_cuda_graph_default",
            cuda_graph_backend_prefill=Backend.DISABLED,
        )


def handle_cuda_graph_config(server_args: Any):
    cfg = resolving_view(server_args)

    parse_cuda_graph_config(server_args)
    apply_cuda_graph_compatibility(server_args)
    apply_deepep_adjustments(server_args)
    apply_cuda_graph_disaggregation_roles(server_args)
    validate_cuda_graph_config(server_args)
    # Warn on the final resolved config (not inside the compat cascade —
    # that path is skipped when the user explicitly sets the backend,
    # which is the only way to get 'full' for prefill today).
    if cfg.cuda_graph_config.prefill.backend == Backend.FULL:
        logger.warning(
            "cuda_graph_config[prefill].backend='full' is experimental. "
            "Use breakable for production workloads."
        )


def validate_cuda_graph_config(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.cuda_graph_config is None:
        return
    for phase in Phase.ALL:
        backend = getattr(cfg.cuda_graph_config, phase).backend
        if backend not in ALLOWED_BACKENDS_PER_PHASE[phase]:
            raise ValueError(
                f"--cuda-graph-config[{phase}].backend={backend!r} not allowed; "
                f"allowed: {ALLOWED_BACKENDS_PER_PHASE[phase]}"
            )


def _resolve_max_context_size(
    *, requested_size: Any, page_size: int, model_context_len: Optional[int]
) -> int:
    if requested_size <= 0:
        raise ValueError("--cuda-graph-prefill-max-context must be a positive integer")

    aligned_size = int((requested_size + page_size - 1) // page_size * page_size)
    if (
        model_context_len is not None
        and model_context_len > 0
        and aligned_size > model_context_len
    ):
        raise ValueError(
            "--cuda-graph-prefill-max-context exceeds the model context length: "
            f"aligned size {aligned_size} > {model_context_len}"
        )
    if requested_size != aligned_size:
        logger.info(
            "Page-aligning prefill CUDA graph max context size %d -> %d "
            "(page_size=%d).",
            requested_size,
            aligned_size,
            page_size,
        )
    return aligned_size


def finalize_cuda_graph_prefill_max_context(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    requested_size = cfg.cuda_graph_config.prefill.max_context_size
    if requested_size is None:
        return
    page_size = cfg.page_size
    assert page_size is not None and page_size > 0, (
        "page_size must be resolved before prefill CUDA graph max context size"
    )

    max_context_size = _resolve_max_context_size(
        requested_size=requested_size,
        page_size=page_size,
        model_context_len=model_config_of(server_args).context_len,
    )
    logger.info(
        "Prefill CUDA graph max context size: %d; graph keys remain token-only.",
        max_context_size,
    )
    declare_resolution(
        server_args,
        "_finalize_cuda_graph_prefill_max_context",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config,
            Phase.PREFILL,
            max_context_size=max_context_size,
        ),
    )


# When a DFLASH target worker has less than this headroom (GB) before prefill
# CUDA graph capture — or runs on a tight-VRAM GPU (<= 40 GB) — trim the
# auto-generated prefill bucket ladder so dozens of fine-grained prefill graphs
# do not exhaust the 1.0 GB safety guard required for DFLASH draft graph capture.
DFLASH_TIGHT_VRAM_PREFILL_GRAPH_TRIM_GB = 3.5
DFLASH_TIGHT_VRAM_GPU_MEM_MB = 40 * 1024


def trim_prefill_cuda_graph_batch_sizes(capture_sizes: Sequence[int]) -> list[int]:
    """Compact auto-generated prefill CUDA graph buckets under tight VRAM.

    Keeps common power-of-two sizes (including 128 and 1024 when present) and
    preserves the largest bucket so chunked-prefill coverage is unchanged.
    """
    sorted_sizes = sorted({int(s) for s in capture_sizes})
    if len(sorted_sizes) <= 8:
        return sorted_sizes
    max_size = sorted_sizes[-1]
    kept = [s for s in sorted_sizes if s >= 16 and (s & (s - 1)) == 0]
    if not kept or kept[-1] != max_size:
        kept.append(max_size)
    return sorted(set(kept))


def trim_dflash_tight_vram_prefill_buckets(server_args: Any):
    """Trim auto-generated prefill graph buckets for DFLASH under tight VRAM.

    Runs after speculative decoding resolution and before mem_fraction_static
    sizing. Explicit prefill bucket configurations are always preserved.
    """
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.utils import get_device_memory_capacity

    cfg = resolving_view(server_args)
    if not SpeculativeAlgorithm.from_string(cfg.speculative_algorithm).is_dflash():
        return
    if cfg.disaggregation_mode == "decode":
        return
    prefill_cfg = cfg.cuda_graph_config.prefill
    decode_cfg = cfg.cuda_graph_config.decode
    if (
        prefill_cfg.backend == Backend.DISABLED
        or decode_cfg.backend == Backend.DISABLED
        or not prefill_cfg.bs
        or len(prefill_cfg.bs) <= 8
    ):
        return
    locked = getattr(server_args, "_cuda_graph_config_locked", set())
    if (Phase.PREFILL, "bs") in locked:
        return

    gpu_mem_mb = get_device_memory_capacity(cfg.device)
    if gpu_mem_mb is None:
        return
    tight_gpu = gpu_mem_mb <= DFLASH_TIGHT_VRAM_GPU_MEM_MB
    tight_static_headroom = (
        cfg.mem_fraction_static is not None
        and gpu_mem_mb * (1.0 - float(cfg.mem_fraction_static))
        < DFLASH_TIGHT_VRAM_PREFILL_GRAPH_TRIM_GB * 1024
    )
    if not (tight_gpu or tight_static_headroom):
        return

    trimmed = trim_prefill_cuda_graph_batch_sizes(prefill_cfg.bs)
    if len(trimmed) >= len(prefill_cfg.bs):
        return
    logger.info(
        "Trimming auto-generated prefill CUDA graph buckets from %d to %d (%s) "
        "under tight VRAM budget (gpu_mem=%.1f GiB, mem_fraction_static=%s) "
        "to preserve headroom for DFLASH draft CUDA graph capture.",
        len(prefill_cfg.bs),
        len(trimmed),
        trimmed,
        gpu_mem_mb / 1024.0,
        cfg.mem_fraction_static,
    )
    declare_resolution(
        server_args,
        "_trim_dflash_tight_vram_prefill_buckets",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config,
            Phase.PREFILL,
            bs=trimmed,
        ),
    )


def generate_prefill_cuda_graph_batch_sizes(max_bs: int):
    """
    Generate the list of batch sizes for prefill CUDA graph capture
    based on max_bs. For prefill, bs carries the
    captured token count (one shape knob per phase).
    """
    capture_sizes = (
        list(range(4, 33, 4))
        + list(range(48, 257, 16))
        + list(range(288, 513, 32))
        + list(range(576, 1024 + 1, 64))
        + list(range(1280, 4096 + 1, 256))
        + list(range(4608, max_bs + 1, 512))
    )

    capture_sizes = [s for s in capture_sizes if s <= max_bs]

    return capture_sizes


def generate_decode_cuda_graph_batch_sizes(server_args: Any, max_bs: int):
    """
    Generate the list of batch sizes for CUDA graph capture based on max_bs.
    This integrates the logic from cuda_graph_runner.py.
    """
    cfg = resolving_view(server_args)
    # Handle disable_cuda_graph_padding as the first condition for both spec and non-spec
    if cfg.disable_cuda_graph_padding:
        capture_bs = list(range(1, max_bs + 1))
    elif cfg.speculative_algorithm is None:
        # Normal case:
        capture_bs = (
            [1, 2, 4, 8, 12]
            + list(range(16, 257, 8))
            + list(range(272, 512, 16))
            + list(range(512, max_bs + 1, 32))
        )
    else:
        # Spec decoding case: less padding for smaller batch sizes
        capture_bs = (
            list(range(1, 9, 1))
            + list(range(10, 33, 2))
            + list(range(40, 65, 4))
            + list(range(72, 257, 8))
            + list(range(272, max_bs + 1, 16))
        )

    capture_bs = [bs for bs in capture_bs if bs <= max_bs]

    if max_bs not in capture_bs:
        capture_bs.append(max_bs)

    return capture_bs


def generate_cpu_graph_batch_sizes(server_args: Any):
    """
    Generate the list of batch sizes for CPU graph capture based on torch_compile_max_bs.
    """
    cfg = resolving_view(server_args)
    if cfg.disable_cuda_graph_padding:
        capture_bs = list(range(1, cfg.torch_compile_max_bs + 1))
    else:
        capture_bs = sorted(
            set().union(
                range(1, 17),
                range(18, 31, 2),
                range(32, 81, 4),
                range(84, cfg.torch_compile_max_bs + 1, 8),
                {cfg.torch_compile_max_bs},
            )
        )
    capture_bs = [bs for bs in capture_bs if bs <= cfg.torch_compile_max_bs]

    return capture_bs


def apply_cuda_graph_disaggregation_roles(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.disaggregation_mode == "prefill":
        if (Phase.DECODE, "backend") not in server_args._cuda_graph_config_locked:
            declare_resolution(
                server_args,
                "_apply_cuda_graph_disaggregation_roles",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
            )
    elif cfg.disaggregation_mode == "decode":
        if (Phase.PREFILL, "backend") not in server_args._cuda_graph_config_locked:
            declare_resolution(
                server_args,
                "_apply_cuda_graph_disaggregation_roles",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
