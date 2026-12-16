# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the Mamba / linear-attention backends."""

from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import supports_mamba_cache_extra_buffer
from sglang.srt.configs.hybrid_arch import (
    SHORT_CONV_CONFIGS,
    hybrid_gdn_config,
    mamba2_config,
)
from sglang.srt.configs.jet_nemotron import JetNemotronConfig
from sglang.srt.configs.jet_vlm import JetVLMConfig
from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_config
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def _sr_state_layers(model_config: Any) -> tuple[bool, bool]:
    """(has_mamba2, has_gdn): whether the model has Mamba/Mamba2 SSM layers or
    GDN layers whose state stores honour stochastic rounding."""
    mamba2 = mamba2_config(model_config)
    # Short-conv hybrids keep no SSM state.
    has_mamba2 = mamba2 is not None and not isinstance(mamba2, SHORT_CONV_CONFIGS)
    # Imported here: the selection module pulls in the attention package.
    from sglang.srt.layers.attention.linear.selection import (
        GDN_ATTN_BACKEND_CLASS,
        backend_builds_gdn_dispatcher,
    )

    gdn = hybrid_gdn_config(model_config)
    backend_class_name = GDN_ATTN_BACKEND_CLASS
    if gdn is None:
        # Models registered with a linear-attention backend; GigaChat3.5 /
        # GigaChat4 use the GDN backend.
        registered = get_linear_attn_config(model_config.hf_config)
        if registered is not None:
            backend_class_name = registered[0].backend_class_name
            gdn = registered[1]
    # The SR store is in the kernels of the in-tree GDN dispatcher: a backend
    # that does not build it (another family, a platform replacement, a
    # subclass with its own dispatcher) does not run it. JetBlock layers call
    # the GDN kernels directly, without the SR arguments.
    has_gdn = (
        gdn is not None
        and not isinstance(gdn, (JetNemotronConfig, JetVLMConfig))
        and backend_builds_gdn_dispatcher(backend_class_name)
    )
    return has_mamba2, has_gdn


def handle_mamba_backend(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.mamba_cache_philox_rounds < 0:
        raise ValueError("--mamba-cache-philox-rounds must be non-negative.")

    cap = cfg.mamba_max_states_per_path
    if cap is not None and (cap == 0 or cap < -1):
        raise ValueError(
            "--mamba-max-states-per-path must be -1 (unlimited) or a positive "
            f"integer, got {cfg.mamba_max_states_per_path}."
        )

    if cfg.enable_mamba_cache_stochastic_rounding:
        # float16: Mamba2 (and GDN); bfloat16: GDN only, where the GDN backend
        # validates the model-specific requirements at startup.
        if cfg.mamba_ssm_dtype not in ("float16", "bfloat16"):
            raise ValueError(
                "Stochastic rounding for the Mamba SSM cache requires "
                f"--mamba-ssm-dtype float16 (or bfloat16 for GDN models), got "
                f"{cfg.mamba_ssm_dtype!r}. Set one of them or disable "
                "--enable-mamba-cache-stochastic-rounding."
            )
        if not get_platform().is_cuda:
            raise ValueError(
                "Stochastic rounding for the Mamba SSM cache is only "
                "supported on NVIDIA CUDA platforms. Disable "
                "--enable-mamba-cache-stochastic-rounding on this platform."
            )
        # Only Mamba/Mamba2 SSM layers (selective-state-update kernels) and GDN
        # layers (Triton GDN kernels) read the flag. KDA, lightning and other
        # linear-attention states, and attention-only models, would silently
        # round to nearest.
        model_config = model_config_of(server_args)
        has_mamba2, has_gdn = _sr_state_layers(model_config)
        arch = model_config.hf_config.architectures[0]
        # --mamba-backend selects the Mamba2 SSM kernels only. The GDN state
        # store is a Triton kernel of its own that does not need SM100.
        if (
            has_mamba2
            and cfg.mamba_ssm_dtype == "float16"
            and cfg.mamba_backend == "triton"
            and not get_platform().is_sm100
        ):
            raise ValueError(
                "Stochastic rounding for the Mamba SSM cache with "
                "--mamba-backend triton requires SM100 with CUDA >= 12.8 "
                "because it uses the cvt.rs.f16x2.f32 PTX instruction. On "
                "H100/SM90, run with --mamba-backend flashinfer "
                "--mamba-ssm-dtype float16, or disable "
                "--enable-mamba-cache-stochastic-rounding."
            )
        if not (has_mamba2 or has_gdn):
            raise ValueError(
                "Stochastic rounding for the Mamba SSM cache only applies to "
                "Mamba/Mamba2 SSM layers and to GDN layers run by the GDN "
                f"kernels, and {arch} has neither (KDA, lightning, short-conv, "
                "JetBlock and other linear-attention states, and GDN layers "
                "under a replaced attention backend, are rounded to nearest). "
                "Disable --enable-mamba-cache-stochastic-rounding."
            )
        if cfg.mamba_ssm_dtype == "bfloat16" and not has_gdn:
            raise ValueError(
                "Stochastic rounding with --mamba-ssm-dtype bfloat16 is only "
                f"supported for GDN layers, and {arch} has none. Use "
                "--mamba-ssm-dtype float16 or disable "
                "--enable-mamba-cache-stochastic-rounding."
            )

    if cfg.mamba_backend == "flashinfer":
        flashinfer_error = (
            "FlashInfer mamba module not available, please check the "
            "FlashInfer installation."
        )
        if cfg.enable_mamba_cache_stochastic_rounding:
            flashinfer_error += (
                " Stochastic rounding with --mamba-backend flashinfer "
                "requires FlashInfer Mamba and --mamba-ssm-dtype float16."
            )
        if get_platform().has_flashinfer:
            try:
                import flashinfer.mamba  # noqa: F401

                logger.info("Successfully imported FlashInfer mamba module")
            except (ImportError, AttributeError):
                raise ValueError(flashinfer_error)
        else:
            raise ValueError(flashinfer_error)


def handle_int8_mamba_checkpoint(server_args: Any):
    # The host-offload path (enabled by --enable-hierarchical-cache) and
    # custom radix-cache backends are NOT int8-aware: they would read int8
    # checkpoint slots as bf16 active slots (wrong pool / out-of-range).
    # Reject the combination up front rather than silently corrupting state.
    cfg = resolving_view(server_args)
    if not cfg.enable_int8_mamba_checkpoint:
        return
    if cfg.enable_hierarchical_cache:
        raise ValueError(
            "--enable-int8-mamba-checkpoint is not supported together with "
            "--enable-hierarchical-cache: the host-offload path "
            "is not int8-aware. Disable one of them."
        )
    if cfg.radix_cache_backend is not None:
        raise ValueError(
            "--enable-int8-mamba-checkpoint only supports the built-in mamba "
            f"radix cache; --radix-cache-backend={cfg.radix_cache_backend!r} "
            "is not int8-aware. Omit --radix-cache-backend."
        )
    if cfg.enable_lmcache:
        raise ValueError(
            "--enable-int8-mamba-checkpoint is not supported together with "
            "--enable-lmcache: LMCache is not int8-aware. Disable one of them."
        )
    if cfg.enable_unified_memory:
        raise ValueError(
            "--enable-int8-mamba-checkpoint is not supported together with "
            "--enable-unified-memory: the unified pool keeps no int8 checkpoint "
            "pool, so the flag would have no effect. Disable one of them."
        )


def _platform_supports_mamba_cache_extra_buffer() -> bool:
    if current_platform.is_out_of_tree():
        return current_platform.support_mamba_cache_extra_buffer()
    platform = get_platform()
    return (
        platform.is_cuda
        or platform.is_musa
        or platform.is_npu
        or platform.is_hip
        or platform.is_xpu
    )


def validate_mamba_extra_buffer(view, hf_config: Any, *, mamba_cache_chunk_size_of):

    assert supports_mamba_cache_extra_buffer(view, hf_config), (
        f"extra_buffer is not supported for {hf_config.architectures[0]}; use no_buffer."
    )
    assert _platform_supports_mamba_cache_extra_buffer(), (
        "extra_buffer requires platform support for Mamba cache state snapshots."
    )
    if view.mamba_radix_cache_strategy == "extra_buffer_lazy":
        # The PD-disagg decode pool is not wired for lazy slots.
        assert view.disaggregation_mode != "decode", (
            "extra_buffer_lazy unsupported on a PD decode worker; use "
            "--mamba-radix-cache-strategy extra_buffer."
        )
        # eagle/ngram/dspark/dflash all verify through
        # prepare_mamba_track_for_verify (lazy plan wired); dflash gained
        # the hook in DFlashVerifyInput.prepare_for_verify.
    if view.speculative_num_draft_tokens is not None:
        assert view.mamba_track_interval >= view.speculative_num_draft_tokens
    if view.page_size is not None:
        assert view.mamba_track_interval % view.page_size == 0
        # Called here and not passed in: `mamba_cache_chunk_size` derives from
        # `page_size`, which resolution writes after this validator runs, so
        # evaluating it at the call site raises on the unresolved `None`.
        mamba_cache_chunk_size = mamba_cache_chunk_size_of()
        assert mamba_cache_chunk_size is not None

        if (
            view.chunked_prefill_size is not None
            and 0 < view.chunked_prefill_size < mamba_cache_chunk_size
        ):
            logger.warning(
                "Mamba radix extra-buffer is enabled with chunked_prefill_size=%s "
                "smaller than mamba_cache_chunk_size=%s. This can make "
                "mamba_track_mask false for unfinished chunked-prefill handoff "
                "and skip Mamba state checkpoints.",
                view.chunked_prefill_size,
                mamba_cache_chunk_size,
            )


def validate_mamba_no_buffer(view, model_arch: str):
    assert view.page_size in (1, None), "no_buffer only supports page_size=1."
    assert view.disable_overlap_schedule, (
        "no_buffer do not support overlap schedule. Try to set disable_overlap_schedule=True."
    )
    assert view.attention_backend != "trtllm_mha", (
        "no_buffer do not support trtllm_mha attention backend."
    )
