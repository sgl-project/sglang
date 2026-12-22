from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def apply_kimi_k3_spec_backend_defaults(server_args: ServerArgs) -> None:
    """Apply speculative backend defaults for Kimi hybrid models."""
    cfg = resolving_view(server_args)

    if cfg.speculative_algorithm is None:
        return

    # Use the fused Kimi-K3/DSPARK CuTeDSL kernel for KDA target verification.
    # Decode is left free (its bf16-ssm SM100+ flashinfer default is fine -- the
    # target only verifies under spec); the verify backend is pinned directly.
    # CuTeDSL is CUDA-only; gfx950 keeps the Triton verify kernel.
    if cfg.linear_attn_verify_backend is None and not get_platform().is_gfx95:
        if get_platform().is_sm100:
            declare_resolution(
                server_args,
                "apply_kimi_k3_spec_backend_defaults",
                linear_attn_verify_backend="nv_cutedsl",
            )
            logger.info(
                "Kimi hybrid model with speculative decoding: pinning "
                "--linear-attn-verify-backend to nv_cutedsl (uses the fused "
                "Kimi-K3/DSPARK CuTeDSL kernel)."
            )
        else:
            # nv_cutedsl is CUDA-only and crashes the first verify on other
            # platforms; fall back to the triton KDA path decode and prefill
            # already use there.
            declare_resolution(
                server_args,
                "apply_kimi_k3_spec_backend_defaults",
                linear_attn_verify_backend="triton",
            )
            logger.info(
                "Kimi hybrid model with speculative decoding: pinning "
                "--linear-attn-verify-backend to triton (nv_cutedsl is "
                "CUDA-only)."
            )

    # dspark's draft is dense MQA; trtllm_mha avoids flashinfer's blocking
    # per-step host plan. DSPARK-only: other spec algos use MLA-family drafts.
    if (
        cfg.speculative_algorithm == "DSPARK"
        and cfg.speculative_draft_attention_backend is None
        and get_platform().is_sm100
    ):
        declare_resolution(
            server_args,
            "apply_kimi_k3_spec_backend_defaults",
            speculative_draft_attention_backend="trtllm_mha",
        )
        logger.info(
            "Kimi hybrid DSPARK: defaulting "
            "--speculative-draft-attention-backend to trtllm_mha."
        )

    # A backend that declared NonCausalDraftAttention also runs the DSpark draft;
    # only where it is the default on this device and accepts the draft checkpoint.
    if (
        cfg.speculative_algorithm == "DSPARK"
        and cfg.speculative_draft_attention_backend is None
    ):
        from sglang.srt.layers.attention.attention_registry import (
            NONCAUSAL_DRAFT_ATTENTION_BACKENDS,
        )
        from sglang.srt.speculative.dspark_components.dspark_config import (
            draft_attention_traits,
        )

        target_backend = attention_backends_of(resolved_view(server_args))[0]
        noncausal_draft = NONCAUSAL_DRAFT_ATTENTION_BACKENDS.get(target_backend)
        if noncausal_draft is not None and noncausal_draft.default_on_this_device():
            traits = draft_attention_traits(
                draft_model_path=cfg.speculative_draft_model_path,
                trust_remote_code=cfg.trust_remote_code,
                revision=cfg.speculative_draft_model_revision,
                json_model_override_args=cfg.json_model_override_args,
                model_config_parser=cfg.model_config_parser,
                target_model_path=cfg.model_path,
                target_revision=cfg.revision,
            )
            reject_reason = (
                "no --speculative-draft-model-path names a checkpoint to check"
                if traits is None
                else noncausal_draft.reject_reason(
                    draft_is_mla=traits[0],
                    draft_has_sliding_window=traits[1],
                    enable_unified_memory=cfg.enable_unified_memory,
                    enable_deterministic_inference=cfg.enable_deterministic_inference,
                )
            )
            if reject_reason is None:
                declare_resolution(
                    server_args,
                    "apply_kimi_k3_spec_backend_defaults",
                    speculative_draft_attention_backend=target_backend,
                )
                logger.info(
                    "Kimi hybrid DSPARK: defaulting "
                    "--speculative-draft-attention-backend to %s.",
                    target_backend,
                )
            else:
                logger.info(
                    "Kimi hybrid DSPARK: the draft keeps the triton attention "
                    "backend because %s cannot run it: %s.",
                    target_backend,
                    reject_reason,
                )


def apply_kimi_k3_linear_attn_defaults(server_args: ServerArgs) -> None:
    """KDA decode-fallback default for Kimi hybrid models (spec-independent)."""
    cfg = resolving_view(server_args)

    # Preempts the generic SM100+bf16 flashinfer switch (a GDN default): on
    # KDA shapes the triton packed decode measures ~35% faster than
    # recurrent_kda across bs 1-256, and ReplaySSM requires triton.
    if (
        cfg.linear_attn_decode_backend is None
        and cfg.mamba_ssm_dtype == "bfloat16"
        and get_platform().is_sm100
    ):
        declare_resolution(
            server_args,
            "apply_kimi_k3_linear_attn_defaults",
            linear_attn_decode_backend="triton",
        )
        logger.info(
            "Kimi hybrid model with bf16 SSM state: defaulting "
            "--linear-attn-decode-backend to triton."
        )
