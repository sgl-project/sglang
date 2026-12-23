"""MLU speculative decoding configuration."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.platforms.mlu import MLU_SPECULATIVE_ALGORITHMS

if TYPE_CHECKING:
    from sglang.srt.arg_groups.model_override_base import ResolvingConfig
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def validate_speculative_config(cfg: ResolvingConfig) -> None:
    """Check the final algorithm and model-selected speculative settings."""
    from sglang.srt.arg_groups.model_override_base import attention_backends_of

    algorithm = cfg.speculative_algorithm
    if algorithm not in MLU_SPECULATIVE_ALGORITHMS:
        raise NotImplementedError(
            f"MLU does not support {algorithm} speculative decoding."
        )
    steps = cfg.speculative_num_steps
    if steps < 1:
        raise ValueError("MLU speculative decoding requires positive num_steps.")
    if cfg.speculative_adaptive:
        raise NotImplementedError(
            "MLU speculative decoding does not yet support adaptive drafting."
        )
    if cfg.enable_multi_layer_eagle:
        raise NotImplementedError("MLU does not yet support multi-layer EAGLE.")
    attention_backends = attention_backends_of(cfg)
    topk = cfg.speculative_eagle_topk
    if attention_backends != ("triton", "triton") and topk != 1:
        raise ValueError(
            "MLU speculative decoding requires topk=1 unless both attention phases use Triton."
        )
    draft_backend = cfg.speculative_draft_attention_backend
    if (
        draft_backend is not None
        and (draft_backend, draft_backend) != attention_backends
    ):
        raise ValueError(
            "MLU speculative target and draft must use the same attention backend."
        )
    if topk > 1:
        draft_tokens = cfg.speculative_num_draft_tokens
        # The full accepted path needs one token per step plus the bonus token.
        min_tokens = steps + 1
        # The first step produces K candidates. Each later step expands K parents.
        max_tokens = 1 + topk + (steps - 1) * topk**2
        if not min_tokens <= draft_tokens <= max_tokens:
            raise ValueError(
                f"speculative_num_draft_tokens must be between {min_tokens} and "
                f"{max_tokens} for speculative_eagle_topk={topk} and "
                f"speculative_num_steps={steps}, got {draft_tokens}."
            )
    if cfg.speculative_draft_window_size is not None and attention_backends != (
        "triton",
        "triton",
    ):
        logger.warning(
            "--speculative-draft-window-size=%s is ignored by the native MLU "
            "multi-step draft backend; use --attention-backend triton for "
            "draft-decode windowing.",
            cfg.speculative_draft_window_size,
        )


def set_speculative_defaults(server_args: ServerArgs) -> None:
    """Resolve draft parameters for MLU speculative decoding."""
    from sglang.srt.arg_groups.model_override_base import (
        model_config_of,
        resolving_view,
    )
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    # Model overrides and the speculative preset selector use the canonical name.
    algorithm = cfg.speculative_algorithm.upper()
    if cfg.speculative_algorithm != algorithm:
        declare_resolution(
            server_args,
            "handle_mlu_speculative_defaults",
            speculative_algorithm=algorithm,
        )
    topk = cfg.speculative_eagle_topk
    if topk is None:
        topk = 1
    steps = cfg.speculative_num_steps
    if steps is None:
        from sglang.srt.arg_groups.speculative_hook import (
            _auto_choose_speculative_params,
        )

        model_arch = model_config_of(server_args).hf_config.architectures[0]
        # Reuse the model's step count; MLU defaults to a single draft chain.
        steps, _, _ = _auto_choose_speculative_params(server_args, model_arch)
    draft_tokens = cfg.speculative_num_draft_tokens
    if draft_tokens is None:
        draft_tokens = steps + 1
    declare_resolution(
        server_args,
        "handle_mlu_speculative_defaults",
        speculative_num_steps=steps,
        speculative_num_draft_tokens=draft_tokens,
        speculative_eagle_topk=topk,
    )
