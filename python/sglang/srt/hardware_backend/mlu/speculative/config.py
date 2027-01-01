"""MLU speculative decoding configuration."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.arg_groups.model_override_base import ResolvingConfig
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


def _has_external_draft(cfg: ResolvingConfig) -> bool:
    return cfg.speculative_draft_model_path not in (None, cfg.model_path)


def _validate_external_draft(cfg: ResolvingConfig) -> None:
    from sglang.srt.arg_groups.speculative_hook import _load_draft_hf_config
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import attn_dp_enabled_of

    draft = _load_draft_hf_config(cfg)
    if is_deepseek_dsa(draft):
        raise NotImplementedError(
            "MLU DSA supports a bundled NextN head or a dense external draft."
        )
    if cfg.speculative_algorithm == "EAGLE" and attn_dp_enabled_of(cfg):
        raise ValueError(
            "MLU DSA external EAGLE drafts do not support attention DP. "
            "The draft uses full TP while its KV pool uses attention TP."
        )
    if (
        cfg.speculative_algorithm == "STANDALONE"
        and cfg.speculative_token_map is not None
    ):
        raise ValueError(
            "MLU DSA STANDALONE requires a shared vocabulary without a token map."
        )
    if (
        cfg.speculative_draft_attention_backend == "triton"
        and envs.SGLANG_USE_HND_KVCACHE.get()
    ):
        raise ValueError(
            "Triton draft attention on MLU requires SGLANG_USE_HND_KVCACHE=0."
        )


def _validate_dsa_target(
    cfg: ResolvingConfig,
    *,
    hf: Any,
    attention_backends: tuple[str | None, str | None],
    external_draft: bool,
) -> None:
    from sglang.srt.configs.model_config import get_dsa_index_kpool
    from sglang.srt.runtime_context import attn_tp_size_of

    supported_architectures = (
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "GlmMoeDsaForCausalLM",
    )
    if (
        hf.architectures[0] not in supported_architectures
        or attention_backends != ("mlu", "mlu")
        or get_dsa_index_kpool(hf) != 1
    ):
        raise NotImplementedError(
            "MLU DSA speculation requires DeepSeek V3.2 or GLM MoE DSA with "
            "native MLU attention and index_kpool=1."
        )
    algorithm = cfg.speculative_algorithm
    if algorithm == "EAGLE" and cfg.speculative_token_map is not None:
        # NextN and EAGLE index the target head with global token IDs.
        head_tp = attn_tp_size_of(cfg) if cfg.enable_dp_lm_head else cfg.tp_size
        if head_tp > 1:
            raise ValueError(
                "MLU DSA NextN and EAGLE require an unsharded LM head "
                "when using --speculative-token-map."
            )
    if external_draft:
        _validate_external_draft(cfg)
        return

    if algorithm != "EAGLE":
        raise ValueError(
            f"MLU DSA {algorithm} requires an external --speculative-draft-model-path."
        )
    layers = getattr(hf, "num_nextn_predict_layers", None)
    if layers != 1:
        raise ValueError(
            f"MLU DSA requires num_nextn_predict_layers=1, got {layers!r}."
        )


def validate_dsa_draft_model(
    target_runner: ModelRunner,
    draft_runner: ModelRunner,
    algorithm: SpeculativeAlgorithm,
) -> None:
    """Check the resolved draft architecture and head layout before weight sharing."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if not is_deepseek_dsa(target_runner.model_config.hf_config):
        return
    if algorithm.is_standalone():
        arch = draft_runner.model_config.hf_config.architectures[0]
        if (
            arch.endswith(("NextN", "MTP", "Eagle", "Eagle3"))
            or arch == "Eagle3DeepseekV2ForCausalLM"
        ):
            raise ValueError(
                "MLU DSA STANDALONE requires an independent draft model. "
                f"{arch} requires target hidden states."
            )
    if (
        algorithm.is_eagle3()
        and getattr(draft_runner.model, "load_lm_head_from_target", False)
        and target_runner.model.lm_head.tp_size != draft_runner.model.lm_head.tp_size
    ):
        raise ValueError(
            "MLU DSA EAGLE3 requires matching TP layouts to share the target LM head. "
            "Use --enable-dp-lm-head with attention DP or a draft with its own LM head."
        )


def validate_speculative_config(cfg: ResolvingConfig) -> None:
    """Check the model-selected speculative settings."""
    from sglang.srt.arg_groups.model_override_base import (
        attention_backends_of,
        model_config_of,
    )
    from sglang.srt.configs.model_config import is_deepseek_dsa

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
    if topk < 1:
        raise ValueError("MLU speculative decoding requires positive topk.")
    if attention_backends != ("triton", "triton") and topk != 1:
        raise ValueError("Native MLU speculative decoding requires topk=1.")
    hf = model_config_of(cfg).hf_config
    dsa_target = is_deepseek_dsa(hf)
    external_draft = dsa_target and _has_external_draft(cfg)
    if dsa_target:
        _validate_dsa_target(
            cfg,
            hf=hf,
            attention_backends=attention_backends,
            external_draft=external_draft,
        )
    draft_backend = cfg.speculative_draft_attention_backend
    if draft_backend is not None:
        matches_target = attention_backends == (draft_backend, draft_backend)
        allow_triton_draft = external_draft and draft_backend == "triton"
        if not (matches_target or allow_triton_draft):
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
    if (
        cfg.speculative_draft_window_size is not None
        and (draft_backend or attention_backends[1]) != "triton"
    ):
        logger.warning(
            "--speculative-draft-window-size=%s is ignored by the native MLU "
            "multi-step draft backend.",
            cfg.speculative_draft_window_size,
        )


def _resolve_dsa_draft_defaults(
    server_args: ServerArgs, cfg: ResolvingConfig
) -> dict[str, str | None]:
    if cfg.speculative_algorithm not in ("NEXTN", "EAGLE") or _has_external_draft(cfg):
        return {}

    from sglang.srt.arg_groups.speculative_hook import _target_download_default_revision

    revision = cfg.revision or _target_download_default_revision(server_args) or "main"
    if cfg.speculative_draft_model_revision not in (None, revision):
        raise ValueError(
            "MLU DSA uses bundled NextN. --speculative-draft-model-revision "
            f"{cfg.speculative_draft_model_revision!r} must match --revision {revision!r}."
        )
    if cfg.speculative_draft_model_path is not None:
        # An explicit path would default to main during alias resolution.
        return {"speculative_draft_model_path": None}
    return {}


def set_speculative_defaults(server_args: ServerArgs) -> None:
    """Resolve draft parameters for MLU speculative decoding."""
    from sglang.srt.arg_groups.model_override_base import (
        model_config_of,
        resolving_view,
    )
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.configs.model_config import is_deepseek_dsa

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
    hf = model_config_of(server_args).hf_config
    draft_defaults = (
        _resolve_dsa_draft_defaults(server_args, cfg) if is_deepseek_dsa(hf) else {}
    )
    steps = cfg.speculative_num_steps
    if steps is None:
        from sglang.srt.arg_groups.speculative_hook import (
            _auto_choose_speculative_params,
        )

        steps, _, _ = _auto_choose_speculative_params(server_args, hf.architectures[0])
    draft_tokens = cfg.speculative_num_draft_tokens
    if draft_tokens is None:
        draft_tokens = steps + 1
    declare_resolution(
        server_args,
        "handle_mlu_speculative_defaults",
        **draft_defaults,
        speculative_num_steps=steps,
        speculative_num_draft_tokens=draft_tokens,
        speculative_eagle_topk=topk,
    )
