from __future__ import annotations

import copy
import json
import logging
from typing import TYPE_CHECKING, Any, List, Optional

import msgspec

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_model,
    get_spec,
)
from sglang.srt.speculative.dflash_utils import (
    DFlashDraftConfig,
    get_dflash_attention_sliding_window_size,
    parse_dflash_draft_config,
)
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

DEFAULT_DSPARK_GAMMA = 7
SUPPORTED_DSPARK_MARKOV_HEAD_TYPES = ("vanilla", "gated", "rnn", "rnn_hidden")

# The dsv4 self-drafting checkpoint runs its draft attention on the dedicated
# DeepSeek-V4 backend instead of the generic draft-backend fallback.
DSV4_DRAFT_ATTENTION_BACKEND = "dsv4"


def get_dspark_sample_from_anchor(draft_hf_config: Any) -> bool:
    """Return whether a DSpark checkpoint samples the anchor query row."""
    return bool(_cfg_get(draft_hf_config, "sample_from_anchor", True))


def builds_confidence_head(draft_hf_config: Any) -> bool:
    """Whether the draft builds its trained confidence head; ragged verify
    without one takes its confidences from the online acceptance estimator."""
    if read_ragged_verify_mode() is RaggedVerifyMode.STATIC:
        return False
    enabled = _cfg_get(draft_hf_config, "enable_confidence_head")
    if enabled is False or envs.SGLANG_DSPARK_USE_ONLINE_ESTIMATOR.get():
        return False
    if enabled is None:
        logger.warning(
            "DSpark draft config has no enable_confidence_head field; treating the "
            "confidence head as enabled."
        )
    return True


def draft_uses_compressed_kv_attention() -> bool:
    from sglang.srt.configs.model_config import uses_compressed_kv_attention

    draft_model_path = get_spec().speculative_draft_model_path
    if not draft_model_path:
        return False
    draft_hf_config = load_dspark_hf_config(
        draft_model_path,
        trust_remote_code=get_model().trust_remote_code,
        revision=get_spec().speculative_draft_model_revision,
        model_override_args=json.loads(get_model().json_model_override_args),
        model_config_parser=get_model().model_config_parser,
        target_model_path=get_model().model_path,
        target_revision=get_model().revision,
    )
    return draft_hf_config is not None and uses_compressed_kv_attention(draft_hf_config)


def draft_attention_traits(
    *,
    draft_model_path: Optional[str],
    trust_remote_code: bool,
    revision: Optional[str],
    json_model_override_args: str,
    model_config_parser: Any,
    target_model_path: Optional[str],
    target_revision: Optional[str],
) -> Optional[tuple[bool, bool]]:
    """(is_mla, has_sliding_window) of the DSpark draft checkpoint, None if none is named."""
    from sglang.srt.configs.model_config import translated_dspark_draft_config

    if not draft_model_path:
        return None
    draft_hf_config = load_dspark_hf_config(
        draft_model_path,
        trust_remote_code=trust_remote_code,
        revision=revision,
        model_override_args=json.loads(json_model_override_args),
        model_config_parser=model_config_parser,
        target_model_path=target_model_path,
        target_revision=target_revision,
    )
    if draft_hf_config is None:
        return None
    draft_hf_config = translated_dspark_draft_config(draft_hf_config)
    return (
        _is_mla_draft(
            draft_hf_config=draft_hf_config,
            dflash_config=parse_dflash_draft_config(draft_hf_config=draft_hf_config),
        ),
        get_dflash_attention_sliding_window_size(draft_hf_config) is not None,
    )


def runtime_draft_attention_traits() -> tuple[bool, bool]:
    return draft_attention_traits(
        draft_model_path=get_spec().speculative_draft_model_path,
        trust_remote_code=get_model().trust_remote_code,
        revision=get_spec().speculative_draft_model_revision,
        json_model_override_args=get_model().json_model_override_args,
        model_config_parser=get_model().model_config_parser,
        target_model_path=get_model().model_path,
        target_revision=get_model().revision,
    ) or (False, False)


def dspark_gamma_from_num_draft_tokens(num_draft_tokens: int) -> int:
    gamma = int(num_draft_tokens) - 1
    if gamma < 1:
        raise ValueError(
            "DSpark speculative_num_draft_tokens must be >= 2 (= gamma + 1), "
            f"got {num_draft_tokens}."
        )
    return gamma


class DSparkDraftConfig(msgspec.Struct, frozen=True):
    num_hidden_layers: Optional[int]
    num_target_layers: Optional[int]
    gamma: Optional[int]
    target_layer_ids: Optional[List[int]]
    mask_token: str
    mask_token_id: Optional[int]
    markov_rank: int
    markov_head_type: Optional[str]
    is_mla: bool = False

    def resolve_gamma(self, *, default: Optional[int] = None) -> Optional[int]:
        return self.gamma if self.gamma is not None else default

    def require_markov(self) -> bool:
        return int(self.markov_rank) > 0


class DSparkRuntimeConfig(msgspec.Struct, frozen=True):
    gamma: int
    verify_num_draft_tokens: int
    mask_token_id: int


def resolve_runtime_config(
    *,
    draft_hf_config: Any,
    speculative_num_draft_tokens: Optional[int],
    target_vocab_size: int,
) -> DSparkRuntimeConfig:
    """Resolve and validate the worker-facing DSpark runtime knobs (gamma,
    verify window, mask token) from the draft checkpoint config, with
    server_args.speculative_num_draft_tokens taking precedence for gamma."""
    draft_config = parse_dspark_draft_config(draft_hf_config=draft_hf_config)
    if not draft_config.require_markov():
        raise ValueError(
            "DSpark draft requires markov_rank > 0; got "
            f"markov_rank={draft_config.markov_rank}."
        )

    if speculative_num_draft_tokens is None:
        gamma = int(draft_config.resolve_gamma(default=None) or 0)
        if gamma < 1:
            raise ValueError(
                "DSpark could not resolve gamma from the draft config and "
                "speculative_num_draft_tokens is unset."
            )
    else:
        gamma = dspark_gamma_from_num_draft_tokens(int(speculative_num_draft_tokens))
        config_gamma = draft_config.resolve_gamma(default=None)
        if config_gamma is not None and int(config_gamma) != gamma:
            logger.warning(
                "DSpark gamma mismatch: using gamma=%s (from "
                "speculative_num_draft_tokens=%s) but draft config block_size=%s.",
                gamma,
                speculative_num_draft_tokens,
                config_gamma,
            )

    if draft_config.mask_token_id is None:
        raise ValueError(
            "DSpark requires mask_token_id to be set in the draft model config."
        )
    mask_token_id = int(draft_config.mask_token_id)
    if mask_token_id >= target_vocab_size:
        raise ValueError(
            f"DSpark mask_token_id={mask_token_id} is outside the target "
            f"vocab size {target_vocab_size}."
        )

    return DSparkRuntimeConfig(
        gamma=gamma,
        verify_num_draft_tokens=gamma + 1,
        mask_token_id=mask_token_id,
    )


def normalize_dspark_draft_hf_config(draft_hf_config: Any) -> Any:
    """The draft's own config, from the config its checkpoint path loads; a
    draft bundled in the target checkpoint takes its config from the target's."""
    if _cfg_get(draft_hf_config, "architectures", []) == ["DSparkMiniMaxDraftModel"]:
        from sglang.srt.configs.minimax_vl import configure_minimax_m3_dspark

        return configure_minimax_m3_dspark(draft_hf_config)
    text_config = _get_text_config(draft_hf_config)
    if _cfg_get(
        text_config, "model_type"
    ) == "mistral_large_4" and checkpoint_bundles_dspark_draft(text_config):
        from sglang.srt.hf_transformers.mistral_utils import (
            mistral_large_4_dspark_draft_config,
        )

        return mistral_large_4_dspark_draft_config(text_config)
    return draft_hf_config


def read_draft_checkpoint_config(*, server_args: ServerArgs) -> DSparkDraftConfig:
    """Load and normalize the DSpark draft checkpoint configuration.

    Reads the *resolving* configuration, not the bags: the speculative hook
    calls this from inside resolution, where no bag exists yet -- and the
    caller swallows exceptions, so a bag read here does not fail loudly, it
    silently drops the checkpoint's gamma and the cross-check with
    `--speculative-num-draft-tokens` along with it.
    """

    resolving = resolved_view(server_args)
    draft_hf_config = load_dspark_hf_config(
        resolving.speculative_draft_model_path,
        trust_remote_code=resolving.trust_remote_code,
        revision=resolving.speculative_draft_model_revision,
        model_override_args=json.loads(resolving.json_model_override_args),
        model_config_parser=getattr(resolving, "model_config_parser", "auto"),
        target_model_path=getattr(resolving, "model_path", None),
        target_revision=getattr(resolving, "revision", None),
    )
    return parse_dspark_draft_config(
        draft_hf_config=normalize_dspark_draft_hf_config(draft_hf_config)
    )


def checkpoint_bundles_dspark_draft(hf_config: Any) -> bool:
    """The checkpoint carries a bundled DSpark draft head, marked by the
    prefixed dspark_* keys on the target hf config. Single source of truth
    for the bundling convention (draft-path defaulting, draft-arch remap)."""
    from sglang.srt.configs.inkling2 import INKLING2_ARCHS

    if _cfg_get(hf_config, "architectures", None) in [[a] for a in INKLING2_ARCHS]:
        return _cfg_get(hf_config, "mtp_config", None) is not None
    return is_namespaced_dspark_bundle(hf_config) or any(
        _cfg_get(hf_config, key, None) is not None
        for key in (
            "dspark_block_size",
            "dspark_markov_rank",
            "dspark_noise_token_id",
            "dspark_target_layer_ids",
        )
    )


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _get_text_config(config: Any) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get("text_config", config)
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return text_config
    return config


def _get_nested_config(config: Any, key: str) -> dict:
    cfg = _cfg_get(config, key, None)
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg
    try:
        return dict(cfg)
    except Exception:
        return {}


def _get_dspark_config(config: Any) -> dict:
    # Published DSpark drafts nest their fields under dflash_config.
    return {
        **_get_nested_config(config, "dflash_config"),
        **_get_nested_config(config, "dspark_config"),
    }


def is_namespaced_dspark_bundle(config: Any) -> bool:
    return (
        _cfg_get(config, "dspark_bundle_format") == "namespaced_safetensors"
        and _cfg_get(config, "dspark_bundle_version") == 1
        and bool(_get_nested_config(config, "dspark_config"))
    )


def load_dspark_hf_config(
    model_path: str,
    *,
    trust_remote_code: bool,
    revision: Optional[str],
    model_override_args: dict,
    model_config_parser: str = "auto",
    target_model_path: Optional[str] = None,
    target_revision: Optional[str] = None,
) -> Any:
    from transformers.utils import cached_file

    from sglang.srt.hf_transformers import get_config

    try:
        sidecar = cached_file(model_path, "dspark_config.json", revision=revision)
    except (OSError, ValueError):
        sidecar = None
    if sidecar is not None:
        with open(sidecar) as source:
            metadata = json.load(source)
        if (
            metadata.get("dspark_bundle_format") == "namespaced_safetensors"
            and metadata.get("dspark_bundle_version") == 1
            and metadata.get("dspark_config")
        ):
            if target_model_path is None:
                raise ValueError(
                    "A separate namespaced DSpark draft requires its target config."
                )
            config = copy.deepcopy(
                get_config(
                    target_model_path,
                    trust_remote_code=trust_remote_code,
                    revision=target_revision,
                    model_override_args=model_override_args,
                    model_config_parser=model_config_parser,
                )
            )
            for key, value in metadata.items():
                setattr(config, key, value)
            return config
    return get_config(
        model_path,
        trust_remote_code=trust_remote_code,
        revision=revision,
        model_override_args=model_override_args,
        model_config_parser=model_config_parser,
    )


def resolve_namespaced_dspark_draft_config(config: Any) -> Optional[Any]:
    """Build the draft's language config without mutating the cached target."""
    if not is_namespaced_dspark_bundle(config):
        return None
    from sglang.srt.hf_transformers.common import get_hf_text_config

    isolated = copy.deepcopy(config)
    draft_fields = _get_nested_config(isolated, "dspark_config")
    if not draft_fields.get("architectures"):
        raise ValueError("Namespaced DSpark requires dspark_config.architectures.")
    text = get_hf_text_config(isolated)
    # Retain wrapper quantization until ModelConfig resolves the draft override.
    if getattr(text, "quantization_config", None) is None:
        text.quantization_config = getattr(isolated, "quantization_config", None)
    for key, value in draft_fields.items():
        setattr(text, key, value)
    if isinstance(draft_fields.get("attention_type"), str):
        text.full_attention_type = draft_fields["attention_type"]
        text.attention_type = 1
    if draft_fields.get("attention_type") == "mla" and draft_fields[
        "architectures"
    ] == ["LingV3ForCausalLMDSparkMLA"]:
        # Only the target owns a sparse indexer and hybrid state. This copy
        # still carries the target's fields when the draft comes from a sidecar.
        text.swa_window_size = draft_fields.get("swa_window_size")
        text.index_compress_ratio = 1
        text.index_weighted_pooling = False
        text.index_topk = None
        text.use_attention_residual = False
        text.attention_residual_block_size = 0
        text.attn_res_split_attn_mlp = False
        text.layer_group_size = 1
        text.use_kda = False
        text.short_conv_kernel_size = None
        if "linear_layer_ids" in vars(text):
            text.linear_layer_ids = []
    text.dspark_bundle_format = isolated.dspark_bundle_format
    text.dspark_bundle_version = isolated.dspark_bundle_version
    text.dspark_config = draft_fields
    return text


def _is_mla_draft(*, draft_hf_config: Any, dflash_config: DFlashDraftConfig) -> bool:
    """Whether an already translated draft config builds MLA attention."""
    return dflash_config.is_mla or (
        "LingV3ForCausalLMDSparkMLA"
        in (_cfg_get(draft_hf_config, "architectures", []) or [])
        and _cfg_get(draft_hf_config, "full_attention_type") == "mla"
    )


def parse_dspark_draft_config(*, draft_hf_config: Any) -> DSparkDraftConfig:
    from sglang.srt.configs.inkling2 import INKLING2_ARCHS

    if _cfg_get(draft_hf_config, "architectures", None) in [
        [a] for a in INKLING2_ARCHS
    ]:
        from sglang.srt.configs.inkling2 import (
            Inkling2MTPConfig,
            inkling2_config_from_dict,
        )

        if isinstance(draft_hf_config, dict):
            draft_hf_config = inkling2_config_from_dict(draft_hf_config)
        draft_hf_config = Inkling2MTPConfig.from_target(draft_hf_config)
    projected = resolve_namespaced_dspark_draft_config(draft_hf_config)
    if projected is not None:
        draft_hf_config = projected
    base = parse_dflash_draft_config(draft_hf_config=draft_hf_config)

    dspark_cfg = _get_dspark_config(draft_hf_config)
    text_config = _get_text_config(draft_hf_config)

    prefixed_block_size = _cfg_get(draft_hf_config, "dspark_block_size", None)
    prefixed_markov_rank = _cfg_get(draft_hf_config, "dspark_markov_rank", None)
    prefixed_markov_head_type = _cfg_get(
        draft_hf_config, "dspark_markov_head_type", None
    )
    prefixed_noise_token_id = _cfg_get(draft_hf_config, "dspark_noise_token_id", None)
    prefixed_target_layer_ids = _cfg_get(
        draft_hf_config, "dspark_target_layer_ids", None
    )
    uses_prefixed = any(
        value is not None
        for value in (
            prefixed_block_size,
            prefixed_markov_rank,
            prefixed_noise_token_id,
            prefixed_target_layer_ids,
        )
    )

    raw_markov_rank = (
        prefixed_markov_rank
        if prefixed_markov_rank is not None
        else dspark_cfg.get(
            "markov_rank",
            _cfg_get(
                text_config, "markov_rank", _cfg_get(draft_hf_config, "markov_rank", 0)
            ),
        )
    )
    markov_rank = int(raw_markov_rank) if raw_markov_rank is not None else 0
    if markov_rank < 0:
        raise ValueError(f"DSpark markov_rank must be >= 0, got {markov_rank}.")

    markov_head_type = (
        prefixed_markov_head_type
        if prefixed_markov_head_type is not None
        else dspark_cfg.get(
            "markov_head_type",
            _cfg_get(
                text_config,
                "markov_head_type",
                _cfg_get(draft_hf_config, "markov_head_type", None),
            ),
        )
    )
    if markov_rank > 0 and markov_head_type is None and not uses_prefixed:
        raise ValueError(
            "DSpark requires markov_head_type when markov_rank > 0, got None."
        )
    if markov_head_type is not None:
        markov_head_type = str(markov_head_type).lower()
        if markov_head_type not in SUPPORTED_DSPARK_MARKOV_HEAD_TYPES:
            raise ValueError(
                f"Unsupported DSpark markov_head_type={markov_head_type!r}. "
                f"Supported: {SUPPORTED_DSPARK_MARKOV_HEAD_TYPES}."
            )

    raw_mask_token_id = (
        prefixed_noise_token_id
        if prefixed_noise_token_id is not None
        else dspark_cfg.get(
            "mask_token_id",
            _cfg_get(
                text_config,
                "mask_token_id",
                _cfg_get(draft_hf_config, "mask_token_id", base.mask_token_id),
            ),
        )
    )
    mask_token_id = int(raw_mask_token_id) if raw_mask_token_id is not None else None
    if mask_token_id is not None and mask_token_id < 0:
        raise ValueError(
            f"DSpark mask_token_id must be non-negative, got {mask_token_id}."
        )

    gamma = (
        int(prefixed_block_size) if prefixed_block_size is not None else base.block_size
    )

    if prefixed_target_layer_ids is not None:
        if not isinstance(prefixed_target_layer_ids, (list, tuple)) or not len(
            prefixed_target_layer_ids
        ):
            raise ValueError(
                "DSpark dspark_target_layer_ids must be a non-empty list of ints, "
                f"got {prefixed_target_layer_ids!r}."
            )
        target_layer_ids: Optional[List[int]] = [
            int(x) for x in prefixed_target_layer_ids
        ]
    else:
        target_layer_ids = base.target_layer_ids

    return DSparkDraftConfig(
        num_hidden_layers=base.num_hidden_layers,
        num_target_layers=base.num_target_layers,
        gamma=gamma,
        target_layer_ids=target_layer_ids,
        mask_token=base.mask_token,
        mask_token_id=mask_token_id,
        markov_rank=markov_rank,
        markov_head_type=markov_head_type,
        is_mla=_is_mla_draft(draft_hf_config=draft_hf_config, dflash_config=base),
    )
