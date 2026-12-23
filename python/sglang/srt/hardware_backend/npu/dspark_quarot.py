"""Select and scope NPU QuaRot adapters for dense DSpark drafts."""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.draft_quarot import (
    DraftQuaRotAdapter,
    ModelSlimRotation,
    Weights,
)

logger = logging.getLogger(__name__)

_DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS = frozenset(
    {"auto", "fastsafetensors", "mistral", "npcache", "pt", "safetensors"}
)


class GlmDSparkQuaRotAdapter(DraftQuaRotAdapter):
    @classmethod
    def try_create(cls, target_model_config, description, draft_model_config):
        if not envs.SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT.get():
            return None
        if description.get("is_rot_used") is not True:
            raise ValueError(
                "GLM DSpark QuaRot correction requires a ModelSlim QuaRot target"
            )
        return cls(ModelSlimRotation.from_target(target_model_config, description))


@dataclass(frozen=True)
class MiniMaxDSparkQuaRotAdapter(DraftQuaRotAdapter):
    original_model_path: Path
    draft_quantization = "mxfp8"

    @classmethod
    def try_create(cls, target_model_config, description, draft_model_config):
        if not cls._matches_export(description, draft_model_config):
            return None
        original = cls._resolve_original_model_path(draft_model_config)
        return cls(
            ModelSlimRotation.from_target(target_model_config, description), original
        )

    @classmethod
    def _matches_export(cls, description: dict, draft_model_config) -> bool:
        draft = getattr(draft_model_config, "hf_config", None)
        quant = getattr(draft_model_config, "hf_quant_config", None) or {}
        if (
            getattr(draft, "architectures", None) != ["DSparkMiniMaxDraftModel"]
            or quant.get("quant_method") != cls.draft_quantization
        ):
            return False
        # MiniMax can export a rotation map without an is_rot_used flag.
        if "is_rot_used" in description:
            return bool(description["is_rot_used"])
        return "quarot" in (description.get("optional") or {})

    @staticmethod
    def _resolve_original_model_path(draft_model_config) -> Path:
        original = Path(draft_model_config.model_path).resolve(strict=True).parent
        if (
            getattr(draft_model_config.hf_config, "dspark_use_local_vocab", False)
            or not (original / "model.safetensors.index.json").is_file()
        ):
            raise ValueError(
                "MiniMax QuaRot requires the original model's unmodified dspark/ "
                "directory with model.safetensors.index.json in its parent."
            )
        return original

    def prepare_weights(self, weights: Weights, vocab_size: int) -> Weights:
        return chain(weights, self._original_vocab(vocab_size))

    def _original_vocab(self, vocab_size: int) -> Weights:
        """Read only the original MiniMax tables. The target LM head also folds gamma."""
        from sglang.srt.model_loader.weight_utils import (
            read_safetensors_tensor,
            read_safetensors_weight_map,
        )

        root = self.original_model_path
        index = root / "model.safetensors.index.json"
        mapping = read_safetensors_weight_map(index)
        for name, key in (
            ("embed_tokens.weight", "language_model.model.embed_tokens.weight"),
            ("lm_head.weight", "language_model.lm_head.weight"),
        ):
            if key not in mapping:
                raise ValueError(f"Missing {key} in {index}")
            member = Path(mapping[key])
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Invalid MiniMax checkpoint member for {key}")
            path = (root / member).resolve(strict=True)
            # Hugging Face snapshots link shards to the same repository's blobs.
            in_repo_blobs = (
                root.parent.name == "snapshots"
                and path.parent == root.parent.parent / "blobs"
            )
            if not (path.is_relative_to(root) or in_repo_blobs):
                raise ValueError(f"Invalid MiniMax checkpoint member for {key}")
            table = read_safetensors_tensor(path, key)
            if (
                table.shape != (vocab_size, self.rotation.hidden_size)
                or table.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"Expected a matching BF16 MiniMax vocabulary for {key}"
                )
            yield "language_model.model.dspark." + name, table


# Each target explicitly opts in. Rotation metadata alone says nothing about
# the coordinate system of a separately exported draft.
# Ordered pairs allow different draft exports for the same target.
_DSPARK_ADAPTERS = (
    ("MiniMaxM3SparseForCausalLM", MiniMaxDSparkQuaRotAdapter),
    ("GlmMoeDsaForCausalLM", GlmDSparkQuaRotAdapter),
)


_config: ContextVar[Optional[DraftQuaRotAdapter]] = ContextVar(
    "dspark_quarot_config", default=None
)


def get_dspark_quarot_config() -> Optional[DraftQuaRotAdapter]:
    return _config.get()


@contextmanager
def dspark_quarot_scope(config: Optional[DraftQuaRotAdapter]):
    token = _config.set(config)
    try:
        yield
    finally:
        _config.reset(token)


def validate_dspark_quarot_draft_loader(
    *, load_format, weight_cache_mode: str = "off"
) -> None:
    """Reject draft loaders that can bypass the required FC conversion.

    The allowed formats all use ``DefaultModelLoader`` and call the draft
    model's ``load_weights`` method. Direct state-copy loaders would otherwise
    leave the FC in the original coordinate system while the runtime consumes
    rotated target hidden states.
    """
    if weight_cache_mode != "off":
        raise ValueError(
            "DSpark QuaRot correction does not support --weight-cache-mode="
            f"{weight_cache_mode!r}: the IPC draft loader bypasses "
            "draft load_weights()."
        )

    normalized = getattr(load_format, "value", load_format)
    normalized = "auto" if normalized is None else str(normalized).lower()
    if normalized not in _DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS:
        supported = ", ".join(sorted(_DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS))
        raise ValueError(
            "DSpark QuaRot correction requires a draft load format that "
            "calls draft load_weights() so the FC can be folded; "
            f"got {normalized!r}. Supported formats: {supported}."
        )


def log_dspark_quarot_runtime_status(*, draft_model) -> None:
    config = getattr(draft_model, "_dspark_quarot_config", None)
    enabled = config is not None
    owns_vocab = bool(getattr(draft_model, "uses_own_vocab_modules", False))
    local_embedding = (
        enabled
        and owns_vocab
        and getattr(draft_model, "embed_tokens", None) is not None
    )
    local_lm_head = (
        enabled and owns_vocab and getattr(draft_model, "lm_head", None) is not None
    )
    logger.info(
        "DSpark QuaRot runtime: enabled=%s q_path=%s "
        "draft_local_embedding=%s draft_local_lm_head=%s",
        enabled,
        config.rotation.path if enabled else None,
        local_embedding,
        local_lm_head,
    )


def build_dspark_quarot_config(
    *, device, target_model_config, target_model, draft_model_config
) -> Optional[DraftQuaRotAdapter]:
    if str(device).split(":", 1)[0] != "npu":
        return None
    hf_config = getattr(target_model_config, "hf_text_config", None)
    architectures = getattr(hf_config, "architectures", None)
    if not isinstance(architectures, (list, tuple)):
        return None
    quant_config = getattr(target_model, "quant_config", None)
    get_name = getattr(quant_config, "get_name", None)
    if not callable(get_name) or get_name() != "modelslim":
        return None
    description = getattr(quant_config, "quant_description", None) or {}
    for architecture, adapter in _DSPARK_ADAPTERS:
        if architecture in architectures:
            plan = adapter.try_create(
                target_model_config, description, draft_model_config
            )
            if plan is not None:
                return plan
    return None
