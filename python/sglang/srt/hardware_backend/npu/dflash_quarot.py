"""ModelSlim QuaRot coordinate adapter for unrotated DFlash/DFlash2 drafts on NPU.

ModelSlim QuaRot target checkpoints (e.g. GLM-5.3 W8A8) apply an orthogonal
global rotation ``Q`` to target embeddings, residual/hidden states, and the
``lm_head`` input space. Unrotated DFlash/DFlash2 draft checkpoints borrow the
target's ``embed_tokens`` and ``lm_head`` and consume target hidden features:

1. Load-time FC folding: each target-feature block ``F_i`` in ``fc.weight`` is
   folded with ``F_i @ Q`` in FP32 tiles (zero runtime overhead).
2. Input embedding unrotation: borrowed target embeddings ``e @ Q`` are mapped
   back into the draft's unrotated space via ``F.linear(embeds, Q)`` (``@ Q.T``).
3. Pre-head rotation: draft hidden states are mapped into the target ``lm_head``
   space via ``hidden @ Q`` while keeping unrotated hidden states for draft-side
   modules such as ``CandidateSelector``.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

_DEFAULT_QUAROT_RELPATH = "optional/quarot.safetensors"
_DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS = frozenset(
    {"auto", "fastsafetensors", "mistral", "npcache", "pt", "safetensors"}
)
_TRUE_MODES = frozenset({"1", "true", "yes", "on", "force"})
_FALSE_MODES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class DFlashQuaRotConfig:
    rotation_path: str
    hidden_size: int
    target_model_path: str


_config: ContextVar[Optional[DFlashQuaRotConfig]] = ContextVar(
    "dflash_quarot_config", default=None
)


def get_dflash_quarot_config() -> Optional[DFlashQuaRotConfig]:
    return _config.get()


@contextmanager
def dflash_quarot_scope(config: Optional[DFlashQuaRotConfig]):
    token = _config.set(config)
    try:
        yield
    finally:
        _config.reset(token)


def parse_dflash_quarot_mode(mode: Optional[str]) -> str:
    normalized = "auto" if mode is None else str(mode).strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized in _TRUE_MODES:
        return "on"
    if normalized in _FALSE_MODES:
        return "off"
    raise ValueError(
        "Invalid SGLANG_NPU_DFLASH_QUAROT value "
        f"{mode!r}; expected one of 'auto', '1'/'true'/'on', or '0'/'false'/'off'."
    )


def validate_dflash_quarot_draft_loader(
    *, load_format, weight_cache_mode: str = "off"
) -> None:
    """Reject draft loaders that bypass DFlashDraftModel.load_weights()."""
    if weight_cache_mode != "off":
        raise ValueError(
            "DFlash QuaRot correction does not support --weight-cache-mode="
            f"{weight_cache_mode!r}: the IPC draft loader bypasses "
            "DFlashDraftModel.load_weights()."
        )

    normalized = getattr(load_format, "value", load_format)
    normalized = "auto" if normalized is None else str(normalized).lower()
    if normalized not in _DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS:
        supported = ", ".join(sorted(_DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS))
        raise ValueError(
            "DFlash QuaRot correction requires a draft load format that calls "
            "DFlashDraftModel.load_weights() so fc.weight can be folded; "
            f"got {normalized!r}. Supported formats: {supported}."
        )


def _draft_checkpoint_uses_quarot(draft_model_config) -> bool:
    if draft_model_config is None:
        return False
    draft_path_str = getattr(draft_model_config, "model_path", None)
    if not isinstance(draft_path_str, str) or not draft_path_str:
        return False
    draft_path = Path(draft_path_str)
    if not draft_path.is_dir():
        return False
    for filename in ("quant_model_description.json",):
        desc_path = draft_path / filename
        if not desc_path.is_file():
            continue
        try:
            with open(desc_path, "r", encoding="utf-8") as f:
                desc = json.load(f)
            if isinstance(desc, dict) and desc.get("is_rot_used") is True:
                return True
        except Exception:
            logger.debug(
                "Ignoring unreadable draft quantization description: %s", desc_path
            )
    return False


def _resolve_global_rotation_relpath(
    description: dict, target_path: Path
) -> Optional[str]:
    optional = description.get("optional")
    if isinstance(optional, dict):
        quarot = optional.get("quarot")
        if isinstance(quarot, dict):
            rot_map = quarot.get("rotation_map")
            if isinstance(rot_map, dict):
                rel = rot_map.get("global_rotation")
                if rel is not None:
                    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
                        raise ValueError(
                            "QuaRot global_rotation must be a relative target file path"
                        )
                    return rel
    # Official ModelSlim checkpoints (e.g. GLM-5.3 W8A8) may export
    # is_rot_used=True with an empty "optional": {} dict while placing the
    # matrix at optional/quarot.safetensors.
    fallback = target_path / _DEFAULT_QUAROT_RELPATH
    if fallback.is_file():
        return _DEFAULT_QUAROT_RELPATH
    return None


def build_dflash_quarot_config(
    *,
    device,
    mode: Optional[str],
    target_model_config,
    target_model,
    draft_model_config=None,
) -> Optional[DFlashQuaRotConfig]:
    """Build DFlash QuaRot config for an unrotated draft paired with a ModelSlim QuaRot target."""
    parsed_mode = parse_dflash_quarot_mode(mode)
    if parsed_mode == "off" or str(device).split(":", 1)[0] != "npu":
        return None

    quant_config = getattr(target_model, "quant_config", None)
    get_name = getattr(quant_config, "get_name", None)
    is_modelslim = callable(get_name) and get_name() == "modelslim"
    description = getattr(quant_config, "quant_description", None)
    is_rot_target = (
        is_modelslim
        and isinstance(description, dict)
        and description.get("is_rot_used") is True
    )
    if not is_rot_target:
        if parsed_mode == "on":
            raise ValueError(
                "DFlash QuaRot correction was explicitly enabled, but the target "
                "model is not a ModelSlim QuaRot checkpoint (is_rot_used=True)."
            )
        return None

    if parsed_mode == "auto" and _draft_checkpoint_uses_quarot(draft_model_config):
        logger.info(
            "DFlash QuaRot auto-detection skipped: draft checkpoint already "
            "declares is_rot_used=True."
        )
        return None

    hf_config = getattr(target_model_config, "hf_text_config", None) or getattr(
        target_model_config, "hf_config", None
    )
    width = getattr(hf_config, "hidden_size", None)
    if type(width) is not int or width <= 0:
        raise ValueError("DFlash QuaRot target hidden_size must be a positive integer")

    raw_target_path = Path(target_model_config.model_path)
    if not raw_target_path.exists():
        try:
            from huggingface_hub import snapshot_download

            resolved_snapshot = snapshot_download(
                str(target_model_config.model_path),
                revision=getattr(target_model_config, "revision", None),
                local_files_only=True,
            )
            raw_target_path = Path(resolved_snapshot)
        except Exception as exc:
            if parsed_mode == "on":
                raise FileNotFoundError(
                    f"Could not resolve QuaRot target model path {target_model_config.model_path!r}"
                ) from exc
            logger.warning(
                "Could not resolve local snapshot for QuaRot target %s (%s); "
                "DFlash QuaRot correction is disabled.",
                target_model_config.model_path,
                exc,
            )
            return None
    target_path = raw_target_path.resolve(strict=True)
    relative_path = _resolve_global_rotation_relpath(description, target_path)
    if relative_path is None:
        if parsed_mode == "on":
            raise ValueError(
                "DFlash QuaRot target declares is_rot_used=True but has no "
                "global_rotation path in quant_model_description.json and no "
                f"{_DEFAULT_QUAROT_RELPATH} file under {target_path}."
            )
        logger.warning(
            "Target ModelSlim checkpoint declares is_rot_used=True, but no "
            "global_rotation safetensors was found under %s; DFlash QuaRot "
            "correction is disabled.",
            target_path,
        )
        return None

    rel_obj = Path(relative_path)
    if rel_obj.is_absolute() or ".." in rel_obj.parts:
        raise ValueError(
            f"QuaRot global_rotation path escapes target model directory: {relative_path!r}"
        )
    candidate_path = target_path / rel_obj
    rotation_path = candidate_path.resolve(strict=True)
    # Allow Hugging Face Hub cache symlinks from snapshots/<rev>/... into
    # sibling blobs/<hash>, while still rejecting arbitrary path escapes.
    hf_blobs_dir = (target_path.parent.parent / "blobs").resolve(strict=False)
    allowed_roots = [target_path]
    if candidate_path.is_symlink() and hf_blobs_dir.is_dir():
        allowed_roots.append(hf_blobs_dir)
    if not any(
        rotation_path == root or root in rotation_path.parents
        for root in allowed_roots
    ):
        raise ValueError(
            f"QuaRot global_rotation path escapes target model directory: {relative_path!r}"
        )

    with safe_open(str(rotation_path), framework="pt", device="cpu") as reader:
        if "global_rotation" not in reader.keys():
            if parsed_mode == "on":
                raise ValueError(f"Missing global_rotation tensor in {rotation_path}")
            return None
        shape = reader.get_slice("global_rotation").get_shape()
        if shape != [width, width]:
            raise ValueError(
                f"QuaRot global_rotation must have shape [{width}, {width}], "
                f"got {shape}: {rotation_path}"
            )

    return DFlashQuaRotConfig(
        rotation_path=str(rotation_path),
        hidden_size=width,
        target_model_path=str(target_path),
    )


def _read_global_rotation_fp32(config: DFlashQuaRotConfig) -> torch.Tensor:
    width = config.hidden_size
    with safe_open(config.rotation_path, framework="pt", device="cpu") as reader:
        if "global_rotation" not in reader.keys():
            raise ValueError(
                f"Missing global_rotation tensor in {config.rotation_path}"
            )
        q = reader.get_tensor("global_rotation")
    if q.shape != (width, width) or not q.is_floating_point():
        raise ValueError(
            "QuaRot global_rotation must be a floating hidden_size square matrix"
        )
    q = q.to(dtype=torch.float32, device="cpu")
    if not torch.isfinite(q).all():
        raise ValueError("QuaRot global_rotation contains non-finite FP32 values")
    return q


@torch.no_grad()
def load_dflash_quarot_matrix(
    config: DFlashQuaRotConfig, *, device, dtype: torch.dtype
) -> torch.Tensor:
    """Load the target's ``global_rotation`` matrix Q onto ``device`` in ``dtype``."""
    q = _read_global_rotation_fp32(config)
    return q.to(device=device, dtype=dtype).contiguous()


@torch.no_grad()
def fold_dflash_quarot_fc(
    weight: torch.Tensor, config: DFlashQuaRotConfig
) -> torch.Tensor:
    """Fold ``global_rotation`` Q into DFlash ``fc.weight`` blocks ``F_i @ Q``.

    Supports both full ``[hidden_size, K * hidden_size]`` weights and
    TP-column-sliced ``[out_slice, K * hidden_size]`` shards. Runs in FP32 tiles
    on CPU and returns a fresh CPU tensor in ``weight.dtype``.
    """
    width = config.hidden_size
    if (
        type(width) is not int
        or width <= 0
        or weight.ndim != 2
        or weight.shape[0] <= 0
        or weight.shape[1] == 0
        or weight.shape[1] % width != 0
        or not weight.is_floating_point()
    ):
        raise ValueError(
            "DFlash QuaRot FC weight must be floating [out_features, K * hidden_size], "
            f"got shape={tuple(weight.shape)} for hidden_size={width}"
        )

    started = time.monotonic()
    logger.info(
        "DFlash QuaRot correction: folding FC %s with Q=%s (target=%s) on CPU in FP32",
        tuple(weight.shape),
        config.rotation_path,
        config.target_model_path,
    )
    q = _read_global_rotation_fp32(config)
    folded = torch.empty(weight.shape, dtype=weight.dtype, device="cpu")
    num_rows = weight.shape[0]
    for start in range(0, weight.shape[1], width):
        for row in range(0, num_rows, 128):
            row_end = min(row + 128, num_rows)
            source = (
                weight[row:row_end, start : start + width]
                .detach()
                .to(device="cpu", dtype=torch.float32)
            )
            if not torch.isfinite(source).all():
                raise ValueError("DFlash FC weight contains non-finite FP32 values")
            converted = (source @ q).to(dtype=weight.dtype)
            if not torch.isfinite(converted).all():
                raise ValueError("DFlash folded FC weight contains non-finite values")
            folded[row:row_end, start : start + width].copy_(converted)
    logger.info(
        "DFlash FC load-time Q folding finished in %.3f seconds",
        time.monotonic() - started,
    )
    return folded


def log_dflash_quarot_runtime_status(
    *, mode: Optional[str], draft_model
) -> None:
    config = getattr(draft_model, "_dflash_quarot_config", None)
    enabled = config is not None
    logger.info(
        "DFlash QuaRot runtime: mode=%s enabled=%s q_path=%s has_runtime_q=%s",
        mode,
        enabled,
        config.rotation_path if enabled else None,
        getattr(draft_model, "_quarot_q", None) is not None,
    )
