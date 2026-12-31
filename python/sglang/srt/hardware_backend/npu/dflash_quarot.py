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
import os
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from typing import Optional

import msgspec
import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

_DEFAULT_QUAROT_RELPATH = "optional/quarot.safetensors"
_DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS = frozenset(
    {"auto", "fastsafetensors", "mistral", "npcache", "pt", "safetensors"}
)
_TRUE_MODES = frozenset({"1", "true", "yes", "on", "force"})
_FALSE_MODES = frozenset({"0", "false", "no", "off"})
_CHECKPOINT_WEIGHT_SUFFIXES = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".npz"}
)
_CHECKPOINT_WEIGHT_INDEX_SUFFIXES = (
    ".safetensors.index.json",
    ".bin.index.json",
)


class DFlashQuaRotConfig(msgspec.Struct, frozen=True):
    rotation_path: str
    hidden_size: int
    target_model_path: str
    mode: str = "auto"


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

    normalized = load_format.value if isinstance(load_format, Enum) else load_format
    normalized = "auto" if normalized is None else str(normalized).lower()
    if normalized not in _DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS:
        supported = ", ".join(sorted(_DRAFT_LOAD_FORMATS_CALLING_LOAD_WEIGHTS))
        raise ValueError(
            "DFlash QuaRot correction requires a draft load format that calls "
            "DFlashDraftModel.load_weights() so fc.weight can be folded; "
            f"got {normalized!r}. Supported formats: {supported}."
        )


def _resolve_local_model_dir(
    model_config, *, download_dir: Optional[str] = None
) -> Optional[Path]:
    model_path_str = getattr(model_config, "model_path", None)
    if not isinstance(model_path_str, str) or not model_path_str:
        return None
    raw_path = Path(model_path_str)
    if raw_path.is_dir():
        return raw_path.resolve(strict=True)
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        return None

    revision = getattr(model_config, "revision", None)
    cache_candidates = (download_dir, None) if download_dir else (None,)
    for cache_dir in cache_candidates:
        kwargs = {"revision": revision, "local_files_only": True}
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
        try:
            resolved_snapshot = snapshot_download(model_path_str, **kwargs)
            resolved_path = Path(resolved_snapshot)
            if resolved_path.is_dir():
                return resolved_path.resolve(strict=True)
        except Exception:
            continue
    return None


def _resolve_safe_rotation_path(model_dir: Path, relative_path: str) -> Path:
    rel_obj = Path(relative_path)
    if rel_obj.is_absolute() or ".." in rel_obj.parts:
        raise ValueError(
            f"QuaRot global_rotation path escapes model directory: {relative_path!r}"
        )
    candidate_path = model_dir / rel_obj
    rotation_path = candidate_path.resolve(strict=True)
    # Allow Hugging Face Hub cache symlinks from snapshots/<rev>/... into
    # sibling blobs/<hash>, while still rejecting arbitrary path escapes.
    hf_blobs_dir = (model_dir.parent.parent / "blobs").resolve(strict=False)
    allowed_roots = [model_dir]
    if candidate_path.is_symlink() and hf_blobs_dir.is_dir():
        allowed_roots.append(hf_blobs_dir)
    if not any(
        rotation_path == root or root in rotation_path.parents
        for root in allowed_roots
    ):
        raise ValueError(
            f"QuaRot global_rotation path escapes model directory: {relative_path!r}"
        )
    return rotation_path


def _is_hf_hub_offline_or_readonly() -> bool:
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in _TRUE_MODES:
        return True
    try:
        import huggingface_hub.constants as hf_constants

        if bool(hf_constants.HF_HUB_OFFLINE):
            return True
    except Exception:
        pass
    try:
        from sglang.srt.environ import envs

        if envs.SGLANG_HF_CACHE_READ_ONLY.get():
            return True
    except Exception:
        pass
    return False


def _snapshot_has_checkpoint_weights(model_dir: Optional[Path]) -> bool:
    """Return True if ``model_dir`` contains checkpoint weight or index files."""
    if model_dir is None or not model_dir.is_dir():
        return False
    try:
        for entry in model_dir.iterdir():
            if not entry.is_file():
                continue
            name_lower = entry.name.lower()
            if (
                entry.suffix.lower() in _CHECKPOINT_WEIGHT_SUFFIXES
                or name_lower.endswith(_CHECKPOINT_WEIGHT_INDEX_SUFFIXES)
            ):
                return True
    except OSError:
        return False
    return False


def _read_json_dict(path: Path) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        logger.debug("Ignoring unreadable draft quantization description: %s", path)
    return None


def _try_fetch_hf_repo_file(
    *,
    repo_id: str,
    filename: str,
    revision: Optional[str] = None,
    download_dir: Optional[str] = None,
) -> tuple[Optional[Path], str]:
    """Fetch a single metadata/rotation file for a Hub repo.

    Returns ``(path, "found")``, ``(None, "not_found")`` when the remote repo
    confirms the file does not exist, or ``(None, "unavailable")`` when offline,
    read-only, or the Hub request fails.
    """
    if _is_hf_hub_offline_or_readonly():
        return None, "unavailable"
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import (
            EntryNotFoundError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except Exception:
        return None, "unavailable"

    kwargs = {
        "repo_id": repo_id,
        "filename": filename,
        "revision": revision,
        "local_files_only": False,
    }
    if download_dir is not None:
        kwargs["cache_dir"] = download_dir

    try:
        fetched = hf_hub_download(**kwargs)
    except (LocalEntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
        return None, "unavailable"
    except EntryNotFoundError:
        return None, "not_found"
    except Exception as exc:
        logger.debug(
            "Could not fetch %s for repo %s from Hub: %s",
            filename,
            repo_id,
            exc,
        )
        return None, "unavailable"

    fetched_path = Path(fetched)
    if fetched_path.is_file():
        return fetched_path, "found"
    return None, "unavailable"


def _extract_explicit_global_rotation_relpath(description: dict) -> Optional[str]:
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
                    if ".." in Path(rel).parts:
                        raise ValueError(
                            f"QuaRot global_rotation path escapes model directory: {rel!r}"
                        )
                    return rel
    return None


def _extract_inline_modelslim_description(
    draft_model_config,
    *,
    draft_path: Optional[Path] = None,
) -> Optional[dict]:
    """Return populated inline ModelSlim quantization metadata if present.

    Matches ``model_loader/weight_utils.py``: when ``hf_config`` (or
    ``config.json``) carries populated inline ModelSlim quantization metadata
    (keys beyond ``quant_method``), the production loader uses it directly
    without requiring a ``quant_model_description.json`` sidecar.
    """
    from sglang.srt.model_loader.checkpoint_quantization import (
        resolve_checkpoint_quant_spec,
    )

    draft_quant_method = getattr(draft_model_config, "quantization", None)
    candidates = []
    for attr in ("hf_config", "hf_text_config"):
        cfg = getattr(draft_model_config, attr, None)
        if cfg is not None:
            candidates.append(cfg)
    if not candidates and draft_path is not None:
        config_json = draft_path / "config.json"
        if config_json.is_file():
            loaded = _read_json_dict(config_json)
            if loaded is not None:
                candidates.append(loaded)

    for candidate in candidates:
        declared_method = None
        inline_cfg = None
        try:
            spec = resolve_checkpoint_quant_spec(candidate)
            if spec is not None:
                declared_method = spec.declared_method
                inline_cfg = spec.config
        except TypeError:
            raw_quant = getattr(candidate, "quantization_config", None)
            if isinstance(raw_quant, Mapping):
                inline_cfg = dict(raw_quant)
                method = inline_cfg.get("quant_method")
                declared_method = method if isinstance(method, str) else None
        if not isinstance(inline_cfg, dict):
            continue
        is_modelslim = (
            declared_method == "modelslim"
            or draft_quant_method == "modelslim"
            or "is_rot_used" in inline_cfg
        )
        if is_modelslim and bool(inline_cfg.keys() - {"quant_method"}):
            return inline_cfg
    return None


def _inspect_draft_quarot_state(
    draft_model_config,
    *,
    target_rotation_path: Path,
    hidden_size: int,
    download_dir: Optional[str] = None,
) -> str:
    """Classify draft QuaRot alignment against the target's global rotation.

    Returns one of ``"unrotated"``, ``"aligned"``, ``"mismatched"``, or
    ``"unverified"`` (when the draft declares ``is_rot_used=True`` without an
    inspectable ``global_rotation`` artifact, or when a Hub draft's rotation
    metadata cannot be fetched/verified).
    """
    if draft_model_config is None:
        return "unrotated"
    model_path_str = getattr(draft_model_config, "model_path", None)
    has_model_path = isinstance(model_path_str, str) and bool(model_path_str)

    raw_path = Path(model_path_str) if has_model_path else None
    is_local_dir = raw_path is not None and raw_path.is_dir()
    revision = getattr(draft_model_config, "revision", None)
    draft_path = (
        raw_path.resolve(strict=True)
        if is_local_dir
        else (
            _resolve_local_model_dir(
                draft_model_config, download_dir=download_dir
            )
            if has_model_path
            else None
        )
    )

    inline_desc = _extract_inline_modelslim_description(
        draft_model_config, draft_path=draft_path
    )
    if inline_desc is not None:
        desc = inline_desc
    else:
        if not has_model_path:
            return "unrotated"
        desc_path = (
            draft_path / "quant_model_description.json"
            if draft_path is not None
            else None
        )
        if desc_path is not None and desc_path.is_file():
            desc = _read_json_dict(desc_path)
            if desc is None:
                return "unverified"
        elif is_local_dir:
            return "unrotated"
        else:
            fetched_desc, desc_status = _try_fetch_hf_repo_file(
                repo_id=model_path_str,
                filename="quant_model_description.json",
                revision=revision,
                download_dir=download_dir,
            )
            if desc_status == "found" and fetched_desc is not None:
                desc = _read_json_dict(fetched_desc)
                if desc is None:
                    return "unverified"
                draft_path = fetched_desc.parent.resolve(strict=True)
            elif desc_status == "not_found":
                return "unrotated"
            else:
                # Offline, read-only cache, or Hub error: only infer unrotated when
                # a complete local weight snapshot exists without a QuaRot artifact.
                if (
                    _snapshot_has_checkpoint_weights(draft_path)
                    and not (draft_path / _DEFAULT_QUAROT_RELPATH).is_file()
                ):
                    return "unrotated"
                return "unverified"

    if desc.get("is_rot_used") is not True:
        return "unrotated"
    if not has_model_path:
        return "unverified"

    explicit_rel = _extract_explicit_global_rotation_relpath(desc)
    draft_rot_path: Optional[Path] = None
    if is_local_dir:
        draft_rel = explicit_rel or (
            _DEFAULT_QUAROT_RELPATH
            if (draft_path / _DEFAULT_QUAROT_RELPATH).is_file()
            else None
        )
        if draft_rel is None:
            return "unverified"
        try:
            draft_rot_path = _resolve_safe_rotation_path(draft_path, draft_rel)
        except FileNotFoundError:
            return "unverified"
    else:
        candidate_rel = explicit_rel or _DEFAULT_QUAROT_RELPATH
        if draft_path is not None:
            try:
                draft_rot_path = _resolve_safe_rotation_path(
                    draft_path, candidate_rel
                )
            except FileNotFoundError:
                draft_rot_path = None
        if draft_rot_path is None:
            fetched_rot, rot_status = _try_fetch_hf_repo_file(
                repo_id=model_path_str,
                filename=Path(candidate_rel).as_posix(),
                revision=revision,
                download_dir=download_dir,
            )
            if rot_status != "found" or fetched_rot is None:
                return "unverified"
            draft_rot_path = fetched_rot.resolve(strict=True)

    if draft_rot_path == target_rotation_path:
        return "aligned"

    with safe_open(str(draft_rot_path), framework="pt", device="cpu") as reader:
        if "global_rotation" not in reader.keys():
            return "unverified"
        q_draft = reader.get_tensor("global_rotation")
    if q_draft.shape != (hidden_size, hidden_size) or not q_draft.is_floating_point():
        return "mismatched"
    q_draft_fp32 = q_draft.to(dtype=torch.float32, device="cpu")
    with safe_open(str(target_rotation_path), framework="pt", device="cpu") as reader:
        q_target_fp32 = reader.get_tensor("global_rotation").to(
            dtype=torch.float32, device="cpu"
        )
    if torch.allclose(q_draft_fp32, q_target_fp32, atol=1e-4, rtol=1e-4):
        return "aligned"
    return "mismatched"


def build_dflash_quarot_config(
    *,
    device,
    mode: Optional[str],
    target_model_config,
    target_model,
    draft_model_config=None,
    download_dir: Optional[str] = None,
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

    hf_config = getattr(target_model_config, "hf_text_config", None) or getattr(
        target_model_config, "hf_config", None
    )
    width = getattr(hf_config, "hidden_size", None)
    if type(width) is not int or width <= 0:
        raise ValueError("DFlash QuaRot target hidden_size must be a positive integer")

    target_model_path_str = getattr(target_model_config, "model_path", None)
    target_is_local_dir = (
        isinstance(target_model_path_str, str)
        and bool(target_model_path_str)
        and Path(target_model_path_str).is_dir()
    )
    target_revision = getattr(target_model_config, "revision", None)
    target_path = _resolve_local_model_dir(
        target_model_config, download_dir=download_dir
    )
    explicit_rel = _extract_explicit_global_rotation_relpath(description)
    candidate_rel = explicit_rel or _DEFAULT_QUAROT_RELPATH

    rotation_path: Optional[Path] = None
    if target_path is not None:
        try:
            rotation_path = _resolve_safe_rotation_path(target_path, candidate_rel)
        except FileNotFoundError:
            rotation_path = None

    if (
        rotation_path is None
        and not target_is_local_dir
        and isinstance(target_model_path_str, str)
        and target_model_path_str
    ):
        fetched_rot, rot_status = _try_fetch_hf_repo_file(
            repo_id=target_model_path_str,
            filename=Path(candidate_rel).as_posix(),
            revision=target_revision,
            download_dir=download_dir,
        )
        if rot_status == "found" and fetched_rot is not None:
            rotation_path = fetched_rot.resolve(strict=True)
            if target_path is None:
                rel_depth = len(Path(candidate_rel).parts)
                if len(fetched_rot.parents) >= rel_depth:
                    target_path = fetched_rot.parents[rel_depth - 1].resolve(
                        strict=False
                    )
                else:
                    target_path = fetched_rot.parent.resolve(strict=False)

    if rotation_path is None:
        if parsed_mode == "on":
            if target_path is None:
                raise FileNotFoundError(
                    f"Could not resolve QuaRot target model path {target_model_path_str!r}"
                )
            if explicit_rel is not None:
                raise FileNotFoundError(
                    f"QuaRot global_rotation file not found: {target_path / explicit_rel}"
                )
            raise ValueError(
                "DFlash QuaRot target declares is_rot_used=True but has no "
                "global_rotation path in quant_model_description.json and no "
                f"{_DEFAULT_QUAROT_RELPATH} file under {target_path}."
            )
        logger.warning(
            "Target ModelSlim checkpoint %s declares is_rot_used=True, but "
            "global_rotation artifact %s could not be found locally or fetched; "
            "DFlash QuaRot correction is disabled.",
            target_model_path_str,
            candidate_rel,
        )
        return None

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

    draft_state = _inspect_draft_quarot_state(
        draft_model_config,
        target_rotation_path=rotation_path,
        hidden_size=width,
        download_dir=download_dir,
    )
    if draft_state == "mismatched":
        raise ValueError(
            "Target and draft checkpoints both declare is_rot_used=True but use "
            "different global_rotation bases. Use an unrotated draft or a draft "
            "rotated with the target's global_rotation (or set "
            "SGLANG_NPU_DFLASH_QUAROT=off to bypass)."
        )
    if parsed_mode == "auto" and draft_state == "aligned":
        logger.info(
            "DFlash QuaRot auto-detection skipped: draft checkpoint already "
            "uses the same global_rotation basis as the target."
        )
        return None
    if parsed_mode == "auto" and draft_state == "unverified":
        logger.warning(
            "Could not verify whether draft checkpoint %s is unrotated or "
            "aligned with the target's global_rotation basis (missing or "
            "incomplete rotation metadata); skipping DFlash QuaRot "
            "auto-adaptation. Set SGLANG_NPU_DFLASH_QUAROT=on/off to override "
            "explicitly.",
            getattr(draft_model_config, "model_path", None),
        )
        return None

    return DFlashQuaRotConfig(
        rotation_path=str(rotation_path),
        hidden_size=width,
        target_model_path=str(target_path),
        mode=parsed_mode,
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
    config = draft_model._dflash_quarot_config
    enabled = config is not None
    logger.info(
        "DFlash QuaRot runtime: mode=%s enabled=%s q_path=%s has_runtime_q=%s",
        mode,
        enabled,
        config.rotation_path if enabled else None,
        draft_model._buffers.get("_quarot_q") is not None,
    )
