# SPDX-License-Identifier: Apache-2.0
"""Checkpoint and companion-codec resolution for MAGI-2 Base."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from sglang.multimodal_gen.runtime.loader.weight_utils import get_lock
from sglang.multimodal_gen.runtime.loader.weights import hub as hub_utils
from sglang.srt.environ import envs as srt_envs

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

MAGI2_BASE_OFFICIAL_REPO = "sand-ai/MAGI-2"
MAGI2_BASE_INT4_REPO = "RadixArk/MAGI-2-INT4"
MAGI2_BASE_NVFP4_REPO = "mesmertech/MAGI-2-NVFP4"

MAGI2_BASE_HF_REPOS: tuple[str, ...] = (
    MAGI2_BASE_OFFICIAL_REPO,
    MAGI2_BASE_INT4_REPO,
    MAGI2_BASE_NVFP4_REPO,
)

MAGI2_BASE_TEXT_ENCODER_REPO = "Qwen/Qwen3.5-27B"
MAGI2_BASE_TURBO_VAE_REPO = "sand-ai/MAGI-2-TurboVAED"
MAGI2_BASE_VIDEO_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
MAGI2_BASE_AUDIO_VAE_REPO = "earlab/EAR_VAE"

MAGI2_BASE_VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
MAGI2_BASE_AUDIO_VAE_FILE = "pretrained_weight/ear_vae_44k.pyt"
MAGI2_BASE_AUDIO_STATS_FILE = "audio_latent_stats.safetensors"

_INDEX_FILENAME = "model.safetensors.index.json"
_INT4_BASE_SUBPATH = Path("v1") / "MAGI-2-int4" / "base"

_MAGI2_BASE_GATE_UP_RE = re.compile(
    r"block\.layers\.[0-9]+\.mlp\.moe_mlp\.(?:W_gate_up(?:\.comfy_quant)?|experts\.w13_q)"
)

# Explicit non-glob index entries keep hub cache-hit checks from accepting
# partial snapshots (e.g. a sand-ai/MAGI-2 cache with only audio_latent_stats).
_ROOT_ALLOW_PATTERNS: dict[str, tuple[str, ...]] = {
    MAGI2_BASE_OFFICIAL_REPO.lower(): (
        _INDEX_FILENAME,
        "*.safetensors",
        "*.json",
        "LICENSE",
        "NOTICE",
    ),
    MAGI2_BASE_INT4_REPO.lower(): (
        f"v1/MAGI-2-int4/base/{_INDEX_FILENAME}",
        "v1/MAGI-2-int4/base/*",
        "v1/MAGI-2-int4/base/**",
        "LICENSE",
        "NOTICE",
    ),
    MAGI2_BASE_NVFP4_REPO.lower(): (
        _INDEX_FILENAME,
        "*.safetensors",
        "*.json",
        "LICENSE",
        "NOTICE",
        "SHA256SUMS",
    ),
}

_COMPANION_LOCAL_FOLDERS: dict[str, str] = {
    "tokenizer": "text_encoder",
    "text_encoder": "text_encoder",
    "vae": "vae",
    "turbo_vae": "turbo_vae",
    "audio_vae": "ear_vae",
}

_COMPANION_SOURCES: dict[str, tuple[str, tuple[str, ...] | None]] = {
    "tokenizer": (MAGI2_BASE_TEXT_ENCODER_REPO, None),
    "text_encoder": (MAGI2_BASE_TEXT_ENCODER_REPO, None),
    "turbo_vae": (MAGI2_BASE_TURBO_VAE_REPO, None),
    "vae": (MAGI2_BASE_VIDEO_VAE_REPO, (MAGI2_BASE_VIDEO_VAE_FILE,)),
    "audio_vae": (MAGI2_BASE_AUDIO_VAE_REPO, (MAGI2_BASE_AUDIO_VAE_FILE,)),
}

_REMOTE_WEIGHT_FILE_SUFFIXES = (
    ".safetensors",
    ".pth",
    ".pyt",
    ".pt",
    ".bin",
    ".ckpt",
)


def _is_magi2_base_index(index_path: Path) -> bool:
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
    except (OSError, ValueError):
        return False
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        return False
    return any(_MAGI2_BASE_GATE_UP_RE.fullmatch(key) for key in index["weight_map"])


def resolve_magi2_base_transformer_dir(
    root: str | Path,
    *,
    verify_magi2_base: bool = False,
) -> Path | None:
    root_path = Path(root)
    for candidate in (root_path / "base", root_path / _INT4_BASE_SUBPATH, root_path):
        index_path = candidate / _INDEX_FILENAME
        if not index_path.is_file():
            continue
        if verify_magi2_base and not _is_magi2_base_index(index_path):
            continue
        return candidate
    return None


def is_magi2_base_model(model_path: str) -> bool:
    if not model_path or not os.path.isdir(model_path):
        return False
    return (
        resolve_magi2_base_transformer_dir(model_path, verify_magi2_base=True)
        is not None
    )


def _missing_indexed_shards(root: Path, index_dir: Path) -> list[str]:
    index_path = index_dir / _INDEX_FILENAME
    if not index_path.is_file():
        return []
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map")
    except (OSError, ValueError):
        return []
    if not isinstance(weight_map, dict):
        return []
    missing: list[str] = []
    for shard in sorted(set(weight_map.values())):
        if not isinstance(shard, str):
            continue
        shard_path = index_dir / shard
        if not shard_path.is_file():
            try:
                missing.append(shard_path.relative_to(root).as_posix())
            except ValueError:
                continue
    return missing


def _download_repo_serialized(
    repo_id: str,
    *,
    allow_patterns: list[str] | None = None,
    revision: str | None = None,
    verify_indexed_dir: bool = False,
) -> str:
    # Distinct lock key avoids nesting the FileLock used inside maybe_download_model
    # while preventing peer ranks from observing an in-progress HF cache snapshot.
    with get_lock(f"magi2-base:{repo_id}").acquire(poll_interval=2):
        local_root = hub_utils.maybe_download_model(
            repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
        )
        if verify_indexed_dir:
            root_path = Path(local_root)
            index_dir = resolve_magi2_base_transformer_dir(root_path)
            if index_dir is not None:
                missing = _missing_indexed_shards(root_path, index_dir)
                if missing:
                    effective_revision = (
                        root_path.name
                        if root_path.parent.name == "snapshots"
                        else revision
                    )
                    hub_utils.maybe_download_model(
                        repo_id,
                        revision=effective_revision,
                        allow_patterns=missing,
                    )
        return local_root


def _prepare_component_serialized(component_path: str) -> str:
    if os.path.exists(component_path):
        return hub_utils.prepare_diffusers_component_path_for_loading(component_path)
    with get_lock(f"magi2-base:{component_path}").acquire(poll_interval=2):
        return hub_utils.prepare_diffusers_component_path_for_loading(component_path)


def download_magi2_base_root(
    model_path: str,
    revision: str | None = None,
) -> str:
    if os.path.exists(model_path):
        return model_path
    patterns = _ROOT_ALLOW_PATTERNS.get(model_path.lower())
    return _download_repo_serialized(
        model_path,
        allow_patterns=list(patterns) if patterns is not None else None,
        revision=revision,
        verify_indexed_dir=True,
    )


def _resolve_override_path(override: str, *, module_name: str) -> str:
    if os.path.exists(override):
        resolved = hub_utils.prepare_diffusers_component_path_for_loading(override)
    elif module_name == "transformer" and override.lower() in _ROOT_ALLOW_PATTERNS:
        resolved = download_magi2_base_root(override)
    elif (
        module_name in ("vae", "audio_vae")
        and override.lower() == _COMPANION_SOURCES[module_name][0].lower()
    ):
        repo_id, patterns = _COMPANION_SOURCES[module_name]
        resolved = _download_repo_serialized(
            repo_id,
            allow_patterns=list(patterns) if patterns is not None else None,
        )
    else:
        repo_id, subfolder = hub_utils._split_hf_subfolder(override)
        if subfolder is not None and subfolder.lower().endswith(
            _REMOTE_WEIGHT_FILE_SUFFIXES
        ):
            local_repo = _download_repo_serialized(repo_id, allow_patterns=[subfolder])
            resolved = os.path.join(local_repo, subfolder)
        else:
            resolved = _prepare_component_serialized(override)

    if module_name == "transformer":
        transformer_dir = resolve_magi2_base_transformer_dir(resolved)
        if transformer_dir is not None:
            return str(transformer_dir)
    return resolved


def resolve_magi2_base_component_path(
    model_path: str,
    server_args: ServerArgs,
    module_name: str,
) -> str:
    override = server_args.component_paths.get(
        module_name
    ) or server_args.component_weights_paths.get(module_name)
    if override is None and module_name == "tokenizer":
        override = server_args.component_paths.get(
            "text_encoder"
        ) or server_args.component_weights_paths.get("text_encoder")
    if override is not None:
        return _resolve_override_path(override, module_name=module_name)

    if module_name == "transformer":
        transformer_dir = resolve_magi2_base_transformer_dir(model_path)
        return (
            str(transformer_dir)
            if transformer_dir is not None
            else os.path.join(model_path, "base")
        )

    local_folder = _COMPANION_LOCAL_FOLDERS.get(module_name)
    if local_folder is not None:
        local_dir = os.path.join(model_path, local_folder)
        if os.path.exists(local_dir):
            return local_dir

    companion = _COMPANION_SOURCES.get(module_name)
    if companion is None:
        return os.path.join(model_path, module_name)
    repo_id, patterns = companion
    return _download_repo_serialized(
        repo_id,
        allow_patterns=list(patterns) if patterns is not None else None,
        verify_indexed_dir=module_name in ("tokenizer", "text_encoder"),
    )


def resolve_magi2_base_dense_dir(dense_path: str) -> str:
    if os.path.exists(dense_path):
        resolved = dense_path
    elif dense_path.lower() in _ROOT_ALLOW_PATTERNS:
        resolved = download_magi2_base_root(dense_path)
    else:
        resolved = _prepare_component_serialized(dense_path)
    transformer_dir = resolve_magi2_base_transformer_dir(resolved)
    return str(transformer_dir) if transformer_dir is not None else resolved


def resolve_magi2_base_ear_vae_file(path: Path) -> Path:
    if path.is_file():
        return path
    for rel in (Path(MAGI2_BASE_AUDIO_VAE_FILE), Path("ear_vae_44k.pyt")):
        candidate = path / rel
        if candidate.is_file():
            return candidate
    return path / MAGI2_BASE_AUDIO_VAE_FILE


def _find_local_audio_stats(candidate: str | Path) -> Path | None:
    if not os.path.isdir(candidate):
        return None
    transformer_dir = resolve_magi2_base_transformer_dir(candidate)
    search_dirs = (
        [transformer_dir, Path(candidate)]
        if transformer_dir is not None
        else [Path(candidate)]
    )
    for directory in search_dirs:
        stats_path = directory / MAGI2_BASE_AUDIO_STATS_FILE
        if stats_path.is_file():
            return stats_path
    return None


def _find_cached_audio_stats(
    repo_or_subpath: str, revision: str | None = None
) -> Path | None:
    repo_id, subfolder = hub_utils._split_hf_subfolder(repo_or_subpath)
    candidates = (
        (
            f"{subfolder}/{MAGI2_BASE_AUDIO_STATS_FILE}",
            f"{subfolder}/base/{MAGI2_BASE_AUDIO_STATS_FILE}",
        )
        if subfolder is not None
        else (
            f"base/{MAGI2_BASE_AUDIO_STATS_FILE}",
            f"v1/MAGI-2-int4/base/{MAGI2_BASE_AUDIO_STATS_FILE}",
            MAGI2_BASE_AUDIO_STATS_FILE,
        )
    )
    if srt_envs.SGLANG_USE_MODELSCOPE.get():
        for filename in candidates:
            try:
                root = hub_utils.maybe_download_model(
                    repo_id,
                    download=False,
                    allow_patterns=[filename],
                    revision=revision,
                )
            except (OSError, ValueError):
                continue
            stats_path = Path(root) / filename
            if stats_path.is_file():
                return stats_path
        return None

    from huggingface_hub import try_to_load_from_cache

    for filename in candidates:
        try:
            cached = try_to_load_from_cache(
                repo_id=repo_id, filename=filename, revision=revision
            )
        except (OSError, ValueError):
            return None
        if isinstance(cached, str) and os.path.isfile(cached):
            return Path(cached)
    return None


def resolve_magi2_base_audio_stats_path(
    ear_vae_path: Path,
    server_args: ServerArgs | None = None,
    model_path: str | None = None,
) -> Path:
    ear_dir = ear_vae_path.parent if ear_vae_path.is_file() else ear_vae_path

    classic_parents = [ear_dir.parent]
    if ear_vae_path.is_file() and ear_dir.name == "pretrained_weight":
        classic_parents.append(ear_dir.parent.parent)
    for parent in classic_parents:
        classic = parent / "base" / MAGI2_BASE_AUDIO_STATS_FILE
        if classic.is_file():
            return classic

    transformer_candidates: list[tuple[str, str | None]] = []
    if server_args is not None:
        transformer_override = server_args.component_paths.get("transformer")
        if transformer_override:
            transformer_candidates.append((transformer_override, None))
    if model_path:
        transformer_candidates.append(
            (model_path, server_args.revision if server_args is not None else None)
        )
    if server_args is not None and server_args.model_path:
        if server_args.model_path != model_path:
            transformer_candidates.append(
                (server_args.model_path, server_args.revision)
            )

    for candidate, revision in transformer_candidates:
        local_stats = _find_local_audio_stats(candidate)
        if local_stats is not None:
            return local_stats
        if not os.path.exists(candidate):
            cached_stats = _find_cached_audio_stats(candidate, revision=revision)
            if cached_stats is not None:
                return cached_stats

    colocated = ear_dir / MAGI2_BASE_AUDIO_STATS_FILE
    if colocated.is_file():
        return colocated

    # Checkpoints such as RadixArk/MAGI-2-INT4 omit audio_latent_stats.safetensors.
    root = Path(
        _download_repo_serialized(
            MAGI2_BASE_OFFICIAL_REPO,
            allow_patterns=[MAGI2_BASE_AUDIO_STATS_FILE],
        )
    )
    return root / MAGI2_BASE_AUDIO_STATS_FILE
