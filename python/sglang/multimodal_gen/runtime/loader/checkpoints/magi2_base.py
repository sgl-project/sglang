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
_SINGLE_SAFETENSORS_FILENAME = "model.safetensors"
_MODELSLIM_QUANT_DESC = "quant_description.json"
_INT4_BASE_SUBPATH = Path("v1") / "MAGI-2-int4" / "base"

_MAGI2_BASE_GATE_UP_RE = re.compile(
    r"block\.layers\.[0-9]+\.mlp\.moe_mlp\.(?:W_gate_up(?:\.comfy_quant)?|experts\.w13_q)"
)

# Explicit non-glob entries keep hub cache-hit checks from accepting partial or
# metadata-only snapshots (e.g. a sand-ai/MAGI-2 cache with only audio_latent_stats,
# a Qwen cache with only processor files, or an interrupted TurboVAED snapshot).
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

_QWEN_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    _INDEX_FILENAME,
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "*.safetensors",
    "*.json",
    "*.txt",
    "*.jinja",
)

_TURBO_VAE_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    _SINGLE_SAFETENSORS_FILENAME,
)

_COMPANION_LOCAL_FOLDERS: dict[str, str] = {
    "tokenizer": "text_encoder",
    "text_encoder": "text_encoder",
    "vae": "vae",
    "turbo_vae": "turbo_vae",
    "audio_vae": "ear_vae",
}

_COMPANION_SOURCES: dict[str, tuple[str, tuple[str, ...]]] = {
    "tokenizer": (MAGI2_BASE_TEXT_ENCODER_REPO, _QWEN_ALLOW_PATTERNS),
    "text_encoder": (MAGI2_BASE_TEXT_ENCODER_REPO, _QWEN_ALLOW_PATTERNS),
    "turbo_vae": (MAGI2_BASE_TURBO_VAE_REPO, _TURBO_VAE_ALLOW_PATTERNS),
    "vae": (MAGI2_BASE_VIDEO_VAE_REPO, (MAGI2_BASE_VIDEO_VAE_FILE,)),
    "audio_vae": (MAGI2_BASE_AUDIO_VAE_REPO, (MAGI2_BASE_AUDIO_VAE_FILE,)),
}

_INDEXED_OVERRIDE_MODULES = frozenset(
    {"transformer", "text_encoder", "tokenizer", "dense"}
)

_REMOTE_WEIGHT_FILE_SUFFIXES = (
    ".safetensors",
    ".pth",
    ".pyt",
    ".pt",
    ".bin",
    ".ckpt",
)


def _is_local_path_reference(path: str) -> bool:
    return os.path.isabs(path) or path.startswith((".", "~"))


def _component_override(server_args: ServerArgs, module_name: str) -> str | None:
    return server_args.component_paths.get(
        module_name
    ) or server_args.component_weights_paths.get(module_name)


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


def _snapshot_revision(root_path: Path, fallback_revision: str | None) -> str | None:
    return root_path.name if root_path.parent.name == "snapshots" else fallback_revision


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


def _repair_indexed_snapshot(
    repo_id: str,
    root_path: Path,
    *,
    revision: str | None = None,
    subdir: str | None = None,
) -> Path:
    search_root = root_path / subdir if subdir is not None else root_path
    index_dir = resolve_magi2_base_transformer_dir(search_root)
    if index_dir is None:
        if (search_root / _SINGLE_SAFETENSORS_FILENAME).is_file():
            return root_path
        prefix = f"{subdir}/" if subdir is not None else ""
        # Metadata-only cache hit (no weight index or single safetensors file):
        # require the literal index entry so local_files_only misses and fetches weights.
        root_path = Path(
            hub_utils.maybe_download_model(
                repo_id,
                revision=revision,
                allow_patterns=[
                    f"{prefix}{_INDEX_FILENAME}",
                    f"{prefix}*",
                    f"{prefix}**",
                ],
            )
        )
        search_root = root_path / subdir if subdir is not None else root_path
        index_dir = resolve_magi2_base_transformer_dir(search_root)
        if index_dir is None:
            return root_path
    missing = _missing_indexed_shards(root_path, index_dir)
    if missing:
        hub_utils.maybe_download_model(
            repo_id,
            revision=_snapshot_revision(root_path, revision),
            allow_patterns=missing,
        )
    return root_path


def _download_repo_serialized(
    repo_id: str,
    *,
    allow_patterns: list[str] | None = None,
    revision: str | None = None,
    verify_indexed_dir: bool = False,
    subdir: str | None = None,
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
            local_root = str(
                _repair_indexed_snapshot(
                    repo_id,
                    Path(local_root),
                    revision=revision,
                    subdir=subdir,
                )
            )
        return local_root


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


def _resolve_indexed_checkpoint_path(
    source: str,
    *,
    revision: str | None = None,
) -> str:
    if os.path.exists(source) or _is_local_path_reference(source):
        return os.path.expanduser(source)
    if source.lower() in _ROOT_ALLOW_PATTERNS:
        return download_magi2_base_root(source, revision=revision)
    repo_id, subfolder = hub_utils._split_hf_subfolder(source)
    if subfolder is not None:
        local_repo = _download_repo_serialized(
            repo_id,
            allow_patterns=[
                f"{subfolder}/{_INDEX_FILENAME}",
                f"{subfolder}/*",
                f"{subfolder}/**",
            ],
            revision=revision,
            verify_indexed_dir=True,
            subdir=subfolder,
        )
        return os.path.join(local_repo, subfolder)
    return _download_repo_serialized(
        repo_id,
        revision=revision,
        verify_indexed_dir=True,
    )


def resolve_magi2_base_override_path(override: str, *, module_name: str) -> str:
    expanded = os.path.expanduser(override)
    if os.path.exists(expanded):
        return (
            hub_utils.prepare_diffusers_component_path_for_loading(expanded)
            if os.path.isdir(expanded)
            else expanded
        )
    if _is_local_path_reference(override):
        return expanded

    companion = _COMPANION_SOURCES.get(module_name)
    if companion is not None and override.lower() == companion[0].lower():
        repo_id, patterns = companion
        return _download_repo_serialized(
            repo_id,
            allow_patterns=list(patterns),
            verify_indexed_dir=module_name in _INDEXED_OVERRIDE_MODULES,
        )

    repo_id, subfolder = hub_utils._split_hf_subfolder(override)
    if subfolder is not None and subfolder.lower().endswith(
        _REMOTE_WEIGHT_FILE_SUFFIXES
    ):
        local_repo = _download_repo_serialized(repo_id, allow_patterns=[subfolder])
        return os.path.join(local_repo, subfolder)

    if module_name == "turbo_vae":
        prefix = f"{subfolder}/" if subfolder is not None else ""
        local_repo = _download_repo_serialized(
            repo_id,
            allow_patterns=[f"{prefix}{f}" for f in _TURBO_VAE_ALLOW_PATTERNS],
        )
        return os.path.join(local_repo, subfolder) if subfolder else local_repo

    if module_name in _INDEXED_OVERRIDE_MODULES:
        resolved = _resolve_indexed_checkpoint_path(override)
        return (
            hub_utils.prepare_diffusers_component_path_for_loading(resolved)
            if os.path.isdir(resolved)
            else resolved
        )

    with get_lock(f"magi2-base:{override}").acquire(poll_interval=2):
        return hub_utils.prepare_diffusers_component_path_for_loading(override)


def _has_local_companion(
    model_path: str, server_args: ServerArgs, module_name: str
) -> bool:
    override = _component_override(server_args, module_name)
    if override is not None:
        return os.path.exists(os.path.expanduser(override))
    folder = _COMPANION_LOCAL_FOLDERS[module_name]
    return os.path.exists(os.path.join(model_path, folder))


def _is_decoder_only_local_checkpoint(model_path: str, server_args: ServerArgs) -> bool:
    # Assembled offline installations may omit vae/ to serve text/audio-only
    # requests via _MissingWanEncoder; preserve that zero-network path when all
    # other companions live locally under/beside a local --model-path.
    return os.path.isdir(server_args.model_path) and all(
        _has_local_companion(model_path, server_args, name)
        for name in ("text_encoder", "turbo_vae", "audio_vae")
    )


def resolve_magi2_base_component_path(
    model_path: str,
    server_args: ServerArgs,
    module_name: str,
) -> str:
    override = _component_override(server_args, module_name)
    if override is None and module_name == "tokenizer":
        override = _component_override(server_args, "text_encoder")
    if override is not None:
        # Leave transformer override roots intact so load_magi2_base_dit can
        # inspect root-level ModelSlim metadata before resolving base/.
        return resolve_magi2_base_override_path(override, module_name=module_name)

    if module_name == "transformer":
        if (Path(model_path) / _MODELSLIM_QUANT_DESC).is_file():
            return model_path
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
        if module_name == "vae" and _is_decoder_only_local_checkpoint(
            model_path, server_args
        ):
            return local_dir

    companion = _COMPANION_SOURCES.get(module_name)
    if companion is None:
        return os.path.join(model_path, module_name)
    repo_id, patterns = companion
    return _download_repo_serialized(
        repo_id,
        allow_patterns=list(patterns),
        verify_indexed_dir=module_name in _INDEXED_OVERRIDE_MODULES,
    )


def resolve_magi2_base_dense_dir(dense_path: str) -> str:
    resolved = _resolve_indexed_checkpoint_path(dense_path)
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
        if server_args.model_path:
            transformer_candidates.append(
                (server_args.model_path, server_args.revision)
            )

    for candidate, revision in transformer_candidates:
        local_stats = _find_local_audio_stats(candidate)
        if local_stats is not None:
            return local_stats
        if not os.path.exists(candidate) and not _is_local_path_reference(candidate):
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
