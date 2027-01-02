# SPDX-License-Identifier: Apache-2.0
"""Recognize checkpoints that no diffusers pipeline index describes.

The registry checks every model path with these, so this module must not import
the configs of a model.
"""

import json
from pathlib import Path

VIDU_S3_HF_ID = "GensPI/Vidu-S3"
# Lowercase NVFP4 repo name -> the repo that holds its config and
# non-transformer components. BFL's NVFP4 repos ship transformer weights only.
FLUX2_NVFP4_BASE_MODELS = {
    "flux.2-dev-nvfp4": "black-forest-labs/FLUX.2-dev",
    "flux.2-klein-4b-nvfp4": "black-forest-labs/FLUX.2-klein-4B",
    "flux.2-klein-9b-nvfp4": "black-forest-labs/FLUX.2-klein-9B",
    "flux.2-klein-base-4b-nvfp4": "black-forest-labs/FLUX.2-klein-base-4B",
    "flux.2-klein-base-9b-nvfp4": "black-forest-labs/FLUX.2-klein-base-9B",
}
# Lower-case substrings of a Hub id or path that name a FLUX.3 image model.
FLUX3_IMAGE_NAME_PATTERNS = ("flux-3-image", "flux.3-image", "flux3-image")
MOTUBRAIN2_HF_PATHS = [
    "GensPI/Motubrain2.0-Base",
    "GensPI/Motubrain2.0-Distill",
    "GensPI/Motubrain2.0-Base-AgileX-Piper",
    "GensPI/Motubrain2.0-Base-serving",
    "GensPI/Motubrain2.0-Distill-serving",
    "GensPI/Motubrain2.0-Base-AgileX-Piper-serving",
    "GensPI/motubrain2-serving",
]
ROBOTWIN_REPO = "robbyant/lingbot-vla-v2-6b-robotwin"
LINGBOT_VLA2_HF_PATHS = ["robbyant/lingbot-vla-v2-6b", ROBOTWIN_REPO]
ROBOTWIN_SUBDIR = "checkpoints/global_step_50000/hf_ckpt"
# Both releases have a minimal config.json shared by other Qwen3-VL policies.
# Confirm the action, sparse expert, and visual branches in the original index.
_POLICY_WEIGHTS = {
    "model.action_in_proj.weight",
    "model.qwenvl_with_expert.qwen_expert.model.layers.0.mlp.shared_expert.up_proj.weight",
    "model.qwenvl_with_expert.qwenvl.model.visual.patch_embed.proj.weight",
}


def is_vidu_s3_model(model_path: str) -> bool:
    if model_path.rstrip("/").casefold() == VIDU_S3_HF_ID.casefold():
        return True
    index = Path(model_path) / "model_index.json"
    if not index.is_file():
        return False
    try:
        release = json.loads(index.read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(release, dict)
        and release.get("_library") == "vidu-s3"
        and release.get("_class_name") == "ViduS3Pipeline"
    )


def _policy_config_path(package: Path) -> Path:
    """``config.native.json`` when present, else ``config.json`` (FP8r packages)."""
    for name in ("config.native.json", "config.json"):
        path = package / name
        if path.is_file():
            config = json.loads(path.read_text())
            if isinstance(config, dict) and "action_modality" in config:
                return path
    raise FileNotFoundError(f"{package} holds no FLUX 3 Action policy config")


def is_flux3_action_package(model_path: str) -> bool:
    """Whether a local directory is a FLUX 3 Action policy export."""
    package = Path(model_path).expanduser()
    manifest = package / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        manifest_data = json.loads(manifest.read_text())
        _policy_config_path(package)
    except (OSError, ValueError):
        return False
    return (
        isinstance(manifest_data, dict) and manifest_data.get("kind") == "policy_export"
    )


def is_praxis_package(model_path: str) -> bool:
    """Whether a local directory is a Praxis policy package (LeRobot or native layout)."""
    config_file = Path(model_path).expanduser() / "config.json"
    if not config_file.is_file():
        return False
    try:
        config = json.loads(config_file.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and "praxis" in (
        config.get("type"),
        config.get("model_type"),
    )


def is_flux3_image_package(model_path: str) -> bool:
    """Whether a local directory holds a FLUX.3 image package config, whatever
    its name. The image DiT layout identifies it."""
    try:
        raw = json.loads((Path(model_path).expanduser() / "config.json").read_text())
    except (OSError, ValueError):
        return False
    dit = raw.get("dit") if isinstance(raw, dict) else None
    return (
        isinstance(dit, dict)
        and dit.get("out_modes") == ["image"]
        and isinstance(dit.get("in_channels"), dict)
        and "image_cond" in dit["in_channels"]
    )


def local_checkpoint_layout(path: Path) -> tuple[Path, Path | None]:
    """Resolve a release root or its original nested RoboTwin hf_ckpt."""
    path = Path(path).expanduser().absolute()
    # Keep the recipe beside the release even when hf_ckpt is a symlink,
    # and also recognize aliases pointing into the original release layout.
    for weights in (path, path.resolve()):
        if weights.name == "hf_ckpt" and weights.parent.parent.name == "checkpoints":
            recipe = weights.parents[2] / "lingbotvla_cli.yaml"
            if not recipe.is_file():
                raise FileNotFoundError(f"RoboTwin raw weights require {recipe}")
            return weights, recipe
    recipe = path / "lingbotvla_cli.yaml"
    if recipe.is_file() or (path / ROBOTWIN_SUBDIR).is_dir():
        if not recipe.is_file():
            raise FileNotFoundError(f"RoboTwin raw weights require {recipe}")
        return path / ROBOTWIN_SUBDIR, recipe
    return path, None


def is_lingbot_vla2_package(model_path: str) -> bool:
    """Identify renamed local releases by their original checkpoint metadata."""
    try:
        path = Path(model_path).expanduser()
        if not path.is_dir():
            return False
        weights, _ = local_checkpoint_layout(path)
        config = json.loads((weights / "config.json").read_bytes())
        if not isinstance(config, dict) or config.get("vlm_family") != "qwen3_vl":
            return False
        index = json.loads((weights / "model.safetensors.index.json").read_bytes())
        return (
            isinstance(index, dict)
            and isinstance(index.get("weight_map"), dict)
            and _POLICY_WEIGHTS.issubset(index["weight_map"])
        )
    except (OSError, ValueError):
        return False
