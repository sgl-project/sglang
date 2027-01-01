import json
import logging
import os
import subprocess
from functools import lru_cache

from huggingface_hub.errors import GatedRepoError

from sglang.srt.environ import envs
from sglang.utils import (
    has_diffusion_overlay_registry_match,
    load_diffusion_overlay_registry_from_env,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_overlay_registry() -> dict:
    return load_diffusion_overlay_registry_from_env()


def _is_overlay_diffusion_model(model_path: str) -> bool:
    return has_diffusion_overlay_registry_match(model_path, _load_overlay_registry())


def _diffusion_deps_available() -> bool:
    # Locating diffusers is cheap; importing the registry costs ~2 s and then
    # fails anyway without it. A false positive is caught by the caller.
    import importlib.util

    return importlib.util.find_spec("diffusers") is not None


def _is_diffusion_model_from_registry(model_path: str) -> bool:
    if not _diffusion_deps_available():
        return False
    try:
        from sglang.multimodal_gen.registry import is_registered_diffusion_model_path
    except ImportError:
        # if diffusion dependencies are not installed
        return False

    return is_registered_diffusion_model_path(model_path)


def is_registered_native_pipeline(pipeline_class_name: str | None) -> bool:
    """Whether ``pipeline_class_name`` names a registered native diffusion pipeline.

    Lets a caller treat an explicit ``--pipeline-class-name`` as a diffusion
    signal even when the ``model_path`` itself is not auto-detectable (e.g. a bare
    ``.safetensors`` file with no ``model_index.json``, as with FLUX.3). Guarded so
    LLM-only installs (no diffusion deps) simply return False.
    """
    if not pipeline_class_name:
        return False
    try:
        from sglang.multimodal_gen.registry import (
            _PIPELINE_REGISTRY,
            _discover_and_register_pipelines,
        )
    except ImportError:
        # if diffusion dependencies are not installed
        return False

    _discover_and_register_pipelines()
    return pipeline_class_name in _PIPELINE_REGISTRY


def _is_diffusers_model_dir(model_dir: str) -> bool:
    """Check for a standard or modular Diffusers pipeline index.

    Malformed, unreadable, or non-object indexes are not diffusion markers, so
    the other index (and the non-diffusion fallback) still gets a chance.
    """
    for filename in ("model_index.json", "modular_model_index.json"):
        config_path = os.path.join(model_dir, filename)
        if not os.path.isfile(config_path):
            continue
        try:
            with open(config_path) as f:
                config = json.load(f)
        except (OSError, ValueError, RecursionError) as e:
            logger.debug("Failed to read diffusion index %s: %s", config_path, e)
            continue
        if isinstance(config, dict) and "_diffusers_version" in config:
            return True
    return False


def _is_gated_diffusion_repo(repo_id: str) -> bool:
    """Query HF model card metadata to check if a gated repo is a diffusers model."""
    try:
        from huggingface_hub import HfApi  # lazy: ~0.3 s at CLI entry otherwise

        info = HfApi().model_info(repo_id)
        return getattr(info, "library_name", None) == "diffusers"
    except Exception:
        return False


def get_is_diffusion_model(model_path: str) -> bool:
    """Detect whether model_path points to a diffusion model.

    For registered models, consults the diffusion registry first.
    For other local directories, checks the filesystem directly.
    For other HF/ModelScope model IDs, attempts to fetch only model_index.json.
    For gated HF repos where file download fails, falls back to HF model card
    metadata (library_name == "diffusers").
    Returns False on any failure (network error, 404, offline mode, etc.)
    so that the caller falls through to the standard LLM server path.
    """
    if _is_overlay_diffusion_model(model_path):
        # short-circuit, if applicable for the overlay mechanism (diffusion-only)
        return True

    # the diffusion registry is authoritative for native models, including
    # local directories without a top-level model_index.json
    if _is_diffusion_model_from_registry(model_path):
        return True

    if os.path.isdir(model_path):
        return _is_diffusers_model_dir(model_path)

    use_modelscope = envs.SGLANG_USE_MODELSCOPE.get()

    try:
        if use_modelscope:
            from modelscope import model_file_download

            file_path = model_file_download(
                model_id=model_path, file_path="model_index.json"
            )
        else:
            from huggingface_hub import hf_hub_download

            file_path = hf_hub_download(repo_id=model_path, filename="model_index.json")

        return _is_diffusers_model_dir(os.path.dirname(file_path))
    except Exception as e:
        logger.debug("Failed to auto-detect diffusion model for %s: %s", model_path, e)
        if not use_modelscope and isinstance(e, GatedRepoError):
            return _is_gated_diffusion_repo(model_path)
        return False


def _load_cli_config(extra_argv) -> dict | None:
    """Load a JSON/YAML --config file for the lightweight CLI pre-parse.

    Supports both `--config FILE` and `--config=FILE`. Malformed or
    unsupported config files return None and are left for the full parser to
    diagnose.
    """
    config_path = None
    for i, arg in enumerate(extra_argv):
        if arg == "--config" and i + 1 < len(extra_argv):
            config_path = extra_argv[i + 1]
            break
        if arg.startswith("--config="):
            config_path = arg.split("=", 1)[1]
            break
    if not config_path:
        return None

    try:
        with open(config_path) as f:
            suffix = os.path.splitext(config_path)[1].lower()
            if suffix == ".json":
                config = json.load(f)
            elif suffix in (".yaml", ".yml"):
                import yaml

                config = yaml.safe_load(f)
            else:
                return None
    except Exception as exc:
        logger.debug("Failed to pre-parse config from %s: %s", config_path, exc)
        return None
    return config if isinstance(config, dict) else None


def try_get_model_path(extra_argv) -> str | None:
    """Return the model path from CLI arguments or a --config file.

    An explicit `--model-path`/`--model` argument takes precedence over the
    value in a JSON/YAML `--config` file.
    """

    model_path = None
    for i, arg in enumerate(extra_argv):
        if arg in ("--model-path", "--model"):
            if i + 1 < len(extra_argv):
                model_path = extra_argv[i + 1]
                break
        elif arg.startswith("--model-path=") or arg.startswith("--model="):
            model_path = arg.split("=", 1)[1]
            break

    if model_path is not None:
        return model_path

    config = _load_cli_config(extra_argv)
    if config is None:
        return None
    model_path = config.get("model_path")
    return model_path if isinstance(model_path, str) and model_path else None


def get_model_path(extra_argv):
    # Find the model_path argument
    model_path = try_get_model_path(extra_argv)

    if model_path is None:
        # Fallback for --help or other cases where model-path is not provided
        if any(h in extra_argv for h in ["-h", "--help"]):
            raise Exception(
                "Usage: sglang serve --model-path <model-name-or-path> [additional-arguments]\n\n"
                "This command can launch either a standard language model server or a diffusion model server.\n"
                "The server type is determined by the --model-path.\n"
            )
        else:
            raise Exception(
                "Error: --model-path is required. Please provide the path to the model."
            )
    return model_path


def get_pipeline_class_name(extra_argv):
    """Return the explicitly selected pipeline class, or None if absent.

    Mirrors :func:`get_model_path`'s lightweight pre-parse (handles both
    spellings accepted by ``ServerArgs`` and their ``--flag=value`` forms) so
    the generate dispatcher can consult it before the full parser runs. If the
    pipeline is selected only in a JSON/YAML ``--config``, inspect that as a
    fallback; malformed configs are left for the full parser to diagnose.
    """
    pipeline_flags = ("--pipeline", "--pipeline-class-name")
    for i, arg in enumerate(extra_argv):
        if arg in pipeline_flags:
            if i + 1 < len(extra_argv):
                return extra_argv[i + 1]
        elif any(arg.startswith(f"{flag}=") for flag in pipeline_flags):
            return arg.split("=", 1)[1]

    config = _load_cli_config(extra_argv)
    if config is not None:
        return config.get("pipeline_class_name") or config.get("pipeline")
    return None


@lru_cache(maxsize=1)
def get_git_commit_hash() -> str:
    try:
        commit_hash = os.environ.get("SGLANG_GIT_COMMIT")
        if not commit_hash:
            commit_hash = (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    cwd=os.path.dirname(os.path.abspath(__file__)),
                )
                .strip()
                .decode("utf-8")
            )
        return commit_hash
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "N/A"
