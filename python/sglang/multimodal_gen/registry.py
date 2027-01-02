# SPDX-License-Identifier: Apache-2.0
"""
Central registry for multimodal models.

This module provides a centralized registry for multimodal models, including pipelines
and sampling parameters. It allows for easy registration and retrieval of model
information based on model paths or other identifiers.
"""

import dataclasses
import importlib
import os
import pkgutil
import threading
from contextlib import contextmanager
from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

if TYPE_CHECKING:
    # Importing the base pipeline imports every component loader, which
    # resolving a model's configs does not need.
    from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
        ComposedPipelineBase,
    )
    from sglang.multimodal_gen.runtime.server_args import Backend

from sglang.multimodal_gen.configs.checkpoint_detection import (
    FLUX2_NVFP4_BASE_MODELS,
    FLUX3_IMAGE_NAME_PATTERNS,
    LINGBOT_VLA2_HF_PATHS,
    MOTUBRAIN2_HF_PATHS,
    VIDU_S3_HF_ID,
    is_flux3_action_package,
    is_flux3_image_package,
    is_lingbot_vla2_package,
    is_praxis_package,
    is_vidu_s3_model,
)
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sensenova_u1 import (
    SENSENOVA_U1_MODEL_IDS,
    is_sensenova_u1_adapter_only_model,
    is_sensenova_u1_model,
)
from sglang.multimodal_gen.configs.task_type import (
    ModelTaskType,
    infer_task_type_from_diffusers_class_name,
)
from sglang.multimodal_gen.runtime import pipelines
from sglang.multimodal_gen.runtime.loader.checkpoints.magi2_base import (
    is_magi2_base_model,
)
from sglang.multimodal_gen.runtime.loader.weights.hub import (
    load_dict,
    maybe_download_model_index,
)
from sglang.multimodal_gen.runtime.utils.external_model_package import (
    load_external_model_package,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.process import defer_full_gc_for_imports

logger = init_logger(__name__)

# --- Part 1: Pipeline Discovery ---

_PIPELINE_REGISTRY: Dict[str, Type["ComposedPipelineBase"]] = {}
_BUILTIN_PIPELINES_DISCOVERED = False

# Registry for pipeline configuration classes (for safetensors files without model_index.json)
# Maps pipeline_class_name -> (PipelineConfig class, SamplingParams class)
_PIPELINE_CONFIG_REGISTRY: Dict[str, Tuple[Type[PipelineConfig], Type[Any]]] = {}


_BUILTIN_MODULES = {
    name: f"{pipelines.__name__}.{module}"
    for module, classes in pipelines.PIPELINES_BY_MODULE.items()
    for name in classes
}
_BUILTIN_CLASS_NAMES = {
    name: class_name
    for classes in pipelines.PIPELINES_BY_MODULE.values()
    for name, class_name in classes.items()
}


def _register_pipeline_module(module_name: str) -> None:
    try:
        pipeline_module = importlib.import_module(module_name)
    except Exception as exc:
        logger.warning(
            "Skipping pipeline module %s during discovery due to import failure: %s",
            module_name,
            exc,
        )
        logger.debug(
            "Pipeline import failure details for %s",
            module_name,
            exc_info=True,
        )
        return
    if not hasattr(pipeline_module, "EntryClass"):
        return
    from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
        ComposedPipelineBase,
    )

    entry_cls = pipeline_module.EntryClass
    entry_cls_list = [entry_cls] if not isinstance(entry_cls, list) else entry_cls

    for cls in entry_cls_list:
        if not issubclass(cls, ComposedPipelineBase):
            continue
        # Loading a sibling from a multi-entry module must not undo an
        # explicit out-of-tree override (including its config).
        if cls.pipeline_name in _PIPELINE_REGISTRY:
            continue
        _PIPELINE_REGISTRY[cls.pipeline_name] = cls

        # Special handling for ComfyUI Pipelines:
        # Auto-register config classes if Pipeline class has them defined
        # since comfyui get model from a single weight file, so we need to register the config classes here
        if hasattr(cls, "pipeline_config_cls") and hasattr(cls, "sampling_params_cls"):
            _PIPELINE_CONFIG_REGISTRY[cls.pipeline_name] = (
                cls.pipeline_config_cls,
                cls.sampling_params_cls,
            )


@lru_cache(maxsize=1)
def _discover_unindexed_pipelines() -> None:
    """Support extra modules on the package path, including bytecode and zip files."""
    prefix = pipelines.__name__ + "."
    for _, module, is_package in pkgutil.walk_packages(pipelines.__path__, prefix):
        if (
            not is_package
            and module.removeprefix(prefix) not in pipelines.PIPELINES_BY_MODULE
        ):
            _register_pipeline_module(module)


def _discover_and_register_pipelines() -> None:
    """Explicitly materialize all available classes for registry inspection."""
    global _BUILTIN_PIPELINES_DISCOVERED
    if _BUILTIN_PIPELINES_DISCOVERED:
        return
    with defer_full_gc_for_imports():
        for module in dict.fromkeys(_BUILTIN_MODULES.values()):
            _register_pipeline_module(module)
        _discover_unindexed_pipelines()
    _BUILTIN_PIPELINES_DISCOVERED = True


def _ensure_pipeline_registered(pipeline_class_name: str) -> None:
    load_external_model_package()
    if pipeline_class_name in _PIPELINE_REGISTRY:
        return
    with defer_full_gc_for_imports():
        module = _BUILTIN_MODULES.get(pipeline_class_name)
        if module is None:
            _discover_unindexed_pipelines()
        else:
            _register_pipeline_module(module)


def get_pipeline_config_classes(
    pipeline_class_name: str,
) -> Tuple[Type[PipelineConfig], Type[Any]] | None:
    """
    Get the configuration classes for a pipeline.
    """
    load_external_model_package()
    classes = _PIPELINE_CONFIG_REGISTRY.get(pipeline_class_name)
    if classes is not None:
        return classes
    # The index answers for every builtin pipeline, also that it names no
    # classes. Importing the pipeline would bring its model and loader stack.
    if pipeline_class_name in _BUILTIN_MODULES:
        names = pipelines.CONFIG_CLASSES_BY_PIPELINE.get(pipeline_class_name)
        if names is None:
            return None
        try:
            classes = tuple(map(pkgutil.resolve_name, names))
        except Exception as exc:
            logger.warning(
                "Skipping the configuration of %s: %s", pipeline_class_name, exc
            )
            return None
        return _PIPELINE_CONFIG_REGISTRY.setdefault(pipeline_class_name, classes)
    _ensure_pipeline_registered(pipeline_class_name)
    return _PIPELINE_CONFIG_REGISTRY.get(pipeline_class_name)


def get_pipeline_class(
    pipeline_class_name: str,
) -> Type["ComposedPipelineBase"] | None:
    """Get a registered pipeline class by name."""
    _ensure_pipeline_registered(pipeline_class_name)
    return _PIPELINE_REGISTRY.get(pipeline_class_name)


def get_imported_pipeline_class(
    pipeline_class_name: str,
) -> Type["ComposedPipelineBase"] | None:
    """The class of an external pipeline, or of a builtin one that is imported
    already."""
    load_external_model_package()
    return _PIPELINE_REGISTRY.get(pipeline_class_name)


def get_pipeline_names(
    pipeline: Union[Type["ComposedPipelineBase"], str],
) -> Tuple[str, str] | None:
    """The registered name and the class name of a pipeline, which may be given
    by name. A builtin pipeline is not imported for it."""
    if isinstance(pipeline, str):
        pipeline_cls = get_imported_pipeline_class(pipeline)
        if pipeline_cls is None and pipeline in _BUILTIN_CLASS_NAMES:
            return pipeline, _BUILTIN_CLASS_NAMES[pipeline]
        pipeline_cls = pipeline_cls or get_pipeline_class(pipeline)
    else:
        pipeline_cls = pipeline
    return pipeline_cls and (pipeline_cls.pipeline_name, pipeline_cls.__name__)


def has_pipeline(pipeline_class_name: str) -> bool:
    """Whether a pipeline is registered or declared by a builtin module, without
    importing a builtin module that only declares it."""
    load_external_model_package()
    return (
        pipeline_class_name in _PIPELINE_REGISTRY
        or pipeline_class_name in _BUILTIN_MODULES
        or get_pipeline_class(pipeline_class_name) is not None
    )


class PipelineImportError(ValueError):
    """A pipeline that was resolved by name could not be imported."""


# Set by defer_pipeline_import().
_PIPELINE_IMPORT_DEFERRED = False


def is_pipeline_import_deferred() -> bool:
    return _PIPELINE_IMPORT_DEFERRED


@contextmanager
def defer_pipeline_import() -> Iterator[None]:
    """Resolve models by their pipeline's name, without importing it.

    For a launcher whose workers import the pipeline. The import brings the
    pipeline's models and loaders, which resolving the server arguments does
    not need, so the workers can start before it. Whether the pipeline can be
    imported is then not known here: ``get_model_info`` cannot fall back to
    Diffusers for one that cannot, and ``ModelInfo.pipeline_cls`` raises
    ``PipelineImportError`` where the import fails. The launcher then resolves
    the model again outside this context, which imports the pipeline.
    """
    global _PIPELINE_IMPORT_DEFERRED
    previous = _PIPELINE_IMPORT_DEFERRED
    _PIPELINE_IMPORT_DEFERRED = True
    # a cached result does not record how it was resolved
    get_model_info.cache_clear()
    try:
        yield
    finally:
        _PIPELINE_IMPORT_DEFERRED = previous
        get_model_info.cache_clear()


def get_registered_pipeline_names() -> List[str]:
    """List successfully imported classes, including external pipelines."""
    load_external_model_package()
    _discover_and_register_pipelines()
    return list(_PIPELINE_REGISTRY)


def get_declared_pipeline_names() -> List[str]:
    """List known names for diagnostics without importing optional dependencies."""
    return sorted(_BUILTIN_MODULES.keys() | _PIPELINE_REGISTRY.keys())


# --- Part 2: Config Registration ---
@dataclasses.dataclass
class ConfigInfo:
    """Encapsulates all configuration information required to register a
    diffusers model within this framework."""

    sampling_param_cls: Any
    pipeline_config_cls: Type[PipelineConfig]


# register_builtin_configs() creates these on first use. It imports the
# configs of every model, and a worker needs only those of its own.

# The central registry mapping a model name to its configuration information
_CONFIG_REGISTRY: Dict[str, ConfigInfo]

# Mappings from Hugging Face model paths to our internal model names
_MODEL_HF_PATH_TO_NAME: Dict[str, str]

# Detectors to identify model families from paths or class names
_MODEL_NAME_DETECTORS: List[Tuple[str, Callable[[str], bool]]]


def __getattr__(name: str) -> Any:
    if name in ("_CONFIG_REGISTRY", "_MODEL_HF_PATH_TO_NAME", "_MODEL_NAME_DETECTORS"):
        register_builtin_configs()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# native pipelines do not have a diffusers model_index.json. Keep their path
# aliases next to the resolver that consumes them so CLI detection and
# pipeline selection cannot drift apart
KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS: Dict[str, str] = {
    "abot-world-0-5-5b-iris": "ABotWorldIrisPipeline",
    "sana-video_2.0": "SanaVideo2Pipeline",
    "sana-video2": "SanaVideo2Pipeline",
    "sana_video2": "SanaVideo2Pipeline",
    "ming-image-0.1-design": "MingImagePipeline",
    "ming-image-0.2-design-layer": "MingImagePipeline",
    "minimaxai/minimax-h3": "MiniMaxH3Pipeline",
    "minimax/minimax-h3": "MiniMaxH3Pipeline",
    "fastvideo/fastvideo-fasth3-8-step-v2": "FastH3Pipeline",
    "fastvideo/fastvideo-fasth3-omni-8-step-v1": "FastH3Pipeline",
    "openvdn/vdn-minimax-h3": "VDNH3Pipeline",
    "pika-labs/pika-h3-flex": "PikaH3FlexPipeline",
    "lakonik/pi-h3": "PiH3Pipeline",
    "sand-ai/magi-2-preview": "Magi2Pipeline",
    "magi-2-preview": "Magi2Pipeline",
    "sand-ai/magi-2": "Magi2BasePipeline",
    "radixark/magi-2-int4": "Magi2BasePipeline",
    "mesmertech/magi-2-nvfp4": "Magi2BasePipeline",
    "lerobot/pi05": "Pi05Pipeline",
    "pi05": "Pi05Pipeline",
    "pi0.5": "Pi05Pipeline",
    "flux-3-action": "Flux3ActionPipeline",
    "praxis-1-droid": "PraxisPipeline",
    "praxis-1-yam": "PraxisPipeline",
    "herzogenhorn/f3-image-small": "Flux3ImagePipeline",
    **{pattern: "Flux3ImagePipeline" for pattern in FLUX3_IMAGE_NAME_PATTERNS},
    "hunyuan3d": "Hunyuan3D2Pipeline",
    "hunyuanimage-3": "HunyuanImage3Pipeline",
    **{pattern: "Flux2NvfpPipeline" for pattern in FLUX2_NVFP4_BASE_MODELS},
    "fal/ideogram-v4-fast": "Ideogram4FastPipeline",
    "fal/ideogram-v4-instant": "Ideogram4InstantPipeline",
    "comfy-org/ideogram-4": "Ideogram4Nvfp4Pipeline",
    "hidream-ai/hidream-o1-image-dev-2604": "HiDreamO1ImagePipeline",
    "hidream-ai/hidream-o1-image-dev": "HiDreamO1ImagePipeline",
    "hidream-ai/hidream-o1-image": "HiDreamO1ImagePipeline",
    **{path.lower(): "LingBotVLA2Pipeline" for path in LINGBOT_VLA2_HF_PATHS},
    **{path.lower(): "Motubrain2Pipeline" for path in MOTUBRAIN2_HF_PATHS},
}


def register_configs(
    sampling_param_cls: Any,
    pipeline_config_cls: Type[PipelineConfig],
    hf_model_paths: Optional[List[str]] = None,
    model_detectors: Optional[List[Callable[[str], bool]]] = None,
    pipeline_config_registry_entries: Optional[
        Dict[str, Tuple[Type[PipelineConfig], Type[Any]]]
    ] = None,
) -> str:
    """
    Registers configuration classes for a new model family.
    """
    register_builtin_configs()
    model_id = str(len(_CONFIG_REGISTRY))

    _CONFIG_REGISTRY[model_id] = ConfigInfo(
        sampling_param_cls=sampling_param_cls,
        pipeline_config_cls=pipeline_config_cls,
    )
    if hf_model_paths:
        for path in hf_model_paths:
            if path in _MODEL_HF_PATH_TO_NAME:
                logger.warning(
                    f"Model path '{path}' is already mapped to '{_MODEL_HF_PATH_TO_NAME[path]}' and will be overwritten by '{model_id}'."
                )
            _MODEL_HF_PATH_TO_NAME[path] = model_id

    if model_detectors:
        for detector in model_detectors:
            _MODEL_NAME_DETECTORS.append((model_id, detector))

    if pipeline_config_registry_entries:
        for pipeline_name, (pc_cls, sp_cls) in pipeline_config_registry_entries.items():
            _PIPELINE_CONFIG_REGISTRY.setdefault(pipeline_name, (pc_cls, sp_cls))

    return model_id


def register_pipeline(
    pipeline_cls: Type["ComposedPipelineBase"],
    *,
    sampling_param_cls: Any,
    pipeline_config_cls: Type[PipelineConfig],
    hf_model_paths: Optional[List[str]] = None,
    model_detectors: Optional[List[Callable[[str], bool]]] = None,
    overwrite: bool = False,
) -> None:
    """Register an out-of-tree native diffusion pipeline and its configs."""
    from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
        ComposedPipelineBase,
    )

    if not issubclass(pipeline_cls, ComposedPipelineBase):
        raise TypeError("pipeline_cls must inherit from ComposedPipelineBase")
    if not issubclass(pipeline_config_cls, PipelineConfig):
        raise TypeError("pipeline_config_cls must inherit from PipelineConfig")
    register_builtin_configs()

    pipeline_name = pipeline_cls.pipeline_name
    if not overwrite and (
        pipeline_name in _PIPELINE_REGISTRY or pipeline_name in _BUILTIN_MODULES
    ):
        raise ValueError(
            f"Pipeline '{pipeline_name}' is already registered; pass overwrite=True to replace it"
        )
    for model_path in hf_model_paths or []:
        if model_path in _MODEL_HF_PATH_TO_NAME and not overwrite:
            raise ValueError(f"Model path '{model_path}' is already registered")
        registered_pipeline = KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS.get(
            model_path.lower()
        )
        if registered_pipeline is not None and not overwrite:
            raise ValueError(
                f"Model path '{model_path}' is already registered for pipeline "
                f"'{registered_pipeline}'"
            )

    _PIPELINE_REGISTRY[pipeline_name] = pipeline_cls
    _PIPELINE_CONFIG_REGISTRY[pipeline_name] = (
        pipeline_config_cls,
        sampling_param_cls,
    )
    config_id = register_configs(
        sampling_param_cls=sampling_param_cls,
        pipeline_config_cls=pipeline_config_cls,
        hf_model_paths=hf_model_paths,
        model_detectors=None if overwrite else model_detectors,
    )
    if overwrite and model_detectors:
        _MODEL_NAME_DETECTORS[:0] = [
            (config_id, detector) for detector in model_detectors
        ]
    for model_path in hf_model_paths or []:
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS[model_path.lower()] = pipeline_name
    _launcher_config_infos.clear()
    _get_config_info.cache_clear()
    get_model_info.cache_clear()
    logger.info(
        "Registered external diffusion pipeline '%s' from %s",
        pipeline_name,
        pipeline_cls.__module__,
    )


_configs_discovered: bool = False
# Reentrant, as the config modules register themselves during the discovery.
_config_discovery_lock = threading.RLock()

# SANA-WM (register BEFORE generic SANA T2I to prevent "sana" detector false-match)
# SANA-Video (register before generic SANA to avoid detector overlap).
_CONFIG_REGISTER_PRIORITY: Tuple[str, ...] = ("sana_wm", "sana_video2", "sana_video")


def register_builtin_configs() -> None:
    """Import and register the configs of every model, once."""
    global _configs_discovered
    global _CONFIG_REGISTRY, _MODEL_HF_PATH_TO_NAME, _MODEL_NAME_DETECTORS
    if _configs_discovered:
        return
    with _config_discovery_lock:
        if "_CONFIG_REGISTRY" in globals():
            return
        _CONFIG_REGISTRY, _MODEL_HF_PATH_TO_NAME, _MODEL_NAME_DETECTORS = {}, {}, []
        with defer_full_gc_for_imports():
            _import_and_register_configs()
        _configs_discovered = True


def _import_and_register_configs() -> None:
    package_name = "sglang.multimodal_gen.configs.pipeline_configs"
    package = importlib.import_module(package_name)

    discovered = []
    for _, module_name, ispkg in pkgutil.walk_packages(
        package.__path__, package.__name__ + "."
    ):
        if not ispkg:
            try:
                config_module = importlib.import_module(module_name)
            except Exception as exc:
                logger.warning(
                    f"Skipping config module {module_name} during discovery due to import failure: {exc}",
                )
                continue
            if hasattr(config_module, "register"):
                discovered.append((module_name, config_module))

    def _sort_key(item):
        short_name = item[0].rsplit(".", 1)[-1]
        try:
            return (0, _CONFIG_REGISTER_PRIORITY.index(short_name))
        except ValueError:
            return (1, 0)

    discovered.sort(key=_sort_key)

    for module_name, config_module in discovered:
        try:
            config_module.register()
        except Exception as exc:
            logger.warning(
                f"register() failed for {module_name}: {exc}",
                exc_info=True,
            )


def get_model_short_name(model_id: str) -> str:
    if "/" in model_id:
        return model_id.rstrip("/").split("/")[-1]
    else:
        return model_id


def _normalize_hf_cache_path(path: str) -> str:
    """Normalize a local HuggingFace cache path before matching repo directories.

    We match registered repo ids like ``org/repo`` against cache directories like ``models--org--repo`` that appear in snapshot/blob paths.
    """
    return os.path.normpath(path).lower().replace("\\", "/")


def _in_hf_cache_repo(normalized_path: str, repo_id: str) -> bool:
    """Whether a normalized path lies in the HF cache directory of ``repo_id``.

    The cache directory must be a whole path component, so the cache of
    ``org/repo`` does not claim the cache of ``org/repo-image``.
    """
    cache_repo_dir = f"models--{repo_id.lower().replace('/', '--')}"
    return cache_repo_dir in normalized_path.split("/")


_EXACT_HF_MODEL_IDS = SENSENOVA_U1_MODEL_IDS | {VIDU_S3_HF_ID.lower()}


def _match_registered_hf_path(model_path: str) -> Optional[str]:
    """The registered HF id ``model_path`` names: exactly, by short name, or as
    a local HuggingFace cache path."""
    register_builtin_configs()
    all_model_hf_paths = sorted(_MODEL_HF_PATH_TO_NAME.keys(), key=len, reverse=True)

    # 1. Exact match
    if model_path in _MODEL_HF_PATH_TO_NAME:
        logger.debug(f"Resolved model path '{model_path}' from exact path match.")
        return model_path
    if is_vidu_s3_model(model_path):
        return VIDU_S3_HF_ID

    # 2. Partial match: find the best (longest) match against all registered model hf paths.
    model_short_name = get_model_short_name(model_path.lower())
    for registered_model_hf_id in all_model_hf_paths:
        if registered_model_hf_id.lower() in _EXACT_HF_MODEL_IDS:
            continue
        registered_model_name = get_model_short_name(registered_model_hf_id.lower())

        if registered_model_name in model_short_name:
            logger.debug(
                f"Resolved model name '{registered_model_hf_id}' from partial path match."
            )
            return registered_model_hf_id

    # 2b. Match local HuggingFace cache snapshot/blob paths such as:
    #   .../models--org--repo/snapshots/<hash>
    # This lets users pass a local HF cache snapshot directory directly even
    # when its basename is only the snapshot hash.
    # Example:
    #    /xxx/models--black-forest-labs--FLUX.2-dev-NVFP4/snapshots/142b87e70bc3006937b7093d89ff287b5f59f071
    # -> models--black-forest-labs--flux.2-dev-nvfp4 (a whole path component)
    normalized_model_path = _normalize_hf_cache_path(model_path)
    for registered_model_hf_id in all_model_hf_paths:
        if registered_model_hf_id.lower() in _EXACT_HF_MODEL_IDS:
            continue
        if _in_hf_cache_repo(normalized_model_path, registered_model_hf_id):
            logger.debug(
                "Resolved HuggingFace cache path '%s' to registered model '%s'.",
                model_path,
                registered_model_hf_id,
            )
            return registered_model_hf_id

    return None


def has_registered_diffusion_model_path(model_path: str) -> bool:
    # Built-in model paths are registered by the configs, not the pipelines.
    load_external_model_package()
    return (
        is_sensenova_u1_model(model_path)
        or _match_registered_hf_path(model_path) is not None
    )


def _flux1_schnell_config_info() -> ConfigInfo:
    from sglang.multimodal_gen.configs.pipeline_configs.flux import FluxPipelineConfig
    from sglang.multimodal_gen.configs.sample.flux import FluxSchnellSamplingParams

    return ConfigInfo(
        sampling_param_cls=FluxSchnellSamplingParams,
        pipeline_config_cls=FluxPipelineConfig,
    )


def _pipeline_class_name(model_path: str, revision: str | None) -> str:
    """The pipeline class the checkpoint's own index names, lowercased."""
    name = get_non_diffusers_pipeline_name(model_path)
    if name is None:
        name = maybe_download_model_index(model_path, revision=revision).get(
            "_class_name", ""
        )
    return name.lower()


_CONFIGS_PACKAGE = "sglang.multimodal_gen.configs."

# What _get_config_info() resolved in this process, and what the launcher of this
# process did, by its arguments.
_config_infos: Dict[tuple, Optional[ConfigInfo]] = {}
_launcher_config_infos: Dict[tuple, Optional[ConfigInfo]] = {}


def get_resolved_config_names(
    model_path: str, transformer_path: str | None = None
) -> tuple:
    """The configs resolved here for a model, by their names, for
    ``use_resolved_config_names`` in a process that serves it."""
    known = {**_config_infos, **_launcher_config_infos}
    resolved = {}
    for path, model_id, revision, _, pipeline_name in known:
        if path != model_path:
            continue
        # Some callers in that process name the override and some do not.
        for override in {None, transformer_path}:
            request = (path, model_id, revision, override, pipeline_name)
            info = (
                known[request]
                if request in known
                else _get_config_info(
                    path, model_id, revision, override, pipeline_name=pipeline_name
                )
            )
            classes = info and (info.sampling_param_cls, info.pipeline_config_cls)
            if all(
                cls.__module__.startswith(_CONFIGS_PACKAGE) for cls in classes or ()
            ):
                resolved[request] = classes and tuple(
                    f"{cls.__module__}:{cls.__qualname__}" for cls in classes
                )
    return tuple(resolved.items())


def use_resolved_config_names(resolved: tuple) -> None:
    """Resolve a model the way the launcher did, without the configs of the others."""
    for request, names in resolved:
        _launcher_config_infos[request] = names and ConfigInfo(
            *map(pkgutil.resolve_name, names)
        )
    _get_config_info.cache_clear()
    get_model_info.cache_clear()


@lru_cache(maxsize=1)
def _get_config_info(
    model_path: str,
    model_id: Optional[str] = None,
    revision: str | None = None,
    transformer_path: str | None = None,
    *,
    pipeline_name: str | None = None,
) -> Optional[ConfigInfo]:
    """
    Gets the ConfigInfo for a given model path using mappings and detectors.

    ``transformer_path`` is the ``--component-paths.transformer`` override: it replaces
    the transformer the loader reads, so its own config decides the default recipe.
    """
    load_external_model_package()
    request = (model_path, model_id, revision, transformer_path, pipeline_name)
    if request not in _launcher_config_infos:
        _config_infos[request] = _resolve_config_info(
            model_path,
            model_id,
            revision,
            transformer_path,
            pipeline_name=pipeline_name,
        )
        return _config_infos[request]
    return _launcher_config_infos[request]


def _resolve_config_info(
    model_path: str,
    model_id: Optional[str],
    revision: str | None,
    transformer_path: str | None,
    *,
    pipeline_name: str | None,
) -> Optional[ConfigInfo]:
    register_builtin_configs()
    from sglang.multimodal_gen.configs.pipeline_configs.flux import (
        effective_transformer_is_flux1_schnell,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.flux3_action import (
        FLUX3_ACTION_HF_PATHS,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.flux3_image import (
        FLUX3_IMAGE_HF_PATHS,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.hunyuan import (
        hunyuanvideo15_local_variant,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.praxis import PRAXIS_HF_PATHS

    all_model_hf_paths = sorted(_MODEL_HF_PATH_TO_NAME.keys(), key=len, reverse=True)

    # 0. Explicit model_id override: match a complete repo ID or its short name
    if model_id is not None:
        model_id_lower = model_id.lower()
        matches = {
            repo: config_id
            for repo, config_id in _MODEL_HF_PATH_TO_NAME.items()
            if model_id_lower in (repo.lower(), get_model_short_name(repo).lower())
        }
        # Mirrors can share a short name without making the config ambiguous.
        config_ids = set(matches.values())
        if len(config_ids) == 1:
            return _CONFIG_REGISTRY[config_ids.pop()]
        reason = (
            f"is ambiguous (use one of: {', '.join(sorted(matches))})"
            if matches
            else "did not match any registered model"
        )
        logger.warning(
            "--model-id '%s' %s; falling back to automatic detection.", model_id, reason
        )

    # SenseNova Hub IDs require an exact match, while local checkpoints are
    # identified from their config metadata rather than their directory name.
    if is_sensenova_u1_model(model_path):
        for registered_hf_id in all_model_hf_paths:
            if registered_hf_id.lower() in SENSENOVA_U1_MODEL_IDS:
                return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[registered_hf_id])

    # Local FLUX 3 Action exports are identified by their manifest, not their name.
    if is_flux3_action_package(model_path):
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[FLUX3_ACTION_HF_PATHS[0]])
    if is_praxis_package(model_path):
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[PRAXIS_HF_PATHS[0]])
    if is_flux3_image_package(model_path):
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[FLUX3_IMAGE_HF_PATHS[0]])

    # A local HunyuanVideo-1.5 copy names its variant in its files; its directory
    # name usually contains HunyuanVideo v1's short name.
    hunyuanvideo15_repo = hunyuanvideo15_local_variant(model_path)
    if hunyuanvideo15_repo in _MODEL_HF_PATH_TO_NAME:
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[hunyuanvideo15_repo])

    # A step-distilled transformer override takes the schnell recipe even when the base
    # checkpoint resolves to another registered FLUX.1 model; the base pipeline class
    # still has to be FLUX.1's.
    if transformer_path is not None and effective_transformer_is_flux1_schnell(
        model_path, transformer_path
    ):
        try:
            base_pipeline_name = pipeline_name or _pipeline_class_name(
                model_path, revision
            )
        except Exception:
            # An unreadable base index keeps the base's own registered config.
            base_pipeline_name = ""
        if base_pipeline_name == "fluxpipeline":
            return _flux1_schnell_config_info()

    # 1/2/2b. Exact, short-name, or local HuggingFace cache path match
    registered_hf_id = _match_registered_hf_path(model_path)
    if registered_hf_id is not None:
        return _CONFIG_REGISTRY.get(_MODEL_HF_PATH_TO_NAME[registered_hf_id])

    # 3. Use detectors
    pipeline_name = pipeline_name or _pipeline_class_name(model_path, revision)
    # Other families' transformer configs also set guidance_embeds to false, so the
    # pipeline class has to be FLUX.1's.
    if pipeline_name == "fluxpipeline" and effective_transformer_is_flux1_schnell(
        model_path, transformer_path
    ):
        return _flux1_schnell_config_info()
    # A local checkpoint that ships modular_model_index.json next to model_index.json
    # may name a finer-grained pipeline there (the Wan-Animate-2 variants);
    # maybe_download_model_index reads the modular file only when model_index.json is
    # absent, so probe the detectors with its class as well.
    modular_pipeline_name = (
        load_dict(os.path.join(model_path, "modular_model_index.json"))
        .get("_class_name", "")
        .lower()
    )
    probes = [model_path.lower(), pipeline_name]
    if modular_pipeline_name and modular_pipeline_name != pipeline_name:
        probes.append(modular_pipeline_name)

    matched_model_names = []
    for model_id, detector in _MODEL_NAME_DETECTORS:
        if any(detector(probe) for probe in probes):
            logger.debug(
                f"Matched model name '{model_id}' using a registered detector."
            )
            matched_model_names += [model_id]

    if len(matched_model_names) >= 1:
        if len(matched_model_names) > 1:
            logger.warning(
                "More than one model name is matched, using the first matched"
            )
        model_id = matched_model_names[0]
        return _CONFIG_REGISTRY.get(model_id)
    else:
        logger.debug(
            f"No model info found for model path: {model_path}. "
            f"Please check the model path or specify the model_id explicitly."
        )
        return None


# --- Part 3: Main Resolver ---


@dataclasses.dataclass
class ModelInfo:
    """
    Encapsulates all configuration information required to register a
    diffusers model within this framework.
    """

    sampling_param_cls: Any
    pipeline_config_cls: Type[PipelineConfig]
    # The class, or under defer_pipeline_import() the pipeline's name, which
    # pipeline_cls imports on first use.
    pipeline: Union[Type["ComposedPipelineBase"], str]

    @property
    def pipeline_cls(self) -> Type["ComposedPipelineBase"]:
        if not isinstance(self.pipeline, str):
            return self.pipeline
        pipeline_cls = get_pipeline_class(self.pipeline)
        if pipeline_cls is None:
            raise PipelineImportError(
                f"Pipeline class '{self.pipeline}' could not be imported; see the "
                "warning above."
            )
        return pipeline_cls


def _infer_diffusers_task_type(
    model_path: str, revision: str | None = None
) -> Optional[ModelTaskType]:
    """Infer the task type from the diffusers pipeline class name."""
    try:
        model_index = maybe_download_model_index(model_path, revision=revision)
        class_name = str(model_index.get("_class_name") or "")
    except Exception:
        return None
    task_type = infer_task_type_from_diffusers_class_name(class_name)
    if task_type is not None:
        logger.info(
            "Using task_type=%s for diffusers pipeline '%s'", task_type.name, class_name
        )
    return task_type


def _get_diffusers_model_info(
    model_path: Optional[str] = None,
    model_id: Optional[str] = None,
    revision: str | None = None,
) -> ModelInfo:
    """
    Get model info for diffusers backend.

    Returns a ModelInfo with DiffusersPipeline and generic configs.
    When model_path is provided and has a registered native config,
    inherits task_type from it so that validation (e.g. accepts_image_input)
    works correctly even under the diffusers backend.
    """
    from sglang.multimodal_gen.configs.pipeline_configs.diffusers_generic import (
        DIFFUSERS_TASK_TYPE_TO_CONFIG,
        DiffusersGenericPipelineConfig,
    )
    from sglang.multimodal_gen.configs.sample.diffusers_generic import (
        DiffusersGenericSamplingParams,
    )

    pipeline: Union[Type[ComposedPipelineBase], str] = "DiffusersPipeline"
    if not _PIPELINE_IMPORT_DEFERRED:
        from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import (
            DiffusersPipeline,
        )

        pipeline = DiffusersPipeline

    sampling_param_cls = DiffusersGenericSamplingParams
    pipeline_config_cls = DiffusersGenericPipelineConfig

    # If there is a registered native config for this model, inherit its task_type.
    # We use pre-defined static subclasses instead of make_dataclass so the config
    # class is pickle-safe for multiprocessing spawn (fixes #21453).
    if model_path is not None:
        config_info = _get_config_info(model_path, model_id=model_id, revision=revision)
        if config_info is not None:
            sampling_param_cls = config_info.sampling_param_cls
            native_task_type = config_info.pipeline_config_cls.task_type
            if native_task_type != DiffusersGenericPipelineConfig.task_type:
                pipeline_config_cls = DIFFUSERS_TASK_TYPE_TO_CONFIG.get(
                    native_task_type, DiffusersGenericPipelineConfig
                )
                logger.debug(
                    "Inherited task_type=%s from native config for diffusers backend",
                    native_task_type.name,
                )
        else:
            inferred = _infer_diffusers_task_type(model_path, revision=revision)
            if inferred is not None:
                pipeline_config_cls = DIFFUSERS_TASK_TYPE_TO_CONFIG.get(
                    inferred, DiffusersGenericPipelineConfig
                )

    return ModelInfo(
        sampling_param_cls=sampling_param_cls,
        pipeline_config_cls=pipeline_config_cls,
        pipeline=pipeline,
    )


@lru_cache(maxsize=1)
def get_model_info(
    model_path: str,
    backend: Optional[Union[str, "Backend"]] = None,
    model_id: Optional[str] = None,
    revision: str | None = None,
    transformer_path: str | None = None,
) -> Optional[ModelInfo]:
    """
    Resolves all necessary classes (pipeline, sampling, config) for a given model path.

    This function serves as the main entry point for model resolution. It performs two main tasks:
    1. Dynamically resolves the pipeline class by reading 'model_index.json' and matching
       '_class_name' against an auto-discovered registry of pipeline implementations.
    2. Resolves the associated configuration classes (for sampling and pipeline) using a
       manually registered mapping based on the model path.

    Args:
        backend: Backend to use ('auto', 'sglang', 'diffusers'). If None, uses 'auto'.
        transformer_path: The ``--component-paths.transformer`` override, if any.

    """
    # import Backend enum here to avoid circular imports
    from sglang.multimodal_gen.runtime.server_args import Backend

    # Normalize backend
    if backend is None:
        backend = Backend.AUTO
    elif isinstance(backend, str):
        backend = Backend.from_string(backend)

    if is_sensenova_u1_adapter_only_model(model_path):
        logger.error(
            "SenseNova-U1 adapter-only checkpoint '%s' does not contain base "
            "model weights or config. SenseNova-U1 adapters are not supported "
            "yet; use the base checkpoint 'sensenova/SenseNova-U1.5-8B-MoT' "
            "directly.",
            model_path,
        )
        return None

    # Handle explicit diffusers backend
    if backend == Backend.DIFFUSERS:
        logger.info(
            "Using diffusers backend for model '%s' (explicitly requested)", model_path
        )
        return _get_diffusers_model_info(
            model_path=model_path, model_id=model_id, revision=revision
        )

    # External packages can map checkpoints without a model_index.json.
    load_external_model_package()

    is_quantized = any(q in model_path.lower() for q in ["-4bit", "-awq", "-gptq"])
    pipeline_class_name = get_non_diffusers_pipeline_name(
        model_path, require_quantized_support=is_quantized
    )
    if is_quantized and not pipeline_class_name:
        logger.info(
            "No native quantized pipeline detected for '%s'. Falling back to diffusers.",
            model_path,
        )
        return _get_diffusers_model_info(
            model_path=model_path, model_id=model_id, revision=revision
        )

    if pipeline_class_name:
        # Known non-diffusers model, skip model_index.json download
        logger.debug(
            f"Using registered pipeline '{pipeline_class_name}' for non-diffusers model '{model_path}'"
        )
    else:
        # Try to get from model_index.json
        try:
            config = maybe_download_model_index(model_path, revision=revision)
        except Exception as e:
            logger.error(f"Could not read model config for '{model_path}': {e}")
            if backend == Backend.AUTO:
                logger.info("Falling back to diffusers backend")
                return _get_diffusers_model_info(
                    model_path=model_path, model_id=model_id, revision=revision
                )
            return None

        pipeline_class_name = config.get("_class_name")
        if not pipeline_class_name:
            logger.error(
                f"'_class_name' not found in model_index.json for '{model_path}'"
            )
            if backend == Backend.AUTO:
                logger.info("Falling back to diffusers backend")
                return _get_diffusers_model_info(
                    model_path=model_path, model_id=model_id, revision=revision
                )
            return None

    pipeline: Union[Type[ComposedPipelineBase], str, None]
    if _PIPELINE_IMPORT_DEFERRED:
        pipeline = pipeline_class_name if has_pipeline(pipeline_class_name) else None
    else:
        pipeline = get_pipeline_class(pipeline_class_name)
    if not pipeline:
        if backend == Backend.AUTO:
            logger.warning(
                f"Pipeline class '{pipeline_class_name}' specified in '{model_path}' has no native sglang support. "
                f"Falling back to diffusers backend."
            )
            return _get_diffusers_model_info(
                model_path=model_path, model_id=model_id, revision=revision
            )
        else:
            logger.error(
                f"Pipeline class '{pipeline_class_name}' specified in '{model_path}' is not a registered EntryClass in the framework. "
                f"Known pipelines: {get_declared_pipeline_names()}. "
                f"Consider using --backend diffusers to use vanilla diffusers pipeline."
            )
            return None

    # 3. Get configuration classes (sampling, pipeline config)
    config_info = _get_config_info(
        model_path,
        model_id=model_id,
        revision=revision,
        transformer_path=transformer_path,
        pipeline_name=pipeline_class_name.lower(),
    )
    if not config_info:
        if backend == Backend.AUTO:
            logger.warning(
                f"Could not resolve native configuration for model '{model_path}'. "
                f"Falling back to diffusers backend."
            )
            return _get_diffusers_model_info(
                model_path=model_path, model_id=model_id, revision=revision
            )
        else:
            register_builtin_configs()
            logger.error(
                f"Could not resolve configuration for model '{model_path}'. "
                "It is not a registered model path or detected by any registered model family detectors. "
                f"Known model paths: {list(_MODEL_HF_PATH_TO_NAME.keys())}. "
                f"Consider using --backend diffusers to use vanilla diffusers pipeline."
            )
            return None

    # 4. Combine and return the complete model info
    logger.debug("Using native sglang backend for model '%s'", model_path)
    model_info = ModelInfo(
        sampling_param_cls=config_info.sampling_param_cls,
        pipeline_config_cls=config_info.pipeline_config_cls,
        pipeline=pipeline,
    )
    logger.debug(f"Found model info: {model_info}")

    return model_info


def get_non_diffusers_pipeline_name(
    model_path: str, *, require_quantized_support: bool = False
) -> Optional[str]:
    """Get the pipeline name for a known non-diffusers model."""
    if is_magi2_base_model(model_path):
        return "Magi2BasePipeline"
    # A model alias alone does not establish support for quantized weights.
    if require_quantized_support:
        return None
    if is_vidu_s3_model(model_path):
        return "ViduS3Pipeline"
    if is_sensenova_u1_model(model_path):
        return "SenseNovaU1Pipeline"
    if is_flux3_action_package(model_path):
        return "Flux3ActionPipeline"
    if is_praxis_package(model_path):
        return "PraxisPipeline"
    if is_flux3_image_package(model_path):
        return "Flux3ImagePipeline"
    if is_lingbot_vla2_package(model_path):
        return "LingBotVLA2Pipeline"

    normalized_model_path = _normalize_hf_cache_path(model_path)
    model_short_name = get_model_short_name(normalized_model_path)
    for pattern, pipeline_name in KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS.items():
        pattern = pattern.lower()
        if "/" not in pattern and pattern in normalized_model_path:
            return pipeline_name
        if "/" in pattern and (
            normalized_model_path == pattern
            or model_short_name == get_model_short_name(pattern)
            or _in_hf_cache_repo(normalized_model_path, pattern)
        ):
            return pipeline_name
    return None


def is_registered_diffusion_model_path(model_path: str) -> bool:
    """Return whether the diffusion registry recognizes a model path."""
    return has_registered_diffusion_model_path(model_path) or (
        get_non_diffusers_pipeline_name(model_path) is not None
    )
