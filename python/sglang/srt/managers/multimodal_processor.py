# TODO: also move pad_input_ids into this module
import importlib
import inspect
import logging
import pkgutil

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.token_space_mm_process.registry import (
    serving_spec_for,
    strategy_for,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import get_mm, get_model
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

PROCESSOR_MAPPING = {}


def import_processors(package_name: str, overwrite: bool = False):
    package = importlib.import_module(package_name)
    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            try:
                module = importlib.import_module(name)
            except Exception as e:
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            all_members = inspect.getmembers(module, inspect.isclass)
            classes = [
                member
                for name, member in all_members
                if member.__module__ == module.__name__
            ]
            for cls in (
                cls for cls in classes if issubclass(cls, BaseMultimodalProcessor)
            ):
                assert hasattr(cls, "models")
                for arch in getattr(cls, "models"):
                    if overwrite:
                        for model_cls, processor_cls in PROCESSOR_MAPPING.items():
                            if model_cls.__name__ == arch.__name__:
                                del PROCESSOR_MAPPING[model_cls]
                                break
                    PROCESSOR_MAPPING[arch] = cls


def get_mm_processor_cls(hf_config, model_config=None):
    """The class :func:`get_mm_processor` would instantiate, or ``None`` when the
    architecture has no registered processor."""
    model_impl = str(get_model().model_impl).lower()
    uses_transformers_backend = model_impl == "transformers"
    if model_impl == "auto" and model_config is not None:
        from sglang.srt.model_loader.utils import get_resolved_model_impl

        uses_transformers_backend = (
            get_resolved_model_impl(model_config) == ModelImpl.TRANSFORMERS
        )

    # The transformers backend keeps the legacy processors.
    if get_mm().enable_token_space_processor and not uses_transformers_backend:
        strategy_class = strategy_for(hf_config)
        if strategy_class is not None:
            return TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
                strategy_class, serving_spec_for(hf_config)
            )
    if get_mm().enable_token_space_processor:
        # The legacy processors below never read the token-space loader keys.
        unread = [
            key
            for key in ("image_decoder", "image_rgb_conversion")
            if key in (get_mm().mm_process_config or {})
        ]
        if unread:
            raise ValueError(
                f"mm_process_config {unread} are read by the token-space processor only, "
                f"and {hf_config.architectures} is served by a legacy processor"
            )

    for model_cls, processor_cls in PROCESSOR_MAPPING.items():
        if model_cls.__name__ not in hf_config.architectures:
            continue
        if not uses_transformers_backend or getattr(
            processor_cls, "supports_transformers_backend", False
        ):
            return processor_cls

    if uses_transformers_backend:
        from sglang.srt.multimodal.processors.transformers_auto import (
            TransformersAutoMultimodalProcessor,
        )

        return TransformersAutoMultimodalProcessor

    return None


def get_mm_processor(
    hf_config,
    server_args: ServerArgs,
    processor,
    transport_mode,
    model_config=None,
    **kwargs,
) -> BaseMultimodalProcessor:
    processor_cls = get_mm_processor_cls(hf_config, model_config)
    if processor_cls is None:
        raise ValueError(
            f"No processor registered for architecture: {hf_config.architectures}.\n"
            f"Registered architectures: {[model_cls.__name__ for model_cls in PROCESSOR_MAPPING.keys()]}"
        )
    mm_processor = processor_cls(
        hf_config, server_args, processor, transport_mode, **kwargs
    )
    # Bound after construction, so a subclass's own constructor needs no new argument.
    if model_config is not None and isinstance(
        mm_processor, (BaseMultimodalProcessor, TokenSpaceSGLangProcessor)
    ):
        mm_processor.bind_model_dtype(model_config.dtype)
    return mm_processor
