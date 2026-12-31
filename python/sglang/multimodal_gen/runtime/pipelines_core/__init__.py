# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""
Diffusion pipelines for sglang.multimodal_gen.

This package contains diffusion pipelines for generating videos and images.
"""

from typing import TYPE_CHECKING, Any, cast

from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
        ComposedPipelineBase,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
        LoRAPipeline,
    )

    class PipelineWithLoRA(LoRAPipeline, ComposedPipelineBase):
        """Type for a pipeline that has both ComposedPipelineBase and LoRAPipeline functionality."""


logger = init_logger(__name__)


def __getattr__(name: str) -> Any:
    # The pipeline classes and hub helpers import every loader, model layer and
    # diffusers; light importers of this package (Req, schedule_batch) must not.
    if name == "ComposedPipelineBase":
        from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
            ComposedPipelineBase,
        )

        return ComposedPipelineBase
    if name == "LoRAPipeline":
        from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
            LoRAPipeline,
        )

        return LoRAPipeline
    if name in ("maybe_download_model", "verify_model_config_and_directory"):
        from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils

        return getattr(hf_diffusers_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_pipeline(
    server_args: ServerArgs,
) -> "PipelineWithLoRA":
    """
    Only works with valid hf diffusers configs. (model_index.json)
    We want to build a pipeline based on the inference args mode_path:
    1. download the model from the hub if it's not already downloaded
    2. verify the model config and directory
    3. based on the config, determine the pipeline class
    """
    from sglang.multimodal_gen.registry import get_model_info

    model_path = server_args.model_path

    # Check if pipeline class is explicitly specified
    if server_args.pipeline_class_name:
        from sglang.multimodal_gen.registry import (
            PipelineImportError,
            get_declared_pipeline_names,
            get_pipeline_class,
        )

        logger.info(f"Requested pipeline_class_name: {server_args.pipeline_class_name}")
        pipeline_cls = get_pipeline_class(server_args.pipeline_class_name)
        if pipeline_cls is None:
            known = get_declared_pipeline_names()
            # The launcher resolves the model again for a pipeline that exists
            # and cannot be imported.
            error = (
                PipelineImportError
                if server_args.pipeline_class_name in known
                else ValueError
            )
            raise error(
                f"Pipeline class '{server_args.pipeline_class_name}' not found in registry. "
                f"Known pipelines: {known}"
            )
        logger.info(
            f"✓ Using explicitly specified pipeline: {server_args.pipeline_class_name} (class: {pipeline_cls.__name__})"
        )
    else:
        logger.info("No pipeline_class_name specified, using model_index.json")

        model_info = get_model_info(
            model_path,
            backend=server_args.backend,
            model_id=server_args.model_id,
            revision=server_args.revision,
        )
        pipeline_cls = model_info.pipeline_cls
        logger.info(f"Using pipeline from model_index.json: {pipeline_cls.__name__}")

    # instantiate the pipelines
    pipeline = pipeline_cls(model_path, server_args)

    logger.info("Pipeline instantiated")

    return cast("PipelineWithLoRA", pipeline)


__all__ = [
    "build_pipeline",
    "ComposedPipelineBase",
    "Req",
    "LoRAPipeline",
]
