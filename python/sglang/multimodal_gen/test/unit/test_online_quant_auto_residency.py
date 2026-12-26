# SPDX-License-Identifier: Apache-2.0
"""Unit tests for auto-residency sizing with online quantization (e.g. --quantization fp8)."""

from unittest.mock import Mock, patch

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.flux import (
    Flux2KleinPipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.zimage import (
    ZImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args.server_args import ServerArgs

# Realistic (num_params, stored_bytes) sizes for FLUX.2-klein-4B (~14.1 GiB BF16)
_FLUX2_KLEIN_4B_SIZES = {
    "transformer": (4_000_000_000, 8_000_000_000),
    "text_encoder": (3_200_000_000, 6_400_000_000),
    "vae": (83_819_683, 167_639_366),
}

# Realistic (num_params, stored_bytes) sizes for Z-Image-Turbo (~19.3 GiB BF16)
_ZIMAGE_TURBO_SIZES = {
    "transformer": (6_154_908_736, 24_619_634_944),
    "text_encoder": (4_022_468_096, 8_044_936_192),
    "vae": (83_819_683, 335_278_732),
}


def _build_args(
    pipeline_config,
    *,
    memory_gb: int,
    available_memory_gb: int,
    checkpoint_sizes,
    kwargs: dict,
) -> ServerArgs:
    with (
        patch.object(
            type(pipeline_config),
            "from_kwargs",
            return_value=pipeline_config,
        ),
        patch(
            "sglang.multimodal_gen.configs.pipeline_configs.base.PipelineConfig.from_kwargs",
            return_value=pipeline_config,
        ),
        patch(
            "sglang.multimodal_gen.runtime.server_args.auto_tune.dit_parameter_count",
            Mock(return_value=None),
        ),
        patch(
            "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
            Mock(return_value=checkpoint_sizes),
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_cpu",
            return_value=False,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_mps",
            return_value=False,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_cuda",
            return_value=True,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.enable_dit_layerwise_offload_by_default",
            return_value=True,
        ),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.get_device_total_memory",
            return_value=memory_gb * 1024**3,
        ),
        patch(
            "sglang.multimodal_gen.runtime.server_args.auto_tune._device_capacity_gb",
            return_value=memory_gb,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.get_available_gpu_memory",
            return_value=available_memory_gb,
        ),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.get_available_gpu_memory_without_context",
            return_value=available_memory_gb,
        ),
    ):
        return ServerArgs.from_dict({"model_path": "/fake", **kwargs})


@pytest.mark.parametrize("quant", ["fp8", "mxfp8", "nvfp4", "mxfp4"])
def test_online_quant_keeps_all_components_resident_when_2x_bf16_fits(quant):
    args = _build_args(
        Flux2KleinPipelineConfig(),
        memory_gb=141,
        available_memory_gb=138,
        checkpoint_sizes=_FLUX2_KLEIN_4B_SIZES,
        kwargs={
            "model_path": "black-forest-labs/FLUX.2-klein-4B",
            "performance_mode": "auto",
            "quantization": quant,
        },
    )
    assert args.layerwise_offload_components is None
    assert not args.text_encoder_cpu_offload
    assert args.residency_mode("text_encoder") == RESIDENT
    assert args.residency_mode("transformer") == RESIDENT
    assert args.residency_mode("vae") == RESIDENT


def test_online_component_quantization_keeps_text_encoder_resident():
    args = _build_args(
        ZImagePipelineConfig(),
        memory_gb=141,
        available_memory_gb=138,
        checkpoint_sizes=_ZIMAGE_TURBO_SIZES,
        kwargs={
            "model_path": "Tongyi-MAI/Z-Image-Turbo",
            "performance_mode": "auto",
            "component_quantizations": {"transformer": "fp8"},
        },
    )
    assert args.layerwise_offload_components is None
    assert args.residency_mode("text_encoder") == RESIDENT


def test_online_quant_retains_offload_on_small_gpus():
    # 24 GiB GPU cannot hold 2x 19.3 GiB (~38.6 GiB) -> must keep offload!
    args = _build_args(
        ZImagePipelineConfig(),
        memory_gb=24,
        available_memory_gb=22,
        checkpoint_sizes=_ZIMAGE_TURBO_SIZES,
        kwargs={
            "model_path": "Tongyi-MAI/Z-Image-Turbo",
            "performance_mode": "auto",
            "quantization": "fp8",
        },
    )
    assert args.residency_mode("text_encoder") == LAYERWISE_OFFLOAD


@pytest.mark.parametrize("quant", ["bitsandbytes", "modelopt_fp8", "auto-round"])
def test_non_online_quant_keeps_conservative_policy(quant):
    args = _build_args(
        ZImagePipelineConfig(),
        memory_gb=141,
        available_memory_gb=138,
        checkpoint_sizes=_ZIMAGE_TURBO_SIZES,
        kwargs={
            "model_path": "Tongyi-MAI/Z-Image-Turbo",
            "performance_mode": "auto",
            "quantization": quant,
        },
    )
    assert args.residency_mode("text_encoder") == LAYERWISE_OFFLOAD


def test_online_quant_respects_explicit_text_encoder_offload():
    args = _build_args(
        Flux2KleinPipelineConfig(),
        memory_gb=141,
        available_memory_gb=138,
        checkpoint_sizes=_FLUX2_KLEIN_4B_SIZES,
        kwargs={
            "model_path": "black-forest-labs/FLUX.2-klein-4B",
            "performance_mode": "auto",
            "quantization": "fp8",
            "component_residency": ["text_encoder=layerwise-offload"],
        },
    )
    assert args.residency_mode("text_encoder") == LAYERWISE_OFFLOAD
