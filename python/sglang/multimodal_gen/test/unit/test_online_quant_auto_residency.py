# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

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
from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

_FLUX2_KLEIN_4B_SIZES = {
    "transformer": (4_000_000_000, 8_000_000_000),
    "text_encoder": (3_200_000_000, 6_400_000_000),
    "vae": (83_819_683, 167_639_366),
}

_ZIMAGE_TURBO_SIZES = {
    "transformer": (6_154_908_736, 24_619_634_944),
    "text_encoder": (4_022_468_096, 8_044_936_192),
    "vae": (83_819_683, 335_278_732),
}


def _build_args(*, flux=False, memory_gb=141, available_memory_gb=138, **overrides):
    if flux:
        pipeline = Flux2KleinPipelineConfig()
        path = "black-forest-labs/FLUX.2-klein-4B"
        sizes = _FLUX2_KLEIN_4B_SIZES
    else:
        pipeline = ZImagePipelineConfig()
        path = "Tongyi-MAI/Z-Image-Turbo"
        sizes = _ZIMAGE_TURBO_SIZES

    with (
        mock_cuda_platform(
            memory_gb=memory_gb, available_memory_gb=available_memory_gb
        ),
        patch.object(type(pipeline), "from_kwargs", return_value=pipeline),
        patch(
            "sglang.multimodal_gen.configs.pipeline_configs.base.PipelineConfig.from_kwargs",
            return_value=pipeline,
        ),
        patch(
            "sglang.multimodal_gen.runtime.server_args.auto_tune.dit_parameter_count",
            return_value=None,
        ),
        patch(
            "sglang.multimodal_gen.runtime.server_args.auto_tune.checkpoint_component_sizes",
            return_value=sizes,
        ),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch(
            "sglang.multimodal_gen.runtime.server_args.auto_tune._device_capacity_gb",
            return_value=memory_gb,
        ),
    ):
        return ServerArgs.from_dict(
            {"model_path": path, "performance_mode": "auto", **overrides}
        )


@pytest.mark.parametrize("quant", ["fp8", "mxfp8", "nvfp4", "mxfp4"])
def test_online_quant_keeps_all_components_resident_when_2x_bf16_fits(quant):
    args = _build_args(flux=True, quantization=quant)
    assert args.layerwise_offload_components is None
    assert not args.text_encoder_cpu_offload
    assert args.residency_mode("text_encoder") == RESIDENT
    assert args.residency_mode("transformer") == RESIDENT
    assert args.residency_mode("vae") == RESIDENT


def test_online_component_quantization_keeps_text_encoder_resident():
    args = _build_args(component_quantizations={"transformer": "fp8"})
    assert args.layerwise_offload_components is None
    assert args.residency_mode("text_encoder") == RESIDENT


def test_online_quant_retains_offload_on_small_gpus():
    args = _build_args(memory_gb=24, available_memory_gb=22, quantization="fp8")
    assert args.residency_mode("text_encoder") == LAYERWISE_OFFLOAD


@pytest.mark.parametrize("quant", ["bitsandbytes", "modelopt_fp8", "auto-round"])
def test_non_online_quant_keeps_conservative_policy(quant):
    args = _build_args(quantization=quant)
    assert args.residency_mode("text_encoder") == LAYERWISE_OFFLOAD


def test_online_quant_respects_explicit_text_encoder_offload():
    args = _build_args(
        flux=True,
        quantization="fp8",
        component_residency=["text_encoder=layerwise-offload"],
    )
    assert args.residency_mode("text_encoder") == LAYERWISE_OFFLOAD
