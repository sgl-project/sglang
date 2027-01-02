# SPDX-License-Identifier: Apache-2.0
"""Where the automatic memory policy puts the two DiTs of --model-variant
fl2va+ref2va: real ServerArgs normalization with simulated CUDA capacity, never
GPU execution."""

import pytest

from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3 as h3_config
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    FastH3PipelineConfig,
    MiniMaxH3PipelineConfig,
    PikaH3FlexPipelineConfig,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args import server_args as args_module
from sglang.multimodal_gen.test.unit.test_minimax_h3_image_server_args import (
    SimulatedCUDA,
)

DITS = ("transformer", "transformer_2")
DUAL = "fl2va+ref2va"


@pytest.fixture
def make_server(monkeypatch, tmp_path):
    def make(memory_gib, *, config=None, model_variant=DUAL, num_gpus=2, **kwargs):
        platform = SimulatedCUDA(memory_gib)
        for module in (args_module, auto_tune_module, h3_config):
            monkeypatch.setattr(module, "current_platform", platform)
        return ServerArgs(
            model_path=str(tmp_path / "not-a-model-no-weights"),
            pipeline_config=MiniMaxH3PipelineConfig() if config is None else config,
            model_variant=model_variant,
            num_gpus=num_gpus,
            log_level="error",
            output_path=str(tmp_path / "outputs"),
            input_save_path=str(tmp_path / "inputs"),
            **kwargs,
        )

    return make


def placement(args):
    return [args.residency_mode(name) for name in DITS]


@pytest.mark.parametrize(
    "config_cls", [MiniMaxH3PipelineConfig, PikaH3FlexPipelineConfig]
)
def test_both_dits_stay_resident_when_both_fit(make_server, config_cls):
    # 120 GiB for one DiT with the rest of the pipeline, 61.73 GiB more for the second
    for memory_gib in (268, 181.8):
        args = make_server(memory_gib, config=config_cls())
        assert placement(args) == [RESIDENT, RESIDENT]
        assert args.residency_mode("text_encoder") == RESIDENT


@pytest.mark.parametrize("memory_gib", [181.7, 140, 120])
def test_one_dit_on_the_gpu_at_a_time_when_only_one_fits(make_server, memory_gib):
    args = make_server(memory_gib)
    # both are moved whole; the denoising stage keeps the one that ran last on
    # the GPU because the placement is automatic, not explicit
    assert placement(args) == [COMPONENT_OFFLOAD, COMPONENT_OFFLOAD]
    assert [args.explicit_residency_mode(name) for name in DITS] == [None, None]
    assert args.residency_mode("text_encoder") == RESIDENT


@pytest.mark.parametrize("memory_gib", [119.9, 80])
def test_startup_fails_when_no_dit_fits(make_server, memory_gib):
    with pytest.raises(ValueError, match="cannot keep even one of them") as error:
        make_server(memory_gib)
    message = str(error.value)
    for text in (
        f"--model-variant {DUAL}",
        "transformer, transformer_2",
        f"{memory_gib:.1f} GiB is free",
        "120.0 GiB to keep one DiT resident",
        "(181.7 GiB for all of them)",
        "--component-residency dit=layerwise-offload",
        "--dit-cpu-offload true",
    ):
        assert text in message


@pytest.mark.parametrize(
    "memory_gib,kwargs,expected",
    [
        (140, {"dit_cpu_offload": False}, [RESIDENT, RESIDENT]),
        (268, {"dit_cpu_offload": True}, [COMPONENT_OFFLOAD, COMPONENT_OFFLOAD]),
        (
            80,
            {"component_residency": "dit=layerwise-offload"},
            [LAYERWISE_OFFLOAD, LAYERWISE_OFFLOAD],
        ),
        (
            140,
            {"component_residency": "transformer_2=component-offload"},
            [RESIDENT, COMPONENT_OFFLOAD],
        ),
    ],
)
def test_explicit_placement_wins(make_server, memory_gib, kwargs, expected):
    assert placement(make_server(memory_gib, **kwargs)) == expected


@pytest.mark.parametrize("memory_gib", [80, 140, 268])
def test_single_partition_server_keeps_its_policy(make_server, memory_gib):
    args = make_server(memory_gib, model_variant="fl2va")
    resident = args.residency_mode("transformer") == RESIDENT
    assert resident == (memory_gib >= 120)


def test_other_modes_and_single_partition_releases_are_not_planned(make_server):
    # memory mode offloads by itself; FastH3 reports its own --model-variant error
    assert RESIDENT not in placement(make_server(80, performance_mode="memory"))
    with pytest.raises(ValueError, match="FastH3 ships one"):
        make_server(80, config=FastH3PipelineConfig())


def test_speed_mode_counts_extra_dit_and_routes_overflow_through_dual_policy(
    make_server, monkeypatch
):
    """fl2va+ref2va checkpoint sizing only sees FL2VA; speed admission must still
    count transformer_2 so AdaLN savings never bypass maybe_plan_extra_dit_residency."""
    gib = 1024**3
    fl2va_only_sizes = {
        "transformer": (int(61.73 * gib) // 2, int(61.73 * gib)),
        "text_encoder": (int(48.0 * gib) // 2, int(48.0 * gib)),
        "video_vae": (int(9.8 * gib) // 4, int(9.8 * gib)),
    }
    monkeypatch.setattr(
        auto_tune_module,
        "checkpoint_component_sizes",
        lambda *_a, **_kw: fl2va_only_sizes,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.models.encoders.folding.group_has_measured_topology",
        lambda *_a, **_kw: True,
    )
    # 4x80 GiB H100 Ulysses4: FL2VA alone fits under AdaLN discount (~69.6 GiB),
    # but adding transformer_2 needs ~101.5 GiB -> must fall back to auto extra-DiT policy.
    monkeypatch.setattr(auto_tune_module, "_device_capacity_gb", lambda *_a: 80.0)
    with pytest.raises(ValueError, match="cannot keep even one of them"):
        make_server(
            78.5,
            performance_mode="speed",
            num_gpus=4,
            ulysses_degree=4,
        )

    # 1x140 GiB H200: both DiTs still exceed 140 GiB, so speed delegates to auto's
    # whole-DiT component-offload policy.
    monkeypatch.setattr(auto_tune_module, "_device_capacity_gb", lambda *_a: 140.0)
    h200 = make_server(140.0, performance_mode="speed", num_gpus=1)
    assert placement(h200) == [COMPONENT_OFFLOAD, COMPONENT_OFFLOAD]

    # 1x288 GiB B300: both DiTs genuinely fit with headroom -> stay resident.
    monkeypatch.setattr(auto_tune_module, "_device_capacity_gb", lambda *_a: 288.0)
    b300 = make_server(285.0, performance_mode="speed", num_gpus=1)
    assert placement(b300) == [RESIDENT, RESIDENT]
