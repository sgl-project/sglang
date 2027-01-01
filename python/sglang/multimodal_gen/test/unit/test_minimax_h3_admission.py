# SPDX-License-Identifier: Apache-2.0
"""High-value task, partition, and public request admission contracts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.minimax_h3 import (
    MiniMaxH3SamplingParams,
    PikaH3FlexSamplingParams,
)
from sglang.multimodal_gen.runtime.entrypoints.cli.generate import (
    add_multimodal_gen_generate_args,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionRequirements,
)
from sglang.multimodal_gen.runtime.loader.checkpoints.minimax_h3 import (
    validate_minimax_h3_checkpoint_variant,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.pipelines import minimax_h3_pipeline
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    prequeue,
    reference_encoding,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.release_metadata import (
    MiniMaxH3PartitionAdmissionStage,
    MiniMaxH3ReleaseMetadata,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.request_validation import (
    minimax_h3_validate_canonical_request,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_resolve_plan,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    MiniMaxH3DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    partition_for_task,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args.server_args import Backend

TARGET = {
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "duration_seconds": 5.0,
}


@pytest.mark.parametrize(
    ("task", "conditions", "partition", "visual", "audio", "chains"),
    [
        ("t2va", [], "fl2va", [], [], []),
        (
            "fl2va",
            [
                {
                    "type": "image",
                    "uri": "file:///first.png",
                    "role": "keyframe",
                    "frame_index": 0,
                },
                {
                    "type": "image",
                    "uri": "file:///last.png",
                    "role": "keyframe",
                    "frame_index": -1,
                },
            ],
            "fl2va",
            [0, 1],
            [],
            ["image.target_canvas", "image.target_canvas"],
        ),
        (
            "ref2va",
            [
                {
                    "type": "image",
                    "uri": "file:///image.png",
                    "role": "reference",
                },
                {
                    "type": "video",
                    "uri": "file:///video.mp4",
                    "role": "reference",
                    "start_time_seconds": 12.5,
                },
                {
                    "type": "audio",
                    "uri": "file:///audio.wav",
                    "role": "reference",
                },
                {
                    "type": "video_audio",
                    "uri": "file:///av.mp4",
                    "role": "reference",
                },
            ],
            "ref2va",
            [0, 1, 3],
            [1, 2, 3],
            [
                "image.reference_preserve",
                "video.reference_preserve",
                "audio",
                "video_audio.reference_preserve",
            ],
        ),
        (
            "ref2va",
            [
                {
                    "type": "image",
                    "uri": "file:///first.png",
                    "role": "keyframe",
                    "frame_index": 0,
                },
                {
                    "type": "image",
                    "uri": "file:///subject.png",
                    "role": "reference",
                },
            ],
            "ref2va",
            [0, 1],
            [],
            ["image.target_canvas", "image.reference_preserve"],
        ),
    ],
)
def test_public_tasks_resolve_to_exact_partition_and_encoder_plan(
    task, conditions, partition, visual, audio, chains
):
    canonical = minimax_h3_validate_canonical_request(
        task=task,
        prompt="contract",
        conditions=conditions,
        target=TARGET,
        seed=0,
    )
    plan = minimax_h3_resolve_plan(canonical)

    assert partition_for_task(task) == partition
    assert plan.task == task
    assert plan.encoders["visual"] == visual
    assert plan.encoders["audio"] == audio
    assert [material.material_chain for material in plan.materials] == chains
    if task == "ref2va":
        assert plan.encoders["qwen"]["ordered_condition_indices"] == [
            index
            for index, condition in enumerate(conditions)
            if condition["role"] == "reference"
        ]
    for index, condition in enumerate(conditions):
        if condition.get("start_time_seconds") is not None:
            assert plan.materials[index].start_time_seconds == 12.5
    assert plan.shape["frame_count"] == 124
    assert plan.shape["video_latent_t"] == 37


def test_ref2va_rejects_keyframes_without_a_reference():
    with pytest.raises(ValueError, match="at least one reference"):
        minimax_h3_validate_canonical_request(
            task="ref2va",
            prompt="contract",
            conditions=[
                {
                    "type": "image",
                    "uri": "file:///first.png",
                    "role": "keyframe",
                    "frame_index": 0,
                }
            ],
            target=TARGET,
        )


@pytest.mark.parametrize(
    ("partition", "tasks"),
    [("fl2va", ["t2va", "fl2va"]), ("ref2va", ["ref2va"])],
)
def test_loaded_weight_partition_admits_only_its_declared_tasks(partition, tasks):
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": partition,
                "tasks": tasks,
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )

    assert [metadata.canonical_task(task) for task in tasks] == tasks
    rejected = "ref2va" if partition == "fl2va" else "t2va"
    with pytest.raises(ValueError):
        metadata.canonical_task(rejected)


@pytest.mark.parametrize("weights", [None, "owner/repo/merged_ref2va_int8.safetensors"])
def test_hybrid_override_loads_ref_config_and_admits_all_native_tasks(weights):
    model_index = {
        "_minimax_h3": {
            "schema_version": 1,
            "partition": "ref2va",
            "tasks": ["ref2va"],
            "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
        }
    }
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.server_args = SimpleNamespace(
        model_variant="hybrid",
        model_subfolder=None,
        component_weights_paths={"transformer": weights} if weights else {},
        transformer_weights_path=None,
    )
    with patch.object(
        ComposedPipelineBase, "_load_config", return_value=model_index
    ) as load:
        if weights is None:
            with pytest.raises(ValueError, match="requires explicit merged weights"):
                pipeline._load_config()
            load.assert_not_called()
            return
        pipeline._load_config()

    assert pipeline.server_args.model_subfolder == "Ref2VA"
    assert model_index["_minimax_h3"]["tasks"] == ["ref2va"]
    validate_minimax_h3_checkpoint_variant([weights], "hybrid")
    stage = MiniMaxH3PartitionAdmissionStage(pipeline.release_metadata)
    for task in ("t2va", "fl2va", "ref2va"):
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(task=task, quality="exact"),
            num_inference_steps=50,
        )
        assert (
            stage.forward(batch, SimpleNamespace(minimax_h3_adaln_online=False))
            is batch
        )
    with pytest.raises(ValueError):
        pipeline.release_metadata.canonical_task("unknown")


def _write_partition(root, subfolder, partition, tasks, **contract):
    os.makedirs(os.path.join(root, subfolder, "pika"))
    os.makedirs(os.path.join(root, subfolder, "transformer"))
    open(os.path.join(root, subfolder, "pika", "adapter.safetensors"), "w").close()
    model_index = {
        "_class_name": "PikaH3FlexPipeline",
        "_diffusers_version": "0.32.2",
        "transformer": ["diffusers", "MiniMaxH3DiTModel"],
        "_minimax_h3": {
            "schema_version": 1,
            "partition": partition,
            "tasks": tasks,
            "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            "dmd_denoising_steps": [1000, 750, 500, 250, 100, 40],
            "stochastic_sampling": True,
            "lora_adapter": "pika/adapter.safetensors",
            **contract,
        },
    }
    with open(os.path.join(root, subfolder, "model_index.json"), "w") as f:
        json.dump(model_index, f)
    return model_index


def _dual_pipeline(root):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.server_args = SimpleNamespace(
        model_variant="fl2va+ref2va",
        model_subfolder=None,
        component_weights_paths={},
        transformer_weights_path=None,
        component_paths={},
        lora_path=None,
        model_path=root,
        revision=None,
    )
    pipeline.model_path = os.path.join(root, "FL2VA")
    pipeline._required_config_modules = ["text_encoder", "transformer"]
    pipeline.dual_variant_lora_adapters = []
    return pipeline


def test_dual_variant_loads_the_ref2va_transformer_and_admits_both(tmp_path):
    root = str(tmp_path)
    model_index = _write_partition(root, "FL2VA", "fl2va", ["t2va", "fl2va"])
    _write_partition(root, "Ref2VA", "ref2va", ["ref2va"])
    pipeline = _dual_pipeline(root)
    with (
        patch.object(ComposedPipelineBase, "_load_config", return_value=model_index),
        patch.object(minimax_h3_pipeline, "maybe_download_model") as download,
    ):
        pipeline._load_config()

    # both partitions are on disk: nothing is downloaded
    download.assert_not_called()
    # the shared components come from FL2VA, the second transformer from Ref2VA
    assert pipeline.server_args.model_subfolder == "FL2VA"
    assert pipeline.required_config_modules == [
        "text_encoder",
        "transformer",
        "transformer_2",
    ]
    assert model_index["transformer_2"] == model_index["transformer"]
    assert pipeline.server_args.component_paths == {
        "transformer_2": os.path.join(root, "Ref2VA", "transformer")
    }
    # each transformer merges its own adapter; none applies to both
    assert pipeline.server_args.lora_path is None
    assert pipeline.dual_variant_lora_adapters == [
        ("fl2va", "transformer", os.path.join(root, "FL2VA/pika/adapter.safetensors")),
        (
            "ref2va",
            "transformer_2",
            os.path.join(root, "Ref2VA/pika/adapter.safetensors"),
        ),
    ]
    stage = MiniMaxH3PartitionAdmissionStage(pipeline.release_metadata)
    for task in ("t2va", "fl2va", "ref2va"):
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(task=task, quality="exact"),
            num_inference_steps=6,
        )
        assert (
            stage.forward(batch, SimpleNamespace(minimax_h3_adaln_online=False))
            is batch
        )
    with pytest.raises(ValueError):
        pipeline.release_metadata.canonical_task("t2i")


def test_dual_variant_downloads_the_ref2va_partition_from_the_hub(tmp_path):
    root = str(tmp_path)
    model_index = _write_partition(root, "FL2VA", "fl2va", ["t2va", "fl2va"])
    pipeline = _dual_pipeline(root)
    # the base loader fetched FL2VA/** of the Hub repository into root
    pipeline.server_args.model_path = "MiniMaxAI/MiniMax-H3"
    pipeline.server_args.revision = "main"

    def download(model_id, **kwargs):
        _write_partition(root, "Ref2VA", "ref2va", ["ref2va"])
        return root

    with (
        patch.object(ComposedPipelineBase, "_load_config", return_value=model_index),
        patch.object(
            minimax_h3_pipeline, "maybe_download_model", side_effect=download
        ) as fetch,
    ):
        pipeline._load_config()

    fetch.assert_called_once_with(
        "MiniMaxAI/MiniMax-H3",
        allow_patterns=["Ref2VA/**"],
        revision="main",
        model_subfolder="Ref2VA",
    )
    assert pipeline.server_args.component_paths == {
        "transformer_2": os.path.join(root, "Ref2VA", "transformer")
    }
    assert pipeline.dual_variant_lora_adapters[1] == (
        "ref2va",
        "transformer_2",
        os.path.join(root, "Ref2VA/pika/adapter.safetensors"),
    )
    assert pipeline.release_metadata.tasks == ("t2va", "fl2va", "ref2va")


def test_dual_variant_needs_one_sampling_contract(tmp_path):
    root = str(tmp_path)
    model_index = _write_partition(root, "FL2VA", "fl2va", ["t2va", "fl2va"])
    _write_partition(
        root,
        "Ref2VA",
        "ref2va",
        ["ref2va"],
        sigma_shift_scales={"video": 5.0, "audio": 3.0},
    )
    pipeline = _dual_pipeline(root)
    with patch.object(ComposedPipelineBase, "_load_config", return_value=model_index):
        with pytest.raises(ValueError, match="sampling contract"):
            pipeline._load_config()


@pytest.mark.parametrize("dual", [False, True])
def test_dual_variant_releases_the_idle_dit_before_placing_the_other(dual):
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.transformer = torch.nn.Linear(1, 1)
    stage.transformer_2 = torch.nn.Linear(1, 1) if dual else None
    calls = []
    stage.finish_unused_declared_component = lambda *, component_name, module: (
        calls.append(("release", component_name, module))
    )
    stage._manage_dit_use_site = lambda module, name, batch: calls.append(
        ("use", name, module)
    )
    stage._declared_component_use = lambda *, component_name: component_name

    stage._component_residency_manager = None
    assert stage._begin_dit_use(True, None) is (
        stage.transformer_2 or stage.transformer
    )
    assert calls == []

    stage._component_residency_manager = SimpleNamespace(
        begin_use=lambda use, module: calls.append(("use", use, module))
    )
    ref2va = stage._begin_dit_use(True, None)
    t2va = stage._begin_dit_use(False, None)
    assert t2va is stage.transformer
    if not dual:
        assert ref2va is stage.transformer
        assert calls == [
            ("use", "transformer", stage.transformer),
            ("use", "transformer", stage.transformer),
        ]
        return
    # the DiT kept ready after the previous request leaves before the other is placed
    assert ref2va is stage.transformer_2
    assert calls == [
        ("release", "transformer", stage.transformer),
        ("use", "transformer_2", stage.transformer_2),
        ("release", "transformer_2", stage.transformer_2),
        ("use", "transformer", stage.transformer),
    ]


@pytest.mark.parametrize("performance_mode", ["auto", "speed"])
@pytest.mark.parametrize("explicit_mode", [None, "component-offload"])
def test_dual_variant_dit_uses_keep_the_last_dit_ready(performance_mode, explicit_mode):
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.vae = None
    stage.pipeline = None
    stage._registered_stage_name = "denoising"
    stage.transformer = torch.nn.Linear(1, 1)
    stage.transformer_2 = torch.nn.Linear(1, 1)
    server_args = SimpleNamespace(
        performance_mode=performance_mode,
        explicit_residency_mode=lambda name: explicit_mode,
    )
    uses = stage.component_uses(server_args)
    assert [use.component_name for use in uses] == ["transformer", "transformer_2"]
    for use in uses:
        # a request alone says which DiT it runs: never prefetch the first one
        assert not use.allow_prefetch and use.memory_intensive
        # the automatic placement keeps the DiT that ran last on the GPU
        assert use.keep_ready_after_request == (
            performance_mode == "auto" and explicit_mode is None
        )

    stage.transformer_2 = None
    (single,) = stage.component_uses(server_args)
    assert single.allow_prefetch and not single.keep_ready_after_request


def test_synthetic_warmup_target_honors_warmup_flags():
    def target(num_frames=None, resolution=None):
        width, height = map(int, (resolution or "896x512").split("x"))
        req = SimpleNamespace(num_frames=17, width=width, height=height)
        server_args = SimpleNamespace(
            warmup_num_frames=num_frames,
            warmup_resolutions=None if resolution is None else [resolution],
        )
        return MiniMaxH3SamplingParams._synthetic_warmup_target(req, server_args)

    assert target() == TARGET
    assert target(num_frames=345) == {**TARGET, "duration_seconds": 345 / 24.0}
    assert target(resolution="768x1344") == {**TARGET, "aspect_ratio": "9:16"}
    assert target(resolution="1344x768") == TARGET
    # The short edge follows the flag as well as the aspect.
    assert target(resolution="832x464") == {**TARGET, "short_edge": 464}
    assert target(resolution="864x480") == {**TARGET, "short_edge": 480}
    assert target(resolution="960x544") == {**TARGET, "short_edge": 544}


def test_duration_admission_accepts_released_4_to_15_second_range():
    for duration in (4.0, 15.0):
        target = {**TARGET, "duration_seconds": duration}
        canonical = minimax_h3_validate_canonical_request(
            task="t2va",
            prompt="duration contract",
            conditions=[],
            target=target,
            seed=0,
        )
        assert canonical["target"]["duration_seconds"] == duration

    for duration in (3.9, 15.1):
        target = {**TARGET, "duration_seconds": duration}
        with pytest.raises(ValueError, match=r"\[4, 15\]"):
            minimax_h3_validate_canonical_request(
                task="t2va",
                prompt="duration contract",
                conditions=[],
                target=target,
                seed=0,
            )


def test_video_adapter_lowers_only_native_fields_and_rejects_cfg():
    request = VideoGenerationsRequest(
        prompt="contract",
        task="t2va",
        conditions=[],
        target=TARGET,
        flow_shift=8.0,
        audio_flow_shift=2.0,
        quality="high",
        imgvid_cond_noise_aug_for_inference=0.75,
        audio_cond_noise_aug_for_inference=0.5,
    )
    generic = {
        "prompt": request.prompt,
        "seed": request.seed,
        "flow_shift": request.flow_shift,
    }

    lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(request, generic)
    assert lowered == {
        "prompt": "contract",
        "seed": request.seed,
        "task": "t2va",
        "conditions": [],
        "target": TARGET,
        "flow_shift": 8.0,
        "audio_flow_shift": 2.0,
        "quality": "high",
        "imgvid_cond_noise_aug_for_inference": 0.75,
        "audio_cond_noise_aug_for_inference": 0.5,
    }

    with pytest.raises(ValueError):
        MiniMaxH3SamplingParams.lower_video_request_kwargs(
            request, {**generic, "guidance_scale": 7.5}
        )


def test_generate_cli_request_passes_admission(tmp_path):
    """`sglang generate` had no way to send the H3 task and target, and `--task`
    parsed as `--task-type`, so every offline H3 run failed admission."""
    argv = [
        "--model-path",
        "MiniMaxAI/MiniMax-H3",
        "--model-variant",
        "fl2va",
        "--task",
        "t2va",
        "--target",
        json.dumps(TARGET),
        "--conditions",
        "[]",
        "--output-path",
        str(tmp_path),
        "--save-output",
    ]
    parser = argparse.ArgumentParser()
    with patch.object(sys, "argv", ["sglang", "generate", *argv]):
        add_multimodal_gen_generate_args(parser)
    args, unknown = parser.parse_known_args(argv)
    assert unknown == []
    assert "task_type" not in vars(args)

    params = MiniMaxH3SamplingParams(
        **MiniMaxH3SamplingParams.get_cli_args(args), prompt="A cat on a beach."
    )
    params._video_hooks().validate_sampling_params(params)
    canonical = params.build_request_extra()["minimax_h3_canonical_request"]

    assert canonical["task"] == "t2va"
    assert canonical["conditions"] == []
    assert canonical["target"] == TARGET


def test_reference_resize_mode_is_declared_as_video_request_extra():
    assert (
        "reference_resize_mode" in MiniMaxH3SamplingParams.video_request_extra_fields()
    )


def test_video_adapter_lowers_reference_resize_mode():
    request = VideoGenerationsRequest(
        prompt="contract",
        task="ref2va",
        conditions=[
            {
                "type": "image",
                "uri": "file:///reference.png",
                "role": "reference",
            }
        ],
        target=TARGET,
        reference_resize_mode="match",
    )
    lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(
        request,
        {"prompt": request.prompt, "seed": request.seed},
    )

    assert lowered["reference_resize_mode"] == "match"


def test_video_adapter_does_not_override_default_reference_resize_mode():
    request = VideoGenerationsRequest(
        prompt="contract",
        task="ref2va",
        conditions=[
            {
                "type": "image",
                "uri": "file:///reference.png",
                "role": "reference",
            }
        ],
        target=TARGET,
    )
    lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(
        request,
        {"prompt": request.prompt, "seed": request.seed},
    )

    assert "reference_resize_mode" not in lowered


def test_pika_h3_flex_defaults_to_pika_reference_resize():
    assert MiniMaxH3SamplingParams().reference_resize_mode == "max"
    assert PikaH3FlexSamplingParams().reference_resize_mode == "diffusers"
    assert (
        PikaH3FlexSamplingParams(reference_resize_mode="max").reference_resize_mode
        == "max"
    )


def test_sampling_params_normalizes_reference_resize_mode():
    assert (
        MiniMaxH3SamplingParams(reference_resize_mode=" MATCH ").reference_resize_mode
        == "match"
    )
    assert (
        MiniMaxH3SamplingParams(
            reference_resize_mode=" DIFFUSERS "
        ).reference_resize_mode
        == "diffusers"
    )


@pytest.mark.parametrize("bad_mode", ["unknown", "", None, 1])
def test_sampling_params_rejects_invalid_reference_resize_mode(bad_mode):
    with pytest.raises(ValueError, match="reference_resize_mode"):
        MiniMaxH3SamplingParams(reference_resize_mode=bad_mode)


@pytest.mark.parametrize(
    ("sampling_params", "expected_mode"),
    [
        (SimpleNamespace(reference_resize_mode="match"), "match"),
        (SimpleNamespace(reference_resize_mode="diffusers"), "diffusers"),
        (SimpleNamespace(), "max"),
    ],
)
def test_prequeue_forwards_reference_resize_mode_and_target_canvas(
    sampling_params, expected_mode
):
    material = SimpleNamespace(
        condition_index=0,
        condition_type="image",
        material_chain="image.reference_preserve",
        start_time_seconds=0.0,
        uri="file:///reference.png",
    )
    plan = SimpleNamespace(
        materials=(material,),
        shape={
            "geometry": "resolved_v2",
            "width": 960,
            "height": 544,
            "fps": 24,
            "frame_count": 124,
        },
        task="ref2va",
    )
    batch = SimpleNamespace(extra={}, sampling_params=sampling_params)
    resolved_reference_shape = {
        "geometry": "reference_image_resolved",
        "width": 960,
        "height": 544,
    }

    with (
        patch.object(prequeue, "minimax_h3_plan_from_batch", return_value=plan),
        patch.object(
            prequeue,
            "minimax_h3_probe_material",
            return_value={"display_width": 1920, "display_height": 1080},
        ),
        patch.object(prequeue, "_replace_plan_shape", return_value=plan),
        patch.object(
            reference_encoding,
            "minimax_h3_resolve_reference_image_shape",
            return_value=resolved_reference_shape,
        ) as resolve_reference_shape,
    ):
        assert prequeue.minimax_h3_prepare_for_queue(batch) is plan

    resolve_reference_shape.assert_called_once_with(
        width=1920.0,
        height=1080.0,
        canvas_width=960,
        canvas_height=544,
        mode=expected_mode,
    )
    assert batch.extra[prequeue.MINIMAX_H3_RESOLVED_MATERIAL_SHAPES_EXTRA_KEY][0] == {
        **resolved_reference_shape,
        "condition_index": 0,
    }


@pytest.mark.parametrize("bad_quality", ["ultra", "draft", "", 1])
def test_video_adapter_rejects_invalid_quality(bad_quality):
    request = VideoGenerationsRequest(
        prompt="contract",
        task="t2va",
        conditions=[],
        target=TARGET,
        quality=bad_quality,
    )
    with pytest.raises(ValueError, match="quality must be one of"):
        MiniMaxH3SamplingParams.lower_video_request_kwargs(
            request, {"prompt": request.prompt, "seed": request.seed}
        )


class _HopperCapability:
    def to_int(self) -> int:
        return 90


def _quality_server_args():
    return SimpleNamespace(
        attention_backend=None,
        model_variant="fl2va",
        num_gpus=4,
        backend=Backend.AUTO,
        component_attention_backends={},
        component_quantizations={},
        enable_breakable_cuda_graph=False,
        enable_torch_compile=False,
        is_dit_layerwise_offload_selected=False,
        lora_path=None,
        minimax_h3_adaln_online=False,
        performance_mode="speed",
        quantization=None,
        transformer_weights_path=None,
        regional_compile=False,
        ring_degree=1,
        sp_degree=4,
        tp_size=1,
        ulysses_degree=4,
        use_fsdp_inference=False,
    )


def test_high_quality_deployment_rejects_transformer_weight_override():
    config = MiniMaxH3PipelineConfig()
    server_args = _quality_server_args()
    server_args.transformer_weights_path = "model.gguf"

    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=_HopperCapability(),
        ),
        pytest.raises(ValueError, match="transformer_weights_path"),
    ):
        config.validate_quality_deployment(server_args)


def test_high_quality_request_warns_when_bcg_suppresses_cache_dit():
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.server_args = SimpleNamespace(
        enable_breakable_cuda_graph=True, component_quantizations={}
    )
    stage._cache_dit_enabled = False
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            quality="high",
            _explicit_fields={"quality"},
            enable_cache_dit=None,
            cache_dit_params=None,
            enable_spectrum=False,
        )
    )

    with patch(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising."
        "logger.warning_once"
    ) as warning_once:
        stage._maybe_enable_cache_dit(50, batch)

    warning_once.assert_called_once_with(
        "Cache-DiT was requested but is disabled because breakable CUDA graphs "
        "are enabled."
    )


def test_admission_allows_steps_exceeding_online_adaln_gpu_plans():
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": "fl2va",
                "tasks": ["t2va", "fl2va"],
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )
    stage = MiniMaxH3PartitionAdmissionStage(metadata)
    server_args = _quality_server_args()
    server_args.minimax_h3_adaln_online = True
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(task="t2va", quality="exact"),
        num_inference_steps=50,
        is_warmup=False,
    )
    with patch.dict(os.environ, {"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS": "8"}):
        # Longer schedules chunk AdaLN plan preparation in <= max_plans windows.
        assert stage.forward(batch, server_args) is batch

        batch.num_inference_steps = 9
        assert stage.forward(batch, server_args) is batch

        batch.num_inference_steps = 8
        assert stage.forward(batch, server_args) is batch

        batch.num_inference_steps = 1
        assert stage.forward(batch, server_args) is batch

        batch.num_inference_steps = 0
        with pytest.raises(ValueError, match="num_inference_steps >= 1"):
            stage.forward(batch, server_args)

        server_args.minimax_h3_adaln_online = False
        batch.num_inference_steps = 50
        assert stage.forward(batch, server_args) is batch


@pytest.mark.parametrize(
    ("quality", "fp8"),
    [
        ("exact", False),
        ("lossless", False),
        ("exact", True),
        ("lossless", True),
        ("high", True),
    ],
)
def test_non_cache_quality_does_not_enable_h3_cache_dit(quality, fp8):
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage.server_args = SimpleNamespace(
        enable_breakable_cuda_graph=False,
        component_quantizations={"video_vae": "fp8"} if fp8 else {},
    )
    stage._cache_dit_enabled = False
    stage._minimax_h3_cache_mode = None
    stage._minimax_h3_quality = "exact"
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            quality=quality,
            _explicit_fields={"quality"},
            enable_cache_dit=None,
            cache_dit_params=None,
            enable_spectrum=False,
        )
    )

    # Even a server-wide generic Cache-DiT default must not turn an explicit
    # fusion-only quality tier into an approximate H3 request.
    with patch.object(DenoisingStage, "_cache_dit_requested", return_value=True):
        stage._maybe_enable_cache_dit(50, batch)

    assert stage._minimax_h3_quality == quality
    assert stage._minimax_h3_cache_mode is None
    assert not stage._cache_dit_enabled


def test_high_fp8_admission_keeps_the_denoise_schedule():
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": "fl2va",
                "tasks": ["t2va", "fl2va"],
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )
    stage = MiniMaxH3PartitionAdmissionStage(metadata)
    args = _quality_server_args()
    args.pipeline_config = MiniMaxH3PipelineConfig()
    args.component_quantizations = {"video_vae": "fp8"}
    args.component_quantization_ignored_layers = {}
    args.component_precisions = {}
    args.disable_autocast = False
    args.residency_mode = lambda component: "resident"
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            task="t2va", quality="high", enable_cache_dit=None
        ),
        num_inference_steps=5,
        is_warmup=False,
    )
    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch(
            "sglang.multimodal_gen.configs.pipeline_configs.minimax_h3.current_arch",
            return_value=SimpleNamespace(is_sm_at_least=lambda major: True),
        ),
    ):
        assert stage.forward(batch, args) is batch
        assert batch.num_inference_steps == 5
        batch.sampling_params.enable_cache_dit = True
        with pytest.raises(ValueError, match="cannot combine with Cache-DiT"):
            stage.forward(batch, args)


def test_high_quality_cache_schedule_is_the_audited_static_mask():
    """quality="high" runs exactly the step schedule the 4xH200 audit measured;
    reusing the stack before step 15 changes the layout of the sample."""
    stage = MiniMaxH3DenoisingStage.__new__(MiniMaxH3DenoisingStage)
    stage._minimax_h3_quality = "high"

    _, policy, mask, _ = stage._cache_dit_scm_masks(50)

    assert policy == "static"
    assert "".join(map(str, mask)) == (
        "11111111111111101010101010000000100000001000000011"
    )


def test_quality_admission_fails_closed_outside_validated_request():
    metadata = MiniMaxH3ReleaseMetadata.from_model_index(
        {
            "_minimax_h3": {
                "schema_version": 1,
                "partition": "fl2va",
                "tasks": ["t2va", "fl2va"],
                "task_aliases": {},
                "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            }
        }
    )
    canonical = minimax_h3_validate_canonical_request(
        task="t2va",
        prompt="quality",
        conditions=[],
        target=TARGET,
        seed=0,
    )
    plan = minimax_h3_resolve_plan(canonical)
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(task="t2va", quality="high"),
        num_inference_steps=50,
        is_warmup=False,
    )
    stage = MiniMaxH3PartitionAdmissionStage(metadata)
    config = MiniMaxH3PipelineConfig()
    server_args = _quality_server_args()
    server_args.pipeline_config = config

    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=_HopperCapability(),
        ),
        patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
            "minimax_h3.release_metadata.minimax_h3_plan_from_batch",
            return_value=plan,
        ),
    ):
        assert stage.forward(batch, server_args) is batch
        batch.num_inference_steps = 40
        with pytest.raises(ValueError, match="validated only"):
            stage.forward(batch, server_args)

    batch.sampling_params.quality = "lossless"
    batch.num_inference_steps = 50
    server_args.attention_backend = "sage_attn"
    assert stage.forward(batch, server_args) is batch

    batch.sampling_params.quality = "lossless"
    assert stage.forward(batch, server_args) is batch

    batch.sampling_params.quality = "ultra"
    server_args.attention_backend = None
    with pytest.raises(ValueError, match="quality must be one of"):
        stage.forward(batch, server_args)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lora_path", "larryvrh/MiniMax-H3-Turbo-Lora"),
        ("transformer_weights_path", "/weights/dit.safetensors"),
    ],
)
def test_quality_admission_rejects_substituted_dit_weights(field, value):
    config = MiniMaxH3PipelineConfig()
    server_args = _quality_server_args()

    with (
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(current_platform, "get_device_name", return_value="NVIDIA H200"),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=_HopperCapability(),
        ),
    ):
        config.validate_quality_deployment(server_args)
        setattr(server_args, field, value)
        with pytest.raises(ValueError, match=field):
            config.validate_quality_deployment(server_args)


def test_validate_server_args_requires_packed_varlen_backend():
    config = MiniMaxH3PipelineConfig()
    server_args = SimpleNamespace(
        component_attention_backends={},
        component_quantizations={},
        attention_backend="sage_attn",
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        sp_split_auto=False,
        performance_mode="speed",
        resolve_component_attention_backend=lambda *_names: (None, None),
    )
    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
    ) as get_attn_backend:
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)
    get_attn_backend.assert_called_once_with(
        128,
        torch.bfloat16,
        selected_attention_backend=AttentionBackendEnum.SAGE_ATTN,
        attention_requirements=AttentionRequirements(packed_varlen=True),
    )
    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend",
        side_effect=ValueError("does not implement packed varlen attention"),
    ):
        with pytest.raises(ValueError, match="does not implement packed varlen"):
            MiniMaxH3PipelineConfig.validate_server_args(config, server_args)

    server_args.component_attention_backends = {"transformer": "cube_sparse_attn"}
    server_args.resolve_component_attention_backend = lambda *_names: (
        AttentionBackendEnum.CUBE_SPARSE_ATTN,
        "transformer",
    )
    server_args.ring_degree = 2
    with pytest.raises(ValueError, match="ring parallelism requires"):
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)


@pytest.mark.parametrize("backend", ["fa", "aiter"])
def test_validate_server_args_accepts_ring_on_lse_backends(backend):
    config = MiniMaxH3PipelineConfig()
    server_args = SimpleNamespace(
        component_attention_backends={},
        component_quantizations={},
        attention_backend=backend,
        sp_degree=2,
        ulysses_degree=1,
        ring_degree=2,
        kv_gather_degree=1,
        sp_split_auto=False,
        performance_mode="speed",
        resolve_component_attention_backend=lambda *_names: (None, None),
    )
    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
    ):
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)


def test_validate_server_args_accepts_transformer_backend_override():
    config = MiniMaxH3PipelineConfig()
    server_args = SimpleNamespace(
        component_attention_backends={"transformer": "subblock_sparse_attn"},
        component_quantizations={},
        attention_backend="fa",
        attention_backend_config={},
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        sp_split_auto=False,
        performance_mode="speed",
        resolve_component_attention_backend=lambda *_names: (
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
            "transformer",
        ),
    )

    with patch(
        "sglang.multimodal_gen.runtime.layers.attention.selector.get_attn_backend"
    ) as get_attn_backend:
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)
    get_attn_backend.assert_called_once_with(
        128,
        torch.bfloat16,
        selected_attention_backend=AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
        attention_requirements=AttentionRequirements(packed_varlen=True),
    )


def test_resolve_transformer_attention_backend_uses_selector_precedence():
    config = MiniMaxH3PipelineConfig()
    subblock = AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
    fa = AttentionBackendEnum.FA
    sdpa = AttentionBackendEnum.TORCH_SDPA
    cases = (
        ("fa", subblock, None, subblock),
        ("subblock_sparse_attn", fa, None, fa),
        (subblock, None, None, subblock),
        ("fa", subblock, sdpa, sdpa),
    )
    for global_backend, component_backend, forced_backend, expected in cases:
        server_args = SimpleNamespace(
            attention_backend=global_backend,
            resolve_component_attention_backend=lambda *_names: (
                component_backend,
                "transformer" if component_backend is not None else None,
            ),
        )
        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.selector."
            "get_global_forced_attn_backend",
            return_value=forced_backend,
        ):
            resolved = config.resolve_transformer_attention_backend(server_args)
            assert resolved is expected
            assert config.uses_subblock_attention(server_args) is (
                expected is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
            )


def test_mps_admission_requires_layerwise_residency_for_every_h3_component():
    config = MiniMaxH3PipelineConfig()
    modes = {
        "transformer": LAYERWISE_OFFLOAD,
        "text_encoder": LAYERWISE_OFFLOAD,
        "video_vae": LAYERWISE_OFFLOAD,
        "audio_vae": LAYERWISE_OFFLOAD,
    }
    server_args = SimpleNamespace(
        component_attention_backends={},
        component_quantizations={},
        attention_backend=None,
        enable_torch_compile=False,
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        sp_split_auto=False,
        performance_mode="speed",
        residency_mode=modes.get,
        resolve_component_attention_backend=lambda *_names: (None, None),
    )

    with patch.object(current_platform, "is_mps", return_value=True):
        MiniMaxH3PipelineConfig.validate_server_args(config, server_args)

        modes["audio_vae"] = RESIDENT
        with pytest.raises(ValueError, match="audio_vae"):
            MiniMaxH3PipelineConfig.validate_server_args(config, server_args)
