# SPDX-License-Identifier: Apache-2.0
"""Vidu S3 configuration, admission, weight loading and realtime tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.registry import (
    get_model_info,
    is_registered_diffusion_model_path,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    RealtimeEvent,
    RealtimeVideoGenerationsRequest,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.vidu_s3_realtime_adapter import (
    ViduS3RealtimeAdapter,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.generate_session import (
    GenerateSession,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    get_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import ViduS3Checkpoint
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
    VIDU_REALTIME_CHUNK_BYTES,
    VIDU_REALTIME_PCM_CONDITION,
    parse_avatar_reference_timeline,
)
from sglang.multimodal_gen.test.unit.test_multiple_task_types import (
    http_client as http_client,
)


@pytest.mark.parametrize(
    ("capability", "global_backend", "component_backend", "expected_fa"),
    [
        ((10, 3), None, None, (True, True)),
        ((10, 3), "torch_sdpa", None, (False, False)),
        ((10, 3), None, "transformer_2", (True, False)),
        ((10, 0), None, None, (False, False)),
    ],
)
def test_automatic_attention_restores_exact(
    monkeypatch, capability, global_backend, component_backend, expected_fa
):
    from sglang.multimodal_gen.runtime.pipelines_core.stages import base
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
        vidu_s3,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum as Backend

    args = SimpleNamespace(
        attention_backend=global_backend,
        resolve_component_attention_backend=lambda name: (
            Backend.TORCH_SDPA if name == component_backend else None,
            name,
        ),
        resolve_component_backend_by_role=lambda name: {},
    )
    monkeypatch.setattr(base, "get_global_server_args", lambda: args)
    monkeypatch.setattr(
        vidu_s3,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            get_device_capability=lambda: capability,
        ),
    )
    monkeypatch.setattr(vidu_s3, "LocalAttention", torch.nn.Identity)
    for stage_cls, expected in zip(
        (vidu_s3.ViduS3BackboneStage, vidu_s3.ViduS3RefineDecodeStage), expected_fa
    ):
        layer = torch.nn.Identity()
        layer.backend = layer._default_attn_backend = Backend.TORCH_SDPA
        layer._required_attention_backend = None
        layer._attn_impl_by_backend = {
            Backend.FA: object(),
            Backend.TORCH_SDPA: object(),
        }
        model = torch.nn.Sequential(layer)
        stage = (
            stage_cls(model, avatar=False)
            if stage_cls is vidu_s3.ViduS3BackboneStage
            else stage_cls(model, vae=None, avatar=False)
        )
        for quality in ("lossless", "exact", "high", "exact"):
            stage._set_quality(quality)
            assert layer.backend is (
                Backend.FA if expected and quality != "exact" else Backend.TORCH_SDPA
            )


def test_native_root_without_diffusers_metadata(tmp_path):
    (tmp_path / "refiner").mkdir()
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    info = get_model_info(str(tmp_path))
    assert info.pipeline_cls.pipeline_name == "ViduS3Pipeline"
    assert info.sampling_param_cls is ViduS3SamplingParams
    assert info.pipeline_config_cls is ViduS3PipelineConfig


@pytest.mark.parametrize(
    ("num_gpus", "available_gb", "overrides", "text_encoder", "dit_cpu_offload"),
    [
        (2, 94, {}, "resident", False),
        (2, 38, {}, "resident", True),
        (2, 37, {}, "component-offload", True),
        (2, 31, {}, "component-offload", True),
        (2, 94, {"dit_cpu_offload": False}, "resident", False),
        (2, 94, {"text_encoder_cpu_offload": True}, "component-offload", False),
        (4, 35, {}, "resident", True),
        (4, 33, {}, "component-offload", True),
    ],
)
def test_auto_text_encoder_residency_follows_free_memory(
    tmp_path, num_gpus, available_gb, overrides, text_encoder, dit_cpu_offload
):
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    with mock_cuda_platform(memory_gb=96, available_memory_gb=available_gb):
        args = ServerArgs.from_dict(
            dict(
                model_path=str(tmp_path),
                model_variant="editing-mini",
                num_gpus=num_gpus,
                **overrides,
            )
        )
        assert args.residency_mode("text_encoder") == text_encoder
        assert args.dit_cpu_offload is dit_cpu_offload


@pytest.mark.parametrize(
    ("num_gpus", "available_gb", "overrides", "text_encoder"),
    [
        (1, 20, {}, "resident"),
        (2, 94, {}, "resident"),
        (2, 38, {}, "resident"),
        (2, 37, {}, "component-offload"),
        (2, 31, {}, "component-offload"),
        (2, 94, {"text_encoder_cpu_offload": True}, "component-offload"),
        (2, 31, {"text_encoder_cpu_offload": False}, "resident"),
        (
            2,
            31,
            {"layerwise_offload_components": ["text_encoder"]},
            "layerwise-offload",
        ),
        (4, 35, {}, "resident"),
        (4, 33, {}, "component-offload"),
    ],
)
def test_memory_text_encoder_residency_follows_free_memory(
    tmp_path, num_gpus, available_gb, overrides, text_encoder
):
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    with mock_cuda_platform(memory_gb=96, available_memory_gb=available_gb):
        args = ServerArgs.from_dict(
            dict(
                model_path=str(tmp_path),
                model_variant="editing-mini",
                num_gpus=num_gpus,
                performance_mode="memory",
                **overrides,
            )
        )
        assert args.residency_mode("text_encoder") == text_encoder
        assert args.dit_cpu_offload is True


@pytest.mark.parametrize(
    ("num_gpus", "sized", "queried"),
    [(2, False, False), (1, True, False), (2, True, True)],
)
def test_memory_mode_reads_free_memory_only_for_a_sized_encoder(
    tmp_path, num_gpus, sized, queried
):
    """Memory mode asks for free memory only to place a sized encoder, and then
    without a CUDA context, so models that size nothing launch as before."""
    from unittest.mock import patch

    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    resident_component_gb = (
        ViduS3PipelineConfig.resident_component_gb
        if sized
        else PipelineConfig.resident_component_gb
    )
    with mock_cuda_platform(memory_gb=96, available_memory_gb=31):
        with (
            patch.object(
                ViduS3PipelineConfig, "resident_component_gb", resident_component_gb
            ),
            patch.object(
                current_platform,
                "get_available_gpu_memory",
                side_effect=AssertionError("memory mode created a CUDA context"),
            ),
            patch.object(
                current_platform,
                "get_available_gpu_memory_without_context",
                return_value=31,
            ) as without_context,
        ):
            args = ServerArgs.from_dict(
                dict(
                    model_path=str(tmp_path),
                    model_variant="editing-mini",
                    num_gpus=num_gpus,
                    performance_mode="memory",
                )
            )
        assert without_context.called is queried
        assert args.text_encoder_cpu_offload is queried


@pytest.mark.parametrize("performance_mode", ["auto", "memory"])
def test_text_encoder_placement_reads_the_workers_gpus(tmp_path, performance_mode):
    """A monolithic server puts its workers on GPUs 0..num_gpus-1 whatever
    base_gpu_id says, so a busy GPU outside them must not offload the encoder."""
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    with mock_cuda_platform(memory_gb=96, available_memory_gb={0: 94, 1: 94, 2: 20}):
        args = ServerArgs.from_dict(
            dict(
                model_path=str(tmp_path),
                model_variant="editing-mini",
                num_gpus=2,
                base_gpu_id=1,
                performance_mode=performance_mode,
            )
        )
        assert args.residency_mode("text_encoder") == "resident"


@pytest.mark.parametrize("num_gpus", [1, 2])
def test_auto_placement_reads_free_memory_without_a_cuda_context(tmp_path, num_gpus):
    """Asking torch for free memory creates a CUDA context that stays on every
    GPU for the server's lifetime, so the launcher reads it through NVML.

    Only auto is swept. Memory mode selects layerwise offload for this model
    before anything is sized against a card, so it reads no free memory here and
    would pass whatever the launcher asked for.
    """
    from unittest.mock import patch

    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    read_devices = []

    def read_without_context(device_id=0, **_kwargs):
        read_devices.append(device_id)
        return 94

    with mock_cuda_platform(memory_gb=96, available_memory_gb=94):
        with (
            patch.object(
                current_platform,
                "get_available_gpu_memory",
                side_effect=AssertionError("the launcher created a CUDA context"),
            ),
            patch.object(
                current_platform,
                "get_available_gpu_memory_without_context",
                side_effect=read_without_context,
            ),
        ):
            ServerArgs.from_dict(
                dict(
                    model_path=str(tmp_path),
                    model_variant="editing-mini",
                    num_gpus=num_gpus,
                    performance_mode="auto",
                )
            )

    # without this the test also passes on a launcher that reads nothing at all
    assert sorted(set(read_devices)) == list(range(num_gpus))


@pytest.mark.parametrize("variant", ["editing-mini", "avatar-mini"])
@pytest.mark.parametrize("num_gpus", [1, 2, 3, 4])
def test_mini_gpu_counts(variant, num_gpus):
    args = SimpleNamespace(
        model_variant=variant,
        warmup_mode="off",
        warmup_resolutions=None,
        nnodes=1,
        dp_size=1,
        pp_size=1,
        enable_cfg_parallel=False,
        ring_degree=1,
        encoder_parallel=None,
        num_gpus=num_gpus,
        tp_size=None,
    )
    if num_gpus == 3:
        with pytest.raises(ValueError, match="one, two, or four"):
            ViduS3PipelineConfig().validate_server_args(args)
    else:
        ViduS3PipelineConfig().validate_server_args(args)


def test_vidu_repo_requires_the_publisher_id():
    assert is_registered_diffusion_model_path("GensPI/Vidu-S3")
    assert not is_registered_diffusion_model_path("other/Vidu-S3")
    assert not is_registered_diffusion_model_path("other/my-vidu-s3-adapter")


@pytest.mark.parametrize("refs", [["one", "two", "three"], [""]])
def test_editing_rejects_invalid_references(refs):
    params = ViduS3SamplingParams(video_path="source.mp4", reference_images=refs)
    with pytest.raises(ValueError, match="up to two"):
        params._validate_with_pipeline_config(ViduS3PipelineConfig())


def test_avatar_half_second_grid():
    config = ViduS3PipelineConfig(task_type=ModelTaskType.S2V)
    params = ViduS3SamplingParams(
        image_path="portrait.png", audio_path="speech.wav", num_frames=48
    )
    with pytest.raises(ValueError, match="frames"):
        params._validate_with_pipeline_config(config)
    params.num_frames = 49
    params._validate_with_pipeline_config(config)


@pytest.mark.parametrize(
    ("inputs", "error"),
    [
        ({"width": 640, "height": 900}, "multiples of 32"),
        ({"video_path": ["first.mp4", "second.mp4"]}, "one source video"),
        ({"save_output": True, "output_file_name": "output.png"}, "MP4"),
    ],
)
def test_rejects_invalid_editing_inputs_before_scheduling(inputs, error):
    kwargs = {"video_path": "source.mp4", "reference_images": ["reference.png"]}
    params = ViduS3SamplingParams(**(kwargs | inputs))
    with pytest.raises(ValueError, match=error):
        params._validate_with_pipeline_config(ViduS3PipelineConfig())


@pytest.mark.parametrize(
    ("end", "start", "accepted"),
    [
        (0.125, 0.375, True),  # Both edges fall between sampled times.
        (0.25, 0.5, True),  # The next prompt owns the sample at its start.
        (0.5, 0.75, False),  # The previous prompt excludes its end.
        (0.25, 1.25, False),  # The gap spans two samples.
        (1.75, 2.5, True),  # The last sampled time of a 2 s clip is 1.5 s.
        (1.5, 2.5, False),
    ],
)
def test_avatar_prompt_gap_at_sample_time(end, start, accepted):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
        parse_prompt_timeline,
    )

    prompt = [[0, end, "A"], [start, 3, "B"]]
    if accepted:
        segments = parse_prompt_timeline(prompt, duration=2)
        assert segments[0].end == end
        assert [s.start for s in segments] == ([0, start] if start < 2 else [0])
    else:
        with pytest.raises(ValueError, match="without gaps"):
            parse_prompt_timeline(prompt, duration=2)


@pytest.mark.parametrize(
    "seconds,explicit,frames",
    [(2.7, False, 61), (1.0, False, 25), (2.7, True, 25), (0.9, False, None)],
)
def test_avatar_length_defaults_to_driving_audio(tmp_path, seconds, explicit, frames):
    """Without an explicit length, Avatar renders the audio in half-second steps."""
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(portrait)
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(round(8000 * seconds)), 8000)
    sampling = ViduS3SamplingParams(
        task_type=ModelTaskType.S2V,
        image_path=str(portrait),
        audio_path=str(audio),
        num_frames=25,
    )
    request = SimpleNamespace(
        extra={"explicit_fields": ["num_frames"]} if explicit else {}, prompt="talk"
    )
    if frames is None:
        with pytest.raises(ValueError, match="shorter than one second"):
            sampling.prepare_video_request_for_queue(request)
        return
    sampling.prepare_video_request_for_queue(request)
    assert sampling.num_frames == frames


def test_editing_reference_matches_reference_preprocessing(tmp_path):
    """Transparent pixels become white and the canvas floors the 512x512 area."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.vidu_s3_media import (
        _editing_size,
        _reference_image,
    )

    path = tmp_path / "subject.png"
    Image.new("RGBA", (300, 200), (255, 0, 0, 0)).save(path)
    pixels = _reference_image(path)
    width, height = _editing_size(300, 200)
    assert (width, height) == (624, 416)
    assert pixels.shape == (1, 3, 1, height, width)
    assert torch.equal(pixels, torch.ones_like(pixels))


def test_editing_rgb_reuses_only_matching_pixels(monkeypatch):
    from contextlib import nullcontext
    from dataclasses import replace

    from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
        vidu_s3,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
        vidu_s3_media as media,
    )

    class Encoder(torch.nn.Module):
        def encode(self, pixels, *, image):
            assert not image
            return pixels.clone()

    monkeypatch.setattr(
        vidu_s3, "get_replica_group", lambda: SimpleNamespace(world_size=1)
    )
    stage = SimpleNamespace(
        vae=Encoder().eval(),
        use_declared_component=lambda **kwargs: nullcontext(),
    )
    raw = bytes(range(18))
    rgb = media._EditingRGB(raw, (3, 2), (6, 4), 1, torch.device("cpu"))
    changed = replace(rgb, data=raw[:-1] + b"\xff")
    reshaped = replace(rgb, source_size=(2, 3))
    larger = replace(rgb, size=(8, 4))
    cache = ConditioningCache(1 << 20)
    calls = []
    resize = media._EditingRGB.resize

    def counted(self):
        calls.append(self)
        return resize(self)

    monkeypatch.setattr(media._EditingRGB, "resize", counted)
    with torch.inference_mode(), cache.scope():
        for source in (rgb, changed, reshaped, larger, replace(rgb)):
            expected = resize(source)
            value = vidu_s3.ViduS3VisualEncodingStage._encode(
                stage, source, image=False
            )
            assert torch.equal(value, expected)
            value.zero_()

    assert calls == [rgb, changed, reshaped, larger]
    assert cache.stats()["hits"] == 1


def test_editing_rgb_validates_the_complete_decode(monkeypatch):
    from dataclasses import replace
    from subprocess import CalledProcessError

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
        vidu_s3_media as media,
    )

    data = bytes(range(24))

    def read(blocks, device=torch.device("cuda")):
        monkeypatch.setattr(media, "_read_video", lambda *a, **kw: iter(blocks))
        return media._video("clip", (4, 4), 2, (2, 2), device, defer_resize=True)[0]

    rgb = read([data])
    eager = read([data], device=None)
    assert rgb.shape == eager.shape == (1, 3, 9, 4, 4)
    assert torch.equal(replace(rgb, device=torch.device("cpu")).resize(), eager)
    assert torch.equal(eager[:, :, 1:2], eager[:, :, -1:])

    def failed():
        yield data
        raise CalledProcessError(1, "ffmpeg")

    with pytest.raises(CalledProcessError):
        read(failed())
    with pytest.raises(ValueError, match="Incomplete RGB frame"):
        read([data[:-1]])
    with pytest.raises(ValueError, match="expected 2"):
        read([data[:12]])


def test_avatar_reference_timeline(tmp_path):
    (tmp_path / "timeline.json").write_text(
        json.dumps(
            [
                {"start": 0, "images": ["a.png"]},
                {"start": 1.5, "images": ["a.png", "b.png"]},
                {"start": 9, "images": []},
            ]
        )
    )
    changes = parse_avatar_reference_timeline(str(tmp_path / "timeline.json"), 2.0)
    assert changes == [
        (0.0, (str(tmp_path / "a.png"),)),
        (1.5, (str(tmp_path / "a.png"), str(tmp_path / "b.png"))),
    ]
    for entries in (
        [{"start": 1, "images": []}, {"start": 1, "images": []}],
        [{"start": 0, "images": ["a", "b", "c", "d"]}],
        [{"start": -1, "images": []}],
    ):
        with pytest.raises(ValueError):
            parse_avatar_reference_timeline(entries, 2.0)


@pytest.mark.parametrize("flag", ["enable_frame_interpolation", "enable_upscaling"])
@pytest.mark.parametrize("task", [ModelTaskType.V2V, ModelTaskType.S2V])
def test_reject_postprocessing_before_inference(task, flag):
    """A request that would change the final canvas or frame rate must fail early."""
    params = ViduS3SamplingParams(
        task_type=task,
        image_path="portrait.png" if task == ModelTaskType.S2V else None,
        audio_path="audio.wav" if task == ModelTaskType.S2V else None,
        reference_images=["ref.png"] if task == ModelTaskType.V2V else [],
        video_path="source.mp4" if task == ModelTaskType.V2V else None,
        **{flag: True},
    )
    with pytest.raises(ValueError, match="--" + flag.replace("_", "-")):
        params._validate_with_pipeline_config(ViduS3PipelineConfig(task_type=task))


def write_export(path, task, kind, precision):
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"task": task, "gemm_backend": precision})
    )
    shard = "model-00001-of-00001.safetensors"
    backend_key = "gemm_backend" if kind == "mini" else "precision"
    manifest = {"task": task, "kind": kind, backend_key: precision, "shards": [shard]}
    (path / "export_manifest.json").write_text(json.dumps(manifest))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard}})
    )
    (path / shard).touch()


@pytest.fixture
def editing_pro(tmp_path):
    descriptor = {"task": "editing", "variant": "pro", "subfolder": "partition-1"}
    (tmp_path / "model_index.json").write_text(
        json.dumps(
            {"_class_name": "ViduS3Pipeline", "models": {"editing-pro": descriptor}}
        )
    )
    write_export(tmp_path / "partition-1/backbone/quantized", "editing", "pro", "w4a8")
    return tmp_path


def test_loads_only_selected_partition_with_its_refiner(editing_pro):
    refiner = editing_pro / "refiner/editing/quantized"
    write_export(refiner, "editing", "refiner", "int8")
    snapshot = ViduS3Checkpoint.from_snapshot(editing_pro, "editing-pro")
    assert snapshot.backbone == editing_pro / "partition-1/backbone/quantized"
    assert snapshot.refiner == refiner


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_virtual_tensor_parallel_slices(tmp_path, tp_size, tp_rank):
    """Fewer ranks read consecutive export slices: columns concatenate, quantized
    rows keep their slice axis, BF16 rows concatenate along the input."""
    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import load_weights
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
        GroupedW4A8Linear,
        W4A8Linear,
    )

    export, slices = 4, 4 // tp_size
    gen = torch.Generator().manual_seed(0)

    def u8(*shape):
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)

    def f32(*shape):
        return torch.rand(shape, generator=gen)

    stored = {
        "col.weight": u8(export, 8, 64),
        "col.group_scale": u8(export, 8, 8),
        "col.channel_scale": f32(export, 8),
        "col.inv_smooth": f32(128),
        "row.weight": u8(export, 16, 64),
        "row.group_scale": u8(export, 16, 8),
        "row.channel_scale": f32(export, 16),
        "row.inv_smooth": f32(export, 128),
        "experts.weight": u8(export, 3, 8, 64),
        "experts.group_scale": u8(export, 3, 8, 8),
        "experts.channel_scale": f32(export, 3, 8),
        "experts.inv_smooth": f32(3, 128),
        "gate.weight": torch.randn(export, 5, 32, generator=gen).bfloat16(),
    }
    path = tmp_path / "model.safetensors"
    save_file(stored, str(path))

    model = torch.nn.Module()
    model.col = W4A8Linear(128, slices * 8)
    model.row = W4A8Linear(128, 16, slices=slices)
    model.experts = GroupedW4A8Linear(3, 128, slices * 8)
    model.gate = torch.nn.Linear(slices * 32, 5, bias=False, dtype=torch.bfloat16)
    model.col.tp_partition = model.experts.tp_partition = "column"
    model.row.tp_partition = model.gate.tp_partition = "row"
    load_weights(model, path, tp_rank=tp_rank, tp_size=tp_size, slices=slices)

    band = slice(tp_rank * slices, (tp_rank + 1) * slices)

    def rows(name):
        value = stored[name][band]
        return value.squeeze(0) if slices == 1 else value

    def joined(name, dim):
        return torch.cat(stored[name][band].unbind(0), dim=dim)

    expected = {
        "col.weight": stored["col.weight"][band].flatten(0, 1),
        "col.inv_smooth": stored["col.inv_smooth"],
        "row.weight": rows("row.weight"),
        "row.inv_smooth": rows("row.inv_smooth"),
        "experts.weight": joined("experts.weight", 1),
        "experts.channel_scale": joined("experts.channel_scale", 1),
        "gate.weight": joined("gate.weight", -1),
    }
    state = model.state_dict()
    for name, value in expected.items():
        assert torch.equal(state[name], value), name


CHUNK = VIDU_REALTIME_CHUNK_BYTES


def _session():
    session = GenerateSession()
    session.set_adapter(ViduS3RealtimeAdapter())
    session.set_request(RealtimeVideoGenerationsRequest(type="init", prompt="talk"))
    session.adapter_state.caption = "talk"
    return session


def _event(session, kind, payload=None):
    return session.adapter.ingest_event(
        session, RealtimeEvent(type="event", kind=kind, payload=payload)
    )


def test_adapter_events_become_half_second_chunks():
    server_args = type("Args", (), {"pipeline_config": ViduS3PipelineConfig()})()
    assert get_realtime_model_adapter(server_args).max_inflight_chunks == 2

    session = _session()
    state = session.adapter_state
    _event(session, "audio", {"pcm": b"\x01\x00" * ((CHUNK + 1000) // 2)})
    assert len(state.chunks) == 1 and len(state.buffer) == 1000
    for bad, match in ((b"\x00" * 3, "whole int16"), (1, "audio payload")):
        with pytest.raises(ValueError, match=match):
            _event(session, "audio", {"pcm": bad})

    _event(session, "prompt", {"caption": "wave"})
    _event(session, "end")
    # End pads the partial chunk to 0.5 s.
    assert [len(pcm) for pcm, _ in state.chunks] == [CHUNK, CHUNK]
    inputs = session.adapter.sample_chunk_inputs(
        session, None, session.new_pipelined_chunk(), 13
    )
    assert inputs.prompt == "wave"
    assert len(inputs.condition_inputs[VIDU_REALTIME_PCM_CONDITION]) == CHUNK
    with pytest.raises(ValueError, match="after end"):
        _event(session, "audio", {"pcm": b"\x00\x00"})


def _tiny_vidu_codec():
    from collections import OrderedDict

    from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_encode
    from sglang.multimodal_gen.runtime.models.vaes.vidu_s3 import (
        TileEncodeGraphs,
        ViduS3VideoCodec,
    )

    class _Posterior:
        def __init__(self, value):
            self._value = value

        def mode(self):
            return self._value

    class _TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 4, kernel_size=1, bias=False)
            self.register_buffer("bias_buf", torch.zeros(1, 4, 1, 1, 1))
            with torch.no_grad():
                self.conv.weight.fill_(1.0)

        @cached_vae_encode
        def encode(self, x):
            return _Posterior(self.conv(x) + self.bias_buf)

    codec = ViduS3VideoCodec.__new__(ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.encoder = _TinyEncoder().to(device="cuda", dtype=torch.bfloat16).eval()
    codec.register_buffer(
        "encoder_mean",
        torch.zeros(1, 4, 1, 1, 1, device="cuda", dtype=torch.bfloat16),
    )
    codec.register_buffer(
        "encoder_inv_std",
        torch.ones(1, 4, 1, 1, 1, device="cuda", dtype=torch.bfloat16),
    )
    codec.tile_graphs = TileEncodeGraphs()
    codec._encode_graphs = OrderedDict()
    codec._encode_shapes = set()
    codec._encode_graphs_failed = False
    codec._encode_graph_weights = None
    codec.layerwise_offload_managers = []
    return codec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_vidu_s3_encode_tile_graph_invalidates_on_offload_and_replacement(monkeypatch):
    from sglang.multimodal_gen.runtime.models.vaes import vidu_s3 as vidu_vae

    monkeypatch.setattr(vidu_vae, "_ENCODE_GRAPH_MIN_FREE", 0)
    codec = _tiny_vidu_codec()
    pixels = torch.ones(1, 3, 2, 8, 8, device="cuda", dtype=torch.bfloat16)

    # First call warms up; second call captures a CUDA graph.
    assert torch.equal(codec._encode_tile(pixels), codec._encode_tile_uncached(pixels))
    assert not codec._encode_graphs
    assert torch.equal(codec._encode_tile(pixels), codec._encode_tile_uncached(pixels))
    assert len(codec._encode_graphs) == 1

    # CPU offload -> allocator reclaim -> reload relocates weight addresses.
    codec.to("cpu")
    torch.cuda.empty_cache()
    clobber = [
        torch.full((4, 3, 1, 1, 1), 999.0, device="cuda", dtype=torch.bfloat16)
        for _ in range(32)
    ]
    codec.to("cuda")

    got = codec._encode_tile(pixels)
    assert not codec._encode_graphs
    assert torch.equal(got, codec._encode_tile_uncached(pixels))

    # Second call after reload recaptures and replays cleanly on fresh inputs.
    assert torch.equal(codec._encode_tile(pixels), codec._encode_tile_uncached(pixels))
    assert len(codec._encode_graphs) == 1
    fresh = torch.randn_like(pixels)
    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))

    # Replacing encoder weights, encoder buffers, or normalization buffers drops graphs.
    codec.encoder.conv.weight = torch.nn.Parameter(
        torch.full_like(codec.encoder.conv.weight, 2.5), requires_grad=False
    )
    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert not codec._encode_graphs

    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert len(codec._encode_graphs) == 1
    codec.encoder.register_buffer(
        "bias_buf", torch.full_like(codec.encoder.bias_buf, 1.25)
    )
    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert not codec._encode_graphs

    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert len(codec._encode_graphs) == 1
    codec.register_buffer("encoder_mean", torch.full_like(codec.encoder_mean, 0.5))
    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert not codec._encode_graphs

    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert len(codec._encode_graphs) == 1
    codec.register_buffer(
        "encoder_inv_std", torch.full_like(codec.encoder_inv_std, 2.0)
    )
    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert not codec._encode_graphs

    # Recapture and verify explicit CUDA graph release clears cached graphs.
    assert torch.equal(codec._encode_tile(fresh), codec._encode_tile_uncached(fresh))
    assert len(codec._encode_graphs) == 1
    codec.release_cuda_graphs()
    assert not codec._encode_graphs
    assert not codec._encode_shapes
    del clobber


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_vidu_s3_encode_tile_graph_guards_offload_compile_and_capture(monkeypatch):
    from sglang.multimodal_gen.runtime.models.vaes import vidu_s3 as vidu_vae

    monkeypatch.setattr(vidu_vae, "_ENCODE_GRAPH_MIN_FREE", 0)
    pixels = torch.randn(1, 3, 2, 8, 8, device="cuda", dtype=torch.bfloat16)

    # Layerwise offload bypasses capture and drops any previously captured graphs.
    codec = _tiny_vidu_codec()
    codec.layerwise_offload_managers = [object()]
    for _ in range(3):
        assert torch.equal(
            codec._encode_tile(pixels), codec._encode_tile_uncached(pixels)
        )
    assert not codec._encode_graphs

    codec.layerwise_offload_managers = []
    _ = codec._encode_tile(pixels)
    _ = codec._encode_tile(pixels)
    assert len(codec._encode_graphs) == 1
    codec.layerwise_offload_managers = [object()]
    assert torch.equal(codec._encode_tile(pixels), codec._encode_tile_uncached(pixels))
    assert not codec._encode_graphs

    # torch.compile bypasses CUDA graph capture without failing or capturing.
    codec_compile = _tiny_vidu_codec()
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(torch.compiler, "is_compiling", lambda: True)
        for _ in range(3):
            assert torch.equal(
                codec_compile._encode_tile(pixels),
                codec_compile._encode_tile_uncached(pixels),
            )
    assert not codec_compile._encode_graphs

    # Active outer CUDA graph capture bypasses nested graph capture.
    codec_capture = _tiny_vidu_codec()
    static_in = pixels.clone()
    warmup = torch.cuda.Stream(pixels.device)
    warmup.wait_stream(torch.cuda.current_stream(pixels.device))
    with torch.cuda.stream(warmup):
        _ = codec_capture._encode_tile(static_in)
    torch.cuda.current_stream(pixels.device).wait_stream(warmup)
    outer = torch.cuda.CUDAGraph()
    with torch.cuda.graph(outer):
        outer_out = codec_capture._encode_tile(static_in)
    assert not codec_capture._encode_graphs
    assert not codec_capture._encode_graphs_failed
    other = torch.randn_like(pixels)
    static_in.copy_(other)
    outer.replay()
    assert torch.equal(outer_out, codec_capture._encode_tile_uncached(other))

    # Non-CUDA weights skip graph capture without poisoning _encode_graphs_failed.
    codec_cpu = _tiny_vidu_codec().to("cpu")
    assert not codec_cpu._encode_graphs_usable(pixels.device)
    assert not codec_cpu._encode_graphs_failed
