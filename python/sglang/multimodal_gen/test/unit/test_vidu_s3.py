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
from sglang.multimodal_gen.runtime.loader.checkpoints.vidu_s3 import ViduS3Checkpoint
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

    from sglang.multimodal_gen.runtime.loader.checkpoints.vidu_s3 import load_weights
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


@pytest.mark.parametrize(
    (
        "available_gb",
        "reserved_gb",
        "overrides",
        "device",
        "expected",
    ),
    [
        # 96 GiB RTX PRO 6000 / 80 GiB H100 after loading 15.4 GiB transformer
        (78.8, 15.6, {}, "cuda:0", True),
        (63.0, 15.6, {}, "cuda:0", True),
        # 48 GiB card with both DiTs resident (44 + 17.21 = 61.21 > 46.6) stays on CPU
        (31.0, 15.6, {}, "cuda:0", False),
        # 48 GiB card with --dit-cpu-offload true (28 + 17.21 = 45.21 <= 46.6) fits on GPU
        (46.6, 0.0, {"dit_cpu_offload": True}, "cuda:0", True),
        # 32 GiB card stays on CPU even with --dit-cpu-offload true
        (31.0, 0.0, {"dit_cpu_offload": True}, "cuda:0", False),
        # Explicit opt-outs and memory mode keep CPU / residency-manager placement
        (78.8, 15.6, {"performance_mode": "memory"}, "cuda:0", False),
        (78.8, 15.6, {"encoder_parallel": "none"}, "cuda:0", False),
        (78.8, 15.6, {"text_encoder_cpu_offload": True}, "cuda:0", False),
        (
            78.8,
            15.6,
            {"component_residency": ["text_encoder=resident"]},
            "cuda:0",
            False,
        ),
        # Multi-GPU uses folded encoder sharding instead
        (78.8, 15.6, {"num_gpus": 2}, "cuda:0", False),
        # Editing with BCG reserves ~38 GiB for rolling-window graphs: stays on CPU on 96 GiB, fits on 141+ GiB
        (78.8, 15.6, {"enable_breakable_cuda_graph": True}, "cuda:0", False),
        (120.0, 15.6, {"enable_breakable_cuda_graph": True}, "cuda:0", True),
        # Avatar with BCG keeps T5Gemma on GPU on 80-96 GiB cards
        (
            78.8,
            15.6,
            {"model_variant": "avatar-mini", "enable_breakable_cuda_graph": True},
            "cuda:0",
            True,
        ),
        # Non-CUDA device stays on CPU
        (78.8, 15.6, {}, "cpu", False),
    ],
)
def test_keep_unfolded_text_encoder_on_gpu_respects_vram_and_flags(
    tmp_path, monkeypatch, available_gb, reserved_gb, overrides, device, expected
):
    from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import (
        keep_unfolded_text_encoder_on_gpu,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    from sglang.multimodal_gen.test.unit.conftest import mock_cuda_platform

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_library": "vidu-s3", "_class_name": "ViduS3Pipeline"})
    )
    total_free_gb = available_gb + reserved_gb
    with mock_cuda_platform(memory_gb=96, available_memory_gb=total_free_gb):
        args = ServerArgs.from_dict(
            {
                "model_path": str(tmp_path),
                "model_variant": "editing-mini",
                **overrides,
            }
        )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _dev=None: (int(available_gb * (1024**3)), 96 * (1024**3)),
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_reserved",
        lambda _dev=None: int(reserved_gb * (1024**3)),
    )
    assert keep_unfolded_text_encoder_on_gpu(args, device) is expected
