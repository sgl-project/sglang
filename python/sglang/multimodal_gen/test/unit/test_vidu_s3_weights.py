# SPDX-License-Identifier: Apache-2.0
import copy
import json
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import ViduS3Checkpoint


def test_dense_bf16_override_restores_interleaved_fc1_rows():
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import GatedMLP
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.quantized import (
        dequantize_int8_linears,
    )

    gen = torch.Generator().manual_seed(42)
    mlp = GatedMLP(128, 192, quantized=True, dtype=torch.bfloat16)
    for linear in (mlp.linear_fc1, mlp.linear_fc2):
        linear.weight.random_(-8, 8, generator=gen)
        linear.weight_scale.uniform_(0.01, 0.25, generator=gen)
    expected = copy.deepcopy(mlp)
    mlp.interleave_fc1()
    assert dequantize_int8_linears(mlp, torch.bfloat16) == 2
    assert dequantize_int8_linears(expected, torch.bfloat16) == 2
    assert torch.equal(mlp.linear_fc1.weight, expected.linear_fc1.weight)
    x = torch.randn(3, 128, generator=gen, dtype=torch.bfloat16)
    assert torch.equal(mlp(x), expected(x))


def test_vae_combines_teacher_encoder_with_ema_decoder(tmp_path):
    import torch
    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import (
        load_vidu_s3_vae_weights,
    )

    teacher = tmp_path / "Wan2.2_VAE.pth"
    student = tmp_path / "decoder.safetensors"
    torch.save(
        {
            "encoder.downsamples.1.downsamples.0.residual.2.bias": torch.tensor([1]),
            "conv1.bias": torch.tensor([2]),
            "decoder.upsamples.1.upsamples.3.time_conv.bias": torch.tensor([3]),
            "conv2.bias": torch.tensor([4]),
        },
        teacher,
    )
    save_file(
        {
            "model_ema.aestudentdecoderupsamples1upsamples3time_convbias": torch.tensor(
                [5]
            ),
            "model_ema.aestudentconv2bias": torch.tensor([6]),
        },
        student,
    )
    weights = load_vidu_s3_vae_weights(teacher, student)
    assert {key: value.item() for key, value in weights.items()} == {
        "encoder.down_blocks.1.resnets.0.conv1.bias": 1,
        "quant_conv.bias": 2,
        "decoder.up_blocks.1.upsampler.time_conv.bias": 5,
        "post_quant_conv.bias": 6,
    }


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


@pytest.mark.parametrize(
    ("metadata", "valid"),
    [
        ({"precision": "int8"}, True),
        ({"precision": "bf16"}, False),
        ({"precision": "bf16", "gemm_backend": "int8"}, False),
        ({}, False),
    ],
)
def test_refiner_export_backend(editing_pro, metadata, valid):
    refiner = editing_pro / "refiner/editing/quantized"
    write_export(refiner, "editing", "refiner", "int8")
    (refiner / "config.json").write_text(json.dumps({"task": "editing", **metadata}))
    if valid:
        assert (
            ViduS3Checkpoint.from_snapshot(editing_pro, "editing-pro").refiner
            == refiner
        )
    else:
        with pytest.raises(ValueError, match="expected editing refiner int8"):
            ViduS3Checkpoint.from_snapshot(editing_pro, "editing-pro")


def test_hub_switches_variant_and_repairs_partial_cache(tmp_path, monkeypatch):
    """A cached Mini release must still fetch Pro, including a missing refiner shard."""
    from huggingface_hub import snapshot_download as hub_snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    from sglang.multimodal_gen.runtime.pipelines import vidu_s3
    from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils as hub

    source = tmp_path / "remote"
    revision = "a" * 40
    repo = tmp_path / "models--GensPI--Vidu-S3"
    cache = repo / "snapshots" / revision
    models = {}
    for variant, folder in (("editing-mini", "editing-mini"), ("avatar-pro", "pro")):
        task, size = variant.split("-")
        models[variant] = {"task": task, "variant": size, "subfolder": folder}
        write_export(
            source / folder / "backbone/quantized",
            task,
            size,
            "int8" if size == "mini" else "w4a8",
        )
        write_export(source / "refiner" / task / "quantized", task, "refiner", "int8")
    (source / "model_index.json").write_text(
        json.dumps({"_class_name": "ViduS3Pipeline", "models": models})
    )
    for name in (
        "lightvae/decoder.safetensors",
        "audio_vae/model.safetensors",
        "audio_vae/config.json",
    ):
        file = source / name
        file.parent.mkdir(exist_ok=True)
        file.touch()

    remote_files = [
        str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()
    ]
    online = True

    def snapshot_download(*, allow_patterns, local_files_only=False, **kwargs):
        if local_files_only:
            return hub_snapshot_download(
                cache_dir=tmp_path,
                allow_patterns=allow_patterns,
                local_files_only=True,
                **kwargs,
            )
        assert online, "A complete cache should load offline"
        if not cache.exists():
            assert kwargs["revision"] == "release"
            (repo / "refs").mkdir(parents=True, exist_ok=True)
            (repo / "refs/release").write_text(revision)
        else:
            assert kwargs["revision"] == revision
        for name in filter_repo_objects(remote_files, allow_patterns=allow_patterns):
            target = cache / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / name).read_bytes())
        return str(cache)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        vidu_s3, "get_replica_group", lambda: SimpleNamespace(rank_in_group=0)
    )

    def load(variant):
        pipeline = object.__new__(vidu_s3.ViduS3Pipeline)
        pipeline.model_path = "GensPI/Vidu-S3"
        pipeline.server_args = SimpleNamespace(
            model_variant=variant,
            revision="release",
            component_paths={},
            encoder_parallel=None,
        )
        pipeline._load_config()
        return pipeline.snapshot

    assert load("editing-mini").backbone.is_dir()
    assert not (cache / "pro").exists()
    assert not (cache / "audio_vae").exists()
    snapshot = load("avatar-pro")
    assert snapshot.backbone == cache / "pro/backbone/quantized"
    assert (cache / "audio_vae/config.json").is_file()
    shard = next(snapshot.refiner.glob("*.safetensors"))
    for missing in (
        shard,
        cache / "audio_vae/model.safetensors",
        cache / "lightvae/decoder.safetensors",
    ):
        missing.unlink()
        assert load("avatar-pro") == snapshot
        assert missing.is_file()
    online = False
    assert load("avatar-pro") == snapshot


def test_rejects_avatar_refiner_copied_into_editing_directory(editing_pro):
    write_export(editing_pro / "refiner/editing/quantized", "avatar", "refiner", "int8")
    with pytest.raises(ValueError, match="expected editing refiner"):
        ViduS3Checkpoint.from_snapshot(editing_pro, "editing-pro")


def test_requires_every_refiner_shard(editing_pro):
    refiner = editing_pro / "refiner/editing/quantized"
    write_export(refiner, "editing", "refiner", "int8")
    next(refiner.glob("*.safetensors")).unlink()
    with pytest.raises(FileNotFoundError, match="model-00001-of-00001"):
        ViduS3Checkpoint.from_snapshot(editing_pro, "editing-pro")


@pytest.mark.parametrize("task", ["editing", "avatar"])
def test_validates_overridden_refiner_without_default_weights(editing_pro, task):
    refiner = editing_pro / "custom-refiner"
    write_export(refiner, task, "refiner", "int8")
    if task == "editing":
        snapshot = ViduS3Checkpoint.from_snapshot(
            editing_pro, "editing-pro", refiner=refiner
        )
        assert snapshot.refiner == refiner
    else:
        with pytest.raises(ValueError, match="expected editing refiner"):
            ViduS3Checkpoint.from_snapshot(editing_pro, "editing-pro", refiner=refiner)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_dense_ffn_shards_keep_gate_up_and_whole_scale_groups(tmp_path, tp_size):
    import torch
    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import load_weights
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import GatedMLP

    width = 320  # five K64 groups split unevenly across either topology
    original = GatedMLP(128, width, quantized=True)
    with torch.no_grad():
        for tensor in original.buffers():
            tensor.random_(0, 100)
    checkpoint = tmp_path / "model.safetensors"
    save_file(original.state_dict(), checkpoint)
    first, second, first_scales, second_scales = [], [], [], []
    for rank in range(tp_size):
        group = SimpleNamespace(rank_in_group=rank, world_size=tp_size)
        local = GatedMLP(128, width, quantized=True, tp_group=group)
        load_weights(local, checkpoint)
        first.append(local.linear_fc1.weight.chunk(2))
        second.append(local.linear_fc2.weight)
        first_scales.append(local.linear_fc1.weight_scale.chunk(2))
        second_scales.append(local.linear_fc2.weight_scale)
    for shards, expected in (
        (first, original.linear_fc1.weight),
        (first_scales, original.linear_fc1.weight_scale),
    ):
        assert torch.equal(
            torch.cat([torch.cat(part) for part in zip(*shards)]), expected
        )
    assert torch.equal(torch.cat(second, 1), original.linear_fc2.weight)
    assert torch.equal(torch.cat(second_scales, 1), original.linear_fc2.weight_scale)


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_virtual_tensor_parallel_slices(tmp_path, tp_size, tp_rank):
    """Fewer ranks read consecutive export slices: columns concatenate, quantized
    rows keep their slice axis, BF16 rows concatenate along the input."""
    from safetensors.torch import save_file

    from sglang.multimodal_gen.runtime.loader.vidu_s3_weights import load_weights
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.quantized import (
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
