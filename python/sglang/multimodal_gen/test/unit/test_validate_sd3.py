# SPDX-License-Identifier: Apache-2.0

import json
import select
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from sglang.multimodal_gen.test.scripts import validate_sd3


@pytest.fixture
def checkpoint(tmp_path):
    root = tmp_path / "checkpoint"
    root.mkdir()
    components = {
        "transformer": ("config.json", "diffusion_pytorch_model.safetensors"),
        "vae": ("config.json", "diffusion_pytorch_model.safetensors"),
        "text_encoder": ("config.json", "model.safetensors"),
        "text_encoder_2": ("config.json", "model.safetensors"),
        "text_encoder_3": ("config.json", "model-00001-of-00001.safetensors"),
        "tokenizer": ("tokenizer_config.json", "vocab.json", "merges.txt"),
        "tokenizer_2": ("tokenizer_config.json", "vocab.json", "merges.txt"),
        "tokenizer_3": ("tokenizer_config.json", "spiece.model"),
        "scheduler": ("scheduler_config.json",),
    }
    index = {"_class_name": "StableDiffusion3Pipeline"}
    for component, names in components.items():
        index[component] = ["diffusers", "Component"]
        (root / component).mkdir()
        for name in names:
            (root / component / name).write_text(
                "{}" if name.endswith(".json") else name
            )
    (root / "model_index.json").write_text(json.dumps(index))
    return root


@pytest.fixture
def runtime(monkeypatch, checkpoint):
    from sglang import multimodal_gen
    from sglang.multimodal_gen.runtime import platforms
    from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils

    monkeypatch.setattr(platforms.current_platform, "is_npu", lambda: True)
    monkeypatch.setattr(platforms.current_platform, "is_cuda", lambda: True)
    download = Mock(return_value=str(checkpoint))
    monkeypatch.setattr(hf_diffusers_utils, "maybe_download_model", download)
    result = SimpleNamespace(
        frames=[np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)],
        peak_memory_mb=512,
    )
    generator = Mock()
    generator.generate.return_value = result
    factory = Mock()
    factory.from_pretrained.return_value.__enter__ = Mock(return_value=generator)
    factory.from_pretrained.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(multimodal_gen, "DiffGenerator", factory)
    return SimpleNamespace(factory=factory, generator=generator, download=download)


def run(runtime, output_dir, device="npu", model_path="org/sd3"):
    return validate_sd3.generate(
        model_path, device, output_dir, size=16, steps=1, warmup=1, repeats=2
    )


def test_generate_full_requests_and_explicit_precision(runtime, checkpoint, tmp_path):
    from sglang.multimodal_gen.configs.pipeline_configs.stablediffusion3 import (
        StableDiffusion3PipelineConfig,
    )

    output_dir = tmp_path / "output"
    output_dir.mkdir()  # Existing empty directories (including tmp_path) are supported.
    summary = run(runtime, output_dir)
    options = runtime.factory.from_pretrained.call_args.kwargs
    assert options["disable_conditioning_cache"] is True
    assert runtime.generator.generate.call_count == 3
    assert options["dit_precision"] == "bf16"
    defaults = StableDiffusion3PipelineConfig()
    assert tuple(options["text_encoder_precisions"]) == defaults.text_encoder_precisions
    assert options["vae_precision"] == defaults.vae_precision == "fp32"
    assert summary["precision"] == validate_sd3.PRECISION
    assert summary["disable_conditioning_cache"] is True
    assert summary["checkpoint"] == validate_sd3.checkpoint_fingerprint(checkpoint)
    runtime.download.assert_called_once_with("org/sd3", force_diffusers_model=True)
    assert options["model_path"] == str(checkpoint.resolve())
    assert json.loads((output_dir / "summary.json").read_text()) == summary
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "image.png",
        "summary.json",
    ]


def test_compare_same_checkpoint_at_different_paths(runtime, checkpoint, tmp_path):
    other = tmp_path / "other_mount"
    shutil.copytree(checkpoint, other)
    run(runtime, tmp_path / "npu", model_path=str(checkpoint))
    runtime.download.return_value = str(other)
    run(runtime, tmp_path / "cuda", "cuda", model_path=str(other))
    result = validate_sd3.compare(tmp_path / "npu", tmp_path / "cuda")
    assert result["ssim"] == pytest.approx(1)
    assert result["psnr_db"] == "inf"


def test_fingerprint_ignores_download_chunks_and_cache(checkpoint):
    expected = validate_sd3.checkpoint_fingerprint(checkpoint)
    for filename in (
        "README.md",
        "transformer/README.txt",
        "transformer/diffusion_pytorch_model.safetensors_0_1024",
        "transformer/.cache/download/config.json",
        ".cache/huggingface/model_index.json",
    ):
        path = checkpoint / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("unrelated")
    assert validate_sd3.checkpoint_fingerprint(checkpoint) == expected
    files = expected["files"]
    assert "model_index.json" in files
    assert "tokenizer/merges.txt" in files
    assert "tokenizer_3/spiece.model" in files
    assert "scheduler/scheduler_config.json" in files
    assert len(files) == 20


@pytest.mark.parametrize(
    "filename",
    [
        "model_index.json",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "text_encoder/model.safetensors",
        "text_encoder_2/config.json",
        "text_encoder_3/model-00001-of-00001.safetensors",
        "tokenizer/vocab.json",
        "tokenizer_2/merges.txt",
        "tokenizer_3/spiece.model",
        "scheduler/scheduler_config.json",
    ],
)
def test_compare_rejects_changed_checkpoint(runtime, checkpoint, tmp_path, filename):
    run(runtime, tmp_path / "npu")
    path = checkpoint / filename
    path.write_text(path.read_text() + " ")
    run(runtime, tmp_path / "cuda", "cuda")
    with pytest.raises(ValueError, match="identical checkpoint contents"):
        validate_sd3.compare(tmp_path / "npu", tmp_path / "cuda")


@pytest.mark.parametrize(
    "field", ["checkpoint", "disable_conditioning_cache", "precision"]
)
def test_compare_rejects_missing_metadata(runtime, tmp_path, field):
    run(runtime, tmp_path / "npu")
    summary = run(runtime, tmp_path / "cuda", "cuda")
    del summary[field]
    (tmp_path / "cuda" / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="fingerprint|settings"):
        validate_sd3.compare(tmp_path / "npu", tmp_path / "cuda")


@pytest.mark.parametrize(
    "field,value",
    [("disable_conditioning_cache", False), ("precision", {"dit_precision": "fp16"})],
)
def test_compare_rejects_different_settings(runtime, tmp_path, field, value):
    run(runtime, tmp_path / "npu")
    summary = run(runtime, tmp_path / "cuda", "cuda")
    summary[field] = value
    (tmp_path / "cuda" / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="identical .* settings"):
        validate_sd3.compare(tmp_path / "npu", tmp_path / "cuda")


def test_failed_run_can_retry_without_partial_results(runtime, tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    result = runtime.generator.generate.return_value
    runtime.generator.generate.side_effect = [result, result, RuntimeError("failed")]
    with pytest.raises(RuntimeError, match="failed"):
        run(runtime, output)
    assert list(output.iterdir()) == []
    runtime.generator.generate.side_effect = None
    summary = run(runtime, output)
    assert json.loads((output / "summary.json").read_text()) == summary
    original = {path.name: path.read_bytes() for path in output.iterdir()}
    runtime.factory.from_pretrained.reset_mock()
    with pytest.raises(FileExistsError, match="must be empty"):
        run(runtime, output)
    runtime.factory.from_pretrained.assert_not_called()
    assert {path.name: path.read_bytes() for path in output.iterdir()} == original


def test_concurrent_writer_is_rejected(runtime, tmp_path):
    output = tmp_path / "output"
    with validate_sd3._result_directory(output) as staged:
        (staged / "sentinel").write_text("first writer")
        with pytest.raises(FileExistsError):
            run(runtime, output)
        runtime.factory.from_pretrained.assert_not_called()
        assert (staged / "sentinel").read_text() == "first writer"
    assert (output / "sentinel").read_text() == "first writer"


@pytest.mark.parametrize("termination_signal", [signal.SIGTERM, signal.SIGKILL])
def test_terminated_writer_can_retry(runtime, tmp_path, termination_signal):
    output = tmp_path / "output"
    output.mkdir()
    script = """
import signal
import sys
from pathlib import Path
from sglang.multimodal_gen.test.scripts.validate_sd3 import _result_directory

with _result_directory(Path(sys.argv[1])) as staged:
    (staged / "interrupted.png").write_bytes(b"partial image")
    print("ready", flush=True)
    signal.pause()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(output)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        ready, _, _ = select.select([process.stdout], [], [], 15)
        assert ready, "Writer did not acquire the lock in time"
        assert process.stdout.readline().strip() == "ready"
        with pytest.raises(FileExistsError):
            run(runtime, output)
        runtime.factory.from_pretrained.assert_not_called()

        process.send_signal(termination_signal)
        assert process.wait(timeout=10) == -termination_signal
        assert list(output.iterdir()) == []
        summary = run(runtime, output)
        assert json.loads((output / "summary.json").read_text()) == summary
        assert sorted(path.name for path in output.iterdir()) == [
            "image.png",
            "summary.json",
        ]
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        process.stdout.close()
