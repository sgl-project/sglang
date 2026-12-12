"""Startup page-cache prefetch: what the helpers read, and when nothing starts."""

import os
import subprocess
import threading
from unittest.mock import Mock, patch

import pytest

from sglang.multimodal_gen.runtime import launch_server as launcher
from sglang.multimodal_gen.runtime.loader import weight_prefetch
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.srt.environ import envs


def test_chunks_tile_every_file_exactly(monkeypatch):
    """Helpers read by chunk, so a gap would leave part of a file cold and an
    overlap would read it twice, both without any error."""
    monkeypatch.setattr(weight_prefetch, "_CHUNK_BYTES", 16)
    files = [("a", 40), ("b", 16), ("c", 0), ("d", 5)]
    chunks = weight_prefetch._chunks(files)
    for path, size in files:
        cursor = 0
        for offset, length in sorted((o, n) for p, o, n in chunks if p == path):
            assert offset == cursor
            assert 0 < length <= 16
            cursor += length
        assert cursor == size


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires os.preadv")
def test_helpers_run_without_site_packages_and_read_every_byte(tmp_path, monkeypatch):
    """Helpers start with -S: an import from outside the standard library would
    make them exit without reading. The bytes they report must add up to the
    files exactly, across helpers and across chunks of one file."""
    monkeypatch.setattr(weight_prefetch, "_host_memory_headroom_bytes", lambda: 1 << 40)
    monkeypatch.setattr(weight_prefetch, "_PROCESSES", 3)
    sizes = [(1 << 20) + 7, 3, 70 << 20]
    paths = []
    for index, size in enumerate(sizes):
        path = tmp_path / f"shard-{index}.safetensors"
        with open(path, "wb") as f:
            f.truncate(size)
        paths.append(str(path))

    done = threading.Event()
    reported = []

    def on_done(bytes_read, seconds):
        reported.append(bytes_read)
        done.set()

    assert weight_prefetch.start_weight_prefetch(paths, on_done=on_done) == sum(sizes)
    assert done.wait(timeout=120)
    assert reported == [sum(sizes)]


def test_files_beyond_the_host_headroom_start_nothing(tmp_path, monkeypatch):
    """Reading more than memory can hold would evict the pages it just read."""
    monkeypatch.setattr(weight_prefetch, "_host_memory_headroom_bytes", lambda: 100)
    path = tmp_path / "model.safetensors"
    # The file fits the 80-byte budget, but not together with its read buffer.
    path.write_bytes(b"x" * 50)

    with patch.object(subprocess, "Popen") as popen:
        assert weight_prefetch.start_weight_prefetch([str(path)]) == 0
    popen.assert_not_called()


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires os.preadv")
def test_partial_spawn_failure_reaps_started_helpers(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_prefetch, "_host_memory_headroom_bytes", lambda: 1024)
    monkeypatch.setattr(weight_prefetch, "_CHUNK_BYTES", 2)
    path = tmp_path / "weights"
    path.write_bytes(b"abcd")
    with patch.object(subprocess, "Popen") as popen:
        first = popen.return_value
        popen.side_effect = [first, OSError("no process slots")]
        with pytest.raises(OSError, match="no process slots"):
            weight_prefetch.start_weight_prefetch([str(path)])
        first.kill.assert_called_once()
        first.communicate.assert_called_once()


def test_plan_follows_the_pipeline_index_and_local_overrides(tmp_path):
    """Null components, directories the index does not declare and components
    overridden with a non-local path are not read."""
    for name in ("transformer", "vae", "unlisted"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(b"x")
    override = tmp_path / "encoder.safetensors"
    override.write_bytes(b"x")
    (tmp_path / "model_index.json").write_text(
        '{"_class_name": "Pipeline", "transformer": ["diffusers", "DiT"],'
        ' "vae": ["diffusers", "VAE"], "text_encoder": ["transformers", "Encoder"],'
        ' "image_encoder": [null, null], "scheduler": ["diffusers", "Scheduler"]}'
    )
    files = weight_prefetch.pipeline_weight_files(
        str(tmp_path),
        revision=None,
        model_subfolder=None,
        model_variant=None,
        component_overrides={"vae": "owner/repo/vae", "text_encoder": str(override)},
    )

    assert files == [
        str(tmp_path / "transformer" / "model.safetensors"),
        str(override),
    ]


def test_plan_reads_a_partition_only_when_the_arguments_name_it(tmp_path):
    """A repository of partitions holds the same model several times; the
    pipeline class picks one, so a guess would read weights nobody loads."""
    index = '{"_class_name": "Pipeline", "transformer": ["diffusers", "DiT"]}'
    (tmp_path / "model_index.json").write_text(index)
    for partition in ("FL2VA", "Ref2VA"):
        weights = tmp_path / partition / "transformer" / "source"
        weights.mkdir(parents=True)
        (weights / "model.safetensors").write_bytes(b"x")
        (tmp_path / partition / "model_index.json").write_text(index)

    def plan(*, model_subfolder=None, model_variant=None):
        return weight_prefetch.pipeline_weight_files(
            str(tmp_path),
            revision=None,
            model_subfolder=model_subfolder,
            model_variant=model_variant,
            component_overrides={},
        )

    nested = str(tmp_path / "FL2VA" / "transformer" / "source" / "model.safetensors")
    assert plan(model_variant="fl2va") == [nested]
    assert plan(model_subfolder="FL2VA") == [nested]
    assert plan() == []
    assert plan(model_variant="hybrid") == []


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="requires os.preadv")
def test_failed_scheduler_start_reaps_prefetch_before_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(ServerArgs, "__post_init__", lambda self: None)
    args = ServerArgs(model_path=str(tmp_path), weight_loader_prefetch_checkpoints=True)
    (tmp_path / "model_index.json").write_text('{"vae": ["diffusers", "VAE"]}')
    (tmp_path / "vae").mkdir()
    (tmp_path / "vae" / "weights.safetensors").write_bytes(b"abcd")
    monkeypatch.setattr(weight_prefetch, "_host_memory_headroom_bytes", lambda: 1024)
    monkeypatch.setattr(weight_prefetch, "_CHUNK_BYTES", 2)
    helpers = [Mock(returncode=-9), Mock(returncode=-9)]
    reaped = []

    def wait_for_exit(stopped):
        reaped.append(stopped.wait(timeout=10))
        return "", None

    for helper in helpers:
        stopped = threading.Event()
        helper.kill.side_effect = stopped.set
        helper.communicate.side_effect = lambda event=stopped: wait_for_exit(event)

    with (
        patch.object(launcher, "configure_logger"),
        patch.object(launcher, "apply_plugin_hooks"),
        patch.object(
            launcher,
            "_start_scheduler_processes",
            side_effect=RuntimeError("worker failed"),
        ),
        patch.object(subprocess, "Popen", side_effect=helpers),
        patch.object(launcher, "_log_weight_prefetch_done") as on_done,
    ):
        with pytest.raises(RuntimeError, match="worker failed"):
            launcher.launch_server(args, launch_http_server=False)
        for helper in helpers:
            helper.kill.assert_called_once()
            helper.communicate.assert_called_once()
        assert reaped == [True, True]
        on_done.assert_not_called()


@pytest.mark.parametrize("use_modelscope", [True, False])
def test_prefetch_uses_the_selected_hub_cache(tmp_path, use_modelscope):
    (tmp_path / "model_index.json").write_text('{"vae": ["diffusers", "VAE"]}')
    weights = tmp_path / "vae" / "weights.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"abcd")
    with (
        envs.SGLANG_USE_MODELSCOPE.override(use_modelscope),
        patch("modelscope.snapshot_download", return_value=str(tmp_path)) as ms,
        patch("huggingface_hub.snapshot_download", return_value=str(tmp_path)) as hf,
    ):
        files = weight_prefetch.pipeline_weight_files(
            "owner/model",
            revision="pinned",
            model_subfolder=None,
            model_variant=None,
            component_overrides={},
        )
    assert files == [str(weights)]
    selected, unused = (ms, hf) if use_modelscope else (hf, ms)
    unused.assert_not_called()
    selected.assert_called_once()
    kwargs = selected.call_args.kwargs
    assert kwargs["model_id" if use_modelscope else "repo_id"] == "owner/model"
    assert kwargs["revision"] == "pinned"
    assert kwargs["local_files_only"] is True
