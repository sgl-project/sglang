import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.srt.utils.model_file_verifier import IntegrityError, generate_checksums

_BASE = "sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base"


def _make_repo(root: Path) -> None:
    (root / "transformer").mkdir(parents=True)
    (root / "vae").mkdir()
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "FakePipeline", "transformer": ["d", "T"]})
    )
    (root / "transformer" / "weights.bin").write_text("transformer weights")
    (root / "vae" / "weights.bin").write_text("vae weights")


class _Pipeline(ComposedPipelineBase):
    def create_pipeline_stages(self, server_args):
        pass


class _OwnLoaderPipeline(_Pipeline):
    """Loads weights without ever calling `_load_config`."""

    def load_modules(self, server_args, loaded_modules=None):
        return {}


def _server_args(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "model_subfolder": None,
            "revision": None,
            "model_checksum": None,
            **kwargs,
        }
    )


def _pipeline(model_path: str, **server_args) -> _Pipeline:
    pipeline = object.__new__(_Pipeline)
    pipeline.model_path = model_path
    pipeline.server_args = _server_args(**server_args)
    return pipeline


def test_checksum_mismatch_fails_before_any_component_is_loaded(tmp_path):
    repo = tmp_path / "repo"
    _make_repo(repo)
    manifest = tmp_path / "checksums.json"
    generate_checksums(source=str(repo), output_path=str(manifest), recursive=True)

    with patch(f"{_BASE}.maybe_download_model", return_value=str(repo)):
        with patch(
            f"{_BASE}.verify_model_config_and_directory", return_value={"ok": True}
        ):
            pipeline = _pipeline(str(repo), model_checksum=str(manifest))
            assert pipeline._load_config() == {"ok": True}

    (repo / "vae" / "weights.bin").write_text("tampered")
    with patch(f"{_BASE}.maybe_download_model", return_value=str(repo)):
        with patch(f"{_BASE}.verify_model_config_and_directory") as load_config:
            with pytest.raises(IntegrityError, match="vae/weights.bin"):
                _pipeline(str(repo), model_checksum=str(manifest))._load_config()
    load_config.assert_not_called()


@pytest.mark.parametrize("subfolder", ["transformer", None])
def test_checksum_is_rejected_where_it_cannot_cover_the_load(subfolder):
    pipeline = _pipeline(
        "org/repo", model_checksum="checksums.json", model_subfolder=subfolder
    )
    default = None if subfolder else "transformer"

    with patch.object(_Pipeline, "default_model_subfolder", default):
        with patch(f"{_BASE}.maybe_download_model") as download:
            with pytest.raises(ValueError, match="--model-checksum does not support"):
                pipeline._load_config()
    download.assert_not_called()


def test_hub_metadata_follows_revision_and_survives_a_second_config_read(tmp_path):
    """With no value the manifest must come from the served revision, and a
    pipeline that reads its config twice must not look up the local snapshot path
    as a Hub repo the second time."""
    repo = tmp_path / "snapshot"
    _make_repo(repo)
    pipeline = _pipeline("org/repo", model_checksum="", revision="refs/pr/1")

    with patch(f"{_BASE}.maybe_download_model", return_value=str(repo)):
        with patch(f"{_BASE}.verify_model_config_and_directory", return_value={}):
            with patch("sglang.srt.utils.model_file_verifier.verify") as verify:
                pipeline._load_config()
                pipeline._load_config()

    verify.assert_called_once_with(
        model_path=str(repo),
        checksums_source="org/repo@refs%2Fpr%2F1",
        recursive=True,
    )


@pytest.mark.parametrize("supports_checksum", [False, True])
def test_own_loader_pipeline_never_starts_unverified(supports_checksum):
    """A pipeline whose loader skips `_load_config` would ignore the flag. A
    declared one is rejected before loading; an undeclared one still fails."""
    server_args = _server_args(
        model_checksum="checksums.json",
        disagg_role=RoleType.MONOLITHIC,
        comfyui_mode=False,
        stage_deployment=None,
    )
    with patch.object(_OwnLoaderPipeline, "supports_model_checksum", supports_checksum):
        with patch.object(
            _OwnLoaderPipeline, "load_modules", return_value={}
        ) as load_modules:
            with pytest.raises(ValueError, match="--model-checksum"):
                _OwnLoaderPipeline(
                    "org/repo",
                    server_args,
                    required_config_modules=[],
                    executor=object(),
                )
    assert load_modules.called == supports_checksum
