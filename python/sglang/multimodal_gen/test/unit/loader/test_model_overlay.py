"""Unit tests for diffusion model-overlay cache paths and materialized trees."""

import json
import os
from pathlib import Path

import pytest
from filelock import FileLock

from sglang.multimodal_gen.runtime.loader.weights import overlay as model_overlay
from sglang.multimodal_gen.runtime.loader.weights.overlay import (
    _copytree_link_or_copy,
    get_diffusion_cache_root,
)


def test_uses_xdg_cache_home_by_default(monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/sglang-xdg-cache")
    monkeypatch.delenv("SGLANG_DIFFUSION_CACHE_ROOT", raising=False)

    assert get_diffusion_cache_root() == "/tmp/sglang-xdg-cache/sgl_diffusion"


def test_explicit_diffusion_cache_root_takes_precedence(monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", "/tmp/sglang-diffusion-cache")
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/sglang-xdg-cache")

    assert get_diffusion_cache_root() == "/tmp/sglang-diffusion-cache"


def _hf_snapshot(tmp_path):
    """A snapshot laid out like the HF cache: files are symlinks into blobs/."""
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    config = blobs / "config-blob"
    config.write_text('{"source": true}')
    weights = blobs / "weights-blob"
    weights.write_bytes(b"w" * 4096)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").symlink_to(config)
    (snapshot / "model.safetensors").symlink_to(weights)
    return snapshot, config, weights


def test_rewriting_a_materialized_config_leaves_the_cache_blob_alone(
    tmp_path, monkeypatch
):
    # The LTX-2.3 overlay rewrites text_encoder/config.json after linking the
    # tree; through a link that rewrote the shared cache's blob.
    monkeypatch.setattr(model_overlay, "_OVERLAY_LINK_MIN_BYTES", 1024)
    snapshot, config, _ = _hf_snapshot(tmp_path)
    out = tmp_path / "materialized"

    _copytree_link_or_copy(str(snapshot), str(out))
    with open(out / "config.json", "w") as f:
        f.write('{"source": false}')

    assert config.read_text() == '{"source": true}'
    assert not os.path.islink(out / "config.json")


def test_large_files_are_still_shared_with_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(model_overlay, "_OVERLAY_LINK_MIN_BYTES", 1024)
    snapshot, _, weights = _hf_snapshot(tmp_path)
    out = tmp_path / "materialized"

    _copytree_link_or_copy(str(snapshot), str(out))

    assert os.path.samefile(out / "model.safetensors", weights)


@pytest.mark.parametrize("repair_cache", [False, True])
def test_overlay_uses_pinned_source_weights(tmp_path, monkeypatch, repair_cache):
    overlay = tmp_path / "overlay"
    (overlay / "_overlay").mkdir(parents=True)
    (overlay / "_overlay" / "overlay_manifest.json").write_text(
        json.dumps(
            {
                "required_source_files": ["model.safetensors"],
                "file_mappings": [
                    {"src": "model.safetensors", "dst": "transformer/model.safetensors"}
                ],
            }
        )
    )
    (overlay / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "TestPipeline",
                "_diffusers_version": "0.35.0",
                "transformer": ["diffusers", "Transformer"],
            }
        )
    )
    for revision in ("main", "original", "newer"):
        source = tmp_path / revision
        source.mkdir()
        if revision != "original" or not repair_cache:
            (source / "model.safetensors").write_text(revision)

    spec = {"overlay_repo_id": "test/overlay", "source_revision": "original"}
    monkeypatch.setattr(
        model_overlay, "resolve_model_overlay_target", lambda _: ("test/model", spec)
    )
    monkeypatch.setattr(
        model_overlay, "download_overlay_metadata", lambda *a, **kw: str(overlay)
    )
    monkeypatch.setattr(
        model_overlay, "get_diffusion_cache_root", lambda: str(tmp_path / "cache")
    )
    monkeypatch.setattr(
        model_overlay,
        "get_lock",
        lambda _, cache_dir=None: FileLock(tmp_path / "overlay.lock"),
    )

    def cached_snapshot(*args, revision=None, **kwargs):
        return str(tmp_path / (revision or "main"))

    def download_snapshot(*args, revision=None, **kwargs):
        source = Path(cached_snapshot(revision=revision))
        (source / "model.safetensors").write_text(revision or "main")
        return str(source)

    def resolve():
        return model_overlay.maybe_resolve_overlay_model_path(
            "test/model",
            local_dir=None,
            download=True,
            allow_patterns=None,
            snapshot_download_fn=download_snapshot,
            hf_hub_download_fn=None,
            verify_diffusers_model_complete_fn=lambda path: os.path.isfile(
                os.path.join(path, "model_index.json")
            ),
            base_model_download_fn=cached_snapshot,
        )

    original = Path(resolve())
    assert (original / "transformer/model.safetensors").read_text() == "original"
    # A new source revision must not reuse weights materialized from the old one.
    spec["source_revision"] = "newer"
    newer = Path(resolve())
    assert (newer / "transformer/model.safetensors").read_text() == "newer"
    assert original != newer


def test_registry_source_revision_survives_upstream_removing_required_file(
    tmp_path, monkeypatch
):
    """An overlay whose source repo later deleted a required file still resolves
    on a host with an empty cache, because both source downloads use the pin."""
    pinned = "4187f9a53c6eff3a76c51e79bd27f70d10f7591b"
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(
        model_overlay,
        "_load_model_overlay_registry",
        lambda: {
            "org/source": {
                "overlay_repo_id": "org/source-overlay",
                "overlay_revision": "overlay-sha",
                "source_revision": pinned,
            }
        },
    )
    overlay_dir = tmp_path / "overlay"
    (overlay_dir / "_overlay").mkdir(parents=True)
    (overlay_dir / "_overlay" / "overlay_manifest.json").write_text(
        '{"source_model_id": "org/source",'
        ' "required_source_files": ["release.safetensors"]}'
    )

    def source_snapshot(revision):
        # Upstream main no longer ships the file; the pinned commit does.
        snapshot = tmp_path / f"source-{revision}"
        snapshot.mkdir(exist_ok=True)
        if revision == pinned:
            (snapshot / "release.safetensors").write_bytes(b"w")
        return str(snapshot)

    def snapshot_download_fn(*, repo_id, revision=None, **_):
        if repo_id == "org/source-overlay":
            return str(overlay_dir)
        return source_snapshot(revision)

    def base_model_download_fn(model_id, *, revision=None, **_):
        return source_snapshot(revision)

    resolved = model_overlay.maybe_resolve_overlay_model_path(
        "org/source",
        local_dir=None,
        download=True,
        allow_patterns=None,
        snapshot_download_fn=snapshot_download_fn,
        hf_hub_download_fn=lambda **_: None,
        verify_diffusers_model_complete_fn=lambda _: True,
        base_model_download_fn=base_model_download_fn,
    )

    assert os.path.isdir(resolved)


def test_sibling_hf_cache_repo_does_not_match_overlay(monkeypatch, tmp_path):
    """A cache dir whose name only contains an overlay's repo name must not match it."""
    spec = {"overlay_repo_id": "overlay/ltx-2.3"}
    monkeypatch.setattr(
        model_overlay,
        "_load_model_overlay_registry",
        lambda: {"Lightricks/LTX-2.3": spec},
    )
    sibling = tmp_path / "models--lightricks--ltx-2.3-distilled" / "snapshots" / "abc"
    sibling.mkdir(parents=True)
    exact = tmp_path / "models--lightricks--ltx-2.3" / "snapshots" / "abc"
    exact.mkdir(parents=True)

    assert model_overlay.resolve_model_overlay_target(str(sibling)) is None
    assert model_overlay.resolve_model_overlay_target(str(exact)) == (
        "Lightricks/LTX-2.3",
        spec,
    )


def test_direct_overlay_repo_downloads_full_metadata_not_just_manifest(tmp_path):
    """An overlay repo given by Hub id must resolve with model_index.json present."""
    snapshot = tmp_path / "snapshot"

    def hf_hub_download_fn(repo_id, filename):
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"source_model_id": "org/source"}))
        return str(path)

    def snapshot_download_fn(repo_id, allow_patterns, **kwargs):
        (snapshot / "model_index.json").write_text(
            json.dumps({"_class_name": "SomePipeline", "_diffusers_version": "0.35.0"})
        )
        return str(snapshot)

    _, overlay_dir, manifest = model_overlay.resolve_direct_overlay_repo(
        "someone/overlay",
        hf_hub_download_fn=hf_hub_download_fn,
        snapshot_download_fn=snapshot_download_fn,
    )

    assert manifest["source_model_id"] == "org/source"
    assert model_overlay.load_model_index_from_dir(overlay_dir)["_class_name"] == (
        "SomePipeline"
    )


@pytest.mark.parametrize(
    ("payload", "expected_repo_id"),
    [
        (
            {
                "schema_version": "fasth3-inference-contract-v1",
                "model_id": model_overlay.FASTH3_8STEP_V2_REPO_ID,
                "task": "t2av",
            },
            model_overlay.FASTH3_8STEP_V2_REPO_ID,
        ),
        (
            {
                "schema_version": "fasth3-inference-contract-v1",
                "model_type": "ref2va",
            },
            model_overlay.FASTH3_OMNI_8STEP_V1_REPO_ID,
        ),
    ],
)
def test_custom_local_fasth3_dir_resolves_overlay_from_metadata(
    monkeypatch, tmp_path, payload, expected_repo_id
):
    v2_spec = {"overlay_repo_id": "overlay/fasth3-v2"}
    omni_spec = {"overlay_repo_id": "overlay/fasth3-omni"}
    registry = {
        model_overlay.FASTH3_8STEP_V2_REPO_ID: v2_spec,
        model_overlay.FASTH3_OMNI_8STEP_V1_REPO_ID: omni_spec,
    }
    monkeypatch.setattr(model_overlay, "_load_model_overlay_registry", lambda: registry)

    local_dir = tmp_path / "custom-local-fasth3"
    local_dir.mkdir()
    (local_dir / "fastvideo_inference.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    assert model_overlay.resolve_model_overlay_target(str(local_dir)) == (
        expected_repo_id,
        registry[expected_repo_id],
    )


def test_exact_overlay_registry_entry_takes_precedence_over_fasth3_metadata(
    monkeypatch, tmp_path
):
    local_dir = tmp_path / "custom-local-fasth3"
    local_dir.mkdir()
    (local_dir / "fastvideo_inference.json").write_text(
        json.dumps(
            {
                "schema_version": "fasth3-inference-contract-v1",
                "model_id": model_overlay.FASTH3_8STEP_V2_REPO_ID,
            }
        ),
        encoding="utf-8",
    )
    custom_spec = {"overlay_repo_id": "/offline/overlays/fasth3-v2"}
    builtin_spec = {"overlay_repo_id": "overlay/fasth3-v2"}
    monkeypatch.setattr(
        model_overlay,
        "_load_model_overlay_registry",
        lambda: {
            str(local_dir): custom_spec,
            model_overlay.FASTH3_8STEP_V2_REPO_ID: builtin_spec,
        },
    )

    assert model_overlay.resolve_model_overlay_target(str(local_dir)) == (
        str(local_dir),
        custom_spec,
    )


def test_materialized_dir_with_model_index_does_not_match_fasth3_overlay(
    monkeypatch, tmp_path
):
    local_dir = tmp_path / "already-materialized"
    local_dir.mkdir()
    (local_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "FastH3Pipeline", "_diffusers_version": "0.35.0"}),
        encoding="utf-8",
    )
    (local_dir / "fastvideo_inference.json").write_text(
        json.dumps(
            {
                "schema_version": "fasth3-inference-contract-v1",
                "model_id": model_overlay.FASTH3_8STEP_V2_REPO_ID,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        model_overlay,
        "_load_model_overlay_registry",
        lambda: {
            model_overlay.FASTH3_8STEP_V2_REPO_ID: {
                "overlay_repo_id": "overlay/fasth3-v2"
            }
        },
    )

    assert model_overlay.detect_local_fasth3_repo_id(str(local_dir)) is None
    assert model_overlay.resolve_model_overlay_target(str(local_dir)) is None
