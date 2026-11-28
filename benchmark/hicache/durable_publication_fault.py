"""Fault hooks for native File and private-checkpoint publication boundaries."""

import asyncio
import json
import os
import time
from array import array
from pathlib import Path
from threading import Event, local

BEFORE_MANIFEST = "publication-before-manifest"
BEFORE_ASSOCIATION = "publication-before-association"
SESSIONS = (BEFORE_ASSOCIATION, BEFORE_MANIFEST)


def _write_marker(path, data):
    temporary = path.with_name(f".{path.name}-{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def install(root):
    from sglang.srt.mem_cache.hicache_storage import HiCacheFile
    from sglang.srt.session.durable_service import DurableStoreClient

    root = Path(root)
    call = DurableStoreClient.call
    write_bundle = HiCacheFile._write_bundle_page
    set_file = HiCacheFile._set_file
    replace = os.replace
    active = local()

    async def hold_association(self, method, *args, **kwargs):
        if method == "publish_checkpoint" and args[0].session_id == BEFORE_ASSOCIATION:
            checkpoint = args[1]
            _write_marker(
                root / "before-association.json",
                {
                    "rank": checkpoint.tp_rank,
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "logical_key": checkpoint.prefix_pages[-1].logical_key,
                    "state": [ref.locator for ref in checkpoint.component_refs],
                },
            )
            await asyncio.get_running_loop().create_future()
        return await call(self, method, *args, **kwargs)

    def hold_bundle(self, key, rows):
        target = root / "manifest-target"
        if not target.exists() or key != target.read_text():
            return write_bundle(self, key, rows)
        active.paths = []
        active.remaining = len(rows)
        active.manifest = self._bundle_manifest_path(key)
        try:
            return write_bundle(self, key, rows)
        finally:
            del active.paths, active.remaining, active.manifest

    def hold_after_object(self, key, value):
        saved = set_file(self, key, value)
        if saved and hasattr(active, "remaining"):
            active.paths.append(str(Path(self.file_path) / (key + ".bin")))
            active.remaining -= 1
        return saved

    def hold_manifest_replace(source, destination):
        if os.fspath(destination) == getattr(active, "manifest", None):
            assert active.remaining == 0
            _write_marker(
                root / f"before-manifest-{os.getpid()}.json",
                {
                    "manifest": active.manifest,
                    "staging": os.fspath(source),
                    "objects": active.paths,
                },
            )
            Event().wait()
        return replace(source, destination)

    DurableStoreClient.call = hold_association
    HiCacheFile._write_bundle_page = hold_bundle
    HiCacheFile._set_file = hold_after_object
    os.replace = hold_manifest_replace


def arm_manifest_fault(root, prompt, tenant):
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.utils import get_storage_hash_str

    key = get_storage_hash_str(
        RadixKey(array("q", prompt), cache_salt=tenant), page_size=256
    )[-1]
    (root / "manifest-target").write_text(key)


def manifest_markers(root):
    return [
        json.loads(path.read_text())
        for path in sorted(root.glob("before-manifest-*.json"))
    ]


def association_artifacts(root, state, prefix):
    from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts

    marker = json.loads((root / "before-association.json").read_text())
    artifact_root = FileBoundaryArtifacts(state).root
    paths = [artifact_root / locator for locator in marker["state"]]
    assert paths and all(path.stat().st_size for path in paths), marker
    manifests = [
        path
        for path in prefix.rglob("dsv41b1m_*.json")
        if json.loads(path.read_text())["key"] == marker["logical_key"]
    ]
    assert manifests, marker
    return marker, paths


def verify_unpublished_bundle(markers):
    assert markers
    for marker in markers:
        assert not Path(marker["manifest"]).exists(), marker
        assert marker["objects"] and all(
            Path(path).stat().st_size for path in marker["objects"]
        ), marker
        assert Path(marker["staging"]).stat().st_size, marker


def wait_for_private_collection(paths, read_usage, timeout=20):
    peak = 0
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        peak = max(peak, read_usage()["orphan_bytes"])
        if not any(path.exists() for path in paths):
            return peak
        time.sleep(0.1)
    raise TimeoutError(f"Private checkpoint orphans remain: {paths}")


def reclaim_native_objects(markers, prefix):
    from sglang.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

    paths = {Path(path) for marker in markers for path in marker["objects"]}
    prefix = prefix.resolve()
    if not paths or any(not path.resolve().is_relative_to(prefix) for path in paths):
        raise RuntimeError(
            "Native fault objects must belong to the benchmark's File cache"
        )
    ownership = {
        (path.parent, "__dsv41b1_" + path.stem.rsplit("__dsv41b1_", 1)[1])
        for path in paths
    }
    for directory, suffix in ownership:
        LRUFileEvictor(
            str(directory),
            owned_suffixes=(suffix,),
            tp_rank=0,
            extra_config={"max_size": 1, "min_free_space": 0},
        )
    assert not any(path.exists() for path in paths), paths
    return len(paths)
