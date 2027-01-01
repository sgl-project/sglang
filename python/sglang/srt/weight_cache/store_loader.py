# SPDX-License-Identifier: Apache-2.0
"""The snapshot store as a snapshot source (#50943 B4).

``--load-format snapshot_store`` with ``--model-loader-extra-config``:

    store                 the store's root directory, shared by the ranks and nodes
    publish               on a miss, publish what the checkpoint load gave
                          (default true)
    fallback_load_format  the checkpoint format of that load (default auto)
    store_threads         files read or written at once per rank (default 8)
    store_wait_s          how long a reader waits for an owner that announced it
                          is publishing, instead of loading the checkpoint as
                          well (default 0: it does not wait)

An engine looks its LoadSpec up in the store. On a hit every rank installs its
snapshot (no post-processing) and validates it. On a miss every rank loads the
checkpoint, and an engine that publishes exports and writes its snapshot
before its first forward pass; the store then holds a copy, so the engine's
weights stay its own.

A store outlives the checkpoint it was published from, so it serves only
checkpoints whose identity cannot move: a local directory, or a revision pinned
to a 40-hex commit SHA. A model named by a branch loads from the checkpoint.

A store written by ``presharded``, ``sharded_state`` or ``remote`` is another
format and keeps its own loader.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
import time
from typing import TYPE_CHECKING, Optional, Union

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat

from .schema import LoadSpec, SnapshotManifest
from .snapshot_loader import (
    Found,
    Pending,
    SnapshotLoader,
    _group_tag,
    _shares_marker,
)
from .store import (
    SOURCE_FORMAT,
    StoreTransport,
    commit_version,
    committed,
    manifest_key,
    open_store,
    owner_name,
    publishing_prefix,
    publishing_until,
    read_manifest,
    revoke,
    store_location,
    write_manifest,
)
from .transport import WeightTransport

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)

# How long an owner holds its place before readers stop waiting for it: a
# crashed owner must not keep them from loading.
_PUBLISHING_HOLD_S = 3600.0
_HEX40 = re.compile(r"[0-9a-f]{40}\Z")
_PINNED_SUFFIX = re.compile(r"@[0-9a-f]{40}\Z")
# 16-hex namespace matching store.py's collect_garbage() directory scan.
STORE_NAMESPACE = hashlib.sha256(f"store-v{SOURCE_FORMAT}".encode()).hexdigest()[:16]


class StoreSnapshotLoader(SnapshotLoader):
    """A snapshot store on a shared directory or an object store (S3, GCS,
    Azure Blob, Redis) as a snapshot source."""

    def __init__(self, load_config: LoadConfig):
        from .config import _SNAPSHOT_CHECKPOINT_FORMATS

        extra = dict(load_config.model_loader_extra_config or {})
        root = extra.pop("store", None)
        if not root:
            raise ValueError(
                "--load-format snapshot_store needs the store's location (a "
                "directory, s3://, gs://, az:// or redis://): "
                '--model-loader-extra-config \'{"store": "/shared/snapshots"}\''
            )
        publish = extra.pop("publish", True)
        if not isinstance(publish, bool):  # "false" in quotes is not false
            raise ValueError(
                f'"publish" in --model-loader-extra-config is true or false, '
                f"not {publish!r}"
            )
        self._threads = int(extra.pop("store_threads", 8))
        wait = float(extra.pop("store_wait_s", 0.0))
        fallback = LoadFormat(extra.pop("fallback_load_format", LoadFormat.AUTO))
        if fallback not in _SNAPSHOT_CHECKPOINT_FORMATS:
            raise ValueError(
                f"fallback_load_format {fallback.value!r} is not a checkpoint format "
                f"a snapshot can stand for"
            )
        super().__init__(
            dataclasses.replace(
                load_config,
                model_loader_extra_config=extra,
                fallback_load_format=fallback,
            ),
            owner=publish,
            max_pending_wait=max(wait, 0.0),
        )
        self._waits = wait > 0
        self._store = open_store(store_location(root, STORE_NAMESPACE))
        self._group_tag: Optional[str] = None
        self._place: Optional[str] = None
        self._ranks = 1
        self._should_publish = False

    def download_model(self, model_config: "ModelConfig") -> None:
        pass  # a checkpoint load downloads through its own loader

    @staticmethod
    def _is_pinned(spec: LoadSpec) -> bool:
        """A store outlives a branch: it serves a local directory (non-empty
        weight_files) or a repository revision pinned to a 40-hex commit SHA
        (JSON ``[path, revision]`` from ``path_checkpoint_id()`` or ``@<sha>``)."""
        if spec.weight_files:
            return True
        if _PINNED_SUFFIX.search(spec.checkpoint_id):
            return True
        try:
            parsed = json.loads(spec.checkpoint_id)
        except (ValueError, TypeError):
            return False
        return (
            isinstance(parsed, list)
            and len(parsed) == 2
            and isinstance(parsed[1], str)
            and bool(_HEX40.fullmatch(parsed[1]))
        )

    # ----------------------------------------------------------------- reader
    def _read_committed_version(
        self, *, spec: LoadSpec, shared_marker: bool
    ) -> Optional[str]:
        if not self._is_pinned(spec):
            return None
        return super()._read_committed_version(spec=spec, shared_marker=shared_marker)

    def _read_marker(self, *, group_tag: str) -> Optional[Union[str, Pending]]:
        self._group_tag = group_tag
        commit = committed(self._store, group_tag)
        if commit is None and self._waits:
            until = publishing_until(self._store, group_tag)
            # An owner commits before it gives up its place: look once more.
            commit = committed(self._store, group_tag)
            if commit is None and until is not None:
                return Pending(retry_after=min(5.0, max(until - time.time(), 0.1)))
        return None if commit is None else commit.version

    def _find(
        self, *, tag: str, version: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        commit = (
            committed(self._store, self._group_tag)
            if self._group_tag is not None
            else None
        )
        if commit is None or commit.version != version:
            return None
        try:
            manifest = read_manifest(self._store, commit, tag)
        except RuntimeError as e:
            # If a concurrent discard revoked/removed the version between reading
            # the commit marker and reading the manifest, return None so all ranks
            # fall back to raw loading together.
            if "is missing" in str(e):
                cur = (
                    committed(self._store, self._group_tag)
                    if self._group_tag is not None
                    else None
                )
                if cur is None or cur.version != version:
                    return None
            raise
        return Found(manifest, StoreTransport(self._store, threads=self._threads))

    def _negotiate_version(self, *, model_config, device_config, group):
        spec, raw_only, version = super()._negotiate_version(
            model_config=model_config, device_config=device_config, group=group
        )
        self._group_tag = _group_tag(spec, shared=_shares_marker(group))
        self._ranks = 1 if group is None else group.world_size
        if raw_only is None and not self._is_pinned(spec):
            raw_only = (
                "a snapshot store outlives a branch: it serves a local checkpoint "
                "directory or a revision pinned to a commit"
            )
            version = None
        # Collective decision shared identically by every rank: never gated on a
        # rank-local export error, because publish_snapshot() syncs export errors.
        self._should_publish = bool(
            raw_only is None and version is None and self._owner
        )
        if self._should_publish and (group is None or group.rank_in_group == 0):
            self._hold_place()
        return spec, raw_only, version

    # ------------------------------------------------------------------ owner
    def load_model(self, *, model_config: "ModelConfig", device_config: DeviceConfig):
        self._should_publish = False
        try:
            model = super().load_model(
                model_config=model_config, device_config=device_config
            )
            if self._should_publish and self._pending_publish is not None:
                try:
                    self.publish_snapshot()
                except Exception:
                    # The raw model is already loaded; a publish failure (such as
                    # another engine committing concurrently) leaves it serving.
                    logger.warning(
                        "[weight_cache] Snapshot store publish failed; serving raw model",
                        exc_info=True,
                    )
            return model
        finally:
            self._should_publish = False
            self._give_up_place()

    def _make_transport(self) -> WeightTransport:
        return StoreTransport(self._store, threads=self._threads)

    def publish_snapshot(self) -> Optional[SnapshotManifest]:
        try:
            return super().publish_snapshot()
        finally:
            self._give_up_place()

    def close(self) -> None:
        self._give_up_place()
        super().close()

    def _hold_place(self) -> None:
        self._give_up_place()
        if self._group_tag is None:
            return
        place = f"{publishing_prefix(self._group_tag)}/{owner_name()}"
        try:
            self._store.write(place, str(time.time() + _PUBLISHING_HOLD_S).encode())
            self._place = place
        except Exception:
            logger.warning(
                "[weight_cache] Cannot write to the snapshot store", exc_info=True
            )

    def _give_up_place(self) -> None:
        place, self._place = getattr(self, "_place", None), None
        if place is not None:
            try:
                self._store.delete(place)
            except Exception as e:
                logger.warning(
                    "[weight_cache] Could not remove %s from the snapshot store: %s",
                    place,
                    type(e).__name__,
                )

    def _stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        write_manifest(self._store, tag, manifest)

    def _announce(self, *, group_tag: str, version: str) -> None:
        commit_version(self._store, group_tag, version, self._ranks)

    def _discard(self, *, tag: str, group_tag: str, version: str) -> None:
        revoke(self._store, group_tag, version)
        self._store.delete(manifest_key(version, tag))
