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
checkpoints whose identity cannot move: a local directory, a revision pinned
to a commit, or a Hugging Face Hub repo whose local cache resolves to a
40-character commit SHA (config.path_checkpoint_id). An uncached repo named by
a moving branch loads from the checkpoint.

A store written by ``presharded``, ``sharded_state`` or ``remote`` is another
format and keeps its own loader.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from torch import nn

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat

from .protocol import post_load_packings
from .schema import LoadSpec, SnapshotManifest
from .snapshot_loader import (
    SNAPSHOT_POLICY_DIGEST,
    Found,
    Pending,
    SnapshotLoader,
    _group_tag,
)
from .store import (
    StoreTransport,
    commit_version,
    committed,
    manifest_key,
    owner_name,
    publishing_prefix,
    publishing_until,
    open_store,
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
_PINNED_REVISION = re.compile(r"@[0-9a-f]{40}\Z")


class StoreSnapshotLoader(SnapshotLoader):
    """A snapshot store on a shared directory or an object store (S3, GCS,
    Azure Blob, Redis) as a snapshot source."""

    def __init__(self, load_config: LoadConfig):
        from sglang.srt.model_loader.loader import _SNAPSHOT_CHECKPOINT_FORMATS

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
        # The caller's config is left as it is: what the store does not read
        # configures the checkpoint load.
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
        # One namespace per snapshot policy: a reader never sees a snapshot
        # published under another one.
        self._store = open_store(
            store_location(root, SNAPSHOT_POLICY_DIGEST.hex()[:16])
        )
        self._group_tag: Optional[str] = None  # of the last lookup
        self._place: Optional[str] = None  # this owner's publishing key
        self._ranks = 1  # of the publication in progress

    def download_model(self, model_config: "ModelConfig") -> None:
        pass  # a checkpoint load downloads through its own loader

    def _source_refusal(self, *, spec: LoadSpec) -> Optional[str]:
        # No local directory was read (weight_files is empty or a Hub format tag),
        # so the checkpoint is named by a repository: it must be pinned to a commit.
        is_local = bool(spec.weight_files) and not spec.weight_files.startswith("hub:")
        if not is_local and not _PINNED_REVISION.search(spec.checkpoint_id):
            return (
                "a snapshot store outlives a branch: it serves a local checkpoint "
                "directory or a revision pinned to a commit"
            )
        return None

    # ----------------------------------------------------------------- reader
    def _find(
        self, *, tag: str, group_tag: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        commit = committed(self._store, group_tag)
        if commit is None and self._waits:
            until = publishing_until(self._store, group_tag)
            # An owner commits before it gives up its place: look once more.
            commit = committed(self._store, group_tag)
            if commit is None and until is not None:
                return Pending(retry_after=min(5.0, max(until - time.time(), 0.1)))
        if commit is None:
            return None
        manifest = read_manifest(self._store, commit, tag)
        return Found(manifest, StoreTransport(self._store, threads=self._threads))

    def lookup(self, *, spec, device_config, shared_marker: bool = True):
        self._group_tag = _group_tag(spec, shared=shared_marker)
        return super().lookup(
            spec=spec, device_config=device_config, shared_marker=shared_marker
        )

    def _preflight(
        self, *, model_config: "ModelConfig", manifest: SnapshotManifest
    ) -> None:
        super()._preflight(model_config=model_config, manifest=manifest)
        # The kernels that re-lay weights out at load time must be the owner's:
        # an installed weight is in the owner's layout.
        skeleton, _ = self._prepared_snapshot
        theirs = manifest.source.get("packings")
        if not isinstance(theirs, dict):
            raise RuntimeError("[weight_cache] The store's snapshot names no packings")
        mine = post_load_packings(skeleton)
        differ = sorted(
            name
            for name in mine.keys() | theirs.keys()
            if mine.get(name) != theirs.get(name)
        )
        if differ:
            raise RuntimeError(
                f"[weight_cache] This engine's kernels lay out {len(differ)} "
                f"weight(s) other than the snapshot's owner did, e.g. {differ[:5]}: "
                f"the snapshot was published with other kernel settings."
            )

    # ------------------------------------------------------------------ owner
    def load_model(
        self, *, model_config: "ModelConfig", device_config: DeviceConfig
    ) -> nn.Module:
        # The ranks agreed on a miss: this engine loads the checkpoint and, if
        # it publishes, its leader says so to readers that wait (store_wait_s).
        # After the lookup vote, so that no rank of this engine waits for it.
        group, manifest = self._prepared_group, self._manifest
        if (
            self._ready_for_load
            and manifest is None
            and self._owner
            and self._publish_rejection is None
            and (group is None or group.rank_in_group == 0)
        ):
            self._hold_place()
        tic = time.perf_counter()
        model = super().load_model(
            model_config=model_config, device_config=device_config
        )
        if manifest is not None:
            logger.info(
                "[weight_cache] Installed the store's snapshot (version=%s, "
                "origin=%s), total=%.2fs",
                manifest.version[:12],
                self.origin.value,
                time.perf_counter() - tic,
            )
        return model

    def owner_transport(self, *, model: nn.Module) -> Optional[WeightTransport]:
        def extra() -> Dict[str, Any]:
            return {"packings": post_load_packings(model)}

        return StoreTransport(self._store, threads=self._threads, extra_source=extra)

    def publish_snapshot(self, *, exported, transport, group):
        self._ranks = 1 if group is None else group.world_size
        try:
            return super().publish_snapshot(
                exported=exported, transport=transport, group=group
            )
        finally:
            self._give_up_place()

    def skip_publication(self) -> None:
        self._give_up_place()

    def close(self) -> None:
        self._give_up_place()
        super().close()

    def _hold_place(self) -> None:
        self._give_up_place()
        if self._group_tag is None:
            return
        place = f"{publishing_prefix(self._group_tag)}/{owner_name()}"
        # The place is a courtesy to readers that wait, written on one rank
        # before the load's vote: whatever goes wrong here must not keep this
        # rank from that vote. A store this engine cannot write fails the
        # publication later, on every rank.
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
                # A courtesy to other owners, which the marker's deadline also
                # ends: it does not undo a publication, or fail one.
                logger.warning(
                    "[weight_cache] Could not remove %s from the snapshot store: %s",
                    place,
                    type(e).__name__,
                )

    def _stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        write_manifest(self._store, tag, manifest)

    def _announce(self, *, tag: str, version: str) -> None:
        # Every rank staged its manifest (they voted): the commit names each
        # distinct shard tag (replicated drafts share one tag across ranks).
        expected = getattr(self, "_published_tags", None) or self._ranks
        commit_version(self._store, tag, version, expected)

    def _retract(self, *, tag: str, version: str) -> None:
        revoke(self._store, tag, version)

    def _withdraw(self, *, tag: str, manifest: SnapshotManifest) -> None:
        self._store.delete(manifest_key(manifest.version, tag))
