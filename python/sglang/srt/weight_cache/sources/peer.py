# SPDX-License-Identifier: Apache-2.0
"""Read and publish post-processed weights through an R-Fork seed."""

from __future__ import annotations

import logging

import msgspec
import requests

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    read_seed_metadata,
    remote_instance_seed_url,
)
from sglang.srt.runtime_context import get_resources

from ..config import peer_snapshot_support
from ..schema import SnapshotManifest
from ..snapshot_loader import (
    SnapshotLookupResult,
    SnapshotPublisher,
    SnapshotSource,
    _group_tag,
)
from ..transports.factory import create_peer_transport

logger = logging.getLogger(__name__)


class PeerSource(SnapshotSource):
    """Read the rank selected by LoadSpec digest from one versioned seed."""

    def __init__(
        self,
        load_config: LoadConfig,
        *,
        required: bool = False,
        allow_legacy: bool = False,
    ):
        self._config = load_config
        self._required = required
        self._allow_legacy = allow_legacy

    def discover_publication(
        self, *, model_config, device_config, get_spec, collective
    ):
        self._legacy = False
        backend = self._config.remote_instance_weight_loader_backend
        self._url = f"{remote_instance_seed_url(self._config)}/remote_instance_snapshot"
        try:
            data = read_seed_metadata(self._url)
        except requests.HTTPError as exc:
            if exc.response.status_code != 404:
                raise
            self._legacy = self._allow_legacy
            return None
        advertised, self._version = msgspec.msgpack.decode(data, type=tuple[str, str])
        if advertised != backend:
            raise ValueError(f"Seed uses {advertised}, requested {backend}")
        spec = get_spec()
        reason = peer_snapshot_support(spec)
        if reason is not None:
            if self._required:
                raise ValueError(reason)
            return None
        self._group_tag = _group_tag(spec, shared=collective)
        return msgspec.msgpack.encode(
            (self._url, backend, self._version, self._required)
        )

    def get_committed_version(self, *, group_tag):
        version = msgspec.msgpack.decode(
            read_seed_metadata(self._url, tag=group_tag), type=str | None
        )
        if version is not None and version != self._version:
            raise RuntimeError("Peer snapshot changed after discovery")
        return version

    def lookup(self, *, tag, version, device_config):
        data = read_seed_metadata(self._url, tag=tag, version=version)
        manifest = msgspec.msgpack.decode(data, type=SnapshotManifest | None)
        if manifest is None:
            return None

        def check_version():
            if self.get_committed_version(group_tag=self._group_tag) != version:
                raise RuntimeError("Peer snapshot changed before transfer")

        transport = create_peer_transport(self._config, check_version=check_version)
        transport.check_manifest(manifest, device_config.device)
        return SnapshotLookupResult(manifest, transport)

    def validate_fallback(self, *, spec, device_config):
        if self._required and not self._legacy:
            raise RuntimeError("Seed has no compatible snapshot for this load")

    def on_loaded(self, *, manifest):
        get_resources().peer_snapshot_version = manifest.version
        logger.info("Loaded model from peer snapshot %s", manifest.version)


class PeerPublisher(SnapshotPublisher):
    """Keep the seed's registered storage alive throughout serving."""

    def __init__(self, load_config: LoadConfig):
        self._config = load_config
        self._transport = None
        self._manifest = None
        self._marker = None

    def get_export_transport(self):
        if self._transport is not None:
            raise RuntimeError("A peer seed publishes only once at startup")
        self._transport = create_peer_transport(self._config)
        return self._transport

    def stage(self, *, tag, manifest):
        self._manifest = manifest

    def commit(self, *, group_tag, version):
        if self._manifest is None or self._manifest.version != version:
            raise RuntimeError("No matching peer snapshot to commit")
        self._marker = (group_tag, version)

    def discard(self, *, tag, group_tag, version):
        if self._manifest is not None and self._manifest.version == version:
            self._manifest = self._marker = None

    def startup_shard(self):
        if self._manifest is None:
            raise RuntimeError("Missing peer snapshot shard")
        return (
            self._config.remote_instance_weight_loader_backend,
            self._marker,
            self._manifest,
        )


class PeerRegistry(msgspec.Struct, frozen=True):
    """Read-only registry assembled from the seed schedulers' startup messages."""

    backend: str
    group_tag: str
    version: str
    shards: dict[str, bytes]

    @classmethod
    def from_shards(cls, shards, *, tp_size: int) -> PeerRegistry:
        # Only the leader commits, and only after all ranks have staged.
        backends = {backend for backend, _, _ in shards}
        if len(backends) != 1:
            raise ValueError("Peer ranks disagree on the transport backend")
        markers = [marker for _, marker, _ in shards if marker is not None]
        if len(markers) != 1:
            raise ValueError("Expected exactly one peer snapshot commit")
        group_tag, version = markers[0]
        manifests = {
            m.spec_digest: msgspec.msgpack.encode(m)
            for _, _, m in shards
            if m.version == version
        }
        if len(shards) != tp_size or len(manifests) != tp_size:
            raise ValueError("Incomplete or inconsistent peer snapshot")
        return cls(backends.pop(), group_tag, version, manifests)

    def lookup(self, *, tag: str | None, version: str | None) -> bytes:
        if tag is None and version is None:
            return msgspec.msgpack.encode((self.backend, self.version))
        if version is None:
            return msgspec.msgpack.encode(
                self.version if tag == self.group_tag else None
            )
        if version != self.version:
            raise ValueError("Seed snapshot version changed")
        return self.shards.get(tag, msgspec.msgpack.encode(None))
