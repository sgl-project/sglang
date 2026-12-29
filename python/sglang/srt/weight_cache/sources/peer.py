# SPDX-License-Identifier: Apache-2.0
"""Read and publish post-processed Qwen3 weights through an R-Fork seed."""

from __future__ import annotations

import logging

import msgspec
import requests

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.runtime_context import get_resources, get_serving
from sglang.srt.utils.auth import bearer_auth_headers
from sglang.srt.utils.network import NetworkAddress

from ..config import build_load_spec, qwen3_snapshot_support
from ..coordinator import sync_result
from ..mooncake_transport import MooncakeTransport
from ..schema import SnapshotManifest
from ..snapshot_loader import (
    SnapshotLookupResult,
    SnapshotPublisher,
    SnapshotSource,
    WeightSnapshotLoader,
    _group_tag,
)
from ..utils import resolve_load_group

logger = logging.getLogger(__name__)


def _read(url: str, *, tag: str, version: str | None = None) -> bytes:
    serving = get_serving()
    response = requests.get(
        url,
        params={"tag": tag, "version": version},
        timeout=10,
        allow_redirects=False,
        headers=bearer_auth_headers(serving.admin_api_key or serving.api_key),
    )
    response.raise_for_status()
    if response.status_code != 200:
        raise RuntimeError(f"Unexpected peer response {response.status_code}")
    return response.content


class PeerSource(SnapshotSource):
    """Read the rank selected by LoadSpec digest from one versioned seed."""

    def __init__(self, load_config: LoadConfig, *, required: bool = False):
        self._config = load_config
        self._required = required

    def discover_publication(
        self, *, model_config, device_config, get_spec, collective
    ):
        spec = get_spec()
        reason = qwen3_snapshot_support(spec)
        if reason is not None:
            if self._required:
                raise ValueError(reason)
            return None
        if self._config.remote_instance_weight_loader_transfer_engine is None:
            raise RuntimeError("Peer snapshot requires a Mooncake transfer engine")
        seed = NetworkAddress(
            self._config.remote_instance_weight_loader_seed_instance_ip,
            self._config.remote_instance_weight_loader_seed_instance_service_port,
        )
        serving = get_serving()
        # Never send a serving credential over plaintext to another host.
        tls = serving.ssl_certfile and serving.ssl_port is None
        if serving.admin_api_key or serving.api_key:
            tls = tls or seed.host not in ("127.0.0.1", "::1", "localhost")
        scheme = "https" if tls else "http"
        self._url = f"{seed.to_url(scheme)}/remote_instance_snapshot"
        self._group_tag = _group_tag(spec, shared=collective)
        return msgspec.msgpack.encode((self._url, self._required))

    def get_committed_version(self, *, group_tag):
        data = _read(self._url, tag=group_tag)
        return msgspec.msgpack.decode(data, type=str | None)

    def lookup(self, *, tag, version, device_config):
        data = _read(self._url, tag=tag, version=version)
        manifest = msgspec.msgpack.decode(data, type=SnapshotManifest | None)
        if manifest is None:
            return None
        MooncakeTransport.check_manifest(manifest, device_config.device)

        def check_version():
            if self.get_committed_version(group_tag=self._group_tag) != version:
                raise RuntimeError("Peer snapshot changed before transfer")

        return SnapshotLookupResult(
            manifest,
            MooncakeTransport(
                self._config.remote_instance_weight_loader_transfer_engine,
                check_version=check_version,
            ),
        )

    def validate_fallback(self, *, spec, device_config):
        if self._required:
            raise RuntimeError("Seed has no compatible Qwen3 snapshot for this load")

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
        self._revoked = False

    def get_export_transport(self):
        if self._config.remote_instance_weight_loader_transfer_engine is None:
            raise RuntimeError("Peer snapshot requires a Mooncake transfer engine")
        if self._transport is not None:
            raise RuntimeError("A peer seed publishes only once at startup")
        self._transport = MooncakeTransport(
            self._config.remote_instance_weight_loader_transfer_engine,
            session_id=self._config.remote_instance_weight_loader_transfer_engine_session_id,
        )
        return self._transport

    def stage(self, *, tag, manifest):
        if self._manifest is not None or self._revoked or tag != manifest.spec_digest:
            raise RuntimeError("Invalid peer snapshot stage")
        self._manifest = manifest

    def commit(self, *, group_tag, version):
        if self._manifest is None or self._manifest.version != version:
            raise RuntimeError("No matching peer snapshot to commit")
        self._marker = (group_tag, version)

    def discard(self, *, tag, group_tag, version):
        if self._manifest is None or self._manifest.version == version:
            self._revoked = True
            self._manifest = self._marker = None

    def startup_shard(self):
        if self._manifest is None:
            raise RuntimeError("Missing peer snapshot shard")
        return self._marker, self._manifest


def create_peer_seed_loader(*, load_config, model_config, device_config):
    with sync_result(group=resolve_load_group(load_config.load_group)):
        publisher = PeerPublisher(load_config)
        spec = build_load_spec(
            model_config,
            checkpoint_id=publisher.checkpoint_id(model_config),
            device=device_config.device,
            draft_model_idx=load_config.draft_model_idx,
        )
        reason = qwen3_snapshot_support(spec)
        if reason is not None:
            raise ValueError(reason)
    return WeightSnapshotLoader(load_config, publisher=publisher, spec=spec)
