# SPDX-License-Identifier: Apache-2.0
"""Select the transport independently of remote-instance snapshot discovery."""

from __future__ import annotations

from collections.abc import Callable

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
)


def create_peer_transport(
    config: LoadConfig, *, check_version: Callable[[], None] | None = None
):
    backend = config.remote_instance_weight_loader_backend
    if backend == RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE:
        from .mooncake_transport import MooncakeTransport

        engine = config.remote_instance_weight_loader_transfer_engine
        if engine is None:
            raise RuntimeError("Peer snapshot requires a Mooncake transfer engine")
        return MooncakeTransport(
            engine,
            session_id=config.remote_instance_weight_loader_transfer_engine_session_id,
            check_version=check_version,
        )
    if backend == RemoteInstanceWeightLoaderBackend.NIXL:
        from .nixl_transport import NixlTransport

        return NixlTransport(check_version=check_version)
    raise ValueError(f"Unsupported remote snapshot backend {backend!r}")
