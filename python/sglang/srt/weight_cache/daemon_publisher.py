# SPDX-License-Identifier: Apache-2.0
"""Owner-side publication for local snapshots and named-tensor IPC."""

from __future__ import annotations

import gc
import logging
import os
import socket
from typing import Any

import msgspec
import torch

from sglang.srt.platforms import current_platform

from .config import check_export_placement, supports_vmm_snapshot
from .protocol import MAX_MSG_SIZE
from .schema import LoadSpec
from .snapshot_loader import SnapshotPublisher
from .transport import (
    VMM_FD_BACKEND,
    VmmFdTransportBackend,
    VmmWeightStorage,
    WeightCacheTransportBackend,
    create_daemon_transport_backend,
)
from .vmm_transport import VmmTransport

logger = logging.getLogger(__name__)


def create_daemon_publisher(
    *, transport_name: str, device_id: int, spec: LoadSpec, load_format: str
) -> DaemonPublisher:
    if transport_name == VMM_FD_BACKEND and supports_vmm_snapshot(spec, load_format):
        return LocalDaemonPublisher.for_device(device_id)
    return NamedTensorPublisher(
        create_daemon_transport_backend(transport_name, device_id)
    )


def _release_vmm_model(publisher: DaemonPublisher) -> None:
    # Packing consumes detached aliases. Drop all other owners before copying
    # so each original storage can be reclaimed as its allocation is packed.
    from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT

    if hasattr(publisher.model, "release_moe_layer_registry"):
        publisher.model.release_moe_layer_registry()
    publisher.model = None
    _ROPE_DICT.clear()
    gc.collect()


class LocalDaemonPublisher(SnapshotPublisher):
    """Keep a single staged manifest and its serving transport until shutdown."""

    backend_name = VMM_FD_BACKEND

    @classmethod
    def for_device(cls, device_id: int) -> LocalDaemonPublisher:
        return cls(VmmTransport(VmmWeightStorage.for_export(device_id)))

    def __init__(self, transport: VmmTransport):
        self.transport = transport
        self.model: torch.nn.Module | None = None
        self.encoded_manifest: bytes | None = None
        self.spec_digest: str | None = None

    def get_export_transport(self) -> VmmTransport:
        # SnapshotLoader includes preparation failures in the publication vote.
        if self.model is not None:
            current_platform.synchronize()
            _release_vmm_model(self)
        return self.transport

    def stage(self, *, tag, manifest):
        encoded = msgspec.msgpack.encode(manifest)
        # Leave room for the config and message framing.
        if len(encoded) > MAX_MSG_SIZE - (1 << 20):
            raise ValueError("Snapshot manifest exceeds the daemon message limit")
        self.encoded_manifest = encoded
        self.spec_digest = manifest.spec_digest

    def commit(self, *, group_tag, version):
        # The launcher exposes the socket only after all ranks have staged
        # their manifests and released NCCL.
        pass

    def discard(self, *, tag, group_tag, version):
        self.encoded_manifest = None
        self.spec_digest = None

    def send_snapshot(self, conn: socket.socket) -> None:
        self.transport.send(conn)

    def close(self) -> None:
        self.model = None
        self.transport.close()


class NamedTensorPublisher:
    """Serve the post-processed state dict and non-persistent buffers over IPC."""

    def __init__(self, backend: WeightCacheTransportBackend):
        self._backend = backend
        # Torch IPC clients depend on the original model for their entire lifetime.
        self.model: torch.nn.Module | None = None
        self.state_entries: dict[str, dict[str, Any]] = {}
        self.preloaded_weights_bytes = 0

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def publish(self, *, spec: LoadSpec, gpu_id: int, memory_before_load: int) -> None:
        check_export_placement(spec)
        # Readers can map the weights immediately after publication.
        current_platform.synchronize()
        current_platform.empty_cache()
        self.preloaded_weights_bytes = max(
            0, torch.cuda.memory_reserved(gpu_id) - memory_before_load
        )
        self.export_state(
            preserve_aiter_shuffle=(
                isinstance(self._backend, VmmFdTransportBackend)
                and current_platform.is_rocm()
                and not spec.quant_method
            )
        )
        if isinstance(self._backend, VmmFdTransportBackend):
            # The caching allocator excludes VMM allocations but may still
            # hold originals that were referenced elsewhere.
            current_platform.empty_cache()
            self.preloaded_weights_bytes = (
                max(0, torch.cuda.memory_reserved(gpu_id) - memory_before_load)
                + self._backend.exported_bytes
            )
        logger.info(
            "[WeightCacheDaemon gpu=%d] Exported %d tensors via %s, "
            "preloaded_weights_bytes=%d",
            gpu_id,
            len(self.state_entries),
            self.backend_name,
            self.preloaded_weights_bytes,
        )

    def export_state(self, *, preserve_aiter_shuffle: bool = False) -> None:
        assert self.model is not None
        # state_dict emits every name of a tied parameter.
        param_flags = {
            name: (
                preserve_aiter_shuffle
                and name.rsplit(".", 1)[-1] in ("w13_weight", "w2_weight")
                and getattr(param, "is_shuffled", False) is True
            )
            for name, param in self.model.named_parameters(remove_duplicate=False)
        }
        # Leave no tensor references outside the mapping consumed by VMM.
        state_tensors = {
            name: (tensor.data, name in param_flags)
            for name, tensor in self.model.state_dict().items()
        }
        state_tensors.update(
            (name, (buf.data, False))
            for name, buf in self.model.named_buffers()
            if name not in state_tensors
        )

        if isinstance(self._backend, VmmFdTransportBackend):
            _release_vmm_model(self)
        self.state_entries = self._backend.prepare_export(state_tensors)
        if preserve_aiter_shuffle:
            for name, entry in self.state_entries.items():
                if param_flags.get(name):
                    entry["aiter_shuffled"] = True

    def send_state(self, conn: socket.socket, *, config: dict) -> None:
        self._backend.send_fetch_state_response(
            conn,
            config=config,
            entries=self.state_entries,
            pid=os.getpid(),
            preloaded_weights_bytes=self.preloaded_weights_bytes,
        )

    def close(self) -> None:
        self.model = None
        self.state_entries.clear()
        self._backend.close()


DaemonPublisher = LocalDaemonPublisher | NamedTensorPublisher
