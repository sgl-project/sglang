from __future__ import annotations

import base64
import os
from collections.abc import Sequence
from uuid import uuid4

import torch
from mori import io

from sglang.srt.mem_cache.storage.supernode.transport import (
    PeerTransport,
    _prepare_peer_copy,
)


class MoriPeerTransport(PeerTransport):
    """Peer KV reads over MoRI-IO XGMI or FABRIC."""

    def __init__(self, fabric: bool):
        self.fabric = fabric
        self.engine = io.IOEngine(uuid4().hex, io.IOEngineConfig())
        if fabric:
            self.engine.create_backend(
                io.BackendType.FABRIC, io.FabricBackendConfig(num_streams=1)
            )
        else:
            self.engine.create_backend(
                io.BackendType.XGMI, io.XgmiBackendConfig(num_streams=1)
            )
        self.engine_desc = base64.b64encode(
            self.engine.get_engine_desc().pack()
        ).decode()
        self.exports: dict[int, io.MemoryDesc] = {}
        self.remote_engines: dict[str, io.EngineDesc] = {}
        self.imports: dict[str, io.MemoryDesc] = {}

    def validate_endpoints(self, endpoints: Sequence[str]) -> None:
        if not self.fabric and any(not os.path.isabs(ep) for ep in endpoints):
            raise ValueError("MoRI XGMI requires Unix socket endpoints")

    def export(self, tensor: torch.Tensor) -> tuple[str, str, int]:
        address = tensor.data_ptr()
        if address not in self.exports:
            memory = self.engine.register_torch_tensor(tensor)
            if self.fabric:
                if not memory.fabric_handle:
                    raise RuntimeError(
                        f"MoRI FABRIC export failed: {memory.fabric_reason}"
                    )
            elif not any(memory.ipc_handle):
                raise RuntimeError("MoRI XGMI export failed to obtain a HIP IPC handle")
            self.exports[address] = memory
        memory = self.exports[address]
        return self.engine_desc, base64.b64encode(memory.pack()).decode(), tensor.nbytes

    def _import_memory(
        self, engine_desc: str, memory_desc: str, limit: int
    ) -> io.MemoryDesc:
        if engine_desc not in self.remote_engines:
            engine = io.EngineDesc.unpack(base64.b64decode(engine_desc, validate=True))
            self.engine.register_remote_engine(engine)
            self.remote_engines[engine_desc] = engine
        if memory_desc not in self.imports:
            self.imports[memory_desc] = io.MemoryDesc.unpack(
                base64.b64decode(memory_desc, validate=True)
            )
        memory = self.imports[memory_desc]
        if (
            memory.engine_key != self.remote_engines[engine_desc].key
            or memory.size != limit
        ):
            raise ValueError("Inconsistent MoRI peer memory descriptor")
        return memory

    def copy(self, source_rows, target_rows, entry, buffers, stream) -> int:
        runs, pairs = _prepare_peer_copy(source_rows, target_rows, entry, buffers)
        if not pairs:
            return 0

        local, remote = [], []
        local_offsets, remote_offsets, sizes = [], [], []
        for (target_base, stride, row_size), descriptor in pairs:
            local.append(self.exports[target_base])
            remote.append(self._import_memory(*descriptor))
            local_offsets.append([target * stride for _, target, _ in runs])
            remote_offsets.append([source * stride for source, _, _ in runs])
            sizes.append([count * row_size for _, _, count in runs])

        uids = [self.engine.allocate_transfer_uid() for _ in pairs]
        statuses = self.engine.batch_read(
            local, local_offsets, remote, remote_offsets, sizes, uids
        )
        # MoRI copies on its own streams, which the caller's stream cannot fence.
        result = self.engine.wait_all(statuses, -1)
        if result != io.StatusCode.SUCCESS:
            reason = next((s.Message() for s in statuses if s.Failed()), str(result))
            raise RuntimeError(f"MoRI peer read failed: {reason}")
        return sum(map(sum, sizes))

    def close(self) -> None:
        # PeerTier reuses the local exports after a peer restart.
        for engine in self.remote_engines.values():
            self.engine.deregister_remote_engine(engine)
        self.remote_engines.clear()
        self.imports.clear()
