"""Byte transports between a prefill rank's memory and a lender's memory."""

from __future__ import annotations

import os
import threading
from typing import Optional, Sequence


class VictimTransport:
    """Moves bytes between registered local memory and a lender session.

    write and read return 0 on success and a non-zero code on any failure.
    """

    name = "base"
    device: Optional[str] = None

    def register(self, ptr: int, size: int) -> None:
        raise NotImplementedError

    def write(
        self,
        session: str,
        local_ptrs: Sequence[int],
        remote_ptrs: Sequence[int],
        sizes: Sequence[int],
    ) -> int:
        raise NotImplementedError

    def read(
        self,
        session: str,
        local_ptrs: Sequence[int],
        remote_ptrs: Sequence[int],
        sizes: Sequence[int],
    ) -> int:
        raise NotImplementedError


_ENGINE_INIT_LOCK = threading.Lock()


class MooncakeVictimTransport(VictimTransport):
    """One Mooncake TransferEngine on one RDMA device,
    rail-matched to the lenders' engine on the same device."""

    name = "mooncake-rdma"

    def __init__(self, local_ip: str, device: str):
        from mooncake.engine import TransferEngine

        # Host DRAM cannot use Mooncake's NVLink transport,
        # which MC_FORCE_MNNVL=1 (set for the P->D KV path) would select.
        # The engine picks its transport in initialize(),
        # so the variable is hidden for that call only, under a lock,
        # and restored at once.
        with _ENGINE_INIT_LOCK:
            saved = os.environ.pop("MC_FORCE_MNNVL", None)
            had_auto_disc = "MC_MS_AUTO_DISC" in os.environ
            os.environ.setdefault("MC_MS_AUTO_DISC", "0")
            try:
                self.engine = TransferEngine()
                rc = self.engine.initialize(local_ip, "P2PHANDSHAKE", "rdma", device)
            finally:
                if saved is not None:
                    os.environ["MC_FORCE_MNNVL"] = saved
                if not had_auto_disc:
                    os.environ.pop("MC_MS_AUTO_DISC", None)
        if rc != 0:
            raise RuntimeError(f"TransferEngine.initialize rc={rc} on {device}")
        self.device = device
        self.session = f"{local_ip}:{self.engine.get_rpc_port()}"

    def register(self, ptr: int, size: int) -> None:
        rc = self.engine.register_memory(ptr, size)
        if rc != 0:
            raise RuntimeError(f"register_memory rc={rc}")

    def write(self, session, local_ptrs, remote_ptrs, sizes) -> int:
        return self.engine.batch_transfer_sync_write(
            session, local_ptrs, remote_ptrs, sizes
        )

    def read(self, session, local_ptrs, remote_ptrs, sizes) -> int:
        return self.engine.batch_transfer_sync_read(
            session, local_ptrs, remote_ptrs, sizes
        )
