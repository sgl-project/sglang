"""NIXL engine for encoder embedding transfer (--encoder-transfer-backend nixl).

Offers the calls the Mooncake encoder path makes on its engine (session_id,
register, deregister, transfer_sync) over the PD NixlTransport, so both
backends share one flow: the language side registers a landing buffer and
sends its address with session_id, and the encoder writes into it.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.nixl.transport import NixlRemoteBuffers, NixlTransport
from sglang.srt.disaggregation.transport.base import BufferKey, Result, Status
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

SESSION_PREFIX = "nixl"

# Peers kept loaded; one per language-side rank that sent a landing address.
_MAX_PEERS = 256
_POLL_MIN_S = 1e-5
_POLL_MAX_S = 1e-3


class _Session(msgspec.Struct, frozen=True):
    """What a peer needs to write into this agent's registered memory."""

    agent: str
    metadata: bytes
    # GPU index of the registered memory, or -1 for host memory.
    device: int


class _LocalRegion(BufferKey):
    """A local registration, named by its base address."""

    def __init__(self, ptr: int):
        self._ptr = ptr

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _LocalRegion) and self._ptr == other._ptr

    def __hash__(self) -> int:
        return hash(self._ptr)

    def __repr__(self) -> str:
        return f"_LocalRegion(0x{self._ptr:x})"


class _PeerMemory(BufferKey):
    """All of a peer's registered memory: its base is 0, so a destination
    offset is an absolute address."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PeerMemory)

    def __hash__(self) -> int:
        return hash(_PeerMemory)

    def __repr__(self) -> str:
        return "_PeerMemory()"


_PEER_MEMORY = _PeerMemory()


class _Peer:
    def __init__(self, session_id: str, remote: NixlRemoteBuffers):
        self.session_id = session_id
        self.remote = remote
        self.active = 0


def _encode_session(session: _Session) -> str:
    payload = base64.urlsafe_b64encode(msgspec.msgpack.encode(session)).decode("ascii")
    # The agent name stays readable so that logs can name the peer.
    return f"{SESSION_PREFIX}:{session.agent}:{payload}"


def _decode_session(session_id: str) -> _Session:
    try:
        prefix, agent, payload = str(session_id).split(":", 2)
        if prefix != SESSION_PREFIX:
            raise ValueError(f"unexpected prefix {prefix!r}")
        session = msgspec.msgpack.decode(
            base64.urlsafe_b64decode(payload.encode("ascii")), type=_Session
        )
        if session.agent != agent:
            raise ValueError("agent name mismatch")
    except (ValueError, binascii.Error, msgspec.DecodeError) as e:
        raise ValueError(f"Invalid NIXL session id: {e}") from e
    return session


def _backend_from_env(
    *, ib_device: Optional[str], gpu_id: int
) -> Tuple[str, Dict[str, str]]:
    """The NIXL backend and parameters PD transfer reads from the environment."""
    backend = envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.get()
    params = json.loads(envs.SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS.get())
    if not isinstance(params, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in params.items()
    ):
        raise ValueError(
            "SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS must be a JSON object "
            "with string keys and string values"
        )
    if backend == "UCX" and ib_device:
        if os.environ.get("UCX_NET_DEVICES"):
            logger.warning(
                "UCX_NET_DEVICES is set; ignoring --disaggregation-ib-device "
                "for NIXL embedding transfer."
            )
            return backend, params
        # One option, one meaning: resolve it as PD transfer does.
        from sglang.srt.disaggregation.nixl.conn import _resolve_ucx_device_list

        device_list = _resolve_ucx_device_list(ib_device, gpu_id)
        if device_list is not None:
            existing = params.get("device_list")
            if (
                existing is not None
                and ", ".join(name.strip() for name in existing.split(","))
                != device_list
            ):
                raise ValueError(
                    "Conflicting NIXL UCX device_list in "
                    "SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS and "
                    "--disaggregation-ib-device. Configure only one "
                    "device selection or make them agree."
                )
            params["device_list"] = device_list
    return backend, params


class NixlEmbeddingEngine:
    """Registers embedding buffers and writes them into a peer's landing buffer.

    Every buffer of one engine sits on one device. Thread-safe: the encoder
    registers on its event loop and transfers on executor threads, and each
    language-side request receives on its own thread.
    """

    def __init__(self, transport: NixlTransport, *, device: int):
        self._transport = transport
        self._device = device
        self._lock = threading.Lock()
        # Registrations by base address: concurrent sends of one embedding
        # each register and deregister it.
        self._refs: Dict[int, int] = {}
        self._session_id: Optional[str] = None
        self._peers: OrderedDict[str, _Peer] = OrderedDict()

    @classmethod
    def create(
        cls, *, device_type: str, gpu_id: int, ib_device: Optional[str] = None
    ) -> NixlEmbeddingEngine:
        backend, backend_params = _backend_from_env(ib_device=ib_device, gpu_id=gpu_id)
        transport = NixlTransport.create(
            backend=backend,
            backend_params=backend_params,
            num_threads=0,
            gpu_id=gpu_id,
            init_timeout_s=envs.SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT.get(),
        )
        device = -1 if torch.device(device_type).type == "cpu" else gpu_id
        logger.info(
            "NIXL embedding engine initialized: backend=%s, device=%s", backend, device
        )
        return cls(transport, device=device)

    @property
    def session_id(self) -> str:
        """Identifies this agent and its registrations to a writing peer; it
        changes with them."""
        with self._lock:
            if self._session_id is None:
                self._session_id = _encode_session(
                    _Session(
                        agent=self._transport.agent_name,
                        metadata=self._transport.agent_metadata,
                        device=self._device,
                    )
                )
            return self._session_id

    def register(self, ptr: int, length: int) -> None:
        with self._lock:
            self._transport.register(_LocalRegion(ptr), ptr, length, self._device)
            self._refs[ptr] = self._refs.get(ptr, 0) + 1
            self._session_id = None

    def deregister(self, ptr: int) -> None:
        with self._lock:
            refs = self._refs.get(ptr, 0) - 1
            if refs > 0:
                self._refs[ptr] = refs
                return
            self._refs.pop(ptr, None)
            self._transport.deregister([_LocalRegion(ptr)])
            self._session_id = None

    def transfer_sync(
        self, session_id: str, src_ptr: int, dst_ptr: int, length: int
    ) -> int:
        """Write `length` bytes of the buffer registered at `src_ptr` to
        address `dst_ptr` of the peer that issued `session_id`.

        Returns 0 once every byte has landed and -1 otherwise, as the Mooncake
        engine does. Like PD transfer it waits for NIXL to conclude the write:
        returning earlier would let the caller free memory the write still uses.
        """
        try:
            self._write(session_id, src_ptr, dst_ptr, length)
        except Exception as e:
            logger.error("NIXL embedding write failed: %s", e)
            return -1
        return 0

    def _write(self, session_id: str, src_ptr: int, dst_ptr: int, length: int) -> None:
        peer = self._acquire_peer(session_id)
        try:
            with self._lock:
                if src_ptr not in self._refs:
                    raise RuntimeError(
                        f"NIXL source buffer 0x{src_ptr:x} is not registered"
                    )
                handle = self._transport.write(
                    peer.remote,
                    _LocalRegion(src_ptr),
                    _PEER_MEMORY,
                    np.array([[0, dst_ptr, length]], dtype=np.uint64),
                )
            result = self._wait(handle)
        finally:
            with self._lock:
                peer.active -= 1
        if result.status is not Status.DONE:
            raise RuntimeError(
                f"NIXL write to {peer.remote.agent_name} failed: {result.reason}"
            )

    def _wait(self, handle) -> Result:
        delay = 0.0
        while True:
            result = self._transport.status(handle)
            if result.status is not Status.PENDING:
                return result
            time.sleep(delay)
            delay = min(max(delay * 2, _POLL_MIN_S), _POLL_MAX_S)

    def _acquire_peer(self, session_id: str) -> _Peer:
        session = _decode_session(session_id)
        with self._lock:
            peer = self._peers.get(session.agent)
            if peer is None or peer.session_id != session_id:
                # Also loads registrations a known peer added since.
                remote = self._transport.import_registration(
                    agent_name=session.agent,
                    metadata=session.metadata,
                    bases={_PEER_MEMORY: 0},
                    devices={_PEER_MEMORY: session.device},
                )
                if peer is None:
                    peer = self._peers[session.agent] = _Peer(session_id, remote)
                else:
                    peer.session_id, peer.remote = session_id, remote
            elif not self._transport.is_loaded(peer.remote):
                # NIXL drops a peer that disconnected.
                self._transport.reload(peer.remote)
            self._peers.move_to_end(session.agent)
            self._evict_idle_peers()
            peer.active += 1
            return peer

    def _evict_idle_peers(self) -> None:
        """Caller holds the lock."""
        while len(self._peers) > _MAX_PEERS:
            name, peer = next(iter(self._peers.items()))
            if peer.active:
                return
            del self._peers[name]
            try:
                if self._transport.is_loaded(peer.remote):
                    self._transport.unload(peer.remote)
            except Exception:
                # The send that triggered the eviction goes to another peer.
                logger.exception("Failed to unload idle NIXL peer %s", name)

    def close(self) -> None:
        with self._lock:
            self._peers.clear()
            self._refs.clear()
            self._session_id = None
            self._transport.close()
