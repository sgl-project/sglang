"""Transport and control-plane primitives for Supernode peer KV sharing.

- ControlService / rpc: Unix-socket or mTLS TCP RPC channel for peer metadata/leases.
- ReadyEvents: ZMQ placement publisher for KV-indexer routing visibility.
- PeerTransport: Accelerator-agnostic D2D data-plane interface (NVLink, AMD, RDMA).
- NVLinkTransport: CUDA IPC / NVLink FABRIC implementation of :class:`PeerTransport`.
- create_peer_transport: Factory selecting built-in or dynamic :class:`PeerTransport`.
"""

from __future__ import annotations

import base64
import ctypes as C
import fcntl
import importlib
import inspect
import json
import logging
import os
import socket
import socketserver
import ssl
import stat
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Future
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import msgspec
import torch
import zmq

from sglang.srt.mem_cache.unified_cache.linker_config import peer_transport_backend
from sglang.srt.mem_cache.utils import hash_str_to_int64

logger = logging.getLogger(__name__)

# Arbitrary bounds for peer control RPC framing and liveness.
MAX_CONTROL_MESSAGE_BYTES = 8 * 1024 * 1024
RPC_TIMEOUT_SECONDS = 1.0


# ---- Control Channel ----


def _read_json_line(stream):
    line = stream.readline(MAX_CONTROL_MESSAGE_BYTES + 1)
    if len(line) > MAX_CONTROL_MESSAGE_BYTES or not line.endswith(b"\n"):
        raise ValueError("Incomplete or oversized peer control message")
    return json.loads(line)


def _write_json_line(stream, message):
    payload = json.dumps(message, separators=(",", ":")).encode()
    if len(payload) >= MAX_CONTROL_MESSAGE_BYTES:
        raise ValueError("Oversized peer control message")
    stream.write(payload + b"\n")
    stream.flush()


def _tcp_address(endpoint: str) -> tuple[str, int]:
    host, port = endpoint.rsplit(":", 1)
    return host.strip("[]"), int(port)


def _tls_context(config: dict, server: bool) -> ssl.SSLContext:
    purpose = ssl.Purpose.CLIENT_AUTH if server else ssl.Purpose.SERVER_AUTH
    context = ssl.create_default_context(purpose, cafile=config["ca"])
    context.load_cert_chain(config["certificate"], config["private_key"])
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _replace_stale_socket(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise FileExistsError(f"Supernode endpoint is not a socket: {path}")
    with socket.socket(socket.AF_UNIX) as probe:
        probe.settimeout(RPC_TIMEOUT_SECONDS)
        try:
            probe.connect(str(path))
        except ConnectionRefusedError:
            path.unlink()
        else:
            raise OSError(f"Supernode endpoint is already listening: {path}")


def rpc(endpoint: str, message: dict, tls: ssl.SSLContext | None) -> dict:
    if os.path.isabs(endpoint):
        sock = socket.socket(socket.AF_UNIX)
        sock.settimeout(RPC_TIMEOUT_SECONDS)
        try:
            sock.connect(endpoint)
        except BaseException:
            sock.close()
            raise
    else:
        host, port = _tcp_address(endpoint)
        if tls is None:
            raise ValueError("TCP peer control requires mutually authenticated TLS")
        with socket.create_connection((host, port), timeout=RPC_TIMEOUT_SECONDS) as raw:
            sock = tls.wrap_socket(raw, server_hostname=host)
    with sock, sock.makefile("rwb") as stream:
        _write_json_line(stream, message)
        response = _read_json_line(stream)
    if "error" in response:
        raise ValueError(response["error"])
    return response


class _ControlHandler(socketserver.StreamRequestHandler):
    def setup(self):
        self.request.settimeout(RPC_TIMEOUT_SECONDS)
        super().setup()

    def handle(self):
        try:
            message = _read_json_line(self.rfile)
            response = self.server.dispatch(message)
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug("Peer control request refused: %s", exc)
            response = {"error": "Peer control request refused"}
        except (OSError, EOFError):
            return

        try:
            _write_json_line(self.wfile, response)
        except (OSError, ValueError):
            # A rejected duplicate Pin must not release the original lease.
            on_reply_failed = self.server.on_reply_failed
            if on_reply_failed is not None and "error" not in response:
                on_reply_failed(message)


class _TlsTcpServer(socketserver.TCPServer):
    allow_reuse_address = True

    def get_request(self):
        conn, address = super().get_request()
        try:
            conn.settimeout(RPC_TIMEOUT_SECONDS)
            return self.tls.wrap_socket(conn, server_side=True), address
        except OSError:
            conn.close()
            raise


class ControlService:
    """Authenticated control server for exchanging peer allocation descriptors."""

    def __init__(
        self,
        endpoint: str,
        handler,
        tls_config: dict | None = None,
        on_reply_failed=None,
    ):
        self.socket_path: Path | None = None
        self.socket_lock = None
        self.client_tls = (
            _tls_context(tls_config, server=False) if tls_config is not None else None
        )
        if os.path.isabs(endpoint):
            self.socket_path = Path(endpoint)
            parent = self.socket_path.parent
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            directory = parent.stat()
            if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
                raise ValueError("Peer Unix socket directory must be private")
            lock_path = self.socket_path.with_name(f"{self.socket_path.name}.lock")
            self.socket_lock = lock_path.open("a")
            try:
                fcntl.flock(self.socket_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _replace_stale_socket(self.socket_path)
                self.server = socketserver.UnixStreamServer(endpoint, _ControlHandler)
                try:
                    self.socket_path.chmod(0o600)
                except OSError:
                    self.server.server_close()
                    self.socket_path.unlink(missing_ok=True)
                    raise
            except BaseException:
                self.socket_lock.close()
                raise
        else:
            if tls_config is None:
                raise ValueError("TCP peer control requires mutually authenticated TLS")
            self.server = _TlsTcpServer(_tcp_address(endpoint), _ControlHandler)
            self.server.tls = _tls_context(tls_config, server=True)
        self.server.dispatch = handler
        self.server.on_reply_failed = on_reply_failed
        self.thread = threading.Thread(
            target=self.server.serve_forever, name="peer-control", daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        if self.socket_path is not None:
            try:
                self.socket_path.unlink(missing_ok=True)
            finally:
                self.socket_lock.close()


# ---- Ready Events ----


class ReadyEvents:
    """One ZMQ publisher per engine emitting current component snapshots."""

    def __init__(self, endpoint: str, page_size: int):
        self.page_size = page_size
        self.pending: dict[str, tuple[str, ...]] = {}
        self.closed = False
        self.changed = threading.Condition()
        started: Future[None] = Future()
        self.worker = threading.Thread(
            target=self._run,
            args=(endpoint, started),
            name="peer-kv-events",
            daemon=True,
        )
        self.worker.start()
        started.result(timeout=10)

    def publish(self, snapshots: dict[str, tuple[str, ...]]) -> None:
        if not snapshots:
            return
        with self.changed:
            self.pending.update(snapshots)
            self.changed.notify()

    def _encode(self, snapshots: dict[str, tuple[str, ...]]) -> bytes:
        batches: dict[tuple[str, ...], list[int]] = defaultdict(list)
        for key, components in snapshots.items():
            batches[components].append(hash_str_to_int64(key))
        events = []
        for components, keys in batches.items():
            if components:
                events.append(
                    dict(
                        type="BlockPlacement",
                        block_hashes=keys,
                        medium="GPU",
                        block_size=self.page_size,
                        component_types=list(components),
                    )
                )
            else:
                events.append(
                    dict(type="BlockRemoved", block_hashes=keys, medium="GPU")
                )
        return msgspec.msgpack.encode([time.time(), events])

    def _run(self, endpoint: str, started: Future[None]) -> None:
        with zmq.Context.instance().socket(zmq.PUB) as sock:
            sock.linger = 0
            try:
                sock.bind(endpoint)
            except zmq.ZMQError as error:
                started.set_exception(error)
                return
            started.set_result(None)
            sequence = 0
            while True:
                with self.changed:
                    self.changed.wait_for(lambda: self.pending or self.closed)
                    if not self.pending:
                        return
                    pending, self.pending = self.pending, {}
                sock.send_multipart(
                    [b"", sequence.to_bytes(8, "big"), self._encode(pending)]
                )
                sequence += 1

    def close(self) -> None:
        with self.changed:
            self.closed = True
            self.changed.notify()
        self.worker.join()


# ---- Accelerator-Agnostic Peer Transport ----


def _row_runs(source_rows, target_rows, step: int):
    source, target = source_rows[0], target_rows[0]
    count = 1
    for next_source, next_target in zip(source_rows[1:], target_rows[1:], strict=True):
        if (
            next_source == source + count * step
            and next_target == target + count * step
        ):
            count += 1
            continue
        yield source, target, count
        source, target, count = next_source, next_target, 1
    yield source, target, count


class PeerTransport(ABC):
    """Accelerator-agnostic data-plane transport for peer-to-peer device copies.

    Implementations (e.g. CUDA IPC/FABRIC NVLink, AMD HIP/xGMI, RDMA) only
    own buffer export, async row copy onto a device stream, and handle cleanup.
    """

    def validate_endpoints(self, endpoints: Sequence[str]) -> None:
        """Validate control-plane endpoints expected by this transport."""

    @abstractmethod
    def export(self, tensor: torch.Tensor) -> Any:
        """Export one contiguous device pool tensor as a JSON-serializable descriptor."""

    @abstractmethod
    def copy(
        self,
        source_rows: Sequence[int],
        target_rows: Sequence[int],
        entry: Any,
        buffers: Sequence[Any],
        stream: Any,
    ) -> int:
        """Enqueue async peer-to-local copies on ``stream`` and return bytes copied."""

    @abstractmethod
    def close(self) -> None:
        """Release all imported remote handles or memory mappings."""


# ---- NVLink (CUDA IPC / FABRIC) Implementation ----

# CUDA driver IPC and fabric handle structures are fixed at 64 bytes.
_CUDA_HANDLE_BYTES = 64


class _IpcHandle(C.Structure):
    _fields_ = [("data", C.c_byte * _CUDA_HANDLE_BYTES)]


def _check_cuda(status: int) -> None:
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


class NVLinkTransport(PeerTransport):
    """Device-to-device copies between CUDA IPC or NVLink FABRIC allocations."""

    def __init__(self, device: int, fabric: bool):
        self.lib = C.CDLL("libcuda.so.1")
        self.lib.cuMemGetAddressRange_v2.argtypes = [
            C.POINTER(C.c_uint64),
            C.POINTER(C.c_size_t),
            C.c_uint64,
        ]
        self.lib.cuIpcGetMemHandle.argtypes = [C.POINTER(_IpcHandle), C.c_uint64]
        self.lib.cuIpcOpenMemHandle.argtypes = [
            C.POINTER(C.c_uint64),
            _IpcHandle,
            C.c_uint,
        ]
        self.lib.cuIpcCloseMemHandle.argtypes = [C.c_uint64]
        self.lib.cuMemcpyDtoDAsync_v2.argtypes = [
            C.c_uint64,
            C.c_uint64,
            C.c_size_t,
            C.c_void_p,
        ]
        self.device = device
        self.fabric = fabric
        self.exports: dict[int, str] = {}
        self.imports: dict[tuple[str, int], int] = {}
        self.mappings = ExitStack()

    def validate_endpoints(self, endpoints: Sequence[str]) -> None:
        if any(os.path.isabs(address) == self.fabric for address in endpoints):
            raise ValueError("CUDA IPC uses Unix sockets and FABRIC uses TLS endpoints")

    def export(self, tensor: torch.Tensor) -> tuple[str, int, int, int]:
        if not tensor.is_contiguous():
            raise ValueError("NVLink sharing requires contiguous pool buffers")
        address = tensor.data_ptr()
        base, size = C.c_uint64(), C.c_size_t()
        _check_cuda(
            self.lib.cuMemGetAddressRange_v2(C.byref(base), C.byref(size), address)
        )
        base, size = base.value, size.value
        offset = address - base
        if offset < 0 or offset + tensor.nbytes > size:
            raise ValueError("Pool buffer spans multiple CUDA allocations")
        if base not in self.exports:
            if self.fabric:
                from sglang.srt.utils.cuda_vmm_utils import (
                    _get_cuda_driver,
                    check_drv,
                )

                driver = _get_cuda_driver()
                handle = check_drv(
                    driver.cuMemRetainAllocationHandle(base), "retain FABRIC allocation"
                )
                try:
                    shared = check_drv(
                        driver.cuMemExportToShareableHandle(
                            handle,
                            driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
                            0,
                        ),
                        "export FABRIC allocation",
                    )
                finally:
                    check_drv(driver.cuMemRelease(handle), "release allocation")
            else:
                shared = _IpcHandle()
                _check_cuda(self.lib.cuIpcGetMemHandle(C.byref(shared), base))
            self.exports[base] = base64.b64encode(bytes(shared.data)).decode()
        return self.exports[base], size, offset, tensor.nbytes

    def _open(self, handle: str, size: int) -> int:
        data = base64.b64decode(handle, validate=True)
        if len(data) != _CUDA_HANDLE_BYTES:
            raise ValueError("Invalid CUDA shareable handle")
        if not self.fabric:
            pointer = C.c_uint64()
            ipc = _IpcHandle.from_buffer_copy(data)
            _check_cuda(self.lib.cuIpcOpenMemHandle(C.byref(pointer), ipc, 1))
            self.mappings.callback(
                lambda: _check_cuda(self.lib.cuIpcCloseMemHandle(pointer.value))
            )
            return pointer.value
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            _get_cuda_driver,
            check_drv,
        )

        driver = _get_cuda_driver()
        fabric_type = driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        try:
            alloc_handle = check_drv(
                driver.cuMemImportFromShareableHandle(data, fabric_type),
                "import FABRIC allocation",
            )
        except TypeError:
            shared = driver.CUmemFabricHandle()
            shared.data = data
            alloc_handle = check_drv(
                driver.cuMemImportFromShareableHandle(shared, fabric_type),
                "import FABRIC allocation",
            )
        with ExitStack() as rollback:
            rollback.callback(
                lambda: check_drv(
                    driver.cuMemRelease(alloc_handle), "release import handle"
                )
            )
            prop = check_drv(
                driver.cuMemGetAllocationPropertiesFromHandle(alloc_handle),
                "query FABRIC allocation properties",
            )
            with ExitStack() as mapping:
                reservation = VmmReservation(size, prop, self.device)
                mapping.callback(reservation.close)
                reservation.map_existing(0, size, alloc_handle)
                self.mappings.enter_context(mapping.pop_all())
            return reservation.base

    def copy(self, source_rows, target_rows, entry, buffers, stream) -> int:
        if len(source_rows) != len(target_rows):
            raise ValueError("Peer row count differs from local allocation")
        metadata = [record for component in entry.buffer_meta for record in component]
        if not source_rows:
            return 0
        row_step = entry._row_span
        runs = list(_row_runs(source_rows, target_rows, row_step))
        lowest, highest = min(source_rows), max(source_rows)
        stream_handle = stream if isinstance(stream, int) else stream.cuda_stream
        total = 0
        for (target_base, stride, row_size), (handle, size, offset, limit) in zip(
            metadata, buffers, strict=True
        ):
            if (
                not 0 <= offset <= size
                or not 0 < limit <= size - offset
                or lowest < 0
                or highest * stride + row_size > limit
                or row_size != stride * row_step
            ):
                raise ValueError("Invalid peer allocation range or row layout")
            key = handle, size
            if key not in self.imports:
                self.imports[key] = self._open(handle, size)
            source_base = self.imports[key] + offset
            for source, target, rows in runs:
                count = rows * row_size
                _check_cuda(
                    self.lib.cuMemcpyDtoDAsync_v2(
                        target_base + target * stride,
                        source_base + source * stride,
                        count,
                        stream_handle,
                    )
                )
                total += count
        return total

    def close(self) -> None:
        self.mappings.close()
        self.imports.clear()


def create_peer_transport(device: int, config: dict[str, Any]) -> PeerTransport:
    """Construct the configured :class:`PeerTransport`.

    ``config["transport"]`` may be:
    - ``"nvlink_ipc"`` (default, alias ``"ipc"``): CUDA IPC via :class:`NVLinkTransport`.
    - ``"nvlink_fabric"`` (alias ``"fabric"``): CUDA VMM FABRIC via :class:`NVLinkTransport`.
    - ``"mooncake_rdma"`` (alias ``"rdma"``) or a dict ``{"backend": "mooncake_rdma", ...}``:
      cross-node GPUDirect RDMA via :class:`MooncakeRdmaPeerTransport`.
    - ``"dynamic"`` or a dict ``{"backend": "dynamic", "module_path": ...,
      "class_name": ..., "config": {...}}``: loads a custom :class:`PeerTransport`
      subclass (e.g. AMD HIP/xGMI or custom RDMA).
    """
    backend = peer_transport_backend(config)
    if backend in ("nvlink_ipc", "nvlink_fabric"):
        return NVLinkTransport(device, fabric=backend == "nvlink_fabric")

    spec = config["transport"]
    if isinstance(spec, str):
        extra_cfg: dict[str, Any] = {
            k: config[k]
            for k in (
                "transport_module_path",
                "transport_class",
                "transport_config",
            )
            if k in config
        }
    else:
        extra_cfg = dict(spec)

    if backend == "mooncake_rdma":
        from sglang.srt.mem_cache.storage.supernode.rdma_transport import (
            MooncakeRdmaPeerTransport,
        )

        if isinstance(spec, dict):
            nested = spec.get("config")
            if nested is not None and not isinstance(nested, dict):
                raise ValueError(
                    "Mooncake RDMA peer transport 'config' must be a JSON object"
                )
            flat = {k: v for k, v in spec.items() if k not in ("backend", "config")}
            transport_cfg = {**flat, **(nested or {})}
        else:
            transport_cfg = extra_cfg.get("transport_config") or {}
            if not isinstance(transport_cfg, dict):
                raise ValueError(
                    "Mooncake RDMA peer transport 'transport_config' must be a JSON object"
                )
        return MooncakeRdmaPeerTransport(device, dict(transport_cfg))

    if backend == "dynamic":
        module_path = extra_cfg.get("module_path") or extra_cfg.get(
            "transport_module_path"
        )
        class_name = extra_cfg.get("class_name") or extra_cfg.get("transport_class")
        if not isinstance(module_path, str) or not module_path.strip():
            raise ValueError("Dynamic peer transport requires non-empty 'module_path'")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError("Dynamic peer transport requires non-empty 'class_name'")
        module = importlib.import_module(module_path)
        transport_cls = getattr(module, class_name, None)
        if not inspect.isclass(transport_cls) or not issubclass(
            transport_cls, PeerTransport
        ):
            raise ValueError(
                f"{module_path}.{class_name} must be a PeerTransport subclass"
            )
        if inspect.isabstract(transport_cls):
            raise ValueError(
                f"{module_path}.{class_name} must implement all PeerTransport methods: "
                f"{sorted(transport_cls.__abstractmethods__)}"
            )
        transport_cfg = (
            extra_cfg.get("config") or extra_cfg.get("transport_config") or {}
        )
        if not isinstance(transport_cfg, dict):
            raise ValueError("Dynamic peer transport 'config' must be a JSON object")
        return transport_cls(device, dict(transport_cfg))
    raise ValueError(f"Unknown peer transport backend: {backend!r}")
