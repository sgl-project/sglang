"""Decode-side codec receive pipeline (symmetric with the export worker).

The receive path owns three framework responsibilities:
  1. decode the PDW2 envelope and fail closed on header/CRC/contract-hash
     mismatches;
  2. select the import operator for each component (through the operator
     registry or a configured backend);
  3. drive layer-wise incremental imports: each layer envelope completes on
     its own so the decode scheduler can consume layers as they arrive,
     while whole-chunk/group envelopes are imported as a unit.

A concrete storage backend plugs in through :class:`ImportTarget`, which
maps a descriptor to a destination view. This keeps the framework independent
of a particular decode KV-pool layout and testable on CPU.
"""

from __future__ import annotations

import logging
import queue
import threading
from abc import ABC, abstractmethod
from typing import Callable, Optional

import msgspec

from sglang.srt.disaggregation.codec.pack import (
    FLAG_LAST,
    HEADER_SIZE,
    LAYER_ALL,
    unpack_header,
    verify_payload,
)
from sglang.srt.disaggregation.codec.operators import (
    OperatorBackend,
    register_builtin_operators,
)
from sglang.srt.disaggregation.codec.session import (
    CodecSessionConfig,
    _NAME_BY_COMPONENT,
    _parse_dtype,
)
from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    CodecBackend,
    CodecHandle,
    ComponentId,
    Direction,
    ExecutionDevice,
    ImportBuffer,
    find_backend_by_name,
)

logger = logging.getLogger(__name__)


class EnvelopeError(ValueError):
    """Malformed or contract-mismatched wire envelope."""


class ReceivedMessage(msgspec.Struct):
    descriptor: BlockDescriptor
    payload: object  # memoryview into the receive buffer (zero-copy)
    payload_bytes: int
    flags: int


class ImportTarget(ABC):
    """Resolve a received descriptor to a destination view / target object."""

    @abstractmethod
    def resolve(self, descriptor: BlockDescriptor, payload_bytes: int):
        """Return a destination view (bytearray/memoryview/tensor) or an
        implementation-specific object understood by the import operator."""


class BufferImportTarget(ImportTarget):
    """In-memory destination target (tests / CPU reference decode)."""

    def __init__(self):
        self.buffers: dict = {}

    @staticmethod
    def key(descriptor: BlockDescriptor) -> tuple:
        return (
            int(descriptor.request_id),
            int(descriptor.component),
            int(descriptor.layer_id),
            int(descriptor.position_start),
            int(descriptor.valid_len),
        )

    def resolve(self, descriptor: BlockDescriptor, payload_bytes: int):
        key = self.key(descriptor)
        buf = self.buffers.get(key)
        if buf is None or len(buf) < payload_bytes:
            buf = bytearray(payload_bytes)
            self.buffers[key] = buf
        return memoryview(buf)[:payload_bytes]


def decode_envelope(
    envelope,
    *,
    expected_contract_hash: Optional[bytes] = None,
    page_tokens: Optional[int] = None,
) -> ReceivedMessage:
    """Validate one PDW2 envelope and return its descriptor + payload view."""
    buf = envelope if isinstance(envelope, (bytes, bytearray, memoryview)) else bytes(envelope)
    if isinstance(buf, memoryview) and buf.format != "B":
        buf = buf.cast("B")
    descriptor, payload_bytes, payload_crc, flags = unpack_header(
        memoryview(buf), page_tokens=page_tokens
    )
    verify_payload(memoryview(buf), payload_bytes, payload_crc, flags)
    if expected_contract_hash and any(expected_contract_hash) and (
        descriptor.contract_hash != expected_contract_hash
    ):
        raise EnvelopeError(
            "contract hash mismatch: envelope carries "
            f"{descriptor.contract_hash.hex()}, expected "
            f"{expected_contract_hash.hex()}"
        )
    payload = memoryview(buf)[HEADER_SIZE : HEADER_SIZE + payload_bytes]
    return ReceivedMessage(
        descriptor=descriptor,
        payload=payload,
        payload_bytes=payload_bytes,
        flags=flags,
    )


def _import_queries(config: CodecSessionConfig, adapter, text_config):
    """Build import operator queries: wire precision -> decode native."""
    from sglang.srt.disaggregation.codec.adapters.base import apply_target_precision
    from sglang.srt.disaggregation.codec.spi import CapabilityQuery

    specs = adapter.components(
        text_config,
        max(config.src_tp, config.dst_tp),
        native_page_size=config.page_size or None,
    )
    decode_dtypes = dict(config.component_dtypes or {})
    decode_dtypes.update(config.decode_component_dtypes or {})
    specs = apply_target_precision(specs, decode_dtypes)
    queries: list[CapabilityQuery] = []
    for spec in specs:
        name = _NAME_BY_COMPONENT.get(spec.component, "")
        wire_dtype = (
            config.component_dtypes.get(name)
            or config.dst_dtype
            or "bf16"
        )
        native_dtype = (
            config.decode_component_dtypes.get(name)
            or decode_dtypes.get(name)
            or wire_dtype
        )
        queries.append(
            CapabilityQuery(
                component=spec.component,
                src=_parse_dtype(wire_dtype),
                dst=_parse_dtype(native_dtype),
                quant_src=config.dst_quant or "none",
                quant_dst="none",
                route=spec.route,
            )
        )
    return tuple(queries)


class CodecImportSession:
    """One decode-side import session bound to a backend and a target."""

    def __init__(
        self,
        config: CodecSessionConfig,
        backend: CodecBackend,
        target: ImportTarget,
        *,
        expected_layers: Optional[dict] = None,
        on_layer: Optional[Callable[[BlockDescriptor], None]] = None,
        on_message: Optional[Callable[[BlockDescriptor], None]] = None,
        on_complete: Optional[Callable[[int], None]] = None,
        on_error: Optional[Callable[[BlockDescriptor, BaseException], None]] = None,
        handle_timeout_s: float = 120.0,
    ):
        self.config = config
        self.backend = backend
        self.target = target
        self.expected_layers = expected_layers or {}
        self.on_layer = on_layer
        self.on_message = on_message
        self.on_complete = on_complete
        self.on_error = on_error
        self._handle_timeout_s = handle_timeout_s
        self._lock = threading.Lock()
        # (request_id, epoch, component) -> set of received layer ids
        self._received: dict[tuple, set[int]] = {}
        self._last_seen: set[tuple] = set()
        self._completed: set[tuple] = set()
        self._completed_requests: set[int] = set()
        self._stats = {"messages": 0, "layers": 0, "completed": 0, "failed": 0}

    @classmethod
    def create(
        cls,
        config: CodecSessionConfig,
        adapter,
        text_config,
        target: ImportTarget,
        *,
        backend: Optional[CodecBackend] = None,
        backend_name: Optional[str] = None,
        device: ExecutionDevice = ExecutionDevice.CUDA,
        **kwargs,
    ) -> "CodecImportSession":
        """Assemble an import session from the same YAML-derived config.

        Operator selection mirrors export: a configured vendor/operator
        chooses the registered import operators; an explicitly configured
        legacy backend name can still be used when it declares IMPORT.
        """
        if kwargs.get("expected_layers") is None and (
            config.transfer_mode == "layerwise" and adapter is not None
        ):
            specs = adapter.components(
                text_config,
                max(config.src_tp, config.dst_tp),
                native_page_size=config.page_size or None,
            )
            kwargs["expected_layers"] = {
                spec.component: tuple(spec.layers) for spec in specs
            }
        if backend is None:
            register_builtin_operators()
            name = backend_name or config.backend or None
            if name:
                try:
                    backend = find_backend_by_name(name, Direction.IMPORT, device)
                except KeyError:
                    backend = None
            if backend is None:
                queries = _import_queries(config, adapter, text_config)
                vendor = config.operator_vendor or (
                    "cuda" if device == ExecutionDevice.CUDA
                    else "ascend" if device == ExecutionDevice.NPU
                    else ""
                )
                component_ops = dict(config.component_operators)
                if config.operator_name:
                    for spec in adapter.components(
                        text_config, max(config.src_tp, config.dst_tp)
                    ):
                        comp_name = _NAME_BY_COMPONENT.get(spec.component, "")
                        if comp_name and comp_name not in component_ops:
                            component_ops[comp_name] = config.operator_name
                backend = OperatorBackend.from_required(
                    queries,
                    direction=Direction.IMPORT,
                    device=device,
                    backend_name=f"import:{vendor or config.operator_name or 'operator'}",
                    codec_id=config.codec_id or None,
                    vendor=vendor,
                    component_operators=component_ops,
                    wire_profile=config.wire_profile,
                )
            caps = backend.describe()
            if caps.direction != Direction.IMPORT:
                raise ValueError(
                    f"backend {caps.backend_name!r} is not an IMPORT backend"
                )
        return cls(config, backend, target, **kwargs)

    @classmethod
    def from_yaml(
        cls,
        path: str,
        adapter,
        text_config,
        target: ImportTarget,
        *,
        device: ExecutionDevice = ExecutionDevice.CPU,
        backend: Optional[CodecBackend] = None,
        backend_name: Optional[str] = None,
        **kwargs,
    ) -> "CodecImportSession":
        """Build a receive session directly from an input YAML file.

        Accepts either a prefill contract with a ``decode`` block or a
        standalone decode-role contract; the decode parallelism and
        per-component precision drive import operator selection.
        """
        from sglang.srt.disaggregation.codec.config import load_codec_config

        dep = load_codec_config(path)
        decode_tp = dep.decode_parallel.tp or 1
        prefill_tp = dep.prefill_parallel.tp or decode_tp
        cfg = CodecSessionConfig(
            model_profile=dep.model_name,
            backend=backend_name or dep.operator_name or "",
            backend_device={
                ExecutionDevice.CUDA: "cuda",
                ExecutionDevice.NPU: "ascend",
            }.get(device, "cpu"),
            page_size=dep.decode_page_size or dep.prefill_page_size or 256,
            block_tokens=dep.block_tokens,
            chunk_tokens=dep.block_tokens,
            layers_per_group=dep.layers_per_group,
            transfer_mode=dep.transfer_mode,
            ring_slots=dict(dep.ring_slots),
            component_dtypes={
                name: comp.dtype for name, comp in dep.components.items()
            },
            decode_component_dtypes={
                name: comp.dtype for name, comp in dep.components.items()
            },
            operator_vendor=dep.operator_vendor,
            operator_name=dep.operator_name,
            component_operators=dict(dep.component_operators),
            contract_hash=dep.contract_hash,
            payload_crc32c=dep.payload_crc32c,
            src_tp=prefill_tp,
            dst_tp=decode_tp,
            dst_dp=dep.decode_parallel.dp or 1,
            dst_ep=dep.decode_parallel.ep or 1,
        )
        return cls.create(
            cfg,
            adapter,
            text_config,
            target,
            backend=backend,
            backend_name=backend_name,
            device=device,
            **kwargs,
        )

    def clear_request(self, request_id: int) -> None:
        """Drop incremental layer/accounting state for a finished request."""
        rid = int(request_id)
        with self._lock:
            for key in [k for k in self._received if k[0] == rid]:
                self._received.pop(key, None)
            self._last_seen = {k for k in self._last_seen if k[0] != rid}
            self._completed = {k for k in self._completed if k[0] != rid}
            self._completed_requests.discard(rid)

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def accept_envelope(
        self,
        envelope,
        *,
        wait: bool = True,
        timeout: Optional[float] = None,
    ) -> bool:
        """Validate, import and account for one received envelope."""
        try:
            msg = decode_envelope(
                envelope,
                expected_contract_hash=self.config.contract_hash,
                page_tokens=self.config.block_tokens or None,
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._stats["failed"] += 1
            if self.on_error is not None:
                self.on_error(BlockDescriptor(
                    layer_id=0, component=ComponentId.OPAQUE,
                    position_start=0, position_end=0, valid_len=0,
                    epoch=0, codec_id=0,
                ), exc)
            raise

        desc = msg.descriptor
        try:
            plan = self.backend.plan_import(desc, msg.payload_bytes)
            dst = self.target.resolve(desc, msg.payload_bytes)
            buffer = ImportBuffer(msg.payload, dst=dst, descriptor=desc)
            handle: CodecHandle = self.backend.import_async(
                buffer, desc, plan, dependency=None
            )
            if wait:
                if not handle.wait(
                    self._handle_timeout_s if timeout is None else timeout
                ):
                    raise TimeoutError(
                        f"codec import timed out after {desc.component.name} "
                        f"layer={desc.layer_id}"
                    )
                if handle.error() is not None:
                    raise handle.error()
            else:
                # Caller polls/cancels through the returned handle; completion
                # callbacks are still invoked when the handle settles.
                def _finish(h=handle, d=desc):
                    if h.error() is None:
                        self._record_success(d, msg.flags)
                    else:
                        self._record_failure(d, h.error())

                threading.Thread(target=_finish, daemon=True).start()
                return True
            self._record_success(desc, msg.flags)
            return True
        except Exception as exc:  # noqa: BLE001
            self._record_failure(desc, exc)
            with self._lock:
                self._stats["failed"] += 1
            if self.on_error is not None:
                self.on_error(desc, exc)
            raise

    def _record_success(self, desc: BlockDescriptor, flags: int) -> None:
        key = (int(desc.request_id), int(desc.epoch), int(desc.component))
        with self._lock:
            self._stats["messages"] += 1
            is_layer = desc.layer_id != LAYER_ALL and desc.layer_count > 0
            if is_layer:
                self._stats["layers"] += 1
                if desc.layer_id != LAYER_ALL:
                    layers = self._received.setdefault(key, set())
                    if desc.layer_count > 1:
                        # A group envelope covers a contiguous layer run.
                        layers.update(
                            range(desc.layer_id, desc.layer_id + desc.layer_count)
                        )
                    else:
                        layers.add(int(desc.layer_id))
            if flags & FLAG_LAST:
                self._last_seen.add(key)
        if self.on_message is not None:
            self.on_message(desc)
        if is_layer and self.on_layer is not None:
            self.on_layer(desc)
        self._maybe_complete(key)

    def _record_failure(self, desc: BlockDescriptor, exc: BaseException) -> None:
        if self.on_error is not None:
            self.on_error(desc, exc)

    def _component_expected(self, component: int):
        if not self.expected_layers:
            return None
        if component in self.expected_layers:
            return self.expected_layers[component]
        comp = ComponentId(component)
        return self.expected_layers.get(comp)

    def _maybe_complete(self, key: tuple) -> None:
        request_id, epoch, component = key
        expected = self._component_expected(component)
        if expected is None:
            # No explicit layer contract: a last-chunk envelope completes the
            # component (layerwise callers should pass expected_layers to get
            # exact incremental completion).
            if key not in self._last_seen:
                return
        else:
            have = self._received.get(key, set())
            if not set(expected).issubset(have):
                return
        with self._lock:
            if key in self._completed:
                return
            self._completed.add(key)
            self._stats["completed"] += 1
            should_call = False
            if self.expected_layers:
                # With an explicit layer contract, a request completes only
                # once every expected component has all its layers.
                # Only keys with the same request/epoch matter; adapters may
                # supply string or ComponentId keys.
                expected_keys = [
                    (request_id, epoch, int(c))
                    for c in self.expected_layers
                ]
                if all(k in self._completed for k in expected_keys):
                    should_call = True
            else:
                should_call = True
            if should_call and request_id not in self._completed_requests:
                self._completed_requests.add(request_id)
            else:
                should_call = False
        if should_call and self.on_complete is not None:
            self.on_complete(request_id)

    @property
    def completed_requests(self) -> set[int]:
        return set(self._completed_requests)

    def received_layers(
        self, request_id: int, component: ComponentId, epoch: Optional[int] = None
    ):
        if epoch is not None:
            return set(
                self._received.get(
                    (int(request_id), int(epoch), int(component)), set()
                )
            )
        merged: set[int] = set()
        for (rid, _ep, comp), layers in self._received.items():
            if rid == int(request_id) and comp == int(component):
                merged.update(layers)
        return merged


class CodecImportWorker:
    """Bounded background receiver mirroring ``CodecExportWorker``."""

    def __init__(
        self,
        session: CodecImportSession,
        max_pending: int = 32,
        *,
        on_result: Optional[Callable[[bool, Exception], None]] = None,
    ):
        self.session = session
        self._queue: queue.Queue = queue.Queue(maxsize=max_pending)
        self._on_result = on_result
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._stats = {"submitted": 0, "ok": 0, "failed": 0}

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("import worker already started")
        self._thread = threading.Thread(
            target=self._run, name="codec-import", daemon=True
        )
        self._thread.start()

    def submit(self, envelope, timeout: Optional[float] = None) -> bool:
        if self._stop.is_set():
            return False
        try:
            self._queue.put(envelope, timeout=timeout)
            self._stats["submitted"] += 1
            return True
        except queue.Full:
            return False

    def stop(self, timeout_s: float = 30.0) -> dict:
        self._stop.set()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout_s)
            alive = self._thread.is_alive()
            if not alive:
                self._thread = None
            return {"exited": not alive, **self._stats}
        return {"exited": True, **self._stats}

    def _run(self) -> None:
        while not self._stop.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                self.session.accept_envelope(item)
                self._stats["ok"] += 1
                if self._on_result is not None:
                    self._on_result(True, None)
            except Exception as exc:  # noqa: BLE001
                self._stats["failed"] += 1
                if self._on_result is not None:
                    self._on_result(False, exc)


__all__ = [
    "BufferImportTarget",
    "CodecImportSession",
    "CodecImportWorker",
    "EnvelopeError",
    "ImportTarget",
    "ReceivedMessage",
    "decode_envelope",
]
