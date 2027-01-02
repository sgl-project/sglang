"""Cross-node GPUDirect RDMA :class:`PeerTransport` backed by Mooncake TransferEngine."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import torch

from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    KVTransferEngine,
    TransferIntent,
)
from sglang.srt.mem_cache.storage.supernode.transport import PeerTransport, _row_runs

logger = logging.getLogger(__name__)

_DEFAULT_MAX_BATCH_SIZE = 4096
# Cap total bytes per synchronous RDMA batch call to avoid Mooncake's quadratic
# completion-polling overhead on multi-GB batches while sustaining NIC line rate.
_DEFAULT_MAX_BATCH_BYTES = 512 * 1024 * 1024
_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "hostname",
        "ib_device",
        "max_batch_size",
        "max_batch_bytes",
        "intent",
        "standalone",
    }
)


def _parse_intent(value: Any) -> TransferIntent | None:
    if value is None or isinstance(value, TransferIntent):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("", "none"):
            return None
        try:
            return TransferIntent(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Mooncake RDMA transport 'intent' must be 'foreground', 'background', "
                f"or None, got {value!r}"
            ) from exc
    raise ValueError(
        f"Mooncake RDMA transport 'intent' must be a string or None, got {value!r}"
    )


def _default_ib_device() -> str | None:
    try:
        from sglang.srt.runtime_context import get_disagg

        return get_disagg().disaggregation_ib_device
    except Exception:
        return None


def _resolve_transfer_engine(
    *,
    device: int,
    hostname: str | None,
    ib_device: str | None,
    standalone: bool,
) -> KVTransferEngine:
    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
        MooncakeTransferEngine,
        get_ib_devices_for_gpu,
        get_mooncake_transfer_engine,
        init_mooncake_transfer_engine,
    )
    from sglang.srt.environ import envs
    from sglang.srt.utils.network import get_local_ip_auto

    if not standalone:
        shared = get_mooncake_transfer_engine()
        if shared is not None:
            return shared

    resolved_hostname = hostname or get_local_ip_auto()
    resolved_ib_device = ib_device if ib_device is not None else _default_ib_device()
    if standalone:
        backend = envs.SGLANG_MOONCAKE_TRANSFER_ENGINE.get()
        if backend == "te":
            return MooncakeTransferEngine(
                hostname=resolved_hostname,
                gpu_id=device,
                ib_device=resolved_ib_device,
            )
        if backend == "tent":
            from sglang.srt.distributed.device_communicators.tent_transfer_engine import (
                TentTransferEngine,
            )

            return TentTransferEngine(
                hostname=resolved_hostname,
                ib_device=get_ib_devices_for_gpu(resolved_ib_device, device),
                gpu_id=device,
            )
        raise ValueError(
            f"SGLANG_MOONCAKE_TRANSFER_ENGINE must be 'te' or 'tent', got {backend!r}"
        )
    return init_mooncake_transfer_engine(
        hostname=resolved_hostname,
        gpu_id=device,
        ib_device=resolved_ib_device,
    )


class MooncakeRdmaPeerTransport(PeerTransport):
    """Cross-node GPUDirect RDMA peer KV pull via Mooncake :class:`KVTransferEngine`.

    Reuses the process-wide shared Mooncake engine initialized for PD
    disaggregation when present (zero extra QPs or HCA setup), or lazily
    initializes one for standalone cluster-wide HBM sharing.

    Each exported pool tensor is registered with Mooncake and described as
    ``(session_id, data_ptr, nbytes)``. Regions already registered by PD
    disaggregation are detected via :meth:`KVTransferEngine.try_register` so
    teardown never deregisters shared PD buffers.
    """

    def __init__(
        self,
        device: int,
        config: dict[str, Any] | None = None,
        *,
        transfer_engine: KVTransferEngine | None = None,
    ):
        if config is not None and not isinstance(config, dict):
            raise ValueError(
                "Mooncake RDMA peer transport config must be a JSON object"
            )
        cfg = dict(config or {})
        unknown = cfg.keys() - _ALLOWED_CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"Unknown Mooncake RDMA peer transport options: {sorted(unknown)}"
            )

        max_batch_size = cfg.get("max_batch_size", _DEFAULT_MAX_BATCH_SIZE)
        if (
            isinstance(max_batch_size, bool)
            or not isinstance(max_batch_size, int)
            or max_batch_size <= 0
        ):
            raise ValueError(
                "Mooncake RDMA peer transport 'max_batch_size' must be a positive integer"
            )

        max_batch_bytes = cfg.get("max_batch_bytes", _DEFAULT_MAX_BATCH_BYTES)
        if (
            isinstance(max_batch_bytes, bool)
            or not isinstance(max_batch_bytes, int)
            or max_batch_bytes <= 0
        ):
            raise ValueError(
                "Mooncake RDMA peer transport 'max_batch_bytes' must be a positive integer"
            )

        standalone = cfg.get("standalone", False)
        if not isinstance(standalone, bool):
            raise ValueError(
                "Mooncake RDMA peer transport 'standalone' must be a boolean"
            )

        hostname = cfg.get("hostname")
        if hostname is not None and (
            not isinstance(hostname, str) or not hostname.strip()
        ):
            raise ValueError(
                "Mooncake RDMA peer transport 'hostname' must be a non-empty string"
            )

        ib_device = cfg.get("ib_device")
        if ib_device is not None and not isinstance(ib_device, str):
            raise ValueError(
                "Mooncake RDMA peer transport 'ib_device' must be a string or None"
            )

        self.device = device
        self.max_batch_size = max_batch_size
        self.max_batch_bytes = max_batch_bytes
        self.intent = _parse_intent(cfg.get("intent", TransferIntent.FOREGROUND))
        self.engine = (
            transfer_engine
            if transfer_engine is not None
            else _resolve_transfer_engine(
                device=device,
                hostname=hostname.strip() if hostname else None,
                ib_device=ib_device,
                standalone=standalone,
            )
        )
        self.session_id = self.engine.get_session_id()
        if not isinstance(self.session_id, str) or not self.session_id:
            raise RuntimeError("Mooncake transfer engine returned an empty session_id")

        self._exports: dict[tuple[int, int], tuple[str, int, int]] = {}
        self._owned_registrations: set[tuple[int, int]] = set()
        logger.info(
            "MooncakeRdmaPeerTransport ready: device=%d session_id=%s ib_device=%r "
            "intent=%s standalone=%s",
            self.device,
            self.session_id,
            self.engine.get_ib_device(),
            self.intent.value if self.intent is not None else None,
            standalone,
        )

    def validate_endpoints(self, endpoints: Sequence[str]) -> None:
        for address in endpoints:
            if not isinstance(address, str) or not address.strip():
                raise ValueError("Peer control endpoint must be a non-empty string")
            if not os.path.isabs(address) and ":" not in address:
                raise ValueError(
                    f"Mooncake RDMA peer endpoint must be 'host:port' or a Unix socket path, "
                    f"got {address!r}"
                )

    def export(self, tensor: torch.Tensor) -> tuple[str, int, int]:
        if not tensor.is_contiguous():
            raise ValueError("Mooncake RDMA sharing requires contiguous pool buffers")
        address = int(tensor.data_ptr())
        nbytes = int(tensor.nbytes)
        key = (address, nbytes)
        if key not in self._exports:
            if nbytes > 0:
                # try_register returns False when PD disaggregation already
                # registered this KV pool on the shared TransferEngine.
                if self.engine.try_register(address, nbytes):
                    self._owned_registrations.add(key)
            self._exports[key] = (self.session_id, address, nbytes)
        return self._exports[key]

    def copy(
        self,
        source_rows: Sequence[int],
        target_rows: Sequence[int],
        entry: Any,
        buffers: Sequence[Any],
        stream: Any,
    ) -> int:
        if len(source_rows) != len(target_rows):
            raise ValueError("Peer row count differs from local allocation")
        metadata = [record for component in entry.buffer_meta for record in component]
        if len(metadata) != len(buffers):
            raise ValueError("Peer buffer count differs from local pool")
        if not source_rows:
            return 0

        row_step = entry._row_span
        runs = list(_row_runs(source_rows, target_rows, row_step))
        lowest_src, highest_src = min(source_rows), max(source_rows)
        lowest_dst = min(target_rows)
        if lowest_src < 0 or lowest_dst < 0:
            raise ValueError("Invalid peer allocation range or row layout")

        remote_session_id: str | None = None
        local_addrs: list[int] = []
        remote_addrs: list[int] = []
        lengths: list[int] = []
        total = 0

        for (target_base, stride, row_size), descriptor in zip(
            metadata, buffers, strict=True
        ):
            if not isinstance(descriptor, (tuple, list)) or len(descriptor) != 3:
                raise ValueError(
                    "Invalid Mooncake RDMA buffer descriptor; expected "
                    "(session_id, address, nbytes)"
                )
            remote_session, remote_base, limit = descriptor
            if (
                not isinstance(remote_session, str)
                or not remote_session
                or isinstance(remote_base, bool)
                or not isinstance(remote_base, int)
                or remote_base < 0
                or isinstance(limit, bool)
                or not isinstance(limit, int)
                or limit < 0
            ):
                raise ValueError("Invalid Mooncake RDMA buffer descriptor fields")
            if remote_session_id is None:
                remote_session_id = remote_session
            elif remote_session != remote_session_id:
                raise ValueError("Peer buffer descriptors span multiple RDMA sessions")
            if row_size != stride * row_step:
                raise ValueError("Invalid peer allocation range or row layout")
            # Elided zero-size layers (e.g. DSA index-K) carry no bytes to pull.
            if row_size == 0 and limit == 0:
                continue
            if limit == 0 or highest_src * stride + row_size > limit:
                raise ValueError("Invalid peer allocation range or row layout")

            for source, target, rows in runs:
                count = rows * row_size
                local_ptr = target_base + target * stride
                remote_ptr = remote_base + source * stride
                remaining = count
                while remaining > 0:
                    chunk = min(remaining, self.max_batch_bytes)
                    local_addrs.append(local_ptr)
                    remote_addrs.append(remote_ptr)
                    lengths.append(chunk)
                    local_ptr += chunk
                    remote_ptr += chunk
                    remaining -= chunk
                total += count

        if not local_addrs:
            return 0
        assert remote_session_id is not None

        # Mooncake RDMA reads execute from the host thread outside CUDA stream
        # ordering; flush any prior work enqueued on `stream` before pulling.
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()

        n = len(local_addrs)
        start = 0
        while start < n:
            end = start
            batch_bytes = 0
            while end < n and (end - start) < self.max_batch_size:
                length = lengths[end]
                if end > start and batch_bytes + length > self.max_batch_bytes:
                    break
                batch_bytes += length
                end += 1
            ret = self.engine.batch_transfer_sync_read(
                remote_session_id,
                local_addrs[start:end],
                remote_addrs[start:end],
                lengths[start:end],
                intent=self.intent,
            )
            if ret < 0:
                raise RuntimeError(
                    f"Mooncake RDMA batch read from {remote_session_id!r} failed "
                    f"(ret={ret}, slices={end - start})"
                )
            start = end

        return total

    def close(self) -> None:
        # PeerTransport.close() releases imported remote mappings (called by
        # PeerTier both on peer restart and on shutdown). Mooncake manages peer
        # connections internally, and local exported MRs must remain registered
        # across peer restarts so subsequent reads keep working.
        pass

    def deregister_exports(self) -> None:
        """Permanently deregister pool regions owned exclusively by this transport."""
        if not self._owned_registrations:
            self._exports.clear()
            return
        ptrs = [ptr for ptr, _ in self._owned_registrations]
        ret = self.engine.batch_deregister(ptrs)
        if ret != 0:
            logger.warning(
                "Mooncake RDMA peer transport failed to deregister %d regions (ret=%d)",
                len(ptrs),
                ret,
            )
        self._owned_registrations.clear()
        self._exports.clear()
