"""Lazy PD transfer backends shared by SGLang and sglang.srt.plugins."""

from __future__ import annotations

import enum
from functools import cache
from typing import TYPE_CHECKING, Callable

import msgspec

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import (
        BaseKVBootstrapServer,
        BaseKVManager,
        BaseKVReceiver,
        BaseKVSender,
    )


class TransportId(enum.IntEnum):
    FAKE = 0
    MOONCAKE = 1
    NIXL = 2
    MORI = 3
    ASCEND = 4


class TransferBackendClasses(msgspec.Struct, frozen=True, kw_only=True):
    manager: type[BaseKVManager]
    sender: type[BaseKVSender]
    receiver: type[BaseKVReceiver]
    bootstrap_server: type[BaseKVBootstrapServer] | None


TRANSFER_BACKEND_CHOICES: list[str] = []
_transport_ids: dict[str, int] = {}
_loaders: dict[str, Callable[[], TransferBackendClasses]] = {}


def register_transfer_backend(
    name: str,
    loader: Callable[[], TransferBackendClasses],
    *,
    transport_id: int | None = None,
) -> None:
    """Register a CLI choice and load its classes once per process on first use."""
    if not name or name.strip() != name:
        raise ValueError(f"Invalid PD transfer backend name {name!r}")
    if name in TRANSFER_BACKEND_CHOICES:
        raise ValueError(f"PD transfer backend {name!r} is already registered")
    if transport_id is not None:
        if not isinstance(transport_id, TransportId) and (
            not isinstance(transport_id, int) or not 128 <= transport_id <= 255
        ):
            raise ValueError("Plugin transport IDs must be integers in [128, 255]")
        if transport_id in _transport_ids.values():
            raise ValueError(f"PD transport ID {transport_id} is already registered")
        _transport_ids[name] = transport_id
    _loaders[name] = cache(loader)
    TRANSFER_BACKEND_CHOICES.append(name)


def get_transport_id(name: str) -> int:
    try:
        return _transport_ids[name]
    except KeyError:
        raise ValueError(
            f"CommonKVManager requires a transport_id for backend {name!r}. "
            "Pass transport_id when calling register_transfer_backend."
        ) from None


def get_transfer_backend_loader(name: str) -> Callable[[], TransferBackendClasses]:
    try:
        return _loaders[name]
    except KeyError:
        raise ValueError(f"Unsupported transfer backend: {name}") from None


def _load_mooncake() -> TransferBackendClasses:
    from sglang.srt.disaggregation import mooncake

    return TransferBackendClasses(
        manager=mooncake.MooncakeKVManager,
        sender=mooncake.MooncakeKVSender,
        receiver=mooncake.MooncakeKVReceiver,
        bootstrap_server=mooncake.MooncakeKVBootstrapServer,
    )


def _load_nixl() -> TransferBackendClasses:
    from sglang.srt.disaggregation import nixl

    return TransferBackendClasses(
        manager=nixl.NixlKVManager,
        sender=nixl.NixlKVSender,
        receiver=nixl.NixlKVReceiver,
        bootstrap_server=nixl.NixlKVBootstrapServer,
    )


def _load_ascend() -> TransferBackendClasses:
    from sglang.srt.disaggregation import ascend

    return TransferBackendClasses(
        manager=ascend.AscendKVManager,
        sender=ascend.AscendKVSender,
        receiver=ascend.AscendKVReceiver,
        bootstrap_server=ascend.AscendKVBootstrapServer,
    )


def _load_fake() -> TransferBackendClasses:
    from sglang.srt.disaggregation import fake

    return TransferBackendClasses(
        manager=fake.FakeKVManager,
        sender=fake.FakeKVSender,
        receiver=fake.FakeKVReceiver,
        bootstrap_server=None,
    )


def _load_mori() -> TransferBackendClasses:
    from sglang.srt.disaggregation import mori

    return TransferBackendClasses(
        manager=mori.MoriKVManager,
        sender=mori.MoriKVSender,
        receiver=mori.MoriKVReceiver,
        bootstrap_server=mori.MoriKVBootstrapServer,
    )


register_transfer_backend("mooncake", _load_mooncake, transport_id=TransportId.MOONCAKE)
register_transfer_backend("nixl", _load_nixl, transport_id=TransportId.NIXL)
register_transfer_backend("ascend", _load_ascend, transport_id=TransportId.ASCEND)
register_transfer_backend("fake", _load_fake, transport_id=TransportId.FAKE)
register_transfer_backend("mori", _load_mori, transport_id=TransportId.MORI)
# The config hook normalizes this CLI alias to Mooncake before resolution.
TRANSFER_BACKEND_CHOICES.append("mooncake_tcp")
