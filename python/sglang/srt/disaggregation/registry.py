"""Process-local PD transfer backends registered by sglang.srt.plugins."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Callable

import msgspec

from sglang.srt.arg_groups.choices import (
    DISAGG_TRANSFER_BACKEND_CHOICES,
    add_disagg_transfer_backend_choices,
)

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import BaseKVBootstrapServer
    from sglang.srt.disaggregation.common.conn import (
        CommonKVManager,
        CommonKVReceiver,
        CommonKVSender,
    )


class TransferBackendClasses(msgspec.Struct, frozen=True, kw_only=True):
    manager: type[CommonKVManager]
    sender: type[CommonKVSender]
    receiver: type[CommonKVReceiver]
    bootstrap_server: type[BaseKVBootstrapServer]


_loaders: dict[str, Callable[[], TransferBackendClasses]] = {}


def register_transfer_backend(
    name: str, loader: Callable[[], TransferBackendClasses]
) -> None:
    """Register a CLI choice and load its classes once per process on first use."""
    if not name or name.strip() != name:
        raise ValueError(f"Invalid PD transfer backend name {name!r}")
    if name in DISAGG_TRANSFER_BACKEND_CHOICES:
        raise ValueError(f"PD transfer backend {name!r} is already registered")
    _loaders[name] = cache(loader)
    add_disagg_transfer_backend_choices([name])


def load_transfer_backend(name: str) -> TransferBackendClasses | None:
    loader = _loaders.get(name)
    return loader() if loader is not None else None
