"""Persistent local queue identities, independent of upstream ListKind values."""

from enum import Enum, auto


class LocalListKind(Enum):
    CARRY = auto()
    PENDING_PREFILL = auto()
    PAUSED_DECODE = auto()
