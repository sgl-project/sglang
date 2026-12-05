"""Process-wide so it need not thread through the autograd entry points. Set
before the first kernel compile; it keys the forward compile cache.
"""

from __future__ import annotations

_batch_invariant = False
# Split-KV size in keys for batch-invariant forwards that request num_splits=0
# (auto); 0 keeps them on one split.
_split_kv_size = 0


def set_batch_invariant(enabled: bool, split_kv_size: int = 0) -> None:
    global _batch_invariant, _split_kv_size
    _batch_invariant = bool(enabled)
    _split_kv_size = int(split_kv_size) if enabled else 0


def is_batch_invariant() -> bool:
    return _batch_invariant


def batch_invariant_split_kv_size() -> int:
    return _split_kv_size
