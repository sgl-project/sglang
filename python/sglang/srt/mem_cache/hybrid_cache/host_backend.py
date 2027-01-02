from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import TypeVar

import msgspec

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host.base import HostKVCache

_Pool = TypeVar("_Pool", bound=HostKVCache)
_construction: ContextVar[tuple[HiCacheHostBackend, ExitStack] | None] = ContextVar(
    "hicache_host_construction", default=None
)


@contextmanager
def host_pool_scope(backend: HiCacheHostBackend | None):
    if backend is None and _construction.get() is None:
        yield
        return
    rollback = ExitStack()
    token = _construction.set((backend, rollback) if backend is not None else None)
    try:
        yield
    except BaseException:
        rollback.close()
        raise
    finally:
        _construction.reset(token)


def hand_off_host_pools() -> None:
    # Controller construction can start workers that retain the whole group.
    scope = _construction.get()
    if scope is not None:
        _, rollback = scope
        rollback.pop_all()


def build_host_pool(name: PoolName, native: type[_Pool], /, *args, **kwargs) -> _Pool:
    scope = _construction.get()
    if scope is None:
        return native(*args, **kwargs)
    backend, rollback = scope
    cls = backend.pool_classes.get(name)
    if cls is None or not issubclass(cls, native):
        raise TypeError(f"HiCache {name} requires a {native.__name__} subclass.")
    pool = cls(*args, **kwargs)
    rollback.callback(pool.destroy)
    return pool


class HiCacheHostBackend(msgspec.Struct, frozen=True, kw_only=True):
    """Host pool classes for one tree.

    Supply a class for each active role. Each class receives its native
    family's constructor arguments and inherits its transfer contract.
    """

    pool_classes: Mapping[PoolName, type[HostKVCache]]
