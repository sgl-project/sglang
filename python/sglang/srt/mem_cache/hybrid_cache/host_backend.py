from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, TypeVar

import msgspec
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import (
        UnifiedRadixCache,
        _NodeBackupSpec,
    )

logger = logging.getLogger(__name__)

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
    """Host pool classes and optional pre-submission decisions for one tree.

    Supply a class for each active role. Each class receives its native
    family's constructor arguments and inherits its transfer contract.
    A backup decision covers a write-through batch (KV tokens, state slots).
    A load decision borrows KV and state host indices, possibly repeated.
    Callbacks must have no side effects. Any rank can decline the operation.
    """

    pool_classes: Mapping[PoolName, type[HostKVCache]]
    allow_backup: Callable[[int, int], bool] | None = None
    allow_load: Callable[[torch.Tensor, tuple[torch.Tensor, ...]], bool] | None = None

    def check_admission(self, cache: UnifiedRadixCache) -> None:
        from sglang.srt.runtime_context import get_memory, get_parallel

        if cache.tp_world_size > 1:
            # All ranks must enter the same set of optional admission votes.
            hooks = torch.tensor(
                [self.allow_backup is not None, self.allow_load is not None],
                dtype=torch.int32,
                device="cpu",
            )
            torch.distributed.all_reduce(hooks, group=cache.tp_group)
            if any(n not in (0, cache.tp_world_size) for n in hooks.tolist()):
                raise ValueError(
                    "HiCache admission callbacks must agree across TP ranks."
                )
        if self.allow_backup is None and self.allow_load is None:
            return
        if cache.pp_size != 1 or get_parallel().attn_cp_size != 1:
            raise ValueError("HiCache admission does not support PP or attention CP.")
        if get_memory().hicache_host_memory_mode != "cache":
            raise ValueError("HiCache admission requires cache mode.")
        if self.allow_backup is not None and (
            get_memory().hicache_write_policy == "write_back"
            or cache._mamba_host_only_checkpoint()
        ):
            raise ValueError(
                "Backup admission requires write-through without host-only checkpoints."
            )

    def admit_backup(
        self, cache: UnifiedRadixCache, batch: list[_NodeBackupSpec]
    ) -> bool:
        if self.allow_backup is None:
            return True
        tokens = sum(len(spec.device_value) for spec in batch)
        states = sum(
            len(transfer.device_indices)
            for spec in batch
            for transfer in spec.comp_xfers.get(ComponentType.MAMBA, ())
        )
        return _agree(cache, self.allow_backup, tokens, states)

    def admit_load(
        self,
        cache: UnifiedRadixCache,
        kv_indices: torch.Tensor,
        comp_xfers: dict[ComponentType, list[PoolTransfer]],
        *,
        eligible: bool,
    ) -> bool:
        if self.allow_load is None:
            return eligible
        states = tuple(
            transfer.host_indices
            for transfer in comp_xfers.get(ComponentType.MAMBA, ())
        )
        return _agree(cache, self.allow_load, kv_indices, states, eligible=eligible)


def _agree(
    cache: UnifiedRadixCache, decide: Callable[..., bool], *args, eligible: bool = True
) -> bool:
    # A local quota rejection or callback failure must join the same vote.
    try:
        allowed = eligible and decide(*args)
        if type(allowed) is not bool:
            raise TypeError("Host admission must return a bool.")
        if cache.tp_world_size == 1:
            return allowed
        vote = int(allowed)
    except Exception:
        if cache.tp_world_size == 1:
            raise
        logger.exception("Host transfer admission failed")
        vote = -1
    decision = torch.tensor([vote], dtype=torch.int32, device="cpu")
    cache._all_reduce_attn_groups(decision, torch.distributed.ReduceOp.MIN)
    if decision[0] < 0:
        raise RuntimeError("Host transfer admission failed on a cache rank.")
    return bool(decision[0])
