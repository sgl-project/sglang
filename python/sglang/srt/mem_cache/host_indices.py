# SPDX-License-Identifier: Apache-2.0

"""Opt-in host index bookkeeping for fresh paged KV pools.

``use_host_indices(allocator, request_table)`` switches a fresh paged (or
paged full + sliding-window) allocator and its ``ReqToTokenPool`` to keep the
free pages, the request table and the full-to-SWA map on the host. The device
request table and device SWA map stay, and every host publication writes both.

Supported: static decoder-only models, ordinary extend and one-token decode,
with a ``UnifiedRadixCache`` (or a subclass that declares support). The caller
must not enable speculative decoding, beam search, PD transfer, hierarchical
cache, context parallelism or unified memory; the allocation entry points
reject the ones they can see before mutating anything.

All owners share one ``HostIndexState``. A failure that leaves partially
mutated host or device state latches it; after that every host entry point and
host view accessor raises ``HostIndexStateError`` and the process has to
restart. Recoverable publication failures are undone instead and do not latch.

Consumers read the host views through ``host_index_views`` once per step,
before any early return, and do not keep the returned tensors across steps.
"""

from __future__ import annotations

import contextlib
from typing import Callable, NamedTuple, Optional

import torch


class HostIndexStateError(RuntimeError):
    """Host index state may be partially mutated; restart before reuse."""


class HostIndexState:
    """The one failure latch shared by an allocator, its leaves and its table."""

    __slots__ = ("failed", "_owners")

    def __init__(self) -> None:
        self.failed = False
        self._owners: tuple = ()

    def check(self) -> None:
        if self.failed:
            raise HostIndexStateError(
                "host index state failed; restart before reusing this state"
            )

    def fail(self) -> None:
        if self.failed:
            return
        self.failed = True
        for owner in self._owners:
            owner._drop_host_index_views()

    @contextlib.contextmanager
    def mutation(self):
        """Run steps after the first mutation: any exception latches."""
        try:
            yield
        except HostIndexStateError:
            self.fail()
            raise
        except Exception as error:
            self.fail()
            raise HostIndexStateError(
                "host index update failed after mutation; restart before reusing "
                "this state"
            ) from error
        except BaseException:
            self.fail()
            raise

    def undo(self, restore: Callable[[], None]) -> None:
        """Restore after a failed step; a failing restore latches."""
        try:
            restore()
        except HostIndexStateError:
            self.fail()
            raise
        except BaseException as error:
            self.fail()
            raise HostIndexStateError(
                "host index rollback failed; restart before reusing this state"
            ) from error


class _FailedHostIndexView:
    """Stands in for a host view after the latch: every use raises."""

    __slots__ = ()

    def _raise(self, *args, **kwargs):
        raise HostIndexStateError(
            "host index state failed; restart before reusing this state"
        )

    __getitem__ = __setitem__ = __len__ = __iter__ = _raise

    def __getattr__(self, name):
        self._raise()


FAILED_HOST_INDEX_VIEW = _FailedHostIndexView()
_NO_STATE = contextlib.nullcontext()


def mutation_guard(state: Optional[HostIndexState]):
    return _NO_STATE if state is None else state.mutation()


def check_host_index_state(owner) -> None:
    state = getattr(owner, "_host_index_state", None)
    if state is not None:
        state.check()


def fail_host_index_state(owner) -> None:
    state = getattr(owner, "_host_index_state", None)
    if state is not None:
        state.fail()


def _owners_of(allocator, request_table) -> tuple:
    member_factory = getattr(allocator, "host_index_allocators", None)
    members = member_factory() if member_factory is not None else ()
    return (allocator, *members, request_table)


def validate_host_index_mode(allocator, request_table) -> None:
    """Raise unless host mode is off for all owners, or on for all with one
    shared, healthy state."""
    owners = _owners_of(allocator, request_table)
    states = [getattr(owner, "_host_index_state", None) for owner in owners]
    if all(state is None for state in states):
        return
    for state in states:
        if state is not None:
            state.check()
    if any(state is not states[0] for state in states):
        raise RuntimeError(
            "host indices must be enabled for the allocator and request table together"
        )


def use_host_indices(allocator, request_table) -> None:
    """Enable host bookkeeping on fresh owners before first allocation and
    before the prefix cache is built.

    Ordinary exceptions restore the owners' activation fields. Activation must
    not race allocation.
    """
    validate_host_index_mode(allocator, request_table)
    if getattr(request_table, "_host_index_state", None) is not None:
        return
    for owner, kind in ((request_table, "request table"), (allocator, "allocator")):
        supports = getattr(owner, "supports_host_index_bookkeeping", None)
        if supports is None or not supports():
            raise ValueError(
                f"this {kind} implementation does not support host indices"
            )
    reason = context_parallel_mode()
    if reason is not None:
        raise ValueError(f"host indices do not support {reason}")
    request_table.validate_host_indices()
    allocator.validate_host_indices()
    owners = _owners_of(allocator, request_table)
    missing = object()
    snapshots = tuple(
        {
            name: getattr(owner, name, missing)
            for name in owner._host_index_activation_fields()
        }
        for owner in owners
    )
    state = HostIndexState()
    try:
        allocator._use_host_indices(state)
        request_table._use_host_indices(state)
        state._owners = owners
        validate_host_index_mode(allocator, request_table)
    except Exception:
        for owner, snapshot in zip(owners, snapshots):
            for name, value in snapshot.items():
                if value is missing:
                    if name in vars(owner):
                        delattr(owner, name)
                else:
                    setattr(owner, name, value)
        raise


class HostIndexViews(NamedTuple):
    req_to_token: torch.Tensor
    full_to_swa_index_mapping: Optional[torch.Tensor]


def host_index_views(request_table, allocator) -> Optional[HostIndexViews]:
    """This step's checked host views, or None when host indices are off.

    Raises ``HostIndexStateError`` once the shared state has failed. Call it
    at the start of each plan; do not cache the tensors across steps.
    """
    validate_host_index_mode(allocator, request_table)
    if getattr(request_table, "_host_index_state", None) is None:
        return None
    mapping = (
        allocator.full_to_swa_index_mapping
        if getattr(allocator, "has_window_pool", False)
        else None
    )
    return HostIndexViews(request_table.req_to_token_host, mapping)


def context_parallel_mode() -> Optional[str]:
    """The context parallelism host indices refuse, or None.

    Activation and both allocation entry points ask, on every device. A
    process that has not published or stated its parallel widths (reading
    ``dcp_enabled`` raises ``RuntimeError``) runs without decode context
    parallelism; the entry points ask again once a server has published them.
    """
    from sglang.srt.layers.cp.base import is_cp_sharded_padded
    from sglang.srt.runtime_context import get_parallel

    if is_cp_sharded_padded():
        return "context-parallel sharded KV"
    try:
        dcp_enabled = get_parallel().dcp_enabled
    except RuntimeError:
        return None
    return "decode context parallelism" if dcp_enabled else None
