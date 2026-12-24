# SPDX-License-Identifier: Apache-2.0

"""Opt-in host-side KV index bookkeeping for fresh static paged pools."""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


def bookkeeping_req_to_token(req_to_token_pool) -> torch.Tensor:
    """The request-to-token tensor used by scheduler/tree bookkeeping.

    Returns the host mirror when host-side bookkeeping is active on a
    ``ReqToTokenPool``, and ``req_to_token_pool.req_to_token`` otherwise.
    """
    if (
        isinstance(req_to_token_pool, ReqToTokenPool)
        and req_to_token_pool.req_to_token_host is not None
    ):
        return req_to_token_pool.req_to_token_host
    return req_to_token_pool.req_to_token


def use_host_indices(
    allocator: BaseTokenToKVPoolAllocator,
    req_to_token_pool: ReqToTokenPool,
) -> None:
    """Enable host-side index bookkeeping on a fresh static allocator and table.

    Must be called before the first allocation and before building the prefix
    cache. Device tables stay in place and receive mirrored writes on every
    publication.
    """
    if type(req_to_token_pool) is not ReqToTokenPool:
        raise ValueError(
            "host indices require ReqToTokenPool, got "
            f"{type(req_to_token_pool).__name__}"
        )
    if allocator.storage is not None:
        raise ValueError("host indices do not support unified memory storage")
    if allocator.page_size <= 1:
        raise ValueError(
            f"host indices require page_size > 1, got {allocator.page_size}"
        )
    if not allocator.supports_host_index_bookkeeping():
        raise ValueError(
            f"allocator {type(allocator).__name__} does not support host indices"
        )
    if allocator.host_indices and req_to_token_pool.req_to_token_host is not None:
        return
    if allocator.host_indices or req_to_token_pool.req_to_token_host is not None:
        raise RuntimeError(
            "host indices must be enabled on the allocator and request table together"
        )
    if len(req_to_token_pool.free_slots) != req_to_token_pool.size:
        raise RuntimeError("host indices must be enabled on a fresh request table")
    allocator._enable_host_indices()
    req_to_token_pool._enable_host_indices()
