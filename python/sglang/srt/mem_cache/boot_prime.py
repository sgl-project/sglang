"""Boot-prime driver: fill the L2 host pool from L3 before the engine is ready.

The lazy storage path is request-coupled: a request allocates a host bounce,
queues a ``PrefetchOperation``, and the scheduler drains its completion a step
later. At boot nothing has been requested yet, so a fresh replica starts with an
empty L2 even when L3 holds the hot working set. This driver does the same
L3 -> L2 transfer without a request, in bulk, on the scheduler thread:

1. load a candidate page list (``--boot-prime-candidates-file``),
2. allocate host-pool slots a batch at a time (``STORAGE_BATCH_SIZE`` pages),
3. call the controller's page-get function (``batch_get_v1`` under the
   zero-copy backends) to fill those slots,
4. hand the successful span to ``tree_core.insert_host`` so the pages become
   ordinary host-backed radix nodes (which also emits ``BlockStored(CPU)`` for
   the router),
5. stop at the time budget, and let the lazy path continue afterwards.

The driver runs after ``get_init_info()`` is sent and before
``dispatch_event_loop`` starts, so it sits on the readiness path: ``/ready``
flips only after prime-done or budget-expiry. Every failure is fail-open -- the
replica logs and serves cold/partial instead of refusing to start.

Consensus hazard: the primed span must be identical on every rank that shares
the tree, otherwise a later batch touches different nodes per rank. Each batch
therefore MIN-reduces both the per-batch page count and the stop/budget flag
through the cache's ``_all_reduce_attn_groups`` helper, exactly as the lazy
prefetch path reduces its completion counts.

Candidate format (v1): a JSON list of hex page hashes, or a list of objects
``{"hash": <hex>, "token_ids": [int, ...]}``. Production will feed this from a
cache-hit oracle; until then the hash-only form is expanded into a deterministic
synthetic token key so the pages are still inserted and counted. An optional
top-level ``{"pages": [...]}`` wrapper is accepted.
"""

from __future__ import annotations

import heapq
import json
import logging
import os
import time
from array import array
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import BASE_COMPONENT_TYPE

logger = logging.getLogger(__name__)

DEFAULT_MAX_PAGES = 4096
DEFAULT_TIME_BUDGET_S = 15.0
DEFAULT_CANDIDATE_LIMIT = 256
MAX_CANDIDATE_LIMIT = 4096

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


@dataclass(frozen=True)
class BootPrimeConfig:
    """Knobs for one boot-prime run."""

    enabled: bool = False
    max_pages: int = DEFAULT_MAX_PAGES
    time_budget_s: float = DEFAULT_TIME_BUDGET_S
    candidates_file: str | None = None

    @classmethod
    def from_memory(cls, memory: Any) -> BootPrimeConfig:
        return cls(
            enabled=bool(getattr(memory, "enable_boot_prime", False)),
            max_pages=max(
                0, int(getattr(memory, "boot_prime_max_pages", DEFAULT_MAX_PAGES))
            ),
            time_budget_s=max(
                0.0,
                float(
                    getattr(
                        memory,
                        "boot_prime_time_budget_s",
                        DEFAULT_TIME_BUDGET_S,
                    )
                ),
            ),
            candidates_file=getattr(memory, "boot_prime_candidates_file", None),
        )


@dataclass(frozen=True)
class BootPrimeCandidate:
    """One page to pull from L3."""

    page_hash: str
    # Present when the candidate source knows the page's tokens; absent in the
    # v1 hash-only form.
    token_ids: tuple[int, ...] | None = None


@dataclass
class BootPrimeStats:
    """Outcome of one boot-prime run, for logging and tests."""

    candidates: int = 0
    pages_loaded: int = 0
    batches: int = 0
    elapsed_s: float = 0.0
    error: str | None = None


class _BootPrimeOperation:
    """Minimal stand-in for a prefetch operation.

    ``_generic_page_get`` polls ``is_terminated`` between pages; the zero-copy
    path only reads ``request_id`` for its warning text.
    """

    request_id = "boot-prime"

    def __init__(self, deadline: float) -> None:
        self._deadline = deadline

    def is_terminated(self) -> bool:
        return time.monotonic() >= self._deadline


def _coerce_hash(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    page_hash = value.strip().lower()
    if not page_hash:
        return None
    try:
        bytes.fromhex(page_hash)
    except ValueError:
        return None
    return page_hash


def _coerce_token_ids(value: Any, page_size: int) -> tuple[int, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != page_size:
        return None
    tokens = []
    for token in value:
        if isinstance(token, bool) or not isinstance(token, int):
            return None
        if not (_INT64_MIN <= token <= _INT64_MAX):
            return None
        tokens.append(token)
    return tuple(tokens)


def load_candidates(path: str | None, page_size: int) -> list[BootPrimeCandidate]:
    """Read the candidate page list. Missing/empty/invalid input means no-op."""
    if not path:
        return []
    if not os.path.isfile(path):
        logger.info("boot-prime: candidates file %s not found; nothing to prime", path)
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        logger.warning(
            "boot-prime: could not read candidates file %s", path, exc_info=True
        )
        return []

    if isinstance(payload, dict):
        for key in ("pages", "candidates"):
            if key in payload:
                payload = payload[key]
                break
        else:
            payload = []
    if not isinstance(payload, list):
        logger.warning("boot-prime: candidates file %s is not a JSON list", path)
        return []

    candidates: list[BootPrimeCandidate] = []
    seen: set[str] = set()
    for entry in payload:
        token_ids = None
        if isinstance(entry, str):
            page_hash = _coerce_hash(entry)
        elif isinstance(entry, dict):
            page_hash = _coerce_hash(entry.get("hash") or entry.get("page_hash"))
            raw_tokens = entry.get("token_ids")
            if raw_tokens is None:
                raw_tokens = entry.get("tokens")
            if raw_tokens is not None:
                token_ids = _coerce_token_ids(raw_tokens, page_size)
        else:
            continue
        if page_hash is None or page_hash in seen:
            continue
        seen.add(page_hash)
        candidates.append(BootPrimeCandidate(page_hash=page_hash, token_ids=token_ids))
    return candidates


def _synthetic_token_ids(page_hash: str, page_size: int) -> tuple[int, ...]:
    """Deterministic page-sized token block derived from a page hash.

    Only used by the v1 hash-only candidate form. The cache-hit oracle will
    supply the real tokens; this keeps the inserted key page-aligned until then.
    """
    digest = bytes.fromhex(page_hash)
    words = [
        int.from_bytes(digest[i : i + 8], "little", signed=True)
        for i in range(0, len(digest) - 7, 8)
    ]
    if not words:
        words = [int.from_bytes(digest.ljust(8, b"\0")[:8], "little", signed=True)]
    return tuple(words[i % len(words)] for i in range(page_size))


def _build_radix_key(
    candidates: list[BootPrimeCandidate], page_size: int, is_bigram: bool
) -> RadixKey:
    tokens: list[int] = []
    for candidate in candidates:
        if candidate.token_ids is not None:
            tokens.extend(candidate.token_ids)
        else:
            tokens.extend(_synthetic_token_ids(candidate.page_hash, page_size))
    if is_bigram:
        # A bigram key carries one boundary token past the logical units.
        tokens.append(tokens[-1] if tokens else 0)
    return RadixKey(token_ids=array("q", tokens), is_bigram=is_bigram)


class BootPrimeDriver:
    """Request-less L3 -> L2 prime, driven once from ``run_event_loop``."""

    def __init__(
        self,
        config: BootPrimeConfig,
        all_reduce: Callable[[torch.Tensor, Any], None] | None = None,
    ) -> None:
        self.config = config
        self._all_reduce = all_reduce
        self._reduce = all_reduce

    @classmethod
    def from_memory(
        cls,
        memory: Any,
        all_reduce: Callable[[torch.Tensor, Any], None] | None = None,
    ) -> BootPrimeDriver:
        return cls(BootPrimeConfig.from_memory(memory), all_reduce=all_reduce)

    def run(
        self, controller: Any, tree_core: Any, scheduler: Any = None
    ) -> BootPrimeStats:
        stats = BootPrimeStats()
        if not self.config.enabled:
            return stats
        start = time.monotonic()
        try:
            self._run(controller, tree_core, scheduler, stats, start)
        except Exception as exc:  # Fail open: a prime bug must not block serving.
            stats.error = repr(exc)
            logger.warning(
                "boot-prime failed after %d pages; serving cold/partial",
                stats.pages_loaded,
                exc_info=True,
            )
        stats.elapsed_s = time.monotonic() - start
        rate = stats.pages_loaded / stats.elapsed_s if stats.elapsed_s > 0 else 0.0
        logger.info(
            "boot-prime: primed %d/%d candidate pages in %.2fs (%.1f pages/s)",
            stats.pages_loaded,
            stats.candidates,
            stats.elapsed_s,
            rate,
        )
        return stats

    def _run(
        self,
        controller: Any,
        tree_core: Any,
        scheduler: Any,
        stats: BootPrimeStats,
        start: float,
    ) -> None:
        if controller is None or tree_core is None:
            logger.info("boot-prime: hierarchical cache not enabled; skipping")
            return
        if not getattr(controller, "enable_storage", False) or (
            getattr(controller, "storage_backend", None) is None
        ):
            logger.info("boot-prime: no L3 storage backend; skipping")
            return
        page_size = int(controller.page_size)
        if page_size <= 0:
            logger.info("boot-prime: invalid page size %d; skipping", page_size)
            return

        candidates = load_candidates(self.config.candidates_file, page_size)
        if self.config.max_pages:
            candidates = candidates[: self.config.max_pages]
        stats.candidates = len(candidates)
        if not candidates:
            logger.info("boot-prime: no candidate pages; serving cold")
            return

        self._reduce = self._resolve_reduce(scheduler)
        is_bigram = bool(getattr(tree_core, "is_eagle", False))
        deadline = start + self.config.time_budget_s
        root = tree_core.root_node_handle()
        offset = 0

        while offset < len(candidates):
            # Budget and stop flag are MIN-reduced so every rank leaves together.
            if not self._min_reduce(1 if time.monotonic() < deadline else 0):
                break
            batch_pages = min(STORAGE_BATCH_SIZE, len(candidates) - offset)
            batch_pages = self._min_reduce(batch_pages)
            if batch_pages <= 0:
                break

            batch = candidates[offset : offset + batch_pages]
            host_indices = None
            actual_pages = batch_pages
            while actual_pages > 0:
                host_indices = controller.mem_pool_host.alloc(actual_pages * page_size)
                if host_indices is not None:
                    actual_pages = min(
                        actual_pages, int(host_indices.numel()) // page_size
                    )
                    break
                actual_pages //= 2
            # The host pool can be sized differently per rank; shrink to the
            # smallest allocation before touching storage.
            actual_pages = self._min_reduce(actual_pages)
            if actual_pages <= 0:
                if host_indices is not None:
                    controller.mem_pool_host.free(host_indices)
                break
            keep = actual_pages * page_size
            if host_indices.numel() > keep:
                controller.mem_pool_host.free(host_indices[keep:])
                host_indices = host_indices[:keep]

            hashes = [candidate.page_hash for candidate in batch[:actual_pages]]
            operation = _BootPrimeOperation(deadline)
            try:
                hit_pages = controller.page_get_func(
                    operation, hashes, host_indices, None
                )
            except Exception:
                # Nothing references the bounce yet; return it before failing open.
                controller.mem_pool_host.free(host_indices)
                raise
            hit_pages = max(0, min(int(hit_pages), actual_pages))
            # The page-get functions stop at the first miss, so the hit span is
            # a prefix. MIN-reduce it: every rank inserts the same span.
            hit_pages = self._min_reduce(hit_pages)
            if hit_pages < actual_pages:
                controller.mem_pool_host.free(host_indices[hit_pages * page_size :])
                host_indices = host_indices[: hit_pages * page_size]

            if hit_pages > 0:
                key = _build_radix_key(batch[:hit_pages], page_size, is_bigram)
                insert_result = tree_core.insert_host(
                    root, key, host_indices, hashes[:hit_pages]
                )
                stats.batches += 1
                prefix_len = int(getattr(insert_result, "prefix_len", 0) or 0)
                if getattr(insert_result, "host_insert_dropped", False):
                    controller.mem_pool_host.free(host_indices)
                else:
                    if prefix_len > 0:
                        # Already host-backed: release the duplicate slots.
                        controller.mem_pool_host.free(host_indices[:prefix_len])
                    stats.pages_loaded += max(0, hit_pages - prefix_len // page_size)

            # Skip the first failed page, keep the rest of the list eligible.
            offset += hit_pages + (1 if hit_pages < actual_pages else 0)

    def _resolve_reduce(
        self, scheduler: Any
    ) -> Callable[[torch.Tensor, Any], None] | None:
        if self._all_reduce is not None:
            return self._all_reduce
        tree_cache = getattr(scheduler, "tree_cache", None)
        reduce_fn = getattr(tree_cache, "_all_reduce_attn_groups", None)
        return reduce_fn if callable(reduce_fn) else None

    def _min_reduce(self, value: int) -> int:
        if self._reduce is None:
            return value
        tensor = torch.tensor([value], dtype=torch.int64)
        self._reduce(tensor, torch.distributed.ReduceOp.MIN)
        return int(tensor.item())


# ---------------------------------------------------------------------------
# Candidate source: dump the engine's own hot pages
# ---------------------------------------------------------------------------
#
# The driver's file is a stand-in for the cache-hit oracle. An engine that
# already holds the working set is a better oracle than any external process:
# its radix tree knows both the token span and the storage hash of every
# page. ``/get_boot_prime_candidates`` therefore walks the tree on the
# scheduler thread (the tree has no locks and only that thread mutates it) and
# emits the hottest host- or L3-backed pages in the loader's own shape.


def clamp_candidate_limit(limit: int) -> int:
    return max(0, min(int(limit), MAX_CANDIDATE_LIMIT))


def _iter_python_pages(
    tree_core: Any, page_size: int
) -> Iterator[tuple[tuple[int, ...], str, Any]]:
    """DFS the pure-Python tree; yield (order_key, page_hash, page_tokens)."""
    root = tree_core.root_node
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.children.values())
        if node is root:
            continue
        # HOST-backed (L2) or confirmed in the external L3 linker.
        if not (
            node.component_data[BASE_COMPONENT_TYPE].host_value is not None
            or node.external_cache_stored
        ):
            continue
        hashes = node.hash_value
        key = node.key
        if not hashes or key is None:
            continue
        tokens = key.raw_token_ids()
        for page_index, page_hash in enumerate(hashes):
            start = page_index * page_size
            page_tokens = tokens[start : start + page_size]
            if len(page_tokens) != page_size:
                continue
            # Recency first, then reuse count, then a deterministic tie-break.
            yield (
                (node.last_access_time, node.hit_count, node.id, -page_index),
                page_hash,
                page_tokens,
            )


def _iter_rust_pages(
    tree_core: Any, page_size: int
) -> Iterator[tuple[tuple[int, ...], str, Any]]:
    """Walk the native core through its inspection accessors."""
    for node_id in tree_core.all_node_ids():
        if tree_core.is_root(node_id):
            continue
        if not (
            tree_core.is_backuped(node_id)
            or tree_core.node_is_external_cache_stored(node_id)
        ):
            continue
        hashes = tree_core.get_hash_values(node_id)
        if not hashes:
            continue
        tokens = tree_core.node_token_ids(node_id)
        hit_count = tree_core.node_hit_count(node_id)
        for page_index, page_hash in enumerate(hashes):
            start = page_index * page_size
            page_tokens = tokens[start : start + page_size]
            if len(page_tokens) != page_size:
                continue
            # The native core exposes no access tick; reuse count, then
            # creation order (node ids are monotonic) is its hotness proxy.
            yield (
                (hit_count, node_id, -page_index),
                page_hash,
                page_tokens,
            )


def iter_boot_prime_pages(
    tree_core: Any, page_size: int
) -> Iterator[tuple[tuple[int, ...], str, Any]]:
    """Every host-/L3-backed page with an opaque hotness key (higher is hotter)."""
    if tree_core is None or page_size <= 0:
        return
    if hasattr(tree_core, "all_node_ids"):
        yield from _iter_rust_pages(tree_core, page_size)
    else:
        yield from _iter_python_pages(tree_core, page_size)


def collect_boot_prime_candidates(
    tree_core: Any, limit: int, page_size: int
) -> list[dict[str, Any]]:
    """The hottest ``limit`` pages in the shape ``BootPrimeDriver`` loads."""
    limit = clamp_candidate_limit(limit)
    if tree_core is None or limit <= 0 or page_size <= 0:
        return []
    hottest = heapq.nlargest(
        limit,
        iter_boot_prime_pages(tree_core, page_size),
        key=lambda page: page[0],
    )
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _, page_hash, page_tokens in hottest:
        if page_hash in seen:
            continue
        seen.add(page_hash)
        candidates.append(
            {"hash": page_hash, "token_ids": [int(token) for token in page_tokens]}
        )
    return candidates


def merge_boot_prime_candidate_dumps(
    dumps: list[dict[str, Any]] | None, limit: int
) -> dict[str, Any]:
    """Merge the per-DP-rank dumps into one response, deduped by page hash."""
    limit = clamp_candidate_limit(limit)
    page_size = 0
    model = ""
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dump in dumps or ():
        if not dump:
            continue
        if not page_size:
            page_size = int(dump.get("page_size") or 0)
        if not model:
            model = str(dump.get("model") or "")
        for candidate in dump.get("candidates") or ():
            page_hash = candidate.get("hash") if isinstance(candidate, dict) else None
            if not isinstance(page_hash, str) or page_hash in seen:
                continue
            if len(candidates) >= limit:
                break
            seen.add(page_hash)
            candidates.append(
                {
                    "hash": page_hash,
                    "token_ids": [
                        int(token) for token in candidate.get("token_ids") or ()
                    ],
                }
            )
        if len(candidates) >= limit:
            break
    return {"page_size": page_size, "model": model, "candidates": candidates}
