# SPDX-License-Identifier: Apache-2.0
"""Owner-thread control of the GPU radix cache and its external linker."""

from __future__ import annotations

import logging
import threading
from array import array
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from itertools import islice

import msgspec
from sglang.srt.managers.kv_control.contracts import (
    ControlError,
    ExecutionUpdate,
    Location,
    PrefixTarget,
    Status,
    TargetOutcome,
    TokenRange,
    cache_compatibility,
    validated,
)
from sglang.srt.managers.kv_control.controller import ExecutionRequest
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import (
    BASE_COMPONENT_TYPE,
)

logger = logging.getLogger(__name__)


@dataclass
class _Hint:
    work: ExecutionRequest
    start: int
    future: Future[list[int] | None]


class UnifiedCacheExecutor:
    """One cache, namespace, epoch and owner thread with explicit capabilities.

    Cache reconstruction/reset invalidates this adapter. Construct a new adapter
    with the owner's new epoch after reset. Namespace changes also need a new
    cache configuration; a new control label cannot relabel existing KV.
    """

    def __init__(self, cache, *, engine_id: str, engine_epoch: str):
        self.cache = cache
        self.core = cache.tree_core
        self.control_state = getattr(self.core, "control_state", None)
        if self.control_state is None:
            raise ControlError("unsupported", "KV control is disabled")
        if threading.get_ident() != cache._kv_control_owner_thread:
            raise ControlError(
                "wrong_owner", "Bind cache control on the cache owner thread"
            )
        self.control_state.bind(engine_id, engine_epoch)
        self.config = self.control_state.config
        self.engine_id, self.engine_epoch = engine_id, engine_epoch
        windows = cache.window_slots()
        self.control_state.windows = {
            ct: cache.components[ct].full_window_pages * self.core.page_size
            for ct in windows
        }
        window_sizes = "+".join(
            str(cache.components[slot].sliding_window_size) for slot in windows
        )
        self.layout_id = "python:{}:p{}:w{}".format(
            "+".join(ct.name.lower() for ct in self.core.component_types),
            self.core.page_size,
            window_sizes or "0",
        )
        if cache.tp_world_size > 1:
            self.layout_id += f":tp{cache.tp_world_size}"
        self.generation = self.control_state.generation
        self._thread = threading.get_ident()
        self.cache_salt_transform = None
        self.protection = None
        self.max_pinned_gpu_ratio = 0.25
        self.max_hints = 4
        self.waiting_queue = ()
        self.max_prefetch_backlog_ratio: float | None = 1.0
        self.max_prefetch_lookahead_ratio: float | None = None
        self.prefetch_lookahead_requests: int = 1
        self._lookahead_hinted: OrderedDict[str, None] = OrderedDict()
        self.prepare_shards = lambda prepare: prepare()
        self.shard_values = lambda value: [value]
        self.all_shards_ready = bool
        self._jobs: dict[str, _Hint] = {}

    def _reason(self):
        if self.control_state.generation != self.generation:
            return "Cache generation changed; construct a new epoch-bound executor"
        return self.cache._kv_control_unsupported_reason

    def _check(self, target):
        if threading.get_ident() != self._thread:
            raise ControlError(
                "wrong_owner", "Cache control must run on its owning thread"
            )
        if (
            target.engine_epoch != self.engine_epoch
            or self.control_state.generation != self.generation
        ):
            raise ControlError("stale_epoch", "Cache control generation changed")
        if target.namespace != self.config.namespace:
            raise ControlError("incompatible_namespace", "Cache namespace differs")
        if reason := self._reason():
            raise ControlError("unsupported", reason)

    def capabilities(self):
        reason = self._reason()
        linker = (
            self.cache.linker.cache_linker if self.cache.linker and not reason else None
        )
        return {
            "namespace": self.config.namespace,
            "page_hashes": not reason,
            "pin_protections": (
                ({"tier": "gpu", "condition": "eviction_exclusion"},)
                if not reason and self.protection is not None
                else ()
            ),
            "engine_epoch": self.engine_epoch,
            "cache_generation": self.generation,
            "tree_core": "python",
            "layout_id": self.layout_id,
            "components": tuple(ct.name.lower() for ct in self.core.component_types),
            "directions": {
                "prefetch": (("storage_ssd", "storage_dram"),)
                if linker and linker.supports_storage_memory_prefetch()
                else (),
                "storage_backend": linker.storage_backend if linker else None,
                "page_alignment": self.core.page_size,
            },
            "reason": reason,
        }

    def _compatibility(self, content):
        compatibility = cache_compatibility(content)
        if compatibility.extra_key is not None or compatibility.is_multimodal:
            raise ControlError(
                "unsupported", "LoRA/extra-key and multimodal targets are unsupported"
            )
        if compatibility.layout_id not in (None, self.layout_id):
            raise ControlError("unsupported", "Unsupported cache layout")
        return msgspec.structs.replace(
            compatibility,
            layout_id=self.layout_id,
            cache_salt=self.cache_salt_transform(compatibility.cache_salt)
            if self.cache_salt_transform is not None
            else compatibility.cache_salt,
        )

    @property
    def protected_tokens(self):
        return self.control_state.pinned[BASE_COMPONENT_TYPE]

    def _prefix_key(self, target, *, clip=False):
        self._check(target)
        end = target.requested.end_token
        if target.requested.start_token:
            raise ControlError(
                "unsupported", "Control actions require a complete prefix"
            )
        if end % self.core.page_size and not clip:
            raise ControlError("unaligned", "Target prefix is not page aligned")
        compat = self._compatibility(target.content)
        return RadixKey(
            array("q", target.content.token_ids[:end]), cache_salt=compat.cache_salt
        )

    def _hash_salt(self, target):
        self._check(target)
        salt = target.content.compatibility.cache_salt or None
        return self.cache_salt_transform(salt) if self.cache_salt_transform else salt

    def _gpu_kv_capacity_tokens(self) -> int:
        allocator = self.cache.token_to_kv_pool_allocator
        return getattr(allocator, "size_full", allocator.size)

    def pin(self, *, ref, payload, scope):
        if self.protection is None:
            raise ControlError("unsupported", "PIN protection is unavailable")
        self.protection.progress()
        if getattr(payload, "mode", None) != "release" and not self.all_shards_ready(
            not self._queue_overloaded()
        ):
            return (
                ExecutionUpdate(
                    status=Status.DEFERRED, quiescent=True, code="queue_pressure"
                ),
                None,
            )

        def prepare():
            matched = scope.requested.end_token
            if isinstance(scope.content, PrefixTarget):
                hit = self.control_state.match(
                    scope.content.page_hashes[-1],
                    matched,
                    self._hash_salt(scope),
                    self.core.page_size,
                )
                if hit is None:
                    raise ControlError("missing", "PIN page is not resident on the GPU")
                leaf, trim = hit
            else:
                key = self._prefix_key(scope)
                found, leaf, physical_end = self.core.match_full_device_prefix(key)
                if found != matched:
                    raise ControlError(
                        "missing", "PIN prefix is not resident on the GPU"
                    )
                trim = physical_end - matched
            node = self.core.node_by_id(leaf)
            extra = {}
            for ct, part, width in self.control_state.segments(node, trim):
                data = part.component_data[ct]
                if data.value is None:
                    raise ControlError(
                        "missing", "PIN window is not resident on the GPU"
                    )
                if not data.pin_ref:
                    extra[ct] = extra.get(ct, 0) + width
            for ct, additional in extra.items():
                if ct == BASE_COMPONENT_TYPE:
                    capacity = self._gpu_kv_capacity_tokens()
                else:
                    pool = self.cache.components[ct].window_sub_pool
                    capacity, _ = (
                        self.cache.token_to_kv_pool_allocator.window_capacity_and_available(
                            pool
                        )
                    )
                if self.control_state.pinned[ct] + additional > int(
                    capacity * self.max_pinned_gpu_ratio
                ):
                    raise ControlError("capacity", "GPU PIN budget exceeded")
            spans = {BASE_COMPONENT_TYPE: matched, **self.control_state.windows}
            outcomes = tuple(
                TargetOutcome(
                    coverage=TokenRange(
                        start_token=max(0, matched - span),
                        end_token=matched,
                        component=ct.name.lower(),
                    ),
                    coverage_kind="tokens" if ct == BASE_COMPONENT_TYPE else "window",
                    window_size=self.control_state.windows.get(ct),
                    status=Status.COMPLETED,
                    location=Location(tier="gpu", engine_id=self.engine_id),
                    completed_steps=("protection_active",),
                )
                for ct, span in spans.items()
            )
            return leaf, trim, outcomes

        def split(node, offset):
            prefix, action = self.core._split_node(node.key, node, offset)
            if action is not None:
                self.cache._apply_cache_action(action)
            return prefix

        def prepare_anchor():
            leaf, trim, outcome = self.prepare_shards(prepare)
            node = self.core.node_by_id(leaf)
            if trim:
                node = split(node, len(node.key) - trim)
            # Make each lock boundary exact before taking a native tree receipt.
            for span in sorted(set(self.control_state.windows.values())):
                cur = node
                while cur.parent is not None and span > len(cur.key):
                    span -= len(cur.key)
                    cur = cur.parent
                if cur.parent is not None and 0 < span < len(cur.key):
                    split(cur, len(cur.key) - span)
            return node.id, outcome

        return self.protection.apply(
            ref, payload, prepare_anchor, self.cache.session_refs.pin
        )

    def handoff_pin(self, handle, ticket):
        """Move one live receipt to an exact queued prefix, without a lock gap."""
        locks = self.control_state.locks
        receipt = locks.get(handle)
        if receipt is None:
            return None
        leaf = self.core.node_by_id(receipt.node_id)
        length = sum(
            width
            for ct, _, width in self.control_state.segments(leaf)
            if ct == BASE_COMPONENT_TYPE
        )
        for req in self.waiting_queue:
            ids = req.origin_input_ids
            if (
                not isinstance(ids, array)
                or req.cache_salt != leaf.key.cache_salt
                or req.extra_key is not None
                or req.media_prefix_identity.boundaries
                or len(ids) <= length
                or (req.return_logprob and 0 <= req.logprob_start_len < length)
            ):
                continue
            key = RadixKey.from_req(req, ids)
            node, end = leaf, length
            while node.parent is not None:
                end -= len(node.key)
                if node.key.match_at(key, end) != len(node.key):
                    break
                node = node.parent
            else:
                locks[ticket] = locks.pop(handle)
                return req
        return None

    def _queue_overloaded(self) -> bool:
        if self.max_prefetch_backlog_ratio is None or not self.waiting_queue:
            return False
        capacity = self._gpu_kv_capacity_tokens()
        if capacity <= 0:
            return False
        limit = capacity * self.max_prefetch_backlog_ratio
        backlog = 0
        for req in self.waiting_queue:
            token_ids = getattr(req, "origin_input_ids", None)
            if token_ids is not None:
                backlog += len(token_ids)
                if backlog > limit:
                    return True
        return False

    def _max_lookahead_pages(self) -> int | None:
        if self.max_prefetch_lookahead_ratio is None:
            return None
        capacity = self._gpu_kv_capacity_tokens()
        if capacity <= 0:
            return None
        return max(
            1, int(capacity * self.max_prefetch_lookahead_ratio) // self.core.page_size
        )

    def maybe_prefetch_queue_head(self) -> None:
        if self.prefetch_lookahead_requests <= 0 or not self.waiting_queue:
            return
        linker = self.cache.linker
        if linker is None or not linker.supports_storage_memory_prefetch():
            return
        max_pages = self._max_lookahead_pages()
        for req in islice(self.waiting_queue, self.prefetch_lookahead_requests):
            rid = getattr(req, "rid", None)
            if not rid or rid in self._lookahead_hinted:
                continue
            try:
                future = linker.prefetch_hit_to_storage_memory(
                    rid, max_pages=max_pages, limit=self.max_hints
                )
            except Exception:
                logger.debug("Queue head storage hint failed", exc_info=True)
                continue
            if future is None:
                continue
            self._lookahead_hinted[rid] = None
            if len(self._lookahead_hinted) > 512:
                self._lookahead_hinted.popitem(last=False)

    def _hint_suffix(self, work):
        target = work.target
        if not isinstance(target.content, PrefixTarget):
            key = self._prefix_key(
                target, clip=target.allow_clip and work.payload.allow_partial
            )
            return self.cache.linker.storage_hint_suffix(key)
        salt = self._hash_salt(target)
        page = self.core.page_size
        hashes = target.content.page_hashes
        for pages in range(len(hashes), 0, -1):
            hit = self.control_state.match(hashes[pages - 1], pages * page, salt, page)
            if hit is not None:
                leaf, trim = hit
                start = self.control_state.reusable(
                    self.core.node_by_id(leaf), trim, pages * page
                )
                return start, hashes[start // page :]
        return 0, hashes

    def start(self, work: ExecutionRequest) -> ExecutionUpdate:
        linker = self.cache.linker
        if linker is None:
            return ExecutionUpdate(status=Status.UNSUPPORTED, quiescent=True)
        if not self.all_shards_ready(not self._queue_overloaded()):
            return ExecutionUpdate(
                status=Status.DEFERRED, quiescent=True, code="queue_pressure"
            )
        try:
            start, hashes = self.prepare_shards(lambda: self._hint_suffix(work))
        except ControlError as error:
            return ExecutionUpdate(
                status=Status.REJECTED,
                quiescent=True,
                code=error.code,
                reason=str(error),
            )
        if not self.all_shards_ready(linker.hint_available(hashes, self.max_hints)):
            return ExecutionUpdate(
                status=Status.DEFERRED, quiescent=True, code="capacity"
            )
        if self.all_shards_ready(not hashes):
            return ExecutionUpdate(
                status=Status.MISSING, quiescent=True, code="no_uncached_storage_suffix"
            )
        try:
            if hashes:
                future = linker.submit_storage_hint(hashes)
            else:
                future = Future()
                future.set_result([])
        except Exception as exc:
            future = Future()
            future.set_exception(exc)
        self._jobs[work.ref.operation_id] = _Hint(work, start, future)
        return ExecutionUpdate(status=Status.RUNNING, quiescent=False)

    def poll(self, ref):
        job = self._jobs.get(ref.operation_id)
        if job is None:
            return ExecutionUpdate(status=Status.CANCELLED, quiescent=True)
        if not self.all_shards_ready(job.future.done()):
            return None
        del self._jobs[ref.operation_id]
        # Replicated pools have a single reader. Only intersect actual readers.
        failed = job.future.cancelled() or job.future.exception() is not None
        pages = None if failed else job.future.result()
        shards = self.shard_values((job.start, pages, failed))
        if any(error for _, _, error in shards):
            return ExecutionUpdate(
                status=Status.FAILED, quiescent=True, code="storage_hint_failed"
            )
        if any(start != job.start for start, _, _ in shards):
            return ExecutionUpdate(
                status=Status.DEFERRED, quiescent=True, code="shard_prefix_mismatch"
            )
        readers = [set(pages) for _, pages, _ in shards if pages is not None]
        common = set.intersection(*readers) if readers else set()
        end = min(
            job.start + max(common, default=0) * self.core.page_size,
            job.work.target.requested.end_token,
        )
        if end <= job.start:
            return ExecutionUpdate(
                status=Status.MISSING, quiescent=True, code="storage_prefix_missing"
            )
        complete = job.start == 0 and end == job.work.target.requested.end_token
        steps = ("storage_hint_submitted",)
        return ExecutionUpdate(
            status=Status.COMPLETED if complete else Status.PARTIAL,
            quiescent=True,
            target_outcomes=(
                TargetOutcome(
                    coverage=TokenRange(
                        start_token=job.start, end_token=end, component="full"
                    ),
                    location=validated(job.work.payload.destination, Location),
                    completed_steps=steps,
                    status=Status.COMPLETED,
                ),
            ),
            completed_steps=steps,
        )

    def cancel(self, ref):
        # Hint jobs can share a worker future; let it drain for other callers.
        return self.poll(ref)
