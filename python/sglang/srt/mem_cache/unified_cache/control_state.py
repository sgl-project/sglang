# SPDX-License-Identifier: Apache-2.0
"""Generation and configuration for the cache's single control owner."""

from __future__ import annotations

from collections import Counter
from threading import get_ident

from sglang.srt.managers.kv_control.contracts import (
    CacheControlConfig,
    ControlError,
    Identifier,
    validated,
)
from sglang.srt.mem_cache.allocator.page_interleave import (
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.unified_cache.component_type import BASE_COMPONENT_TYPE


class CacheControlState:
    def __init__(self, config: CacheControlConfig):
        self.config = config
        self.generation = 0
        self.pages = {}
        self.windows = {}
        self.pinned = Counter()
        self.locks = {}
        self._binding: tuple[str, str] | None = None
        self._binding_generation = -1

    def bind(self, engine_id: str, engine_epoch: str):
        binding = validated(engine_id, Identifier), validated(engine_epoch, Identifier)
        if self._binding is not None:
            same_generation = self._binding_generation == self.generation
            if same_generation and binding != self._binding:
                raise ControlError(
                    "busy", "Reset the cache before changing its control owner or epoch"
                )
            if not same_generation and engine_epoch == self._binding[1]:
                raise ControlError(
                    "stale_epoch", "Cache reset requires a fresh control epoch"
                )
        self._binding, self._binding_generation = binding, self.generation

    def reset(self):
        self.generation += 1
        self.pages.clear()
        self.pinned.clear()
        self.locks.clear()

    def reusable(self, node, trim, length):
        """Back up to the last endpoint with every required window resident."""
        if not self.windows:
            return length
        covered = 0
        while node.parent is not None:
            width = len(node.key) - trim
            if any(
                covered < span and node.component_data[ct].value is None
                for ct, span in self.windows.items()
            ):
                length -= covered + width
                covered = 0
            else:
                covered += width
                if covered >= max(self.windows.values()):
                    break
            node, trim = node.parent, 0
        return length

    def segments(self, node, trim=0):
        """FULL covers the entire path. Each window only needs its aligned tail."""
        covered = 0
        while node.parent is not None:
            width = len(node.key) - trim
            yield BASE_COMPONENT_TYPE, node, width
            for ct, span in self.windows.items():
                if covered < span:
                    yield ct, node, min(width, span - covered)
            covered += width
            node, trim = node.parent, 0

    def account(self, leaf, delta):
        # Normal tree lock receipts enforce eviction exclusion. The separate
        # count charges overlapping control leases only once per component.
        for ct, node, width in self.segments(leaf):
            data = node.component_data[ct]
            data.pin_ref += delta
            assert data.pin_ref >= 0
            if data.pin_ref == (1 if delta > 0 else 0):
                self.pinned[ct] += delta * width

    def index(self, node):
        # A split moves only the prefix. Distances from the end of the
        # remaining suffix stay valid, including for compressed radix nodes.
        for offset, digest in enumerate(reversed(node.hash_value or ())):
            self.pages[digest] = (node, offset)

    def discard(self, node):
        for digest in node.hash_value or ():
            self.pages.pop(digest, None)

    def match(self, digest, length, salt, page_size):
        entry = self.pages.get(digest)
        if entry is None:
            return None
        leaf, offset = entry
        if leaf.key.cache_salt != salt or leaf.key.extra_key is not None:
            return None
        trim = offset * page_size
        node = leaf
        total = -trim
        while node.parent is not None:
            if node.evicted:
                return None
            total += len(node.key)
            node = node.parent
        if total == length:
            return leaf.id, trim
        return None


def control_owner(params):
    reason = ""
    owner = get_ident() if params.kv_control_config is not None else None
    if params.kv_control_config is not None:
        if params.is_eagle or params.pp_size != 1 or params.attn_cp_size != 1:
            reason = "Speculative, pipeline and context parallel caches are unsupported"
        elif (
            params.mtp_draft_device_pools
            or params.mtp_draft_mamba_pools
            or params.enable_mamba_extra_buffer
            or params.enable_mamba_extra_buffer_lazy
            or params.decoder_swa_bounded_replay
            or not params.swa_gates_prefix_match
            or page_interleave_shard_size(params.token_to_kv_pool_allocator) > 1
        ):
            reason = "Auxiliary/draft/sharded cache layouts are unsupported"
    return owner, reason
