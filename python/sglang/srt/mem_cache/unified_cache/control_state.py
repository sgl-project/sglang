# SPDX-License-Identifier: Apache-2.0
"""Generation and configuration for the cache's single control owner."""

from __future__ import annotations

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


class CacheControlState:
    def __init__(self, config: CacheControlConfig):
        self.config = config
        self.generation = 0
        self.pages = {}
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
