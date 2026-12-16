"""UniBoost decode time-slicing for first-token-starved waiters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.runtime_context import get_serving

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


def is_preemptible(req: Req, *, quantum_tokens: int, max_per_req: int) -> bool:
    # retract_decode aborts beam groups instead of retracting them, and an
    # input_embeds request that has streamed output cannot re-prefill.
    if req.finished() or req.beam_group is not None or not req.resumable_by_reprefill:
        return False
    # A streaming-session turn parks its KV row in the session slot on release,
    # so releasing it frees nothing.
    if req.session is not None and req.session.streaming:
        return False
    # Resume relies on checkpointing decoded KV; the checkpoint of a bidir
    # request stops at its bidirectional prefix.
    if (
        req.skip_radix_cache_insert
        or req.bidir_prefix_len >= 0
        or (req.reasoning_tokens > 0 and get_serving().strip_thinking_cache)
    ):
        return False
    if req.num_preemptions >= max_per_req:
        return False
    # The quantum doubles per release, so every request keeps progressing.
    decoded = len(req.output_ids) - req.preempt_resume_output_len
    return decoded >= quantum_tokens << req.num_preemptions


class PrefixReleaseBudget:
    """Track virtual unlocks without changing the live tree."""

    def __init__(self, tree_cache: BasePrefixCache) -> None:
        self.tree_cache = tree_cache
        self.released_locks = {}
        self.retained_nodes = set()

    def retain_prefix(self, handle: object) -> int:
        """Keep a new match pinned and return its previously evictable tokens."""
        evictable = 0
        for node, tokens, refs in self.tree_cache.full_lock_path(handle):
            if node not in self.retained_nodes and refs == 0:
                evictable += tokens
            self.retained_nodes.add(node)
        return evictable

    def release(self, victim: Req) -> int:
        """Count the private tail and edges whose last lock this release drops."""
        freed = victim.kv.kv_allocated_len - victim.kv.cache_protected_len
        for node, tokens, refs in self.tree_cache.full_lock_path(victim.last_node):
            released = self.released_locks.get(node, 0) + 1
            self.released_locks[node] = released
            if released == refs and node not in self.retained_nodes:
                freed += tokens
        return freed
