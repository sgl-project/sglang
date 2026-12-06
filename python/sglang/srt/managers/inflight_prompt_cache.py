"""Keep duplicate prompts out of prefill while their first copy is in flight.

The radix cache cannot expose a request's KV until its prefill has completed.
This gate lets the normal cache lookup handle followers after that checkpoint,
without publishing unwritten KV or changing the cache's ownership rules.
"""

from __future__ import annotations

from typing import Any


class InflightPromptCache:
    def __init__(self, tree_cache, page_size: int, min_uncached_tokens: int = 32):
        self._tree_cache = tree_cache
        self._page_size = page_size
        self._leaders: dict[tuple[Any, Any, int, int], Any] = {}
        self._min_uncached_tokens = min_uncached_tokens

    @staticmethod
    def _key(req: Any) -> tuple[Any, Any, int, int] | None:
        # Token equality alone is insufficient for inputs whose embeddings or
        # state differ, even if the same placeholder token IDs are present.
        if (
            req.skip_radix_cache_insert
            or req.return_logprob
            or req.output_ids
            or req.multimodal_inputs is not None
            or req.input_embeds is not None
            or req.positional_embed_overrides is not None
            or req.session is not None
            or req.beam_group is not None
            or req.is_retracted
            or len(req.origin_input_ids) < 2
        ):
            return None
        ids = req.origin_input_ids
        return (req.extra_key, req.cache_salt, len(ids), hash(ids.tobytes()))

    @staticmethod
    def _done(req: Any) -> bool:
        return (
            req.prefix_len >= len(req.origin_input_ids)
            or req.is_retracted
            or (req.finished() and req.kv.is_kv_released)
        )

    def prune(self) -> None:
        for key, leader in list(self._leaders.items()):
            if self._done(leader):
                del self._leaders[key]

    def should_wait(self, req: Any) -> bool:
        if not self._leaders:
            return False
        key = self._key(req)
        if key is None:
            return False
        leader = self._leaders.get(key)
        if (
            leader is None
            or leader is req
            or leader.origin_input_ids != req.origin_input_ids
        ):
            return False
        if self._done(leader):
            del self._leaders[key]
            return False
        prompt_len = len(req.origin_input_ids)
        reusable = min(
            req._compute_max_prefix_len(prompt_len),
            prompt_len - self._tree_cache.window_reprefill_tail_tokens(req),
        )
        reusable -= reusable % self._page_size
        return reusable - req.prefix_len >= self._min_uncached_tokens

    def admit(self, req: Any, *, is_chunked: bool) -> None:
        if is_chunked:
            return
        key = self._key(req)
        if key is not None:
            self._leaders.setdefault(key, req)
