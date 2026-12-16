"""EPD text-prefix prewarm: prefill an image request's leading text while its images encode.

A language-side image request waits in the scheduler until the encoder's
embeddings arrive, so its whole prompt prefill starts only after the encode.
On a prefill server the tokenizer also submits an internal text-only request
for the page-aligned prompt prefix before the first image placeholder. It runs
while the encoder works and leaves that prefix in the radix cache; the real
request, released only after the prewarm has finished and inserted its KV, then
matches the prefix like any multi-turn prefix hit and prefills just the image
span and what follows it. The real request's ids, positions and image spans are
unchanged; only the text before the first image can be reused.

Reported cached tokens stay what the cache genuinely held: the real request's
count excludes the tokens its own prewarm computed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Dict, Sequence

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX
from sglang.srt.runtime_context import get_context, get_parallel

logger = logging.getLogger(__name__)

PREWARM_RID_SUFFIX = "_epdpfx"
# Arbitrary: a shorter prefix is not worth a second request.
_MIN_PREFIX_TOKENS = 512
# Arbitrary: the longest an image request with ready embeddings waits for its prewarm.
_MAX_HOLD_S = 5.0


def prewarm_prefix_len(
    input_ids: Sequence[int], *, image_token_id: int, page_size: int, min_tokens: int
) -> int:
    """Page-aligned length of the text before the first image placeholder, or 0."""
    try:
        first = input_ids.index(image_token_id)
    except ValueError:
        return 0
    aligned = first // page_size * page_size
    return aligned if aligned >= max(min_tokens, page_size) else 0


class EpdPrefixPrewarmLauncher:
    """Tokenizer side: decide, build and fire the prewarm of one image request."""

    def __init__(self, *, image_token_id: int, page_size: int):
        self.image_token_id = image_token_id
        self.page_size = page_size
        self._room = 0
        self._tasks: set = set()
        logger.info(
            "EPD prefix prewarm on: image_token_id=%s page=%d min_tokens=%d",
            image_token_id,
            page_size,
            _MIN_PREFIX_TOKENS,
        )

    def maybe_launch(self, obj, tokenized_obj, generate_fn: Callable) -> None:
        """Fire the prewarm for ``obj`` (already tokenized, waiting for encoder
        embeddings) and stamp its rid on ``tokenized_obj``."""
        if (
            not tokenized_obj.need_wait_for_mm_inputs
            or tokenized_obj.input_ids is None
            or obj.session_params
            or obj.input_embeds is not None
            or obj.return_logprob
        ):
            return
        n = prewarm_prefix_len(
            tokenized_obj.input_ids,
            image_token_id=self.image_token_id,
            page_size=self.page_size,
            min_tokens=_MIN_PREFIX_TOKENS,
        )
        if n == 0:
            return
        prewarm = self._build(obj, list(tokenized_obj.input_ids[:n]))
        tokenized_obj.epd_prewarm_rid = prewarm.rid
        task = asyncio.create_task(self._drain(generate_fn(prewarm), prewarm.rid))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _build(self, obj, prefix_ids):
        from sglang.srt.managers.io_struct import GenerateReqInput

        # Under follow_bootstrap_room DP routing (routed_dp_rank is None), align
        # the synthetic prewarm room modulo dp_size so the prewarm lands on the
        # same DP prefill worker as the image request without forcing routed_dp_rank.
        room = self._room
        bootstrap_room = getattr(obj, "bootstrap_room", None)
        if (
            obj.routed_dp_rank is None
            and isinstance(bootstrap_room, int)
            and not isinstance(bootstrap_room, bool)
        ):
            dp_size = _dp_size()
            if dp_size > 1:
                room += (bootstrap_room - room) % dp_size
        self._room = room + 1

        # Prefill-only: a fake transfer, but (unlike other fake-bootstrap requests)
        # the scheduler keeps its radix insert.
        prewarm = GenerateReqInput(
            rid=f"{obj.rid}{PREWARM_RID_SUFFIX}",
            input_ids=prefix_ids,
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
            stream=False,
            log_metrics=False,
            lora_path=obj.lora_path,
            extra_key=obj.extra_key,
            cache_salt=obj.cache_salt,
            priority=obj.priority,
            routed_dp_rank=obj.routed_dp_rank,
            bootstrap_host=FAKE_BOOTSTRAP_HOST,
            bootstrap_port=obj.bootstrap_port,
            bootstrap_room=room,
            epd_prefix_prewarm=True,
        )
        return prewarm

    @staticmethod
    async def _drain(gen, rid: str) -> None:
        try:
            async for _ in gen:
                pass
        except Exception as e:  # The real request proceeds without the prewarm.
            logger.warning("EPD prefix prewarm %s failed: %s", rid, e)


def _dp_size() -> int:
    parallel = get_parallel()
    if (
        "dp_size" in parallel._overrides
        or "dp_size" in parallel._stamp
        or "attn_dp_size" in parallel._overrides
        or "attn_dp_size" in parallel._stamp
        or get_context().is_config_namespace_published("parallel")
    ):
        return parallel.num_dp_ranks
    return 1


def _credit_prewarm(req, prewarm) -> None:
    # Only credit prewarm tokens when the main request shares the prewarm's
    # cache namespace (cache_salt, extra_key, and leading media_prefix_identity);
    # otherwise prewarm KV is disjoint and crediting it would falsely subtract
    # from an independent main-request cache hit.
    if (getattr(prewarm, "cache_salt", None) or None) != (
        getattr(req, "cache_salt", None) or None
    ) or getattr(prewarm, "extra_key", None) != getattr(req, "extra_key", None):
        return
    prefix_len = len(prewarm.origin_input_ids)
    prewarm_identity = (
        getattr(prewarm, "media_prefix_identity", None) or EMPTY_MEDIA_PREFIX
    )
    req_identity = getattr(req, "media_prefix_identity", None) or EMPTY_MEDIA_PREFIX
    shared_len = prewarm_identity.common_prefix(req_identity, 0, prefix_len)
    if shared_len == 0 and prefix_len > 0:
        return
    # Tokens [prewarm.cached_tokens, shared_len) were computed by the
    # prewarm for its image request, not served by the cache.
    req.already_computed = max(0, shared_len - prewarm.cached_tokens)
    req.epd_prewarmed = True


def settle_late_prewarm(req) -> None:
    """At an image request's first chunk: a prewarm it stopped waiting for counts as
    computed, not cached, if it has released its KV into the radix cache by now."""
    prewarm = req.epd_late_prewarm
    req.epd_late_prewarm = None
    if EpdPrefixPrewarmRegistry.prewarm_done(prewarm):
        _credit_prewarm(req, prewarm)


class EpdPrefixPrewarmRegistry:
    """Scheduler side: track prewarm requests, hold their image request until the
    prewarm's KV is in the radix cache, and keep its cached-token count genuine.

    Hold decisions only read request state that every rank of a waiting list
    advances in the same scheduler iteration; the caller still folds them into
    the rank-wide status reduction.
    """

    def __init__(self):
        self.max_hold_s = _MAX_HOLD_S
        self._prewarms: Dict[str, Any] = {}
        self._created: Dict[str, float] = {}

    def on_new_req(self, req, recv_req) -> None:
        if recv_req.epd_prefix_prewarm:
            req.epd_prefix_prewarm = True
            # A fake-bootstrap request normally skips the radix insert.
            req.skip_radix_cache_insert = False
            self._prewarms[req.rid] = req
            self._created[req.rid] = time.monotonic()
            self._expire()
            return
        prewarm_rid = recv_req.epd_prewarm_rid
        if prewarm_rid is None:
            return
        prewarm = self._prewarms.pop(prewarm_rid, None)
        self._created.pop(prewarm_rid, None)
        if prewarm is None:
            return
        if self.prewarm_done(prewarm):
            _credit_prewarm(req, prewarm)
        else:
            # Released after max_hold_s: the prewarm may still land in the radix
            # cache before this request's first chunk (settle_late_prewarm).
            req.epd_late_prewarm = prewarm

    def discard_for(self, recv_req) -> None:
        """Drop a pending prewarm association if its image request aborts early."""
        if not self._prewarms:
            return
        prewarm_rid = getattr(recv_req, "epd_prewarm_rid", None)
        if prewarm_rid is not None:
            self._prewarms.pop(prewarm_rid, None)
            self._created.pop(prewarm_rid, None)

    def should_hold(self, recv_req) -> bool:
        if not self._prewarms:
            return False
        prewarm_rid = recv_req.epd_prewarm_rid
        prewarm = self._prewarms.get(prewarm_rid) if prewarm_rid else None
        if prewarm is None or self.prewarm_done(prewarm):
            return False
        return time.monotonic() - self._created[prewarm_rid] < self.max_hold_s

    @staticmethod
    def prewarm_done(req) -> bool:
        return req.finished() and req.kv.is_kv_released

    def _expire(self) -> None:
        """Forget prewarms whose image request never came (aborted)."""
        now = time.monotonic()
        stale = [
            rid
            for rid, t in self._created.items()
            if now - t > 4 * self.max_hold_s + 60
            and self.prewarm_done(self._prewarms[rid])
        ]
        for rid in stale:
            self._prewarms.pop(rid, None)
            self._created.pop(rid, None)
