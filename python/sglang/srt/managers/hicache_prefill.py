"""Admission for one detached dense HiCache transfer on a single GPU."""

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import (
    get_disagg,
    get_lora,
    get_memory,
    get_parallel,
    get_schedule,
)


class DetachedHiCachePrefill:
    def __init__(self, cache, mode, min_tokens, max_tokens, min_ready_tokens=1):
        if not 0 < min_tokens <= max_tokens:
            raise ValueError(
                "Expected 0 < hicache_prefill_min_tokens <= hicache_prefill_max_tokens"
            )
        self.cache = cache
        self.mode = mode
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        if min_ready_tokens < 1:
            raise ValueError("hicache_prefill_min_ready_tokens must be positive")
        self.min_ready_tokens = min_ready_tokens
        self.pending_anchor = None
        self.pending_prefix = None
        self.pending_handle = None

    @classmethod
    def for_cache(cls, cache, *, uses_speculation, uses_diffusion, is_multimodal):
        schedule = get_schedule()
        parallel = get_parallel()
        memory = get_memory()
        if not (
            parallel.tp_size == parallel.pp_size == parallel.dp_size == 1
            and memory.enable_hierarchical_cache
            and type(cache) is UnifiedRadixCache
            and set(cache.tree_components) == {ComponentType.FULL}
            and cache.buffer_pipeline is None
            and cache.linker is None
            and memory.hicache_storage_backend is None
            and not memory.enable_unified_memory
            and not uses_diffusion
            and not memory.enable_hisparse
            and not uses_speculation
            and schedule.schedule_policy == "fcfs"
            and not schedule.enable_priority_scheduling
            and not get_lora().enable_lora
            and not is_multimodal
            and get_disagg().disaggregation_mode == "null"
        ):
            raise ValueError(
                "Detached prefill requires single-GPU dense native HiCache and ordinary FCFS."
            )
        return cls(
            cache,
            memory.hicache_prefill_admission,
            memory.hicache_prefill_min_tokens,
            memory.hicache_prefill_max_tokens,
            memory.hicache_prefill_min_ready_tokens,
        )

    @staticmethod
    def _ordinary(req):
        return (
            req.session is None
            and not req.is_retracted
            and req.bidir_prefix_len < 0
            and req.input_embeds is None
            and req.positional_embed_overrides is None
            and req.beam_group is None
        )

    def _probe(self, req):
        tokens = req.origin_input_ids
        key = RadixKey.from_req(
            req, tokens, limit=req._compute_max_prefix_len(len(tokens))
        )
        return self.cache.match_prefix(MatchPrefixParams(key=key)).host_hit_length

    def order(self, candidates, available_rows):
        # Let the first ready request precede a heavy FCFS head once. Recheck
        # actual admission before detaching the head, including its token budget.
        if available_rows < 2 or len(candidates) < 2:
            return candidates
        if (
            self.pending_anchor is not None
            and self.pending_anchor in self.cache.ongoing_load_back
        ):
            return candidates
        head = candidates[0]
        if (
            head.hicache_bypassed_once
            or head.hicache_split_once
            or not self._ordinary(head)
            or not self.min_tokens <= self._probe(head) <= self.max_tokens
        ):
            return candidates
        for index, req in enumerate(candidates):
            if index and self._ordinary(req) and not self._probe(req):
                head.hicache_bypassed_once = True
                ordered = list(candidates)
                ordered.insert(0, ordered.pop(index))
                return ordered
        return candidates

    def waiting(self, req):
        if self.pending_anchor is None:
            return False
        if self.pending_anchor not in self.cache.ongoing_load_back:
            self.pending_anchor = self.pending_prefix = self.pending_handle = None
            return False
        if self.is_pending_owner(req):
            return True
        # A batch with ordinary loads also needs one free slot.
        if req.needs_host_load_back() and not self.cache.has_free_load_back_slot():
            return True
        key = RadixKey.from_req(req, req.full_untruncated_fill_ids)
        prefix = self.pending_prefix
        return (
            prefix.extra_key == key.extra_key
            and prefix.cache_salt == key.cache_salt
            and prefix.match(key) == len(prefix)
        )

    def is_pending_owner(self, req):
        return (
            self.pending_handle is not None
            and req.cache_request_handle is self.pending_handle
        )

    def can_split(self, req, ready_tokens):
        cc = self.cache.cache_controller
        return (
            ready_tokens >= self.min_ready_tokens
            and self._ordinary(req)
            and not req.hicache_split_once
            and self.min_tokens <= req.host_hit_length <= self.max_tokens
            and self.cache.full_load_back_tokens(req.best_match_node)
            == req.host_hit_length
            and not cc.load_queue
            and not cc.ack_load_queue
            and self.cache.has_free_load_back_slot()
        )

    def submit(self, req, loaded):
        # Dense FULL KV is a contiguous suffix. The first page of that suffix
        # identifies every descendant that could read any unpublished contents,
        # including followers which split the original compressed radix node.
        first_page_end = req.prefix_len + self.cache.page_size
        self.pending_prefix = RadixKey.from_req(req, req.full_untruncated_fill_ids)[
            :first_page_end
        ]
        self.pending_anchor = req.best_match_node
        self.pending_handle = req.cache_request_handle
        req.hicache_split_once = True
        req.hicache_prefetched_span = (req.prefix_len, req.prefix_len + loaded)
        if self.cache.ready_to_load_host_cache() < 0:
            raise RuntimeError(
                "Detached HiCache restore queued no host-to-device copy: "
                f"req={req.rid} loaded={loaded}"
            )
