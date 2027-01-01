"""Temporary decode-pressure trace for the fixed-pool victim policy experiment."""

import argparse
import json
import logging

import msgspec

logger = logging.getLogger(__name__)
TRACE_MARKER = "decode_retraction_shadow "


class Candidate(msgspec.Struct, frozen=True):
    index: int
    private_tokens: int
    avoided_tokens: int
    committed_tokens: int
    protected_tokens: int
    same_priority: bool

    @property
    def gain(self):
        return self.private_tokens + self.avoided_tokens


def choose_candidate(candidates, deficit):
    """Return the first same-priority candidate that covers the deficit."""
    baseline = candidates[0]
    if baseline.gain >= deficit:
        return baseline
    return next(
        (c for c in candidates[1:] if c.same_priority and c.gain >= deficit),
        baseline,
    )


class PressureSnapshot(msgspec.Struct, frozen=True):
    free_tokens: int
    deficit: int
    candidates: list[Candidate]

    def report(self, survivor_indices, *, abort_count, final_free_tokens):
        proposed = choose_candidate(self.candidates, self.deficit)
        survivors = set(survivor_indices)
        actual = [c.index for c in self.candidates if c.index not in survivors]
        record = msgspec.to_builtins(self)
        record.update(
            proposed=proposed.index,
            actual=actual,
            abort_count=abort_count,
            final_free_tokens=final_free_tokens,
        )
        logger.info("%s%s", TRACE_MARKER, json.dumps(record, separators=(",", ":")))


def capture_pressure(batch, keep_order):
    from sglang.srt.layers.cp.base import is_cp_sharded_padded
    from sglang.srt.managers.req import RetractionAction
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.radix_cache import RadixCache
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule

    allocator = batch.token_to_kv_pool_allocator
    cache = batch.tree_cache
    if (
        len(keep_order) < 2
        or get_disagg().disaggregation_mode != "null"
        or get_parallel().tp_size != 1
        or get_parallel().pp_size != 1
        or is_cp_sharded_padded()
        or type(allocator) not in (TokenToKVPoolAllocator, PagedTokenToKVPoolAllocator)
        or type(cache) not in (RadixCache, UnifiedRadixCache)
        or not cache.supports_prefix_sharing()
        or cache.supports_swa()
        or cache.supports_mamba()
        or allocator.state is not None
    ):
        return None
    if isinstance(cache, UnifiedRadixCache) and (
        cache.cache_controller is not None or cache.linker is not None
    ):
        return None
    page_size = allocator.page_size
    if cache.logical_page_size != page_size:
        return None
    baseline = batch.reqs[keep_order[-1]]
    by_priority = get_schedule().retraction_policy == "priority"
    candidates = []
    for index in reversed(keep_order):
        req = batch.reqs[index]
        kv = req.kv
        protected = kv.cache_protected_len
        committed = kv.kv_committed_len
        allocated = kv.kv_allocated_len
        if (
            not kv.holds_kv
            or req.beam_group is not None
            or req.session is not None
            or req.reprefill_action() is not RetractionAction.KEEP_OUTPUT
            or protected % page_size
            or not 0 <= protected <= committed <= allocated
        ):
            return None
        private = -(-allocated // page_size) * page_size - protected
        candidates.append(
            Candidate(
                index=index,
                private_tokens=private,
                avoided_tokens=batch.new_tokens_required_next_decode([index]),
                committed_tokens=committed,
                protected_tokens=protected,
                same_priority=not by_priority or req.priority == baseline.priority,
            )
        )
    free_tokens = allocator.available_size()
    deficit = sum(c.avoided_tokens for c in candidates) - free_tokens
    if deficit <= 0:
        return None
    return PressureSnapshot(free_tokens, deficit, candidates)


def summarize(lines):
    summary = dict.fromkeys(
        (
            "events",
            "actual_victims",
            "actual_aborts",
            "proposed_switches",
            "switches_with_aborts",
            "switches_when_baseline_used_one_victim",
            "potential_victims_saved",
            "actual_suffix_token_proxy_on_switches",
            "proposed_suffix_token_proxy_on_switches",
        ),
        0,
    )
    for line in lines:
        _, marker, payload = line.partition(TRACE_MARKER)
        if not marker:
            continue
        event = json.loads(payload)
        victims = event["actual"]
        summary["events"] += 1
        summary["actual_victims"] += len(victims)
        summary["actual_aborts"] += event["abort_count"]
        proposed = event["proposed"]
        if not victims or proposed == victims[0]:
            continue
        summary["proposed_switches"] += 1
        # Compare replay and savings only when all victims were requeued.
        if event["abort_count"]:
            summary["switches_with_aborts"] += 1
            continue
        summary["switches_when_baseline_used_one_victim"] += len(victims) == 1
        summary["potential_victims_saved"] += len(victims) - 1
        suffix = {
            c["index"]: c["committed_tokens"] - c["protected_tokens"]
            for c in event["candidates"]
        }
        summary["actual_suffix_token_proxy_on_switches"] += sum(
            suffix[v] for v in victims
        )
        summary["proposed_suffix_token_proxy_on_switches"] += suffix[proposed]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    args = parser.parse_args()
    with args.log:
        print(json.dumps(summarize(args.log), indent=2))
