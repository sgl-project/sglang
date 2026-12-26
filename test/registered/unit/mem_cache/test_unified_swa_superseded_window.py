"""Releasing the SWA window a chunked prefill's checkpoint supersedes.

Each checkpoint of a chunked prefill keeps one sliding window of live SWA KV
behind its end, and only the newest one is a match point for the next turn.
With SGLANG_OPT_UNIFIED_CACHE_RELEASE_SUPERSEDED_SWA_WINDOW, a request's next
insert frees the window its lock moved past (its previous checkpoint's, or the
matched prefix's on a plain chain), on a real CPU UnifiedRadixCache with full
and SWA components.
"""

import unittest
from array import array

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    resolve_tree_core_backend,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import storage_tree_slots
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PAGE = 4
WINDOW = 16
CHUNK = 32
# A checkpoint keeps the window rounded up to pages, plus one page.
SPAN = (WINDOW + PAGE - 1) // PAGE * PAGE + PAGE

RELEASE = envs.SGLANG_OPT_UNIFIED_CACHE_RELEASE_SUPERSEDED_SWA_WINDOW


def _build_pools():
    """Full + SWA pools of 100 pages each and a request table over them."""
    return build_test_unified_pools(
        device="cpu",
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        page_size=PAGE,
        start_layer=0,
        end_layer=2,
        full_attention_layer_ids=[0],
        swa_attention_layer_ids=[1],
        full_max_total_num_tokens=100 * PAGE,
        swa_max_total_num_tokens=100 * PAGE,
        total_bytes=100 * PAGE * 2 * 32,
        req_to_token_row_width=128 * PAGE,
        max_num_reqs=4,
    )


def _build_cache() -> UnifiedRadixCache:
    bundle = _build_pools()
    allocator = bundle.token_to_kv_pool_allocator
    return UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            sliding_window_size=WINDOW,
            tree_slots=storage_tree_slots(allocator.storage, window=WINDOW),
            tree_core_backend="python",
        )
    )


def _alloc(cache: UnifiedRadixCache, n: int):
    slots = cache.token_to_kv_pool_allocator.alloc(-(-n // PAGE) * PAGE)
    assert slots is not None
    return slots[:n]


def _serve(
    cache: UnifiedRadixCache,
    prompt: list[int],
    output: list[int] = (),
    *,
    checkpoint_prompt_end: bool = False,
) -> int:
    """Match, prefill ``prompt`` in chunks with a checkpoint after each chunk
    but the last, then finish with ``output``; return the matched length."""
    pool = cache.req_to_token_pool
    req = Req(
        rid=f"r{prompt[-1]}-{len(prompt)}",
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=SamplingParams(
            temperature=0, max_new_tokens=max(1, len(output))
        ),
    )
    acquire_rows(pool, getattr(pool, "state", None), [req])
    match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prompt))))
    prefix = match.device_prefix_len
    req.last_node = match.last_device_node
    req.lock = cache.lock(req.last_node)
    req.extra_key = None
    req.full_untruncated_fill_ids = array("q", prompt)
    if prefix:
        pool.write(
            (req.kv.req_pool_idx, slice(0, prefix)),
            cache.path_device_indices(req.last_node)[:prefix],
        )
    req.kv.protect_prefix(prefix)
    req.kv.kv_committed_len = req.kv.kv_allocated_len = prefix
    pos = prefix
    while pos < len(prompt):
        step = min(CHUNK, len(prompt) - pos)
        pool.write((req.kv.req_pool_idx, slice(pos, pos + step)), _alloc(cache, step))
        pos += step
        req.extend_end = req.kv.kv_committed_len = req.kv.kv_allocated_len = pos
        if pos < len(prompt) or checkpoint_prompt_end:
            checkpoint_kv_cache(req, cache)
    if output:
        end = len(prompt) + len(output) - 1
        pool.write(
            (req.kv.req_pool_idx, slice(len(prompt), end)),
            _alloc(cache, len(output) - 1),
        )
        req.output_ids = array("q", output)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = end
    req.finished_reason = FINISH_LENGTH(length=0)
    release_kv_cache(req, cache, checkpoint=True)
    return prefix


def _live_window_spans(cache: UnifiedRadixCache) -> list[tuple[int, int]]:
    """(start, end) token positions of the nodes holding device SWA KV."""
    root = cache.tree_core.root_node
    window = cache.slot_id(TREE_WINDOW)
    spans = []
    stack = [(child, 0) for child in root.children.values()]
    while stack:
        node, start = stack.pop()
        end = start + len(node.key)
        if node.component_data[window].value is not None:
            spans.append((start, end))
        stack.extend((child, end) for child in node.children.values())
    return sorted(spans)


def _matched(cache: UnifiedRadixCache, tokens: list[int]) -> int:
    return cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", tokens)))
    ).device_prefix_len


class TestReleaseSupersededSWAWindow(CustomTestCase):
    def setUp(self):
        super().setUp()
        setup_allocator_context()

    def test_no_window_survives_at_a_superseded_chunk_boundary(self):
        prompt = list(range(1, 161))
        next_turn = prompt + list(range(5000, 5032))
        last_chunk = 128

        with RELEASE.override(False):
            cache = _build_cache()
            _serve(cache, prompt)
            kept = _live_window_spans(cache)
        with RELEASE.override(True):
            cache = _build_cache()
            _serve(cache, prompt)
            released = _live_window_spans(cache)
            matched = _matched(cache, next_turn)
            cache.sanity_check()

        self.assertTrue(any(end <= last_chunk for _, end in kept), kept)
        self.assertTrue(released)
        self.assertTrue(all(start >= last_chunk for start, _ in released), released)
        self.assertEqual(matched, len(prompt))

    def test_prompt_end_window_stays_when_the_output_is_cached(self):
        # The last chunk is shorter than the window span: the window the next
        # turn needs at the prompt end reaches into the previous chunk.
        prompt = list(range(1, 141))
        output = list(range(9000, 9040))
        self.assertLess(len(prompt) - 128, SPAN)

        with RELEASE.override(True):
            cache = _build_cache()
            _serve(cache, prompt, output)
            matched = _matched(cache, prompt + list(range(7000, 7032)))
            spans = _live_window_spans(cache)
            cache.sanity_check()

        self.assertEqual(matched, len(prompt), spans)
        self.assertTrue(all(start >= 96 for start, _ in spans), spans)

    def test_prompt_end_checkpoint_keeps_its_window(self):
        prompt = list(range(1, 129))
        output = list(range(9000, 9064))

        with RELEASE.override(True):
            cache = _build_cache()
            _serve(cache, prompt, output, checkpoint_prompt_end=True)
            matched = _matched(cache, prompt + list(range(7000, 7032)))
            cache.sanity_check()

        self.assertEqual(matched, len(prompt))

    def test_branch_point_keeps_its_window(self):
        shared = list(range(1, 97))
        first = shared + list(range(1000, 1064))
        second = shared + list(range(2000, 2064))

        with RELEASE.override(True):
            cache = _build_cache()
            with RELEASE.override(False):
                _serve(cache, first)
            matched = _serve(cache, second)
            # The second request matched the shared prefix and branched there.
            # The prefix it matched is now a fork, so neither its own release
            # nor a later one frees that window.
            third = _matched(cache, shared + list(range(3000, 3032)))
            branch = cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", shared)))
            ).last_device_node
            freed = cache.tree_core.release_window_behind(branch, SPAN)
            self.assertFalse(freed.device_frees)
            cache.sanity_check()

        self.assertEqual(matched, len(shared))
        self.assertEqual(third, len(shared))

    def test_next_turn_frees_its_chunk_windows_and_the_matched_one(self):
        turn1 = list(range(1, 97))
        turn2 = turn1 + list(range(6000, 6160))

        with RELEASE.override(True):
            cache = _build_cache()
            _serve(cache, turn1)
            matched = _serve(cache, turn2)
            spans = _live_window_spans(cache)
            cache.sanity_check()

        self.assertEqual(matched, len(turn1))
        # Turn 2's chunk windows go, and so does turn 1's prompt-end window, the
        # prefix turn 2 matched: only turn 2's prompt-end window is left.
        self.assertTrue(spans, spans)
        self.assertTrue(all(start >= len(turn2) - CHUNK for start, _ in spans), spans)
        self.assertLess(_matched(cache, turn1 + [7000] * 32), len(turn1))
        self.assertEqual(_matched(cache, turn2 + [7000] * 32), len(turn2))

    def test_matched_window_another_request_reads_stays(self):
        turn1 = list(range(1, 97))
        turn2 = turn1 + list(range(6000, 6160))

        with RELEASE.override(True):
            cache = _build_cache()
            _serve(cache, turn1)
            # Another running request holds the prefix turn 2 is about to match.
            reader = cache.lock(
                cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", turn1)))
                ).last_device_node
            )
            matched = _serve(cache, turn2)
            kept = _matched(cache, turn1 + [7000] * 32)
            cache.unlock(reader)
            cache.sanity_check()

        self.assertEqual(matched, len(turn1))
        self.assertEqual(kept, len(turn1))

    def test_the_rust_core_falls_back_to_python_when_enabled(self):
        bundle = _build_pools()
        allocator = bundle.token_to_kv_pool_allocator
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            sliding_window_size=WINDOW,
            tree_slots=storage_tree_slots(allocator.storage, window=WINDOW),
        )
        with RELEASE.override(True):
            self.assertEqual(resolve_tree_core_backend("rust", params), "python")


if __name__ == "__main__":
    unittest.main()
