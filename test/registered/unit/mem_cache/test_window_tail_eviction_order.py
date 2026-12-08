"""The order a window slot shorter than the prefill chunk evicts its tails in.

A tail is the window of rows an insert leaves live at its end. A tail a
finished request leaves (its prompt and output) goes first, then a tail a
prefill chunk's end leaves (no later chunk of that prompt reads it), then
every other tail, least recent first within each kind. A match that reads a
ranked tail, or a later insert ending at a prompt end over it, makes it
ordinary. Locked tails are never taken.
"""

import unittest
from array import array

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    TailKind,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_WINDOW = 8
_CHUNK = 16
_FULL = 1024


class _Tree:
    """A prefix tree over static pools with one sliding window of 8 tokens
    and 16-token prefill chunks; requests are played by their inserts."""

    def __init__(self, swa_pool: int):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", page_size=1)
        )
        req_to_token_pool = ReqToTokenPool(
            size=4, row_width=256, device="cpu", enable_memory_saver=False
        )
        kv_pool = SWAKVPool(
            size=_FULL,
            size_swa=swa_pool,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            device="cpu",
        )
        self.allocator = SWATokenToKVPoolAllocator(
            size=_FULL,
            size_swa=swa_pool,
            page_size=1,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
            req_to_token_pool=req_to_token_pool,
        )
        storage = kv_storage_of(
            req_to_token_pool,
            self.allocator,
            shape=StaticPoolShape(
                has_window=True,
                has_state=False,
                token_capacity=_FULL,
                window=_WINDOW,
                chunk_tokens=_CHUNK,
            ),
        )
        storage.bind_window_retention(_WINDOW, None)
        params = CacheInitParams(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            page_size=1,
            disable=False,
            sliding_window_size=_WINDOW,
            tree_slots=storage.tree_slots(),
        )
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
            self.cache = UnifiedRadixCache(params=params)
        (self.slot,) = self.cache.window_slots()
        self.window = self.cache.tree_core.components_by_type[self.slot]

    def _alloc(self, n: int) -> torch.Tensor:
        self.allocator.evict_to_free_tokens(self.cache, n)
        ids = self.allocator.alloc(n)
        assert ids is not None, "the pools cannot take the chunk"
        return ids

    def _insert(self, tokens, ids, *, prev: int, kind: TailKind) -> None:
        end = len(tokens)
        self.cache.insert(
            InsertParams(
                key=RadixKey(array("q", tokens)),
                value=ids[:end].clone(),
                prev_prefix_len=prev,
                tail_kind=kind,
                component_evicted_seqlens={self.slot: max(0, end - _WINDOW)},
            )
        )

    def prefill(self, tokens, *, matched: int = 0, output=()) -> None:
        """A request prefilling ``tokens`` past its ``matched`` prefix chunk
        by chunk, then, with an ``output``, finishing with it."""
        tokens = list(tokens)
        ids = torch.empty(0, dtype=torch.int64)
        if matched:
            ids = self.path_ids(tokens[:matched])
        prev = matched
        while prev < len(tokens):
            end = min(prev + _CHUNK, len(tokens))
            ids = torch.cat([ids, self._alloc(end - prev)])
            # The request retires its own rows that fell out of the window.
            self.allocator.free_swa(ids[prev : max(prev, end - _WINDOW)])
            kind = TailKind.CHUNK_END if end < len(tokens) else TailKind.ORDINARY
            self._insert(tokens[:end], ids, prev=prev, kind=kind)
            prev = end
        if output:
            full = tokens + list(output)
            ids = torch.cat([ids, self._alloc(len(output))])
            self.allocator.free_swa(ids[prev : max(prev, len(full) - _WINDOW)])
            self._insert(full, ids, prev=prev, kind=TailKind.REQUEST_END)

    def path_ids(self, tokens) -> torch.Tensor:
        return torch.cat([node.component_data_full for node in self.spans(tokens)])

    def spans(self, tokens):
        """The tree's nodes along ``tokens``, each with its token range."""
        key = RadixKey(array("q", tokens))
        node, pos, spans = self.cache.tree_core.root_node, 0, []
        while pos < len(tokens):
            node = node.children.get(key.child_key_at(pos, 1))
            if node is None:
                break
            spans.append(_Span(node, pos, pos + len(node.key), self))
            pos += len(node.key)
        return spans

    def live_tails(self, tokens):
        """The live window ranges along ``tokens``, with their kinds."""
        return [
            (s.start, s.end, self.window.tail_kind(s.node))
            for s in self.spans(tokens)
            if s.node.component_data[self.slot].value is not None
        ]

    def match_len(self, tokens) -> int:
        return self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", list(tokens))))
        ).device_prefix_len

    def evict_window(self, n: int) -> None:
        self.cache.evict(EvictParams(window_num_tokens={"swa": n}))


class _Span:
    def __init__(self, node, start, end, tree):
        self.node, self.start, self.end = node, start, end
        self.component_data_full = node.component_data[
            tree.cache.slot_id("token")
        ].value


def _prompt(seed: int, n: int):
    return [seed * 1000 + i for i in range(n)]


class TestTailKinds(CustomTestCase):
    def test_the_window_slot_ranks_its_tails(self):
        tree = _Tree(swa_pool=256)
        self.assertFalse(tree.window.slot.chunk_tails)
        self.assertEqual(
            tree.window.ranked_tail_kinds, (TailKind.REQUEST_END, TailKind.CHUNK_END)
        )

    def test_a_chunked_prefill_marks_its_chunk_end_tails(self):
        """(a) Three chunks: two chunk-end tails, an unmarked prompt-end tail,
        and the rows between them tombstoned with the full KV kept."""
        tree = _Tree(swa_pool=256)
        prompt = _prompt(1, 40)
        tree.prefill(prompt)
        self.assertEqual(
            tree.live_tails(prompt),
            [
                (8, 16, TailKind.CHUNK_END),
                (24, 32, TailKind.CHUNK_END),
                (32, 40, TailKind.ORDINARY),
            ],
        )
        self.assertTrue(
            all(s.component_data_full is not None for s in tree.spans(prompt))
        )
        self.assertEqual(tree.match_len(prompt), 40)

    def test_pressure_takes_chunk_end_tails_first(self):
        """(b) The prompt-end tail outlives both chunk-end tails."""
        tree = _Tree(swa_pool=256)
        prompt = _prompt(1, 40)
        tree.prefill(prompt)
        tree.evict_window(8)
        self.assertEqual(
            tree.live_tails(prompt),
            [(24, 32, TailKind.CHUNK_END), (32, 40, TailKind.ORDINARY)],
        )
        tree.evict_window(8)
        self.assertEqual(tree.live_tails(prompt), [(32, 40, TailKind.ORDINARY)])
        self.assertTrue(
            all(s.component_data_full is not None for s in tree.spans(prompt))
        )
        self.assertEqual(tree.match_len(prompt), 40)

    def test_many_chunked_prompts_keep_the_first_prompt_end(self):
        """(c) A small window pool and a run of chunked prompts: the first
        prompt still hits at its end. Plain LRU took its tail first."""
        tree = _Tree(swa_pool=64)
        prompts = [_prompt(seed, 40) for seed in range(1, 6)]
        for prompt in prompts:
            tree.prefill(prompt)
        self.assertEqual(tree.match_len(prompts[0]), 40)

    def test_fork_shapes_hold_without_pressure(self):
        """(d) A fork at a chunk end hits there; a second fork at the same
        point hits exactly; the next turn hits at the prompt end."""
        tree = _Tree(swa_pool=512)
        first = _prompt(1, 5 * _CHUNK)
        tree.prefill(first, output=_prompt(9, 8))
        fork_first = first[: 4 * _CHUNK] + _prompt(2, _CHUNK)
        self.assertEqual(tree.match_len(fork_first), 4 * _CHUNK)
        tree.prefill(fork_first, matched=4 * _CHUNK)
        fork_second = first[: 4 * _CHUNK] + _prompt(3, _CHUNK)
        self.assertEqual(tree.match_len(fork_second), 4 * _CHUNK)
        turn = first + _prompt(4, _CHUNK)
        self.assertEqual(tree.match_len(turn), len(first))

    def test_a_locked_chunk_end_tail_stays(self):
        """(e) A lock on the tail ending at the second chunk keeps it."""
        tree = _Tree(swa_pool=256)
        prompt = _prompt(1, 40)
        tree.prefill(prompt)
        node = tree.spans(prompt)[-2].node
        lock = tree.cache.lock(node.id)
        tree.evict_window(256)
        self.assertEqual(tree.live_tails(prompt)[-1:], [(24, 32, TailKind.CHUNK_END)])
        tree.cache.unlock(lock)

    def test_request_end_then_chunk_end_then_the_rest(self):
        """(f) Kinds evict in order, and a match that reads a request-end
        tail makes it ordinary."""
        tree = _Tree(swa_pool=512)
        finished = _prompt(1, 8)
        tree.prefill(finished, output=_prompt(2, 8))
        chunked = _prompt(3, 24)
        tree.prefill(chunked)
        prompt_end = _prompt(4, 8)
        tree.prefill(prompt_end)

        done = finished + _prompt(2, 8)
        self.assertEqual(tree.live_tails(done)[-1:], [(8, 16, TailKind.REQUEST_END)])
        tree.evict_window(8)
        self.assertEqual(tree.live_tails(done), [(0, 8, TailKind.ORDINARY)])
        self.assertEqual(tree.live_tails(chunked)[0][2], TailKind.CHUNK_END)
        tree.evict_window(8)
        self.assertEqual(tree.live_tails(chunked), [(16, 24, TailKind.ORDINARY)])
        self.assertEqual(tree.live_tails(prompt_end), [(0, 8, TailKind.ORDINARY)])

        promoted = _Tree(swa_pool=512)
        promoted.prefill(finished, output=_prompt(2, 8))
        promoted.prefill(chunked)
        self.assertEqual(promoted.match_len(done + _prompt(5, 8)), 16)
        self.assertEqual(promoted.live_tails(done)[-1:], [(8, 16, TailKind.ORDINARY)])
        promoted.evict_window(8)
        # The chunk-end tail goes before the request-end tail a match read.
        self.assertEqual(promoted.live_tails(done)[-1:], [(8, 16, TailKind.ORDINARY)])
        self.assertEqual(
            [kind for _, _, kind in promoted.live_tails(chunked)],
            [TailKind.ORDINARY],
        )

    def test_alternating_conversations_keep_their_prompt_ends(self):
        """(g) Two conversations alternate turns in a window pool holding
        four tails; each next prompt drops the reply. Request-end tails go
        first, so both keep their prompt ends. Plain LRU took one
        conversation's prompt end for the other's reply."""
        tree = _Tree(swa_pool=4 * _WINDOW)
        prompts = {1: [], 2: []}
        for turn in range(1, 5):
            for conv in (1, 2):
                previous = prompts[conv]
                prompt = previous + [conv * 1000 + 100 * turn + i for i in range(8)]
                self.assertEqual(tree.match_len(prompt), len(previous))
                reply = [conv * 1000 + 100 * turn + 50 + i for i in range(8)]
                tree.prefill(prompt, matched=len(previous), output=reply)
                prompts[conv] = prompt


if __name__ == "__main__":
    unittest.main()
