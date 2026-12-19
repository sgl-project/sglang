"""Prompt-only radix caching keeps a resumed request'''s output KV out of the tree.

A retracted (or rebootstrapped) request resumes with its decode-computed output
KV committed, and prefill checkpoints up to that length. Under
--disaggregation-decode-radix-cache-prompt-only or --strip-thinking-cache the
finish releases everything past the prompt (while preserving any already
tree-protected prefix), so checkpoint_kv_cache must match that boundary.

    python -m pytest test/registered/unit/mem_cache/test_decode_radix_prompt_only_resume.py -v
"""

import unittest
from array import array

import torch

from sglang.srt.disaggregation.decode import _bind_root_prefix
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import (
    checkpoint_kv_cache,
    match_kv_cache,
    release_kv_cache,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_POOL = 256
_PROMPT = 16


def _cache(page_size):
    if page_size == 1:
        allocator = TokenToKVPoolAllocator(
            size=_POOL, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
    else:
        allocator = PagedTokenToKVPoolAllocator(
            size=_POOL,
            page_size=page_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
    pool = ReqToTokenPool(
        size=2, row_width=_POOL, device="cpu", enable_memory_saver=False
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            tree_core_backend="python",
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    return cache, pool, allocator


def _resumed_request(pool, allocator, page_size, outputs_before_retract):
    """A request resumed with its row rebuilt from scratch, as `_pre_alloc` does."""
    req = Req(
        rid="resumed",
        origin_input_text="",
        origin_input_ids=array("q", range(1000, 1000 + _PROMPT)),
        sampling_params=SamplingParams(max_new_tokens=64),
    )
    req.output_ids = array("q", range(2000, 2000 + outputs_before_retract))
    kv_storage_of(pool, allocator).acquire([req])
    fill_len = _PROMPT + outputs_before_retract - 1  # pre_alloc_fill_len
    # One more page than the fill, so the next decode step'''s slot is already held.
    allocated = (fill_len // page_size + 1) * page_size
    slots = allocator.alloc(allocated)
    pool.write((req.kv.req_pool_idx, slice(0, allocated)), slots)
    req.kv.allocate_prealloc(allocated)
    req.kv.commit_prealloc(fill_len)
    return req


class TestPromptOnlyDecodeRadixResume(CustomTestCase):
    def _resume_and_finish(self, page_size, server_args, reasoning_tokens=0):
        cache, pool, allocator = _cache(page_size)
        free_before = allocator.available_size()
        req = _resumed_request(pool, allocator, page_size, outputs_before_retract=9)
        req.reasoning_tokens = reasoning_tokens
        _bind_root_prefix(req, cache)
        req.init_next_round_input(None)
        req.extend_end = req.kv.kv_committed_len  # the prebuilt pass'''s truncation
        with get_context().override_server_args(**server_args):
            checkpoint_kv_cache(req, cache)
            protected = req.kv.cache_protected_len
            req.kv.commit_decode(1)
            req.output_ids.append(3000)
            req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
            release_kv_cache(req, cache, checkpoint=True)
        return protected, cache, allocator, free_before

    def test_resumed_request_inserts_and_keeps_only_the_prompt(self):
        cases = [
            (
                "pd_prompt_only",
                dict(
                    strip_thinking_cache=False,
                    disaggregation_mode="decode",
                    disaggregation_decode_enable_radix_cache=True,
                    disaggregation_decode_radix_cache_prompt_only=True,
                ),
                0,
            ),
            ("strip_thinking_cache", dict(strip_thinking_cache=True), 9),
        ]
        for label, server_args, reasoning_tokens in cases:
            for page_size in (1, 4):
                with self.subTest(mode=label, page_size=page_size):
                    protected, cache, allocator, free_before = self._resume_and_finish(
                        page_size, server_args, reasoning_tokens=reasoning_tokens
                    )
                    self.assertEqual(protected, _PROMPT)
                    self.assertEqual(cache.evictable_size(), _PROMPT)
                    # Every slot is either free or the tree'''s prompt: nothing leaked
                    # and nothing the tree owns went back to the allocator.
                    self.assertEqual(
                        allocator.available_size() + cache.evictable_size(),
                        free_before,
                    )

    def test_strip_thinking_cache_cross_request_prefix_no_crash_or_double_free(self):
        for checkpoint_on_release in (True, False):
            with self.subTest(checkpoint_on_release=checkpoint_on_release):
                cache, pool, allocator = _cache(page_size=4)
                free_before = allocator.available_size()
                # First (non-thinking) request caches prompt + 8 output tokens.
                seed = Req(
                    rid="seed",
                    origin_input_text="",
                    origin_input_ids=array("q", range(1000, 1000 + _PROMPT)),
                    sampling_params=SamplingParams(max_new_tokens=64),
                )
                seed.output_ids = array("q", range(2000, 2000 + 8))
                kv_storage_of(pool, allocator).acquire([seed])
                seed_len = _PROMPT + 8
                pool.write(
                    (seed.kv.req_pool_idx, slice(0, seed_len)),
                    allocator.alloc(seed_len),
                )
                seed.kv.allocate_prealloc(seed_len)
                seed.kv.commit_prealloc(seed_len)
                _bind_root_prefix(seed, cache)
                seed.init_next_round_input(None)
                seed.finished_reason = FINISH_LENGTH(length=len(seed.output_ids))
                with get_context().override_server_args(strip_thinking_cache=False):
                    release_kv_cache(seed, cache, checkpoint=True)
                self.assertEqual(cache.evictable_size(), _PROMPT + 8)

                # Second (thinking) request resumes and matches that longer prefix.
                req = Req(
                    rid="thinking",
                    origin_input_text="",
                    origin_input_ids=array("q", range(1000, 1000 + _PROMPT)),
                    sampling_params=SamplingParams(max_new_tokens=64),
                )
                req.output_ids = array("q", list(range(2000, 2000 + 8)) + [2099, 2100])
                req.reasoning_tokens = len(req.output_ids)
                kv_storage_of(pool, allocator).acquire([req])
                match = match_kv_cache(req, cache)
                matched = match.device_prefix_len
                self.assertEqual(matched, _PROMPT + 8)
                req.lock = cache.lock(req.last_node)
                pool.write(
                    (req.kv.req_pool_idx, slice(0, matched)),
                    cache.path_device_indices(req.last_node),
                )
                req.kv.protect_prefix(matched)
                pool.write(
                    (req.kv.req_pool_idx, slice(matched, matched + 4)),
                    allocator.alloc(4),
                )
                req.kv.allocate_prealloc(matched + 4)
                req.kv.commit_prealloc(matched + 1)
                req.init_next_round_input(None)
                req.extend_end = req.kv.kv_committed_len
                with get_context().override_server_args(strip_thinking_cache=True):
                    checkpoint_kv_cache(req, cache)
                    if checkpoint_on_release:
                        req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
                    release_kv_cache(req, cache, checkpoint=checkpoint_on_release)
                self.assertEqual(cache.evictable_size(), _PROMPT + 8)
                self.assertEqual(
                    allocator.available_size() + cache.evictable_size(), free_before
                )

    def test_mamba_defers_checkpoint_when_clamped_below_state_position(self):
        from types import SimpleNamespace

        for extra_buffer in (True, False):
            with self.subTest(enable_mamba_extra_buffer=extra_buffer):
                comp = object.__new__(MambaComponent)
                comp.cache = SimpleNamespace(enable_mamba_extra_buffer=extra_buffer)
                req = Req(
                    rid="mamba",
                    origin_input_text="",
                    origin_input_ids=array("q", range(1000, 1000 + _PROMPT)),
                    sampling_params=SamplingParams(max_new_tokens=64),
                )
                req.extend_end = _PROMPT + 8
                req.kv.mamba_last_track_seqlen = _PROMPT + 8
                params = InsertParams()
                cl = comp.prepare_for_caching_req(
                    req=req,
                    insert_params=params,
                    token_ids_len=_PROMPT,
                    is_finished=False,
                )
                self.assertEqual(cl, 0)
                self.assertTrue(params.mamba_checkpoint_deferred)


if __name__ == "__main__":
    unittest.main()
