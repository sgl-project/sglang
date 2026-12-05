"""A prompt-only decode radix cache keeps a resumed request's output KV out of the tree.

A retracted (or rebootstrapped) decode request resumes with its decode-computed
output KV committed, and the prebuilt pass checkpoints up to that length. Under
--disaggregation-decode-radix-cache-prompt-only the finish releases everything
past the prompt, so the checkpoint must insert at most the prompt too.

    python -m pytest test/registered/unit/mem_cache/test_decode_radix_prompt_only_resume.py -v
"""

import unittest
from array import array

import torch

from sglang.srt.disaggregation.decode import _bind_root_prefix
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.components import ComponentType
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
    # One more page than the fill, so the next decode step's slot is already held.
    allocated = (fill_len // page_size + 1) * page_size
    slots = allocator.alloc(allocated)
    pool.write((req.kv.req_pool_idx, slice(0, allocated)), slots)
    req.kv.allocate_prealloc(allocated)
    req.kv.commit_prealloc(fill_len)
    return req


class TestPromptOnlyDecodeRadixResume(CustomTestCase):
    def _resume_decode_and_finish(self, page_size):
        cache, pool, allocator = _cache(page_size)
        free_before = allocator.available_size()
        req = _resumed_request(pool, allocator, page_size, outputs_before_retract=9)
        _bind_root_prefix(req, cache)
        req.init_next_round_input(None)
        req.extend_end = req.kv.kv_committed_len  # the prebuilt pass's truncation
        with get_context().override_server_args(
            strip_thinking_cache=False,
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_decode_radix_cache_prompt_only=True,
        ):
            checkpoint_kv_cache(req, cache)
            protected = req.kv.cache_protected_len
            req.kv.commit_decode(1)
            req.output_ids.append(3000)
            req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
            release_kv_cache(req, cache, checkpoint=True)
        return protected, cache, allocator, free_before

    def test_resumed_request_inserts_and_keeps_only_the_prompt(self):
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                protected, cache, allocator, free_before = (
                    self._resume_decode_and_finish(page_size)
                )
                self.assertEqual(protected, _PROMPT)
                self.assertEqual(cache.evictable_size(), _PROMPT)
                # Every slot is either free or the tree's prompt: nothing leaked
                # and nothing the tree owns went back to the allocator.
                self.assertEqual(
                    allocator.available_size() + cache.evictable_size(), free_before
                )


if __name__ == "__main__":
    unittest.main()
