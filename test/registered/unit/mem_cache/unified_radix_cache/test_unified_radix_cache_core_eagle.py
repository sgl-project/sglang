import unittest
from array import array

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.core import (
    SWADraftHistoryFixtures,
    SWAWindowUnderBigramKeyFixtures,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
)
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import (
    window_evictable,
)

register_cuda_ci(est_time=24, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=24, suite="extra-a-test-1-gpu-small-amd")


class TestSWADraftHistory(SWADraftHistoryFixtures, CustomTestCase):
    """A widened draft needs SWA history before the target window. A running
    checkpoint must lock that history, and an incomplete cached window must
    not be reused even when the target alone could read it.
    """

    cfg = CacheConfig(
        page_size=1,
        components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
        sliding_window_size=511,
        draft_swa_window=516,
        is_eagle=True,
        kv_size=2048,
        max_context_len=2048,
        num_layers=2,
        full_attention_layer_ids=(0,),
        head_num=1,
        head_dim=8,
        enable_mamba_extra_buffer=True,
    )

    def test_checkpoint_protects_widened_draft_history_under_eviction(self):
        cache, allocator, pool = build_fixture(self.cfg, mamba_cache_chunk_size=64)
        req = self._request(pool)
        req.last_node = cache.root_node_handle()
        kv = allocator.alloc(1024)
        pool.write((req.kv.req_pool_idx, slice(0, 1024)), kv)
        cache.checkpoint(req, up_to=1024)
        self.addCleanup(lambda: cache.unlock(req.lock))

        # Mamba disables bigram keys: this checkpoint is exactly at 1024.
        self.assertEqual(req.kv.cache_protected_len, 1024)
        # A three-depth draft with five front rows and three warmup rows has
        # its first real query at 1022. Its window needs key 511, which lies
        # before the target-only lock [513, 1024).
        needed = kv[1024 - self.cfg.draft_swa_window : 1024]
        mapping = allocator.full_to_swa_index_mapping
        before = mapping[needed].clone()
        self.assertTrue(bool((before > 0).all()))
        cache.evict(
            EvictParams(
                window_num_tokens={cache.window_sub_pool_of_slot(ComponentType.SWA): 1}
            )
        )
        torch.testing.assert_close(mapping[needed], before)
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(req.origin_input_ids))
        )
        self.assertEqual(match.device_prefix_len, 1024)

        # Decode advances past the last recurrent checkpoint. Its complete
        # draft history must remain until a newer checkpoint replaces it.
        retire_window(req, 1040, cache)
        torch.testing.assert_close(mapping[needed], before)
        cache.sanity_check()

    def test_prefix_match_rejects_target_only_swa_history(self):
        for retained, expected_match in ((511, 0), (516, 1024)):
            with self.subTest(retained=retained):
                cache, allocator, pool = build_fixture(
                    self.cfg, mamba_cache_chunk_size=64
                )
                req = self._request(pool)
                kv = allocator.alloc(1024)
                cutoff = 1024 - retained
                allocator.free_swa_segment(kv[:cutoff], start_pos=0)
                cache.insert(
                    InsertParams(
                        key=RadixKey(req.origin_input_ids),
                        value=kv,
                        mamba_value=req.kv.mamba_pool_idx.unsqueeze(0),
                        component_evicted_seqlens={ComponentType.SWA: cutoff},
                    )
                )
                result = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(req.origin_input_ids))
                )
                self.assertEqual(result.device_prefix_len, expected_match)
                cache.sanity_check()


class TestSWAWindowUnderBigramKey(SWAWindowUnderBigramKeyFixtures, CustomTestCase):
    """checkpoint must leave its leaf with a full live SWA window, else
    cache_protected_len stalls and the next insert frees tree-owned KV. EAGLE
    bigram keys hold one entry fewer than seq_len, so measure the frontier
    against the key."""

    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL, ComponentType.SWA),
        sliding_window_size=7,
        is_eagle=True,
        kv_size=256,
        max_context_len=64,
    )

    def test_match_after_insert_reaches_the_new_leaf(self):
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        page_size = self.cfg.page_size
        # Page-aligned length is the shape that costs the bigram key a page.
        seq_len = 4 * page_size

        req = Req(
            rid=0,
            origin_input_text="",
            origin_input_ids=array("q"),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
        tokens = list(range(1, seq_len + 1))
        req.origin_input_ids = tokens
        req.output_ids = []
        req.full_untruncated_fill_ids = array("q", tokens)
        req.extend_end = len(req.full_untruncated_fill_ids)
        kv_indices = self._alloc_paged(allocator, seq_len)
        req_to_token_pool.write((req.kv.req_pool_idx, slice(0, seq_len)), kv_indices)
        req.kv.kv_committed_len = seq_len
        req.last_node = cache.root_node_handle()
        req.kv.cache_protected_len = 0
        req.lock = None
        req.extra_key = None

        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(True):
            cache.checkpoint(req, up_to=req.extend_end)

        boundary = (seq_len - 1) // page_size * page_size
        self.assertGreaterEqual(
            boundary - req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0]),
            self.cfg.sliding_window_size,
            f"leaf ending at {boundary} keeps only "
            f"{boundary - req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0])} live SWA tokens against a "
            f"{self.cfg.sliding_window_size} window",
        )
        self.assertEqual(
            req.kv.cache_protected_len,
            boundary,
            "the match after the insert must reach the leaf the insert created",
        )

        cache.unlock(req.lock)
        cache.sanity_check()

    def test_finish_after_decode_eviction_frees_only_the_requests_pages(self):
        # Decode evicts at pre_len = seq_len - 1. When the last verify then commits
        # one token, the finished insert ends at page_floor(pre_len): the frontier
        # must sit a full window below it although the window is not page-aligned.
        cache, allocator, req_to_token_pool = build_fixture(self.cfg)
        page_size = self.cfg.page_size
        full_total = allocator.full_available_size()
        swa_total = allocator.swa_available_size()
        prompt_len, owned = 4 * page_size, 6 * page_size
        tokens = list(range(1, owned + 1))

        req = Req(
            rid=0,
            origin_input_text="",
            origin_input_ids=array("q", tokens[:prompt_len]),
            sampling_params=SamplingParams(
                temperature=0, max_new_tokens=owned - prompt_len
            ),
        )
        acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
        req.output_ids = []
        req.full_untruncated_fill_ids = array("q", tokens[:prompt_len])
        req.extend_end = prompt_len
        kv_indices = self._alloc_paged(allocator, owned)
        req_to_token_pool.write((req.kv.req_pool_idx, slice(0, owned)), kv_indices)
        req.kv.kv_committed_len = prompt_len
        req.kv.kv_allocated_len = owned
        req.last_node = cache.root_node_handle()
        req.kv.cache_protected_len = 0
        req.lock = None
        req.extra_key = None
        cache.checkpoint(req, up_to=prompt_len)

        req.output_ids = tokens[prompt_len:]
        req.kv.kv_committed_len = owned
        retire_window(req, owned - 1, cache)
        insert_boundary = (owned - 1) // page_size * page_size
        self.assertGreaterEqual(
            insert_boundary - req.kv.get_evicted_seqlen(cache.window_sub_pools()[0][0]),
            self.cfg.sliding_window_size,
        )
        req.finished_reason = FINISH_LENGTH(length=len(req.output_ids))
        release_kv_cache(req, cache, checkpoint=True)

        # Each page is back in the pool or held by the tree, never both.
        self.assertEqual(
            allocator.full_available_size() + cache.full_evictable_size(), full_total
        )
        self.assertEqual(
            allocator.swa_available_size() + window_evictable(cache), swa_total
        )
        cache.sanity_check()


class TestEagleSwaRetainWindowsOnly(CustomTestCase):
    def test_eagle_retained_windows_consume_up_to_actual_protected_len(self):
        """On a bigram (EAGLE) tree, an interior insert at ``position`` lands
        one key short and page-aligns below ``position``; consuming covers up
        to the reached ``cache_protected_len`` keeps adopted tree pages bound
        and frees only the unadopted tail."""
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
        from sglang.srt.mem_cache.kv.decl import (
            MHAGeometry,
            WindowLayers,
            kv_layer_decls,
        )
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage
        from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.unified_allocator_fixtures import setup_allocator_context

        prompt = list(range(100, 172))
        dense = MHAGeometry(
            head_num=2, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=dense,
            windows=(WindowLayers(layer_ids=(1,), geometry=dense, window=16),),
        )
        for backend in ("python", "rust"):
            for concurrent_publisher in (False, True):
                with self.subTest(
                    backend=backend, concurrent_publisher=concurrent_publisher
                ):
                    setup_allocator_context()
                    plan = plan_kv_storage(decls, page_size=4)
                    sized = size_plan(
                        plan,
                        KVSizingInputs(
                            full_tokens=256,
                            window_tokens=256,
                            state_slots=0,
                            max_running_requests=4,
                            context_len=128,
                            req_to_token_row_width=128,
                            alignment=1,
                        ),
                    )
                    ctx = UnifiedBuildContext(
                        device="cpu",
                        start_layer=0,
                        end_layer=2,
                        max_num_reqs=4,
                        lazy_compaction=True,
                        enable_memory_saver=False,
                        need_sort=False,
                    )
                    storage = build_kv_storage(plan, sized, ctx)
                    cache = UnifiedRadixCache(
                        CacheInitParams(
                            disable=False,
                            req_to_token_pool=storage.requests,
                            token_to_kv_pool_allocator=storage.allocator,
                            page_size=4,
                            sliding_window_size=16,
                            tree_slots=storage.tree_slots(),
                            is_eagle=True,
                            tree_core_backend=backend,
                        )
                    )

                    def make_alloc_req(rid: str) -> Req:
                        r = Req(
                            rid=rid,
                            origin_input_text="",
                            origin_input_ids=list(prompt),
                            sampling_params=None,
                        )
                        storage.requests.alloc([r])
                        r.fill_ids = array("q", prompt)
                        r.full_untruncated_fill_ids = array("q", prompt)
                        r.output_ids = array("q")
                        r.kv.kv_committed_len = len(prompt)
                        r.kv.kv_allocated_len = len(prompt)
                        ids = storage.allocator.alloc(len(prompt))
                        storage.requests.write(
                            (r.kv.req_pool_idx, slice(0, len(prompt))), ids
                        )
                        return r

                    with (
                        envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(
                            True
                        ),
                        envs.SGLANG_SWA_RETAIN_WINDOWS_ONLY.override(True),
                        envs.SGLANG_SWA_RESUME_POINT_INTERVAL.override(32),
                    ):
                        r_pub = make_alloc_req("pub") if concurrent_publisher else None
                        r = make_alloc_req("eagle")
                        r.extend_end = len(prompt)
                        cache.advance_unpublished_req(r)
                        if r_pub is not None:
                            r_pub.extend_end = len(prompt)
                            cache.checkpoint(r_pub, up_to=len(prompt))
                        cache.checkpoint(r, up_to=len(prompt))
                        self.assertEqual(r.kv.retained_window_ranges("window_16"), [])
                        self.assertEqual(storage.accounting_violations(), [])
                        if r_pub is not None:
                            r_pub.finished_reason = FINISH_LENGTH(length=1)
                            release_kv_cache(r_pub, cache, checkpoint=True)
                        r.finished_reason = FINISH_LENGTH(length=1)
                        release_kv_cache(r, cache, checkpoint=True)
                    cache.evict(EvictParams(num_tokens=1000))
                    self.assertEqual(storage.accounting_violations(), [])
                    cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
