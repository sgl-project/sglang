"""Window retirement aligns to the prefix tree's page size when sharing prefixes
on static pools, keeps the allocator's page for equal-page and non-sharing
caches, and rejects unsupported or non-multiple tree pages before mutating state.
"""

import contextlib
import unittest
from array import array
from dataclasses import replace
from unittest import mock

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache import registry
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, window_sub_pool_of
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.advance import TrackingAdvance
from sglang.srt.mem_cache.static_kv_storage import (
    StaticKVStorage,
    acquire_rows,
    kv_storage_of,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_memory, get_parallel, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import storage_tree_slots
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ALLOC_PAGE = 4
TREE_PAGE = 2 * ALLOC_PAGE
WINDOW = 3 * ALLOC_PAGE
NUM_TOKENS = 12 * ALLOC_PAGE


def _build(
    *,
    tree_page_size: int,
    disable_radix: bool = False,
    swa_kv_size: int | None = None,
):
    kv_size = 64 * ALLOC_PAGE
    cfg = CacheConfig(
        page_size=ALLOC_PAGE,
        components=(ComponentType.FULL, ComponentType.SWA),
        num_layers=2,
        full_attention_layer_ids=(1,),
        sliding_window_size=WINDOW,
        kv_size=kv_size,
        max_num_reqs=4,
        max_context_len=kv_size,
    )
    patches = [mock.patch.object(fixtures, "get_device", lambda: "cpu")]
    if swa_kv_size is not None:
        patches.extend(
            [
                mock.patch.object(
                    fixtures,
                    "SWAKVPool",
                    lambda **kw: SWAKVPool(**{**kw, "size_swa": swa_kv_size}),
                ),
                mock.patch.object(
                    fixtures,
                    "SWATokenToKVPoolAllocator",
                    lambda **kw: SWATokenToKVPoolAllocator(
                        **{**kw, "size_swa": swa_kv_size}
                    ),
                ),
            ]
        )
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        cache, allocator, pool = fixtures.build_fixture(
            cfg, tree_page_size=tree_page_size, tree_core_backend="python"
        )
    if disable_radix:
        cache = UnifiedRadixCache(params=replace(cache.cache_init_params, disable=True))
    return cache, allocator, pool


def _start(allocator, pool, num_tokens: int, rid: str = "r1") -> Req:
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", range(1, num_tokens + 1)),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    req.output_ids = array("q")
    req.extra_key = None
    acquire_rows(pool, pool.state, [req])
    lens = torch.tensor([0])
    seq = torch.tensor([num_tokens])
    out = allocator.alloc_extend(lens, lens, seq, seq, torch.tensor([-1]), num_tokens)
    assert out is not None
    pool.write((req.kv.req_pool_idx, slice(0, num_tokens)), out)
    req.kv.kv_committed_len = req.kv.kv_allocated_len = num_tokens
    return req


def _retire(cache, req, frontier: int, use_swa_component: bool) -> None:
    if use_swa_component:
        swa = next(c for c in cache.components.values() if isinstance(c, SWAComponent))
        swa._free_out_of_window_slots(req, frontier)
    else:
        retire_window(req, frontier, cache)


def _available(allocator) -> tuple[int, int]:
    return (
        int(allocator.full_attn_allocator.available_size()),
        int(allocator.swa_attn_allocator.available_size()),
    )


def _finish(cache, pool, req, num_tokens: int) -> None:
    req.finished_reason = FINISH_LENGTH(length=0)
    req.refresh_fill_ids()
    cache.checkpoint(req, up_to=num_tokens)
    cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, num_tokens)])
    pool.free(req)


def _parallel_layout(layout: str):
    if layout == "cp":
        return mock.patch(
            "sglang.srt.layers.cp.base.is_cp_sharded_padded", return_value=True
        )
    return get_parallel().override(dcp_enabled=True)


def _unified(tree_page_size: int):
    setup_allocator_context()
    bundle = build_unified_bundle(
        UnifiedGeometry(
            chain="swa",
            full_layer_ids=(0,),
            swa_layer_ids=(1,),
            page_size=ALLOC_PAGE,
            window=WINDOW,
            full_tokens=64 * ALLOC_PAGE,
            swa_tokens=64 * ALLOC_PAGE,
            context_len=64 * ALLOC_PAGE,
        )
    )
    allocator = bundle.token_to_kv_pool_allocator
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=bundle.req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=tree_page_size,
            sliding_window_size=WINDOW,
            tree_slots=storage_tree_slots(allocator.storage, window=WINDOW),
        )
    )
    return cache, allocator, bundle.req_to_token_pool


class RetireWindowTreePageTest(CustomTestCase):
    def test_first_retirement_frees_whole_tree_pages_and_checkpoints(
        self,
    ) -> None:
        """Retiring at frontier 24 frees one tree page (8 rows) instead of 12;
        finishing inserts the prefix, matches it back, and eviction restores
        both pools."""
        self.addCleanup(reset_context)
        for use_swa_component in (False, True):
            with self.subTest(swa_component=use_swa_component):
                cache, allocator, pool = _build(tree_page_size=TREE_PAGE)
                initial = _available(allocator)
                req = _start(allocator, pool, NUM_TOKENS)
                sub_pool = window_sub_pool_of(allocator)
                held = _available(allocator)
                row = pool.req_to_token[req.kv.req_pool_idx, :NUM_TOKENS].tolist()

                _retire(cache, req, 2 * WINDOW, use_swa_component)
                boundary = req.kv.get_evicted_seqlen(sub_pool)
                retired = _available(allocator)

                _finish(cache, pool, req, NUM_TOKENS)
                cache.sanity_check()
                self.assertEqual(boundary, TREE_PAGE)
                self.assertEqual(retired, (held[0], held[1] + TREE_PAGE))
                match = fixtures.match_prefix(cache, list(range(1, NUM_TOKENS + 1)))
                self.assertEqual(match.device_prefix_len, NUM_TOKENS)
                path = cache.path_device_indices(match.last_device_node)
                self.assertEqual(path[:NUM_TOKENS].tolist(), row)

                cache.unlock(req.lock)
                req.lock = None
                cache.evict(
                    EvictParams(num_tokens=10**9, window_num_tokens={sub_pool: 10**9})
                )
                self.assertEqual(_available(allocator), initial)

    def test_retirement_keeps_allocator_page_outside_coarser_shared_tree(
        self,
    ) -> None:
        """Equal-page and non-sharing paths continue retiring at the allocator
        page (12 rows at frontier 24) rather than 8."""
        self.addCleanup(reset_context)
        for name, kwargs, entries in (
            ("equal", {"tree_page_size": ALLOC_PAGE}, (False, True)),
            (
                "no_sharing",
                {"tree_page_size": TREE_PAGE, "disable_radix": True},
                (False,),
            ),
        ):
            for use_swa_component in entries:
                with self.subTest(name, swa_component=use_swa_component):
                    cache, allocator, pool = _build(**kwargs)
                    sub_pool = window_sub_pool_of(allocator)
                    req = _start(allocator, pool, NUM_TOKENS)
                    held = _available(allocator)
                    _retire(cache, req, 2 * WINDOW, use_swa_component)
                    self.assertEqual(req.kv.get_evicted_seqlen(sub_pool), WINDOW)
                    self.assertEqual(_available(allocator), (held[0], held[1] + WINDOW))

    def test_swa_admission_matches_tree_page_decode_peak(self) -> None:
        """Admission refuses a short-prompt long decode when SWA capacity cannot
        cover the coarser tree-page retirement peak, and admits one that fits."""
        self.addCleanup(reset_context)
        prompt, max_new_tokens = ALLOC_PAGE, 5 * ALLOC_PAGE
        for swa_kv_size, fits in ((5 * ALLOC_PAGE, False), (7 * ALLOC_PAGE, True)):
            with self.subTest(swa_kv_size=swa_kv_size):
                cache, allocator, pool = _build(
                    tree_page_size=TREE_PAGE, swa_kv_size=swa_kv_size
                )
                budget = allocator.create_prefill_budget(cache)
                admitted, limit = budget.check_prefill(
                    extend_input_len=prompt,
                    total_tokens=prompt + max_new_tokens,
                    max_new_tokens=max_new_tokens,
                    input_tokens=prompt,
                    chunk_limit=prompt,
                )
                self.assertEqual(
                    (admitted, limit), (True, prompt) if fits else (False, None)
                )
                req = _start(allocator, pool, prompt)
                decoded = 0
                for seq_len in range(prompt, prompt + max_new_tokens):
                    retire_window(req, seq_len, cache)
                    last = pool.req_to_token[req.kv.req_pool_idx, seq_len - 1 : seq_len]
                    out = allocator.alloc_decode(
                        torch.tensor([seq_len + 1]), torch.tensor([seq_len + 1]), last
                    )
                    if out is None:
                        break
                    pool.write((req.kv.req_pool_idx, slice(seq_len, seq_len + 1)), out)
                    req.kv.kv_committed_len = req.kv.kv_allocated_len = seq_len + 1
                    decoded += 1
                self.assertEqual(decoded == max_new_tokens, fits)


class InvalidRetirementPageTest(CustomTestCase):
    """``StaticKVStorage.advance`` rejects an invalid ``page_size`` before it
    touches tracking, the window cursor, or the allocator."""

    def test_static_storage_rejects_invalid_page_before_mutation(self) -> None:
        self.addCleanup(reset_context)
        _, allocator, pool = _build(tree_page_size=TREE_PAGE)
        req = _start(allocator, pool, NUM_TOKENS)
        storage = kv_storage_of(pool, allocator)
        self.assertIsInstance(storage, StaticKVStorage)
        sub_pool = window_sub_pool_of(allocator)

        def check_rejected(page_size: int) -> None:
            before = (
                req.kv.get_evicted_seqlen(sub_pool),
                req.kv.mamba_last_track_seqlen,
                _available(allocator),
            )
            with self.assertRaises(ValueError):
                storage.advance(
                    req,
                    2 * WINDOW,
                    window=WINDOW,
                    shares_prefixes=True,
                    window_sub_pool=sub_pool,
                    tracking=TrackingAdvance(boundary=ALLOC_PAGE),
                    page_size=page_size,
                )
            self.assertEqual(
                (
                    req.kv.get_evicted_seqlen(sub_pool),
                    req.kv.mamba_last_track_seqlen,
                    _available(allocator),
                ),
                before,
            )

        for page_size in (0, -TREE_PAGE, ALLOC_PAGE // 2, ALLOC_PAGE + 2):
            with self.subTest(page_size=page_size):
                check_rejected(page_size)
        for layout in ("cp", "dcp"):
            with self.subTest(layout), _parallel_layout(layout):
                check_rejected(TREE_PAGE)


class RegisteredTreePageTest(CustomTestCase):
    """A registered tree whose page differs from the allocator's is accepted
    on static pools when it is a positive multiple, and refused at construction
    otherwise or on unified pools, prefill-aware sliding windows, or padded CP / DCP."""

    def _create(self, cache, *, prefill_aware_swa=False, is_hybrid_swa=True):
        ctx = mock.Mock(is_hybrid_swa=is_hybrid_swa, is_hybrid_ssm=False)
        ctx.tp_worker.model_runner.prefill_aware_swa = prefill_aware_swa
        with (
            mock.patch.dict(
                registry._RADIX_CACHE_REGISTRY, {"tree_page": lambda _: cache}
            ),
            get_memory().override(radix_cache_backend="tree_page"),
        ):
            return registry.create_tree_cache(ctx)

    def test_static_pools_accept_multiple_and_refuse_invalid_or_unsupported(
        self,
    ) -> None:
        self.addCleanup(reset_context)
        cache, _, _ = _build(tree_page_size=TREE_PAGE)
        self.assertIs(self._create(cache), cache)
        with self.assertRaises(NotImplementedError):
            self._create(cache, prefill_aware_swa=True)
        with _parallel_layout("dcp"), self.assertRaises(NotImplementedError):
            self._create(cache)
        bad_cache, _, _ = _build(tree_page_size=ALLOC_PAGE + 2)
        with self.assertRaises(ValueError):
            self._create(bad_cache)

    def test_unified_pools_refuse_a_coarser_tree_page(self) -> None:
        self.addCleanup(reset_context)
        cache, _, _ = _unified(ALLOC_PAGE)
        self.assertIs(self._create(cache), cache)
        cache, _, _ = _unified(TREE_PAGE)
        with self.assertRaises(NotImplementedError):
            self._create(cache, is_hybrid_swa=False)


if __name__ == "__main__":
    unittest.main()
