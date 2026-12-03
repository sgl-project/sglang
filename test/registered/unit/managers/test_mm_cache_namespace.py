import itertools
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _image(value, start, size):
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=torch.full((1, 2), value, dtype=torch.float32),
        offsets=[(start, start + size - 1)],
    )
    item.set_pad_value()
    return item


def _request(items, length=48, salt="team-a", page_size=16, raw=False):
    ids = array("q", [11]) * length
    for item in items:
        for start, end in item.offsets:
            ids[start : end + 1] = array("q", item.padding_sequence(end - start + 1))
    req = Req("r", None, ids, SamplingParams(), cache_salt=salt)
    if items:
        req.extend_image_inputs(
            MultimodalInputs(mm_items=items),
            **{"raw_cache_page_size" if raw else "cache_page_size": page_size},
        )
    return req


class TestMediaCacheNamespace(UnifiedRadixCacheFixtures, CustomTestCase):
    def test_raw_page_size_opts_out_only_bigram_keys_and_unaligned_pages(self):
        radix = RadixCache.__new__(RadixCache)
        radix.page_size = 512
        unified = UnifiedRadixCache.__new__(UnifiedRadixCache)
        unified.tree_core = SimpleNamespace(page_size=512)
        sched = SimpleNamespace(
            model_config=SimpleNamespace(is_multimodal=True),
            page_size=64,
            logical_page_size=512,
        )
        algos = SpeculativeAlgorithm
        for tree, algo, logical, expected in (
            (radix, algos.NONE, 512, 64),
            (unified, algos.NONE, 512, 64),
            (radix, algos.DFLASH, 512, 64),
            (unified, algos.DSPARK, 512, 64),
            (unified, algos.NGRAM, 512, 64),
            (unified, algos.STANDALONE, 512, 64),
            (radix, algos.EAGLE, 512, 0),
            (unified, algos.EAGLE3, 512, 0),
            (unified, algos.FROZEN_KV_MTP, 512, 0),
            (radix, algos.DFLASH, 100, 0),
        ):
            with self.subTest(tree=type(tree).__name__, algo=algo, logical=logical):
                tree.disable = False
                tree.logical_page_size = logical
                sched.tree_cache = tree
                sched.spec_algorithm = algo
                self.assertEqual(Scheduler._mm_raw_cache_page_size(sched), expected)

    def assert_full_namespace(self, req):
        expected = structured_digest(
            (
                req._user_cache_salt,
                tuple(i.cache_key for i in req.multimodal_inputs.mm_items),
            )
        )
        self.assertEqual(req.cache_salt, "sglang-mm-v1:" + expected.hex())
        self.assertIsNone(req.mm_cache_proof)
        self.assertEqual(
            RadixKey.from_req(req, req.origin_input_ids).token_ids,
            req.origin_input_ids,
        )

    def test_page_must_cover_entire_proof(self):
        # A lookup ending on the first touched page must have seen the complete identity.
        for start, size, page, eligible in (
            (11, 5, 16, True),  # last possible start in the page
            (12, 16, 16, False),  # long enough, but crosses the page boundary
            (16, 4, 16, False),  # page fits; span does not
            (16, 0, 16, False),  # empty range is not a proof
            (16, 16, 4, False),
            (16, 16, 0, False),  # page geometry unknown
        ):
            with self.subTest(start=start, size=size, page=page):
                req = _request([_image(1, start, size)], page_size=page)
                if not eligible:
                    self.assert_full_namespace(req)
                    continue
                self.assertIsNotNone(req.mm_cache_proof)
                original = req.origin_input_ids[:]
                key = RadixKey.from_req(req, req.origin_input_ids)
                self.assertEqual(req.origin_input_ids, original)
                changed = [
                    i for i, (a, b) in enumerate(zip(original, key.token_ids)) if a != b
                ]
                self.assertEqual(changed, list(range(start, start + 5)))
                # A capped lookup views the projected prefix, not unmodified model IDs.
                limited = RadixKey.from_req(req, req.origin_input_ids, limit=page)
                self.assertEqual(limited.raw_token_ids(), key.token_ids[:page])

    def test_rebind_drops_stale_proof(self):
        first, second = _image(1, 16, 16), _image(2, 48, 16)
        req = _request([first, second], length=80)
        self.assertIsNotNone(req.mm_cache_proof)
        # The frontend describes the full image but the actual prompt was truncated.
        req.origin_input_ids = req.origin_input_ids[:50]
        req.bind_multimodal_cache_namespace(cache_page_size=16)
        self.assert_full_namespace(req)

    def test_plain_text_retains_salt_without_using_a_reserved_media_root(self):
        for salt in (None, "team-a"):
            with self.subTest(salt=salt):
                text = _request([], salt=salt)
                key = RadixKey.from_req(text, text.origin_input_ids)
                self.assertEqual(key.cache_salt, salt)
                self.assertIs(key.token_ids, text.origin_input_ids)
        media = _request([_image(1, 16, 16)])
        text = _request([], salt=media.cache_salt)
        self.assertNotEqual(text.cache_salt, media.cache_salt)
        self.assertEqual(
            _request([], salt=media.cache_salt).cache_salt, text.cache_salt
        )

    def test_declared_span_is_not_proof_of_actual_model_padding(self):
        for case in ("scalar padding", "missing offsets"):
            with self.subTest(case=case):
                item = _image(1, 16, 16)
                req = _request([item])
                if case == "scalar padding":
                    req.origin_input_ids[16:32] = array("q", [item.pad_value]) * 16
                else:
                    item.offsets = None
                req.bind_multimodal_cache_namespace(cache_page_size=16)
                self.assert_full_namespace(req)

    def test_incomplete_or_noninteger_offsets_fall_back_without_raising(self):
        for offsets in ([(16,)], [(16.5, 31)], [None]):
            with self.subTest(offsets=offsets):
                item = _image(1, 16, 16)
                req = _request([item])
                item.offsets = offsets
                req.bind_multimodal_cache_namespace(cache_page_size=16)
                self.assert_full_namespace(req)

    def test_append_reuses_only_proven_pages_in_the_same_namespace(self):
        # Drive the native tree with the same request key constructor used by
        # match and insertion. A key-only comparison would miss tree page semantics.
        cfg = CacheConfig(page_size=16, kv_size=128, num_layers=1, max_context_len=80)
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, _ = build_fixture(cfg, tree_core_backend="rust")
        first = _request([_image(1, 16, 16)])
        key = RadixKey.from_req(first, first.origin_input_ids)
        cache.insert(InsertParams(key=key, value=allocator.alloc(len(key))))
        for label, items, salt, expected in (
            ("appended image", [_image(1, 16, 16), _image(2, 48, 16)], "team-a", 48),
            ("changed image", [_image(2, 16, 16)], "team-a", 16),
            ("different caller salt", [_image(1, 16, 16)], "team-b", 0),
        ):
            with self.subTest(case=label):
                req = _request(items, length=80, salt=salt)
                original = req.origin_input_ids[:]
                hit = match_kv_cache(req, cache)
                self.assertEqual(hit.device_prefix_len, expected)
                self.assertEqual(req.origin_input_ids, original)

    def test_raw_prompt_shares_through_swa_and_mamba_trees(self):
        """Hybrid-attention trees must reuse an appended-image prefix like a plain one.

        A Mamba state exists only where a request ended, so a prompt that diverges
        inside the cached one reuses nothing there.
        """
        full, swa, mamba = ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA
        grid = itertools.product(
            ("python", "rust"),
            (
                ((full,), {}, 16),
                ((full, swa), dict(sliding_window_size=16), 16),
                ((full, mamba), dict(enable_mamba_extra_buffer=True), 0),
            ),
        )
        for backend, (components, options, changed_hit) in grid:
            self.cfg = CacheConfig(
                page_size=16,
                components=components,
                kv_size=512,
                max_context_len=80,
                **options,
            )
            with patch(
                "sglang.test.kits.unified_radix_cache.fixtures.get_device",
                return_value="cpu",
            ):
                cache, allocator, pool = build_fixture(
                    self.cfg, tree_core_backend=backend
                )
            first = _request([_image(1, 16, 16)], raw=True)
            self._insert(
                cache,
                allocator,
                pool,
                list(first.origin_input_ids),
                cache_salt=first.cache_salt,
            )
            for label, items, salt, expected in (
                ("appended", [_image(1, 16, 16), _image(2, 48, 16)], "team-a", 48),
                ("changed", [_image(2, 16, 16)], "team-a", changed_hit),
                ("other salt", [_image(1, 16, 16)], "team-b", 0),
            ):
                with self.subTest(backend=backend, tree=components[-1], case=label):
                    req = _request(items, length=80, salt=salt, raw=True)
                    self.assertEqual(
                        match_kv_cache(req, cache).device_prefix_len, expected
                    )


if __name__ == "__main__":
    unittest.main()
