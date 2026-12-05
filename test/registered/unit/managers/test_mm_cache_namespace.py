import asyncio
import itertools
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    media_kv_namespace_identities,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.models.cosmos3_edge import Cosmos3EdgeForConditionalGeneration
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.cosmos3_edge import Cosmos3EdgeProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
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


def _video(value, spans):
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        feature=torch.full((1, 2), value, dtype=torch.float32),
        offsets=list(spans),
    )
    item.set_pad_value()
    return item


def _request(items, length=48, salt="team-a", page_size=16):
    ids = array("q", [11]) * length
    for item in items:
        for start, end in item.offsets:
            ids[start : end + 1] = array("q", item.padding_sequence(end - start + 1))
    req = Req("r", None, ids, SamplingParams(), cache_salt=salt)
    if items:
        req.extend_image_inputs(
            MultimodalInputs(mm_items=items), cache_page_size=page_size
        )
    return req


class TestMediaCacheNamespace(UnifiedRadixCacheFixtures, CustomTestCase):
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
        # Without a proof the request keeps its model IDs: a span holding the
        # four-word sentinel cycle shares under the caller salt, any other is named.
        for start, size, page, eligible, named in (
            (11, 5, 16, True, False),  # last possible start in the page
            (12, 16, 16, False, False),  # long enough, but crosses the page boundary
            (16, 4, 16, False, False),  # page fits; span does not
            (16, 0, 16, False, True),  # empty range is not a proof
            (16, 16, 4, False, False),
            (16, 16, 0, False, False),  # page geometry unknown
        ):
            with self.subTest(start=start, size=size, page=page):
                req = _request([_image(1, start, size)], page_size=page)
                if not eligible:
                    if named:
                        self.assert_full_namespace(req)
                    else:
                        self.assertIsNone(req.mm_cache_proof)
                        self.assertEqual(req.cache_salt, "team-a")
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

    def test_rebind_between_page_and_media_keys(self):
        item = _image(1, 16, 16)
        req = _request([item], salt="sglang-mm-page-v1:pages:team")
        plain_salt = _request([], salt=req._user_cache_salt).cache_salt
        self.assertIsNotNone(req.mm_cache_proof)
        req.media_prefix_enabled = True
        req.multimodal_inputs.causal_media_prefix = True
        req.bind_multimodal_cache_namespace(cache_page_size=16)
        self.assertEqual(req.cache_salt, plain_salt)
        self.assertIsNone(req.mm_cache_proof)
        self.assertTrue(
            RadixKey.from_req(req, req.origin_input_ids).media_identity.boundaries
        )

        with envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(True):
            req.bind_multimodal_cache_namespace(cache_page_size=16)
            self.assert_full_namespace(req)
            self.assertFalse(req.media_prefix_identity.boundaries)

        item.offsets = [(16,)]
        req.bind_multimodal_cache_namespace(cache_page_size=16)
        self.assert_full_namespace(req)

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
            first = _request([_image(1, 16, 16)], page_size=0)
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
                    req = _request(items, length=80, salt=salt, page_size=0)
                    self.assertEqual(
                        match_kv_cache(req, cache).device_prefix_len, expected
                    )

    def test_mixed_modality_out_of_order_shares_prefix(self):
        for label, items in (
            ("video before image", [_image(2, 32, 16), _video(1, [(8, 23)])]),
            (
                "interleaved image-video-image",
                [_image(1, 8, 8), _image(3, 48, 8), _video(2, [(24, 39)])],
            ),
        ):
            with self.subTest(case=label):
                original_order = list(items)
                req = _request(items, length=64, salt="team-a", page_size=16)
                self.assertEqual(items, original_order)
                self.assertIsNone(
                    media_kv_namespace_identities(
                        input_ids=req.origin_input_ids, mm_items=items
                    )
                )
                self.assertIsNone(req.mm_cache_proof)
                self.assertEqual(req.cache_salt, "team-a")

    def test_invalid_reordering_falls_back_to_full_namespace(self):
        straddling_video = _video(1, [(10, 20), (100, 110)])
        middle_image = _image(2, 50, 11)
        for label, items, length in (
            ("same-modality reversed", [_image(2, 32, 16), _image(1, 8, 16)], 64),
            ("straddling video-image", [straddling_video, middle_image], 128),
            ("straddling image-video", [middle_image, straddling_video], 128),
        ):
            with self.subTest(case=label):
                original_order = list(items)
                req = _request(items, length=length, salt="team-a", page_size=16)
                self.assertEqual(items, original_order)
                self.assertEqual(
                    media_kv_namespace_identities(
                        input_ids=req.origin_input_ids, mm_items=items
                    ),
                    tuple(item.cache_key for item in items),
                )
                self.assert_full_namespace(req)

    def test_unsorted_unbound_prefix_uses_canonical_prompt_order_across_append(self):
        video = _video(1, [(8, 10)])
        trailing = _request([_image(2, 32, 16), video], length=64, salt="team-a")
        self.assertEqual(
            trailing.cache_salt,
            "sglang-mm-v1:" + structured_digest(("team-a", (video.cache_key,))).hex(),
        )

        cfg = CacheConfig(page_size=16, kv_size=128, num_layers=1, max_context_len=80)
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, _ = build_fixture(cfg)
        image = _image(2, 20, 3)
        expected_ids = (video.cache_key, image.cache_key)
        first = _request([image, video], length=48, salt="team-a", page_size=16)
        self.assertEqual(
            first.cache_salt,
            "sglang-mm-v1:" + structured_digest(("team-a", expected_ids)).hex(),
        )
        key = RadixKey.from_req(first, first.origin_input_ids)
        cache.insert(InsertParams(key=key, value=allocator.alloc(len(key))))

        appended = _request(
            [_image(2, 20, 3), _image(3, 48, 16), _video(1, [(8, 10)])],
            length=80,
            salt="team-a",
            page_size=16,
        )
        self.assertEqual(appended.cache_salt, first.cache_salt)
        self.assertEqual(match_kv_cache(appended, cache).device_prefix_len, 48)

    def test_reordered_independent_positions_stay_isolated_and_keyed(self):
        cfg = CacheConfig(page_size=16, kv_size=256, num_layers=1, max_context_len=80)
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, _ = build_fixture(cfg)

        def build_req(trailing_val, pos_seed, delta=0, *, independent=True, length=64):
            items = [_image(trailing_val, 32, 16), _video(1, [(8, 23)])]
            ids = array("q", [11]) * length
            for item in items:
                for start, end in item.offsets:
                    ids[start : end + 1] = array(
                        "q", item.padding_sequence(end - start + 1)
                    )
            req = Req("r", None, ids, SamplingParams(), cache_salt="team-a")
            req.extend_image_inputs(
                MultimodalInputs(
                    mm_items=items,
                    has_causal_image_positions=False,
                    has_independent_positions=independent,
                    mrope_positions=torch.full((3, length), pos_seed, dtype=torch.long),
                    mrope_position_delta=torch.tensor([[delta]], dtype=torch.long),
                ),
                cache_page_size=16,
            )
            return req

        base = build_req(trailing_val=2, pos_seed=1, delta=0)
        self.assertTrue(base.cache_salt.startswith("sglang-mm-v1:"))
        self.assertIsNone(base.mm_cache_proof)
        key = RadixKey.from_req(base, base.origin_input_ids)
        cache.insert(InsertParams(key=key, value=allocator.alloc(len(key))))

        for variant in (
            build_req(trailing_val=3, pos_seed=1, delta=0),
            build_req(trailing_val=2, pos_seed=2, delta=0),
            build_req(trailing_val=2, pos_seed=1, delta=5),
        ):
            self.assertNotEqual(variant.cache_salt, base.cache_salt)
            self.assertEqual(match_kv_cache(variant, cache).device_prefix_len, 0)

        exact_repeat = build_req(trailing_val=2, pos_seed=1, delta=0)
        self.assertEqual(exact_repeat.cache_salt, base.cache_salt)
        self.assertEqual(match_kv_cache(exact_repeat, cache).device_prefix_len, 64)

        # Cross-attention models (independent=False) still reuse same-media prefixes when text is appended.
        cross_turn1 = build_req(2, pos_seed=1, independent=False, length=64)
        cross_key1 = RadixKey.from_req(cross_turn1, cross_turn1.origin_input_ids)
        cache.insert(
            InsertParams(key=cross_key1, value=allocator.alloc(len(cross_key1)))
        )
        cross_turn2 = build_req(2, pos_seed=1, independent=False, length=80)
        self.assertEqual(cross_turn2.cache_salt, cross_turn1.cache_salt)
        self.assertEqual(match_kv_cache(cross_turn2, cache).device_prefix_len, 64)

    def test_cosmos3_edge_video_keeps_spatial_shapes_with_image_and_supplied_mrope(
        self,
    ):
        reset_context()
        self.addCleanup(reset_context)
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            mm_feature_transport="cpu",
            mm_preprocess_cache_size_mb=0,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        token_map = {101: "<|image|>", 102: "<|video|>", 104: "<|vs|>", 105: "<|ve|>"}
        tokenizer = SimpleNamespace(
            convert_ids_to_tokens=lambda ids: [token_map[i] for i in ids],
            encode=lambda text, add_special_tokens=True: [1],
        )
        hf_config = SimpleNamespace(
            model_type="cosmos3_edge",
            image_token_id=101,
            video_token_id=102,
            vision_start_token_id=104,
            vision_end_token_id=105,
            vision_config=SimpleNamespace(patch_size=16),
            projector_config=SimpleNamespace(spatial_merge_size=2),
            to_dict=lambda: {"model_type": "cosmos3_edge"},
        )
        proc = Cosmos3EdgeProcessor(
            hf_config, server_args, SimpleNamespace(tokenizer=tokenizer), None
        )
        self.addCleanup(proc.shutdown)

        input_ids = [10, 104, 101, 105, 104, 102, 102, 105]
        img_shapes = torch.tensor([[2, 2]], dtype=torch.long)
        vid_shapes = torch.tensor([[2, 2], [2, 2]], dtype=torch.long)
        mrope = torch.arange(len(input_ids), dtype=torch.long).view(1, -1).expand(3, -1)
        image_data = [
            {
                "format": "processor_output",
                "pixel_values": torch.ones((4, 8), dtype=torch.float32),
                "spatial_shapes": img_shapes,
            }
        ]
        video_data = [
            {
                "format": "processor_output",
                "modality": "video",
                "pixel_values": torch.ones((8, 8), dtype=torch.float32),
                "spatial_shapes": vid_shapes,
                "mrope_positions": mrope,
                "mrope_position_delta": torch.tensor([[0]], dtype=torch.long),
            }
        ]
        out = asyncio.run(
            proc.process_mm_data_async(
                image_data=image_data,
                audio_data=None,
                input_text=input_ids,
                request_obj=GenerateReqInput(
                    input_ids=input_ids, image_data=image_data, video_data=video_data
                ),
            )
        )
        video_item = next(item for item in out.mm_items if item.is_video())
        self.assertTrue(out.has_independent_positions)
        self.assertFalse(out.has_causal_image_positions)
        self.assertTrue(
            torch.equal(
                Cosmos3EdgeForConditionalGeneration._get_spatial_shapes(video_item),
                vid_shapes,
            )
        )


if __name__ == "__main__":
    unittest.main()
