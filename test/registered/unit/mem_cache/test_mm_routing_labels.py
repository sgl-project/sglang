"""Unit tests for caller multimodal routing labels on KV events.

`mm_routing_labels` gives one opaque label to each media input, matched to the
processed items within each media type. SGLang keeps its own item identity: a
label never changes hashes, pad values or reuse. In the "dynamo" KV event
format, the recorder maps each labeled item's pad values to the first label
seen and reports per-block `[start, length, label]` runs on BlockStored
(`mm_routing_spans`), so an external router can translate those blocks into
its own routing representation. The default format ignores labels.
"""

import functools
import unittest
from array import array
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import BlockStored, EventBatch
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

X = (11_000_000_001, 12_000_000_002, 13_000_000_003, 14_000_000_004)
Y = (21_000_000_001, 22_000_000_002, 23_000_000_003, 24_000_000_004)
LABEL_U = "9e3779b97f4a7c15"
LABEL_V = "0123456789abcdef"


def item_tokens(values, count, offset=0):
    return [values[(offset + index) % len(values)] for index in range(count)]


def stored(block_hash, parent, token_ids, spans=None):
    return BlockStored(
        block_hashes=[block_hash],
        parent_block_hash=parent,
        token_ids=token_ids,
        block_size=len(token_ids),
        lora_id=None,
        mm_routing_spans=spans,
    )


class TestMmRoutingLabels(CustomTestCase):
    def setUp(self):
        self._saved = events.MM_ROUTING_LABELS
        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=8)
        self.registry = events.MM_ROUTING_LABELS

    def tearDown(self):
        events.MM_ROUTING_LABELS = self._saved

    def test_spans_mark_labeled_runs_per_block(self):
        self.registry.register(X, LABEL_U)
        self.registry.register(Y, LABEL_V)
        block0 = list(range(100, 110)) + item_tokens(X, 6)
        block1 = item_tokens(X, 10, offset=6) + item_tokens(Y, 6)
        self.assertEqual(
            events.mm_routing_spans(block0 + block1, 16, 2),
            [[(10, 6, LABEL_U)], [(0, 10, LABEL_U), (10, 6, LABEL_V)]],
        )

    def test_skipped_text_blocks_keep_block_alignment(self):
        # Rust tree core events cover several blocks; text blocks skip the
        # scan but still report an empty span list in their position.
        self.registry.register(X, LABEL_U)
        text = list(range(100, 116))
        self.assertEqual(
            events.mm_routing_spans(text + item_tokens(X, 16) + text, 16, 3),
            [[], [(0, 16, LABEL_U)], []],
        )

    def test_processor_output_registers_labels_after_msgpack(self):
        # Processor finalization can change pad values before tokenizer IPC;
        # event labels must use the final identity and survive the transfer.
        labeled = MultimodalDataItem(
            modality=Modality.IMAGE, hash=0xDEADBEEF, routing_label=LABEL_U
        )
        unlabeled = MultimodalDataItem(modality=Modality.IMAGE, hash=0xFEEDFACE)
        labeled.set_pad_value()
        initial_padding = labeled.padding_values()
        fingerprint = "sha256:" + "12" * 32
        labeled.bind_processor_fingerprint(fingerprint)
        final_identity, final_padding = labeled.identity, labeled.padding_values()
        self.assertNotEqual(initial_padding, final_padding)
        req = TokenizedGenerateReqInput(
            input_text="",
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=MultimodalProcessorOutput(mm_items=[labeled, unlabeled]),
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            mm_routing_labels={"image": [LABEL_U, ""]},
        )
        decoded = msgpack_decode(msgpack_encode(req))
        self.assertEqual(decoded.mm_routing_labels, {"image": [LABEL_U, ""]})
        events.enable_mm_routing_labels()
        mm_inputs = MultimodalInputs.from_processor_output(decoded.mm_inputs)
        labeled, unlabeled = mm_inputs.mm_items
        self.assertEqual(labeled.routing_label, LABEL_U)
        self.assertEqual(labeled.processor_fingerprint, fingerprint)
        self.assertEqual(labeled.identity, final_identity)
        self.assertEqual(labeled.padding_values(), final_padding)
        self.assertIsNone(unlabeled.routing_label)
        for value in labeled.padding_values():
            self.assertEqual(self.registry.get(value), LABEL_U)
        for value in initial_padding:
            self.assertIsNone(self.registry.get(value))
        for value in unlabeled.padding_values():
            self.assertIsNone(self.registry.get(value))

    def test_label_does_not_change_item_identity(self):
        labeled = MultimodalDataItem(
            modality=Modality.IMAGE, hash=0xDEADBEEF, routing_label=LABEL_U
        )
        plain = MultimodalDataItem(modality=Modality.IMAGE, hash=0xDEADBEEF)
        for item in (labeled, plain):
            item.bind_processor_fingerprint("sha256:" + "12" * 32)
            item.set_pad_value()
        self.assertEqual(labeled.hash, plain.hash)
        self.assertEqual(labeled.cache_key, plain.cache_key)
        self.assertEqual(labeled.padding_values(), plain.padding_values())

    def test_batched_labels_follow_each_request(self):
        req = GenerateReqInput(
            text=["one", "two"],
            image_data=[["a"], ["b", "c"]],
            mm_routing_labels=["01", ["02", "03"]],
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req[0].mm_routing_labels, ["01"])
        self.assertEqual(req[1].mm_routing_labels, ["02", "03"])

    def test_parallel_samples_keep_labels_with_all_media(self):
        req = GenerateReqInput(
            text="Compare these",
            image_data=["a.jpg", "b.jpg"],
            video_data=["a.mp4", "b.mp4"],
            audio_data=["a.wav", "b.wav"],
            mm_routing_labels=["I1", "I2", "V1", "V2", "A1", "A2"],
            sampling_params={"n": 2},
        )
        req.normalize_batch_and_arguments()
        for sample in (req[0], req[1]):
            self.assertEqual(sample.image_data, ["a.jpg", "b.jpg"])
            self.assertEqual(sample.video_data, ["a.mp4", "b.mp4"])
            self.assertEqual(sample.audio_data, ["a.wav", "b.wav"])
            self.assertEqual(
                sample.mm_routing_labels_by_modality(),
                {"image": ["I1", "I2"], "video": ["V1", "V2"], "audio": ["A1", "A2"]},
            )

    def test_encoder_items_in_prompt_order_get_their_own_labels(self):
        # Encoder disaggregation builds items in prompt order across types:
        # video, image, video, image. Each still gets its own label.
        image, video, start, end = 7, 8, 5, 6
        processor = SimpleNamespace(
            IM_TOKEN_ID=image,
            VIDEO_TOKEN_ID=video,
            IM_START_TOKEN_ID=start,
            IM_END_TOKEN_ID=end,
            spatial_merge_size=1,
        )
        processor.build_input_ids = functools.partial(
            BaseMultimodalProcessor.build_input_ids, processor
        )
        prompt = [1, start, video, end, 2, start, image, end] * 2
        output = BaseMultimodalProcessor.get_mm_data(
            processor,
            prompt,
            {Modality.IMAGE: torch.zeros(6, 2), Modality.VIDEO: torch.zeros(8, 2)},
            img_grid_thw=torch.tensor([[1, 1, 2], [1, 2, 2]]),
            video_grid_thw=torch.tensor([[1, 2, 2], [1, 1, 4]]),
        )
        self.assertEqual(
            [item.modality for item in output.mm_items],
            [Modality.VIDEO, Modality.IMAGE] * 2,
        )
        events.attach_mm_routing_labels(
            output.mm_items, {"image": ["I1", "I2"], "video": ["V1", "V2"]}
        )
        self.assertEqual(
            [item.routing_label for item in output.mm_items], ["V1", "I1", "V2", "I2"]
        )

    def test_video_slice_groups_keep_labels_off_cache_keys(self):
        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()
        ids = array("q", [1, 99, 2, 99, 3, 99, 4, 99])
        items = [
            MultimodalDataItem(
                modality=modality,
                hash=index + 1,
                offsets=[(2 * index + 1, 2 * index + 1)],
                routing_group_index=group,
            )
            for index, (modality, group) in enumerate(
                [
                    (Modality.VIDEO, 0),
                    (Modality.VIDEO, 0),
                    (Modality.IMAGE, None),
                    (Modality.VIDEO, None),
                ]
            )
        ]
        keys = [item.cache_key for item in items]
        events.attach_mm_routing_labels(
            items, {"image": ["image"], "video": [LABEL_U, LABEL_V]}
        )
        self.assertEqual(
            [item.routing_label for item in items], [LABEL_U, LABEL_U, "image", LABEL_V]
        )
        for index, item in enumerate(items):
            item.clear_identity()
            item.hash = index + 1
        self.assertEqual([item.cache_key for item in items], keys)
        output = MultimodalProcessorOutput(
            input_ids=list(ids), mm_items=items, im_token_id=99, video_token_id=99
        )
        wire = TokenizedGenerateReqInput(
            input_text="",
            input_ids=ids,
            input_embeds=None,
            mm_inputs=output,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        decoded = msgpack_decode(msgpack_encode(wire)).mm_inputs
        self.assertEqual(
            [item.routing_group_index for item in decoded.mm_items], [0, 0, None, None]
        )
        prefill = MultimodalInputs.from_processor_output(output)
        decode = MultimodalInputs.from_processor_output(decoded)
        self.assertEqual(pad_mm_tokens(ids, prefill), pad_mm_tokens(ids, decode))
        self.assertEqual(list(ids), output.input_ids)
        self.assertEqual([item.cache_key for item in decode.mm_items], keys)
        salts = []
        padded = pad_mm_tokens(ids, decode)
        for inputs in (prefill, decode):
            req = Req(
                rid="video-slice-group",
                origin_input_text="",
                origin_input_ids=padded,
                sampling_params=SamplingParams(),
            )
            req.multimodal_inputs = inputs
            req.bind_multimodal_cache_namespace()
            salts.append(req.cache_salt)
        self.assertEqual(*salts)
        # Split slices do not enter the global pad_value -> label map, so a
        # shared slice cannot pin later videos to the first video's label.
        for item in decode.mm_items[:2]:
            for value in item.padding_values():
                self.assertIsNone(events.MM_ROUTING_LABELS.get(value))
        req = Req(
            rid="video-slice-radix",
            origin_input_text="",
            origin_input_ids=padded,
            sampling_params=SamplingParams(),
        )
        req.multimodal_inputs = decode
        cache = RadixCache.create_simulated(
            page_size=8,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=True,
        )
        cache.take_events()
        cache.insert(InsertParams(key=RadixKey.from_req(req, padded), value=None))
        stored_events = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        self.assertEqual(
            [s for e in stored_events for s in (e.mm_routing_spans or [])],
            [[(1, 1, LABEL_U), (3, 1, LABEL_U), (5, 1, "image"), (7, 1, LABEL_V)]],
        )

    def test_shared_opening_slice_keeps_cache_key_and_resolves_per_video_label(self):
        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()

        def build_req(prefix_token, video_specs):
            tokens = [prefix_token]
            items = []
            labels = []
            for group_idx, (label, slice_hashes) in enumerate(video_specs):
                labels.append(label)
                for h in slice_hashes:
                    start = len(tokens)
                    tokens.extend([99, 99, 99, 99])
                    items.append(
                        MultimodalDataItem(
                            modality=Modality.VIDEO,
                            hash=h,
                            offsets=[(start, start + 3)],
                            routing_group_index=group_idx,
                        )
                    )
                    tokens.append(7)
            events.attach_mm_routing_labels(items, {"video": labels})
            output = MultimodalProcessorOutput(
                input_ids=list(tokens),
                mm_items=items,
                im_token_id=99,
                video_token_id=99,
            )
            mm_inputs = MultimodalInputs.from_processor_output(output)
            padded = pad_mm_tokens(array("q", tokens), mm_inputs)
            req = Req(
                rid=f"video-occ-{prefix_token}",
                origin_input_text="",
                origin_input_ids=padded,
                sampling_params=SamplingParams(),
            )
            req.multimodal_inputs = mm_inputs
            req.bind_multimodal_cache_namespace()
            return req, padded, mm_inputs

        req_a, padded_a, mm_a = build_req(10, [(LABEL_U, [101, 202])])
        req_b, padded_b, mm_b = build_req(20, [(LABEL_V, [101, 303])])
        # Shared opening slice keeps identical cache identity and pad values.
        self.assertEqual(mm_a.mm_items[0].cache_key, mm_b.mm_items[0].cache_key)
        self.assertEqual(
            mm_a.mm_items[0].padding_values(), mm_b.mm_items[0].padding_values()
        )

        cache = RadixCache.create_simulated(
            page_size=1,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=True,
        )
        cache.take_events()
        cache.insert(InsertParams(key=RadixKey.from_req(req_a, padded_a), value=None))
        events_a = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        labels_a = {
            label
            for event in events_a
            for block in (event.mm_routing_spans or [])
            for _, _, label in block
        }
        self.assertEqual(labels_a, {LABEL_U})

        cache.insert(InsertParams(key=RadixKey.from_req(req_b, padded_b), value=None))
        events_b = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        spans_b = [
            (block_idx, span)
            for event in events_b
            for block_idx, block in enumerate(event.mm_routing_spans or [])
            for span in block
        ]
        # Positions 1..4 (shared opening slice) and 6..9 (video B's second slice)
        # must both report LABEL_V rather than colliding with LABEL_U.
        self.assertEqual(
            spans_b,
            [(pos, (0, 1, LABEL_V)) for pos in (1, 2, 3, 4, 6, 7, 8, 9)],
        )

        # Both videos in a single prompt also resolve per occurrence.
        req_both, padded_both, _ = build_req(
            30, [(LABEL_U, [101, 202]), (LABEL_V, [101, 303])]
        )
        cache.insert(
            InsertParams(key=RadixKey.from_req(req_both, padded_both), value=None)
        )
        events_both = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        both_by_pos = {
            block_idx: span[2]
            for event in events_both
            for block_idx, block in enumerate(event.mm_routing_spans or [])
            for span in block
        }
        self.assertEqual(both_by_pos[1], LABEL_U)
        self.assertEqual(both_by_pos[11], LABEL_V)

    def test_glm5_next_single_slice_video_stays_out_of_global_routing_registry(self):
        from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor

        events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
        events.enable_mm_routing_labels()

        processor = Glm4vImageProcessor.__new__(Glm4vImageProcessor)
        processor.hf_config = SimpleNamespace(
            model_type="glm5_next",
            vision_config=SimpleNamespace(spatial_merge_size=2),
        )
        processor.processor_fingerprint = "sha256:" + "12" * 32
        processor._pixel_values_dtype = None

        slice_pixels = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        single = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=slice_pixels,
            offsets=[(1, 2)],
            model_specific_data={"video_grid_thw": torch.tensor([[1, 2, 4]])},
        )
        (single_item,) = processor._postprocess_mm_items_before_transport(
            [single], images=[]
        )
        self.assertEqual(single_item.routing_group_index, 0)
        events.attach_mm_routing_labels([single_item], {"video": [LABEL_U]})
        single_out = MultimodalProcessorOutput(
            input_ids=[1, 99, 99, 2],
            mm_items=[single_item],
            im_token_id=99,
            video_token_id=99,
        )
        single_mm = MultimodalInputs.from_processor_output(single_out)
        for value in single_mm.mm_items[0].padding_values():
            self.assertIsNone(events.MM_ROUTING_LABELS.get(value))

        # Unlabeled 2-slice video sharing that opening slice must emit None, not LABEL_U.
        two_slice = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.cat([slice_pixels, slice_pixels + 100], dim=0),
            offsets=[(1, 2), (4, 5)],
            model_specific_data={"video_grid_thw": torch.tensor([[2, 2, 4]])},
        )
        two_items = processor._postprocess_mm_items_before_transport(
            [two_slice], images=[]
        )
        two_out = MultimodalProcessorOutput(
            input_ids=[3, 99, 99, 4, 99, 99],
            mm_items=two_items,
            im_token_id=99,
            video_token_id=99,
        )
        two_mm = MultimodalInputs.from_processor_output(two_out)
        self.assertEqual(
            two_mm.mm_items[0].padding_values(), single_mm.mm_items[0].padding_values()
        )
        padded = pad_mm_tokens(array("q", two_out.input_ids), two_mm)
        req = Req(
            rid="unlabeled-two-slice",
            origin_input_text="",
            origin_input_ids=padded,
            sampling_params=SamplingParams(),
        )
        req.multimodal_inputs = two_mm
        cache = RadixCache.create_simulated(
            page_size=2,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=True,
        )
        cache.take_events()
        cache.insert(InsertParams(key=RadixKey.from_req(req, padded), value=None))
        stored_evts = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        self.assertTrue(all(e.mm_routing_spans is None for e in stored_evts))

    def test_l3_prefetch_and_buffer_mode_preserve_sliced_mm_routing_spans(self):
        import importlib.util
        import sys
        from types import ModuleType
        from unittest import mock

        from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
        from sglang.srt.mem_cache.unified_radix_cache import (
            UnifiedRadixCache,
            _OngoingPrefetch,
        )
        from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity

        # Verify req_mm_routing_spans respects enabled flag and max_len clamp.
        item_a = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(4, 11)],
            routing_label=LABEL_U,
            routing_group_index=0,
        )
        item_b = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=[(12, 15)],
            routing_label=LABEL_V,
            routing_group_index=1,
        )
        req = SimpleNamespace(
            multimodal_inputs=MultimodalInputs(mm_items=[item_a, item_b]),
        )
        self.assertEqual(events.req_mm_routing_spans(req, 16), ())
        events.enable_mm_routing_labels()
        self.assertEqual(
            events.req_mm_routing_spans(req, 16),
            ((4, 12, LABEL_U), (12, 16, LABEL_V)),
        )
        self.assertEqual(events.req_mm_routing_spans(req, 10), ((4, 10, LABEL_U),))

        # Verify _trim_buffer_prefetch_full_head slices old_key.mm_routing_spans cleanly.
        handle = CacheRequestHandle(rid="prefetch-trim", attempt_id=0)
        full_spans = ((4, 12, LABEL_U), (12, 16, LABEL_V))
        prefetch_key = RadixKey(
            array("q", list(range(104, 116))),
            mm_routing_spans=events.slice_mm_routing_spans(full_spans, 4, 16),
        )
        self.assertEqual(
            prefetch_key.mm_routing_spans, ((0, 8, LABEL_U), (8, 12, LABEL_V))
        )
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(page_size=4)
        cache.buffer_pipeline = SimpleNamespace(
            _prefetch_prefix_ctx={
                handle: (list(range(100, 104)), None, None, MediaPrefixIdentity())
            }
        )
        cache.ongoing_prefetch = {}
        cache.cache_controller = SimpleNamespace(
            trim_prefetch_full_head=lambda op, trim: None
        )
        op = SimpleNamespace(storage_start=4, sidecar_hash_values=None)
        info = _OngoingPrefetch(
            anchor_node_id=1,
            prefetch_key=prefetch_key,
            host_indices=torch.zeros(12, dtype=torch.int64),
            operation=op,
            anchor_lock_params=None,
            comp_xfers={},
        )
        trimmed, rem, _ = cache._trim_buffer_prefetch_full_head(
            handle, info, op, full_match_len=8, hit_tokens=12
        )
        self.assertEqual(rem, 8)
        self.assertEqual(
            trimmed.prefetch_key.mm_routing_spans, ((0, 4, LABEL_U), (4, 8, LABEL_V))
        )

        # Verify BufferModePipeline preserves full-span mm_routing_spans both
        # via set_prefix_ctx and via suffix-relative prefetch_key fallback.
        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = SimpleNamespace(
            page_size=4,
            tree_core=SimpleNamespace(is_eagle=False),
        )
        pipeline._prefetch_prefix_ctx = {}
        pipeline._prefetch_routing_spans = {}
        op_with_id = SimpleNamespace(id=7)
        info_stage = _OngoingPrefetch(
            anchor_node_id=1,
            prefetch_key=prefetch_key,
            host_indices=torch.zeros(12, dtype=torch.int64),
            operation=op_with_id,
            anchor_lock_params=None,
            comp_xfers={},
        )
        staged_full = pipeline._build_staged_prefetch(
            handle,
            info_stage,
            prefix_tokens=list(range(100, 104)),
            num_tokens=12,
            hash_values=["h0", "h1", "h2"],
            aux_xfers=[],
            occupied_tokens=12,
            mm_routing_spans=full_spans,
        )
        self.assertEqual(staged_full.mm_routing_spans, full_spans)
        staged_fallback = pipeline._build_staged_prefetch(
            handle,
            info_stage,
            prefix_tokens=list(range(100, 104)),
            num_tokens=8,
            hash_values=["h0", "h1"],
            aux_xfers=[],
            occupied_tokens=8,
        )
        self.assertEqual(staged_fallback.mm_routing_spans, ((4, 12, LABEL_U),))

        # Verify LMCacheUnifiedRadixCache.prefetch_from_storage preserves spans
        # without requiring the optional LMCache MP package.
        lm_meta = ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
        lm_meta.LMCacheExternalFlow = SimpleNamespace
        lm_meta.LMCachePendingStore = SimpleNamespace
        lm_conn = ModuleType("lmcache.integration.sglang.unified_lmcache_mp_connector")
        lm_conn.UnifiedLMCacheMPConnector = object
        with mock.patch.dict(
            sys.modules, {lm_meta.__name__: lm_meta, lm_conn.__name__: lm_conn}
        ):
            spec = importlib.util.find_spec(
                "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache"
            )
            lm_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(lm_mod)
        lmcache = lm_mod.LMCacheUnifiedRadixCache.__new__(
            lm_mod.LMCacheUnifiedRadixCache
        )
        lmcache._external_flows = {}
        lmcache.tree_core = SimpleNamespace(
            page_size=4,
            is_eagle=False,
            prefetch_anchor_info=lambda _node: (None, None),
        )
        lmcache.lmcache_connector = SimpleNamespace(
            build_cache_salt=lambda salt, extra: salt,
            submit_lookup=lambda *a, **kw: "lookup-token",
        )
        lmcache.prefetch_from_storage(
            handle,
            1,
            list(range(104, 116)),
            matched_prefix_tokens=list(range(100, 104)),
            mm_routing_spans=full_spans,
        )
        flow_key = lmcache._external_flows[handle.rid].key
        self.assertEqual(flow_key.mm_routing_spans, full_spans)
        self.assertEqual(flow_key[:12].mm_routing_spans, ((4, 12, LABEL_U),))

    def test_rust_tree_core_occurrence_spans_repeat_evict_and_exception(self):
        import importlib
        import sys
        import types

        from sglang.srt.disaggregation.kv_events import StorageMedium

        adapter_mod_name = "sglang.srt.mem_cache.rust_tree_core.adapter"
        ext_mod_name = "sglang.srt.mem_cache.rust_tree_core.extension"
        stubbed = False
        if adapter_mod_name in sys.modules:
            rust_adapter = sys.modules[adapter_mod_name]
        else:
            stub = types.ModuleType(ext_mod_name)
            stub.bindings = SimpleNamespace(
                InsertParamsBinding=lambda **kw: SimpleNamespace(**kw)
            )
            sys.modules[ext_mod_name] = stub
            stubbed = True
            rust_adapter = importlib.import_module(adapter_mod_name)

        try:
            events.MM_ROUTING_LABELS = events.MmRoutingLabels(capacity=32)
            events.enable_mm_routing_labels()

            s0 = list(X)
            s1 = list(Y)
            s2 = [31_000_000_001, 32_000_000_002, 33_000_000_003, 34_000_000_004]
            text = [1, 2, 3, 4]

            class _FakeBinding:
                def __init__(self):
                    self.queue = []
                    self.steps = []
                    self.fail_next = False

                def take_events(self):
                    out, self.queue = self.queue, []
                    return out

                def begin_insert(self, _params):
                    if self.fail_next:
                        self.fail_next = False
                        raise RuntimeError("injected insert failure")
                    step_events, prefix_len = self.steps.pop(0)
                    self.queue.extend(step_events)
                    return SimpleNamespace(
                        actions=[],
                        result=(
                            None
                            if prefix_len is None
                            else SimpleNamespace(
                                prefix_len=prefix_len,
                                last_device_node=1,
                                mamba_exist=False,
                                swa_branch_inserted=False,
                                host_insert_dropped=False,
                                rotation_tail_declined=False,
                                adopted_ranges=None,
                                cache_actions=[],
                            )
                        ),
                    )

                def resume_insert(self):
                    return self.begin_insert(None)

                def insert_host(self, *_args, **_kwargs):
                    step_events, prefix_len, inserted_node = self.steps.pop(0)
                    self.queue.extend(step_events)
                    return SimpleNamespace(
                        prefix_len=prefix_len,
                        total_len=prefix_len,
                        last_device_node=1,
                        inserted_host_node=inserted_node,
                        host_insert_dropped=False,
                        mamba_exist=False,
                        cache_actions=[],
                    )

            def stored_evt(hashes, parent, toks, medium=StorageMedium.GPU):
                return (
                    "block_stored",
                    hashes,
                    parent,
                    toks,
                    4,
                    medium.value,
                    None,
                    None,
                    None,
                    None,
                    False,
                )

            def removed_evt(hashes, medium=StorageMedium.GPU):
                return ("block_removed", hashes, medium.value, None)

            binding = _FakeBinding()
            core = rust_adapter.RustUnifiedTreeCore.__new__(
                rust_adapter.RustUnifiedTreeCore
            )
            core._binding = binding
            core._bindings = SimpleNamespace(
                InsertParamsBinding=lambda **kw: SimpleNamespace(**kw)
            )
            core._ids = SimpleNamespace(core=lambda x: x, tree=lambda x: x)
            core._family_slot_ids = {}
            core._emit_request_cache_salt = False
            core.device = torch.device("cpu")
            core._page_size = 4
            core._active_insert_key = None
            core.kv_events = rust_adapter._RustKVCacheEventRecorder(
                binding, True, 4, events.KvEventLoraNames(), dynamo_format=True
            )

            # (i) Shared opening slice across Video A and Video B + HiCache backup.
            key_a = RadixKey(
                array("q", text + s0 + s1), mm_routing_spans=((4, 12, LABEL_U),)
            )
            binding.steps.append(
                ([stored_evt([100, 101, 102], None, text + s0 + s1)], 0)
            )
            core.begin_insert(InsertParams(key=key_a, value=None))

            key_b = RadixKey(
                array("q", [5, 6, 7, 8] + s0 + s2), mm_routing_spans=((4, 12, LABEL_V),)
            )
            binding.steps.append(
                ([stored_evt([200, 201, 202], None, [5, 6, 7, 8] + s0 + s2)], 0)
            )
            core.begin_insert(InsertParams(key=key_b, value=None))
            # CPU backup of B's shared opening block, GPU evict, then GPU reload.
            binding.queue.extend(
                [
                    stored_evt([201], 200, s0, StorageMedium.CPU),
                    removed_evt([201], StorageMedium.GPU),
                    stored_evt([201], 200, s0, StorageMedium.GPU),
                ]
            )
            evts = core.take_events()
            self.assertEqual(
                evts[0].mm_routing_spans, [[], [(0, 4, LABEL_U)], [(0, 4, LABEL_U)]]
            )
            self.assertEqual(
                evts[1].mm_routing_spans, [[], [(0, 4, LABEL_V)], [(0, 4, LABEL_V)]]
            )
            self.assertEqual(evts[2].mm_routing_spans, [[(0, 4, LABEL_V)]])
            self.assertEqual(evts[4].mm_routing_spans, [[(0, 4, LABEL_V)]])

            # (ii) Repeated opening slice S0 at [0, 4) ("v1") and [8, 12) ("v2"):
            # [0, 8) is already cached; step 1 unevicts [8, 12) before a barrier
            # (tail_offset=None), step 2 inserts [12, 16); insert_host also resolves
            # parent-relative suffix at depth 8.
            key_prefix = RadixKey(
                array("q", s0 + s1), mm_routing_spans=((0, 8, LABEL_U),)
            )
            binding.steps.append(([stored_evt([300, 301], None, s0 + s1)], 0))
            core.begin_insert(InsertParams(key=key_prefix, value=None))
            core.take_events()

            key_rep = RadixKey(
                array("q", s0 + s1 + s0 + s2),
                mm_routing_spans=((0, 8, LABEL_U), (8, 16, LABEL_V)),
            )
            binding.steps.append(([stored_evt([302], 301, s0)], None))
            binding.steps.append(([stored_evt([303], 302, s2)], 12))
            core.begin_insert(InsertParams(key=key_rep, value=None))
            core.resume_insert()
            rep_evts = core.take_events()
            self.assertEqual(rep_evts[0].mm_routing_spans, [[(0, 4, LABEL_V)]])
            self.assertEqual(rep_evts[1].mm_routing_spans, [[(0, 4, LABEL_V)]])

            host_suffix = RadixKey(
                array("q", s0 + s2), mm_routing_spans=((0, 8, LABEL_V),)
            )
            binding.steps.append(
                ([stored_evt([302, 303], 301, s0 + s2, StorageMedium.CPU)], 0, 9)
            )
            core.insert_host(
                1, host_suffix, torch.zeros(8, dtype=torch.int64), ["h0", "h1"]
            )
            (host_evt,) = core.take_events()
            self.assertEqual(
                host_evt.mm_routing_spans, [[(0, 4, LABEL_V)], [(0, 4, LABEL_V)]]
            )

            # (iii) Live CPU-backed block [201] unevicted by an unlabeled insert
            # must preserve LABEL_V (no destructive erasure while live on CPU).
            binding.queue.append(removed_evt([201], StorageMedium.GPU))
            key_b_unlabeled = RadixKey(array("q", [5, 6, 7, 8] + s0 + s2))
            binding.steps.append(([stored_evt([201], 200, s0)], 12))
            core.begin_insert(InsertParams(key=key_b_unlabeled, value=None))
            live_evts = core.take_events()
            self.assertEqual(live_evts[-1].mm_routing_spans, [[(0, 4, LABEL_V)]])
            self.assertIn(201, core.kv_events._block_routing_spans)

            # (iv) insert_host with 2 uncoalesced events where result.prefix_len
            # is the offset of first_stored_idx (not last_stored_idx).
            host_multi = RadixKey(
                array("q", s0 + s1 + s2),
                mm_routing_spans=((4, 8, LABEL_U), (8, 12, LABEL_V)),
            )
            binding.steps.append(
                (
                    [
                        stored_evt([401], 301, s1, StorageMedium.CPU),
                        stored_evt([402], 401, s2, StorageMedium.CPU),
                    ],
                    4,
                    11,
                )
            )
            core.insert_host(
                1, host_multi, torch.zeros(12, dtype=torch.int64), ["h0", "h1", "h2"]
            )
            multi_evts = core.take_events()
            self.assertEqual(multi_evts[0].mm_routing_spans, [[(0, 4, LABEL_U)]])
            self.assertEqual(multi_evts[1].mm_routing_spans, [[(0, 4, LABEL_V)]])

            # (v) Coalesced [unevict + new_leaf] when parent fell out of _block_depth
            # resolves start offset from aligned_len - len(tokens), while a full-match
            # unevict (prefix_len == aligned_len) does not misattribute it.
            key_coal = RadixKey(
                array("q", text + s0 + s1 + s2),
                mm_routing_spans=((4, 8, LABEL_U), (8, 16, LABEL_V)),
            )
            binding.steps.append(([stored_evt([502, 503], 999, s1 + s2)], 12))
            core.begin_insert(InsertParams(key=key_coal, value=None))
            (coal_evt,) = core.take_events()
            self.assertEqual(
                coal_evt.mm_routing_spans, [[(0, 4, LABEL_V)], [(0, 4, LABEL_V)]]
            )
            binding.steps.append(([stored_evt([501], 998, s0)], 16))
            core.begin_insert(InsertParams(key=key_coal, value=None))
            (full_match_evt,) = core.take_events()
            self.assertIsNone(full_match_evt.mm_routing_spans)

            # (vi) Eviction from last resident tier clears stale spans & _block_depth
            # so a later unlabeled insert at root emits None rather than LABEL_U.
            binding.queue.append(removed_evt([100, 101, 102], StorageMedium.GPU))
            key_unlabeled = RadixKey(array("q", text + s0 + s1))
            binding.steps.append(
                ([stored_evt([100, 101, 102], None, text + s0 + s1)], 0)
            )
            core.begin_insert(InsertParams(key=key_unlabeled, value=None))
            evict_evts = core.take_events()
            self.assertIsNone(evict_evts[-1].mm_routing_spans)
            # Evicting block 102 alone prunes it from _block_depth.
            binding.queue.append(removed_evt([102], StorageMedium.GPU))
            core.take_events()
            self.assertNotIn(102, core.kv_events._block_depth)

            # (vii) Exception during begin_insert must clear _active_insert_key.
            binding.fail_next = True
            with self.assertRaisesRegex(RuntimeError, "injected insert failure"):
                core.begin_insert(InsertParams(key=key_a, value=None))
            self.assertIsNone(core._active_insert_key)
        finally:
            if stubbed:
                sys.modules.pop(adapter_mod_name, None)
                sys.modules.pop(ext_mod_name, None)

    def test_radix_cache_insert_reports_spans_in_the_dynamo_format(self):
        # The real producer path: insert -> record_store -> BlockStored spans.
        # The default format reports none, even for a labeled item.
        self.registry.register(X, LABEL_U)
        tokens = list(range(100, 110)) + item_tokens(X, 22)
        for dynamo_format, expected in (
            (True, [[(10, 6, LABEL_U)], [(0, 16, LABEL_U)]]),
            (False, [[], []]),
        ):
            with self.subTest(dynamo_format=dynamo_format):
                cache = RadixCache.create_simulated(
                    page_size=16,
                    enable_kv_cache_events=True,
                    dynamo_kv_event_format=dynamo_format,
                )
                cache.take_events()
                cache.insert(InsertParams(key=RadixKey(tokens), value=None))
                stored = [e for e in cache.take_events() if isinstance(e, BlockStored)]
                spans = [
                    block_spans
                    for event in stored
                    for block_spans in (
                        event.mm_routing_spans or [[]] * len(event.block_hashes)
                    )
                ]
                self.assertEqual(spans, expected)

    def test_coalescing_long_chains_keeps_spans_aligned(self):
        recorder = events.KVCacheEventRecorder(enabled=True, page_size=1)
        recorder.enqueue(stored(0, None, [X[0]], [[(0, 1, LABEL_U)]]))
        for block in range(1, 1000):
            recorder.enqueue(stored(block, block - 1, [block]))
        recorder.enqueue(stored(1000, 999, [Y[0]], [[(0, 1, LABEL_V)]]))
        (event,) = recorder.take()
        self.assertEqual(len(event.mm_routing_spans), len(event.block_hashes))
        self.assertEqual(event.mm_routing_spans[0], [(0, 1, LABEL_U)])
        self.assertEqual(event.mm_routing_spans[1000], [(0, 1, LABEL_V)])
        self.assertTrue(all(spans == [] for spans in event.mm_routing_spans[1:1000]))

    def test_enqueue_coalescing_keeps_spans_aligned(self):
        recorder = events.KVCacheEventRecorder(enabled=True, page_size=16)
        recorder.enqueue(stored(1, None, list(range(16))))
        recorder.enqueue(stored(2, 1, item_tokens(X, 16), [[(0, 16, LABEL_U)]]))
        recorder.enqueue(stored(3, 2, list(range(16))))
        (event,) = recorder.take()
        self.assertEqual(event.block_hashes, [1, 2, 3])
        self.assertEqual(event.mm_routing_spans, [[], [(0, 16, LABEL_U)], []])

    def test_wire_format_is_an_optional_map_key(self):
        with_spans = stored(2, None, item_tokens(X, 4), [[(0, 4, LABEL_U)]])
        without = stored(3, None, [1, 2, 3, 4])
        batch = EventBatch(ts=0.0, events=[with_spans, without])
        decoded = msgspec.msgpack.decode(msgspec.msgpack.Encoder().encode(batch))
        self.assertEqual(decoded[1][0]["mm_routing_spans"], [[[0, 4, LABEL_U]]])
        self.assertNotIn("mm_routing_spans", decoded[1][1])  # omitted when None


if __name__ == "__main__":
    unittest.main()
