"""Unit tests for caller multimodal routing labels on KV events.

`mm_routing_labels` gives one opaque label to each media input, matched to the
processed items within each media type. SGLang keeps its own item identity: a
label never changes hashes, pad values or reuse. In the "dynamo" KV event
format, the recorder maps each labeled item's pad values to the first label
seen in the native cache namespace and reports per-block `[start, length, label]` runs on BlockStored
(`mm_routing_spans`), so an external router can translate those blocks into
its own routing representation. The default format ignores labels.
"""

import functools
import unittest
from array import array
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import BlockStored, EventBatch, StorageMedium
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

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
        request = Req(
            rid="fingerprint",
            origin_input_text=None,
            origin_input_ids=[1, 2],
            sampling_params=SamplingParams(),
            cache_salt="caller",
        )
        request.extend_image_inputs(mm_inputs)
        request.register_mm_routing_labels()
        labeled, unlabeled = mm_inputs.mm_items
        self.assertEqual(labeled.routing_label, LABEL_U)
        self.assertEqual(labeled.processor_fingerprint, fingerprint)
        self.assertEqual(labeled.identity, final_identity)
        self.assertEqual(labeled.padding_values(), final_padding)
        self.assertIsNone(unlabeled.routing_label)
        labels = self.registry.labels_for(request.cache_salt)
        for value in labeled.padding_values():
            self.assertEqual(labels.get(value), LABEL_U)
        for value in initial_padding:
            self.assertIsNone(labels.get(value))
        for value in unlabeled.padding_values():
            self.assertIsNone(labels.get(value))

    def test_capacity_bounds_pads_across_namespaces(self):
        self.registry.register(X, LABEL_U, "first")
        self.registry.register(X, LABEL_V, "second")
        self.registry.register(X, LABEL_V, "first")
        self.registry.register(Y, LABEL_V, "third")

        self.assertEqual(self.registry.labels_for("first"), dict.fromkeys(X, LABEL_U))
        self.assertIsNone(self.registry.labels_for("second"))
        self.assertEqual(self.registry.labels_for("third"), dict.fromkeys(Y, LABEL_V))

    def test_capacity_evicts_oldest_image_within_one_salt(self):
        cache = RadixCache.create_simulated(
            page_size=4, enable_kv_cache_events=True, dynamo_kv_event_format=True
        )
        cache.take_events()
        nodes = []
        third = tuple(value + 1 for value in Y)
        for pads, label in ((X, "first"), (Y, "second"), (third, "third")):
            self.registry.register(pads, label, "shared")
            key = RadixKey(array("q", pads), cache_salt="shared")
            nodes.append(cache.insert(InsertParams(key=key)).last_device_node)
            [stored] = cache.take_events()
            self.assertEqual(stored.mm_routing_spans, [[(0, 4, label)]])

        expected_spans = (None, [[(0, 4, "second")]], [[(0, 4, "third")]])
        for node, expected in zip(nodes, expected_spans):
            cache.kv_events.record_store(node, medium=StorageMedium.CPU)
            [stored] = cache.take_events()
            self.assertEqual(stored.mm_routing_spans, expected)

    def test_shared_pad_keeps_first_label_while_an_item_still_uses_it(self):
        registry = events.MmRoutingLabels(capacity=4)
        registry.register((1, 2), "first")
        registry.register((2, 3), "second")
        registry.register((4,), "third")
        self.assertEqual(
            registry.labels_for(None), {2: "first", 3: "second", 4: "third"}
        )
        registry.register((5, 6), "fourth")
        self.assertEqual(
            registry.labels_for(None), {4: "third", 5: "fourth", 6: "fourth"}
        )

    def test_same_item_in_distinct_namespaces_keeps_each_routing_label(self):
        cache = RadixCache.create_simulated(
            page_size=4, enable_kv_cache_events=True, dynamo_kv_event_format=True
        )
        cache.take_events()
        nodes = []
        for label in (LABEL_U, LABEL_V):
            item = MultimodalDataItem(
                modality=Modality.IMAGE, hash=0xDEADBEEF, routing_label=label
            )
            inputs = MultimodalInputs.from_processor_output(
                MultimodalProcessorOutput(mm_items=[item])
            )
            tokens = array("q", item.padding_sequence(4))
            request = Req(
                rid=label,
                origin_input_text=None,
                origin_input_ids=tokens,
                sampling_params=SamplingParams(),
                cache_salt=label,
            )
            request.extend_image_inputs(inputs)
            request.register_mm_routing_labels()
            key = RadixKey.from_req(request, tokens)
            node = cache.insert(InsertParams(key=key)).last_device_node
            nodes.append(node)
            [stored] = cache.take_events()
            self.assertEqual(stored.mm_routing_spans, [[(0, 4, label)]])

        for node, label in zip(nodes, (LABEL_U, LABEL_V)):
            cache.kv_events.record_store(node, medium=StorageMedium.CPU)
            [stored] = cache.take_events()
            self.assertEqual(stored.mm_routing_spans, [[(0, 4, label)]])

    def test_page_proof_namespace_registers_its_routing_label(self):
        events.enable_mm_routing_labels()
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1, 2),
            offsets=[(0, 15)],
            routing_label=LABEL_U,
        )
        item.set_pad_value()
        request = Req(
            rid="proof",
            origin_input_text=None,
            origin_input_ids=array("q", item.padding_sequence(16)),
            sampling_params=SamplingParams(),
            cache_salt="caller",
        )
        request.extend_image_inputs(
            MultimodalInputs(mm_items=[item]), cache_page_size=16
        )
        request.register_mm_routing_labels()
        self.assertIsNotNone(request.mm_cache_proof)
        self.assertNotEqual(request.cache_salt, "caller")
        self.assertEqual(
            self.registry.labels_for(request.cache_salt),
            dict.fromkeys(item.padding_values(), LABEL_U),
        )
        self.assertFalse(self.registry.labels_for("caller"))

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
