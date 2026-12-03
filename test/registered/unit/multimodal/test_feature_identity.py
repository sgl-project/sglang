"""Default VLM identity contract, independent of any model-specific opt-in."""

import itertools
import pickle
import runpy
import unittest
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.disaggregation.kv_events import BlockStored, EventBatch
from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_utils import get_new_expanded_mm_items, hash_feature_digest
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.kv_cache_builder import _enable_media_prefix_tree
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str, hash_str_to_int64
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.cache.identity import (
    build_artifact_key,
    media_preprocess_kwargs,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactInput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import get_rope_index
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.processors.unlimited_ocr import UnlimitedOCRProcessor
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_TREE_HELPERS = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "mem_cache"
        / "test_rust_tree_core_integration.py"
    )
)
_insert = _TREE_HELPERS["_insert"]
_key = _TREE_HELPERS["_key"]
_pump_insert = _TREE_HELPERS["_pump_insert"]
_tree_core = _TREE_HELPERS["_tree_core"]


def _item(value, **kwargs):
    return MultimodalDataItem(
        modality=Modality.IMAGE, feature=value, offsets=[(0, 0)], **kwargs
    )


class TestMediaPrefixIdentity(CustomTestCase):
    def test_native_media_tree_only_for_verified_deployments(self):
        arch = "Qwen2_5_VLForConditionalGeneration"
        model = SimpleNamespace(
            is_multimodal=True, hf_config=SimpleNamespace(architectures=[arch])
        )
        disagg = SimpleNamespace(
            disaggregation_mode="null", encoder_only=False, language_only=False
        )
        with (
            patch(
                "sglang.srt.mem_cache.kv_cache_builder.get_disagg", return_value=disagg
            ),
            envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(False),
        ):

            def enabled(impl=ModelImpl.SGLANG, disabled=False):
                return _enable_media_prefix_tree(model, impl, disabled)

            for candidate in (
                arch,
                "PixtralForConditionalGeneration",
                "KimiK3ForConditionalGeneration",
            ):
                with (
                    self.subTest(architecture=candidate),
                    patch.object(model.hf_config, "architectures", [candidate]),
                ):
                    self.assertTrue(enabled())
            for architectures in (
                None,
                [],
                ["KimiK31ForConditionalGeneration"],
                ["PixtralVisionModel"],
                [arch, "FutureModel"],
            ):
                with (
                    self.subTest(architectures=architectures),
                    patch.object(model.hf_config, "architectures", architectures),
                ):
                    self.assertFalse(enabled())
            self.assertFalse(enabled(disabled=True))
            self.assertFalse(enabled(ModelImpl.TRANSFORMERS))
            self.assertFalse(enabled(ModelImpl.MINDSPORE))
            with patch.object(model, "is_multimodal", False):
                self.assertFalse(enabled())
            with envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(True):
                self.assertFalse(enabled())
            for field, value in (
                ("disaggregation_mode", "prefill"),
                ("disaggregation_mode", "decode"),
                ("encoder_only", True),
                ("language_only", True),
            ):
                with (
                    self.subTest(field=field, value=value),
                    patch.object(disagg, field, value),
                ):
                    self.assertFalse(enabled())

    def test_qwen_external_positions_use_full_media_namespace(self):
        processor = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        processor.hf_config = SimpleNamespace(
            architectures=["Qwen2_5_VLForConditionalGeneration"]
        )
        processor.processor_fingerprint = "sha256:" + "12" * 32
        output = MultimodalProcessorOutput(
            input_ids=[1], mm_items=[_item(torch.zeros(8))]
        )
        processor.finalize_cache_identities(output)
        self.assertFalse(output.causal_media_prefix)

    def test_processor_contract_reaches_scheduler_input(self):
        verified = {
            KimiK3ImageProcessor: "KimiK3ForConditionalGeneration",
            QwenVLImageProcessor: "Qwen2_5_VLForConditionalGeneration",
        }
        cases = [(LlavaImageProcessor, ["LlavaForConditionalGeneration"], False)]
        for processor_type, architecture in verified.items():
            cases.append((processor_type, [architecture], True))
            for model in processor_type.models:
                if model.__name__ != architecture:
                    cases.append((processor_type, [model.__name__], False))
            for architectures in (
                None,
                [],
                ["FutureModel"],
                [architecture, "FutureModel"],
            ):
                cases.append((processor_type, architectures, False))
        for (
            processor_type,
            architectures,
            verified_model,
        ), modality in itertools.product(
            cases, (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO)
        ):
            with self.subTest(
                processor=processor_type.__name__,
                architectures=architectures,
                modality=modality,
            ):
                processor = processor_type.__new__(processor_type)
                processor.hf_config = SimpleNamespace(architectures=architectures)
                processor.processor_fingerprint = "sha256:" + "12" * 32
                output = MultimodalProcessorOutput(
                    input_ids=[1, 2, 3],
                    has_causal_image_positions=modality is Modality.IMAGE,
                    causal_media_prefix=modality is Modality.VIDEO,
                    mm_items=[
                        MultimodalDataItem(
                            modality=modality, feature=torch.zeros(8), offsets=[(1, 1)]
                        )
                    ],
                )
                processor.finalize_cache_identities(output)
                transported = pickle.loads(pickle.dumps(output))
                inputs = MultimodalInputs.from_processor_output(transported)
                expected = verified_model and (
                    modality is Modality.IMAGE
                    or (
                        processor_type is QwenVLImageProcessor
                        and modality is Modality.VIDEO
                    )
                )
                self.assertEqual(inputs.causal_media_prefix, expected)
                padded = output.build_padded_input_ids(
                    output.input_ids, inputs.mm_items
                )
                req = Req("processor-contract", None, padded, SamplingParams())
                req.media_prefix_enabled = True
                req.extend_image_inputs(inputs)
                self.assertEqual(bool(req.media_prefix_identity.boundaries), expected)
                if expected:
                    self.assertIsNone(req.cache_salt)
                else:
                    self.assertTrue(req.cache_salt.startswith("sglang-mm-v1:"))

    def test_tree_split_storage_and_event_parity(self):
        for backend, page_size, bigram in itertools.product(
            ("python", "rust"), (1, 16), (False, True)
        ):
            with self.subTest(backend=backend, page=page_size, bigram=bigram):
                first = MediaCacheSpan(16, 17, bytes([1]) * 32)
                second = MediaCacheSpan(48, 49, bytes([2]) * 32)
                original = MediaPrefixIdentity.from_spans([first])
                appended = MediaPrefixIdentity.from_spans([first, second])
                changed = MediaPrefixIdentity.from_spans(
                    [MediaCacheSpan(16, 17, bytes([1]) * 31 + b"\2")]
                )
                raw = array("q", [7] * (64 + bigram))
                keys = [
                    RadixKey(raw, is_bigram=bigram, media_identity=identity)
                    for identity in (original, appended, changed)
                ]
                core = _tree_core(
                    backend,
                    page_size=page_size,
                    is_eagle=bigram,
                    enable_media_prefix=True,
                    enable_kv_cache_events=True,
                )
                core.enable_storage = True
                _pump_insert(core, InsertParams(key=keys[0], value=torch.arange(64)))
                hashes = get_storage_hash_str(keys[0], page_size=page_size)
                leaf = core.match_prefix(
                    MatchPrefixParams(key=keys[0])
                ).last_device_node
                snapshot = core.snapshot_buffer_backup(leaf, pass_prefix_keys=True)
                self.assertIsNotNone(snapshot)
                self.assertEqual(snapshot.key.media_identity, original)
                self.assertEqual(snapshot.hash_values, hashes)
                events = core.kv_events.take()
                self.assertEqual(len(events), 1)
                self.assertEqual(
                    events[0].token_ids,
                    list(zip(raw, raw[1:])) if bigram else list(raw),
                )
                self.assertEqual(
                    events[0].block_hashes,
                    [hash_str_to_int64(value) for value in hashes],
                )
                for key, boundary in ((keys[1], 48), (keys[2], 16)):
                    expected = (boundary - bigram) // page_size * page_size
                    self.assertEqual(
                        core.match_prefix(MatchPrefixParams(key=key)).device_prefix_len,
                        expected,
                    )
                _pump_insert(
                    core, InsertParams(key=keys[1], value=torch.arange(64, 128))
                )
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[0])).device_prefix_len,
                    64,
                )
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[1])).device_prefix_len,
                    64,
                )
                self.assertEqual(
                    hashes,
                    _TREE_HELPERS["mem_cache"].get_hash_str(
                        raw, None, page_size, bigram, original.boundaries
                    ),
                )
                split = 32
                self.assertEqual(
                    hashes[split // page_size :],
                    get_storage_hash_str(
                        keys[0][split:],
                        hashes[split // page_size - 1],
                        page_size=page_size,
                    ),
                )
                self.assertNotEqual(
                    hashes, get_storage_hash_str(keys[2], page_size=page_size)
                )
                core.reset()
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[0])).device_prefix_len,
                    0,
                )
                core.set_hicache_enabled()
                core.insert_host(
                    core.root_node_handle(), keys[0], torch.arange(64), hashes
                )
                for key, boundary in (
                    (keys[0], 64 + bigram),
                    (keys[1], 48),
                    (keys[2], 16),
                ):
                    match = core.match_prefix(MatchPrefixParams(key=key))
                    expected = (boundary - bigram) // page_size * page_size
                    self.assertEqual(match.host_hit_length, expected)
                    self.assertEqual(match.device_prefix_len, 0)

    def test_slices_retain_history_after_the_media_ends(self):
        identity = MediaPrefixIdentity.from_spans([MediaCacheSpan(2, 3, bytes(32))])
        key = RadixKey(array("q", range(12)), media_identity=identity)
        self.assertEqual(key[5:].media_identity.at(0), identity.at(5))
        self.assertEqual(key[3:][2:7].media_identity, key[5:10].media_identity)
        self.assertEqual(key[5:2].media_identity, MediaPrefixIdentity())
        self.assertEqual(key[:2].media_identity, MediaPrefixIdentity())
        self.assertNotEqual(
            key[5:].child_key(), RadixKey(array("q", range(5, 12))).child_key()
        )
        for is_bigram in (False, True):
            with self.subTest(is_bigram=is_bigram):
                key.is_bigram = is_bigram
                self.assertEqual(key[1:].match_at(key, 1), len(key) - 1)


class TestFeatureIdentity(CustomTestCase):
    def test_qwen_artifacts_keep_typed_identity_without_feature_storage(self):
        processor = QwenVLImageProcessor.__new__(QwenVLImageProcessor)
        processor.model_type = "qwen2_5_vl"
        processor._processor = SimpleNamespace(image_processor=Mock())
        processor._tokenizer = None
        processor.image_config = {}
        processor.mm_preprocess_cache = SimpleNamespace(enabled=True)
        processor.precompute_hash_before_cpu_transfer = False
        processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        processor.vision_start_token_id, processor.vision_end_token_id = 1, 3
        processor.mm_tokens = SimpleNamespace(
            image_token_id=2, video_token_id=4, audio_token_id=5
        )
        key_a, key_b = "sha256:" + "aa" * 32, "sha256:" + "bb" * 32
        entry = MediaArtifactInput(key_a, key_a, Modality.IMAGE, None)
        feature = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        artifacts = []
        for value, grid, key in (
            (feature, [1, 2, 2], key_a),
            (feature + 1, [1, 2, 2], key_a),
            (feature.to(torch.float64), [1, 2, 2], key_a),
            (feature.reshape(4, 1, 2), [1, 2, 2], key_a),
            (feature, [1, 1, 4], key_a),
            (feature, [1, 2, 2], key_b),
        ):
            processor._processor.image_processor.return_value = {
                "pixel_values": value,
                "image_grid_thw": torch.tensor([grid]),
            }
            artifacts.extend(
                processor.prepare_artifact_batch([replace(entry, artifact_key=key)])
            )
        self.assertEqual(len({a.feature_hash for a in artifacts}), len(artifacts))
        template = ([1, 2, 2, 2, 2, 3], [(1, 4)], torch.zeros(3, 6), torch.zeros(1))
        with (
            patch.object(
                processor, "_build_image_prompt_template", return_value=template
            ),
            patch.object(
                processor, "_mark_cuda_ipc_features_for_deferred_reconstruction"
            ),
            patch.object(
                MultimodalDataItem, "_input_identity", side_effect=AssertionError
            ),
        ):
            full = processor.compose_image_artifacts([1, 2, 3], artifacts[:1])
            cached = processor.compose_image_artifacts(
                [1, 2, 3], [replace(artifacts[0], feature=None)]
            )
        self.assertEqual(full.mm_items[0].cache_key, cached.mm_items[0].cache_key)
        self.assertEqual(len(full.mm_items[0].cache_key), 32)
        self.assertEqual(full.padded_input_ids, cached.padded_input_ids)
        self.assertTrue(full.has_causal_image_positions)
        self.assertTrue(cached.has_causal_image_positions)
        self.assertFalse(
            MultimodalProcessorOutput(mm_items=[]).has_causal_image_positions
        )

    def test_transport_preserves_padding_until_frontend_finalization(self):
        processor = LlavaImageProcessor.__new__(LlavaImageProcessor)
        processor.processor_fingerprint = "sha256:" + "12" * 32
        processor._feature_transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        item = _item(torch.arange(8))
        item.offsets = [(1, 8)]
        item.set_pad_value()
        input_ids = array("q", [1] + [2] * 8 + [3])
        padded = MultimodalProcessorOutput.build_padded_input_ids(input_ids, [item])
        output = MultimodalProcessorOutput(
            input_ids=input_ids, padded_input_ids=padded, mm_items=[item]
        )
        # Model fast paths may build padding before wrapping transport storage.
        with patch.object(
            processor._feature_transport,
            "_wrap_tensor_for_cuda_ipc",
            side_effect=lambda t: t,
        ):
            processor._prepare_mm_items_for_transport([item])
        processor.finalize_cache_identities(output)
        self.assertEqual(
            output.padded_input_ids,
            output.build_padded_input_ids(input_ids, [item]),
        )
        self.assertNotEqual(output.padded_input_ids, padded)
        expected = output.padded_input_ids
        processor.finalize_cache_identities(output)
        self.assertIs(output.padded_input_ids, expected)

    def test_dataclass_metadata_keeps_tensor_storage_and_nested_types(self):
        @dataclass(slots=True)
        class Settings:
            crop: torch.Tensor
            output_size: tuple[int, int]

        value = Settings(torch.arange(8), (224, 224))
        with patch.object(torch.Tensor, "__deepcopy__", side_effect=AssertionError):
            digest = structured_digest(value)
            kwargs = media_preprocess_kwargs(value)
            self.assertIs(kwargs["crop"], value.crop)
            artifact = build_artifact_key(
                "sha256:" + "00" * 32,
                modality="image",
                processor_fingerprint="sha256:" + "11" * 32,
                preprocess_kwargs={"settings": value},
            )
        self.assertEqual(digest, structured_digest(value))
        value.output_size = (448, 224)
        self.assertNotEqual(digest, structured_digest(value))
        self.assertNotEqual(
            artifact,
            build_artifact_key(
                "sha256:" + "00" * 32,
                modality="image",
                processor_fingerprint="sha256:" + "11" * 32,
                preprocess_kwargs={"settings": value},
            ),
        )

    def test_request_namespace_prevents_partial_media_prefix_reuse(self):
        for backend, page_size, text_len, media_len in itertools.product(
            ("python", "rust"), (1, 16), (15, 16, 64), (1, 32)
        ):
            with (
                self.subTest(
                    backend=backend, page=page_size, text=text_len, media=media_len
                ),
                patch.object(events, "MM_ROUTING_LABELS", events.MmRoutingLabels()),
            ):
                a, b = _item(torch.zeros(8)), _item(torch.ones(8))
                a.set_pad_value()
                b.set_pad_value()
                # Simulate a short sentinel collision; full identities differ.
                b.pad_values = (a.pad_values[0], *b.pad_values[1:])
                b.pad_value = b.pad_values[0]
                # models without a causal-media contract retain whole-request isolation
                a.offsets = b.offsets = [(text_len, text_len + media_len - 1)]
                keys = []
                for index, item in enumerate((a, b, a)):
                    req = Req(
                        rid=str(index),
                        origin_input_text=None,
                        origin_input_ids=[1] * text_len
                        + item.padding_sequence(media_len)
                        + [2] * 32,
                        sampling_params=SamplingParams(),
                        cache_salt="tenant",
                    )
                    req.extend_image_inputs(MultimodalInputs(mm_items=[item]))
                    keys.append(
                        RadixKey.from_req(req, array("q", req.origin_input_ids))
                    )
                    salt = req.cache_salt
                    req.bind_multimodal_cache_namespace()
                    self.assertEqual(req.cache_salt, salt)
                self.assertNotEqual(keys[0].cache_salt, keys[1].cache_salt)
                self.assertEqual(keys[0].cache_salt, keys[2].cache_salt)
                self.assertNotEqual(
                    get_storage_hash_str(keys[0]), get_storage_hash_str(keys[1])
                )
                core = _tree_core(
                    backend,
                    page_size=page_size,
                    enable_kv_cache_events=True,
                    dynamo_kv_event_format=True,
                )
                core.take_events()
                cached_len = len(keys[0]) // page_size * page_size
                _pump_insert(
                    core, InsertParams(key=keys[0], value=torch.arange(cached_len))
                )
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[1])).device_prefix_len,
                    0,
                )
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[2])).device_prefix_len,
                    cached_len,
                )
                stored = [e for e in core.take_events() if isinstance(e, BlockStored)]
                self.assertTrue(stored)
                for event in stored:
                    self.assertEqual(event.cache_salt, keys[0].cache_salt)
                    self.assertEqual(event.request_cache_salt, "tenant")

    def test_dynamo_events_preserve_the_original_request_namespace(self):
        """Media-scoped requests must publish the caller namespace and label spans."""
        label = "8267d19b3483eda3"
        for backend, user_salt in itertools.product(
            ("python", "rust"), (None, "tenant-a")
        ):
            with (
                self.subTest(backend=backend, user_salt=user_salt),
                patch.object(events, "MM_ROUTING_LABELS", events.MmRoutingLabels()),
            ):
                core = _tree_core(
                    backend,
                    page_size=16,
                    enable_kv_cache_events=True,
                    dynamo_kv_event_format=True,
                )
                core.take_events()
                item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.zeros(8),
                    offsets=[(14, 17)],
                    routing_label=label,
                )
                mm_inputs = MultimodalInputs.from_processor_output(
                    MultimodalProcessorOutput(mm_items=[item])
                )
                tokens = list(range(14)) + item.padding_sequence(4) + [2] * 14
                req = Req(
                    rid="routing-contract",
                    origin_input_text=None,
                    origin_input_ids=tokens,
                    sampling_params=SamplingParams(),
                    cache_salt=user_salt,
                )
                req.extend_image_inputs(mm_inputs)
                self.assertNotEqual(req.cache_salt, user_salt)
                _pump_insert(
                    core,
                    InsertParams(
                        key=RadixKey.from_req(req, array("q", req.origin_input_ids)),
                        value=torch.arange(len(tokens)),
                    ),
                )
                stored = [e for e in core.take_events() if isinstance(e, BlockStored)]
                self.assertTrue(stored)
                wire = msgspec.msgpack.decode(
                    msgspec.msgpack.encode(EventBatch(ts=0.0, events=stored))
                )[1]
                for event in wire:
                    self.assertEqual(event["cache_salt"], req.cache_salt)
                    self.assertIn("request_cache_salt", event)
                    self.assertEqual(event["request_cache_salt"], user_salt)
                self.assertEqual(
                    [token for event in wire for token in event["token_ids"]],
                    tokens,
                )
                self.assertEqual(
                    [
                        block_spans
                        for event in wire
                        for block_spans in event.get("mm_routing_spans") or []
                    ],
                    [[[14, 2, label]], [[0, 2, label]]],
                )

    def test_qwen_video_fences_its_suffix_not_the_earlier_image(self):
        start, image, video = 10, 11, 12
        prefix = [1, start, image, 2, 3]
        appended = prefix + [start, video, 2, 4]
        geometry = dict(
            spatial_merge_size=2,
            image_token_id=image,
            video_token_id=video,
            vision_start_token_id=start,
            model_type="qwen2_5_vl",
            tokens_per_second=2,
            image_grid_thw=torch.tensor([[1, 2, 2]]),
        )
        first_pos, _ = get_rope_index(input_ids=torch.tensor([prefix]), **geometry)
        mixed_pos, _ = get_rope_index(
            input_ids=torch.tensor([appended]),
            video_grid_thw=torch.tensor([[1, 2, 2]]),
            **geometry,
        )
        self.assertTrue(torch.equal(first_pos, mixed_pos[..., : len(prefix)]))

        first = _item(torch.zeros(8))
        first.offsets = [(2, 2)]
        first.set_pad_value()

        def mixed_key(value):
            clip = MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=torch.full((8,), value),
                offsets=[(6, 6)],
            )
            # Deliberately use the same raw placeholder for two different clips:
            # only the suffix's full media identity should separate them.
            ids = appended.copy()
            ids[2] = first.pad_value
            req = Req("mixed", None, ids, SamplingParams(), cache_salt="tenant")
            req.media_prefix_enabled = True
            req.extend_image_inputs(
                MultimodalInputs(mm_items=[first, clip], causal_media_prefix=True)
            )
            self.assertEqual(req.cache_salt, "tenant")
            return RadixKey(
                array("q", ids),
                cache_salt=req.cache_salt,
                media_identity=req.media_prefix_identity,
            )

        self.assertEqual(mixed_key(1).match(mixed_key(2)), 6)

    def test_append_reuses_media_before_short_scalar_or_malformed_span(self):
        def key(ids, items, salt="tenant"):
            req = Req("r", None, ids, SamplingParams(), cache_salt=salt)
            req.media_prefix_enabled = True
            if items:
                req.extend_image_inputs(
                    MultimodalInputs(mm_items=items, causal_media_prefix=True)
                )
            return RadixKey(
                array("q", req.origin_input_ids),
                cache_salt=req.cache_salt,
                media_identity=req.media_prefix_identity,
            )

        first, second = _item(torch.zeros(8)), _item(torch.ones(8))
        first.set_pad_value()
        second.set_pad_value()
        first.offsets = [(16, 31)]
        previous_ids = [1] * 16 + first.padding_sequence(16) + [2] * 16
        for backend, page_size in itertools.product(("python", "rust"), (1, 16)):
            with self.subTest(backend=backend, page=page_size):
                core = _tree_core(
                    backend, page_size=page_size, enable_media_prefix=True
                )
                previous = key(previous_ids, [first])
                _pump_insert(core, InsertParams(key=previous, value=torch.arange(48)))

                def matched(k):
                    return core.match_prefix(MatchPrefixParams(key=k)).device_prefix_len

                for length, padding in ((1, "wide"), (16, "scalar"), (16, "tampered")):
                    with self.subTest(length=length, padding=padding):
                        second.offsets = [(48, 48 + length - 1)]
                        media_ids = (
                            second.padding_sequence(length)
                            if padding == "wide"
                            else [second.pad_value] * length
                        )
                        if padding == "tampered":
                            media_ids[-1] = 7
                        ids = previous_ids + media_ids + [3] * 16
                        appended = key(ids, [first, second])
                        self.assertEqual(matched(appended), 48)
                        if padding != "tampered":
                            self.assertEqual(
                                appended.media_identity,
                                MediaPrefixIdentity.from_spans(
                                    [
                                        MediaCacheSpan(16, 32, first.cache_key),
                                        MediaCacheSpan(
                                            48, 48 + length, second.cache_key
                                        ),
                                    ]
                                ),
                            )
                        self.assertEqual(matched(key(ids, [first, second], "other")), 0)
                        with envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(True):
                            self.assertEqual(matched(key(ids, [first, second])), 0)

                # two different media with the same malformed suffix retain the
                # earlier image, but never reuse KV conditioned on the suffix
                changed = _item(torch.full((8,), 2.0))
                changed.offsets = second.offsets
                malformed = key(ids, [first, second])
                _pump_insert(
                    core, InsertParams(key=malformed, value=torch.arange(len(ids)))
                )
                self.assertEqual(matched(key(ids, [first, changed])), 48)

                # A reserved token in the gap (no declared owner) must not
                # alias an otherwise byte-identical, owned second image.
                second.offsets = [(48, 48)]
                owned_ids = previous_ids + second.padding_sequence(1) + [4] * 15
                owned = key(owned_ids, [first, second])
                _pump_insert(core, InsertParams(key=owned, value=torch.arange(64)))
                self.assertEqual(matched(key(owned_ids, [first])), 48)

                # identical raw ids without their owning item must not recover its KV
                self.assertLessEqual(matched(key(previous_ids, [])), 16)
                second.offsets = None
                self.assertEqual(matched(key(previous_ids, [first, second])), 0)

    def test_partial_media_id_match_never_reuses_the_first_media_token(self):
        # Inject the collision at derivation so both items have canonical padding.
        def colliding_padding(digest):
            return (1000001, 1000002, 1000003, 1000004 + digest[0])

        with (
            patch(
                "sglang.srt.managers.req_types._compute_pad_values", colliding_padding
            ),
            patch(
                "sglang.srt.managers.mm_prefix_key._compute_pad_values",
                colliding_padding,
            ),
        ):
            keys = []
            for byte in (1, 2):
                item = _item(None)
                item.set_identity(bytes([byte]) * 32)
                item.offsets = [(15, 30)]
                ids = [7] * 15 + item.padding_sequence(16) + [8] * 17
                req = Req("r", None, ids, SamplingParams(), cache_salt="tenant")
                req.media_prefix_enabled = True
                req.extend_image_inputs(
                    MultimodalInputs(mm_items=[item], causal_media_prefix=True)
                )
                self.assertEqual(
                    req.media_prefix_identity,
                    MediaPrefixIdentity.from_spans(
                        [MediaCacheSpan(15, 31, item.cache_key)]
                    ),
                )
                keys.append(
                    RadixKey(
                        array("q", ids),
                        cache_salt=req.cache_salt,
                        media_identity=req.media_prefix_identity,
                    )
                )
        for backend, page_size in itertools.product(("python", "rust"), (1, 16)):
            with self.subTest(backend=backend, page=page_size):
                core = _tree_core(
                    backend, page_size=page_size, enable_media_prefix=True
                )
                _pump_insert(core, InsertParams(key=keys[0], value=torch.arange(48)))
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[1])).device_prefix_len,
                    15 // page_size * page_size,
                )
                self.assertEqual(
                    core.match_prefix(MatchPrefixParams(key=keys[0])).device_prefix_len,
                    48,
                )

    def test_ocr_config_updates_finalized_identity(self):
        keys = []
        for width in (512, 1024, 512):
            item = _item(torch.arange(8))
            original = item.cache_key
            # transport lifetime is owned by encoding, not by cache lookup
            item.feature = object()
            UnlimitedOCRProcessor._mix_config_into_hash([item], {"image_size": width})
            self.assertNotEqual(item.cache_key, original)
            keys.append(item.cache_key)
        self.assertNotEqual(keys[0], keys[1])
        self.assertEqual(keys[0], keys[2])

    def test_structure_is_not_flattened(self):
        x = torch.arange(16, dtype=torch.uint8)
        pairs = [
            (x, x.reshape(4, 4)),
            (x, x.view(torch.int32)),
            ([x[:4], x[4:]], [x[:8], x[8:]]),
            ([x], [[x]]),
            ([x], (x,)),
            (
                torch.tensor([42], dtype=torch.uint8),
                torch.tensor([42, 0, 0, 0], dtype=torch.uint8),
            ),
        ]
        for a, b in pairs:
            with self.subTest(a=type(a), b=type(b)):
                self.assertNotEqual(hash_feature_digest(a), hash_feature_digest(b))
        self.assertEqual(
            structured_digest(x.reshape(4, 4).T),
            structured_digest(x.reshape(4, 4).T.contiguous()),
        )

    def test_content_not_caller_hash_is_authoritative(self):
        a, b = _item(torch.zeros(8), hash=7), _item(torch.ones(8), hash=7)
        self.assertNotEqual(a.cache_key, b.cache_key)
        self.assertNotEqual(a.padding_values(), b.padding_values())
        a.set_hash(17)
        b.set_hash(17)
        self.assertNotEqual(a.cache_key, b.cache_key)

    def test_full_identity_and_combined_keys(self):
        a, b = _item(None), _item(None)
        a.set_identity(b"samehead" + b"A" * 24)
        b.set_identity(b"samehead" + b"B" * 24)
        self.assertEqual(a.hash, b.hash)  # Fault injection, not a digest collision.
        cache = MultiModalStaticCache(4096)
        cache.set(a.cache_key, EmbeddingResult(embedding=torch.tensor([17.0])))
        self.assertIsNone(cache.get_single(b.cache_key))
        cache.set(
            cache.combine_hashes([a.cache_key]),
            EmbeddingResult(embedding=torch.tensor([17.0])),
        )
        self.assertIsNone(cache.get([b.cache_key]))
        x, y = 1, 1 + (2**61 - 1)
        self.assertEqual(hash(x), hash(y))
        cache.set(
            cache.combine_hashes([x]), EmbeddingResult(embedding=torch.tensor([17.0]))
        )
        self.assertIsNone(cache.get([y]))

    def test_scheduler_same_batch_and_a_b_a(self):
        a, b = _item(torch.tensor([17.0])), _item(torch.tensor([23.0]))
        a.set_identity(b"samehead" + b"A" * 24)
        b.set_identity(b"samehead" + b"B" * 24)

        def encode(items):
            return [item.feature.reshape(1, 1) for item in items]

        with patch.object(mm_schedule, "embedding_cache", MultiModalStaticCache(4096)):
            for item in (a, b, a, b):
                output = mm_schedule._get_chunked_embedding_by_item(
                    encode, [item], 0, 1, torch.device("cpu")
                )[0]
                self.assertTrue(torch.equal(output, item.feature.reshape(1, 1)))
        with patch.object(mm_schedule, "embedding_cache", MultiModalStaticCache(4096)):
            reqs = [
                mm_schedule.PerImageRequestInfo(i, [item], [(0, 0)], 0, 1)
                for i, item in enumerate((a, b, a))
            ]
            result = mm_schedule._batch_encode_per_image_misses(
                encode, reqs, torch.device("cpu")
            )
            self.assertTrue(
                torch.equal(result[(b.cache_key, 1)], b.feature.reshape(1, 1))
            )
            self.assertEqual(len(result), 2)

    def test_split_invalidates_parent_identity(self):
        item = _item(torch.tensor([[1.0], [2.0]]))
        item.offsets = [(0, 0), (2, 2)]
        item.set_pad_value()
        parts = get_new_expanded_mm_items([item])
        self.assertEqual(len(parts), 2)
        self.assertEqual(len({item.cache_key, *(part.cache_key for part in parts)}), 3)

    def test_identity_survives_wire_without_rehash(self):
        item = _item(torch.arange(8))
        expected = item.cache_key
        for restored in (
            pickle.loads(pickle.dumps(item)),
            msgspec.msgpack.decode(
                msgspec.msgpack.encode(
                    MultimodalDataItem(
                        modality=item.modality,
                        hash=item.hash,
                        identity=item.identity,
                        pad_values=item.pad_values,
                        pad_value=item.pad_value,
                    )
                ),
                type=MultimodalDataItem,
            ),
        ):
            with patch(
                "sglang.srt.managers.mm_utils.hash_feature_digest",
                side_effect=AssertionError("already hashed"),
            ):
                self.assertEqual(restored.cache_key, expected)

    def test_python_and_rust_prefix_trees(self):
        a, b = _item(torch.zeros(32)), _item(torch.ones(32))
        a.set_pad_value()
        b.set_pad_value()
        for backend, page_size in itertools.product(("python", "rust"), (1, 16)):
            with self.subTest(backend=backend, page_size=page_size):
                core = _tree_core(backend, page_size=page_size)
                first = [1] * 16 + a.padding_sequence(32) + [2] * 16
                second = [1] * 16 + b.padding_sequence(32) + [2] * 16
                _insert(core, first, list(range(len(first))))
                match = core.match_prefix(MatchPrefixParams(key=_key(second)))
                self.assertEqual(match.device_prefix_len, 16)


if __name__ == "__main__":
    unittest.main()
