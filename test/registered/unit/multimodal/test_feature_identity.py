"""Default VLM identity contract, independent of any model-specific opt-in."""

import asyncio
import itertools
import pickle
import runpy
import subprocess
import sys
import unittest
from array import array
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.kv_events import BlockStored, EventBatch
from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_utils import get_new_expanded_mm_items, hash_feature_digest
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.cache.identity import (
    build_artifact_key,
    media_preprocess_kwargs,
)
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactInput
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.srt.multimodal.processors.mlama import MllamaImageProcessor
from sglang.srt.multimodal.processors.muse_spark_omni import (
    MuseSpark1xOmniMultimodalProcessor,
)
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


def _media(seed, modality=Modality.IMAGE):
    item = MultimodalDataItem(modality=modality, feature=torch.full((8,), seed))
    item.set_pad_value()
    return item


def _prompt(*parts):
    """Padded ids and request-owned items; a part is text ids or (item, span lengths)."""
    ids, items = [], []
    for part in parts:
        if isinstance(part, list):
            ids += part
            continue
        item, span_lens = part
        item = msgspec.structs.replace(item, offsets=[])
        for span_len in span_lens:
            item.offsets.append((len(ids), len(ids) + span_len - 1))
            # One break token after each span, like a patch-row separator.
            ids += item.padding_sequence(span_len) + [9]
        items.append(item)
    return ids, items


def _mm_req(ids, items, cache_salt="tenant", causal=True, **kwargs):
    req = Req(
        rid="r",
        origin_input_text=None,
        origin_input_ids=array("q", ids),
        sampling_params=SamplingParams(),
        cache_salt=cache_salt,
        **kwargs,
    )
    if items:
        req.extend_image_inputs(
            MultimodalInputs(mm_items=items, has_causal_image_positions=causal)
        )
    return req


# "eagle" keys the tree by token bigrams, as EAGLE, EAGLE3 and frozen-KV MTP do.
_RADIX_KINDS = {
    "radix": RadixCache,
    "eagle": RadixCache,
    "subclass": type("StorageRadixCache", (RadixCache,), {}),
}


def _prefix_cache(kind, page_size):
    """(insert, match_prefix) of a legacy radix cache or a unified tree core."""
    if kind in _RADIX_KINDS:
        cache = _RADIX_KINDS[kind](
            CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=page_size,
                is_eagle=kind == "eagle",
            )
        )
        return cache.insert, cache.match_prefix
    core = _tree_core(kind, page_size=page_size)
    return partial(_pump_insert, core), core.match_prefix


class TestFeatureIdentity(CustomTestCase):
    def test_request_types_do_not_eagerly_load_identity_or_scheduler(self):
        # Hashing is lazy: wire-type imports must not undo the lightweight split.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import sglang.srt.managers.req_types; "
                "assert 'sglang.srt.multimodal.cache.identity' not in sys.modules; "
                "assert 'sglang.srt.managers.schedule_batch' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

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

    def test_muse_artifact_identity_is_adopted_before_transport(self):
        processor = MuseSpark1xOmniMultimodalProcessor.__new__(
            MuseSpark1xOmniMultimodalProcessor
        )
        processor.preprocess_config = SimpleNamespace(use_gpu_preprocess=False)
        processor._feature_transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        processor.image_start_id, processor.image_end_id = 1, 3
        processor.patch_id, processor.video_id, processor.audio_id = 2, 4, 5
        processor.audio_start_id = processor.audio_end_id = None
        processor._tokenizer = Mock()
        processor._tokenizer.encode.return_value = [1, 2, 2, 3]
        key = "sha256:" + "aa" * 32
        entry = MediaArtifactInput(key, key, Modality.IMAGE, None)
        feature = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        artifacts = []
        for value in (feature, feature + 1, feature.to(torch.float64)):
            with patch(
                "sglang.srt.multimodal.processors.muse_spark_omni.preprocess_image",
                return_value=(value, 2),
            ):
                artifacts.extend(processor.prepare_artifact_batch([entry]))
        self.assertEqual(len({a.feature_hash for a in artifacts}), len(artifacts))
        processor.preprocess_config.use_gpu_preprocess = True
        processor.prepare_media_artifacts = AsyncMock(return_value=artifacts[:1])
        with (
            patch.object(
                processor._feature_transport,
                "_wrap_tensor_for_cuda_ipc",
                side_effect=lambda t: t,
            ),
            patch.object(
                MultimodalDataItem, "_input_identity", side_effect=AssertionError
            ),
        ):
            output = asyncio.run(
                processor._process_cached_images([b"image"], "<image>", None)
            )
        self.assertEqual(
            output.mm_items[0].cache_key, artifacts[0].feature_hash.to_bytes(32, "big")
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
            ("python", "rust"), (1, 16), (15, 16), (1, 32)
        ):
            with self.subTest(
                backend=backend, page=page_size, text=text_len, media=media_len
            ):
                a, b = _item(torch.zeros(8)), _item(torch.ones(8))
                a.set_pad_value()
                b.set_pad_value()
                # Simulate a short sentinel collision; full identities differ.
                b.pad_values = (a.pad_values[0], *b.pad_values[1:])
                b.pad_value = b.pad_values[0]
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
                        RadixKey(
                            array("q", req.origin_input_ids), cache_salt=req.cache_salt
                        )
                    )
                    salt = req.cache_salt
                    req.bind_multimodal_cache_namespace()
                    self.assertEqual(req.cache_salt, salt)
                self.assertNotEqual(keys[0].cache_salt, keys[1].cache_salt)
                self.assertEqual(keys[0].cache_salt, keys[2].cache_salt)
                self.assertNotEqual(
                    get_storage_hash_str(keys[0]), get_storage_hash_str(keys[1])
                )
                core = _tree_core(backend, page_size=page_size)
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

    def test_empty_numpy_retains_shape_and_dtype(self):
        keys = [
            structured_digest(np.empty(shape, dtype=dtype))
            for shape, dtype in itertools.product(
                ((0,), (0, 3), (0, 4)), (np.uint8, np.float32)
            )
        ]
        self.assertEqual(len(keys), len(set(keys)))

    def test_dynamo_events_publish_cache_namespace_and_media_spans(self):
        """Check the actual cache namespace and media spans on the release wire format."""
        label = "8267d19b3483eda3"
        for backend, user_salt, force_namespace in itertools.product(
            ("python", "rust"), (None, "tenant-a"), (False, True)
        ):
            with (
                self.subTest(
                    backend=backend,
                    user_salt=user_salt,
                    force_namespace=force_namespace,
                ),
                envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(force_namespace),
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
                    offsets=[(12, 17)],
                    routing_label=label,
                )
                mm_inputs = MultimodalInputs.from_processor_output(
                    MultimodalProcessorOutput(
                        mm_items=[item], has_causal_image_positions=True
                    )
                )
                tokens = list(range(12)) + item.padding_sequence(6) + [2] * 14
                req = Req(
                    rid="routing-contract",
                    origin_input_text=None,
                    origin_input_ids=tokens,
                    sampling_params=SamplingParams(),
                    cache_salt=user_salt,
                )
                req.extend_image_inputs(mm_inputs)
                if force_namespace:
                    self.assertNotEqual(req.cache_salt, user_salt)
                else:
                    self.assertEqual(req.cache_salt, user_salt)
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
                    if req.cache_salt is None:
                        self.assertNotIn("cache_salt", event)
                    else:
                        self.assertEqual(event["cache_salt"], req.cache_salt)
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
                    [[[12, 4, label]], [[0, 2, label]]],
                )

    def test_padding_bound_media_share_kv_prefixes(self):
        """Requests must reuse the KV of every leading token whose input is equal.

        Text before different media, and the earlier turns of a session that
        appends media, stay cached at every page size and span alignment; a hit
        never reaches past the first token of a span whose media differ.
        """
        sys, a, b, c = [1] * 32, _media(1.0), _media(2.0), _media(3.0)
        clip = _media(4.0, Modality.AUDIO)
        turn1 = [sys, (a, [32]), [2] * 20]
        turn2 = [*turn1, (b, [32]), [3] * 20]
        turn3 = [*turn2, (c, [32]), [4] * 20]
        # A one-token clip cannot hold its identity, so it is named in the namespace.
        weak1 = [*turn1, (clip, [1]), [5] * 20]
        weak2 = [*weak1, (b, [32]), [6] * 20]
        # Each further short clip renames the namespace, so nothing is reused.
        weak3 = [*weak1, (_media(5.0, Modality.AUDIO), [1]), [6] * 20]
        whole = None
        # (cached, incoming, salt of the cached request, reused tokens)
        cases = (
            (turn1, [sys, (b, [32]), [2] * 20], "tenant", len(sys)),
            (turn1, turn2, "tenant", whole),
            (turn2, turn3, "tenant", whole),
            ([sys, (a, [32]), (b, [32])], [sys, (b, [32]), (a, [32])], "tenant", 32),
            ([sys, (a, [32]), (a, [32])], [sys, (a, [32]), (b, [32])], "tenant", 65),
            (turn1, turn2, "other", 0),
            (turn1, weak1, "tenant", 0),
            (weak1, weak2, "tenant", whole),
            (weak1, weak3, "tenant", 0),
        )
        # Spans starting in the last three tokens of a 16- and a 64-token page.
        for text_len in (61, 62, 63):
            tail = [[1] * text_len, (a, [32]), [2] * 20]
            cases += (
                (tail, [*tail, (b, [32]), [3] * 20], "tenant", whole),
                (tail, [[1] * text_len, (b, [32])], "tenant", text_len),
            )
        kinds = ("radix", "eagle", "subclass", "python", "rust")
        grid = itertools.product(kinds, (1, 16, 64), enumerate(cases))
        for kind, page_size, (index, case) in grid:
            cached, incoming, cached_salt, reused = case
            with self.subTest(kind=kind, page=page_size, case=index):
                insert, match_prefix = _prefix_cache(kind, page_size)
                keys = []
                for parts, salt in ((cached, cached_salt), (incoming, "tenant")):
                    req = _mm_req(*_prompt(*parts), cache_salt=salt)
                    keys.append(
                        RadixKey(req.origin_input_ids, cache_salt=req.cache_salt)
                    )
                if reused is whole:
                    reused = len(keys[0])
                # N raw tokens form N - 1 bigrams.
                unit_loss = 1 if kind == "eagle" else 0
                reused = max(reused - unit_loss, 0)
                cached_len = (len(keys[0]) - unit_loss) // page_size * page_size
                insert(InsertParams(key=keys[0], value=torch.arange(cached_len)))
                self.assertEqual(
                    match_prefix(MatchPrefixParams(key=keys[1])).device_prefix_len,
                    min(reused, cached_len) // page_size * page_size,
                )

    def test_kv_namespace_names_media_through_last_unbound_item(self):
        """Media whose padding cannot prove its identity must stay namespaced.

        Otherwise a short or forged sentinel span could reuse another media's KV.
        """
        a, b, clip = _media(1.0), _media(2.0), _media(4.0, Modality.AUDIO)
        text = [1] * 16
        bound_ids, bound_items = _prompt(text, (a, [8]), text, (b, [8]), text)
        b_start = bound_items[1].offsets[0][0]

        def edited(ids=None, **item_fields):
            items = [bound_items[0], msgspec.structs.replace(bound_items[1])]
            for name, value in item_fields.items():
                setattr(items[1], name, value)
            return ids or bound_ids, items

        forged = msgspec.structs.replace(b)
        # A first-sentinel collision; the full identities still differ.
        forged.pad_values = (a.pad_values[0], *b.pad_values[1:])
        scalar_ids = list(bound_ids)
        scalar_ids[b_start : b_start + 8] = [b.pad_value] * 8
        swapped_ids, swapped_items = _prompt(text, (b, [8]), text, (clip, [1]))
        # (ids, items), number of leading identities in the namespace (None: no namespace)
        cases = {
            "bound": ((bound_ids, bound_items), None),
            "repeated": (_prompt(text, (a, [8]), (a, [8])), None),
            "rows": (_prompt(text, (a, [4, 4, 4]), text), None),
            "mixed": (_prompt(text, (a, [8]), (clip, [4]), [5, 6], (b, [8])), None),
            "page_tail": (_prompt(text[:13], (a, [8]), (clip, [4]), (b, [8])), None),
            "one_token": (_prompt(text, (a, [8]), text, (b, [1])), 2),
            "short": (_prompt(text, (a, [8]), text, (b, [3])), 2),
            "narrow_row": (_prompt(text, (a, [8]), text, (b, [4, 2])), 2),
            "unbound_then_bound": (_prompt(text, (a, [8]), (clip, [1]), (b, [8])), 2),
            "unbound_after_bound": ((swapped_ids, swapped_items[::-1]), 2),
            "scalar_padding": (edited(scalar_ids), 2),
            "forged_sentinel": (_prompt(text, (a, [8]), text, (forged, [8])), 2),
            "no_offsets": (edited(offsets=None), 2),
            "malformed": (edited(offsets=[None]), 2),
            "overlap": (edited(offsets=[(b_start, b_start + 7)] * 2), 2),
            "truncated": (edited(bound_ids[: b_start + 6]), 2),
            "unowned_sentinel": (edited(bound_ids + [a.pad_value]), 2),
            "sentinel_without_media": ((bound_ids, []), 0),
            "preprocessed": (
                (
                    bound_ids,
                    [
                        msgspec.structs.replace(item, format=input_format)
                        for item, input_format in zip(
                            bound_items,
                            (
                                MultimodalInputFormat.PROCESSOR_OUTPUT,
                                MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
                            ),
                        )
                    ],
                ),
                None,
            ),
        }
        for name, ((ids, items), num_named) in cases.items():
            for force in (False, True):
                with self.subTest(case=name, force=force):
                    with envs.SGLANG_FORCE_MM_KV_NAMESPACE.override(force):
                        req = _mm_req(ids, items)
                    if force and items:
                        num_named = len(items)
                    expected = "tenant"
                    if num_named is not None:
                        named = tuple(item.cache_key for item in items[:num_named])
                        expected = (
                            "sglang-mm-v1:" + structured_digest(("tenant", named)).hex()
                        )
                    self.assertEqual(req.cache_salt, expected)

    def test_processors_share_appended_media_unless_they_opt_out(self):
        """A processor that says nothing shares; cross-attention must not.

        Mllama text attends to one encoder prefix of every image, so the KV of
        an earlier turn changes when an image is appended.
        """
        ids, items = _prompt([1] * 16, (_media(1.0), [16]), [2] * 16)
        mllama = MllamaImageProcessor.__new__(MllamaImageProcessor)
        mllama.mm_tokens = SimpleNamespace(image_token_id=7)
        mllama.load_mm_data = AsyncMock()
        mllama.process_and_combine_mm_data_async = AsyncMock(
            return_value=(items, torch.tensor(ids), None)
        )
        for output, salt in (
            (MultimodalProcessorOutput(mm_items=items, input_ids=ids), "tenant"),
            (
                asyncio.run(mllama.process_mm_data_async([], "")),
                "sglang-mm-v1:"
                + structured_digest(("tenant", (items[0].cache_key,))).hex(),
            ),
        ):
            with self.subTest(causal=output.has_causal_image_positions):
                req = _mm_req(
                    ids, output.mm_items, causal=output.has_causal_image_positions
                )
                self.assertEqual(req.cache_salt, salt)

    def test_sharing_requires_causal_positions_and_a_token_only_prompt(self):
        a, b = _media(1.0), _media(2.0)
        for causal, kwargs, share in (
            (True, {}, True),
            (False, {}, False),
            (True, {"session_id": "s"}, False),
            (True, {"input_embeds": []}, False),
            (True, {"positional_embed_overrides": object()}, False),
        ):
            with self.subTest(causal=causal, flags=list(kwargs)):
                reqs = [
                    _mm_req(
                        *_prompt([2] * 15, (img, [16]), [3] * 16),
                        causal=causal,
                        **kwargs,
                    )
                    for img in (a, b, a)
                ]
                self.assertEqual(reqs[0].cache_salt == reqs[1].cache_salt, share)
                self.assertEqual(reqs[0].cache_salt, reqs[2].cache_salt)
                # Use the actual PD/HiCache storage key chain, not just the salt.
                chains = [
                    get_storage_hash_str(
                        RadixKey.from_req(r, r.origin_input_ids), page_size=16
                    )
                    for r in reqs
                ]
                self.assertEqual(chains[0], chains[2])
                self.assertNotEqual(chains[0], chains[1])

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

    def test_modality_format_geometry_and_processor_are_scoped(self):
        keys = []
        for modality, fmt, grid, namespace in itertools.product(
            Modality.all(),
            (MultimodalInputFormat.NORMAL, MultimodalInputFormat.PRECOMPUTED_EMBEDDING),
            ([1, 2, 4], [1, 4, 2]),
            ("11", "22"),
        ):
            item = MultimodalDataItem(
                modality=modality,
                feature=torch.ones(8),
                format=fmt,
                model_specific_data={"image_grid_thw": torch.tensor([grid])},
            )
            item.bind_processor_fingerprint("sha256:" + namespace * 32)
            keys.append(item.cache_key)
        self.assertEqual(len(keys), len(set(keys)))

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
