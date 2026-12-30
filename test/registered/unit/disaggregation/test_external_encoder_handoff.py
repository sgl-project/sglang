"""External encoder handoff wire contract, selective-encoding boundary math,
and precomputed embedding layout invariants."""

import json
import unittest
from array import array
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.arg_groups.validation_hook import _validate_external_encoder_handoff
from sglang.srt.disaggregation.encoder.handoff import (
    MM_EMBEDDING_MISSING_CACHE_MISS,
    AbortHTTPException,
    EncoderHandoffItem,
    find_missing_mm_item_indices,
    format_mm_missing_cache_miss_message,
    parse_encoder_handoff,
    parse_mm_missing_cache_miss_details,
    required_mm_item_indices,
    resolve_mm_replay_window,
    select_handoff_items_to_fetch,
    validate_handoff_items_against_mm_inputs,
)
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    RequestBatchWire,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_schedule import _get_precomputed_embedding
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _metadata_image_item(
    start: int,
    end: int,
    *,
    embeddings: torch.Tensor | None = None,
) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=None,
        precomputed_embeddings=embeddings,
        offsets=[(start, end)],
        model_specific_data={"metadata_only": True},
    )


class TestExternalEncoderHandoffContract(CustomTestCase):
    def test_legacy_and_selective_handoff_parsing_and_trust_boundaries(self):
        legacy = parse_encoder_handoff(
            {
                "encoder_url": "http://e1:30000/",
                "parts": [
                    {"modality": "video", "items": 1},
                    {"modality": "IMAGE", "items": 2},
                ],
            },
            allowed_encoder_urls=frozenset({"http://e1:30000"}),
        )
        self.assertFalse(legacy.is_selective)
        self.assertEqual(legacy.encoder_url, "http://e1:30000")
        self.assertEqual(
            list(legacy.num_items_assigned.items()),
            [(Modality.VIDEO, [1]), (Modality.IMAGE, [2])],
        )

        # Empty items list means all images predicted KV-cached.
        all_cached = parse_encoder_handoff({"items": []})
        self.assertTrue(all_cached.is_selective)
        self.assertEqual(all_cached.items, ())

        # Multi-encoder fan-out sorts deterministically by item_index and strips trailing '/'.
        multi = parse_encoder_handoff(
            json.dumps(
                {
                    "items": [
                        {
                            "item_index": 3,
                            "encoder_url": "http://e2:30000/",
                            "req_id": "enc_b",
                            "part_idx": 0,
                            "modality": "IMAGE",
                        },
                        {
                            "item_index": 1,
                            "encoder_url": "http://e1:30000",
                            "req_id": "enc_a",
                            "part_idx": 0,
                            "modality": "image",
                        },
                    ]
                }
            ),
            allowed_encoder_urls=frozenset({"http://e1:30000", "http://e2:30000"}),
            limits={"image": 2},
        )
        self.assertTrue(multi.is_selective)
        self.assertEqual(
            multi.items,
            (
                EncoderHandoffItem(
                    item_index=1,
                    encoder_url="http://e1:30000",
                    req_id="enc_a",
                    part_idx=0,
                    modality="image",
                ),
                EncoderHandoffItem(
                    item_index=3,
                    encoder_url="http://e2:30000",
                    req_id="enc_b",
                    part_idx=0,
                    modality="image",
                ),
            ),
        )

        # Validation / trust boundaries must reject bad inputs.
        bad_cases = (
            (
                {
                    "encoder_url": "http://e1:30000",
                    "parts": [{"modality": "image", "items": 1}],
                    "items": [],
                },
                frozenset(),
                None,
                "cannot specify both",
            ),
            (
                {
                    "items": [
                        {
                            "item_index": 0,
                            "encoder_url": "http://evil:30000",
                            "req_id": "r0",
                            "part_idx": 0,
                            "modality": "image",
                        }
                    ]
                },
                frozenset({"http://e1:30000"}),
                None,
                "outside --encoder-urls",
            ),
            (
                {
                    "items": [
                        {
                            "item_index": 1,
                            "encoder_url": "http://e1:30000",
                            "req_id": "r0",
                            "part_idx": 0,
                            "modality": "image",
                        },
                        {
                            "item_index": 1,
                            "encoder_url": "http://e2:30000",
                            "req_id": "r1",
                            "part_idx": 0,
                            "modality": "image",
                        },
                    ]
                },
                frozenset(),
                None,
                "duplicate item_index",
            ),
            (
                {
                    "items": [
                        {
                            "item_index": 0,
                            "encoder_url": "http://e1:30000",
                            "req_id": "r0",
                            "part_idx": 0,
                            "modality": "image",
                        },
                        {
                            "item_index": 1,
                            "encoder_url": "http://e1:30000",
                            "req_id": "r1",
                            "part_idx": 0,
                            "modality": "image",
                        },
                    ]
                },
                frozenset(),
                {"image": 1},
                "limit-mm-data-per-request",
            ),
            (
                {
                    "items": [
                        {
                            "item_index": 0,
                            "encoder_url": "http://e1:30000",
                            "req_id": "",
                            "part_idx": 0,
                            "modality": "image",
                        }
                    ]
                },
                frozenset(),
                None,
                "req_id must be non-empty",
            ),
        )
        for payload, allowed, limits, pattern in bad_cases:
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                parse_encoder_handoff(
                    payload, allowed_encoder_urls=allowed, limits=limits
                )

        with self.assertRaises(msgspec.ValidationError):
            parse_encoder_handoff({"items": [], "unknown": 1})

    def test_validate_handoff_items_against_mm_inputs(self):
        mm_items = [_metadata_image_item(0, 3), _metadata_image_item(10, 15)]
        item_ok = EncoderHandoffItem(
            item_index=1,
            encoder_url="http://e1:30000",
            req_id="enc_1",
            part_idx=0,
            modality="image",
        )
        validate_handoff_items_against_mm_inputs([], None)
        validate_handoff_items_against_mm_inputs([item_ok], mm_items)

        with self.assertRaisesRegex(ValueError, "requires multimodal metadata"):
            validate_handoff_items_against_mm_inputs([item_ok], None)

        with self.assertRaisesRegex(ValueError, "out of range"):
            validate_handoff_items_against_mm_inputs(
                [
                    EncoderHandoffItem(
                        item_index=2,
                        encoder_url="http://e1:30000",
                        req_id="enc_2",
                    )
                ],
                mm_items,
            )

        with self.assertRaisesRegex(ValueError, "does not match metadata modality"):
            validate_handoff_items_against_mm_inputs(
                [
                    EncoderHandoffItem(
                        item_index=0,
                        encoder_url="http://e1:30000",
                        req_id="enc_0",
                        modality="video",
                    )
                ],
                mm_items,
            )

    def test_validation_hook_lifts_mooncake_dp_and_python_frontend_restrictions(self):
        for cfg in (
            SimpleNamespace(
                language_only=True,
                pp_size=1,
                dp_size=8,
                encoder_transfer_backend="mooncake",
                enable_adaptive_dispatch_to_encoder=False,
            ),
            SimpleNamespace(
                language_only=True,
                pp_size=1,
                dp_size=1,
                encoder_transfer_backend="zmq_to_scheduler",
                enable_adaptive_dispatch_to_encoder=False,
            ),
            SimpleNamespace(
                language_only=True,
                pp_size=1,
                dp_size=4,
                encoder_transfer_backend="auto",
                enable_adaptive_dispatch_to_encoder=False,
            ),
        ):
            _validate_external_encoder_handoff(cfg)

        for cfg, pattern in (
            (
                SimpleNamespace(
                    language_only=False,
                    pp_size=1,
                    encoder_transfer_backend="mooncake",
                    enable_adaptive_dispatch_to_encoder=False,
                ),
                "requires --language-only",
            ),
            (
                SimpleNamespace(
                    language_only=True,
                    pp_size=2,
                    encoder_transfer_backend="mooncake",
                    enable_adaptive_dispatch_to_encoder=False,
                ),
                "PP=1",
            ),
            (
                SimpleNamespace(
                    language_only=True,
                    pp_size=1,
                    encoder_transfer_backend="zmq_to_tokenizer",
                    enable_adaptive_dispatch_to_encoder=False,
                ),
                "zmq_to_scheduler or mooncake",
            ),
            (
                SimpleNamespace(
                    language_only=True,
                    pp_size=1,
                    encoder_transfer_backend="mooncake",
                    enable_adaptive_dispatch_to_encoder=True,
                ),
                "incompatible",
            ),
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                _validate_external_encoder_handoff(cfg)

    def test_generate_req_input_and_wire_roundtrip_preserve_handoff_items(self):
        req = GenerateReqInput(
            input_ids=[1, 2, 3, 4],
            encoder_handoff={"items": []},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req.encoder_handoff, {"items": []})

        for bad_kwargs in (
            {"text": "hi", "encoder_handoff": {"items": []}},
            {"input_ids": [[1, 2], [3, 4]], "encoder_handoff": {"items": []}},
            {
                "input_ids": [1, 2],
                "image_data": "http://img",
                "encoder_handoff": {"items": []},
            },
            {
                "input_ids": [1, 2],
                "sampling_params": {"n": 2},
                "encoder_handoff": {"items": []},
            },
        ):
            with self.assertRaisesRegex(ValueError, "encoder_handoff"):
                GenerateReqInput(**bad_kwargs).normalize_batch_and_arguments()

        items = [
            EncoderHandoffItem(
                item_index=1,
                encoder_url="http://e1:30000",
                req_id="enc_1",
                part_idx=0,
                modality="image",
            ),
            EncoderHandoffItem(
                item_index=2,
                encoder_url="http://e2:30000",
                req_id="enc_2",
                part_idx=0,
                modality="image",
            ),
        ]
        tokenized = TokenizedGenerateReqInput(
            rid="req-1",
            input_text=None,
            input_ids=array("q", [1, 2, 3, 4]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=4),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            encoder_handoff_items=items,
        )
        raw = RequestBatchWire.dumps([tokenized])
        decoded = RequestBatchWire.loads(raw)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].encoder_handoff_items, items)


class TestSelectiveEncodingAndReplayWindow(CustomTestCase):
    def test_replay_window_boundary_and_fast_fail_409_payload(self):
        self.assertEqual(resolve_mm_replay_window("deepseek_v41"), 128)
        self.assertEqual(resolve_mm_replay_window("deepseek_v4"), 128)
        self.assertEqual(resolve_mm_replay_window("qwen3_vl"), 0)
        self.assertEqual(
            resolve_mm_replay_window(
                "qwen3_vl", enable_encoder_swa_bounded_replay=True
            ),
            128,
        )

        # prefix_len = 250, replay_window = 128 -> window_start = 122.
        # Item 0 ends at 121 (strictly before window_start -> cached).
        # Item 1 ends at 122 (exact inclusive boundary -> required!).
        # Item 2 is uncached after prefix_len (260..279 -> required!).
        mm_items = [
            _metadata_image_item(100, 121),
            _metadata_image_item(110, 122),
            _metadata_image_item(260, 279),
        ]
        self.assertEqual(
            required_mm_item_indices(
                mm_items, prefix_len=250, replay_window=128, seq_len=300
            ),
            [1, 2],
        )
        self.assertEqual(
            required_mm_item_indices(
                mm_items, prefix_len=250, replay_window=0, seq_len=300
            ),
            [2],
        )

        # Caller only encoded item 2 (missed item 1 inside the 128-token replay tail).
        handoff_items = [
            EncoderHandoffItem(
                item_index=2,
                encoder_url="http://e2:30000",
                req_id="enc_2",
                part_idx=0,
                modality="image",
            )
        ]
        missing = find_missing_mm_item_indices(
            mm_items,
            prefix_len=250,
            replay_window=128,
            seq_len=300,
            handoff_items=handoff_items,
        )
        self.assertEqual(missing, [1])

        # Empty handoff on stale cache miss flags all required metadata-only items.
        self.assertEqual(
            find_missing_mm_item_indices(
                mm_items,
                prefix_len=0,
                replay_window=128,
                seq_len=300,
                handoff_items=[],
            ),
            [0, 1, 2],
        )

        # select_handoff_items_to_fetch drops items already covered outside replay tail.
        over_supplied = [
            EncoderHandoffItem(
                item_index=0,
                encoder_url="http://e1:30000",
                req_id="enc_0",
                part_idx=0,
                modality="image",
            ),
            handoff_items[0],
        ]
        to_fetch = select_handoff_items_to_fetch(
            mm_items,
            over_supplied,
            prefix_len=250,
            replay_window=128,
            seq_len=300,
        )
        self.assertEqual([it.item_index for it in to_fetch], [2])

        # Structured HTTP 409 message round-trip.
        msg = format_mm_missing_cache_miss_message(
            missing, prefix_len=250, replay_window=128, seq_len=300
        )
        exc = AbortHTTPException(
            status_code=409,
            detail=msg,
            err_type=MM_EMBEDDING_MISSING_CACHE_MISS,
        )
        self.assertEqual(exc.status_code, 409)
        self.assertEqual(exc.err_type, MM_EMBEDDING_MISSING_CACHE_MISS)
        self.assertEqual(
            parse_mm_missing_cache_miss_details(msg),
            {
                "error_code": MM_EMBEDDING_MISSING_CACHE_MISS,
                "missing_item_indices": [1],
                "prefix_len": 250,
                "replay_window": 128,
                "seq_len": 300,
            },
        )
        self.assertEqual(exc.error_details["missing_item_indices"], [1])

    def test_precomputed_layout_and_schedule_allow_cached_metadata_only_items(self):
        emb = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        cached_item = _metadata_image_item(0, 3, embeddings=None)
        uncached_item = _metadata_image_item(10, 12, embeddings=emb)

        output = MultimodalProcessorOutput(
            input_ids=list(range(16)),
            mm_items=[cached_item, uncached_item],
        )
        BaseMultimodalProcessor._validate_precomputed_embedding_layout(
            output, {Modality.IMAGE: emb}
        )

        # Non-metadata-only items with precomputed_embeddings=None must still fail.
        bad_output = MultimodalProcessorOutput(
            input_ids=list(range(16)),
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(0, 3)],
                    precomputed_embeddings=None,
                ),
                uncached_item,
            ],
        )
        with self.assertRaisesRegex(RuntimeError, "must contain tensor embeddings"):
            BaseMultimodalProcessor._validate_precomputed_embedding_layout(
                bad_output, {Modality.IMAGE: emb}
            )

        # _get_precomputed_embedding skips KV-cached metadata-only item [0, 3] when
        # extend starts at prefix_len=8, returning only uncached_item's rows.
        combined = _get_precomputed_embedding(
            items=[cached_item, uncached_item],
            items_size=[0, 2],
            prefix_length=[8],
            extend_length=[8],
            items_offset_list=[[(0, 3), (10, 12)]],
        )
        self.assertIsNotNone(combined)
        self.assertTrue(torch.equal(combined, emb))


if __name__ == "__main__":
    unittest.main()
