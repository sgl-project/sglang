"""Legacy routing hashes must not replace content-verified cache identities."""

import asyncio
import hashlib
import pickle
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch
from pydantic import ValidationError

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    MultimodalMetadataItem,
)
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.mm_utils import (
    apply_canonical_caller_mm_hashes,
    build_metadata_only_mm_inputs,
    canonical_mm_pad_value,
    canonical_mm_pad_values,
    compute_canonical_mm_identity,
    hash_feature_digest,
    validate_caller_mm_hash,
)
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
    media_kv_namespace_identities,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.processors.kimi_common import KimiGridMMDataMixin
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMmHashesContract(CustomTestCase):
    def test_preset_hash_does_not_override_feature_contents(self):
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE, hash=0xDEADBEEF, feature=feature
            )
            for feature in (torch.zeros(4), torch.ones(4))
        ]
        for item in items:
            item.set_pad_value()
            self.assertEqual(item.hash, 0xDEADBEEF)
            self.assertEqual(len(item.padding_values()), 4)
            self.assertEqual(item.pad_value, item.padding_values()[0])
        self.assertNotEqual(items[0].identity, items[1].identity)
        self.assertNotEqual(items[0].padding_values(), items[1].padding_values())

    def test_wide_padding_is_shared_by_all_modalities(self):
        identities = set()
        for modality in Modality.all():
            with self.subTest(modality=modality):
                a = MultimodalDataItem(modality=modality, hash=7)
                b = MultimodalDataItem(modality=modality, hash=7 + (1 << 30))
                a.set_pad_value()
                b.set_pad_value()
                self.assertNotEqual(a.pad_value, b.pad_value)
                repeated = MultimodalDataItem(modality=modality, hash=7)
                repeated.set_pad_value()
                self.assertEqual(a.padding_values(), repeated.padding_values())
                self.assertNotIn(a.identity, identities)
                identities.add(a.identity)
                self.assertEqual(
                    a.padding_sequence(6), list(a.pad_values) + list(a.pad_values[:2])
                )
                for value in a.padding_values():
                    self.assertGreaterEqual(value, MM_PAD_SHIFT_VALUE)
                    self.assertLess(value, 1 << 63)

    def test_set_hash_and_constructor_normalize_identically(self):
        for value in (-1, 1 << 64, (1 << 128) + 7):
            with self.subTest(value=value):
                a = MultimodalDataItem(modality=Modality.IMAGE, hash=value)
                b = MultimodalDataItem(modality=Modality.IMAGE)
                a.set_pad_value()
                b.set_hash(value)
                self.assertEqual(a.hash, b.hash)
                self.assertEqual(a.padding_values(), b.padding_values())


class TestMultimodalHashExecutor(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    def setUp(self):
        self.executor = MultimodalHashExecutor(max_workers=1)
        self.addCleanup(self.executor.shutdown)

    async def test_cpu_hashes_match_scheduler_and_survive_pickle(self):
        """Offloading must preserve the prefix-cache identity for every CPU layout."""
        features = [
            torch.arange(24).reshape(4, 6).t(),
            torch.arange(8, dtype=torch.bfloat16),
            np.arange(24).reshape(4, 6)[:, ::2],
            [torch.arange(3), [torch.arange(7), torch.arange(2)]],
        ]
        for feature in features:
            for field in ("feature", "precomputed_embeddings"):
                with self.subTest(type=type(feature), field=field):
                    expected = MultimodalDataItem(
                        modality=Modality.IMAGE, **{field: feature}
                    )
                    expected.set_pad_value()
                    item = MultimodalDataItem(
                        modality=Modality.IMAGE, **{field: feature}
                    )
                    await self.executor.set_pad_values([item])
                    received = pickle.loads(pickle.dumps(item))
                    with patch(
                        "sglang.srt.managers.mm_utils.hash_feature_digest",
                        side_effect=AssertionError("scheduler rehashed a feature"),
                    ):
                        received.set_pad_value()
                    self.assertEqual(
                        (received.hash, received.padding_values()),
                        (expected.hash, expected.padding_values()),
                    )

    async def test_overrides_and_device_features_stay_on_caller_thread(self):
        caller_thread = threading.get_ident()
        overridden = MultimodalDataItem(modality=Modality.IMAGE, hash=1234)
        padded = MultimodalDataItem(modality=Modality.IMAGE)
        padded.set_identity(b"p" * 32)
        expected_padding = padded.padding_values()
        device_item = MultimodalDataItem(
            modality=Modality.IMAGE, feature=torch.empty(1, device="meta")
        )

        def device_hash(payload):
            if payload[5] is device_item.feature:
                self.assertEqual(threading.get_ident(), caller_thread)
                return b"d" * 32
            return hash_feature_digest(payload)

        with patch("sglang.srt.managers.mm_utils.hash_feature_digest", device_hash):
            await self.executor.set_pad_values([overridden, padded, device_item])
        self.assertEqual(overridden.hash, 1234)
        self.assertEqual(padded.padding_values(), expected_padding)
        self.assertEqual(device_item.identity, b"d" * 32)

    async def test_cancelled_native_reader_keeps_capacity_until_finished(self):
        """Repeated cancellation cannot admit another reader or free its input."""
        started = asyncio.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        loop = asyncio.get_running_loop()
        first = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
        second = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.zeros(4))
        reads = []

        def blocking_hash(payload):
            reads.append(payload[5])
            if payload[5] is first.feature:
                loop.call_soon_threadsafe(started.set)
                if not release.wait(5):
                    raise TimeoutError("test did not release hash worker")
            return hash_feature_digest(payload)

        with patch("sglang.srt.managers.mm_utils.hash_feature_digest", blocking_hash):
            task = asyncio.create_task(self.executor.set_pad_values([first]))
            await asyncio.wait_for(started.wait(), 3)
            # Reaching here while the hash blocks also proves loop responsiveness.
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            queued = asyncio.create_task(self.executor.set_pad_values([second]))
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.assertEqual(len(reads), 1)
            queued.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNone(second.hash)
            await self.executor.set_pad_values([second])
        self.assertEqual(len(reads), 2)
        self.assertIsNotNone(second.hash)

    async def test_error_releases_capacity_and_shutdown_rejects_new_work(self):
        item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
        with patch(
            "sglang.srt.managers.mm_utils.hash_feature_digest",
            side_effect=ValueError("invalid feature"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid feature"):
                await self.executor.set_pad_values([item])
        await asyncio.wait_for(self.executor.set_pad_values([item]), 3)
        self.executor.shutdown()
        self.executor.shutdown()
        item.clear_identity()
        with self.assertRaisesRegex(RuntimeError, "shutdown"):
            await self.executor.set_pad_values([item])


class TestCanonicalCallerMmHashes(CustomTestCase):
    """Canonical caller MM hashes derive deterministic, processor-independent
    identities only when --trust-caller-mm-hashes is enabled and reject malformed
    or misaligned hashes."""

    VALID_HASH = "a1b2c3d4" * 8

    def tearDown(self):
        reset_context()
        super().tearDown()

    def test_canonical_identity_and_pad_values_match_wire_formula(self):
        expected = hashlib.sha256(
            b"sglang-mm-v1|image|" + self.VALID_HASH.encode("utf-8")
        ).digest()
        self.assertEqual(
            compute_canonical_mm_identity("image", self.VALID_HASH), expected
        )
        self.assertEqual(
            compute_canonical_mm_identity(Modality.IMAGE, self.VALID_HASH.upper()),
            expected,
        )
        self.assertNotEqual(
            compute_canonical_mm_identity("image", self.VALID_HASH),
            compute_canonical_mm_identity("video", self.VALID_HASH),
        )

        pad_values = canonical_mm_pad_values("image", self.VALID_HASH)
        self.assertEqual(len(pad_values), 4)
        self.assertEqual(
            canonical_mm_pad_value("image", self.VALID_HASH), pad_values[0]
        )
        for value in pad_values:
            self.assertGreaterEqual(value, MM_PAD_SHIFT_VALUE)
            self.assertLess(value, 1 << 63)

    def test_invalid_hashes_and_mismatches_are_rejected(self):
        for bad in (
            "",
            "abc",
            "g" * 64,
            "sha256:" + self.VALID_HASH,
            self.VALID_HASH[:63] + " ",
            "a" * 65,
            12345,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_caller_mm_hash(bad)

        item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.zeros(4))
        output = MultimodalProcessorOutput(mm_items=[item])
        with self.assertRaisesRegex(ValueError, "2 entries for 1 multimodal items"):
            apply_canonical_caller_mm_hashes(
                output, mm_hashes=[self.VALID_HASH, self.VALID_HASH]
            )

        item_with_hash = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(4),
            content_hash="0" * 64,
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            apply_canonical_caller_mm_hashes(
                MultimodalProcessorOutput(mm_items=[item_with_hash]),
                mm_hashes=[self.VALID_HASH],
            )

    def test_trusted_canonical_identity_ignores_pixels_and_processor_fingerprint(self):
        item_a = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(4),
            offsets=[(1, 4)],
        )
        item_a.bind_processor_fingerprint("sha256:" + "1" * 64)
        item_a.set_pad_value()

        item_b = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.ones(4),
            offsets=[(1, 4)],
            content_hash=self.VALID_HASH,
        )
        item_b.bind_processor_fingerprint("sha256:" + "2" * 64)
        item_b.set_pad_value()

        # Untrusted mode preserves pixel-derived identities.
        out_untrusted = MultimodalProcessorOutput(
            mm_items=[item_a],
            input_ids=[10, 99, 99, 99, 99, 20],
            padded_input_ids=[10, 1, 1, 1, 1, 20],
        )
        original_id = item_a.identity
        self.assertFalse(
            apply_canonical_caller_mm_hashes(
                out_untrusted,
                mm_hashes=[self.VALID_HASH],
                trust_caller_mm_hashes=False,
            )
        )
        self.assertEqual(item_a.identity, original_id)

        # Trusted mode derives identical identities and padded_input_ids across
        # request mm_hashes and item.content_hash, independent of pixels or fingerprint.
        out_a = MultimodalProcessorOutput(
            mm_items=[item_a],
            input_ids=[10, 99, 99, 99, 99, 20],
            padded_input_ids=[10, 1, 1, 1, 1, 20],
        )
        out_b = MultimodalProcessorOutput(
            mm_items=[item_b],
            input_ids=[10, 99, 99, 99, 99, 20],
            padded_input_ids=[10, 2, 2, 2, 2, 20],
        )
        self.assertTrue(
            apply_canonical_caller_mm_hashes(
                out_a, mm_hashes=[self.VALID_HASH], trust_caller_mm_hashes=True
            )
        )
        self.assertTrue(
            apply_canonical_caller_mm_hashes(out_b, trust_caller_mm_hashes=True)
        )

        expected_id = compute_canonical_mm_identity("image", self.VALID_HASH)
        expected_pads = canonical_mm_pad_values("image", self.VALID_HASH)
        self.assertEqual(item_a.identity, expected_id)
        self.assertEqual(item_b.identity, expected_id)
        self.assertEqual(item_a.padding_values(), expected_pads)
        self.assertEqual(item_b.padding_values(), expected_pads)
        self.assertEqual(out_a.padded_input_ids, [10, *expected_pads, 20])
        self.assertEqual(out_b.padded_input_ids, [10, *expected_pads, 20])

        # Subsequent processor fingerprint binding must not mutate canonical identity.
        self.assertFalse(item_a.bind_processor_fingerprint("sha256:" + "3" * 64))
        self.assertEqual(item_a.identity, expected_id)
        self.assertIsNone(item_a.processor_fingerprint)

    def test_kimi_guard_honors_trust_caller_mm_hashes_flag(self):
        req = GenerateReqInput(text="hi", mm_hashes=[self.VALID_HASH])
        publish(
            ServerArgs(model_path="dummy", device="cpu", trust_caller_mm_hashes=False),
            role="tokenizer",
        )
        with self.assertRaisesRegex(ValueError, "Caller-supplied mm_hashes"):
            KimiGridMMDataMixin.reject_caller_image_identity([], req)

        reset_context()
        publish(
            ServerArgs(model_path="dummy", device="cpu", trust_caller_mm_hashes=True),
            role="tokenizer",
        )
        KimiGridMMDataMixin.reject_caller_image_identity([], req)


class TestMetadataOnlyMmIngress(CustomTestCase):
    """Metadata-only mm_metadata ingress builds canonical MultimodalInputs
    without pixel payloads, enforces offset and trust boundaries, and supports
    token-in /v1/chat/completions requests without messages."""

    HASH_A = "a1b2c3d4" * 8
    HASH_B = "0f1e2d3c" * 8

    def test_build_metadata_only_mm_inputs_matches_canonical_pixel_path(self):
        input_ids = [10, 99, 99, 99, 99, 20, 99, 99, 99, 99, 99, 30]
        # Intentionally pass descriptors out of offset order to verify sorting.
        descriptors = [
            {
                "modality": "image",
                "offset_start": 6,
                "offset_end": 10,
                "content_hash": self.HASH_B,
                "grid_h": 2,
                "grid_w": 2,
                "vit_h": 4,
                "vit_w": 4,
            },
            {
                "modality": "image",
                "offset_start": 1,
                "offset_end": 4,
                "content_hash": self.HASH_A,
                "grid_h": 1,
                "grid_w": 2,
                "vit_h": 2,
                "vit_w": 4,
            },
        ]

        out = build_metadata_only_mm_inputs(
            input_ids=input_ids,
            mm_metadata=descriptors,
            trust_caller_mm_hashes=True,
            im_token_id=99,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.input_ids, input_ids)
        self.assertEqual(out.im_token_id, 99)
        self.assertEqual(len(out.mm_items), 2)

        first, second = out.mm_items
        self.assertIsNone(first.feature)
        self.assertIsNone(first.precomputed_embeddings)
        self.assertEqual(first.offsets, [(1, 4)])
        self.assertEqual(
            first.model_specific_data,
            {
                "metadata_only": True,
                "n_llm_h": 1,
                "n_llm_w": 2,
                "n_vit_h": 2,
                "n_vit_w": 4,
            },
        )
        self.assertEqual(first.n_vit_h, 2)
        self.assertEqual(first.n_vit_w, 4)
        self.assertTrue(first.metadata_only)
        self.assertTrue(first.uses_canonical_caller_identity)
        self.assertIsNone(first.processor_fingerprint)
        self.assertEqual(
            first.identity, compute_canonical_mm_identity("image", self.HASH_A)
        )
        self.assertEqual(second.offsets, [(6, 10)])
        self.assertEqual(
            second.identity, compute_canonical_mm_identity("image", self.HASH_B)
        )

        pads_a = canonical_mm_pad_values("image", self.HASH_A)
        pads_b = canonical_mm_pad_values("image", self.HASH_B)
        expected_padded = [10, *pads_a, 20, *pads_b, pads_b[0], 30]
        self.assertEqual(out.padded_input_ids, expected_padded)

        # Round-trip through scheduler-side MultimodalInputs.from_processor_output.
        mm_inputs = MultimodalInputs.from_processor_output(
            out, requires_mm_token_modalities=True
        )
        self.assertEqual(mm_inputs.padded_input_ids, expected_padded)
        self.assertIsNone(
            media_kv_namespace_identities(
                input_ids=mm_inputs.padded_input_ids, mm_items=mm_inputs.mm_items
            )
        )

        # Parity check against a pixel-backed item with trusted caller hashes.
        pixel_out = MultimodalProcessorOutput(
            input_ids=list(input_ids),
            padded_input_ids=list(input_ids),
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.zeros(4),
                    offsets=[(1, 4)],
                ),
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.ones(4),
                    offsets=[(6, 10)],
                ),
            ],
        )
        apply_canonical_caller_mm_hashes(
            pixel_out,
            mm_hashes=[self.HASH_A, self.HASH_B],
            trust_caller_mm_hashes=True,
        )
        self.assertEqual(mm_inputs.padded_input_ids, pixel_out.padded_input_ids)

    def test_metadata_only_mm_inputs_enforces_trust_and_offset_boundaries(self):
        valid = [
            {
                "modality": "image",
                "offset_start": 1,
                "offset_end": 4,
                "content_hash": self.HASH_A,
            }
        ]
        # Empty list is a clean no-op even when trust flag is False.
        self.assertIsNone(
            build_metadata_only_mm_inputs(
                input_ids=[1, 2, 3],
                mm_metadata=[],
                trust_caller_mm_hashes=False,
            )
        )
        # Untrusted server must reject metadata-only mm_metadata.
        with self.assertRaisesRegex(ValueError, "--trust-caller-mm-hashes"):
            build_metadata_only_mm_inputs(
                input_ids=[1, 2, 3, 4, 5],
                mm_metadata=valid,
                trust_caller_mm_hashes=False,
            )

        bad_cases = [
            # Out of bounds
            [
                {
                    "modality": "image",
                    "offset_start": -1,
                    "offset_end": 2,
                    "content_hash": self.HASH_A,
                }
            ],
            [
                {
                    "modality": "image",
                    "offset_start": 1,
                    "offset_end": 5,
                    "content_hash": self.HASH_A,
                }
            ],
            # Reversed range
            [
                {
                    "modality": "image",
                    "offset_start": 3,
                    "offset_end": 2,
                    "content_hash": self.HASH_A,
                }
            ],
            # Bool offset
            [
                {
                    "modality": "image",
                    "offset_start": False,
                    "offset_end": True,
                    "content_hash": self.HASH_A,
                }
            ],
            # Overlapping spans (inclusive endpoints touch at 2)
            [
                {
                    "modality": "image",
                    "offset_start": 0,
                    "offset_end": 2,
                    "content_hash": self.HASH_A,
                },
                {
                    "modality": "image",
                    "offset_start": 2,
                    "offset_end": 4,
                    "content_hash": self.HASH_B,
                },
            ],
            # Invalid hash
            [
                {
                    "modality": "image",
                    "offset_start": 0,
                    "offset_end": 1,
                    "content_hash": "not-a-sha256",
                }
            ],
            # Non-positive grid_h
            [
                {
                    "modality": "image",
                    "offset_start": 0,
                    "offset_end": 1,
                    "content_hash": self.HASH_A,
                    "grid_h": 0,
                }
            ],
            # Invalid modality
            [
                {
                    "modality": "pointcloud",
                    "offset_start": 0,
                    "offset_end": 1,
                    "content_hash": self.HASH_A,
                }
            ],
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_metadata_only_mm_inputs(
                        input_ids=[10, 20, 30, 40, 50],
                        mm_metadata=bad,
                        trust_caller_mm_hashes=True,
                    )

    def test_generate_req_input_mm_metadata_normalization(self):
        meta = [
            {
                "modality": "image",
                "offset_start": 1,
                "offset_end": 2,
                "content_hash": self.HASH_A,
            }
        ]
        # Single request with parallel sampling n=2.
        req = GenerateReqInput(
            input_ids=[1, 9, 9, 2],
            mm_metadata=meta,
            sampling_params={"n": 2, "max_new_tokens": 4},
        )
        req.normalize_batch_and_arguments()
        self.assertEqual(req[0].mm_metadata, meta)
        self.assertEqual(req[1].mm_metadata, meta)

        # Batch request mixing metadata and text-only entries.
        batch = GenerateReqInput(
            input_ids=[[1, 9, 9, 2], [3, 4]],
            mm_metadata=[meta, None],
        )
        batch.normalize_batch_and_arguments()
        self.assertEqual(batch[0].mm_metadata, meta)
        self.assertIsNone(batch[1].mm_metadata)

        # Mismatched batch length rejected.
        bad_batch = GenerateReqInput(
            input_ids=[[1, 2], [3, 4]],
            mm_metadata=[meta],
        )
        with self.assertRaisesRegex(ValueError, "mm_metadata"):
            bad_batch.normalize_batch_and_arguments()

    def test_chat_completion_request_accepts_input_ids_without_messages(self):
        meta = {
            "modality": "image",
            "offset_start": 1,
            "offset_end": 4,
            "content_hash": self.HASH_A,
            "grid_h": 1,
            "grid_w": 2,
            "vit_h": 2,
            "vit_w": 4,
        }
        handoff = {
            "encoder_url": "http://enc:30000",
            "parts": [{"modality": "image", "items": 1}],
        }
        for raw in (
            {"model": "m", "input_ids": [1, 9, 9, 9, 9, 2]},
            {"model": "m", "messages": None, "input_ids": [1, 9, 9, 9, 9, 2]},
            {"model": "m", "messages": [], "input_ids": [1, 9, 9, 9, 9, 2]},
        ):
            req = ChatCompletionRequest.model_validate(
                {**raw, "mm_metadata": [meta], "encoder_handoff": handoff}
            )
            self.assertEqual(req.messages, [])
            self.assertEqual(req.input_ids, [1, 9, 9, 9, 9, 2])
            self.assertEqual(req.mm_metadata, [MultimodalMetadataItem(**meta)])
            self.assertEqual(req.encoder_handoff, handoff)

        with self.assertRaises(ValidationError):
            ChatCompletionRequest.model_validate(
                {
                    "model": "m",
                    "input_ids": [1, 2],
                    "mm_metadata": [{**meta, "offset_start": True}],
                }
            )


if __name__ == "__main__":
    unittest.main()
