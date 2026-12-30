"""Legacy routing hashes must not replace content-verified cache identities."""

import asyncio
import hashlib
import pickle
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.mm_utils import (
    apply_canonical_caller_mm_hashes,
    canonical_mm_pad_value,
    canonical_mm_pad_values,
    compute_canonical_mm_identity,
    hash_feature_digest,
    validate_caller_mm_hash,
)
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalProcessorOutput,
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


if __name__ == "__main__":
    unittest.main()
