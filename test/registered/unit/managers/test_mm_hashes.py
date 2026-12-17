"""Legacy routing hashes must not replace content-verified cache identities."""

import asyncio
import pickle
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import blake3
import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.mm_utils import hash_feature_digest
from sglang.srt.managers.req_types import (
    MM_PAD_SHIFT_VALUE,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.cache import digest
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import hash_executor
from sglang.srt.multimodal.processors.hash_executor import (
    MultimodalHashExecutor,
    finish_host_identities,
)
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
        # A CI container often has no CPU to spare, which turns the pass off.
        with patch.object(hash_executor, "_background_hash_threads", lambda: 4):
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

    def _start(self, *items):
        mm_inputs = MultimodalProcessorOutput(mm_items=list(items))
        self.executor.start_host_identities(mm_inputs)
        return mm_inputs

    async def test_background_pass_identifies_host_items_only(self):
        """It hashes what dispatch held at the start; receivers keep their own cases."""
        threads = []

        def recording_blake3(data, max_threads=1):
            threads.append(max_threads)
            return blake3.blake3(data, max_threads=max_threads)

        recording_blake3.AUTO = blake3.blake3.AUTO
        with (
            patch.object(digest, "blake3", SimpleNamespace(blake3=recording_blake3)),
            patch.object(digest, "_PARALLEL_HASH_MIN_BYTES", 0),
        ):
            expected = MultimodalDataItem(
                modality=Modality.IMAGE, feature=torch.ones(4)
            )
            expected.set_pad_value()
            foreground_threads, threads[:] = set(threads), []
            host = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
            device = MultimodalDataItem(
                modality=Modality.IMAGE, feature=torch.empty(4, device="meta")
            )
            mm_inputs = self._start(host, device)
            # Dispatch swaps the feature for its SHM pointer while the worker runs.
            host.feature = None
            mm_inputs.__dict__[hash_executor._PENDING_IDENTITIES].future.result()
            finish_host_identities(mm_inputs)
        # The background pass must not take every core from the dispatch thread.
        auto = blake3.blake3.AUTO
        self.assertEqual((auto in foreground_threads, auto in threads), (True, False))
        self.assertEqual(
            (host.identity, host.pad_values, host.hash),
            (expected.identity, expected.pad_values, expected.hash),
        )
        self.assertEqual((device.identity, device.pad_value), (None, None))

        # The receiver's GPU hash buffer hashes a float32 copy instead.
        buffered = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
        with envs.SGLANG_MM_BUFFER_SIZE_MB.override(16):
            finish_host_identities(self._start(buffered))
        self.assertIsNone(buffered.identity)

    def test_hashing_waits_for_a_cpu_the_dispatch_thread_does_not_use(self):
        """Hashing on the feature copies' own CPUs costs dispatch more than it saves."""
        for cpus, torch_threads, expected in (
            (16, 16, 0),
            (48, 48, 0),
            (49, 48, 1),
            (64, 48, 4),
            (384, 48, 4),
        ):
            with (
                self.subTest(cpus=cpus, torch_threads=torch_threads),
                patch.object(hash_executor, "available_cpu_count", lambda: cpus),
                patch.object(torch, "get_num_threads", lambda: torch_threads),
            ):
                self.assertEqual(hash_executor._background_hash_threads(), expected)
        with patch.object(hash_executor, "_background_hash_threads", lambda: 0):
            idle = MultimodalHashExecutor(max_workers=1)
        item = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
        mm_inputs = MultimodalProcessorOutput(mm_items=[item])
        idle.start_host_identities(mm_inputs)
        idle.shutdown()
        self.assertNotIn(hash_executor._PENDING_IDENTITIES, mm_inputs.__dict__)
        self.assertIsNone(item.identity)

    async def test_dispatch_never_waits_for_a_hash(self):
        """A hash still running, or never admitted, is left to the receivers."""
        release = threading.Event()
        identify = hash_executor._identify

        def blocked(snapshots, slots, abandoned, threads):
            release.wait()
            return identify(snapshots, slots, abandoned, threads)

        late = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
        unadmitted = MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(4))
        with patch.object(hash_executor, "_identify", blocked):
            late_inputs = self._start(late)
            pending = late_inputs.__dict__[hash_executor._PENDING_IDENTITIES]
            # max_workers=1, so the late request still holds the only slot.
            unadmitted_inputs = self._start(unadmitted)
            finish_host_identities(late_inputs)
            release.set()
        self.assertNotIn(hash_executor._PENDING_IDENTITIES, unadmitted_inputs.__dict__)
        self.assertEqual((late.identity, unadmitted.identity), (None, None))
        # The abandoned job stops instead of hashing what nobody will read.
        self.assertIsNone(pending.future.result())
        self.assertIsNotNone(
            self._start(unadmitted).__dict__.get(hash_executor._PENDING_IDENTITIES)
        )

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


if __name__ == "__main__":
    unittest.main()
