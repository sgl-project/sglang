import asyncio
import base64
import dataclasses
import gc
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.multimodal.cache import (
    CacheMiss,
    MultimodalPreprocessCache,
    build_artifact_key,
    build_processor_fingerprint,
    estimate_cache_size_bytes,
)
from sglang.srt.multimodal.cache import preprocess_cache as cache_module
from sglang.srt.multimodal.cache import (
    resolve_multimodal_item_hash,
    snapshot_media,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMediaIdentity(unittest.TestCase):
    def test_same_bytes_have_same_identity_across_input_forms(self):
        # Keep the encoded data URL above common filesystem filename limits;
        # probing it as a local path must not raise ENAMETOOLONG.
        payload = b"strict-media-identity" * 32
        data_url = (
            "data:application/octet-stream;base64," + base64.b64encode(payload).decode()
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(payload)
            snapshots = [
                snapshot_media(payload),
                snapshot_media(data_url),
                snapshot_media(str(path)),
            ]
        self.assertEqual(len({item.content_digest for item in snapshots}), 1)
        self.assertTrue(all(item.data == payload for item in snapshots))

    def test_same_path_with_new_contents_misses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            path.write_bytes(b"first")
            first = snapshot_media(str(path))
            path.write_bytes(b"second")
            second = snapshot_media(str(path))
        self.assertNotEqual(first.content_digest, second.content_digest)

    def test_same_url_with_new_contents_misses(self):
        with patch(
            "sglang.srt.multimodal.media_io.get_image_bytes",
            side_effect=[b"first", b"second"],
        ):
            first = snapshot_media("https://example.com/image.png")
            second = snapshot_media("https://example.com/image.png")
        self.assertNotEqual(first.content_digest, second.content_digest)

    def test_pil_and_noncontiguous_tensor_are_snapshotted(self):
        image = Image.new("RGBA", (3, 2), (1, 2, 3, 4))
        first = snapshot_media(image)
        image.putpixel((0, 0), (9, 9, 9, 9))
        self.assertNotEqual(first.content_digest, snapshot_media(image).content_digest)

        tensor = torch.arange(24, dtype=torch.uint8).reshape(2, 3, 4).transpose(1, 2)
        tensor_snapshot = snapshot_media(tensor)
        self.assertTrue(tensor_snapshot.data.is_contiguous())
        self.assertTrue(torch.equal(tensor_snapshot.data, tensor))

        same_bytes_new_shape = tensor.contiguous().reshape(2, 2, 6)
        self.assertNotEqual(
            tensor_snapshot.content_digest,
            snapshot_media(same_bytes_new_shape).content_digest,
        )
        self.assertNotEqual(
            snapshot_media(torch.tensor([1], dtype=torch.int32)).content_digest,
            snapshot_media(torch.tensor([1], dtype=torch.int64)).content_digest,
        )

    def test_pil_palette_and_transparency_are_part_of_identity(self):
        first = Image.new("P", (2, 2), color=0)
        second = first.copy()
        first.putpalette([255, 0, 0] + [0, 0, 0] * 255)
        second.putpalette([0, 255, 0] + [0, 0, 0] * 255)
        self.assertNotEqual(
            snapshot_media(first).content_digest,
            snapshot_media(second).content_digest,
        )

        second.putpalette(first.getpalette())
        first.info["transparency"] = 0
        second.info["transparency"] = 1
        self.assertNotEqual(
            snapshot_media(first).content_digest,
            snapshot_media(second).content_digest,
        )

    def test_artifact_key_includes_processor_and_kwargs(self):
        digest = snapshot_media(b"image").content_digest
        base = build_artifact_key(
            digest,
            modality="image",
            processor_fingerprint="processor-a",
            preprocess_kwargs={"antialias": True},
        )
        self.assertNotEqual(
            base,
            build_artifact_key(
                digest,
                modality="image",
                processor_fingerprint="processor-b",
                preprocess_kwargs={"antialias": True},
            ),
        )
        self.assertNotEqual(
            base,
            build_artifact_key(
                digest,
                modality="image",
                processor_fingerprint="processor-a",
                preprocess_kwargs={"antialias": False},
            ),
        )

    def test_artifact_key_canonicalization_is_type_preserving(self):
        digest = snapshot_media(b"image").content_digest

        def key(kwargs):
            return build_artifact_key(
                digest,
                modality="image",
                processor_fingerprint="processor",
                preprocess_kwargs=kwargs,
            )

        # These pairs used to collapse to the same JSON representation. A
        # processor is allowed to distinguish them, so sharing an artifact
        # would be a correctness bug rather than a harmless cache collision.
        self.assertNotEqual(key({1: "value"}), key({"1": "value"}))
        self.assertNotEqual(key({"value": [1, 2]}), key({"value": (1, 2)}))
        self.assertNotEqual(key({"value": 1}), key({"value": True}))
        self.assertNotEqual(
            key({"value": np.array([1, 2], dtype=np.int32)}),
            key({"value": np.array([1, 3], dtype=np.int32)}),
        )
        self.assertEqual(
            key({"first": 1, "second": 2}),
            key({"second": 2, "first": 1}),
        )

    def test_artifact_key_rejects_lossy_unknown_values(self):
        digest = snapshot_media(b"image").content_digest
        with self.assertRaisesRegex(ValueError, "Unsupported value"):
            build_artifact_key(
                digest,
                modality="image",
                processor_fingerprint="processor",
                preprocess_kwargs={"value": object()},
            )

    def test_processor_fingerprint_changes_with_output_affecting_config(self):
        class Processor:
            def __init__(self, backend):
                self.backend = backend

            def preprocess_fingerprint_payload(self):
                return {"backend": self.backend, "antialias": True}

        class Config:
            def to_dict(self):
                return {"model_type": "vlm", "architectures": ["VLM"]}

        config = Config()

        def fingerprint(processor, mm_process_config):
            # The digest reads the effective config, so the test publishes it
            # rather than handing one in: that is the only source the function
            # has, and two callers with the same effective config must agree.
            publish(
                ServerArgs(
                    model_path="dummy",
                    revision="model-revision",
                    mm_process_config=mm_process_config,
                ),
                role="test",
            )
            return build_processor_fingerprint(processor, config)

        self.addCleanup(reset_context)
        small = {"image": {"max_pixels": 1024}}
        base = fingerprint(Processor("gpu"), small)
        changed_backend = fingerprint(Processor("cpu"), small)
        changed_config = fingerprint(Processor("gpu"), {"image": {"max_pixels": 2048}})
        same_again = fingerprint(Processor("gpu"), small)

        self.assertNotEqual(base, changed_backend)
        self.assertNotEqual(base, changed_config)
        self.assertEqual(base, same_again)

    def test_item_hash_namespace_covers_identity_and_processor_output(self):
        digest = snapshot_media(b"image").content_digest
        first = build_artifact_key(
            digest,
            modality="image",
            processor_fingerprint="processor-a",
        )
        second = build_artifact_key(
            digest,
            modality="image",
            processor_fingerprint="processor-b",
        )
        self.assertNotEqual(
            resolve_multimodal_item_hash(existing_hash=1, namespace=first),
            resolve_multimodal_item_hash(existing_hash=1, namespace=second),
        )
        self.assertNotEqual(
            resolve_multimodal_item_hash(existing_hash=1, namespace=first),
            resolve_multimodal_item_hash(existing_hash=2, namespace=first),
        )
        with self.assertRaises(ValueError):
            resolve_multimodal_item_hash(existing_hash=-1, namespace=first)


class TestMultimodalPreprocessCache(unittest.TestCase):
    def test_compatible_lookup_is_atomic_and_does_not_count_bypass_as_miss(self):
        cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
        cache.put("key", b"metadata-only")

        self.assertIsNone(cache.get_if_present("key", lambda value: False))
        self.assertEqual((cache.hits, cache.misses), (0, 0))
        self.assertEqual(
            cache.get_if_present("key", lambda value: value.startswith(b"metadata")),
            b"metadata-only",
        )
        self.assertEqual((cache.hits, cache.misses), (1, 0))

    def test_claimed_miss_rejects_an_incompatible_racing_entry(self):
        cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
        cache.put("key", b"metadata-only")

        miss = cache.lookup_or_claim_many(
            ["key"], predicate=lambda key, value: value == b"full-feature"
        )[0]

        self.assertIsInstance(miss, CacheMiss)
        self.assertTrue(miss.should_compute)
        self.assertNotIn("key", cache)
        self.assertEqual(cache.current_size_bytes, 0)

    def test_gpu_backed_values_are_not_implicitly_copied(self):
        # Non-CPU tensors (CUDA, meta, etc.) are rejected via device.type != "cpu".
        value = torch.zeros(1, device="meta")
        cache = MultimodalPreprocessCache[str, torch.Tensor](max_size_bytes=1024)
        self.assertIsNone(estimate_cache_size_bytes(value))
        self.assertFalse(cache.put("gpu", value))

    def test_async_singleflight(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
            calls = 0
            started = asyncio.Event()
            release = asyncio.Event()

            async def compute():
                nonlocal calls
                calls += 1
                started.set()
                await release.wait()
                return b"artifact"

            first = asyncio.create_task(cache.get_or_compute("key", compute))
            await started.wait()
            second = asyncio.create_task(cache.get_or_compute("key", compute))
            await asyncio.sleep(0)
            release.set()
            owner, joiner = await asyncio.gather(first, second)
            self.assertEqual(calls, 1)
            self.assertFalse(owner.hit)
            self.assertTrue(joiner.joined)
            self.assertEqual(cache.get("key"), b"artifact")

        asyncio.run(run())

    def test_cancelled_singleflight_joiner_does_not_cancel_owner(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
            started = asyncio.Event()
            release = asyncio.Event()

            async def compute():
                started.set()
                await release.wait()
                return b"artifact"

            owner = asyncio.create_task(cache.get_or_compute("key", compute))
            await started.wait()
            joiner = asyncio.create_task(cache.get_or_compute("key", compute))
            await asyncio.sleep(0)
            joiner.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await joiner

            release.set()
            result = await owner
            self.assertEqual(result.value, b"artifact")
            self.assertEqual(cache.get("key"), b"artifact")

        asyncio.run(run())

    def test_cancelled_singleflight_owner_does_not_cancel_joiner(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
            started = asyncio.Event()
            release = asyncio.Event()

            async def compute():
                started.set()
                await release.wait()
                return b"artifact"

            owner = asyncio.create_task(cache.get_or_compute("key", compute))
            await started.wait()
            joiner = asyncio.create_task(cache.get_or_compute("key", compute))
            await asyncio.sleep(0)
            owner.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await owner

            release.set()
            result = await joiner
            self.assertEqual(result.value, b"artifact")
            self.assertTrue(result.joined)
            self.assertEqual(cache.get("key"), b"artifact")

        asyncio.run(run())

    def test_clear_does_not_repopulate_from_inflight_work(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
            started = asyncio.Event()
            release = asyncio.Event()

            async def compute():
                started.set()
                await release.wait()
                return b"old-generation"

            task = asyncio.create_task(cache.get_or_compute("key", compute))
            await started.wait()
            cache.clear()
            release.set()
            self.assertEqual((await task).value, b"old-generation")
            self.assertNotIn("key", cache)

        asyncio.run(run())

    def test_lookup_or_claim_many_batches_owned_and_joined_misses(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
            results = cache.lookup_or_claim_many(["a", "b", "a"])
            misses_to_compute = [
                item
                for item in results
                if isinstance(item, CacheMiss) and item.should_compute
            ]
            self.assertEqual([item.key for item in misses_to_compute], ["a", "b"])

            cache.complete_miss(misses_to_compute[0], b"value-a")
            cache.complete_miss(misses_to_compute[1], b"value-b")
            self.assertEqual(await cache.wait_for_miss(results[2]), b"value-a")
            self.assertEqual(cache.get("b"), b"value-b")

        asyncio.run(run())

    def test_disabled_cache_does_not_join_or_retain(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=0)
            misses = cache.lookup_or_claim_many(["a", "a"])
            self.assertTrue(
                all(
                    isinstance(item, CacheMiss) and item.should_compute
                    for item in misses
                )
            )
            for item in misses:
                cache.complete_miss(item, b"value")
            self.assertEqual(len(cache), 0)
            self.assertEqual(cache.stats()["singleflight_joins"], 0)

        asyncio.run(run())

    def test_reclaims_past_a_flush_or_without_joining_are_private(self):
        cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
        (owner,) = cache.lookup_or_claim_many(["key"])
        (waiter,) = cache.lookup_or_claim_many(["key"], join=False)
        self.assertTrue(waiter.should_compute)
        self.assertIsNot(waiter.future, owner.future)
        cache.complete_miss(waiter, b"private")
        self.assertEqual(cache.get("key"), b"private")

        old_generation = owner.generation
        cache.clear()
        (reclaim,) = cache.lookup_or_claim_many(
            ["key"], abandoned_generation=old_generation
        )
        self.assertTrue(reclaim.should_compute)
        self.assertEqual(reclaim.generation, old_generation)
        cache.complete_miss(reclaim, b"pre-flush")
        self.assertNotIn("key", cache)
        (fresh,) = cache.lookup_or_claim_many(["key"])
        self.assertTrue(fresh.should_compute)
        self.assertNotEqual(fresh.generation, old_generation)

    def test_reuse_admission_remembers_a_bounded_set_of_keys(self):
        """The keys kept to recognize reuse hold no values, stay within
        ``max_entries`` and are forgotten by a flush."""
        cache = MultimodalPreprocessCache[str, bytes](1024, max_entries=2)
        self.assertEqual([cache.note_seen(k) for k in "abca"], [False] * 4)
        self.assertTrue(cache.note_seen("c"))
        self.assertEqual(cache.stats()["seen"], 2)
        cache.clear()
        self.assertFalse(cache.note_seen("c"))

    def test_clear_starts_a_new_singleflight_generation(self):
        async def run():
            cache = MultimodalPreprocessCache[str, bytes](max_size_bytes=1024)
            started = asyncio.Event()
            release = asyncio.Event()

            async def compute_old():
                started.set()
                await release.wait()
                return b"old"

            async def compute_new():
                return b"new"

            old_task = asyncio.create_task(cache.get_or_compute("key", compute_old))
            await started.wait()
            cache.clear()
            new_result = await cache.get_or_compute("key", compute_new)
            release.set()
            old_result = await old_task

            self.assertEqual(old_result.value, b"old")
            self.assertEqual(new_result.value, b"new")
            self.assertEqual(cache.get("key"), b"new")

        asyncio.run(run())

    def test_clear_and_eviction_trim_host_heap(self):
        cache = MultimodalPreprocessCache[str, bytes](
            max_size_bytes=512 * 1024 * 1024, max_entries=8
        )
        with patch.object(cache_module, "_trim_host_heap") as mock_trim:
            cache.clear()
            mock_trim.assert_not_called()

            # inserting past the trim threshold triggers a non-blocking trim
            chunk = 160 * 1024 * 1024
            self.assertTrue(cache.put("a", b"x", size_bytes=chunk))
            mock_trim.assert_not_called()
            self.assertTrue(cache.put("b", b"y", size_bytes=chunk))
            mock_trim.assert_called_once_with(blocking=False)

            mock_trim.reset_mock()
            cache.clear()
            mock_trim.assert_called_once_with(blocking=True)
            self.assertEqual(cache.current_size_bytes, 0)

    def test_lookup_or_claim_many_returns_rejected_entry_atomically(self):
        cache = MultimodalPreprocessCache[str, str](max_size_bytes=1024)
        self.assertTrue(cache.put("k", "featureless"))
        (miss,) = cache.lookup_or_claim_many(
            ["k"], predicate=lambda _k, val: val == "full"
        )
        self.assertIsInstance(miss, CacheMiss)
        self.assertTrue(miss.should_compute)
        self.assertEqual(miss.evicted, "featureless")
        self.assertNotIn("k", cache)
        cache.complete_miss(miss, "full")
        self.assertEqual(cache.get("k"), "full")

    def test_note_seen_and_lookup_ignore_stale_generation_after_clear(self):
        cache = MultimodalPreprocessCache[str, str](
            max_size_bytes=1024, admission="reuse"
        )
        (first,) = cache.lookup_or_claim_many(["a"], record_seen=True)
        self.assertFalse(first.seen_before)
        self.assertEqual(cache.stats()["seen"], 1)

        cache.clear()
        self.assertEqual(cache.stats()["seen"], 0)
        # Stale generation must neither write _seen nor report seen_before.
        self.assertFalse(cache.note_seen("a", generation=first.generation))
        self.assertEqual(cache.stats()["seen"], 0)

        (after_clear,) = cache.lookup_or_claim_many(["a"], record_seen=True)
        self.assertFalse(after_clear.seen_before)
        self.assertEqual(cache.stats()["seen"], 1)

    def test_put_drops_evicted_and_replaced_entries_before_heap_trim(self):
        import weakref

        class _Payload:
            pass

        chunk = 160 * 1024 * 1024
        cache = MultimodalPreprocessCache[str, _Payload](
            max_size_bytes=chunk, max_entries=4
        )
        evicted_obj = _Payload()
        evicted_ref = weakref.ref(evicted_obj)
        self.assertTrue(cache.put("a", evicted_obj, size_bytes=chunk))
        del evicted_obj

        dead_at_trim = []

        def check_dead(*, blocking):
            dead_at_trim.append((blocking, evicted_ref() is None))

        with patch.object(cache_module, "_trim_host_heap", side_effect=check_dead):
            replacement_obj = _Payload()
            self.assertTrue(cache.put("b", replacement_obj, size_bytes=chunk))
            self.assertEqual(dead_at_trim, [(False, True)])

            replaced_ref = weakref.ref(replacement_obj)
            del replacement_obj
            dead_at_trim.clear()
            with patch.object(
                cache_module,
                "_trim_host_heap",
                side_effect=lambda *, blocking: dead_at_trim.append(
                    (blocking, replaced_ref() is None)
                ),
            ):
                self.assertTrue(cache.put("b", _Payload(), size_bytes=chunk))
                self.assertEqual(dead_at_trim, [(False, True)])

    def test_demote_feature_tensor_evicts_entries_on_clone_failure(self):
        @dataclasses.dataclass(frozen=True)
        class _Artifact:
            feature: torch.Tensor

            def cache_size_items(self):
                return (self.feature,)

        t_shm = torch.arange(64, dtype=torch.float32)
        t_other = torch.arange(32, dtype=torch.float32)
        tw = weakref.ref(t_shm)
        cache = MultimodalPreprocessCache[str, _Artifact](
            max_size_bytes=4096, admission="all"
        )
        self.assertTrue(cache.put("k1", _Artifact(t_shm)))
        self.assertTrue(cache.put("k2", _Artifact(t_shm)))
        self.assertTrue(cache.put("other", _Artifact(t_other)))
        other_bytes = t_other.untyped_storage().nbytes()

        with patch.object(torch.Tensor, "clone", side_effect=MemoryError("host OOM")):
            with self.assertRaises(MemoryError):
                cache.demote_feature_tensor(t_shm)

        self.assertNotIn("k1", cache)
        self.assertNotIn("k2", cache)
        self.assertIn("other", cache)
        self.assertEqual(cache.current_size_bytes, other_bytes)
        self.assertEqual(cache.evictions, 2)
        self.assertFalse(cache.evict_feature_tensor(t_shm))
        self.assertEqual(cache.evictions, 2)

        del t_shm
        gc.collect()
        self.assertIsNone(tw())

    def test_demote_feature_tensor_partial_replace_failure_evicts_unreplaced(self):
        @dataclasses.dataclass(frozen=True)
        class _Artifact:
            feature: torch.Tensor

            def cache_size_items(self):
                return (self.feature,)

        t_shm = torch.arange(64, dtype=torch.float32)
        tw = weakref.ref(t_shm)
        cache = MultimodalPreprocessCache[str, _Artifact](
            max_size_bytes=4096, admission="all"
        )
        self.assertTrue(cache.put("k1", _Artifact(t_shm)))
        self.assertTrue(cache.put("k2", _Artifact(t_shm)))

        orig_replace = cache_module._replace_feature_tensor_value
        calls = 0

        def fail_second(value, new_tensor):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("replace failed")
            return orig_replace(value, new_tensor)

        with patch.object(
            cache_module, "_replace_feature_tensor_value", side_effect=fail_second
        ):
            with self.assertRaises(RuntimeError):
                cache.demote_feature_tensor(t_shm)

        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.evictions, 1)
        surviving_key = "k1" if "k1" in cache else "k2"
        surviving = cache.get(surviving_key).feature
        self.assertIsNot(surviving, t_shm)
        self.assertTrue(torch.equal(surviving, t_shm))

        del t_shm
        gc.collect()
        self.assertIsNone(tw())


if __name__ == "__main__":
    unittest.main()
