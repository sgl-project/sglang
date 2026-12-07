import asyncio
import base64
import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional

from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache import (
    MultimodalPreprocessCache,
    resolve_multimodal_item_hash,
    snapshot_media,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_artifacts import base as artifact_base
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@dataclass(frozen=True)
class _Artifact:
    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Optional[bytes]

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self):
        return self

    def cache_size_items(self):
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.feature,
        )


class _DeviceFeatureArtifact(_Artifact):
    """Caches only its metadata, like an artifact whose feature stays on the GPU."""

    def cache_value(self):
        return replace(self, feature=None)


@dataclass(frozen=True)
class _FutureMediaInput:
    url: str
    content_hash: Optional[str] = None
    frame_sampling: int = 2


class _Processor(MediaArtifactCacheMixin):
    artifact_modality = Modality.IMAGE
    artifact_option_defaults = {"detail": "auto", "frame_sampling": 2}

    def __init__(self, artifact_cls=_Artifact):
        self.processor_fingerprint = "processor"
        self.trust_mm_content_hashes = False
        self.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
        self.mm_processor_executor = None
        self.io_executor = ThreadPoolExecutor(max_workers=4)
        self.batches = []
        self.artifact_cls = artifact_cls
        # Changing it between requests stands in for a decode fallback.
        self.decode_suffix = b""

    def decode_media_snapshot(self, snapshot, modality):
        self.assert_artifact_modality(modality)
        return snapshot.data + self.decode_suffix

    @staticmethod
    def assert_artifact_modality(modality):
        if modality != Modality.IMAGE:
            raise AssertionError(f"unexpected modality: {modality}")

    def prepare_artifact_batch(
        self, entries: list[MediaArtifactInput]
    ) -> list[_Artifact]:
        self.batches.append(entries)
        return [
            self.artifact_cls(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                feature_hash=resolve_multimodal_item_hash(
                    feature=entry.media, namespace=entry.artifact_key
                ),
                feature=entry.media,
            )
            for entry in entries
        ]

    def close(self):
        self.io_executor.shutdown()


class _BatchedTensorProcessor(_Processor):
    """Preprocesses a batch into one tensor and hands each image a slice of it."""

    image_numel = 1 << 14

    def __init__(self):
        super().__init__()
        self.mm_preprocess_cache = MultimodalPreprocessCache(16 << 20)

    def prepare_artifact_batch(self, entries):
        import torch

        batch = torch.zeros(len(entries), self.image_numel)
        return [
            replace(artifact, feature=row)
            for artifact, row in zip(super().prepare_artifact_batch(entries), batch)
        ]


class TestMediaArtifactProcessor(CustomTestCase):
    def test_batched_misses_are_charged_and_freed_per_image(self):
        """Images preprocessed in one batch must each own their bytes in the cache.

        A slice of the batch was charged the whole batch per image, and evicting
        it freed nothing while another image of the batch was still cached.
        """
        processor = _BatchedTensorProcessor()
        try:
            artifacts = asyncio.run(
                processor.prepare_media_artifacts([b"\x01first", b"\x02second"])
            )
        finally:
            processor.close()

        image_bytes = processor.image_numel * 4
        for artifact in artifacts:
            self.assertEqual(artifact.feature.untyped_storage().nbytes(), image_bytes)
        self.assertLess(
            processor.mm_preprocess_cache.current_size_bytes, 3 * image_bytes
        )

    def test_features_over_the_cache_budget_stay_in_their_batch(self):
        """A feature larger than the cache budget must not be copied out of its
        batch only for the cache to reject it."""
        processor = _BatchedTensorProcessor()
        image_bytes = processor.image_numel * 4
        processor.mm_preprocess_cache = MultimodalPreprocessCache(image_bytes - 1)
        try:
            artifacts = asyncio.run(
                processor.prepare_media_artifacts([b"\x01first", b"\x02second"])
            )
        finally:
            processor.close()

        for artifact in artifacts:
            self.assertEqual(
                artifact.feature.untyped_storage().nbytes(), 2 * image_bytes
            )
        self.assertEqual(processor.mm_preprocess_cache.current_size_bytes, 0)

    def test_kimi_k3_decoder_preserves_alpha_for_background_compositing(self):
        """Cache misses must keep alpha for K3's post-resize background fill."""
        import torch

        from sglang.srt.multimodal.kimi_k3_image_processing import (
            composite_transparent_bg,
            to_chw_uint8,
        )
        from sglang.srt.multimodal.processors.kimi_common import unwrap_kimi_images
        from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor

        processor = KimiK3ImageProcessor.__new__(KimiK3ImageProcessor)
        processor.gpu_image_decode = False
        unchanged_size = {"new_width": 8, "new_height": 8}
        for mode in ("RGBA", "LA", "P"):
            image = Image.new("RGBA", (8, 8), (80, 160, 240, 0)).convert(mode)
            if mode == "P":
                image.info["transparency"] = 0
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            for source in (image, buf.getvalue()):
                with self.subTest(mode=mode, direct=source is image):
                    snapshot = snapshot_media(source)
                    actual = processor.decode_media_snapshot(snapshot, Modality.IMAGE)
                    self.assertEqual(actual.mode, mode)
                    pixels = to_chw_uint8(actual, unchanged_size)
                    self.assertEqual(pixels.shape[0], 4)
                    uncached = processor._load_single_item(
                        source, Modality.IMAGE, discard_alpha_channel=False
                    )
                    uncached = unwrap_kimi_images([uncached])[0]
                    self.assertTrue(
                        torch.equal(pixels, to_chw_uint8(uncached, unchanged_size))
                    )
                    composited = composite_transparent_bg(
                        pixels.permute(1, 2, 0), {"pattern": "white"}
                    )
                    self.assertTrue(torch.all(composited == 255).item())

    def test_default_image_decoder_rejects_lazy_pil_failure(self):
        malformed_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLJSwAAAABJRU5ErkJggg=="
        )
        processor = MediaArtifactCacheMixin()
        processor.gpu_image_decode = False
        processor.apply_exif_orientation = True

        with self.assertRaisesRegex(ValueError, "Could not decode image"):
            processor.decode_media_snapshot(
                snapshot_media(malformed_png), Modality.IMAGE
            )

        lazy_image = Image.open(io.BytesIO(malformed_png))
        with self.assertRaisesRegex(ValueError, "Could not decode image"):
            snapshot_media(lazy_image)

    def test_default_decoder_normalizes_non_rgb_like_the_legacy_loader(self):
        """#44748/#26751: cache misses preserve the legacy RGB contract."""
        from sglang.srt.multimodal.media_io import smart_to_rgb

        processor = MediaArtifactCacheMixin()
        processor.gpu_image_decode = False
        for smart in (False, True):
            processor.smart_rgb_conversion = smart
            for mode in ("L", "LA", "RGBA", "P", "RGB"):
                image = Image.new("RGBA", (8, 8), (80, 160, 240, 0)).convert(mode)
                buf = io.BytesIO()
                image.save(buf, format="JPEG" if mode in ("L", "RGB") else "PNG")
                for source in (image, buf.getvalue()):
                    with self.subTest(smart=smart, mode=mode, direct=source is image):
                        snapshot = snapshot_media(source)
                        digest = snapshot.content_digest
                        actual = processor.decode_media_snapshot(
                            snapshot, Modality.IMAGE
                        )
                        decoded = (
                            image if source is image else Image.open(io.BytesIO(source))
                        )
                        expected = (
                            smart_to_rgb(decoded) if smart else decoded.convert("RGB")
                        )
                        self.assertEqual(actual.mode, "RGB")
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                        self.assertEqual(snapshot.content_digest, digest)
                        self.assertEqual(image.mode, mode)
                        if mode == "RGB" and source is image and not smart:
                            self.assertIs(actual, snapshot.data)

    def test_exif_orientation_follows_apply_exif_orientation_not_rgb_mode(self):
        """EXIF orientation follows apply_exif_orientation in both RGB modes."""
        image = Image.new("RGB", (40, 20), (80, 160, 240))
        exif = image.getexif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        image.save(buf, format="JPEG", exif=exif.tobytes())
        processor = MediaArtifactCacheMixin()
        processor.gpu_image_decode = False
        for apply_exif, size in ((True, (20, 40)), (False, (40, 20))):
            for smart in (False, True):
                with self.subTest(apply_exif=apply_exif, smart=smart):
                    processor.apply_exif_orientation = apply_exif
                    processor.smart_rgb_conversion = smart
                    snapshot = snapshot_media(buf.getvalue())
                    actual = processor.decode_media_snapshot(snapshot, Modality.IMAGE)
                    self.assertEqual(actual.mode, "RGB")
                    self.assertEqual(actual.size, size)

    def test_unknown_model_option_is_part_of_artifact_identity(self):
        processor = _Processor()
        digest = snapshot_media(b"image").content_digest
        try:
            base = processor._artifact_key(digest, _FutureMediaInput(url="image.png"))
            self.assertEqual(
                base,
                processor._artifact_key(
                    digest,
                    {
                        "url": "image.png",
                        "content_hash": digest,
                        "frame_sampling": 2,
                    },
                ),
            )
            self.assertNotEqual(
                base,
                processor._artifact_key(
                    digest,
                    {"url": "image.png", "future_model_knob": "different"},
                ),
            )
            self.assertNotEqual(
                base,
                processor._artifact_key(
                    digest,
                    _FutureMediaInput(url="image.png"),
                    modality=Modality.VIDEO,
                ),
            )
        finally:
            processor.close()

    def test_partial_hits_and_duplicate_misses_are_shared_by_contract(self):
        processor = _Processor()
        first_digest = snapshot_media(b"first").content_digest
        first_key = processor._artifact_key(first_digest, b"first")
        first = _Artifact(first_digest, first_key, 1, b"first")
        processor.mm_preprocess_cache.put(first_key, first)

        try:
            artifacts = asyncio.run(
                processor.prepare_media_artifacts(
                    [b"first", b"second", b"second", b"first"]
                )
            )
        finally:
            processor.close()

        self.assertEqual(len(processor.batches), 1)
        self.assertEqual(len(processor.batches[0]), 1)
        self.assertEqual(
            [artifact.content_digest for artifact in artifacts],
            [
                first_digest,
                snapshot_media(b"second").content_digest,
                snapshot_media(b"second").content_digest,
                first_digest,
            ],
        )
        self.assertIs(artifacts[0], artifacts[3])
        self.assertIs(artifacts[1], artifacts[2])

    def test_adapter_cannot_change_validated_artifact_identity(self):
        processor = _Processor()

        async def wrong_identity(entries):
            artifact = processor.prepare_artifact_batch(entries)[0]
            return [replace(artifact, artifact_key="sha256:" + "0" * 64)]

        processor._run_preprocess_and_build_artifact_batch = wrong_identity
        try:
            with self.assertRaisesRegex(RuntimeError, "changed the media artifact key"):
                asyncio.run(processor.prepare_media_artifacts([b"image"]))
        finally:
            processor.close()

    def test_trusted_hit_uses_identity_without_reading_source(self):
        processor = _Processor()
        processor.trust_mm_content_hashes = True
        digest = snapshot_media(b"cached").content_digest
        key = processor._artifact_key(digest, "unread-source")
        artifact = _Artifact(digest, key, 1, b"cached")
        processor.mm_preprocess_cache.put(key, artifact)

        try:
            artifacts = asyncio.run(
                processor.prepare_media_artifacts(
                    ["unread-source"], content_hashes=[digest]
                )
            )
        finally:
            processor.close()

        self.assertEqual(artifacts, [artifact])
        self.assertEqual(processor.batches, [])

    def test_cached_artifact_must_match_content_identity(self):
        processor = _Processor()
        digest = snapshot_media(b"fresh").content_digest
        key = processor._artifact_key(digest, b"fresh")
        processor.mm_preprocess_cache.put(
            key,
            _Artifact(
                snapshot_media(b"stale").content_digest,
                key,
                1,
                b"stale",
            ),
        )
        try:
            artifacts = asyncio.run(processor.prepare_media_artifacts([b"fresh"]))
        finally:
            processor.close()

        self.assertEqual(artifacts[0].content_digest, digest)
        self.assertEqual(artifacts[0].feature, b"fresh")
        self.assertEqual(len(processor.batches), 1)

    def test_remade_artifact_with_changed_feature_replaces_cached_entry(self):
        """A re-made feature-less entry with a new feature is served and cached."""
        processor = _Processor(artifact_cls=_DeviceFeatureArtifact)
        try:
            (old,) = asyncio.run(processor.prepare_media_artifacts([b"image"]))
            processor.decode_suffix = b"-fallback"
            with self.assertLogs(artifact_base.logger, level="WARNING") as logs:
                (new,) = asyncio.run(processor.prepare_media_artifacts([b"image"]))
        finally:
            processor.close()

        self.assertEqual(new.feature, b"image-fallback")
        self.assertEqual(processor.mm_preprocess_cache.stats()["drifts"], 1)
        self.assertEqual(
            processor.mm_preprocess_cache.pop(new.artifact_key), new.cache_value()
        )
        (message,) = logs.output
        for logged in (
            new.artifact_key,
            f"{old.feature_hash:x}",
            f"{new.feature_hash:x}",
        ):
            self.assertIn(logged, message)
        self.assertNotIn("fallback", message)

    def test_feature_drift_does_not_fail_batch_mates(self):
        """Media batched with a drifting re-make still resolve."""
        processor = _Processor(artifact_cls=_DeviceFeatureArtifact)
        try:
            asyncio.run(processor.prepare_media_artifacts([b"image"]))
            processor.decode_suffix = b"-fallback"
            artifacts = asyncio.run(
                processor.prepare_media_artifacts([b"image", b"other"])
            )
        finally:
            processor.close()

        self.assertEqual(
            [artifact.feature for artifact in artifacts],
            [b"image-fallback", b"other-fallback"],
        )
        self.assertEqual([len(batch) for batch in processor.batches], [1, 2])
        self.assertEqual(len(processor.mm_preprocess_cache), 2)

    def test_remake_with_skipped_hashing_does_not_report_drift(self):
        """Skipped hashing is random, so a re-make is neither logged nor counted."""
        processor = _Processor(artifact_cls=_DeviceFeatureArtifact)
        try:
            with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
                asyncio.run(processor.prepare_media_artifacts([b"image"]))
                with self.assertNoLogs(artifact_base.logger, level="WARNING"):
                    (artifact,) = asyncio.run(
                        processor.prepare_media_artifacts([b"image"])
                    )
        finally:
            processor.close()

        self.assertEqual(artifact.feature, b"image")
        self.assertEqual(len(processor.batches), 2)
        self.assertEqual(processor.mm_preprocess_cache.stats()["drifts"], 0)

    def test_entry_published_during_lookup_is_a_hit_not_a_remake(self):
        """An entry published while this request reads later media is reused."""

        class _RaceProcessor(_Processor):
            def __init__(self):
                super().__init__()
                self.lookup_missed = asyncio.Event()
                self.release_later_media = threading.Event()

            def snapshot_media_source(self, source, modality):
                if source == b"later":
                    self.release_later_media.wait()
                return super().snapshot_media_source(source, modality)

            def _get_cached_artifact(self, *args, **kwargs):
                artifact = super()._get_cached_artifact(*args, **kwargs)
                if artifact is None:
                    self.lookup_missed.set()
                return artifact

        processor = _RaceProcessor()

        async def run():
            racing = asyncio.create_task(
                processor.prepare_media_artifacts([b"image", b"later"])
            )
            await processor.lookup_missed.wait()
            first = await processor.prepare_media_artifacts([b"image"])
            processor.release_later_media.set()
            return first, await racing

        try:
            first, racing = asyncio.run(asyncio.wait_for(run(), timeout=10))
        finally:
            processor.release_later_media.set()
            processor.close()

        self.assertIs(racing[0], first[0])
        self.assertEqual(
            [[entry.media for entry in batch] for batch in processor.batches],
            [[b"image"], [b"later"]],
        )

    def test_without_cache_still_validates_caller_content_hash(self):
        processor = _Processor()
        try:
            with self.assertRaisesRegex(ValueError, "content hash mismatch"):
                asyncio.run(
                    processor.prepare_media_artifacts_without_cache(
                        [b"image"],
                        content_hashes=[snapshot_media(b"different").content_digest],
                    )
                )
        finally:
            processor.close()


if __name__ == "__main__":
    unittest.main()
