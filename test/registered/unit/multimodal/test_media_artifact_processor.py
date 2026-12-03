import asyncio
import base64
import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache import MultimodalPreprocessCache, snapshot_media
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_budget import MediaThreadPool, media_budget
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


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


@dataclass(frozen=True)
class _FutureMediaInput:
    url: str
    content_hash: Optional[str] = None
    frame_sampling: int = 2


class _Processor(MediaArtifactCacheMixin):
    artifact_modality = Modality.IMAGE
    artifact_option_defaults = {"detail": "auto", "frame_sampling": 2}

    def __init__(self):
        self.processor_fingerprint = "processor"
        self.trust_mm_content_hashes = False
        self.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
        self.mm_processor_executor = None
        self.io_executor = ThreadPoolExecutor(max_workers=4)
        self.batches = []

    def decode_media_snapshot(self, snapshot, modality):
        self.assert_artifact_modality(modality)
        return snapshot.data

    @staticmethod
    def assert_artifact_modality(modality):
        if modality != Modality.IMAGE:
            raise AssertionError(f"unexpected modality: {modality}")

    def prepare_artifact_batch(
        self, entries: list[MediaArtifactInput]
    ) -> list[_Artifact]:
        self.batches.append(entries)
        return [
            _Artifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                feature_hash=int(entry.content_digest[-16:], 16),
                feature=entry.media,
            )
            for entry in entries
        ]

    def close(self):
        self.io_executor.shutdown()


class TestMediaArtifactProcessor(CustomTestCase):
    def test_pixel_limit_rejects_before_claiming_shared_cache_misses(self):
        class Decoder(_Processor):
            gpu_image_decode = False
            decode_media_snapshot = MediaArtifactCacheMixin.decode_media_snapshot

        def png(color):
            buffer = io.BytesIO()
            Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
            return buffer.getvalue()

        processor = Decoder()
        processor.io_executor.shutdown()
        processor.io_executor = MediaThreadPool(2)
        first, second = png("navy"), png("olive")

        async def exercise():
            with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                with (
                    media_budget(),
                    patch.object(
                        processor.mm_preprocess_cache,
                        "lookup_or_claim_many",
                        side_effect=AssertionError(
                            "claimed work before pixel admission"
                        ),
                    ),
                    self.assertRaisesRegex(ValueError, "request pixel budget"),
                ):
                    await processor.prepare_media_artifacts([first, second])

                with media_budget():
                    artifacts = await processor.prepare_media_artifacts([first])
                    self.assertEqual(artifacts[0].feature.size, (8, 8))

        try:
            asyncio.run(exercise())
        finally:
            processor.close()

    def test_lazy_pil_is_admitted_before_snapshot(self):
        buffer = io.BytesIO()
        Image.new("RGB", (9, 9), "navy").save(buffer, format="PNG")
        lazy_image = Image.open(io.BytesIO(buffer.getvalue()))
        valid_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "olive").save(valid_buffer, format="PNG")
        valid_image = Image.open(io.BytesIO(valid_buffer.getvalue()))
        processor = _Processor()

        async def exercise():
            with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                with (
                    media_budget(),
                    patch.object(
                        PngImagePlugin.PngImageFile,
                        "copy",
                        side_effect=AssertionError("copied before pixel admission"),
                    ),
                    patch.object(
                        processor.mm_preprocess_cache,
                        "lookup_or_claim_many",
                        side_effect=AssertionError(
                            "claimed work before pixel admission"
                        ),
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "request pixel budget"):
                        await processor.prepare_media_artifacts([lazy_image])

                with media_budget():
                    artifacts = await processor.prepare_media_artifacts([valid_image])
                    self.assertEqual(artifacts[0].feature.size, (8, 8))
                with media_budget():
                    cached = await processor.prepare_media_artifacts([valid_image])
                    self.assertEqual(cached[0].feature.size, (8, 8))
                self.assertEqual(len(processor.batches), 1)

        try:
            asyncio.run(exercise())
        finally:
            processor.close()

    def test_lazy_pil_is_admitted_before_uncached_snapshot(self):
        buffer = io.BytesIO()
        Image.new("RGB", (9, 9), "navy").save(buffer, format="PNG")
        lazy_image = Image.open(io.BytesIO(buffer.getvalue()))
        valid_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "olive").save(valid_buffer, format="PNG")
        valid_image = Image.open(io.BytesIO(valid_buffer.getvalue()))
        processor = _Processor()

        async def exercise():
            with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                with (
                    media_budget(),
                    patch.object(
                        PngImagePlugin.PngImageFile,
                        "copy",
                        side_effect=AssertionError("copied before pixel admission"),
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "request pixel budget"):
                        await processor.prepare_media_artifacts_without_cache(
                            [lazy_image]
                        )

                with media_budget():
                    artifacts = await processor.prepare_media_artifacts_without_cache(
                        [valid_image]
                    )
                    self.assertEqual(artifacts[0].feature.size, (8, 8))

        try:
            asyncio.run(exercise())
        finally:
            processor.close()

    def test_lazy_pil_envelope_is_unwrapped_before_admission(self):
        for key in ("image", "url"):
            with self.subTest(key=key):
                lazy_buffer = io.BytesIO()
                Image.new("RGB", (9, 9), "navy").save(lazy_buffer, format="PNG")
                lazy_image = Image.open(io.BytesIO(lazy_buffer.getvalue()))
                processor = _Processor()

                async def reject_cached():
                    with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                        with (
                            media_budget(),
                            patch.object(
                                PngImagePlugin.PngImageFile,
                                "copy",
                                side_effect=AssertionError(
                                    "copied before pixel admission"
                                ),
                            ),
                            patch.object(
                                processor.mm_preprocess_cache,
                                "lookup_or_claim_many",
                                side_effect=AssertionError(
                                    "claimed work before admission"
                                ),
                            ),
                        ):
                            with self.assertRaisesRegex(
                                ValueError, "request pixel budget"
                            ):
                                await processor.prepare_media_artifacts(
                                    [{key: lazy_image}]
                                )

                async def reject_uncached():
                    with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                        with (
                            media_budget(),
                            patch.object(
                                PngImagePlugin.PngImageFile,
                                "copy",
                                side_effect=AssertionError(
                                    "copied before pixel admission"
                                ),
                            ),
                        ):
                            with self.assertRaisesRegex(
                                ValueError, "request pixel budget"
                            ):
                                await processor.prepare_media_artifacts_without_cache(
                                    [{key: lazy_image}]
                                )

                try:
                    asyncio.run(reject_cached())
                    asyncio.run(reject_uncached())
                finally:
                    processor.close()

        valid_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "olive").save(valid_buffer, format="PNG")
        valid_image = Image.open(io.BytesIO(valid_buffer.getvalue()))
        processor = _Processor()

        async def valid_controls():
            with media_budget():
                cached = await processor.prepare_media_artifacts(
                    [{"image": valid_image}]
                )
                self.assertEqual(cached[0].feature.size, (8, 8))
                warm = await processor.prepare_media_artifacts([{"image": valid_image}])
                self.assertEqual(warm[0].feature.size, (8, 8))
                self.assertEqual(len(processor.batches), 1)
                uncached = await processor.prepare_media_artifacts_without_cache(
                    [{"url": valid_image}]
                )
                self.assertEqual(uncached[0].feature.size, (8, 8))
                other = await processor.prepare_media_artifacts_without_cache(
                    [{"image": valid_image}]
                )
                self.assertEqual(other[0].feature.size, (8, 8))

        try:
            asyncio.run(valid_controls())
        finally:
            processor.close()
        self.assertEqual(len(processor.batches), 3)

    def test_default_image_decoder_rejects_lazy_pil_failure(self):
        malformed_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLJSwAAAABJRU5ErkJggg=="
        )
        processor = MediaArtifactCacheMixin()
        processor.gpu_image_decode = False

        with self.assertRaisesRegex(ValueError, "Could not decode image"):
            processor.decode_media_snapshot(
                snapshot_media(malformed_png), Modality.IMAGE
            )

        lazy_image = Image.open(io.BytesIO(malformed_png))
        with self.assertRaisesRegex(ValueError, "Could not decode image"):
            snapshot_media(lazy_image)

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
