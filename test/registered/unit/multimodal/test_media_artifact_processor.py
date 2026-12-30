import asyncio
import base64
import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache import (
    ADMIT_ALL,
    MissAbandoned,
    MultimodalPreprocessCache,
    snapshot_media,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_budget import MediaThreadPool, media_budget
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
        self.mm_preprocess_cache = MultimodalPreprocessCache(
            1024 * 1024, admission=ADMIT_ALL
        )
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


class _BatchedTensorProcessor(_Processor):
    """Preprocesses a batch into one tensor and hands each image a slice of it."""

    image_numel = 1 << 14

    def __init__(self):
        super().__init__()
        self.mm_preprocess_cache = MultimodalPreprocessCache(
            16 << 20, admission=ADMIT_ALL
        )

    def prepare_artifact_batch(self, entries):
        import torch

        batch = torch.zeros(len(entries), self.image_numel)
        return [
            replace(artifact, feature=row)
            for artifact, row in zip(super().prepare_artifact_batch(entries), batch)
        ]


_CORRUPT = b"corrupt"


class _JoinSignalingCache(MultimodalPreprocessCache):
    def __init__(self, max_size_bytes):
        super().__init__(max_size_bytes)
        self.joined = asyncio.Event()

    async def wait_for_miss(self, miss):
        self.joined.set()
        return await super().wait_for_miss(miss)


class _HeldMissProcessor(_Processor):
    """Holds the decodes of claimed misses until released and fails on the
    corrupt input. ``claimed`` is set once the owner holds both of its claims."""

    def __init__(self, *, fail_in):
        super().__init__()
        self.mm_preprocess_cache = _JoinSignalingCache(1024 * 1024)
        self.fail_in = fail_in
        self.decoded = []
        self.loop = None
        self.claimed = asyncio.Event()
        self.release = threading.Event()
        self._held_lock = threading.Lock()

    def decode_media_snapshot(self, snapshot, modality):
        with self._held_lock:
            self.decoded.append(snapshot.data)
            if len(self.decoded) == 2:
                self.loop.call_soon_threadsafe(self.claimed.set)
        self.release.wait(_HANDSHAKE_TIMEOUT_S)
        if self.fail_in == "decode" and snapshot.data == _CORRUPT:
            raise ValueError("Could not load image: corrupt")
        return super().decode_media_snapshot(snapshot, modality)

    def prepare_artifact_batch(self, entries):
        if self.fail_in == "preprocess" and any(e.media == _CORRUPT for e in entries):
            raise ValueError("Could not preprocess image: corrupt")
        return super().prepare_artifact_batch(entries)


_HANDSHAKE_TIMEOUT_S = 30


async def _reach(step, event, task):
    """Wait for ``event``, failing if ``task`` ends first or the step stalls."""
    reached = asyncio.create_task(event.wait())
    done, _ = await asyncio.wait(
        {reached, task},
        timeout=_HANDSHAKE_TIMEOUT_S,
        return_when=asyncio.FIRST_COMPLETED,
    )
    if reached in done:
        return
    reached.cancel()
    if task in done:
        outcome = "cancelled" if task.cancelled() else task.exception() or "a result"
        raise AssertionError(f"{step}: the request ended first with {outcome!r}")
    raise AssertionError(f"{step}: timed out after {_HANDSHAKE_TIMEOUT_S} s")


async def _fail_owner_while_waiting(
    processor, owner_inputs, waiter_inputs, before_release=None
):
    """Fail a request that owns its misses while a second one waits on them."""
    processor.loop = asyncio.get_running_loop()
    owner = asyncio.create_task(processor.prepare_media_artifacts(owner_inputs))
    tasks = [owner]
    try:
        await _reach("owner claims its misses", processor.claimed, owner)
        waiter = asyncio.create_task(processor.prepare_media_artifacts(waiter_inputs))
        tasks.append(waiter)
        await _reach(
            "waiter joins the owner's claim",
            processor.mm_preprocess_cache.joined,
            waiter,
        )
        if before_release is not None:
            before_release()
    finally:
        processor.release.set()
    return await asyncio.wait_for(
        asyncio.gather(*tasks, return_exceptions=True), _HANDSHAKE_TIMEOUT_S
    )


class _AbandoningCache(MultimodalPreprocessCache):
    """Every key a caller would join is owned by a request that abandons it."""

    def __init__(self, max_size_bytes):
        super().__init__(max_size_bytes)
        self.abandoned_joins = 0

    def lookup_or_claim_many(self, keys, **kwargs):
        if not kwargs.get("join", True):
            return super().lookup_or_claim_many(keys, **kwargs)
        results = []
        for key in keys:
            (owner,) = super().lookup_or_claim_many([key])
            (waiter,) = super().lookup_or_claim_many([key], **kwargs)
            self.fail_miss(owner, MissAbandoned("another input failed"))
            self.abandoned_joins += 1
            results.append(waiter)
        return results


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
        processor.mm_preprocess_cache = MultimodalPreprocessCache(
            image_bytes - 1, admission=ADMIT_ALL
        )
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

    def test_default_admission_retains_reused_inputs_only(self):
        """A lone input is retained once seen before; an input whose request
        carries one the cache has seen, as a resent conversation does, is
        retained on first sight; one-off inputs are never retained."""
        processor = _Processor()
        processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
        cache = processor.mm_preprocess_cache

        def run(inputs):
            asyncio.run(processor.prepare_media_artifacts(inputs))
            return len(cache)

        try:
            self.assertEqual(run([b"turn1"]), 0)
            self.assertEqual(run([b"one-off"]), 0)
            self.assertEqual(run([b"turn1"]), 1)
            self.assertEqual(run([b"turn1", b"turn2"]), 2)
            self.assertEqual(len(processor.batches), 4)
        finally:
            processor.close()

    def test_cold_inputs_cost_one_io_job_each(self):
        """A cold input is read, looked up, claimed and decoded in one io job;
        retaining a slice of a batched feature adds no io job."""
        processor = _BatchedTensorProcessor()
        submit = processor.io_executor.submit
        jobs = []

        def counted_submit(fn, *args, **kwargs):
            jobs.append(fn)
            return submit(fn, *args, **kwargs)

        processor.io_executor.submit = counted_submit
        try:
            asyncio.run(processor.prepare_media_artifacts([b"\x01a", b"\x02b"]))
        finally:
            processor.close()

        self.assertEqual(len(jobs), 2)
        self.assertEqual(len(processor.mm_preprocess_cache), 2)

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

    def test_waiter_is_not_failed_by_another_input_of_the_owner(self):
        """A request waiting on a fine input that another request claimed must
        not fail when that request fails on a different input."""
        for fail_in in ("decode", "preprocess"):
            with self.subTest(fail_in=fail_in):
                processor = _HeldMissProcessor(fail_in=fail_in)
                try:
                    owner, waiter = asyncio.run(
                        _fail_owner_while_waiting(
                            processor, [_CORRUPT, b"fine"], [b"fine"]
                        )
                    )
                finally:
                    processor.close()

                self.assertIsInstance(owner, ValueError)
                self.assertIsInstance(waiter, list, f"waiter failed: {waiter!r}")
                self.assertEqual(
                    [artifact.content_digest for artifact in waiter],
                    [snapshot_media(b"fine").content_digest],
                )

    def test_waiter_computes_its_input_after_every_shared_claim_is_abandoned(self):
        """A request whose input is abandoned by one owner after another stops
        waiting after a bounded number of claims and processes its own copy."""
        processor = _Processor()
        processor.mm_preprocess_cache = _AbandoningCache(1024 * 1024)
        try:
            artifacts = asyncio.run(processor.prepare_media_artifacts([b"fine"]))
        finally:
            processor.close()

        self.assertEqual(
            [artifact.content_digest for artifact in artifacts],
            [snapshot_media(b"fine").content_digest],
        )
        self.assertEqual(processor.mm_preprocess_cache.abandoned_joins, 3)
        self.assertEqual(len(processor.batches), 1)

    def test_reclaim_after_a_flush_does_not_repopulate_the_cache(self):
        """A request that joined a claim before a flush still gets its input when
        the claim is abandoned after the flush, but does not cache it."""
        processor = _HeldMissProcessor(fail_in="decode")
        try:
            owner, waiter = asyncio.run(
                _fail_owner_while_waiting(
                    processor,
                    [_CORRUPT, b"fine"],
                    [b"fine"],
                    before_release=processor.mm_preprocess_cache.clear,
                )
            )
        finally:
            processor.close()

        self.assertIsInstance(owner, ValueError)
        self.assertIsInstance(waiter, list, f"waiter failed: {waiter!r}")
        self.assertEqual(
            [artifact.content_digest for artifact in waiter],
            [snapshot_media(b"fine").content_digest],
        )
        self.assertEqual(len(processor.mm_preprocess_cache), 0)

    def test_waiter_shares_the_decode_failure_of_its_own_input(self):
        """A request waiting on a corrupt input gets the owner's decode error,
        without decoding the input again."""
        processor = _HeldMissProcessor(fail_in="decode")
        try:
            owner, waiter = asyncio.run(
                _fail_owner_while_waiting(processor, [_CORRUPT, b"fine"], [_CORRUPT])
            )
        finally:
            processor.close()

        self.assertIsInstance(owner, ValueError)
        self.assertIsInstance(waiter, ValueError)
        self.assertEqual(processor.decoded.count(_CORRUPT), 1)

    def test_adapter_cannot_change_validated_artifact_identity(self):
        processor = _Processor()
        prepare = processor.prepare_artifact_batch

        def wrong_identity(entries):
            return [
                replace(artifact, artifact_key="sha256:" + "0" * 64)
                for artifact in prepare(entries)
            ]

        processor.prepare_artifact_batch = wrong_identity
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

    def test_cached_inputs_are_not_decoded(self):
        processor = _Processor()
        decoded = []
        decode = processor.decode_media_snapshot

        def record_decode(snapshot, modality):
            decoded.append(snapshot.data)
            return decode(snapshot, modality)

        processor.decode_media_snapshot = record_decode
        try:
            for expected_decodes in ([b"a", b"b"], []):
                decoded.clear()
                asyncio.run(processor.prepare_media_artifacts([b"a", b"b"]))
                self.assertEqual(sorted(decoded), expected_decodes)
        finally:
            processor.close()

    def test_concurrent_requests_decode_a_shared_uncached_input_once(self):
        """The second request joins the first one's claimed miss instead of
        decoding the input again."""
        processor = _Processor()
        # Neither request claims the miss before both have read the input.
        both_reading = threading.Barrier(2, timeout=10)
        snapshot = processor.snapshot_media_source
        decode = processor.decode_media_snapshot
        decoded = []

        def paired_snapshot(source, modality):
            both_reading.wait()
            return snapshot(source, modality)

        def record_decode(snapshot, modality):
            decoded.append(snapshot.data)
            return decode(snapshot, modality)

        processor.snapshot_media_source = paired_snapshot
        processor.decode_media_snapshot = record_decode

        async def two_requests():
            return await asyncio.gather(
                processor.prepare_media_artifacts([b"shared"]),
                processor.prepare_media_artifacts([b"shared"]),
            )

        try:
            first, second = asyncio.run(two_requests())
        finally:
            processor.close()

        self.assertEqual(decoded, [b"shared"])
        self.assertEqual([first[0].feature, second[0].feature], [b"shared"] * 2)

    def test_failed_request_drops_its_decodes_that_have_not_started(self):
        """When one input fails, the request's decodes still queued never run."""
        processor = _Processor()
        processor.io_executor.shutdown()
        processor.io_executor = ThreadPoolExecutor(max_workers=2)
        slow_started = threading.Event()
        release = threading.Event()
        decode = processor.decode_media_snapshot
        decoded = []

        def failing_or_slow_decode(snapshot, modality):
            decoded.append(snapshot.data)
            if snapshot.data == b"bad":
                slow_started.wait(timeout=10)
                raise ValueError("bad image")
            if snapshot.data == b"slow":
                slow_started.set()
            if snapshot.data != b"queued":
                release.wait(timeout=10)
            return decode(snapshot, modality)

        processor.decode_media_snapshot = failing_or_slow_decode

        async def scenario():
            with self.assertRaisesRegex(ValueError, "bad image"):
                await processor.prepare_media_artifacts(
                    [b"bad", b"slow", b"next", b"queued"]
                )

        try:
            asyncio.run(scenario())
        finally:
            release.set()
            processor.close()

        # With two workers, "next" may take the failed decode's worker first.
        self.assertNotIn(b"queued", decoded)

    def test_input_still_decoding_after_a_failure_serves_a_later_request(self):
        """An input still decoding when another input of its request fails does
        not pass that failure on: a request already waiting on it and a later
        request both get its artifact, and the failed request does not wait for
        that decode."""
        processor = _Processor()
        processor.mm_preprocess_cache = _JoinSignalingCache(1024 * 1024)
        slow_started = threading.Event()
        waiter_joined = threading.Event()
        release = threading.Event()
        slow_finished = threading.Event()
        decode = processor.decode_media_snapshot

        def failing_or_slow_decode(snapshot, modality):
            if snapshot.data == b"bad":
                slow_started.wait(timeout=10)
                waiter_joined.wait(timeout=10)
                raise ValueError("bad image")
            slow_started.set()
            release.wait(timeout=10)
            slow_finished.set()
            return decode(snapshot, modality)

        processor.decode_media_snapshot = failing_or_slow_decode

        async def scenario():
            failing = asyncio.ensure_future(
                processor.prepare_media_artifacts([b"bad", b"slow"])
            )
            await asyncio.wait_for(asyncio.to_thread(slow_started.wait, 10), 15)
            waiter = asyncio.ensure_future(processor.prepare_media_artifacts([b"slow"]))
            await _reach(
                "waiter joins the slow decode",
                processor.mm_preprocess_cache.joined,
                waiter,
            )
            waiter_joined.set()
            with self.assertRaisesRegex(ValueError, "bad image"):
                await asyncio.wait_for(failing, _HANDSHAKE_TIMEOUT_S)
            self.assertFalse(slow_finished.is_set())

            claim = processor.mm_preprocess_cache.lookup_or_claim_many
            looked_up = asyncio.Event()
            loop = asyncio.get_running_loop()

            def claim_and_report(*args, **kwargs):
                results = claim(*args, **kwargs)
                loop.call_soon_threadsafe(looked_up.set)
                return results

            processor.mm_preprocess_cache.lookup_or_claim_many = claim_and_report
            later = asyncio.ensure_future(processor.prepare_media_artifacts([b"slow"]))
            await _reach("later request looks up the slow input", looked_up, later)
            release.set()
            return await asyncio.wait_for(
                asyncio.gather(waiter, later), _HANDSHAKE_TIMEOUT_S
            )

        try:
            results = asyncio.run(scenario())
        finally:
            release.set()
            waiter_joined.set()
            processor.close()

        for artifacts in results:
            self.assertEqual([artifact.feature for artifact in artifacts], [b"slow"])

    def test_repeated_cold_input_is_decoded_once(self):
        """Repeats of one uncached input in a request share a single decode."""
        processor = _Processor()
        decoded = []
        decode = processor.decode_media_snapshot

        def record_decode(snapshot, modality):
            decoded.append(snapshot.data)
            return decode(snapshot, modality)

        processor.decode_media_snapshot = record_decode
        try:
            artifacts = asyncio.run(
                processor.prepare_media_artifacts([b"a", b"a", b"b", b"a"])
            )
        finally:
            processor.close()

        self.assertEqual(sorted(decoded), [b"a", b"b"])
        self.assertEqual(
            [artifact.feature for artifact in artifacts], [b"a", b"a", b"b", b"a"]
        )

    def test_hash_mismatch_is_reported_without_waiting_for_slow_inputs(self):
        processor = _Processor()
        release = threading.Event()
        decode = processor.decode_media_snapshot

        def slow_decode(snapshot, modality):
            if snapshot.data == b"slow":
                release.wait(30)
            return decode(snapshot, modality)

        processor.decode_media_snapshot = slow_decode

        async def prepare():
            return await asyncio.wait_for(
                processor.prepare_media_artifacts(
                    [b"a", b"slow"], content_hashes=["sha256:" + "0" * 64, None]
                ),
                timeout=5,
            )

        try:
            with self.assertRaisesRegex(
                ValueError, "content hash mismatch for media_data\\[0\\]"
            ):
                asyncio.run(prepare())
        finally:
            release.set()
            processor.close()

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

    def test_concurrent_populate_before_probe_lookup_is_a_hit_not_evicted(self):
        """probe lookup must not pop a key outside the atomic lookup-or-claim
        lock, so a concurrent insert is served as a hit rather than evicted"""
        processor = _Processor()
        digest = snapshot_media(b"concurrent").content_digest
        key = processor._artifact_key(digest, b"concurrent")
        cached = _Artifact(digest, key, 42, b"concurrent")
        pop_calls = []
        orig_pop = processor.mm_preprocess_cache.pop
        orig_snapshot = processor.snapshot_media_source

        def tracked_pop(k):
            pop_calls.append(k)
            return orig_pop(k)

        def snapshot_and_populate(source, modality):
            snap = orig_snapshot(source, modality)
            processor.mm_preprocess_cache.put(key, cached)
            return snap

        processor.mm_preprocess_cache.pop = tracked_pop
        processor.snapshot_media_source = snapshot_and_populate
        try:
            artifacts = asyncio.run(processor.prepare_media_artifacts([b"concurrent"]))
            self.assertEqual(artifacts, [cached])
            self.assertEqual(processor.batches, [])
            self.assertIn(key, processor.mm_preprocess_cache)

            # cold miss also goes through atomic lookup_or_claim_many without pop()
            processor.snapshot_media_source = orig_snapshot
            asyncio.run(processor.prepare_media_artifacts([b"cold-no-pop"]))
            self.assertEqual(pop_calls, [])
        finally:
            processor.close()

    def test_featureless_entry_eviction_verifies_hash_and_keeps_reuse_admission(self):
        """replacing a featureless entry with a full artifact verifies the
        feature hash and retains the recomputed entry under reuse admission"""
        processor = _Processor()
        processor.mm_preprocess_cache = MultimodalPreprocessCache(1024 * 1024)
        digest = snapshot_media(b"img").content_digest
        key = processor._artifact_key(digest, b"img")
        expected_hash = int(digest[-16:], 16)
        featureless = _Artifact(digest, key, expected_hash, None)
        processor.mm_preprocess_cache.put(key, featureless)
        try:
            artifacts = asyncio.run(
                processor.prepare_media_artifacts(
                    [b"img"], featureless_hit_mask=[False]
                )
            )
            self.assertEqual(artifacts[0].feature, b"img")
            # retained even on first request because the featureless entry was seen
            self.assertIs(processor.mm_preprocess_cache.get(key), artifacts[0])

            # mismatched feature hash against a cached featureless entry raises
            bad = _Artifact(digest, key, expected_hash + 1, None)
            processor.mm_preprocess_cache.put(key, bad)
            with self.assertRaisesRegex(RuntimeError, "feature hash changed"):
                asyncio.run(
                    processor.prepare_media_artifacts(
                        [b"img"], featureless_hit_mask=[False]
                    )
                )
        finally:
            processor.close()

    def test_partial_submit_failure_releases_already_claimed_misses(self):
        """if io_executor.submit fails mid-request, claims already taken by
        earlier probes must be released so later requests never hang"""
        processor = _Processor()
        claimed_first = threading.Event()
        release_decode = threading.Event()
        orig_decode = processor.decode_media_snapshot
        orig_submit = processor.io_executor.submit
        submit_calls = 0

        def decode_and_signal(snapshot, modality):
            claimed_first.set()
            release_decode.wait(5)
            return orig_decode(snapshot, modality)

        def fail_second_submit(*args, **kwargs):
            nonlocal submit_calls
            submit_calls += 1
            if submit_calls == 2:
                self.assertTrue(claimed_first.wait(5))
                raise RuntimeError("cannot start worker thread")
            return orig_submit(*args, **kwargs)

        processor.decode_media_snapshot = decode_and_signal
        processor.io_executor.submit = fail_second_submit
        try:
            with self.assertRaisesRegex(RuntimeError, "cannot start worker thread"):
                asyncio.run(processor.prepare_media_artifacts([b"a", b"b"]))
            release_decode.set()
            self.assertEqual(processor.mm_preprocess_cache.stats()["inflight"], 0)

            processor.io_executor.submit = orig_submit
            processor.decode_media_snapshot = orig_decode
            artifacts = asyncio.run(
                asyncio.wait_for(processor.prepare_media_artifacts([b"a"]), timeout=5)
            )
            self.assertEqual([a.feature for a in artifacts], [b"a"])
        finally:
            release_decode.set()
            processor.close()

    def test_abandoned_retries_preserve_per_key_generation_across_flush(self):
        """joining image A before clear() and image B after clear() must keep
        each key's abandoned generation when both owners abandon"""
        processor = _Processor()
        processor.mm_preprocess_cache = MultimodalPreprocessCache(
            1024 * 1024, admission="all"
        )
        cache = processor.mm_preprocess_cache
        key_a = processor._artifact_key(snapshot_media(b"a").content_digest, b"a")
        key_b = processor._artifact_key(snapshot_media(b"b").content_digest, b"b")
        a_joined = threading.Event()
        b_claimed = threading.Event()
        orig_snapshot = processor.snapshot_media_source

        # Owner 1 claims A in generation 0.
        (owner_a,) = cache.lookup_or_claim_many([key_a])
        owner_b_holder = []

        def ordered_snapshot(source, modality):
            if source == b"b":
                self.assertTrue(a_joined.wait(5))
                self.assertTrue(b_claimed.wait(5))
            return orig_snapshot(source, modality)

        orig_lookup = cache.lookup_or_claim_many

        def hooked_lookup(keys, **kwargs):
            res = orig_lookup(keys, **kwargs)
            if keys == [key_a] and not res[0].should_compute:
                # Flush after the waiter joined A (gen 0), then claim B in gen 1.
                cache.clear()
                (owner_b,) = orig_lookup([key_b])
                owner_b_holder.append(owner_b)
                b_claimed.set()
                a_joined.set()
            elif keys == [key_b] and not res[0].should_compute:
                # Both owners abandon after the waiter joined both claims.
                cache.abandon_miss(owner_a)
                cache.abandon_miss(owner_b_holder[0])
            return res

        processor.snapshot_media_source = ordered_snapshot
        cache.lookup_or_claim_many = hooked_lookup
        try:
            artifacts = asyncio.run(
                asyncio.wait_for(
                    processor.prepare_media_artifacts([b"a", b"b"]), timeout=5
                )
            )
            self.assertEqual([a.feature for a in artifacts], [b"a", b"b"])
            # Pre-flush A must not repopulate generation 1; post-flush B stays cached.
            self.assertNotIn(key_a, cache)
            self.assertIn(key_b, cache)
        finally:
            a_joined.set()
            b_claimed.set()
            processor.close()

    def test_pre_flush_probe_does_not_restore_cleared_admission_history(self):
        """a probe that claimed an image before clear() must not write into
        the post-flush reuse admission table after resuming"""
        processor = _Processor()
        processor.mm_preprocess_cache = MultimodalPreprocessCache(
            1024 * 1024, admission="reuse"
        )
        cache = processor.mm_preprocess_cache
        in_decode = threading.Event()
        resume_decode = threading.Event()
        orig_decode = processor.decode_media_snapshot

        def slow_first_decode(snapshot, modality):
            if snapshot.data == b"a" and not in_decode.is_set():
                in_decode.set()
                resume_decode.wait(5)
            return orig_decode(snapshot, modality)

        processor.decode_media_snapshot = slow_first_decode

        async def run():
            pre_flush = asyncio.create_task(processor.prepare_media_artifacts([b"a"]))
            await asyncio.to_thread(in_decode.wait, 5)
            cache.clear()
            resume_decode.set()
            await pre_flush

            self.assertEqual(cache.stats()["seen"], 0)
            # First post-flush request with [a, fresh] must treat both as unseen.
            await processor.prepare_media_artifacts([b"a", b"fresh"])
            self.assertEqual(len(cache), 0)

        try:
            asyncio.run(run())
        finally:
            resume_decode.set()
            processor.close()


if __name__ == "__main__":
    unittest.main()
