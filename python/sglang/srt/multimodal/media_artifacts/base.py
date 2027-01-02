"""Shared contracts and coordination for reusable multimodal artifacts.

A media artifact is the model-specific, prompt-independent state produced from
one media input. It keeps the metadata needed to rebuild a request (for example,
image size, token count, and encoder grid) and, when cacheable on CPU, the
processor feature itself. Prompt tokens and offsets are deliberately excluded.

The artifact connects the media preprocessor to request composition::

    raw media -> identity/cache lookup -> MediaArtifact
      cache miss: MediaArtifactInput -> prepare_artifact_batch()
      cache hit:  reuse the stored artifact
    MediaArtifact + current prompt -> MultimodalDataItem -> encoder/ViT

The current request uses the full artifact returned by preprocessing. The
preprocess cache stores ``artifact.cache_value()``, which may omit a CUDA feature
and retain only reusable metadata. Such a featureless artifact is usable only
when the downstream embedding cache already contains the encoded feature.

An artifact is therefore the logical preprocess-cache item. It is not the raw
media, a prompt-specific ``MultimodalDataItem``, or a ViT embedding-cache entry.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import msgspec
import numpy as np
import torch
from PIL import Image

from sglang.srt.multimodal.cache import (
    CacheLookup,
    CacheMiss,
    MediaSnapshot,
    MissAbandoned,
    build_artifact_key,
    media_preprocess_kwargs,
    parse_content_hash,
    snapshot_media,
)
from sglang.srt.multimodal.cache.identity import (
    fast_uncached_media_identity,
    read_media_bytes,
    should_use_batch_only_media_identity,
)
from sglang.srt.multimodal.cache.preprocess_cache import (
    VIDEO_CACHE_MAX_ENTRY_FRACTION,
)
from sglang.srt.multimodal.media_budget import (
    admit_image_pixels,
    decoding_admitted_image_pixels,
    decoding_admitted_media,
    get_image_pixel_budget,
    wait_for_all,
    worker_result,
)
from sglang.srt.multimodal.media_errors import media_load_error
from sglang.srt.multimodal.media_io import (
    CLIENT_MEDIA_EXCEPTIONS,
    ImageData,
    image_size_from_header,
    is_jpeg_with_cuda,
    load_image,
    load_video,
    smart_to_rgb,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import (
    _close_video_decoder,
    attach_task_to_active_gpu_mm_slot,
)
from sglang.srt.utils import video_decoder

# Arbitrary; each retry needs a new owner whose other input fails too. After
# these, a request computes what is left itself.
_MISS_CLAIM_ATTEMPTS = 3


@runtime_checkable
class MediaArtifact(Protocol):
    """Common contract implemented by each model's preprocess artifact.

    ``content_digest`` identifies the media contents. ``artifact_key`` also
    includes every preprocessing choice that can change the artifact.
    ``feature_hash`` carries a full-width server-computed fingerprint, not a
    caller-provided hint or a truncated embedding-cache key.
    """

    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Any

    @property
    def has_feature(self) -> bool: ...

    def cache_value(self) -> Optional[MediaArtifact]:
        """Return a cache-safe representation, or None for a transient result."""
        ...

    def cache_size_items(self) -> Sequence[Any]:
        """Return owned values counted against the preprocess-cache budget."""
        ...


@dataclass(frozen=True)
class MediaArtifactInput:
    """One decoded raw multimodal input that missed the preprocess cache.

    The shared cache layer has already validated its content digest, derived
    its artifact key, and claimed the cache miss. The model-specific artifact
    builder preprocesses ``media`` into a reusable ``MediaArtifact`` without
    loading or hashing the source again. This object is a transient handoff;
    it is not itself stored in the cache.
    """

    # hash of the media content
    content_digest: str
    # cache key containing the processor fingerprint, preprocess kwargs, media content
    artifact_key: str
    modality: Modality
    # the original media input that has been loaded and decoded (e.g., PIL.Image)
    media: Any
    # The cache keeps this artifact's cache_value(). An adapter that keeps the
    # request's feature on the GPU makes the host copy the cache needs only then.
    retain: bool = False
    # optional fast CPU BLAKE3 digest for in-batch ViT dedup when all caches are off
    uncached_identity: Optional[bytes] = None
    # true only when artifact_key commits to a server-verified content_digest
    artifact_key_binds_content: bool = False


class _MediaProbe(msgspec.Struct, frozen=True):
    """One input after its io job: a hit, a claim to wait on, or a claimed miss.

    A claimed miss carries its decoded media. ``previous`` is a featureless
    entry the probe removed, kept to check the recomputed feature hash.
    """

    snapshot: MediaSnapshot
    key: str
    result: Any
    media: Any = None
    previous: Any = None
    seen_before: bool = False

    @property
    def hit(self) -> bool:
        return isinstance(self.result, CacheLookup)

    @property
    def owns_claim(self) -> bool:
        return isinstance(self.result, CacheMiss) and self.result.should_compute


class _ClaimedMiss(msgspec.Struct, frozen=True):
    """A miss this request computes; ``media`` is None until decoded."""

    miss: Any
    snapshot: MediaSnapshot
    media: Any = None
    previous: Any = None
    retain: bool = False


def _cancel_and_close_media(future: Future, extract: Any = lambda value: value) -> None:
    """cancel an io future or close its decoded video if it completes late"""
    if future.cancel():
        return

    def _on_done(done: Future) -> None:
        if not done.cancelled() and done.exception() is None:
            _close_video_decoder(extract(done.result()))

    future.add_done_callback(_on_done)


def _with_feature(artifact: MediaArtifact, feature: Any) -> MediaArtifact:
    if isinstance(artifact, msgspec.Struct):
        return msgspec.structs.replace(artifact, feature=feature)
    return dataclasses.replace(artifact, feature=feature)


class _RequestClaims:
    """The misses one request's probes claimed, released at once if it fails.

    A probe still decoding when another input fails must not hold its claim
    until the decode ends: requests waiting on it claim the input again now.
    """

    def __init__(self, cache: Any):
        self._cache = cache
        self._lock = threading.Lock()
        self._claims: list[CacheMiss] = []
        self._released = False

    def add(self, miss: CacheMiss) -> bool:
        """Register a claim; False, with the claim abandoned, after a release."""
        with self._lock:
            if self._released:
                self._cache.abandon_miss(miss)
                return False
            self._claims.append(miss)
            return True

    def fail(self, miss: CacheMiss, error: BaseException) -> None:
        with self._lock:
            if not miss.future.done():
                self._cache.fail_miss(miss, error)

    def release(self) -> None:
        with self._lock:
            self._released = True
            for miss in self._claims:
                if not miss.future.done():
                    self._cache.abandon_miss(miss)


class MediaArtifactCacheMixin:
    """Turn media inputs into ordered artifacts, reusing cached work per item.

    The shared layer owns identity, cache lookup, single-flight, partial hits,
    and result ordering. A model adapter implements ``prepare_artifact_batch``
    and later composes the returned artifacts with the current prompt. Models
    can override snapshot/decode/key hooks for each modality without copying the
    cache algorithm. Every artifact-producing setting must be exposed through
    ``preprocess_fingerprint_payload``.
    """

    artifact_modality: Optional[Modality] = None
    uses_preprocess_cache = True
    artifact_option_defaults: Mapping[str, Any] = {"detail": "auto"}
    artifact_discard_alpha_channel: bool = True
    smart_rgb_conversion: bool = False
    apply_exif_orientation: bool = True
    # cap one cached video at half the budget so a giant clip cannot wipe live entries
    video_artifact_max_cache_fraction: float = VIDEO_CACHE_MAX_ENTRY_FRACTION

    def max_artifact_cache_bytes(self, modality: Modality) -> int:
        max_bytes = self.mm_preprocess_cache.max_size_bytes
        return (
            int(max_bytes * self.video_artifact_max_cache_fraction)
            if modality == Modality.VIDEO
            else max_bytes
        )

    def artifact_preprocess_kwargs(
        self, source: Any, modality: Modality
    ) -> Mapping[str, Any]:
        """Return request options that can change this media's artifact."""
        kwargs = media_preprocess_kwargs(source, defaults=self.artifact_option_defaults)
        if modality == Modality.VIDEO:
            if video_config := self.__dict__.get("video_config"):
                kwargs["video_config"] = dict(video_config)
            kwargs["video_backend"] = video_decoder._BACKEND
        return kwargs

    def _resolve_artifact_modality(self, modality: Optional[Modality]) -> Modality:
        modality = modality or self.artifact_modality
        if modality is None:
            raise RuntimeError("A modality is required for artifact caching")
        return modality

    def _artifact_key(
        self,
        content_digest: str,
        source: Any,
        *,
        modality: Optional[Modality] = None,
    ) -> str:
        """Identify one artifact by media content and all preprocess choices."""
        if self.processor_fingerprint is None:
            raise RuntimeError("Artifact caching requires a processor fingerprint")
        modality = self._resolve_artifact_modality(modality)
        return build_artifact_key(
            content_digest,
            modality=modality.name.lower(),
            processor_fingerprint=self.processor_fingerprint,
            preprocess_kwargs=self.artifact_preprocess_kwargs(source, modality),
        )

    def decode_media_snapshot(self, snapshot: MediaSnapshot, modality: Modality) -> Any:
        """Decode an immutable snapshot for the model adapter."""
        if modality == Modality.VIDEO:
            data = snapshot.data
            if isinstance(data, (torch.Tensor, list, tuple)):
                return data
            if isinstance(data, np.ndarray):
                return torch.from_numpy(data)
            device = (
                self._video_decode_device
                if self._video_decode_device is not None
                else self.video_preprocessing_device
            )
            use_gpu = bool(self.gpu_video_decode) and device != "cpu"
            try:
                with decoding_admitted_media(data):
                    return load_video(data, use_gpu=use_gpu)
            except CLIENT_MEDIA_EXCEPTIONS as e:
                raise ValueError(f"Could not decode video: {e}") from e
        if modality != Modality.IMAGE:
            raise NotImplementedError(
                f"{modality.name.lower()} artifact decoding requires a model adapter"
            )
        data = snapshot.data
        if isinstance(data, torch.Tensor):
            return data
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        try:
            # Lazy PIL pixels were admitted before snapshot/copy.
            pixel_admission = (
                decoding_admitted_image_pixels(data)
                if isinstance(data, Image.Image)
                else nullcontext()
            )
            with decoding_admitted_media(data), pixel_admission:
                image, _ = load_image(
                    data,
                    self.gpu_image_decode,
                    apply_exif_orientation=self.apply_exif_orientation,
                )
            if isinstance(image, Image.Image):
                image.load()
        except CLIENT_MEDIA_EXCEPTIONS as e:
            raise ValueError(f"Could not load image: {e}") from e
        return self._ensure_rgb_image(image)

    def _ensure_rgb_image(self, image: Any) -> Any:
        """Match the default legacy loader RGB conversion before processing."""
        if not self.artifact_discard_alpha_channel or not isinstance(
            image, Image.Image
        ):
            return image
        if self.smart_rgb_conversion:
            return smart_to_rgb(image)
        if image.mode == "RGB":
            return image
        return image.convert("RGB")

    def snapshot_media_source(self, source: Any, modality: Modality) -> MediaSnapshot:
        """Capture immutable media content before decode and preprocessing.

        The shared implementation covers images and videos. Audio adapters can
        override this hook without changing the cache coordinator.
        """
        if modality not in (Modality.IMAGE, Modality.VIDEO):
            raise NotImplementedError(
                f"{modality.name.lower()} artifact identity requires a model adapter"
            )
        admission_source = source
        if isinstance(source, Mapping) and "format" not in source:
            if "url" in source:
                admission_source = source["url"]
            elif "image" in source:
                admission_source = source["image"]
        if isinstance(admission_source, Image.Image):
            # Lazy PIL inputs can allocate their pixels during snapshot/copy.
            admit_image_pixels(admission_source.size)
        return snapshot_media(
            source,
            modality=modality,
            apply_exif_orientation=self.apply_exif_orientation,
        )

    def _snapshot_media_with_image_size(
        self, source: Any, modality: Modality
    ) -> tuple[MediaSnapshot, Optional[tuple[int, int]]]:
        snapshot = self.snapshot_media_source(source, modality)
        if not isinstance(snapshot.data, bytes):
            return snapshot, None
        try:
            return snapshot, image_size_from_header(snapshot.data)
        except CLIENT_MEDIA_EXCEPTIONS as e:
            error, cause = media_load_error(ValueError, modality, source, e)
            raise error from cause

    def _decode_admitted_image_snapshot(self, snapshot, modality):
        with decoding_admitted_image_pixels(snapshot.data):
            return self.decode_media_snapshot(snapshot, modality)

    def prepare_artifact_batch(
        self, entries: Sequence[MediaArtifactInput]
    ) -> list[MediaArtifact]:
        """Preprocess raw multimodal inputs that missed the preprocess cache.

        Each entry is one unique, decoded cache miss. Implementations must
        return one reusable artifact (the preprocess-cache item) per entry, in
        the same order, while preserving its content digest and artifact key.
        The shared layer uses the artifact for the current request and stores
        ``artifact.cache_value()`` for reuse.
        """
        raise NotImplementedError

    def artifact_usable(
        self, artifact: MediaArtifact, *, allow_featureless: bool
    ) -> bool:
        """Whether this request can use an artifact that may omit its feature.

        A metadata-only artifact is valid only after the scheduler has confirmed
        that the corresponding encoder embedding is already cached.
        """
        return artifact.has_feature or allow_featureless

    @staticmethod
    def validate_artifact(artifact: MediaArtifact, entry: MediaArtifactInput) -> None:
        """Enforce identity invariants shared by every model adapter."""
        if artifact.content_digest != entry.content_digest:
            raise RuntimeError(
                "prepare_artifact_batch changed the media content digest"
            )
        if artifact.artifact_key != entry.artifact_key:
            raise RuntimeError("prepare_artifact_batch changed the media artifact key")
        if (
            isinstance(artifact.feature_hash, bool)
            or not isinstance(artifact.feature_hash, int)
            or artifact.feature_hash < 0
        ):
            raise RuntimeError(
                "Media artifact feature_hash must be a non-negative integer"
            )

    async def _run_preprocess_and_build_artifact_batch(
        self, entries: Sequence[MediaArtifactInput]
    ) -> list[MediaArtifact]:
        """Run model preprocessing locally or on the processor worker pool, return the artifact"""
        if self.mm_processor_executor is None:
            with self._inline_base_gpu_context():
                return self._prepare_artifacts(entries)
        return await self.mm_processor_executor.run(self._prepare_artifacts, entries)

    def _prepare_artifacts(
        self, entries: Sequence[MediaArtifactInput], *, processor: Any = None
    ) -> list[MediaArtifact]:
        """Preprocess misses; a retained artifact owns its feature storage.

        Copying here, in the call that preprocessed the batch, keeps the copy
        out of the event loop without another worker round trip.
        """
        if processor is None:
            artifacts = self.prepare_artifact_batch(entries)
        else:
            artifacts = self.prepare_artifact_batch(entries, processor=processor)
        if len(artifacts) != len(entries):
            raise RuntimeError(
                "prepare_artifact_batch must return one artifact per media input"
            )
        return [
            (
                _with_feature(artifact, artifact.feature.clone())
                if entry.retain
                and self._shares_larger_storage(artifact.feature, entry.modality)
                and artifact.cache_value() is artifact
                else artifact
            )
            for entry, artifact in zip(entries, artifacts)
        ]

    def _shares_larger_storage(
        self, feature: Any, modality: Modality = Modality.IMAGE
    ) -> bool:
        """Whether a retained CPU feature views a larger storage, such as its batch.

        The cache charges a tensor its whole storage and frees it only when no
        view is left, so a slice of a batch would cost and keep the whole batch.
        """
        return (
            isinstance(feature, torch.Tensor)
            and feature.device.type == "cpu"
            and feature.untyped_storage().nbytes() != feature.nbytes
            # The cache would refuse it, so the copy would only be thrown away.
            and feature.nbytes <= self.max_artifact_cache_bytes(modality)
        )

    async def _own_feature_storage(
        self, artifact: MediaArtifact, modality: Modality = Modality.IMAGE
    ) -> MediaArtifact:
        """Copy a retained feature the adapter's preprocessing did not copy."""
        if not self._shares_larger_storage(artifact.feature, modality):
            return artifact
        owned = await asyncio.wrap_future(
            self.io_executor.submit(artifact.feature.clone)
        )
        return _with_feature(artifact, owned)

    def _get_cached_artifact(
        self,
        key: str,
        content_digest: str,
        modality: Modality,
        *,
        allow_featureless: bool,
    ) -> Optional[MediaArtifact]:
        """Return a compatible cached artifact without recording a cold miss.

        Identity mismatches are corrupt entries and are evicted. A featureless
        entry that this request cannot use is left for the miss path, which
        removes it temporarily and verifies the recomputed feature hash.
        """
        artifact = self.mm_preprocess_cache.get_if_present(
            key,
            lambda value: (
                isinstance(value, MediaArtifact)
                and value.artifact_key == key
                and value.content_digest == content_digest
            ),
            evict_on_reject=True,
        )
        if artifact is not None:
            self.validate_artifact(
                artifact,
                MediaArtifactInput(content_digest, key, modality, None),
            )
            if not self.artifact_usable(artifact, allow_featureless=allow_featureless):
                return None
        return artifact

    def _snapshot_checked(
        self, *, index: int, source: Any, modality: Modality, caller_hash: Optional[str]
    ) -> MediaSnapshot:
        """Snapshot one input and check it against the caller's content hash."""
        snapshot = self.snapshot_media_source(source, modality)
        if caller_hash is not None and caller_hash != snapshot.content_digest:
            raise ValueError(
                f"content hash mismatch for media_data[{index}]: "
                f"expected {caller_hash}, got {snapshot.content_digest}"
            )
        return snapshot

    def _snapshot_and_decode(
        self, *, index: int, source: Any, modality: Modality, caller_hash: Optional[str]
    ) -> tuple[MediaSnapshot, Any]:
        """Snapshot, check and decode one input in a single worker call."""
        snapshot = self._snapshot_checked(
            index=index, source=source, modality=modality, caller_hash=caller_hash
        )
        return snapshot, self.decode_media_snapshot(snapshot, modality)

    def _parse_content_hashes(
        self,
        content_hashes: Optional[Sequence[Optional[str]]],
        media_count: int,
        modality: Modality,
    ) -> list[Optional[str]]:
        if content_hashes is None:
            return [None] * media_count
        if len(content_hashes) != media_count:
            raise ValueError(
                f"mm_content_hashes has {len(content_hashes)} entries for "
                f"{media_count} {modality.name.lower()} items"
            )
        return [parse_content_hash(value) for value in content_hashes]

    async def prepare_media_artifacts(
        self,
        media_data: Sequence[Any],
        *,
        content_hashes: Optional[Sequence[Optional[str]]] = None,
        featureless_hit_mask: Optional[Sequence[bool]] = None,
        modality: Optional[Modality] = None,
    ) -> list[MediaArtifact]:
        """Try resolving one preprocess-cache artifact for each processor input.

        Each media input is looked up independently, and results preserve the
        input order. A cache hit returns the stored artifact (the cache item).
        A miss costs one io worker call, which snapshots, looks up, claims and
        decodes the input, then one ``prepare_artifact_batch`` call for all of
        the request's misses; the cache retains what its admission policy
        admits. Duplicate and concurrent misses share the same work.

        This stage is prompt-independent. It does not create prompt tokens,
        offsets, or ``MultimodalDataItem`` objects; the model processor uses the
        returned artifacts to compose those request-specific values afterward.
        """
        modality = self._resolve_artifact_modality(modality)
        media_count = len(media_data)
        content_hashes = self._parse_content_hashes(
            content_hashes, media_count, modality
        )
        if featureless_hit_mask is None:
            featureless_hit_mask = [False] * media_count
        if len(featureless_hit_mask) != media_count:
            raise RuntimeError("featureless_hit_mask must align with media_data")
        cache = self.mm_preprocess_cache

        # keep per-input state aligned for duplicates and partial hits
        artifacts: list[Optional[MediaArtifact]] = [None] * media_count

        # 1. fast path: resolve trusted provided hash hits without reading media
        # e.g., an image could be submitted with a provided hash:
        # "image_url": {
        #    "url": "https://example.com/image.jpg",
        #    "content_hash": "sha256:<64-hex>"
        # }
        load_indices = []
        for index, (source, caller_hash, allow_featureless) in enumerate(
            zip(media_data, content_hashes, featureless_hit_mask)
        ):
            if self.trust_mm_content_hashes and caller_hash is not None:
                key = self._artifact_key(caller_hash, source, modality=modality)
                artifact = self._get_cached_artifact(
                    key,
                    caller_hash,
                    modality,
                    allow_featureless=allow_featureless,
                )
                if artifact is not None:
                    artifacts[index] = artifact
                    continue
            load_indices.append(index)

        # Each request pays for image misses before any shared cache claim.
        pixel_budget = get_image_pixel_budget() if modality == Modality.IMAGE else None
        admitted_snapshots = None
        if pixel_budget is not None:
            admitted_snapshots = await self._admit_image_pixels_before_claim(
                media_data,
                load_indices,
                content_hashes=content_hashes,
                featureless_hit_mask=featureless_hit_mask,
                modality=modality,
                pixel_budget=pixel_budget,
            )

        # 2. one io job per other input: snapshot, look up, claim, decode a claim
        probes = await self._probe_media_inputs(
            media_data,
            load_indices,
            content_hashes=content_hashes,
            featureless_hit_mask=featureless_hit_mask,
            modality=modality,
            snapshots=admitted_snapshots,
            pixel_admitted=admitted_snapshots is not None,
        )

        # 3. compute the misses this request claimed, retaining what is admitted
        request_seen_any = len(load_indices) < media_count or any(
            probe.hit or probe.seen_before for probe in probes.values()
        )
        claimed = []
        for index, probe in list(probes.items()):
            if probe.hit:
                artifacts[index] = probe.result.value
            elif probe.owns_claim:
                claimed.append(
                    _ClaimedMiss(
                        miss=probe.result,
                        snapshot=probe.snapshot,
                        media=probe.media,
                        previous=probe.previous,
                        retain=cache.admits(
                            seen_before=probe.seen_before,
                            request_seen_any=request_seen_any,
                        ),
                    )
                )
                # Drop the decoded media (potentially a CUDA tensor) from probes
                # now that claimed owns it; steps 4-5 only read probe metadata.
                if probe.media is not None:
                    probes[index] = msgspec.structs.replace(probe, media=None)
        probe = None
        resolved_by_key: dict[str, MediaArtifact] = {}
        if claimed:
            await self._compute_shared_misses(
                claimed,
                resolved_by_key,
                modality,
                pixel_admitted=admitted_snapshots is not None,
            )
            claimed.clear()

        # 4. wait for the claims other requests own
        await self._resolve_joined_claims(
            probes,
            featureless_hit_mask,
            resolved_by_key,
            modality,
            pixel_admitted=admitted_snapshots is not None,
        )

        # 5. restore the original processor-input order
        for index, artifact in enumerate(artifacts):
            if artifact is None:
                artifacts[index] = resolved_by_key[probes[index].key]
        if any(artifact is None for artifact in artifacts):
            raise RuntimeError("Artifact cache did not resolve every media item")
        return [artifact for artifact in artifacts if artifact is not None]

    async def _admit_image_pixels_before_claim(
        self,
        media_data: Sequence[Any],
        indices: Sequence[int],
        *,
        content_hashes: Sequence[Optional[str]],
        featureless_hit_mask: Sequence[bool],
        modality: Modality,
        pixel_budget: Any,
    ) -> dict[int, MediaSnapshot]:
        """Snapshot and charge image misses before any shared cache claim."""
        futures = {
            index: self.io_executor.submit(
                self._snapshot_media_with_image_size, media_data[index], modality
            )
            for index in indices
        }
        group = list(futures.values())
        try:
            await wait_for_all(group)
            for future in group:
                if future.done() and not future.cancelled() and future.exception():
                    future.result()
        except BaseException:
            for future in group:
                future.cancel()
            raise

        snapshots: dict[int, MediaSnapshot] = {}
        image_sizes: dict[int, tuple[int, int]] = {}
        admitted_indices: set[int] = set()
        keys: dict[int, str] = {}
        cached: dict[int, Optional[MediaArtifact]] = {}
        for index, future in futures.items():
            snapshot, image_size = await worker_result(future, group)
            caller_hash = content_hashes[index]
            if caller_hash is not None and caller_hash != snapshot.content_digest:
                raise ValueError(
                    f"content hash mismatch for media_data[{index}]: "
                    f"expected {caller_hash}, got {snapshot.content_digest}"
                )
            snapshots[index] = snapshot
            if isinstance(snapshot.data, Image.Image):
                admitted_indices.add(index)
            if image_size is not None:
                image_sizes[index] = image_size
            key = self._artifact_key(
                snapshot.content_digest, media_data[index], modality=modality
            )
            keys[index] = key
            cached[index] = self._get_cached_artifact(
                key,
                snapshot.content_digest,
                modality,
                allow_featureless=featureless_hit_mask[index],
            )

        first_index_by_key: dict[str, int] = {}
        for index in indices:
            if cached[index] is not None:
                continue
            first_index_by_key.setdefault(keys[index], index)
        for index in first_index_by_key.values():
            image_size = image_sizes.get(index)
            if image_size is not None and index not in admitted_indices:
                pixel_budget.charge(image_size)
        return snapshots

    async def _probe_media_inputs(
        self,
        media_data: Sequence[Any],
        indices: Sequence[int],
        *,
        content_hashes: Sequence[Optional[str]],
        featureless_hit_mask: Sequence[bool],
        modality: Modality,
        snapshots: Optional[Mapping[int, MediaSnapshot]] = None,
        pixel_admitted: bool = False,
    ) -> dict[int, _MediaProbe]:
        """Probe inputs in io workers; on a failure, report it without waiting.

        A request that fails or is cancelled here releases the claims its
        probes took, so requests waiting on them claim the inputs again.
        """
        claims = _RequestClaims(self.mm_preprocess_cache)
        futures: dict[int, Future[_MediaProbe]] = {}
        group: list[Future[_MediaProbe]] = []
        try:
            for index in indices:
                future = self.io_executor.submit(
                    self._probe_media,
                    index=index,
                    source=media_data[index],
                    modality=modality,
                    caller_hash=content_hashes[index],
                    allow_featureless=featureless_hit_mask[index],
                    claims=claims,
                    snapshot=None if snapshots is None else snapshots[index],
                    pixel_admitted=pixel_admitted,
                )
                futures[index] = future
                group.append(future)
            await wait_for_all(group)
            for future in group:
                if future.done() and not future.cancelled() and future.exception():
                    future.result()
            return {
                index: await worker_result(future, group)
                for index, future in futures.items()
            }
        except BaseException:
            for future in group:
                _cancel_and_close_media(future, lambda probe: probe.media)
            claims.release()
            raise

    def _probe_media(
        self,
        *,
        index: int,
        source: Any,
        modality: Modality,
        caller_hash: Optional[str],
        allow_featureless: bool,
        claims: _RequestClaims,
        snapshot: Optional[MediaSnapshot] = None,
        pixel_admitted: bool = False,
    ) -> _MediaProbe:
        """Snapshot one input, look it up, and claim and decode it on a miss.

        Runs in an io worker. Concurrent requests for one uncached input join
        the first claim, so it is decoded once. A decode failure reaches every
        request waiting on the claim.
        """
        if snapshot is None:
            snapshot = self._snapshot_checked(
                index=index, source=source, modality=modality, caller_hash=caller_hash
            )
        key = self._artifact_key(snapshot.content_digest, source, modality=modality)

        def _matches_identity(value: Any) -> bool:
            return (
                isinstance(value, MediaArtifact)
                and value.artifact_key == key
                and value.content_digest == snapshot.content_digest
            )

        # look up, validate usability, evict an unusable entry, record admission
        # history, and claim a miss under one lock so concurrent inserts and
        # flushes cannot race with stale pops or stale seen-key updates
        cache = self.mm_preprocess_cache
        (result,) = cache.lookup_or_claim_many(
            [key],
            predicate=lambda _, artifact: (
                _matches_identity(artifact)
                and self.artifact_usable(artifact, allow_featureless=allow_featureless)
            ),
            record_seen=True,
        )
        if isinstance(result, CacheLookup):
            self.validate_artifact(
                result.value,
                MediaArtifactInput(snapshot.content_digest, key, modality, None),
            )
            return _MediaProbe(snapshot=snapshot, key=key, result=result)

        claimed = isinstance(result, CacheMiss) and result.should_compute
        registered = claimed and claims.add(result)
        previous = (
            result.evicted
            if result.evicted is not None and _matches_identity(result.evicted)
            else None
        )
        # a featureless entry was admitted before, so its full form stays too
        seen_before = result.seen_before or previous is not None
        media = None
        if registered:
            try:
                if previous is not None:
                    self.validate_artifact(
                        previous,
                        MediaArtifactInput(
                            snapshot.content_digest, key, modality, None
                        ),
                    )
                decode = (
                    self._decode_admitted_image_snapshot
                    if pixel_admitted
                    else self.decode_media_snapshot
                )
                media = decode(snapshot, modality)
            except BaseException as error:
                claims.fail(result, error)
                raise
        return _MediaProbe(
            snapshot=snapshot,
            key=key,
            result=result,
            media=media,
            previous=previous,
            seen_before=seen_before,
        )

    async def _resolve_joined_claims(
        self,
        probes: Mapping[int, _MediaProbe],
        featureless_hit_mask: Sequence[bool],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
        pixel_admitted: bool = False,
    ) -> None:
        """Wait for claims other requests own, and claim again those abandoned."""
        joined = {
            probe.key: probe.result
            for probe in probes.values()
            if not probe.hit and not probe.owns_claim
        }
        pending_generations = await self._wait_for_claims(joined, resolved_by_key)
        if not pending_generations:
            return
        probes_by_key = {probe.key: probe for probe in probes.values()}
        # A full artifact serves every repeat of a key; a featureless one only
        # those that all allow it.
        featureless_by_key: dict[str, bool] = {}
        for index, probe in probes.items():
            featureless_by_key[probe.key] = featureless_by_key.get(
                probe.key, True
            ) and bool(featureless_hit_mask[index])
        for attempt in range(1, _MISS_CLAIM_ATTEMPTS + 1):
            if not pending_generations:
                break
            pending_generations = await self._claim_and_resolve_misses(
                pending_generations,
                join=attempt < _MISS_CLAIM_ATTEMPTS,
                probes_by_key=probes_by_key,
                featureless_by_key=featureless_by_key,
                resolved_by_key=resolved_by_key,
                modality=modality,
                pixel_admitted=pixel_admitted,
            )

    async def _wait_for_claims(
        self,
        claims: Mapping[str, CacheMiss[str, MediaArtifact]],
        resolved_by_key: dict[str, MediaArtifact],
    ) -> dict[str, int]:
        """Wait for claims other requests own.

        Returns each abandoned key mapped to the cache generation of its claim.
        """
        abandoned_generations: dict[str, int] = {}
        for key, miss in claims.items():
            try:
                resolved_by_key[key] = await self.mm_preprocess_cache.wait_for_miss(
                    miss
                )
            except MissAbandoned:
                abandoned_generations[key] = miss.generation
        return abandoned_generations

    async def _claim_and_resolve_misses(
        self,
        abandoned_generations: Mapping[str, int],
        *,
        join: bool,
        probes_by_key: Mapping[str, _MediaProbe],
        featureless_by_key: Mapping[str, bool],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
        pixel_admitted: bool = False,
    ) -> dict[str, int]:
        """Claim again the misses another request abandoned, and resolve them.

        Keys are grouped by their abandoned generation so a flush between two
        joined claims still blocks only the pre-flush key from repopulating the
        cache. With ``join=False`` this request computes every miss itself.
        """
        cache = self.mm_preprocess_cache
        keys_by_generation: dict[int, list[str]] = {}
        for key, generation in abandoned_generations.items():
            keys_by_generation.setdefault(generation, []).append(key)

        claimed = []
        joined = {}
        for generation, gen_keys in keys_by_generation.items():
            cache_results = cache.lookup_or_claim_many(
                gen_keys,
                predicate=lambda key, artifact: self.artifact_usable(
                    artifact, allow_featureless=featureless_by_key[key]
                ),
                abandoned_generation=generation,
                join=join,
            )
            for key, result in zip(gen_keys, cache_results):
                if isinstance(result, CacheLookup):
                    resolved_by_key[key] = result.value
                elif result.should_compute:
                    claimed.append(
                        _ClaimedMiss(
                            miss=result,
                            snapshot=probes_by_key[key].snapshot,
                            retain=cache.admits(
                                seen_before=True, request_seen_any=True
                            ),
                        )
                    )
                else:
                    joined[key] = result
        if claimed:
            await self._compute_shared_misses(
                claimed, resolved_by_key, modality, pixel_admitted=pixel_admitted
            )
        return await self._wait_for_claims(joined, resolved_by_key)

    async def _compute_shared_misses(
        self,
        claimed: list[_ClaimedMiss],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
        pixel_admitted: bool = False,
    ) -> None:
        task = self.mm_preprocess_cache.create_background_task(
            self._compute_cache_misses(
                claimed, resolved_by_key, modality, pixel_admitted=pixel_admitted
            )
        )
        # Keep the caller's GPU request slot occupied until this shielded task
        # finishes even if the owner request is cancelled mid-preprocessing.
        attach_task_to_active_gpu_mm_slot(task)
        # shared work outlives cancellation of this request
        await asyncio.shield(task)

    @staticmethod
    def _unwrap_image_source(source: Any) -> Any:
        data = source
        if isinstance(data, ImageData):
            data = data.url
        elif isinstance(data, Mapping) and "format" not in data:
            if "url" in data:
                data = data["url"]
            elif "image" in data:
                data = data["image"]
        return data

    def _is_in_memory_gpu_jpeg(self, source: Any) -> bool:
        data = self._unwrap_image_source(source)
        return isinstance(data, bytes) and is_jpeg_with_cuda(
            data, self.gpu_image_decode
        )

    def _uncached_image_artifact_key(self, source: Any, modality: Modality) -> str:
        if self.processor_fingerprint is None:
            raise RuntimeError("Artifact caching requires a processor fingerprint")
        preprocess_kwargs = self.artifact_preprocess_kwargs(source, modality)
        if not preprocess_kwargs:
            return self.processor_fingerprint
        return self._artifact_key("sha256:" + "0" * 64, source, modality=modality)

    def _inline_base_gpu_context(self):
        # cooperative lookup reaches BaseMultimodalProcessor._on_base_gpu without
        # shadowing it in MRO, while standalone mixin tests fall back to nullcontext
        if "_on_base_gpu" in self.__dict__:
            return self.__dict__["_on_base_gpu"]()
        for cls in type(self).__mro__:
            on_base_gpu = cls.__dict__.get("_on_base_gpu")
            if on_base_gpu is not None:
                return on_base_gpu(self)
        return nullcontext()

    def _decode_media_without_snapshot(self, source: Any, modality: Modality) -> Any:
        """Decode one image directly when no content snapshot or hash check is needed."""
        if modality != Modality.IMAGE:
            raise NotImplementedError(
                f"{modality.name.lower()} artifact decoding requires a model adapter"
            )
        data = self._unwrap_image_source(source)
        if isinstance(data, torch.Tensor):
            return data
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        try:
            if isinstance(data, str):
                # reuse snapshot path resolution (including relative paths like images/page.jpg)
                # without hashing raw bytes or charging media_budget twice
                payload = read_media_bytes(data)
                with decoding_admitted_media(payload):
                    image, _ = load_image(
                        payload,
                        self.gpu_image_decode,
                        apply_exif_orientation=self.apply_exif_orientation,
                    )
            else:
                image, _ = load_image(
                    data,
                    self.gpu_image_decode,
                    apply_exif_orientation=self.apply_exif_orientation,
                )
            if isinstance(image, Image.Image):
                image.load()
        except CLIENT_MEDIA_EXCEPTIONS as e:
            raise ValueError(f"Could not load image: {e}") from e
        return self._ensure_rgb_image(image)

    @staticmethod
    def _decoded_media_backend(media: Any) -> str:
        # distinguish GPU decode (e.g. torchcodec/nvJPEG) from PIL fallback since
        # chroma upsampling differences can change decoded pixels for the same JPEG
        if isinstance(media, torch.Tensor) and media.device.type != "cpu":
            return "gpu"
        if isinstance(media, Image.Image):
            return "pil"
        return "cpu"

    def _decode_media_and_identity_without_snapshot(
        self,
        source: Any,
        modality: Modality,
        *,
        artifact_key: str,
        compute_identity: bool,
    ) -> tuple[Any, Optional[bytes]]:
        """Decode one image and optionally compute a fast CPU BLAKE3 in-batch identity."""
        data = self._unwrap_image_source(source)
        if isinstance(data, str):
            try:
                payload = read_media_bytes(data)
            except CLIENT_MEDIA_EXCEPTIONS as e:
                raise ValueError(f"Could not load image: {e}") from e
            with decoding_admitted_media(payload):
                media = self._decode_media_without_snapshot(payload, modality)
            identity = (
                fast_uncached_media_identity(
                    payload,
                    artifact_key=artifact_key,
                    decode_backend=self._decoded_media_backend(media),
                )
                if compute_identity
                else None
            )
            return media, identity

        media = self._decode_media_without_snapshot(source, modality)
        if not compute_identity:
            return media, None
        backend = self._decoded_media_backend(media)
        if isinstance(data, bytes):
            return media, fast_uncached_media_identity(
                data,
                artifact_key=artifact_key,
                decode_backend=backend,
            )
        return media, fast_uncached_media_identity(
            media,
            artifact_key=artifact_key,
            decode_backend=backend,
        )

    def _decode_and_prepare_artifact_batch(
        self,
        sources: Sequence[Any],
        artifact_keys: Sequence[str],
        modality: Modality,
        *,
        compute_identity: bool = False,
        **kwargs,
    ) -> list[MediaArtifact]:
        """Decode in-memory GPU JPEGs and preprocess them on one worker thread.

        Avoids multi-thread nvJPEG CUDA context contention and an extra
        executor/event-loop hop between decode and image preprocessing.
        """
        entries = []
        for source, artifact_key in zip(sources, artifact_keys):
            media, uncached_identity = self._decode_media_and_identity_without_snapshot(
                source,
                modality,
                artifact_key=artifact_key,
                compute_identity=compute_identity,
            )
            entries.append(
                MediaArtifactInput(
                    content_digest="",
                    artifact_key=artifact_key,
                    modality=modality,
                    media=media,
                    uncached_identity=uncached_identity,
                )
            )
        artifacts = self.prepare_artifact_batch(entries, **kwargs)
        if len(artifacts) != len(entries):
            raise RuntimeError(
                "prepare_artifact_batch must return one artifact per media input"
            )
        for artifact, entry in zip(artifacts, entries):
            self.validate_artifact(artifact, entry)
        return artifacts

    async def prepare_media_artifacts_without_cache(
        self,
        media_data: Sequence[Any],
        *,
        content_hashes: Optional[Sequence[Optional[str]]] = None,
        modality: Optional[Modality] = None,
    ) -> list[MediaArtifact]:
        """Build request-local artifacts without cache lookup or retention."""
        modality = self._resolve_artifact_modality(modality)
        content_hashes = self._parse_content_hashes(
            content_hashes, len(media_data), modality
        )

        custom_hooks = (
            type(self).decode_media_snapshot
            is not MediaArtifactCacheMixin.decode_media_snapshot
            or type(self).snapshot_media_source
            is not MediaArtifactCacheMixin.snapshot_media_source
        )
        can_skip_snapshot = not custom_hooks and modality == Modality.IMAGE
        compute_uncached_identity = (
            can_skip_snapshot
            and should_use_batch_only_media_identity(preprocess_cache_enabled=False)
        )
        # skip raw-byte SHA-256 snapshotting when preprocess caching is off and no caller hash needs verification;
        # radix and embedding caches still hash preprocessed features with the processor config namespace
        needs_snapshot = [
            not can_skip_snapshot or caller_hash is not None
            for caller_hash in content_hashes
        ]
        if (
            can_skip_snapshot
            and media_data
            and not any(needs_snapshot)
            and all(self._is_in_memory_gpu_jpeg(source) for source in media_data)
        ):
            artifact_keys = [
                self._uncached_image_artifact_key(source, modality)
                for source in media_data
            ]
            if self.mm_processor_executor is None:
                with self._inline_base_gpu_context():
                    return self._decode_and_prepare_artifact_batch(
                        media_data,
                        artifact_keys,
                        modality,
                        compute_identity=compute_uncached_identity,
                    )
            return await self.mm_processor_executor.run(
                self._decode_and_prepare_artifact_batch,
                media_data,
                artifact_keys,
                modality,
                compute_identity=compute_uncached_identity,
            )

        uncached_keys = [
            (
                self._uncached_image_artifact_key(source, modality)
                if not snapshot_needed
                else ""
            )
            for source, snapshot_needed in zip(media_data, needs_snapshot)
        ]
        load_futures: list[Future] = []
        try:
            for index, (
                source,
                caller_hash,
                snapshot_needed,
                artifact_key,
            ) in enumerate(
                zip(media_data, content_hashes, needs_snapshot, uncached_keys)
            ):
                if snapshot_needed:
                    load_futures.append(
                        self.io_executor.submit(
                            self._snapshot_and_decode,
                            index=index,
                            source=source,
                            modality=modality,
                            caller_hash=caller_hash,
                        )
                    )
                else:
                    load_futures.append(
                        self.io_executor.submit(
                            self._decode_media_and_identity_without_snapshot,
                            source,
                            modality,
                            artifact_key=artifact_key,
                            compute_identity=compute_uncached_identity,
                        )
                    )
            await wait_for_all(load_futures)
        except BaseException:
            for future in load_futures:
                future.cancel()
            raise
        entries = []
        for source, snapshot_needed, uncached_key, future in zip(
            media_data, needs_snapshot, uncached_keys, load_futures
        ):
            if snapshot_needed:
                snapshot, media = await worker_result(future, load_futures)
                content_digest = snapshot.content_digest
                artifact_key_binds_content = not can_skip_snapshot
                artifact_key = (
                    self._uncached_image_artifact_key(source, modality)
                    if can_skip_snapshot
                    else self._artifact_key(content_digest, source, modality=modality)
                )
                uncached_identity = (
                    fast_uncached_media_identity(
                        snapshot.data if isinstance(snapshot.data, bytes) else media,
                        artifact_key=artifact_key,
                        decode_backend=self._decoded_media_backend(media),
                    )
                    if compute_uncached_identity
                    else None
                )
            else:
                media, uncached_identity = await worker_result(future, load_futures)
                content_digest = ""
                artifact_key = uncached_key
                artifact_key_binds_content = False
            entries.append(
                MediaArtifactInput(
                    content_digest=content_digest,
                    artifact_key=artifact_key,
                    modality=modality,
                    media=media,
                    uncached_identity=uncached_identity,
                    artifact_key_binds_content=artifact_key_binds_content,
                )
            )

        artifacts = await self._run_preprocess_and_build_artifact_batch(entries)
        if len(artifacts) != len(entries):
            raise RuntimeError(
                "prepare_artifact_batch must return one artifact per media input"
            )
        for artifact, entry in zip(artifacts, entries):
            self.validate_artifact(artifact, entry)
        return artifacts

    async def _compute_cache_misses(
        self,
        claimed: list[_ClaimedMiss],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
        pixel_admitted: bool = False,
    ) -> None:
        """Preprocess claimed misses as one batch, then wake concurrent waiters.

        The full artifact is returned to requests waiting on the miss. A
        possibly smaller ``artifact.cache_value()`` is retained in the bounded
        CPU cache when admitted. The two differ when a CUDA feature must not
        be cached. An input's own failure reaches its waiters. The other
        claims are abandoned, and their waiters claim them again.
        """
        decodes: list[Future] = []
        decoded_media: dict[str, Any] = {}
        entries: list[MediaArtifactInput] = []
        max_entry_bytes = self.max_artifact_cache_bytes(modality)
        # The key a failure at this point belongs to; None when it is unknown.
        failing_key: Optional[str] = None
        try:
            # 1. decode the claims taken again after an abandon; probes decoded
            # the others
            undecoded = [claim for claim in claimed if claim.media is None]
            decode = (
                self._decode_admitted_image_snapshot
                if pixel_admitted
                else self.decode_media_snapshot
            )
            decodes = [
                self.io_executor.submit(decode, claim.snapshot, modality)
                for claim in undecoded
            ]
            await wait_for_all(decodes)
            for claim, future in zip(undecoded, decodes):
                failing_key = claim.miss.key
                decoded_media[claim.miss.key] = await worker_result(future, decodes)
            entries = [
                MediaArtifactInput(
                    content_digest=claim.snapshot.content_digest,
                    artifact_key=claim.miss.key,
                    modality=modality,
                    media=(
                        claim.media
                        if claim.media is not None
                        else decoded_media[claim.miss.key]
                    ),
                    retain=claim.retain,
                    artifact_key_binds_content=True,
                )
                for claim in claimed
            ]

            # 2. preprocess all decoded misses as one model batch
            failing_key = claimed[0].miss.key if len(claimed) == 1 else None
            # Drop decoded media (potentially CUDA tensors) from claims and
            # decode futures immediately so only ``entries`` holds them during
            # preprocessing, then clear ``entries`` as soon as artifacts return.
            for idx, claim in enumerate(claimed):
                if claim.media is not None:
                    claimed[idx] = msgspec.structs.replace(claim, media=None)
            claim = None
            decoded_media.clear()
            decodes.clear()
            artifacts = await self._run_preprocess_and_build_artifact_batch(entries)
            for entry in entries:
                _close_video_decoder(entry.media)
            entries = [dataclasses.replace(entry, media=None) for entry in entries]
            if len(artifacts) != len(claimed):
                raise RuntimeError(
                    "prepare_artifact_batch must return one artifact per cache miss"
                )
            for claim, entry, artifact in zip(claimed, entries, artifacts):
                failing_key = claim.miss.key
                self.validate_artifact(artifact, entry)
                cache_value = artifact.cache_value() if claim.retain else None
                if cache_value is not None:
                    previous = claim.previous
                    if (
                        previous is not None
                        and previous.feature_hash != artifact.feature_hash
                    ):
                        raise RuntimeError(
                            "Cached media artifact feature hash changed for "
                            f"identical identity {claim.miss.key}"
                        )
                    self.validate_artifact(cache_value, entry)
                    owned_value = await self._own_feature_storage(cache_value, modality)
                    if cache_value is artifact:
                        artifact = owned_value
                    cache_value = owned_value
                # 3. return full artifacts and retain admitted cache-safe values;
                # a None cache value means a fallback used different
                # preprocessing, shared only with current waiters
                self.mm_preprocess_cache.complete_miss(
                    claim.miss,
                    artifact,
                    cache_value=cache_value,
                    retain=cache_value is not None,
                    max_entry_bytes=max_entry_bytes,
                )
                resolved_by_key[claim.miss.key] = artifact
        except BaseException as error:
            # Drop the decodes that have not started; close any late video decoder.
            for decode in decodes:
                _cancel_and_close_media(decode)
            for media in (
                *decoded_media.values(),
                *(entry.media for entry in entries),
                *(claim.media for claim in claimed),
            ):
                _close_video_decoder(media)
            for claim in claimed:
                if claim.miss.future.done():
                    continue
                # On shutdown (cancellation, exit), waiters must not start new work.
                if claim.miss.key == failing_key or not isinstance(error, Exception):
                    self.mm_preprocess_cache.fail_miss(claim.miss, error)
                else:
                    self.mm_preprocess_cache.abandon_miss(claim.miss)
            raise
