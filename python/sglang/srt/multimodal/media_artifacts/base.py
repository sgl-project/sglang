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
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Optional, Protocol, runtime_checkable

import msgspec
import numpy as np
import torch
from PIL import Image

from sglang.srt.managers.req_types import MultimodalDataItem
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
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.cache.identity import (
    fast_uncached_media_identity,
    next_uncached_identity,
    read_media_bytes,
    resolve_multimodal_item_hashes,
    should_skip_mm_content_hash,
    should_use_batch_only_media_identity,
)
from sglang.srt.multimodal.cache.preprocess_cache import (
    VIDEO_CACHE_MAX_ENTRY_FRACTION,
)
from sglang.srt.multimodal.media_budget import (
    decoding_admitted_media,
    wait_for_all,
    worker_result,
)
from sglang.srt.multimodal.media_io import (
    CLIENT_MEDIA_EXCEPTIONS,
    ImageData,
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
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.srt.utils import video_decoder

# Arbitrary; each retry needs a new owner whose other input fails too. After
# these, a request computes what is left itself.
_MISS_CLAIM_ATTEMPTS = 3

# request-scoped mm_content_hashes propagated from TokenizerManager to generic
# load_mm_data callers without widening every subclass's process_mm_data_async signature
_ACTIVE_MM_CONTENT_HASHES: ContextVar[Optional[Sequence[Optional[str]]]] = ContextVar(
    "sglang_active_mm_content_hashes", default=None
)


@contextmanager
def using_mm_content_hashes(
    content_hashes: Optional[Sequence[Optional[str]]],
):
    """Scope request-level mm_content_hashes for multimodal processing."""
    token = _ACTIVE_MM_CONTENT_HASHES.set(content_hashes)
    try:
        yield
    finally:
        _ACTIVE_MM_CONTENT_HASHES.reset(token)


def active_mm_content_hashes() -> Optional[Sequence[Optional[str]]]:
    return _ACTIVE_MM_CONTENT_HASHES.get()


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
    # per-item request options included in artifact_key (e.g. max_long_side_pixel)
    preprocess_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    # True when GPU JPEG decode fell back to CPU PIL for this miss
    decode_fallback: bool = False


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
    preprocess_kwargs: Mapping[str, Any] = msgspec.field(default_factory=dict)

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
    preprocess_kwargs: Mapping[str, Any] = msgspec.field(default_factory=dict)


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


class _MediaArtifactCacheCore:
    """Turn media inputs into ordered artifacts, reusing cached work per item.

    The shared layer owns identity, cache lookup, single-flight, partial hits,
    and result ordering. A model adapter implements ``prepare_artifact_batch``
    and later composes the returned artifacts with the current prompt. Models
    can override snapshot/decode/key hooks for each modality without copying the
    cache algorithm. Every artifact-producing setting must be exposed through
    ``preprocess_fingerprint_payload``.
    """

    artifact_modality: Optional[Modality] = None
    uses_preprocess_cache = False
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
        preprocess_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Identify one artifact by media content and all preprocess choices."""
        if self.processor_fingerprint is None:
            raise RuntimeError("Artifact caching requires a processor fingerprint")
        modality = self._resolve_artifact_modality(modality)
        if preprocess_kwargs is None:
            preprocess_kwargs = self.artifact_preprocess_kwargs(source, modality)
        return build_artifact_key(
            content_digest,
            modality=modality.name.lower(),
            processor_fingerprint=self.processor_fingerprint,
            preprocess_kwargs=preprocess_kwargs,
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
            with decoding_admitted_media(data):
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
        return snapshot_media(
            source,
            modality=modality,
            apply_exif_orientation=self.apply_exif_orientation,
        )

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

        # 2. one io job per other input: snapshot, look up, claim, decode a claim
        probes = await self._probe_media_inputs(
            media_data,
            load_indices,
            content_hashes=content_hashes,
            featureless_hit_mask=featureless_hit_mask,
            modality=modality,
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
                        preprocess_kwargs=probe.preprocess_kwargs,
                    )
                )
                # Drop the decoded media (potentially a CUDA tensor) from probes
                # now that claimed owns it; steps 4-5 only read probe metadata.
                if probe.media is not None:
                    probes[index] = msgspec.structs.replace(probe, media=None)
        probe = None
        resolved_by_key: dict[str, MediaArtifact] = {}
        if claimed:
            await self._compute_shared_misses(claimed, resolved_by_key, modality)
            claimed.clear()

        # 4. wait for the claims other requests own
        await self._resolve_joined_claims(
            probes, featureless_hit_mask, resolved_by_key, modality
        )

        # 5. restore the original processor-input order
        for index, artifact in enumerate(artifacts):
            if artifact is None:
                artifacts[index] = resolved_by_key[probes[index].key]
        if any(artifact is None for artifact in artifacts):
            raise RuntimeError("Artifact cache did not resolve every media item")
        return [artifact for artifact in artifacts if artifact is not None]

    async def _probe_media_inputs(
        self,
        media_data: Sequence[Any],
        indices: Sequence[int],
        *,
        content_hashes: Sequence[Optional[str]],
        featureless_hit_mask: Sequence[bool],
        modality: Modality,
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
    ) -> _MediaProbe:
        """Snapshot one input, look it up, and claim and decode it on a miss.

        Runs in an io worker. Concurrent requests for one uncached input join
        the first claim, so it is decoded once. A decode failure reaches every
        request waiting on the claim.
        """
        snapshot = self._snapshot_checked(
            index=index, source=source, modality=modality, caller_hash=caller_hash
        )
        preprocess_kwargs = self.artifact_preprocess_kwargs(source, modality)
        key = self._artifact_key(
            snapshot.content_digest,
            source,
            modality=modality,
            preprocess_kwargs=preprocess_kwargs,
        )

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
                media = self.decode_media_snapshot(snapshot, modality)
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
            preprocess_kwargs=preprocess_kwargs,
        )

    async def _resolve_joined_claims(
        self,
        probes: Mapping[int, _MediaProbe],
        featureless_hit_mask: Sequence[bool],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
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
                            preprocess_kwargs=probes_by_key[key].preprocess_kwargs,
                        )
                    )
                else:
                    joined[key] = result
        if claimed:
            await self._compute_shared_misses(claimed, resolved_by_key, modality)
        return await self._wait_for_claims(joined, resolved_by_key)

    def _can_compute_misses_inline(self, claimed: Sequence[_ClaimedMiss]) -> bool:
        """Whether claimed misses have no await points and can finish atomically inline."""
        cls = type(self)
        return (
            self.mm_processor_executor is None
            and all(claim.media is not None for claim in claimed)
            and all(
                getattr(cls, name) is getattr(_MediaArtifactCacheCore, name)
                and name not in self.__dict__
                for name in (
                    "_compute_cache_misses",
                    "_run_preprocess_and_build_artifact_batch",
                    "_own_feature_storage",
                )
            )
        )

    async def _compute_shared_misses(
        self,
        claimed: list[_ClaimedMiss],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
    ) -> None:
        if self._can_compute_misses_inline(claimed):
            self._compute_cache_misses_inline(claimed, resolved_by_key, modality)
            return
        task = self.mm_preprocess_cache.create_background_task(
            self._compute_cache_misses(claimed, resolved_by_key, modality)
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
            is not _MediaArtifactCacheCore.decode_media_snapshot
            or type(self).snapshot_media_source
            is not _MediaArtifactCacheCore.snapshot_media_source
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

    def _effective_gpu_image_decode(self) -> Any:
        if "gpu_image_decode" in self.__dict__:
            return self.__dict__["gpu_image_decode"]
        for cls in type(self).__mro__:
            if "gpu_image_decode" in cls.__dict__:
                return cls.__dict__["gpu_image_decode"]
        return False

    def _decoded_on_fallback_backend(
        self, snapshot: MediaSnapshot, media: Any, modality: Modality
    ) -> bool:
        return (
            modality == Modality.IMAGE
            and isinstance(snapshot.data, bytes)
            and is_jpeg_with_cuda(snapshot.data, self._effective_gpu_image_decode())
            and not (isinstance(media, torch.Tensor) and media.device.type != "cpu")
        )

    def _compute_cache_misses_inline(
        self,
        claimed: list[_ClaimedMiss],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
    ) -> None:
        """Complete already-decoded misses synchronously without event-loop yields."""
        failing_key: Optional[str] = claimed[0].miss.key if len(claimed) == 1 else None
        entries: list[MediaArtifactInput] = []
        max_entry_bytes = self.max_artifact_cache_bytes(modality)
        try:
            for idx, claim in enumerate(claimed):
                media = claim.media
                entries.append(
                    MediaArtifactInput(
                        claim.snapshot.content_digest,
                        claim.miss.key,
                        modality,
                        media,
                        retain=claim.retain,
                        artifact_key_binds_content=True,
                        preprocess_kwargs=claim.preprocess_kwargs,
                        decode_fallback=self._decoded_on_fallback_backend(
                            claim.snapshot, media, modality
                        ),
                    )
                )
                claimed[idx] = msgspec.structs.replace(claim, media=None)
            with self._inline_base_gpu_context():
                artifacts = self._prepare_artifacts(entries)
            for entry in entries:
                _close_video_decoder(entry.media)
            entries = [dataclasses.replace(e, media=None) for e in entries]
            for claim, entry, artifact in zip(claimed, entries, artifacts):
                failing_key = claim.miss.key
                self.validate_artifact(artifact, entry)
                cv = artifact.cache_value() if claim.retain else None
                if cv is not None:
                    if (
                        claim.previous is not None
                        and claim.previous.feature_hash != artifact.feature_hash
                    ):
                        raise RuntimeError(
                            "Cached media artifact feature hash changed for "
                            f"identical identity {claim.miss.key}"
                        )
                    self.validate_artifact(cv, entry)
                    if self._shares_larger_storage(cv.feature, modality):
                        owned = _with_feature(cv, cv.feature.clone())
                        artifact = owned if cv is artifact else artifact
                        cv = owned
                self.mm_preprocess_cache.complete_miss(
                    claim.miss,
                    artifact,
                    cache_value=cv,
                    retain=cv is not None,
                    max_entry_bytes=max_entry_bytes,
                )
                resolved_by_key[claim.miss.key] = artifact
        except BaseException as error:
            for media in (
                *(entry.media for entry in entries),
                *(claim.media for claim in claimed),
            ):
                _close_video_decoder(media)
            for claim in claimed:
                if not claim.miss.future.done():
                    if claim.miss.key == failing_key or not isinstance(
                        error, Exception
                    ):
                        self.mm_preprocess_cache.fail_miss(claim.miss, error)
                    else:
                        self.mm_preprocess_cache.abandon_miss(claim.miss)
            raise

    async def _compute_cache_misses(
        self,
        claimed: list[_ClaimedMiss],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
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
            decodes = [
                self.io_executor.submit(
                    self.decode_media_snapshot, claim.snapshot, modality
                )
                for claim in undecoded
            ]
            await wait_for_all(decodes)
            for claim, future in zip(undecoded, decodes):
                failing_key = claim.miss.key
                decoded_media[claim.miss.key] = await worker_result(future, decodes)
            entries = []
            for claim in claimed:
                media = (
                    claim.media
                    if claim.media is not None
                    else decoded_media[claim.miss.key]
                )
                entries.append(
                    MediaArtifactInput(
                        content_digest=claim.snapshot.content_digest,
                        artifact_key=claim.miss.key,
                        modality=modality,
                        media=media,
                        retain=claim.retain,
                        artifact_key_binds_content=True,
                        preprocess_kwargs=claim.preprocess_kwargs,
                        decode_fallback=self._decoded_on_fallback_backend(
                            claim.snapshot, media, modality
                        ),
                    )
                )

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


class MediaArtifactCacheMixin(_MediaArtifactCacheCore):
    """Explicit opt-in mixin for processors with custom artifact adapters."""

    uses_preprocess_cache = True


def _contains_non_cpu_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.device.type != "cpu"
    if isinstance(value, Mapping):
        return any(_contains_non_cpu_tensor(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_non_cpu_tensor(v) for v in value)
    return False


def detach_shared_cpu_tensor(value: Any, max_size_bytes: int) -> Any:
    """Clone CPU tensor views that share a larger batch storage.

    The preprocess cache charges each tensor its full underlying storage and
    retains that storage until every view is evicted, so retaining a slice of a
    batched tensor would charge and pin the whole batch.
    """
    if isinstance(value, torch.Tensor):
        if (
            value.device.type == "cpu"
            and value.untyped_storage().nbytes() != value.nbytes
            and value.nbytes <= max_size_bytes
        ):
            return value.clone()
        return value
    if isinstance(value, dict):
        return {
            k: detach_shared_cpu_tensor(v, max_size_bytes) for k, v in value.items()
        }
    if isinstance(value, list):
        return [detach_shared_cpu_tensor(v, max_size_bytes) for v in value]
    if isinstance(value, tuple):
        return tuple(detach_shared_cpu_tensor(v, max_size_bytes) for v in value)
    return value


def _copy_tensors_to_host(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return copy_to_host(value) if value.device.type != "cpu" else value
    if isinstance(value, dict):
        return {k: _copy_tensors_to_host(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_tensors_to_host(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_tensors_to_host(v) for v in value)
    return value


def _copy_metadata_containers(value: Any) -> Any:
    """Copy mutable containers so request-side mutation cannot touch cached state."""
    if isinstance(value, dict):
        return {k: _copy_metadata_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_metadata_containers(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_metadata_containers(v) for v in value)
    return value


@dataclass(frozen=True)
class ImageArtifactItem:
    """One ``MultimodalDataItem`` template belonging to a cached image artifact.

    Most VLMs produce one item per image. Tile-splitting models (such as Llama 4,
    Cohere2Vision, LFM2-VL, or Gemma 3 Pan-and-Scan) produce one item per tile.
    """

    feature: Optional[torch.Tensor]
    model_specific_data: dict[str, Any]
    num_offsets: int = 1
    # host copies created in the preprocessing worker only for retained GPU items
    cache_feature: Optional[torch.Tensor] = None
    cache_model_specific_data: Optional[dict[str, Any]] = None

    def cache_value(self) -> Optional[ImageArtifactItem]:
        feature = self.feature
        msd = self.model_specific_data
        if isinstance(feature, torch.Tensor) and feature.device.type != "cpu":
            if self.cache_feature is None:
                return None
            feature = self.cache_feature
        if self.cache_model_specific_data is not None:
            msd = self.cache_model_specific_data
        elif _contains_non_cpu_tensor(msd):
            return None
        if feature is self.feature and msd is self.model_specific_data:
            return self
        return replace(
            self,
            feature=feature,
            model_specific_data=msd,
            cache_feature=None,
            cache_model_specific_data=None,
        )

    def cache_size_items(self) -> tuple:
        return (self.feature, self.model_specific_data, self.num_offsets)


@dataclass(frozen=True)
class ImagePreprocessArtifact:
    """Prompt-independent preprocessed artifact for one image."""

    content_digest: str
    artifact_key: str
    # derived from artifact_key, which commits to raw bytes and all preprocess settings
    feature_hash: int
    feature: Optional[torch.Tensor]
    items: tuple[ImageArtifactItem, ...]
    replacement_text: Optional[str] = None
    num_image_tokens: Optional[int] = None
    replacement_token_ids: Optional[tuple[int, ...]] = None
    # False on GPU-OOM CPU fallback so a fallback result serves this request
    # without polluting a cache populated by the primary backend
    cacheable: bool = True

    @property
    def has_feature(self) -> bool:
        return bool(self.items) and all(item.feature is not None for item in self.items)

    def cache_value(self) -> Optional[ImagePreprocessArtifact]:
        if not self.cacheable:
            return None
        cached_items = []
        changed = False
        for item in self.items:
            cached = item.cache_value()
            if cached is None:
                return None
            changed |= cached is not item
            cached_items.append(cached)
        if not changed and not (
            isinstance(self.feature, torch.Tensor) and self.feature.device.type != "cpu"
        ):
            return self
        items_tuple = tuple(cached_items)
        return replace(
            self,
            feature=items_tuple[0].feature if items_tuple else None,
            items=items_tuple,
        )

    def cache_size_items(self) -> tuple:
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.replacement_text,
            self.num_image_tokens,
            self.replacement_token_ids,
            tuple(item.cache_size_items() for item in self.items),
        )

    def feature_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(
            item.feature
            for item in self.items
            if isinstance(item.feature, torch.Tensor)
        )

    def replace_feature_tensor(
        self, old_tensor: torch.Tensor, new_tensor: torch.Tensor
    ) -> ImagePreprocessArtifact:
        changed = False
        new_items = []
        for item in self.items:
            if item.feature is old_tensor:
                new_items.append(replace(item, feature=new_tensor))
                changed = True
            else:
                new_items.append(item)
        if not changed:
            return self
        items_tuple = tuple(new_items)
        return replace(
            self,
            feature=items_tuple[0].feature if items_tuple else None,
            items=items_tuple,
        )


def build_image_artifact(
    entry: MediaArtifactInput,
    items: Sequence[tuple[Optional[torch.Tensor], dict[str, Any], int]],
    *,
    max_cache_size_bytes: int,
    replacement_text: Optional[str] = None,
    num_image_tokens: Optional[int] = None,
    replacement_token_ids: Optional[tuple[int, ...]] = None,
    cacheable: bool = True,
) -> ImagePreprocessArtifact:
    """Package one image's preprocessed items into a cache-safe artifact.

    1. When ``entry.retain`` is True, detach any CPU slice views sharing a
       larger batch storage and stage host copies for CUDA features inside the
       preprocessing worker (never on the event loop).
    2. When ``entry.retain`` is False (for example 0%-hit under reuse
       admission), skip slice copies and D2H copies entirely.
    """
    effective_cacheable = cacheable and not entry.decode_fallback
    artifact_items: list[ImageArtifactItem] = []
    for feature, model_specific_data, num_offsets in items:
        cache_feature = None
        cache_msd = None
        msd = dict(model_specific_data)
        if entry.retain and effective_cacheable:
            if isinstance(feature, torch.Tensor) and feature.device.type != "cpu":
                cache_feature = detach_shared_cpu_tensor(
                    copy_to_host(feature), max_cache_size_bytes
                )
            else:
                feature = detach_shared_cpu_tensor(feature, max_cache_size_bytes)
            if _contains_non_cpu_tensor(msd):
                cache_msd = detach_shared_cpu_tensor(
                    _copy_tensors_to_host(msd), max_cache_size_bytes
                )
            else:
                msd = detach_shared_cpu_tensor(msd, max_cache_size_bytes)
        artifact_items.append(
            ImageArtifactItem(
                feature=feature,
                model_specific_data=msd,
                num_offsets=num_offsets,
                cache_feature=cache_feature,
                cache_model_specific_data=cache_msd,
            )
        )
    items_tuple = tuple(artifact_items)
    if effective_cacheable:
        # compute deterministically from the verified artifact key; per-request
        # SGLANG_MM_SKIP_COMPUTE_HASH handling happens in build_image_mm_items
        feature_hash = resolve_multimodal_item_hashes(
            [{"namespace": entry.artifact_key}], force_compute=True
        )[0]
    elif should_skip_mm_content_hash(preprocess_cache_enabled=True):
        # build_image_mm_items assigns a fresh identity anyway, so skip hashing
        # fallback tensors (avoids a per-image host sync for CUDA features)
        feature_hash = int.from_bytes(next_uncached_identity(), "big")
    else:
        # fallback decode/preprocess pixels may differ from the primary backend,
        # so hash the actual produced tensors and metadata into the item identity
        feature_hash = resolve_multimodal_item_hashes(
            [
                {
                    "modality": "image",
                    "namespace": entry.artifact_key,
                    "feature": [
                        (item.feature, item.model_specific_data) for item in items_tuple
                    ],
                }
            ],
            force_compute=True,
        )[0]
    return ImagePreprocessArtifact(
        content_digest=entry.content_digest,
        artifact_key=entry.artifact_key,
        feature_hash=feature_hash,
        feature=items_tuple[0].feature if items_tuple else None,
        items=items_tuple,
        replacement_text=replacement_text,
        num_image_tokens=num_image_tokens,
        replacement_token_ids=replacement_token_ids,
        cacheable=effective_cacheable,
    )


def _artifact_item_identity(
    feature_hash: int, item_index: int, total_items: int
) -> bytes:
    if total_items == 1:
        return feature_hash.to_bytes(32, "big")
    return structured_digest(("image-artifact-tile", feature_hash, item_index))


def _split_adjacent_bare_offsets(
    artifacts: Sequence[ImagePreprocessArtifact],
    all_offsets: Sequence[tuple[int, int]],
) -> Optional[list[tuple[int, int]]]:
    """Partition merged placeholder runs when bare image tokens are adjacent."""
    if not all(
        len(a.items) == 1
        and a.items[0].num_offsets == 1
        and a.num_image_tokens is not None
        and a.num_image_tokens > 0
        for a in artifacts
    ):
        return None
    split_offsets: list[tuple[int, int]] = []
    art_idx = 0
    for start, end in all_offsets:
        cursor = start
        while cursor <= end:
            if art_idx >= len(artifacts):
                return None
            count = artifacts[art_idx].num_image_tokens
            if cursor + count - 1 > end:
                return None
            split_offsets.append((cursor, cursor + count - 1))
            cursor += count
            art_idx += 1
    if art_idx != len(artifacts):
        return None
    return split_offsets


def build_image_mm_items(
    artifacts: Sequence[ImagePreprocessArtifact],
    all_offsets: Sequence[tuple[int, int]],
) -> list[MultimodalDataItem]:
    """Assemble request-owned ``MultimodalDataItem`` objects from artifacts.

    Every item gets a deterministic 32-byte identity derived from the artifact's
    ``feature_hash`` so scheduler ranks skip BLAKE3 pixel hashing.
    """
    expected_offsets = sum(
        item.num_offsets for artifact in artifacts for item in artifact.items
    )
    resolved_offsets: Sequence[tuple[int, int]] = all_offsets
    if len(resolved_offsets) < expected_offsets:
        split = _split_adjacent_bare_offsets(artifacts, resolved_offsets)
        if split is not None:
            resolved_offsets = split
    if len(resolved_offsets) != expected_offsets:
        raise ValueError(
            f"Image artifact offsets mismatch: prompt has {len(all_offsets)} "
            f"offset run(s) but artifacts expect {expected_offsets}"
        )

    mm_items: list[MultimodalDataItem] = []
    offset_cursor = 0
    skip_hash = should_skip_mm_content_hash(preprocess_cache_enabled=True)
    for artifact in artifacts:
        total_items = len(artifact.items)
        for item_index, template in enumerate(artifact.items):
            item_offsets = list(
                resolved_offsets[offset_cursor : offset_cursor + template.num_offsets]
            )
            offset_cursor += template.num_offsets
            mm_item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=template.feature,
                offsets=item_offsets,
                model_specific_data=_copy_metadata_containers(
                    template.model_specific_data
                ),
            )
            if skip_hash:
                mm_item.set_identity(next_uncached_identity())
            else:
                mm_item.set_identity(
                    _artifact_item_identity(
                        artifact.feature_hash, item_index, total_items
                    )
                )
            mm_items.append(mm_item)
    return mm_items
