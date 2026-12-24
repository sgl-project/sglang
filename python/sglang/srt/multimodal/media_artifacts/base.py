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
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np
import torch
from PIL import Image

from sglang.srt.environ import envs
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
from sglang.srt.multimodal.cache.identity import (
    fast_uncached_media_identity,
    read_media_bytes,
    resolve_multimodal_item_identity,
    should_use_batch_only_media_identity,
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
    smart_to_rgb,
)
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat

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
class TensorMediaArtifact:
    """Reusable tensor-backed media preprocessing artifact."""

    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Optional[torch.Tensor]
    model_specific_data: dict[str, Any]
    num_tokens: int

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self) -> TensorMediaArtifact:
        if self.feature is None or self.feature.device.type == "cpu":
            return self
        return replace(self, feature=None)

    def cache_size_items(self) -> tuple[Any, ...]:
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.feature,
            self.model_specific_data,
            self.num_tokens,
        )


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
    # normalized per-item request options (e.g., max_long_side_pixel)
    preprocess_kwargs: Mapping[str, Any] = field(default_factory=dict)
    # optional fast CPU BLAKE3 digest for in-batch ViT dedup when all caches are off
    uncached_identity: Optional[bytes] = None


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
    artifact_option_defaults: Mapping[str, Any] = {"detail": "auto"}
    artifact_discard_alpha_channel: bool = True
    smart_rgb_conversion: bool = False
    apply_exif_orientation: bool = True

    def artifact_preprocess_kwargs(
        self, source: Any, modality: Modality
    ) -> Mapping[str, Any]:
        """Return request options that can change this media's artifact.

        These options become part of the artifact key. Model adapters can
        override this hook when their request schema has additional knobs.
        """
        return media_preprocess_kwargs(source, defaults=self.artifact_option_defaults)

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
        """Decode an immutable snapshot for the model adapter.

        Image is the shared default. Future video/audio adapters must make their
        decode/sampling contract explicit by overriding this hook.
        """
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

        The shared implementation covers images. Video/audio adapters can add
        streaming or frame-sampling identities here without changing the cache
        coordinator.
        """
        if modality != Modality.IMAGE:
            raise NotImplementedError(
                f"{modality.name.lower()} artifact identity requires a model adapter"
            )
        return snapshot_media(source)

    def compute_media_identity(
        self,
        *,
        feature: Any,
        metadata: Optional[Mapping[str, Any]] = None,
        modality: Modality = Modality.IMAGE,
    ) -> int:
        """Compute the canonical 256-bit media identity matching uncached items."""
        identity = resolve_multimodal_item_identity(
            feature=feature,
            precomputed_embeddings=None,
            modality=modality.name,
            input_format=MultimodalInputFormat.NORMAL.name,
            metadata=metadata,
            namespace=self.processor_fingerprint,
        )
        return int.from_bytes(identity, "big")

    def build_tensor_artifact(
        self,
        entry: MediaArtifactInput,
        *,
        feature: torch.Tensor,
        metadata: dict[str, Any],
        num_tokens: int,
        modality: Modality = Modality.IMAGE,
    ) -> TensorMediaArtifact:
        """Construct a TensorMediaArtifact with canonical media identity."""
        feature_hash = self.compute_media_identity(
            feature=feature,
            metadata=metadata,
            modality=modality,
        )
        return TensorMediaArtifact(
            content_digest=entry.content_digest,
            artifact_key=entry.artifact_key,
            feature_hash=feature_hash,
            feature=feature,
            model_specific_data=metadata,
            num_tokens=num_tokens,
        )

    def build_mm_item(
        self,
        artifact: TensorMediaArtifact,
        *,
        offsets: list[tuple[int, int]],
        modality: Modality = Modality.IMAGE,
    ) -> MultimodalDataItem:
        """Materialize a request-owned MultimodalDataItem from a cached artifact."""
        item = MultimodalDataItem(
            modality=modality,
            feature=artifact.feature,
            offsets=offsets,
            model_specific_data=deepcopy(artifact.model_specific_data),
            processor_fingerprint=self.processor_fingerprint,
        )
        if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
            item.set_pad_value()
        else:
            item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
        return item

    def build_image_grid_artifacts(
        self,
        entries: Sequence[MediaArtifactInput],
        result: Mapping[str, Any],
        *,
        merge_size: int = 1,
        cast_feature: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> list[TensorMediaArtifact]:
        """Split batched pixel_values / image_grid_thw outputs into TensorMediaArtifacts."""
        features = result["pixel_values"]
        image_grid_thw = self._as_grid_batch(result["image_grid_thw"])
        if image_grid_thw is None or image_grid_thw.shape[0] != len(entries):
            got = 0 if image_grid_thw is None else image_grid_thw.shape[0]
            raise ValueError(
                f"Image processor grid count does not match entries: {got} != {len(entries)}"
            )
        feature_lengths = image_grid_thw.prod(dim=1).tolist()
        if sum(feature_lengths) != features.shape[0]:
            raise ValueError(
                "Image processor feature count does not match image grids: "
                f"{features.shape[0]} != {sum(feature_lengths)}"
            )
        merge_area = merge_size * merge_size
        artifacts: list[TensorMediaArtifact] = []
        for entry, part, grid in zip(
            entries, features.split(feature_lengths), image_grid_thw
        ):
            feature = part.contiguous()
            if cast_feature is not None:
                feature = cast_feature(feature)
            artifacts.append(
                self.build_tensor_artifact(
                    entry,
                    feature=feature,
                    metadata={"image_grid_thw": grid.unsqueeze(0)},
                    num_tokens=int(grid[0] * grid[1] * grid[2]) // merge_area,
                )
            )
        return artifacts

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
                return self.prepare_artifact_batch(entries)
        return await self.mm_processor_executor.run(
            self.prepare_artifact_batch, entries
        )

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
        A miss snapshots and decodes the raw input, runs
        ``prepare_artifact_batch``, stores its cache-safe artifact, and returns
        the prepared artifact to the current request. Duplicate and concurrent
        misses share the same preprocessing work.

        This stage is prompt-independent. It does not create prompt tokens,
        offsets, or ``MultimodalDataItem`` objects; the model processor uses the
        returned artifacts to compose those request-specific values afterward.
        """
        modality = self._resolve_artifact_modality(modality)
        media_count = len(media_data)
        if content_hashes is None:
            content_hashes = [None] * media_count
        if len(content_hashes) != media_count:
            raise ValueError(
                f"mm_content_hashes has {len(content_hashes)} entries for "
                f"{media_count} {modality.name.lower()} items"
            )
        content_hashes = [parse_content_hash(value) for value in content_hashes]

        if featureless_hit_mask is None:
            featureless_hit_mask = [False] * media_count
        if len(featureless_hit_mask) != media_count:
            raise RuntimeError("featureless_hit_mask must align with media_data")

        # keep per-input state aligned for duplicates and partial hits
        artifacts: list[Optional[MediaArtifact]] = [None] * media_count
        snapshots: list[Optional[MediaSnapshot]] = [None] * media_count
        keys: list[Optional[str]] = [None] * media_count

        # 1. fast path: resolve trusted provided hash hits without reading media
        # e.g., an image could be submitted with a provided hash:
        # "image_url": {
        #    "url": "https://example.com/image.jpg",
        #    "content_hash": "sha256:<64-hex>"
        # }
        item_kwargs = [
            dict(self.artifact_preprocess_kwargs(source, modality))
            for source in media_data
        ]
        load_indices = []
        for index, (source, caller_hash, allow_featureless) in enumerate(
            zip(media_data, content_hashes, featureless_hit_mask)
        ):
            if self.trust_mm_content_hashes and caller_hash is not None:
                key = self._artifact_key(
                    caller_hash,
                    source,
                    modality=modality,
                    preprocess_kwargs=item_kwargs[index],
                )
                keys[index] = key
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

        # 2. read cache: build artifact key from media snapshot then try reading
        # cache. Misses decode only once claimed (step 4), so concurrent requests
        # for one uncached input share its decode.
        snapshot_futures = {
            index: self.io_executor.submit(
                self._snapshot_checked,
                index=index,
                source=media_data[index],
                modality=modality,
                caller_hash=content_hashes[index],
            )
            for index in load_indices
        }
        group = list(snapshot_futures.values())
        await wait_for_all(group)
        for index, future in snapshot_futures.items():
            snapshot = await worker_result(future, group)
            snapshots[index] = snapshot
            key = self._artifact_key(
                snapshot.content_digest,
                media_data[index],
                modality=modality,
                preprocess_kwargs=item_kwargs[index],
            )
            keys[index] = key
            artifacts[index] = self._get_cached_artifact(
                key,
                snapshot.content_digest,
                modality,
                allow_featureless=featureless_hit_mask[index],
            )

        # 3. deduplicate misses before decode
        first_index_by_key: dict[str, int] = {}
        previous_metadata: dict[str, MediaArtifact] = {}
        for index in load_indices:
            if artifacts[index] is not None:
                continue
            key = keys[index]
            assert key is not None
            if key not in first_index_by_key:
                first_index_by_key[key] = index
                previous = self.mm_preprocess_cache.pop(key)
                if previous is not None:
                    previous_metadata[key] = previous

        # 4-5. compute the misses this request claims, wait for the others, and
        # claim again the ones another request abandoned
        resolved_by_key: dict[str, MediaArtifact] = {}
        pending_keys = list(first_index_by_key)
        abandoned_generation: Optional[int] = None
        for attempt in range(_MISS_CLAIM_ATTEMPTS + 1):
            pending_keys, abandoned_generation = await self._claim_and_resolve_misses(
                pending_keys,
                abandoned_generation=abandoned_generation,
                join=attempt < _MISS_CLAIM_ATTEMPTS,
                first_index_by_key=first_index_by_key,
                featureless_hit_mask=featureless_hit_mask,
                snapshots=snapshots,
                previous_metadata=previous_metadata,
                resolved_by_key=resolved_by_key,
                modality=modality,
                item_kwargs=item_kwargs,
            )
            if not pending_keys:
                break

        # 6. restore the original processor-input order
        for index, artifact in enumerate(artifacts):
            if artifact is None:
                key = keys[index]
                assert key is not None
                artifacts[index] = resolved_by_key[key]
        if any(artifact is None for artifact in artifacts):
            raise RuntimeError("Artifact cache did not resolve every media item")
        return [artifact for artifact in artifacts if artifact is not None]

    async def _claim_and_resolve_misses(
        self,
        keys: Sequence[str],
        *,
        abandoned_generation: Optional[int],
        join: bool,
        first_index_by_key: Mapping[str, int],
        featureless_hit_mask: Sequence[bool],
        snapshots: Sequence[Optional[MediaSnapshot]],
        previous_metadata: Mapping[str, MediaArtifact],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
        item_kwargs: Sequence[Mapping[str, Any]],
    ) -> tuple[list[str], Optional[int]]:
        """Compute the misses this request claims and wait for the others.

        Returns the keys whose owner gave up because another input failed, and
        the cache generation of their claims. With ``join=False`` this request
        computes every miss itself, so it waits on no other request.
        """
        cache_results = self.mm_preprocess_cache.lookup_or_claim_many(
            list(keys),
            predicate=lambda key, artifact: self.artifact_usable(
                artifact,
                allow_featureless=featureless_hit_mask[first_index_by_key[key]],
            ),
            abandoned_generation=abandoned_generation,
            join=join,
        )
        misses_to_compute: list[CacheMiss[str, MediaArtifact]] = []
        for key, result in zip(keys, cache_results):
            if isinstance(result, CacheLookup):
                resolved_by_key[key] = result.value
            elif result.should_compute:
                misses_to_compute.append(result)

        if misses_to_compute:
            missed_task = self.mm_preprocess_cache.create_background_task(
                self._compute_cache_misses(
                    misses_to_compute,
                    first_index_by_key,
                    snapshots,
                    previous_metadata,
                    resolved_by_key,
                    modality,
                    item_kwargs,
                )
            )
            # shared work outlives cancellation of this request
            await asyncio.shield(missed_task)

        abandoned_keys: list[str] = []
        for key, result in zip(keys, cache_results):
            if isinstance(result, CacheMiss) and not result.should_compute:
                try:
                    resolved_by_key[key] = await self.mm_preprocess_cache.wait_for_miss(
                        result
                    )
                except MissAbandoned:
                    abandoned_keys.append(key)
                    abandoned_generation = result.generation
        return abandoned_keys, abandoned_generation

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
        media_count = len(media_data)
        if content_hashes is None:
            content_hashes = [None] * media_count
        if len(content_hashes) != media_count:
            raise ValueError(
                f"mm_content_hashes has {len(content_hashes)} entries for "
                f"{media_count} {modality.name.lower()} items"
            )
        content_hashes = [parse_content_hash(value) for value in content_hashes]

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
        load_futures = [
            (
                self.io_executor.submit(
                    self._snapshot_and_decode,
                    index=index,
                    source=source,
                    modality=modality,
                    caller_hash=caller_hash,
                )
                if snapshot_needed
                else self.io_executor.submit(
                    self._decode_media_and_identity_without_snapshot,
                    source,
                    modality,
                    artifact_key=artifact_key,
                    compute_identity=compute_uncached_identity,
                )
            )
            for index, (
                source,
                caller_hash,
                snapshot_needed,
                artifact_key,
            ) in enumerate(
                zip(media_data, content_hashes, needs_snapshot, uncached_keys)
            )
        ]
        await wait_for_all(load_futures)
        entries = []
        for source, snapshot_needed, uncached_key, future in zip(
            media_data, needs_snapshot, uncached_keys, load_futures
        ):
            preprocess_kwargs = dict(self.artifact_preprocess_kwargs(source, modality))
            if snapshot_needed:
                snapshot, media = await worker_result(future, load_futures)
                content_digest = snapshot.content_digest
                artifact_key = (
                    self._uncached_image_artifact_key(source, modality)
                    if can_skip_snapshot
                    else self._artifact_key(
                        content_digest,
                        source,
                        modality=modality,
                        preprocess_kwargs=preprocess_kwargs,
                    )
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
            entries.append(
                MediaArtifactInput(
                    content_digest=content_digest,
                    artifact_key=artifact_key,
                    modality=modality,
                    media=media,
                    preprocess_kwargs=preprocess_kwargs,
                    uncached_identity=uncached_identity,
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

    async def _own_feature_storage(self, artifact: MediaArtifact) -> MediaArtifact:
        """Copy a retained CPU feature that views a larger storage, such as its batch.

        The cache charges a tensor its whole storage and frees it only when no
        view is left, so a slice of a batch would cost and keep the whole batch.
        """
        feature = artifact.feature
        if (
            not isinstance(feature, torch.Tensor)
            or feature.device.type != "cpu"
            or feature.untyped_storage().nbytes() == feature.nbytes
            # The cache would refuse it, so the copy would only be thrown away.
            or feature.nbytes > self.mm_preprocess_cache.max_size_bytes
        ):
            return artifact
        owned = await asyncio.wrap_future(self.io_executor.submit(feature.clone))
        return replace(artifact, feature=owned)

    async def _compute_cache_misses(
        self,
        misses_to_compute: Sequence[CacheMiss[str, MediaArtifact]],
        first_index_by_key: Mapping[str, int],
        snapshots: Sequence[Optional[MediaSnapshot]],
        previous_metadata: Mapping[str, MediaArtifact],
        resolved_by_key: dict[str, MediaArtifact],
        modality: Modality,
        item_kwargs: Sequence[Mapping[str, Any]],
    ) -> None:
        """Decode and preprocess claimed misses, then wake concurrent waiters.

        The full artifact is returned to requests waiting on the miss. A
        possibly smaller ``artifact.cache_value()`` is retained in the bounded
        CPU cache. The two values differ when a CUDA feature must not be cached.
        An input's own failure reaches its waiters. The other claims are
        abandoned, and their waiters claim them again.
        """
        decodes: list[Future] = []
        # The key a failure at this point belongs to; None when it is unknown.
        failing_key: Optional[str] = None
        try:
            # 1. decode (load media) each unique miss, all at once
            missed_snapshots = []
            for missed in misses_to_compute:
                snapshot = snapshots[first_index_by_key[missed.key]]
                assert snapshot is not None
                missed_snapshots.append(snapshot)
            decodes = [
                self.io_executor.submit(self.decode_media_snapshot, snapshot, modality)
                for snapshot in missed_snapshots
            ]
            await wait_for_all(decodes)
            missed_media = []
            for missed, snapshot, future in zip(
                misses_to_compute, missed_snapshots, decodes
            ):
                failing_key = missed.key
                media = await worker_result(future, decodes)
                index = first_index_by_key[missed.key]
                missed_media.append(
                    MediaArtifactInput(
                        content_digest=snapshot.content_digest,
                        artifact_key=missed.key,
                        modality=modality,
                        media=media,
                        preprocess_kwargs=dict(item_kwargs[index]),
                    )
                )

            # 2. preprocess all decoded misses as one model batch
            failing_key = (
                misses_to_compute[0].key if len(misses_to_compute) == 1 else None
            )
            missed_artifacts = await self._run_preprocess_and_build_artifact_batch(
                missed_media
            )
            if len(missed_artifacts) != len(misses_to_compute):
                raise RuntimeError(
                    "prepare_artifact_batch must return one artifact per cache miss"
                )
            for missed, entry, artifact in zip(
                misses_to_compute, missed_media, missed_artifacts
            ):
                failing_key = missed.key
                self.validate_artifact(artifact, entry)
                cache_value = artifact.cache_value()
                if cache_value is None:
                    # A fallback used different preprocessing. Share this result
                    # only with current waiters, never under the normal cache key.
                    self.mm_preprocess_cache.complete_miss(
                        missed, artifact, retain=False
                    )
                    resolved_by_key[missed.key] = artifact
                    continue
                previous = previous_metadata.get(missed.key)
                if (
                    previous is not None
                    and not envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
                    and previous.feature_hash != artifact.feature_hash
                ):
                    raise RuntimeError(
                        "Cached media artifact feature hash changed for identical "
                        f"identity {missed.key}"
                    )
                self.validate_artifact(cache_value, entry)
                owned_value = await self._own_feature_storage(cache_value)
                if cache_value is artifact:
                    artifact = owned_value
                cache_value = owned_value
                # 3. return full artifacts and retain cache-safe copies
                self.mm_preprocess_cache.complete_miss(
                    missed,
                    artifact,
                    cache_value=cache_value,
                )
                resolved_by_key[missed.key] = artifact
        except BaseException as error:
            # Drop the decodes that have not started; a running one finishes unused.
            for decode in decodes:
                decode.cancel()
            for missed in misses_to_compute:
                if missed.future.done():
                    continue
                # On shutdown (cancellation, exit), waiters must not start new work.
                if missed.key == failing_key or not isinstance(error, Exception):
                    self.mm_preprocess_cache.fail_miss(missed, error)
                else:
                    self.mm_preprocess_cache.abandon_miss(missed)
            raise
