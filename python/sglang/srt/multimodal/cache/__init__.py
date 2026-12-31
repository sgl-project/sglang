"""Content-addressed caches used by multimodal preprocessing."""

from sglang.srt.multimodal.cache.identity import (
    CONTENT_HASH_PREFIX,
    MediaSnapshot,
    PreprocessFingerprintProvider,
    build_artifact_key,
    build_processor_fingerprint,
    derive_artifact_feature_hash,
    derive_artifact_feature_identity,
    media_preprocess_kwargs,
    parse_content_hash,
    resolve_multimodal_item_hash,
    snapshot_media,
)
from sglang.srt.multimodal.cache.preprocess_cache import (
    ADMIT_ALL,
    ADMIT_ON_REUSE,
    CACHE_ADMISSION_POLICIES,
    CacheLookup,
    CacheMiss,
    CacheSizeProvider,
    MissAbandoned,
    MultimodalPreprocessCache,
    estimate_cache_size_bytes,
)

__all__ = [
    "ADMIT_ALL",
    "ADMIT_ON_REUSE",
    "CACHE_ADMISSION_POLICIES",
    "CONTENT_HASH_PREFIX",
    "CacheSizeProvider",
    "CacheLookup",
    "CacheMiss",
    "MediaSnapshot",
    "MissAbandoned",
    "MultimodalPreprocessCache",
    "PreprocessFingerprintProvider",
    "build_artifact_key",
    "build_processor_fingerprint",
    "derive_artifact_feature_hash",
    "derive_artifact_feature_identity",
    "estimate_cache_size_bytes",
    "media_preprocess_kwargs",
    "parse_content_hash",
    "resolve_multimodal_item_hash",
    "snapshot_media",
]
