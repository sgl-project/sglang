"""Stable identities for multimodal inputs and processor artifacts."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

import blake3
import numpy as np
import torch
import transformers
from PIL import ExifTags, Image

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache.digest import dataclass_items, media_identity
from sglang.srt.runtime_context import (
    get_context,
    get_disagg,
    get_memory,
    get_mm,
    get_model,
    get_observability,
)

CONTENT_HASH_PREFIX = "sha256:"
_SHA256_HEX_LENGTH = 64
_MEDIA_ENVELOPE_FIELDS = frozenset(
    {"type", "format", "url", "image", "video", "audio", "content_hash"}
)
_EXECUTION_ROLE_HF_CONFIG_KEYS = frozenset(
    {"encoder_only", "language_only", "language_model_only"}
)
# per-process random nonce plus monotonic counter for unique 256-bit uncached ids
_UNCACHED_IDENTITY_PID = os.getpid()
_UNCACHED_IDENTITY_NONCE = os.urandom(16)
_UNCACHED_IDENTITY_COUNTER = itertools.count(1)


def next_uncached_identity() -> bytes:
    """Return a unique 32-byte identity without hashing feature contents."""
    global _UNCACHED_IDENTITY_PID, _UNCACHED_IDENTITY_NONCE
    pid = os.getpid()
    if pid != _UNCACHED_IDENTITY_PID:
        _UNCACHED_IDENTITY_NONCE = os.urandom(16)
        _UNCACHED_IDENTITY_PID = pid
    return _UNCACHED_IDENTITY_NONCE + next(_UNCACHED_IDENTITY_COUNTER).to_bytes(
        16, "big"
    )


def all_mm_cross_request_caches_disabled(
    *, preprocess_cache_enabled: Optional[bool] = None
) -> bool:
    """Whether every cross-request multimodal cache and consumer is disabled."""
    if (
        envs.SGLANG_VLM_CACHE_SIZE_MB.get() > 0
        or envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.get() > 0
    ):
        return False
    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("memory")
        and ctx.is_config_namespace_published("mm")
        and ctx.is_config_namespace_published("disagg")
        and ctx.is_config_namespace_published("observability")
    ):
        return False
    disagg = get_disagg()
    if (
        disagg.disaggregation_mode != "null"
        or disagg.encoder_only
        or disagg.language_only
    ):
        return False
    if get_observability().kv_events_config is not None:
        return False
    if not get_memory().disable_radix_cache:
        return False
    if preprocess_cache_enabled is not None:
        return not preprocess_cache_enabled
    preprocess_cache_mb = get_mm().mm_preprocess_cache_size_mb
    return preprocess_cache_mb is not None and preprocess_cache_mb == 0


def should_skip_mm_content_hash(
    *, preprocess_cache_enabled: Optional[bool] = None
) -> bool:
    """Whether multimodal content hashing can be skipped because no cache consumes it."""
    if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
        return True
    if envs.SGLANG_MM_SKIP_COMPUTE_HASH.is_set():
        return False
    return all_mm_cross_request_caches_disabled(
        preprocess_cache_enabled=preprocess_cache_enabled
    )


def should_use_batch_only_media_identity(
    *, preprocess_cache_enabled: Optional[bool] = None
) -> bool:
    """Whether automatic uncached mode may use fast raw-media keys for in-batch ViT dedup.

    Excludes the explicit SGLANG_MM_SKIP_COMPUTE_HASH override so opt-out always
    yields fresh unique identities even when radix or embedding caches are on.
    """
    if envs.SGLANG_MM_SKIP_COMPUTE_HASH.is_set():
        return False
    return all_mm_cross_request_caches_disabled(
        preprocess_cache_enabled=preprocess_cache_enabled
    )


@runtime_checkable
class PreprocessFingerprintProvider(Protocol):
    """Explicit source for settings that can change processor artifacts."""

    def preprocess_fingerprint_payload(self) -> Any: ...


def parse_content_hash(value: Optional[str]) -> Optional[str]:
    """Validate and normalize a public content digest."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.startswith(CONTENT_HASH_PREFIX):
        raise ValueError("content_hash must use the form 'sha256:<64 hex digits>'")
    digest = value[len(CONTENT_HASH_PREFIX) :]
    if len(digest) != _SHA256_HEX_LENGTH:
        raise ValueError("content_hash must contain exactly 64 SHA-256 hex digits")
    try:
        bytes.fromhex(digest)
    except ValueError as exc:
        raise ValueError("content_hash contains non-hexadecimal characters") from exc
    return CONTENT_HASH_PREFIX + digest.lower()


def _digest_bytes(payload: bytes | bytearray | memoryview) -> str:
    return CONTENT_HASH_PREFIX + hashlib.sha256(payload).hexdigest()


def _hash_parts(*parts: bytes | bytearray | memoryview) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        view = memoryview(part)
        hasher.update(view.nbytes.to_bytes(8, "big"))
        hasher.update(view)
    return CONTENT_HASH_PREFIX + hasher.hexdigest()


@dataclass(frozen=True)
class MediaSnapshot:
    """An immutable-enough media snapshot paired with its strict identity."""

    data: Any
    content_digest: str
    size_bytes: int
    source: str


def _pil_exif_orientation(image: Image.Image) -> int:
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
    except Exception:
        return 1
    return orientation if orientation in (2, 3, 4, 5, 6, 7, 8) else 1


def _snapshot_pil(
    image: Image.Image, *, apply_exif_orientation: bool = True
) -> MediaSnapshot:
    try:
        snapshot = image.copy()
        snapshot.load()
    except OSError as e:
        raise ValueError(f"Could not decode image: {e}") from e
    exif = getattr(image, "_exif", None)
    if exif is not None:
        # Cached Pillow Exif is authoritative once accessed; prevent stale
        # copied XMP/EXIF bytes from resurrecting cleared or edited orientation.
        snapshot.info.pop("xmp", None)
        snapshot.info.pop("XML:com.adobe.xmp", None)
        snapshot.info.pop("Raw profile type exif", None)
        if exif:
            try:
                snapshot.info["exif"] = exif.tobytes()
            except Exception:
                snapshot.info.pop("exif", None)
        else:
            snapshot.info.pop("exif", None)
    orientation = _pil_exif_orientation(image) if apply_exif_orientation else 1
    # keep snapshot's live getexif() and serialized info["exif"] aligned with
    # in-memory orientation edits (including resets back to 1)
    if apply_exif_orientation and _pil_exif_orientation(snapshot) != orientation:
        snapshot_exif = snapshot.getexif()
        snapshot_exif[ExifTags.Base.Orientation] = orientation
        snapshot.info["exif"] = snapshot_exif.tobytes()
    payload = snapshot.tobytes()
    palette = snapshot.palette.tobytes() if snapshot.palette is not None else b""
    palette_mode = (
        snapshot.palette.mode.encode() if snapshot.palette is not None else b""
    )
    transparency = snapshot.info.get("transparency")
    if transparency is None:
        transparency_payload = b"none"
    elif isinstance(transparency, bytes):
        transparency_payload = b"bytes:" + transparency
    else:
        transparency_payload = (
            f"{type(transparency).__name__}:{transparency!r}".encode()
        )
    digest = _hash_parts(
        b"pil",
        snapshot.mode.encode(),
        json.dumps(snapshot.size).encode(),
        palette_mode,
        palette,
        transparency_payload,
        f"exif:{orientation}".encode(),
        payload,
    )
    return MediaSnapshot(snapshot, digest, len(payload), "pil")


def _snapshot_tensor(tensor: torch.Tensor) -> MediaSnapshot:
    snapshot = tensor.detach().to("cpu").contiguous().clone()
    payload = memoryview(snapshot.reshape(-1).view(torch.uint8).numpy()).cast("B")
    digest = _hash_parts(
        b"torch",
        str(snapshot.dtype).encode(),
        json.dumps(list(snapshot.shape)).encode(),
        payload,
    )
    return MediaSnapshot(snapshot, digest, payload.nbytes, "tensor")


def _snapshot_ndarray(array: np.ndarray) -> MediaSnapshot:
    snapshot = np.ascontiguousarray(array).copy()
    payload = memoryview(snapshot.reshape(-1)).cast("B")
    digest = _hash_parts(
        b"numpy",
        snapshot.dtype.str.encode(),
        json.dumps(list(snapshot.shape)).encode(),
        payload,
    )
    return MediaSnapshot(snapshot, digest, payload.nbytes, "ndarray")


def read_media_bytes(media: str | bytes) -> bytes:
    if isinstance(media, bytes):
        from sglang.srt.multimodal.media_budget import charge_media_buffer

        charge_media_buffer(media)
        return bytes(media)

    from sglang.srt.multimodal.media_io import (
        get_image_bytes,
        image_extension_names,
        read_local_media_file,
    )

    if media.startswith("file://"):
        return read_local_media_file(unquote(urlparse(media).path))
    if media.startswith(("http://", "https://", "data:")):
        return get_image_bytes(media)
    # ``load_image`` accepts relative local paths only by image extension.
    # Match that contract instead of probing arbitrary base64 as a filename;
    # base64 has no ".", so it never takes this branch.
    if media.lower().endswith(image_extension_names):
        return read_local_media_file(media)
    return get_image_bytes(media)


_UNCACHED_MEDIA_DOMAIN = b"sglang-uncached-media-v1\x00"


def fast_uncached_media_identity(
    data: Any,
    *,
    artifact_key: str,
    decode_backend: Optional[str] = None,
) -> Optional[bytes]:
    """Compute a fast CPU BLAKE3 identity for in-batch ViT deduplication.

    Used only when all cross-request caches are disabled so duplicate images
    within the same request or prefill batch still share one ViT pass without
    launching GPU hash kernels or host-device syncs.
    """
    hasher = blake3.blake3(_UNCACHED_MEDIA_DOMAIN)
    key_bytes = artifact_key.encode()
    hasher.update(struct.pack(">Q", len(key_bytes)))
    hasher.update(key_bytes)
    if decode_backend is not None:
        backend_bytes = decode_backend.encode()
        hasher.update(b"D")
        hasher.update(struct.pack(">Q", len(backend_bytes)))
        hasher.update(backend_bytes)
    else:
        hasher.update(b"d")
    if isinstance(data, (bytes, bytearray, memoryview)):
        hasher.update(b"B")
        hasher.update(data)
        return hasher.digest()
    if isinstance(data, Image.Image):
        hasher.update(b"P")
        mode_bytes = data.mode.encode()
        hasher.update(struct.pack(">III", len(mode_bytes), data.width, data.height))
        hasher.update(mode_bytes)
        if data.palette is not None:
            pal_mode = data.palette.mode.encode()
            pal_bytes = data.palette.tobytes()
            hasher.update(struct.pack(">IQ", len(pal_mode), len(pal_bytes)))
            hasher.update(pal_mode)
            hasher.update(pal_bytes)
        else:
            hasher.update(b"\x00")
        transparency = data.info.get("transparency")
        if transparency is not None:
            tr_bytes = (
                b"b" + transparency
                if isinstance(transparency, bytes)
                else f"v:{type(transparency).__name__}:{transparency!r}".encode()
            )
            hasher.update(struct.pack(">Q", len(tr_bytes)))
            hasher.update(tr_bytes)
        else:
            hasher.update(b"\x00")
        hasher.update(data.tobytes())
        return hasher.digest()
    if isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data)
        meta = f"{arr.dtype.str}:{arr.shape}".encode()
        hasher.update(b"N")
        hasher.update(struct.pack(">Q", len(meta)))
        hasher.update(meta)
        hasher.update(memoryview(arr).cast("B"))
        return hasher.digest()
    if isinstance(data, torch.Tensor):
        if data.device.type != "cpu":
            return None
        tensor = data.detach().contiguous()
        meta = f"{tensor.dtype}:{tuple(tensor.shape)}".encode()
        hasher.update(b"T")
        hasher.update(struct.pack(">Q", len(meta)))
        hasher.update(meta)
        hasher.update(memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
        return hasher.digest()
    return None


def snapshot_media(media: Any, *, apply_exif_orientation: bool = True) -> MediaSnapshot:
    """Snapshot media and hash exactly what will be handed to the decoder.

    Paths and URLs are deliberately not identities. They are resolved to bytes
    on every untrusted lookup, so changing their contents produces a cache miss.
    """
    from sglang.srt.multimodal.media_io import ImageData

    if isinstance(media, ImageData):
        media = media.url
    elif isinstance(media, Mapping) and "format" not in media:
        if "url" in media:
            media = media["url"]
        elif "image" in media:
            media = media["image"]

    if isinstance(media, (str, bytes)):
        from sglang.srt.multimodal.media_io import (
            CLIENT_MEDIA_EXCEPTIONS,
            shorten_media_source,
        )

        try:
            payload = read_media_bytes(media)
        except CLIENT_MEDIA_EXCEPTIONS as e:
            raise ValueError(
                f"Could not load media {shorten_media_source(str(media))}: {e}"
            ) from e
        return MediaSnapshot(payload, _digest_bytes(payload), len(payload), "bytes")
    if isinstance(media, Image.Image):
        return _snapshot_pil(media, apply_exif_orientation=apply_exif_orientation)
    if isinstance(media, torch.Tensor):
        return _snapshot_tensor(media)
    if isinstance(media, np.ndarray):
        return _snapshot_ndarray(media)
    raise TypeError(f"Unsupported media identity input: {type(media).__name__}")


def media_preprocess_kwargs(
    source: Any, *, defaults: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """Conservatively capture per-request options that can affect an artifact.

    Unknown options are included instead of allow-listed. This may create a safe
    false miss for a metadata-only option, but it prevents a new model option
    from silently creating a false cache hit.
    """
    defaults = defaults or {}
    if dataclasses.is_dataclass(source):
        values = {
            name: value
            for name, value in dataclass_items(source)
            if name not in _MEDIA_ENVELOPE_FIELDS
        }
    elif isinstance(source, Mapping):
        values = {
            key: value
            for key, value in source.items()
            if key not in _MEDIA_ENVELOPE_FIELDS
        }
    else:
        return {}

    result = {}
    for key, value in values.items():
        if value is None or (isinstance(value, Mapping) and not value):
            continue
        if key in defaults and _canonicalize(value) == _canonicalize(defaults[key]):
            continue
        result[key] = value
    return result


def _qualified_type_name(value: Any) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _canonical_sort_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _canonicalize(value: Any) -> Any:
    """Encode cache-key inputs without collapsing distinct Python values."""
    if dataclasses.is_dataclass(value):
        return {
            "type": "dataclass",
            "class": _qualified_type_name(value),
            "fields": [
                [name, _canonicalize(field_value)]
                for name, field_value in dataclass_items(value)
            ],
        }
    if isinstance(value, Enum):
        return {
            "type": "enum",
            "class": _qualified_type_name(value),
            "value": _canonicalize(value.value),
        }
    if isinstance(value, Path):
        return {"type": "path", "value": str(value)}
    if value is None:
        return {"type": "none"}
    if isinstance(value, bool):
        return {"type": "bool", "value": value}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        return {"type": "float64", "bits": struct.pack("!d", value).hex()}
    if isinstance(value, str):
        return {"type": "str", "value": value}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "bytes", "value": bytes(value).hex()}
    if isinstance(value, torch.dtype):
        return {"type": "torch_dtype", "value": str(value)}
    if isinstance(value, torch.Tensor):
        snapshot = value.detach().to("cpu").contiguous()
        payload = memoryview(snapshot.reshape(-1).view(torch.uint8).numpy()).cast("B")
        return {
            "type": "torch_tensor",
            "dtype": str(snapshot.dtype),
            "shape": list(snapshot.shape),
            "digest": _digest_bytes(payload),
        }
    if isinstance(value, np.generic):
        scalar = np.asarray(value)
        return {
            "type": "numpy_scalar",
            "dtype": scalar.dtype.str,
            "value": scalar.tobytes().hex(),
        }
    if isinstance(value, np.ndarray):
        snapshot = np.ascontiguousarray(value)
        return {
            "type": "numpy_array",
            "dtype": snapshot.dtype.str,
            "shape": list(snapshot.shape),
            "digest": _digest_bytes(memoryview(snapshot.reshape(-1)).cast("B")),
        }
    if isinstance(value, Mapping):
        items = [
            [_canonicalize(key), _canonicalize(item)] for key, item in value.items()
        ]
        items.sort(key=lambda pair: _canonical_sort_key(pair[0]))
        return {
            "type": "mapping",
            "items": items,
        }
    if isinstance(value, list):
        return {"type": "list", "items": [_canonicalize(item) for item in value]}
    if isinstance(value, tuple):
        return {"type": "tuple", "items": [_canonicalize(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize(item) for item in value]
        items.sort(key=_canonical_sort_key)
        return {
            "type": "frozenset" if isinstance(value, frozenset) else "set",
            "items": items,
        }
    raise ValueError(
        f"Unsupported value in multimodal cache identity: {_qualified_type_name(value)}"
    )


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        _canonicalize(value), sort_keys=True, separators=(",", ":")
    ).encode()


def build_artifact_key(
    content_digest: str,
    *,
    modality: str,
    processor_fingerprint: str,
    preprocess_kwargs: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build the cache key for a processor artifact."""
    content_digest = parse_content_hash(content_digest)
    payload = {
        "content_digest": content_digest,
        "modality": modality,
        "processor_fingerprint": processor_fingerprint,
        "preprocess_kwargs": preprocess_kwargs or {},
    }
    return _digest_bytes(_canonical_json(payload))


def metadata_item_hash(artifact_key: str) -> int:
    """Derive a ``MultimodalDataItem.hash`` from an artifact identity.

    Shared by full preprocessing, EPD encoders, and metadata-only PD decode
    workers for processors with deterministic artifact keys. Equal artifact
    keys imply equal preprocessed features, so radix prefixes keyed by this
    hash are shared across roles only by identically preprocessed media.
    """
    artifact_key = parse_content_hash(artifact_key)
    assert artifact_key is not None
    return int.from_bytes(
        bytes.fromhex(artifact_key[len(CONTENT_HASH_PREFIX) :])[:8],
        byteorder="big",
        signed=False,
    )


def derive_artifact_feature_identity(
    artifact_key: str,
    *,
    modality: str,
    metadata: Any = None,
    variant: Optional[str] = None,
) -> bytes:
    """Derive a 32-byte feature identity from a server-verified artifact key.

    Used by deterministic server-owned preprocess artifacts whose artifact key
    already commits to the verified raw-media digest, processor fingerprint, and
    preprocess options, avoiding a redundant full-tensor BLAKE3 scan.
    """
    digest = parse_content_hash(artifact_key)
    if digest is None:
        raise ValueError("Artifact feature identity requires an artifact key")
    payload = metadata if variant is None else (variant, metadata)
    return media_identity(
        bytes.fromhex(digest[len(CONTENT_HASH_PREFIX) :]),
        modality=modality,
        metadata=payload,
    )


def derive_artifact_feature_hash(
    artifact_key: str,
    *,
    modality: str,
    metadata: Any = None,
    variant: Optional[str] = None,
) -> int:
    """Return the full 256-bit integer form of ``derive_artifact_feature_identity``."""
    return int.from_bytes(
        derive_artifact_feature_identity(
            artifact_key,
            modality=modality,
            metadata=metadata,
            variant=variant,
        ),
        "big",
    )


def _multimodal_item_identity_payload(
    *,
    feature: Any = None,
    precomputed_embeddings: Any = None,
    modality: str = "",
    input_format: str = "",
    metadata: Any = None,
    namespace: Optional[str] = None,
    existing_hash: Optional[int] = None,
) -> tuple[Any, ...]:
    if namespace is not None:
        namespace = parse_content_hash(namespace)
        if existing_hash is not None and existing_hash < 0:
            raise ValueError("Artifact feature hashes must be nonnegative")
    return (
        "multimodal-item-v2",
        modality,
        input_format,
        namespace,
        existing_hash,
        feature,
        precomputed_embeddings,
        metadata,
    )


def resolve_multimodal_item_identity(
    *,
    feature: Any = None,
    precomputed_embeddings: Any = None,
    modality: str = "",
    input_format: str = "",
    metadata: Any = None,
    namespace: Optional[str] = None,
    existing_hash: Optional[int] = None,
) -> bytes:
    """Identify the actual encoder inputs, including their semantic metadata.

    Scalar hints are supplementary, not substitutes for feature contents. A
    source/config namespace can be reused without pixels only by server-owned
    artifacts whose producer has already verified their content.
    """
    from sglang.srt.managers.mm_utils import hash_feature_digest

    if should_skip_mm_content_hash():
        return next_uncached_identity()
    return hash_feature_digest(
        _multimodal_item_identity_payload(
            feature=feature,
            precomputed_embeddings=precomputed_embeddings,
            modality=modality,
            input_format=input_format,
            metadata=metadata,
            namespace=namespace,
            existing_hash=existing_hash,
        )
    )


def resolve_multimodal_item_identities(
    specs: Sequence[Mapping[str, Any]],
    *,
    preprocess_cache_enabled: Optional[bool] = None,
    force_compute: bool = False,
) -> list[bytes]:
    """Resolve multiple item identities with one batched GPU digest sync."""
    if not specs:
        return []
    if not force_compute and should_skip_mm_content_hash(
        preprocess_cache_enabled=preprocess_cache_enabled
    ):
        return [next_uncached_identity() for _ in specs]

    from sglang.srt.managers.mm_utils import hash_feature_digests

    payloads = [_multimodal_item_identity_payload(**spec) for spec in specs]
    return hash_feature_digests(payloads)


def resolve_multimodal_item_hash(
    *,
    existing_hash: Optional[int] = None,
    feature: Any = None,
    precomputed_embeddings: Any = None,
    namespace: Optional[str] = None,
) -> int:
    """Full-width artifact fingerprint; scalar wire hashes are not cache keys.

    A namespace covers every source/config input that can change preprocessing.
    Keep all 256 bits when carrying this value in an in-process artifact.
    """
    return int.from_bytes(
        resolve_multimodal_item_identity(
            existing_hash=existing_hash,
            feature=feature,
            precomputed_embeddings=precomputed_embeddings,
            namespace=namespace,
        ),
        "big",
    )


def resolve_multimodal_item_hashes(
    specs: Sequence[Mapping[str, Any]],
    *,
    preprocess_cache_enabled: Optional[bool] = None,
    force_compute: bool = False,
) -> list[int]:
    """Resolve full-width 256-bit artifact fingerprints in one batched pass."""
    return [
        int.from_bytes(identity, "big")
        for identity in resolve_multimodal_item_identities(
            specs,
            preprocess_cache_enabled=preprocess_cache_enabled,
            force_compute=force_compute,
        )
    ]


def build_processor_fingerprint(
    processor: Any,
    hf_config: Any,
    *,
    extra: Optional[Mapping[str, Any]] = None,
    include_server_mm_config: bool = True,
) -> str:
    """Fingerprint preprocessing choices that can change processor output.

    Every config value comes from the published bags, which is the only source
    that answers the *effective* preprocessing config. Taking any of them from
    a handed ``ServerArgs`` would let two callers with the same effective
    config disagree on the digest -- and an omitted one silently fingerprint
    the empty config, which is how incompatible artifacts get reused.
    """
    processor_payload = (
        processor.preprocess_fingerprint_payload()
        if isinstance(processor, PreprocessFingerprintProvider)
        else {}
    )
    hf_payload = (
        {
            key: value
            for key, value in hf_config.to_dict().items()
            if key not in _EXECUTION_ROLE_HF_CONFIG_KEYS
        }
        if hf_config is not None
        else {}
    )
    try:
        model_rev = get_model().revision
    except ValueError:
        model_rev = None
    payload = {
        "transformers": transformers.__version__,
        "processor_class": f"{type(processor).__module__}.{type(processor).__qualname__}",
        "model_type": hf_payload.get("model_type"),
        "architectures": hf_payload.get("architectures"),
        "model_config": hf_payload,
        "model_revision": model_rev,
        "processor_revision": model_rev,
        "processor": processor_payload,
        "extra": extra or {},
    }
    if include_server_mm_config:
        try:
            payload["mm_process_config"] = get_mm().mm_process_config or {}
        except ValueError:
            payload["mm_process_config"] = {}
    return _digest_bytes(_canonical_json(payload))
