"""Stable identities for multimodal inputs and processor artifacts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, runtime_checkable
from urllib.parse import unquote, urlparse

import numpy as np
import torch
import transformers
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache.digest import dataclass_items, structured_digest
from sglang.srt.runtime_context import get_mm, get_model

CONTENT_HASH_PREFIX = "sha256:"
_SHA256_HEX_LENGTH = 64
_MEDIA_ENVELOPE_FIELDS = frozenset(
    {"type", "format", "url", "image", "video", "audio", "content_hash"}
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


def _digest_bytes(payload: bytes) -> str:
    return CONTENT_HASH_PREFIX + hashlib.sha256(payload).hexdigest()


def _hash_parts(*parts: bytes) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(len(part).to_bytes(8, "big"))
        hasher.update(part)
    return CONTENT_HASH_PREFIX + hasher.hexdigest()


@dataclass(frozen=True)
class MediaSnapshot:
    """An immutable-enough media snapshot paired with its strict identity."""

    data: Any
    content_digest: str
    size_bytes: int
    source: str


def _snapshot_pil(image: Image.Image) -> MediaSnapshot:
    try:
        snapshot = image.copy()
        snapshot.load()
    except OSError as e:
        raise ValueError(f"Could not decode image: {e}") from e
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
        payload,
    )
    return MediaSnapshot(snapshot, digest, len(payload), "pil")


def _snapshot_tensor(tensor: torch.Tensor) -> MediaSnapshot:
    snapshot = tensor.detach().to("cpu").contiguous().clone()
    payload = snapshot.view(torch.uint8).numpy().tobytes()
    digest = _hash_parts(
        b"torch",
        str(snapshot.dtype).encode(),
        json.dumps(list(snapshot.shape)).encode(),
        payload,
    )
    return MediaSnapshot(snapshot, digest, len(payload), "tensor")


def _snapshot_ndarray(array: np.ndarray) -> MediaSnapshot:
    snapshot = np.ascontiguousarray(array).copy()
    payload = snapshot.view(np.uint8).tobytes()
    digest = _hash_parts(
        b"numpy",
        snapshot.dtype.str.encode(),
        json.dumps(list(snapshot.shape)).encode(),
        payload,
    )
    return MediaSnapshot(snapshot, digest, len(payload), "ndarray")


def _read_media_bytes(media: str | bytes) -> bytes:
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


def snapshot_media(media: Any) -> MediaSnapshot:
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
            payload = _read_media_bytes(media)
        except CLIENT_MEDIA_EXCEPTIONS as e:
            raise ValueError(
                f"Could not load media {shorten_media_source(str(media))}: {e}"
            ) from e
        return MediaSnapshot(payload, _digest_bytes(payload), len(payload), "bytes")
    if isinstance(media, Image.Image):
        return _snapshot_pil(media)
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
        payload = snapshot.view(torch.uint8).numpy().tobytes()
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
            "digest": _digest_bytes(snapshot.view(np.uint8).tobytes()),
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

    if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
        return structured_digest(("uncached-mm", uuid.uuid4().bytes))
    if namespace is not None:
        namespace = parse_content_hash(namespace)
        if existing_hash is not None and existing_hash < 0:
            raise ValueError("Artifact feature hashes must be nonnegative")
    return hash_feature_digest(
        (
            "multimodal-item-v2",
            modality,
            input_format,
            namespace,
            existing_hash,
            feature,
            precomputed_embeddings,
            metadata,
        )
    )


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


_EFFECTIVE_SUBPROCESSOR_ATTRS = (
    "size",
    "min_pixels",
    "max_pixels",
    "patch_size",
    "merge_size",
    "spatial_merge_size",
    "temporal_patch_size",
    "max_image_tokens",
    "min_dynamic_patch",
    "max_dynamic_patch",
    "max_long_side_pixel",
    "shortest_edge",
    "longest_edge",
    "resample",
    "do_resize",
    "do_rescale",
    "rescale_factor",
    "do_normalize",
    "image_mean",
    "image_std",
    "fps",
    "max_frames",
)


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return str(value)


def _effective_subprocessor_configs(processor: Any) -> dict[str, Any]:
    """Capture effective HF image/video/feature sub-processor parameters."""
    hf_proc = getattr(processor, "_processor", None)
    if hf_proc is None:
        return {}
    configs: dict[str, Any] = {}
    for name in ("image_processor", "video_processor", "feature_extractor"):
        sub = getattr(hf_proc, name, None)
        if sub is None:
            continue
        entry: dict[str, Any] = {}
        to_dict = getattr(sub, "to_dict", None)
        if callable(to_dict):
            try:
                raw = to_dict()
                if isinstance(raw, Mapping):
                    entry = _json_safe_value(raw)
            except Exception:
                entry = {}
        if not entry:
            for attr in _EFFECTIVE_SUBPROCESSOR_ATTRS:
                if hasattr(sub, attr):
                    val = getattr(sub, attr)
                    if not callable(val):
                        entry[attr] = _json_safe_value(val)
        if entry:
            configs[name] = entry
    return configs


def build_processor_fingerprint(
    processor: Any,
    hf_config: Any,
    *,
    extra: Optional[Mapping[str, Any]] = None,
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
    hf_payload = hf_config.to_dict()
    payload = {
        "transformers": transformers.__version__,
        "processor_class": f"{type(processor).__module__}.{type(processor).__qualname__}",
        "model_type": hf_payload.get("model_type"),
        "architectures": hf_payload.get("architectures"),
        "model_config": hf_payload,
        "model_revision": get_model().revision,
        "processor_revision": get_model().revision,
        "mm_process_config": get_mm().mm_process_config or {},
        "effective_subprocessors": _effective_subprocessor_configs(processor),
        "processor": processor_payload,
        "extra": extra or {},
    }
    return _digest_bytes(_canonical_json(payload))
