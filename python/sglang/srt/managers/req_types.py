"""Request data types shared by io_struct and the scheduler.

Kept free of scheduler, memory-pool, and model imports, so request and IPC code
can use them without loading the runtime.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
from array import array
from functools import cached_property, lru_cache
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    TypeAlias,
    Union,
)

import msgspec
import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.transport.cuda_ipc import (
    CUDA_IPC_FEATURE_COPY_EVENT_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    DP_ENCODER_RANK_KEY,
    RETAINED_CUDA_IPC_FEATURE_PROXY_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.utils import flatten_nested_list

# Constant used as the base offset for MM (multimodal) pad values.
# This ensures pad_values don't overlap with valid text token IDs.
MM_PAD_SHIFT_VALUE = 1_000_000
_MM_HASH_MASK = (1 << 64) - 1
_MM_IDENTITY_BYTES = 32
_MM_WIDE_PAD_TAG = b"sglang-mm-wide-pad-v1"
# Keep MM_PAD_SHIFT_VALUE + sentinel below 2**63 so it fits an int64 token ID.
_MM_WIDE_PAD_MASK = (1 << 62) - 1
# Shared wire prefix with external T / kv-lookup / P / D canonical MM hashing.
_CANONICAL_MM_IDENTITY_PREFIX = b"sglang-mm-v1|"
_CALLER_MM_HASH_HEX_LEN = 64
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def sanity_check_mm_pad_shift_value(vocab_size: int) -> None:
    if vocab_size > MM_PAD_SHIFT_VALUE:
        raise ValueError(
            f"Model vocab_size ({vocab_size}) exceeds MM_PAD_SHIFT_VALUE ({MM_PAD_SHIFT_VALUE}). "
            f"MM pad_values may overlap with valid token IDs. "
            f"Please increase MM_PAD_SHIFT_VALUE in req_types.py."
        )


ReturnHiddenStatesMode = Union[bool, Literal["last"]]
SamplingLogprobsMode = Literal["selected", "support"]


def get_return_hidden_states_mode(
    return_hidden_states: ReturnHiddenStatesMode,
) -> CaptureHiddenMode:
    if return_hidden_states is True:
        return CaptureHiddenMode.FULL
    if return_hidden_states == "last":
        return CaptureHiddenMode.LAST
    if return_hidden_states is False:
        return CaptureHiddenMode.NULL
    raise ValueError(
        "return_hidden_states must be a boolean or the string literal 'last'."
    )


def get_request_return_hidden_states_mode(
    return_hidden_states: Union[List[ReturnHiddenStatesMode], ReturnHiddenStatesMode],
) -> CaptureHiddenMode:
    if isinstance(return_hidden_states, list):
        return max(
            (get_return_hidden_states_mode(mode) for mode in return_hidden_states),
            default=CaptureHiddenMode.NULL,
        )
    return get_return_hidden_states_mode(return_hidden_states)


def _compute_pad_values(identity: bytes) -> Tuple[int, ...]:
    """derive shared wide sentinels from an item hash or full identity digest"""
    digest = hashlib.sha256(_MM_WIDE_PAD_TAG + identity).digest()
    # prefix matching can stop after one sentinel, so each must retain wide bits
    return tuple(
        MM_PAD_SHIFT_VALUE
        + (int.from_bytes(digest[i : i + 8], byteorder="big") & _MM_WIDE_PAD_MASK)
        for i in range(0, _MM_IDENTITY_BYTES, 8)
    )


def validate_caller_mm_hash(content_hash: str) -> str:
    """Validate a 64-char hex SHA-256 caller MM content hash and return lowercase."""
    if not isinstance(content_hash, str):
        raise ValueError(
            f"Caller multimodal hash must be a 64-char hex string, got {type(content_hash).__name__}"
        )
    if len(content_hash) != _CALLER_MM_HASH_HEX_LEN or not all(
        ch in _HEX_CHARS for ch in content_hash
    ):
        raise ValueError(
            "Caller multimodal hash must be exactly 64 hexadecimal SHA-256 characters"
        )
    return content_hash.lower()


def compute_canonical_mm_identity(
    modality: Union[str, Modality], content_hash: str
) -> bytes:
    """Derive the 32-byte canonical multimodal identity from modality and SHA-256 hex hash."""
    if isinstance(modality, Modality):
        modality_str = modality.name.lower()
    elif isinstance(modality, str) and modality:
        modality_str = modality.lower()
    else:
        raise ValueError(f"Invalid multimodal modality: {modality!r}")
    normalized_hash = validate_caller_mm_hash(content_hash)
    return hashlib.sha256(
        _CANONICAL_MM_IDENTITY_PREFIX
        + modality_str.encode("utf-8")
        + b"|"
        + normalized_hash.encode("utf-8")
    ).digest()


def canonical_mm_pad_values(
    modality: Union[str, Modality], content_hash: str
) -> Tuple[int, ...]:
    """Derive the 4-element wide int64 pad sentinel cycle for a canonical caller MM hash."""
    return _compute_pad_values(compute_canonical_mm_identity(modality, content_hash))


def canonical_mm_pad_value(modality: Union[str, Modality], content_hash: str) -> int:
    """Derive the primary int64 pad sentinel for a canonical caller MM hash."""
    return canonical_mm_pad_values(modality, content_hash)[0]


# Any processor-owned value. Msgpack IPC pickles the ones it would not decode
# back unchanged (tuples, dataclasses, transport proxies); see map_object_fields.
MultimodalDataValue: TypeAlias = object


class MultimodalDataItem(msgspec.Struct, kw_only=True, dict=True, array_like=True):
    """
    One MultimodalDataItem represents a single multimodal input (one image, one video, or one audio).
    For example, if there are 3 images and 1 audio, there will be 4 MultimodalDataItems.

    Each item has a full identity for embedding caching and batch deduplication.
    KV caching additionally scopes the request by the identities of the media
    its padded prompt does not bind; see media_kv_namespace_identities.

    We put the common fields first and the model-specific fields in model_specific_data.
    """

    modality: Modality
    hash: Optional[int] = None
    pad_value: Optional[int] = None
    offsets: Optional[List[Tuple[int, int]]] = None

    format: MultimodalInputFormat = MultimodalInputFormat.NORMAL

    # the raw features returned by processor, e.g. pixel_values or audio_features
    feature: Optional[MultimodalDataValue] = None
    # the precomputed embeddings, passed as final encoder embeddings
    # One and only one of the feature and precomputed_embeddings will be empty
    precomputed_embeddings: Optional[MultimodalDataValue] = None
    # Keep precomputed_embeddings on GPU after use (EPD pool/GPU receive path)
    keep_device_embedding: bool = False

    # Processor-owned tensors/arrays/scalars/transports. msgspec rejects a
    # precise union with multiple custom types, but accepts Ext-decoded values
    # under object.
    model_specific_data: Dict[str, MultimodalDataValue] = msgspec.field(
        default_factory=dict
    )

    # Full identity is authoritative for every cache; hash is legacy wire metadata.
    # pad_value remains the first sentinel for scalar-padding consumers
    identity: Optional[bytes] = None
    pad_values: Optional[Tuple[int, ...]] = None
    processor_fingerprint: Optional[str] = None
    # Caller routing label (routing metadata only; never part of identity).
    routing_label: Optional[str] = None
    # True once a streaming session has evicted this item's feature payload.
    session_mm_released: bool = False
    # Optional caller-supplied 64-char hex SHA-256 content hash (honored only
    # when --trust-caller-mm-hashes is enabled).
    content_hash: Optional[str] = None
    # True when identity/pad_values derive from a trusted caller content_hash;
    # keeps identity independent of processor_fingerprint across T/kv-lookup/P/D.
    uses_canonical_caller_identity: bool = False

    def __post_init__(self) -> None:
        if self.hash is not None and not 0 <= self.hash <= _MM_HASH_MASK:
            # retain full artifact fingerprints before narrowing the wire field
            self.set_hash(self.hash)

    def __getattr__(self, name: str) -> MultimodalDataValue:
        if name in self.model_specific_data:
            return self.model_specific_data[name]

        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'"
        )

    def __setattr__(self, name: str, value: MultimodalDataValue) -> None:
        if name in self.__struct_fields__:
            if name == "hash" and isinstance(value, int):
                value &= _MM_HASH_MASK
            msgspec.Struct.__setattr__(self, name, value)
        else:
            self.model_specific_data[name] = value

    def __setitem__(self, key: str, value: MultimodalDataValue) -> None:
        setattr(self, key, value)

    def set(self, key: str, value: MultimodalDataValue) -> None:
        self.__setitem__(key, value)

    def set_hash(self, hash_value: int) -> None:
        self.hash = hash_value
        # Preserve the full incoming value before the legacy field masks it.
        self.set_identity(self._input_identity(hash_value))
        self.hash = hash_value

    def set_identity(self, identity: bytes) -> None:
        """Adopt a full 32-byte digest and derive four 62-bit pad sentinels.

        ``hash`` keeps a compatibility scalar, never the embedding-cache key.
        The radix key binds the full identity independently of these sentinels.
        """
        if len(identity) != _MM_IDENTITY_BYTES:
            raise ValueError(
                f"multimodal identity must be {_MM_IDENTITY_BYTES} bytes, "
                f"got {len(identity)}"
            )
        self.identity = bytes(identity)
        self.hash = int.from_bytes(identity[:8], byteorder="big", signed=False)
        self.pad_values = _compute_pad_values(self.identity)
        self.pad_value = self.pad_values[0]

    @property
    def cache_key(self) -> bytes:
        """The full identity, shared by embedding caching and batch dedup."""
        self.set_pad_value()
        return self.identity

    def clear_identity(self) -> None:
        """Invalidate all derived state after slicing or replacing a feature."""
        self.hash = self.identity = self.pad_value = self.pad_values = None
        self.uses_canonical_caller_identity = False

    def set_canonical_caller_identity(self, content_hash: str) -> None:
        """Derive identity and pad sentinels strictly from modality and caller SHA-256 hash."""
        normalized = validate_caller_mm_hash(content_hash)
        self.content_hash = normalized
        self.processor_fingerprint = None
        self.uses_canonical_caller_identity = True
        self.set_identity(compute_canonical_mm_identity(self.modality, normalized))

    def bind_processor_fingerprint(self, fingerprint: str) -> bool:
        """Scope caches to the serving processor, once per request-owned item."""
        from sglang.srt.multimodal.cache.digest import structured_digest

        if self.uses_canonical_caller_identity:
            return False
        if self.processor_fingerprint == fingerprint:
            return False
        if self.processor_fingerprint is not None:
            raise ValueError("Multimodal item belongs to a different processor")
        self.processor_fingerprint = fingerprint
        if self.identity is not None:
            self.set_identity(
                structured_digest(("processor", fingerprint, self.identity))
            )
        return True

    def padding_values(self) -> Tuple[int, ...]:
        return self.pad_values or (self.pad_value,)

    def padding_sequence(self, length: int) -> List[int]:
        values = self.padding_values()
        repeats, remainder = divmod(length, len(values))
        return list(values) * repeats + list(values[:remainder])

    def set_pad_value(self):
        if self.identity is not None:
            if self.pad_value is None:
                self.set_identity(self.identity)
            return

        hash_hint = self.hash
        self.set_identity(self._input_identity(hash_hint))
        if hash_hint is not None:
            self.hash = hash_hint

    def _input_identity(self, hash_hint: Optional[int]) -> bytes:
        from sglang.srt.multimodal.cache.identity import (
            resolve_multimodal_item_identity,
        )

        return resolve_multimodal_item_identity(
            existing_hash=hash_hint,
            feature=self.feature,
            precomputed_embeddings=self.precomputed_embeddings,
            modality=self.modality.name,
            input_format=self.format.name,
            metadata=self.model_specific_data,
            namespace=self.processor_fingerprint,
        )

    def is_modality(self, modality: Modality) -> bool:
        return self.modality == modality

    def is_audio(self):
        return self.modality == Modality.AUDIO

    def is_image(self):
        return self.modality == Modality.IMAGE

    def raw_vit_patch_count(self) -> int:
        if not (self.is_image() or self.is_video()) or (
            self.precomputed_embeddings is not None
            or self.format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING
        ):
            return 0
        keys = (
            ("video_grid_thw",)
            if self.is_video()
            else ("image_grid_thw", "image_grid_hws")
        )
        for key in keys:
            grid = self.model_specific_data.get(key)
            if grid is None:
                continue
            if isinstance(grid, torch.Tensor):
                grid = grid.detach().cpu().numpy()
            grid = np.atleast_2d(grid)
            dims = (2, 3) if key == "image_grid_hws" else (3,)
            if (
                grid.ndim != 2
                or grid.shape[1] not in dims
                or grid.size == 0
                or not np.issubdtype(grid.dtype, np.integer)
                or np.any(grid <= 0)
            ):
                raise ValueError(f"Invalid {key} for the configured ViT patch budget")
            return sum(math.prod(map(int, row)) for row in grid)
        raise ValueError(
            f"The configured ViT patch budget requires a patch grid for "
            f"each raw {self.modality.name.lower()} from the processor."
        )

    def is_video(self):
        return self.modality == Modality.VIDEO

    def is_valid(self) -> bool:
        return self.is_image() or self.is_video() or self.is_audio()

    def validate(self):
        ...
        # TODO

    @staticmethod
    def from_dict(obj: dict):
        kwargs = dict(obj)
        modality = kwargs.pop("modality")
        if isinstance(modality, str):
            modality = Modality[modality]
        ret = MultimodalDataItem(modality=modality, **kwargs)
        ret.validate()
        return ret

    def has_cuda_ipc_proxy(self):
        return (
            isinstance(self.feature, CudaIpcTensorTransportProxy)
            or isinstance(self.precomputed_embeddings, CudaIpcTensorTransportProxy)
            or any(
                isinstance(value, CudaIpcTensorTransportProxy)
                for value in self.model_specific_data.values()
            )
        )

    def reconstruct(self, target_device: int, ipc_consumer_count: int = 1):
        """materialize cuda ipc proxy tensors in-place on target_device"""
        if isinstance(self.feature, CudaIpcTensorTransportProxy):
            consumer_count = self._resolve_transport_consumer_count(
                self.feature, ipc_consumer_count
            )
            if consumer_count == 1:
                self.feature = self.feature.reconstruct_on_target_device(target_device)
            else:
                self.feature = self.feature.reconstruct_on_target_device(
                    target_device, consumer_count=consumer_count
                )
        if isinstance(self.precomputed_embeddings, CudaIpcTensorTransportProxy):
            self.precomputed_embeddings = (
                self.precomputed_embeddings.reconstruct_on_target_device(target_device)
            )
        for extra_key in self.model_specific_data:
            if extra_key == RETAINED_CUDA_IPC_FEATURE_PROXY_KEY:
                continue
            if isinstance(
                self.model_specific_data[extra_key], CudaIpcTensorTransportProxy
            ):
                extra_data = self.model_specific_data[
                    extra_key
                ].reconstruct_on_target_device(target_device)
                self.model_specific_data[extra_key] = extra_data

    def can_defer_cuda_ipc_feature_reconstruction(self) -> bool:
        """Whether a DP-aware model will materialize this feature lazily.

        Hashing and pad-value generation must already have completed on the
        tokenizer worker.  Any additional IPC proxy would still need eager
        reconstruction, so keep the narrow fast path feature-only.
        """
        return (
            self.model_specific_data.get(
                DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, False
            )
            and self.hash is not None
            and self.pad_value is not None
            and isinstance(self.feature, CudaIpcTensorTransportProxy)
            and not isinstance(self.precomputed_embeddings, CudaIpcTensorTransportProxy)
            and not any(
                isinstance(value, CudaIpcTensorTransportProxy)
                for value in self.model_specific_data.values()
            )
        )

    def set_embedding_pool_lease(self, lease: Any) -> None:
        """Attach a non-serialized EmbeddingPool slot lease outside model_specific_data."""
        self.__dict__["_embedding_pool_lease"] = lease

    def get_embedding_pool_lease(self) -> Any:
        """Return the attached EmbeddingPool slot lease, if any."""
        return self.__dict__.get("_embedding_pool_lease")

    def clear_embedding_pool_lease(self) -> bool:
        """Drop this item's reference to any EmbeddingPool slot lease."""
        return self.__dict__.pop("_embedding_pool_lease", None) is not None

    def __copy__(self) -> MultimodalDataItem:
        copied = msgspec.structs.replace(self)
        lease = self.get_embedding_pool_lease()
        if lease is not None:
            copied.set_embedding_pool_lease(lease)
        return copied

    def release_transport_proxies(self, consumer_count: int = 1) -> None:
        """Best-effort release of proxies left by an abandoned request."""
        retained_proxy = self.model_specific_data.pop(
            RETAINED_CUDA_IPC_FEATURE_PROXY_KEY, None
        )
        self.model_specific_data.pop(CUDA_IPC_FEATURE_COPY_EVENT_KEY, None)
        values = [self.feature, self.precomputed_embeddings, retained_proxy]
        values.extend(self.model_specific_data.values())
        for value in values:
            if not isinstance(value, CudaIpcTensorTransportProxy):
                continue
            count = self._resolve_transport_consumer_count(value, consumer_count)
            try:
                value.release_without_reconstruction(count)
            except Exception:
                logger.warning(
                    "Failed to release an abandoned multimodal transport proxy",
                    exc_info=True,
                )
        if self.clear_embedding_pool_lease():
            # Drop the zero-copy view so a recycled pool segment cannot be read later.
            self.precomputed_embeddings = None

    @staticmethod
    def _resolve_transport_consumer_count(proxy, requested_count: int) -> int:
        """Clamp a group acknowledgement to the proxy's actual consumer set."""
        proxy_count = getattr(
            proxy,
            "total_consumer_count",
            getattr(proxy, "consumer_count", requested_count),
        )
        return min(requested_count, proxy_count)


def set_mm_item_pad_values(
    items: Sequence[MultimodalDataItem],
    *,
    preprocess_cache_enabled: Optional[bool] = None,
) -> None:
    """Populate identity and pad sentinels across items with one batched GPU hash sync."""
    pending: list[tuple[MultimodalDataItem, Optional[int]]] = []
    for item in items:
        if item.identity is not None:
            if item.pad_value is None:
                item.set_identity(item.identity)
            continue
        pending.append((item, item.hash))
    if not pending:
        return

    from sglang.srt.multimodal.cache.identity import resolve_multimodal_item_identities

    identities = resolve_multimodal_item_identities(
        [
            {
                "existing_hash": hash_hint,
                "feature": item.feature,
                "precomputed_embeddings": item.precomputed_embeddings,
                "modality": item.modality.name,
                "input_format": item.format.name,
                "metadata": item.model_specific_data,
                "namespace": item.processor_fingerprint,
            }
            for item, hash_hint in pending
        ],
        preprocess_cache_enabled=preprocess_cache_enabled,
    )
    for (item, hash_hint), identity in zip(pending, identities):
        item.set_identity(identity)
        if hash_hint is not None:
            item.hash = hash_hint


def _padding_binds_item(*, ids: np.ndarray, item: MultimodalDataItem) -> bool:
    if not isinstance(item.identity, bytes) or len(item.identity) != 32:
        return False
    # Recomputed from the identity, so scalar or overridden padding never binds.
    cycle = np.asarray(_compute_pad_values(item.cache_key), dtype=np.int64)
    for start, end in item.offsets:
        length = end - start + 1
        # A shorter span holds less than the full 248-bit sentinel cycle.
        if length < cycle.size:
            return False
        tail_len = length % cycle.size
        tail = ids[end + 1 - tail_len : end + 1]
        cycles = ids[start : end + 1 - tail_len].reshape(-1, cycle.size)
        if not ((cycles == cycle).all() and (tail == cycle[:tail_len]).all()):
            return False
    return True


def media_kv_namespace_identities(
    *,
    input_ids: Optional[Sequence[int]],
    mm_items: Sequence[MultimodalDataItem],
) -> Optional[Tuple[bytes, ...]]:
    """Identities the KV namespace must name because the padded prompt does not.

    The longest run of trailing items is left out when each of their spans holds
    a full cycle of the sentinels derived from that item's identity, every span
    lies after all leading items, and no other sentinel id follows the leading
    items. Requests in one namespace then share their leading media, and tokens
    alone tell the trailing media apart. None means the prompt needs no
    namespace; () means it holds sentinel ids that belong to no item.
    """
    all_identities = tuple(item.cache_key for item in mm_items)
    if input_ids is None:
        return all_identities or None
    ids = (
        np.frombuffer(input_ids, dtype=np.int64)
        if isinstance(input_ids, array) and input_ids.typecode == "q"
        else np.asarray(input_ids, dtype=np.int64)
    )
    if not mm_items:
        has_sentinel = ids.size > 0 and int(ids.max()) >= MM_PAD_SHIFT_VALUE
        return () if has_sentinel else None

    # Reject malformed, overlapping and reordered spans before slicing the
    # actual prompt. Even two identical items must not own the same sentinel.
    cursor = 0
    unowned = ids >= MM_PAD_SHIFT_VALUE
    for item in mm_items:
        if not isinstance(item.offsets, (tuple, list)) or not item.offsets:
            return all_identities
        for offset in item.offsets:
            if not isinstance(offset, (tuple, list)) or len(offset) != 2:
                return all_identities
            start, end = offset
            if (
                type(start) is not int
                or type(end) is not int
                or not cursor <= start <= end < ids.size
            ):
                return all_identities
            unowned[start : end + 1] = False
            cursor = end + 1
    if unowned.any():
        return all_identities

    num_leading = len(mm_items)
    for item in reversed(mm_items):
        if not _padding_binds_item(ids=ids, item=item):
            break
        num_leading -= 1
    return all_identities[:num_leading] or None


class MultimodalProcessorOutput(
    msgspec.Struct, kw_only=True, dict=True, array_like=True, weakref=True
):
    """Raw output from multimodal processors before scheduler-side preparation (pad, hash).

    This is the typed replacement for the dict previously returned by
    ``BaseMultimodalProcessor.process_mm_data_async``.  Preprocessed inputs may
    already carry ``pad_value`` and ``hash`` to avoid hashing the same tensor once
    per scheduler TP rank.
    """

    mm_items: List[MultimodalDataItem]
    input_ids: Optional[List[int]] = None
    padded_input_ids: Optional[List[int]] = None

    # image
    im_token_id: Optional[int] = None
    im_start_id: Optional[int] = None
    im_end_id: Optional[int] = None
    slice_start_id: Optional[int] = None
    slice_end_id: Optional[int] = None

    # video
    video_token_id: Optional[int] = None

    # audio
    audio_token_id: Optional[int] = None
    audio_start_id: Optional[int] = None
    audio_end_id: Optional[int] = None

    # QWen2-VL related
    mrope_positions: Optional[torch.Tensor] = None
    mrope_position_delta: Optional[torch.Tensor] = None

    # Moss-VL related
    vision_position_ids: Optional[torch.Tensor] = None
    media_nums_per_sample: Optional[List[int]] = None
    visible_frame_counts: Optional[torch.Tensor] = None

    # for transformers-compatibility
    token_type_ids: Optional[torch.Tensor] = None

    # Appending media leaves earlier model inputs, positions and attention
    # unchanged. A processor clears it when the model cross-attends to a
    # request-wide encoder state.
    has_causal_image_positions: bool = True

    # A ClassVar, so it never goes on the wire. A processor's subclass sets it to
    # have wrap_shm_features also move large model_specific_data tensors to SHM.
    shm_model_specific_data: ClassVar[bool] = False

    causal_media_prefix: bool = False

    def map_object_fields(
        self, transform: Callable[[list], list]
    ) -> MultimodalProcessorOutput:
        """Copy with transform applied to every item's object-typed values.

        transform sees the values of all items in one list, in a fixed order,
        and returning that list unchanged returns self.
        """
        values = [
            value
            for item in self.mm_items
            for value in (
                item.feature,
                item.precomputed_embeddings,
                *item.model_specific_data.values(),
            )
        ]
        new_values = transform(values)
        if new_values is values:
            return self
        new_values = iter(new_values)
        mm_items = []
        for item in self.mm_items:
            new_item = msgspec.structs.replace(
                item,
                feature=next(new_values),
                precomputed_embeddings=next(new_values),
                model_specific_data={
                    key: next(new_values) for key in item.model_specific_data
                },
            )
            lease = item.get_embedding_pool_lease()
            if lease is not None:
                new_item.set_embedding_pool_lease(lease)
            mm_items.append(new_item)
        new_output = msgspec.structs.replace(self, mm_items=mm_items)
        wrapper_lease = self.__dict__.get("_embedding_pool_lease")
        if wrapper_lease is not None:
            new_output.__dict__["_embedding_pool_lease"] = wrapper_lease
        return new_output

    @staticmethod
    def build_padded_input_ids(input_ids, mm_items: List[MultimodalDataItem]):
        """pad the input_ids with mm_items if it's not already padded"""
        if input_ids is None or not mm_items:
            return None

        for item in mm_items:
            if item.pad_value is None or item.offsets is None:
                return None

        if isinstance(input_ids, torch.Tensor):
            padded_input_ids = input_ids.flatten().tolist()
        else:
            padded_input_ids = list(input_ids)

        for item in mm_items:
            for start, end in item.offsets:
                padded_input_ids[start : end + 1] = item.padding_sequence(
                    end - start + 1
                )
        return padded_input_ids

    @staticmethod
    def check_token_offsets(input_ids, mm_items: List[MultimodalDataItem]) -> None:
        """Check that item offsets lie inside the pre-padding ids and do not
        overlap: the forward reads each token's modality from them."""
        if input_ids is None or not mm_items:
            return
        if isinstance(input_ids, torch.Tensor):
            num_tokens = input_ids.numel()
        else:
            num_tokens = len(flatten_nested_list(input_ids))
        covered = bytearray(num_tokens)
        for item in mm_items:
            for start, end in item.offsets or ():
                if start < 0 or end < start or end >= num_tokens:
                    raise ValueError(
                        "Invalid multimodal token offsets: "
                        f"offset=({start}, {end}), num_tokens={num_tokens}"
                    )
                if any(covered[start : end + 1]):
                    raise ValueError(
                        f"Overlapping multimodal token offsets at ({start}, {end})"
                    )
                covered[start : end + 1] = b"\x01" * (end - start + 1)


class InitialReasoningState:
    """Single-source 3-state initial reasoning boundary computed at serving ingress."""

    CLOSED = "closed"
    OPEN = "open"
    SELF_OPENED = "self_opened"
    ALL = (CLOSED, OPEN, SELF_OPENED)


InitialReasoningStateType: TypeAlias = Literal["closed", "open", "self_opened"]


class BaseFinishReason:
    def to_json(self):
        raise NotImplementedError()


class FINISH_MATCHED_TOKEN(BaseFinishReason):
    def __init__(self, matched: Union[int, List[int]]):
        super().__init__()
        self.matched = matched

    def to_json(self):
        return {
            "type": "stop",  # to match OpenAI API's return value
            "matched": self.matched,
        }


class FINISH_MATCHED_STR(BaseFinishReason):
    def __init__(self, matched: str, trim_suffix_len: Optional[int] = None):
        super().__init__()
        self.matched = matched
        self.trim_suffix_len = trim_suffix_len

    def to_json(self):
        data: Dict[str, Any] = {
            "type": "stop",  # to match OpenAI API's return value
            "matched": self.matched,
        }
        if self.trim_suffix_len is not None:
            data["_trim_suffix_len"] = self.trim_suffix_len
        return data


class FINISHED_MATCHED_REGEX(BaseFinishReason):
    def __init__(
        self,
        matched: str,
        matched_text: Optional[str] = None,
        trim_suffix_len: Optional[int] = None,
    ):
        super().__init__()
        self.matched = matched
        self.matched_text = matched_text
        self.trim_suffix_len = trim_suffix_len

    def to_json(self):
        data: Dict[str, Any] = {
            "type": "stop",  # to match OpenAI API's return value
            "matched": self.matched,
        }
        if self.matched_text is not None:
            data["_trim_str"] = self.matched_text
        if self.trim_suffix_len is not None:
            data["_trim_suffix_len"] = self.trim_suffix_len
        return data


class FINISH_LENGTH(BaseFinishReason):
    def __init__(self, length: int, ignored_stop_position: Optional[int] = None):
        super().__init__()
        self.length = length
        self.ignored_stop_position = ignored_stop_position

    def to_json(self):
        position = self.ignored_stop_position
        return {
            "type": "length",  # to match OpenAI API's return value
            "length": self.length,
            "ignored_stop": None if position is None else {"position": position},
        }


class FINISH_ABORT(BaseFinishReason):
    def __init__(self, message=None, status_code=None, err_type=None):
        super().__init__()
        self.message = message or "Aborted"
        self.status_code = status_code
        self.err_type = err_type

    def to_json(self):
        return {
            "type": "abort",
            "message": self.message,
            "status_code": self.status_code,
            "err_type": self.err_type,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class TokenIdRows:
    """A batch ``token_ids_logprobs`` entry with its own ids for each scored row."""

    rows: List[List[int]]


@dataclasses.dataclass
class MultimodalInputs:
    """The multimodal data related inputs."""

    # items of data
    mm_items: List[MultimodalDataItem]
    padded_input_ids: Optional[List[int]] = None
    image_pad_len: Optional[list] = None
    num_image_tokens: Optional[int] = None

    # image
    im_token_id: Optional[int] = None
    im_start_id: Optional[int] = None
    im_end_id: Optional[int] = None
    slice_start_id: Optional[int] = None
    slice_end_id: Optional[int] = None

    # video
    video_token_id: Optional[int] = None

    # audio
    audio_token_id: Optional[int] = None
    audio_start_id: Optional[int] = None
    audio_end_id: Optional[int] = None

    # QWen2-VL related
    mrope_positions: Optional[torch.Tensor] = None
    mrope_position_delta: Optional[torch.Tensor] = None
    mrope_position_delta_repeated_cache: Optional[torch.Tensor] = None
    mrope_position_delta_device_cache: Optional[torch.Tensor] = None

    # Moss-VL related
    vision_position_ids: Optional[torch.Tensor] = None
    media_nums_per_sample: Optional[List[int]] = None
    visible_frame_counts: Optional[torch.Tensor] = None

    has_causal_image_positions: bool = True
    causal_media_prefix: bool = False

    # LLaVA models: the start position of each padded image
    image_offsets: Optional[List[int]] = None

    # exclusive token position before which streaming-session media payloads
    # were evicted; stays 0 for non-session and non-evicted requests
    released_mm_before_pos: int = 0

    def get_mrope_position_delta_on_device(self, device) -> torch.Tensor:
        # Rebuilding this from Python ints every decode step costs a blocking H2D copy.
        if self.mrope_position_delta_device_cache is None:
            self.mrope_position_delta_device_cache = self.mrope_position_delta.reshape(
                1
            ).to(device=device, dtype=torch.int64)
        return self.mrope_position_delta_device_cache

    @staticmethod
    def fit_mrope_positions(positions: torch.Tensor, length: int) -> torch.Tensor:
        """``positions`` cut to ``length`` tokens, or extended to it with text
        positions after its last."""
        positions = positions[:, :length]
        start = positions.max() + 1 if positions.numel() else 0
        text = torch.arange(
            length - positions.shape[1], dtype=positions.dtype, device=positions.device
        ).expand(3, -1)
        return torch.cat([positions, text + start], dim=1)

    def release_features(self):
        """Release feature tensors to free GPU memory."""
        for item in self.mm_items:
            try:
                # Release both deferred features that were never used and
                # borrowed features retained for possible re-prefill.
                item.release_transport_proxies()
            except Exception:
                logger.warning(
                    "Failed to release an unused multimodal feature transport",
                    exc_info=True,
                )
            finally:
                item.feature = None

    def offload_embedding_pool_views(self) -> None:
        """Copy pool-backed embeddings to host and free their EmbeddingPool slots."""
        for item in self.mm_items:
            if item.get_embedding_pool_lease() is None:
                continue
            precomputed = item.precomputed_embeddings
            if isinstance(precomputed, torch.Tensor):
                # Synchronous copy, so the slot is freed only after the bytes left it.
                item.precomputed_embeddings = precomputed.to("cpu", copy=True)
            item.keep_device_embedding = False
            item.clear_embedding_pool_lease()

    @staticmethod
    def from_processor_output(
        obj: MultimodalProcessorOutput, *, requires_mm_token_modalities: bool = False
    ):
        mm_items = obj.mm_items
        assert isinstance(mm_items, list)
        mm_items = [item for item in mm_items if item.is_valid()]

        # try reconstructing from cuda-ipc
        reconstruct_device = None
        try:
            for mm_item in mm_items:
                # Only the encoder pins an item to a rank; drop a pin from the input.
                mm_item.model_specific_data.pop(DP_ENCODER_RANK_KEY, None)
                if (
                    mm_item.has_cuda_ipc_proxy()
                    and not mm_item.can_defer_cuda_ipc_feature_reconstruction()
                ):
                    if reconstruct_device is None:
                        reconstruct_device = torch.cuda.current_device()
                    mm_item.reconstruct(reconstruct_device)
        except BaseException:
            for mm_item in mm_items:
                mm_item.release_transport_proxies()
            raise

        if envs.SGLANG_MM_BUFFER_SIZE_MB.get() > 0:
            # Multi-modal feature hashing optimization:
            # When SGLANG_MM_BUFFER_SIZE_MB > 0, we temporarily move feature tensors to GPU
            # for faster hash computation, while avoiding OOM issues.
            from sglang.srt.managers.mm_utils import (
                init_feature_buffer,
                is_feature_buffer_initialized,
                reset_buffer_offset,
                try_add_to_buffer,
            )
            from sglang.srt.multimodal.packed_pixels import has_packed_pixel_patches

            # The hashing buffer is a float32 view, so uint8 pixels must bypass it
            # to preserve their dtype for device-side unpacking.
            bufferable_items = [
                item
                for item in mm_items
                if isinstance(item.feature, torch.Tensor)
                and item.feature.dtype != torch.uint8
                and not has_packed_pixel_patches(item)
            ]
            if bufferable_items:
                device = (
                    torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
                )
                if not is_feature_buffer_initialized():
                    init_feature_buffer(device)
                reset_buffer_offset()
                for item in bufferable_items:
                    item.feature = try_add_to_buffer(item.feature)

        if requires_mm_token_modalities:
            MultimodalProcessorOutput.check_token_offsets(obj.input_ids, mm_items)

        set_mm_item_pad_values(mm_items)

        from sglang.srt.mem_cache.events import register_mm_routing_labels

        register_mm_routing_labels(mm_items)

        if envs.SGLANG_MM_BUFFER_SIZE_MB.get() > 0:
            for item in mm_items:
                if isinstance(item.feature, torch.Tensor):
                    item.feature = item.feature.to("cpu", non_blocking=True)

        mm_inputs = MultimodalInputs(
            mm_items=mm_items,
            padded_input_ids=obj.padded_input_ids,
            has_causal_image_positions=obj.has_causal_image_positions,
        )
        optional_args = [
            "mrope_positions",
            "mrope_position_delta",
            "im_token_id",
            "im_start_id",
            "im_end_id",
            "video_token_id",
            "slice_start_id",
            "slice_end_id",
            "audio_start_id",
            "audio_end_id",
            "audio_token_id",
            "vision_position_ids",
            "media_nums_per_sample",
            "visible_frame_counts",
        ]
        for arg in optional_args:
            val = getattr(obj, arg, None)
            if val is not None:
                setattr(mm_inputs, arg, val)

        mm_inputs.causal_media_prefix = obj.causal_media_prefix
        return mm_inputs

    def contains_image_inputs(self) -> bool:
        return any(item.is_image() for item in self.mm_items)

    def contains_video_inputs(self) -> bool:
        return any(item.is_video() for item in self.mm_items)

    def contains_audio_inputs(self) -> bool:
        return any(item.is_audio() for item in self.mm_items)

    def contains_mm_input(self) -> bool:
        return any(True for item in self.mm_items if item.is_valid())

    @cached_property
    def _vit_item_costs(self) -> List[int]:
        return [item.raw_vit_patch_count() for item in self.mm_items]

    def vit_patch_tokens(self, start: int = 0, end: Optional[int] = None) -> int:
        if end is None:
            return sum(self._vit_item_costs)
        if start >= end:
            return 0
        # The encoder's multi-span fallback may encode a whole modality together.
        # Single-span image items are encoded independently on overlap.
        total = 0
        for modality in (Modality.IMAGE, Modality.VIDEO):
            group = [
                (item.offsets, cost)
                for item, cost in zip(self.mm_items, self._vit_item_costs)
                if cost and item.modality == modality
            ]
            touched = sum(
                cost
                for spans, cost in group
                if not spans or any(a < end and b >= start for a, b in spans)
            )
            if touched and any(spans and len(spans) > 1 for spans, _ in group):
                touched = sum(cost for _, cost in group)
            total += touched
        return total

    def compute_mm_token_counts(self) -> Tuple[int, int, int]:
        """Count prompt tokens consumed by each modality (image, audio, video).

        A modality's token count is the total span covered by its items'
        offsets. Returns a (image_tokens, audio_tokens, video_tokens) tuple.
        """
        image_tokens = audio_tokens = video_tokens = 0
        for item in self.mm_items:
            if not item.offsets:
                continue
            num_tokens = sum(end - start + 1 for start, end in item.offsets)
            if item.is_image():
                image_tokens += num_tokens
            elif item.is_audio():
                audio_tokens += num_tokens
            elif item.is_video():
                video_tokens += num_tokens
        return image_tokens, audio_tokens, video_tokens

    def merge(self, other: MultimodalInputs):
        self.has_causal_image_positions &= other.has_causal_image_positions
        self.causal_media_prefix &= other.causal_media_prefix
        if other.released_mm_before_pos > self.released_mm_before_pos:
            self.released_mm_before_pos = other.released_mm_before_pos
        self.__dict__.pop("_vit_item_costs", None)

        if other.image_offsets is not None:
            self.image_offsets = (self.image_offsets or []) + other.image_offsets

        # args needed to be merged
        optional_args = [
            "mm_items",
            "image_pad_len",
        ]
        for arg in optional_args:
            self_arg = getattr(self, arg, None)
            if self_arg is not None:
                setattr(self, arg, self_arg + getattr(other, arg))

        mrope_positions = self.mrope_positions
        if mrope_positions is not None:
            if other.mrope_positions is None:
                self.mrope_positions = mrope_positions
            else:
                self.mrope_positions = torch.cat(
                    [self.mrope_positions, other.mrope_positions], dim=1
                )

        mrope_position_delta = self.mrope_position_delta
        if mrope_position_delta is not None:
            if other.mrope_position_delta is None:
                self.mrope_position_delta = mrope_position_delta
            else:
                self.mrope_position_delta = torch.cat(
                    [self.mrope_position_delta, other.mrope_position_delta], dim=0
                )

        for key, val in other.__dict__.items():
            if "_id" in key:
                # set token_ids
                if getattr(self, key, None) is None:
                    setattr(self, key, getattr(other, key, None))
        # other args would be kept intact
