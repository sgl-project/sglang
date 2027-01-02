"""
Multi-modality utils
"""

import copy
import errno
import hashlib
import logging
import mmap
import os
import sys
from abc import abstractmethod
from array import array
from collections import defaultdict
from multiprocessing import resource_tracker, shared_memory
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import msgspec
import numpy as np
import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.io_struct import (
    BaseBatchReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    decode_object_fields,
)

# Preserve the existing initialization import for downstream callers.
from sglang.srt.managers.mm_schedule import (
    DataEmbeddingFunc,
    get_embedding_and_mask,
)
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.req_types import (
    canonical_mm_pad_value as canonical_mm_pad_value,
)
from sglang.srt.managers.req_types import (
    canonical_mm_pad_values as canonical_mm_pad_values,
)
from sglang.srt.managers.req_types import (
    compute_canonical_mm_identity as compute_canonical_mm_identity,
)
from sglang.srt.managers.req_types import (
    validate_caller_mm_hash as validate_caller_mm_hash,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.multimodal.cache.digest import structured_digest, structured_digests
from sglang.srt.multimodal.cache.preprocess_cache import (
    VIDEO_CACHE_MAX_ENTRY_FRACTION,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.multimodal.transport.host_copy import (
    MIN_STAGED_H2D_BYTES,
    track_shm_mapping,
)
from sglang.srt.multimodal.transport.paired_shm_cache import (
    FIELD_FEATURE,
    FIELD_PRECOMPUTED_EMBEDDINGS,
    CachedShmFeatureRef,
    ShmFeatureSenderCache,
    get_mm_shm_receiver_cache,
    make_feature_cache_key,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_server_args,
    get_serving,
)
from sglang.srt.utils import (
    assert_int64_array,
    flatten_nested_list,
    print_warning_once,
)
from sglang.srt.utils.stale_shm_cleanup import make_shm_name

logger = logging.getLogger(__name__)

_GPU_FEATURE_BUFFER: Optional[torch.Tensor] = None
_BUFFER_OFFSET = 0

_is_default_tensor_transport = None


def init_feature_buffer(device):
    global _GPU_FEATURE_BUFFER, _BUFFER_OFFSET
    if (
        device == "cpu"
        or envs.SGLANG_MM_BUFFER_SIZE_MB.get() == 0
        or _GPU_FEATURE_BUFFER is not None
    ):
        return
    try:
        size_mb = envs.SGLANG_MM_BUFFER_SIZE_MB.get()
        num_elements = int(size_mb * 1024 * 1024 / 4)
        _GPU_FEATURE_BUFFER = torch.empty(
            num_elements, dtype=torch.float32, device=device
        )
        logger.info(f"Preallocated {size_mb}MB GPU buffer")
    except RuntimeError:
        _GPU_FEATURE_BUFFER = None


def reset_buffer_offset():
    global _BUFFER_OFFSET
    _BUFFER_OFFSET = 0


def is_feature_buffer_initialized():
    global _GPU_FEATURE_BUFFER
    if _GPU_FEATURE_BUFFER is None:
        return False
    return True


def try_add_to_buffer(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    global _BUFFER_OFFSET

    if _GPU_FEATURE_BUFFER is None:
        return tensor

    tensor_size = tensor.numel()

    if _BUFFER_OFFSET + tensor_size <= _GPU_FEATURE_BUFFER.numel():
        buffer_view = _GPU_FEATURE_BUFFER[_BUFFER_OFFSET : _BUFFER_OFFSET + tensor_size]
        buffer_view.copy_(tensor.flatten(), non_blocking=True)
        result = buffer_view.view(tensor.shape)
        _BUFFER_OFFSET += tensor_size
        return result
    else:
        return tensor


def apply_canonical_caller_mm_hashes(
    mm_inputs: MultimodalProcessorOutput,
    mm_hashes: Optional[Union[str, Sequence[str]]] = None,
    *,
    trust_caller_mm_hashes: bool = True,
) -> bool:
    """Apply validated caller SHA-256 hashes to multimodal items when trusted.

    Returns True if any item's identity/pad values were updated from a caller hash.
    """
    if not trust_caller_mm_hashes:
        return False

    request_hashes: Optional[List[str]] = None
    if mm_hashes is not None:
        if isinstance(mm_hashes, str):
            request_hashes = [mm_hashes]
        elif isinstance(mm_hashes, (bytes, bytearray)) or not isinstance(
            mm_hashes, Sequence
        ):
            raise ValueError(
                "mm_hashes must be a sequence of 64-char hex SHA-256 strings"
            )
        else:
            request_hashes = list(mm_hashes)

        if len(request_hashes) != len(mm_inputs.mm_items):
            raise ValueError(
                f"mm_hashes has {len(request_hashes)} entries for "
                f"{len(mm_inputs.mm_items)} multimodal items"
            )

    changed = False
    for index, item in enumerate(mm_inputs.mm_items):
        req_hash = (
            validate_caller_mm_hash(request_hashes[index])
            if request_hashes is not None
            else None
        )
        item_hash = (
            validate_caller_mm_hash(item.content_hash)
            if item.content_hash is not None
            else None
        )
        if req_hash is not None and item_hash is not None and req_hash != item_hash:
            raise ValueError(
                f"mm_hashes[{index}] disagrees with multimodal item content_hash"
            )
        chosen = req_hash if req_hash is not None else item_hash
        if chosen is not None:
            item.set_canonical_caller_identity(chosen)
            changed = True

    if changed and mm_inputs.padded_input_ids is not None:
        mm_inputs.padded_input_ids = mm_inputs.build_padded_input_ids(
            mm_inputs.input_ids, mm_inputs.mm_items
        )
    return changed


_MM_METADATA_DIM_FIELDS = (
    ("grid_h", "n_llm_h"),
    ("grid_w", "n_llm_w"),
    ("vit_h", "n_vit_h"),
    ("vit_w", "n_vit_w"),
)


def parse_mm_metadata_items(
    mm_metadata: Sequence[Mapping[str, Any]],
    *,
    num_tokens: int,
    mm_hashes: Optional[Union[str, Sequence[str]]] = None,
) -> List[MultimodalDataItem]:
    """Validate metadata-only multimodal descriptors and build MultimodalDataItems."""
    if isinstance(mm_metadata, (str, bytes, bytearray)) or not isinstance(
        mm_metadata, Sequence
    ):
        raise ValueError(
            "mm_metadata must be a list of multimodal metadata descriptors."
        )

    request_hashes: Optional[List[str]] = None
    if mm_hashes is not None:
        if isinstance(mm_hashes, str):
            request_hashes = [mm_hashes]
        elif isinstance(mm_hashes, (bytes, bytearray)) or not isinstance(
            mm_hashes, Sequence
        ):
            raise ValueError(
                "mm_hashes must be a sequence of 64-char hex SHA-256 strings"
            )
        else:
            request_hashes = list(mm_hashes)
        if len(request_hashes) != len(mm_metadata):
            raise ValueError(
                f"mm_hashes has {len(request_hashes)} entries for "
                f"{len(mm_metadata)} multimodal items"
            )

    items: List[MultimodalDataItem] = []
    for index, entry in enumerate(mm_metadata):
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"mm_metadata[{index}] must be a mapping, got {type(entry).__name__}"
            )
        raw_modality = entry.get("modality")
        if not isinstance(raw_modality, str) or not raw_modality:
            raise ValueError(
                f"mm_metadata[{index}].modality must be a non-empty string"
            )
        modality = Modality.from_str(raw_modality)

        offset_start = entry.get("offset_start")
        offset_end = entry.get("offset_end")
        if type(offset_start) is not int or type(offset_end) is not int:
            raise ValueError(
                f"mm_metadata[{index}] offset_start and offset_end must be integers"
            )
        if offset_start < 0 or offset_end < offset_start or offset_end >= num_tokens:
            raise ValueError(
                f"Invalid multimodal token offsets at mm_metadata[{index}]: "
                f"offset=({offset_start}, {offset_end}), num_tokens={num_tokens}"
            )

        raw_hash = entry.get("content_hash")
        if raw_hash is None:
            raise ValueError(f"mm_metadata[{index}].content_hash is required")
        normalized_hash = validate_caller_mm_hash(raw_hash)
        if request_hashes is not None:
            req_hash = validate_caller_mm_hash(request_hashes[index])
            if req_hash != normalized_hash:
                raise ValueError(
                    f"mm_hashes[{index}] disagrees with mm_metadata[{index}].content_hash"
                )

        model_specific_data: Dict[str, Any] = {"metadata_only": True}
        for wire_key, internal_key in _MM_METADATA_DIM_FIELDS:
            dim = entry.get(wire_key)
            if dim is not None:
                if type(dim) is not int or dim <= 0:
                    raise ValueError(
                        f"mm_metadata[{index}].{wire_key} must be a positive integer"
                    )
                model_specific_data[internal_key] = dim

        item = MultimodalDataItem(
            modality=modality,
            feature=None,
            precomputed_embeddings=None,
            offsets=[(offset_start, offset_end)],
            model_specific_data=model_specific_data,
        )
        item.set_canonical_caller_identity(normalized_hash)
        items.append(item)

    items.sort(key=lambda item: item.offsets[0][0])
    prev_end = -1
    for item in items:
        start, end = item.offsets[0]
        if start <= prev_end:
            raise ValueError(
                f"Overlapping multimodal token offsets at ({start}, {end})"
            )
        prev_end = end

    return items


def build_metadata_only_mm_inputs(
    *,
    input_ids: Sequence[int],
    mm_metadata: Sequence[Mapping[str, Any]],
    trust_caller_mm_hashes: bool,
    mm_hashes: Optional[Union[str, Sequence[str]]] = None,
    im_token_id: Optional[int] = None,
    video_token_id: Optional[int] = None,
    audio_token_id: Optional[int] = None,
) -> Optional[MultimodalProcessorOutput]:
    """Construct MultimodalProcessorOutput directly from caller metadata descriptors."""
    if isinstance(mm_metadata, (str, bytes, bytearray)) or not isinstance(
        mm_metadata, Sequence
    ):
        raise ValueError(
            "mm_metadata must be a list of multimodal metadata descriptors."
        )
    if len(mm_metadata) == 0:
        return None
    if not trust_caller_mm_hashes:
        raise ValueError("mm_metadata requires --trust-caller-mm-hashes to be enabled.")

    mm_items = parse_mm_metadata_items(
        mm_metadata, num_tokens=len(input_ids), mm_hashes=mm_hashes
    )
    return MultimodalProcessorOutput(
        mm_items=mm_items,
        input_ids=list(input_ids),
        padded_input_ids=MultimodalProcessorOutput.build_padded_input_ids(
            input_ids, mm_items
        ),
        im_token_id=im_token_id,
        video_token_id=video_token_id,
        audio_token_id=audio_token_id,
    )


def join_padded_mm_turn(
    prefix: array, padded_turn: array, mm_inputs: MultimodalInputs
) -> array:
    """Append a padded turn to a saved prefix; encoder slots stay at position 0."""
    encoder_len = mm_inputs.num_image_tokens
    if encoder_len:
        return padded_turn[:encoder_len] + prefix + padded_turn[encoder_len:]
    return prefix + padded_turn


def duplicate_pad_mm_input_ids(
    input_ids: array,
    mm_inputs: MultimodalInputs,
    pad_input_ids_func: Callable[[array, MultimodalInputs], array],
    *,
    prefix_len: int = 0,
) -> array:
    """Validate and duplicate model-padded tokens for scheduler ownership."""
    # A session's saved prefix already contains the *previous* images' keys.
    # Both the new media list and its offsets describe only the appended turn.
    turn_ids = input_ids[prefix_len:] if prefix_len else input_ids
    padded_ids = pad_input_ids_func(turn_ids, mm_inputs)
    assert_int64_array(padded_ids, "pad_input_ids result")
    if prefix_len:
        return join_padded_mm_turn(input_ids[:prefix_len], padded_ids, mm_inputs)
    # Preserve scheduler ownership: no-op models return the unpadded input,
    # and other models can retain the result in multimodal metadata.
    return padded_ids[:]


def pad_mm_token_pairs(
    input_ids: array,
    mm_inputs: MultimodalInputs,
    *,
    data_token_pairs: Optional[List[Tuple[int, int]]],
    data_start_token_ids: Optional[List[int]] = None,
) -> array:
    """Pad enclosed tokens without mutating input_ids; record item start offsets.

    data_start_token_ids identifies new items, so slices can reuse an item's pad value.
    By default, every start token begins a new item.
    """
    if data_start_token_ids is None:
        data_start_token_ids = [s for s, _e in data_token_pairs]
    assert_int64_array(input_ids, "input_ids")
    pad_items = mm_inputs.mm_items
    mm_inputs.data_offsets = []
    if data_token_pairs is None:
        data_token_pairs = [mm_inputs.im_start_id, mm_inputs.im_end_id]
    if data_token_pairs is None:
        print_warning_once(
            "No data_token_pairs provided, RadixAttention might be influenced."
        )
        return input_ids
    start_token_ids = {s for s, _e in data_token_pairs}
    end_tokens_ids = {e for _s, e in data_token_pairs}

    padded_ids = array("q")
    last_idx = 0
    data_idx = -1

    # Start and end markers are distinct ids; a token matching both is treated as a start.
    ids_view = np.frombuffer(input_ids, dtype=np.int64)
    start_mask = np.zeros(len(ids_view), dtype=bool)
    for t in start_token_ids:
        if t is not None:
            start_mask |= ids_view == t
    end_mask = np.zeros(len(ids_view), dtype=bool)
    for t in end_tokens_ids:
        if t is not None:
            end_mask |= ids_view == t
    end_mask &= ~start_mask
    start_indices = np.flatnonzero(start_mask).tolist()
    end_indices = np.flatnonzero(end_mask).tolist()

    if len(start_indices) != len(end_indices):
        return input_ids

    for start_idx, end_idx in zip(start_indices, end_indices):
        padded_ids.extend(input_ids[last_idx : start_idx + 1])

        if input_ids[start_idx] in data_start_token_ids:
            data_idx += 1
            mm_inputs.data_offsets += [start_idx]

        if data_idx >= len(pad_items):
            data_idx = len(pad_items) - 1

        num_tokens = end_idx - start_idx - 1
        if num_tokens > 0:
            padded_ids.extend(pad_items[data_idx].padding_sequence(num_tokens))

        last_idx = end_idx

    padded_ids.extend(input_ids[last_idx:])

    assert len(input_ids) == len(padded_ids), "Length validation fails"
    return padded_ids


def _mm_placeholder_token_id(
    mm_inputs: MultimodalInputs, modality: Modality
) -> Optional[int]:
    if modality == Modality.IMAGE:
        return mm_inputs.im_token_id
    if modality == Modality.VIDEO:
        return mm_inputs.video_token_id
    if modality == Modality.AUDIO:
        return mm_inputs.audio_token_id
    return None


def pad_mm_tokens(input_ids: array, mm_inputs: MultimodalInputs) -> array:
    """Pad inclusive per-item offsets without mutating the input token array."""
    assert_int64_array(input_ids, "input_ids")
    if not input_ids or not mm_inputs.mm_items:
        return input_ids

    # as_tensor(array) walks and boxes every token. View a bulk copy instead,
    # keeping the original request's unpadded token buffer unchanged.
    padded_input_ids = input_ids[:]
    input_ids_tensor = torch.frombuffer(padded_input_ids, dtype=torch.int64)

    # Replace multimodal tokens using per-item offsets
    items_by_modality = defaultdict(list)
    for item in mm_inputs.mm_items:
        items_by_modality[item.modality].append(item)

    for modality, items in items_by_modality.items():
        token_id = _mm_placeholder_token_id(mm_inputs=mm_inputs, modality=modality)

        if not items or token_id is None:
            continue

        for i, item in enumerate(items):
            for start, end in items[i].offsets:
                # Auto-truncation can cut the prompt inside or before a span;
                # pad only the part that is still in the prompt.
                end = min(end + 1, len(padded_input_ids))
                if start < end:
                    input_ids_tensor[start:end] = torch.as_tensor(
                        item.padding_sequence(end - start),
                        dtype=input_ids_tensor.dtype,
                    )

    return padded_input_ids


class MultiModalityDataPaddingPattern:
    """
    Data tokens (like image tokens) often need special handling during padding
    to maintain model compatibility. This class provides the interface for
    implementing different padding strategies for data tokens
    """

    @abstractmethod
    def pad_input_tokens(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        """
        Replace data tokens with pad_values using native int64 arrays.
        Implementations must not mutate the original input.
        """
        pass


class MultiModalityDataPaddingPatternTokenPairs(MultiModalityDataPaddingPattern):
    """In this pattern, data tokens should be enclosed by special token pairs (e.g. <image>...</image>, data_token_pairs)

    The padded value in a region enclosed by a token pair with be the same one, as the MultimodalDataItem's pad value

    This strategy should be applied when data content is marked by start/end token pairs in the input sequence.

    Kept for compatibility; new callers should use pad_mm_token_pairs.
    """

    def __init__(
        self,
        data_token_pairs: Optional[List[Tuple[int, int]]],
        data_start_token_ids: Optional[List[int]] = None,
    ) -> None:
        """

        Args:
            data_start_token_ids marks the start of a single multimodal data
            See Minicpmo's slice_start_id for example
        """
        self.data_token_id_pairs = data_token_pairs
        self.data_start_token_ids = data_start_token_ids or [
            s for s, _e in data_token_pairs
        ]

    def pad_input_tokens(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        """
        This function will replace the data-tokens in between with pad_values accordingly
        """
        data_token_pairs = self.data_token_id_pairs
        data_start_token_ids = self.data_start_token_ids
        return pad_mm_token_pairs(
            input_ids,
            mm_inputs,
            data_token_pairs=data_token_pairs,
            data_start_token_ids=data_start_token_ids,
        )


class MultiModalityDataPaddingPatternMultimodalTokens(MultiModalityDataPaddingPattern):
    """In this pattern, data tokens should be represented as repetitions of a single token
    e.g. <image><image>....<image>, or <audio><audio>...<audio>

    Kept for compatibility; new callers should use pad_mm_tokens.
    """

    def pad_input_tokens(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        """
        Replaces multimodal tokens in input_ids with corresponding pad_values from mm_items.
        Each modality (image, audio, video) is handled separately based on its token_id.
        """
        return pad_mm_tokens(input_ids, mm_inputs)


# masked_scatter_ materializes the expanded [num_tokens, hidden] bool mask plus
# an int64 prefix-sum over it (~9 B per num_tokens x hidden element); the
# cumsum-derived row indices keep the transients O(num_tokens) and sync-free.
def _scatter_mm_embedding(
    dest: torch.Tensor, mask: torch.Tensor, src: torch.Tensor
) -> None:
    # mask: [num_tokens, 1] bool; src: [num_mm_tokens, width] in sequence order.
    src = src.to(dest.device, dest.dtype)
    num_src_rows = src.size(0)
    flat_mask = mask.view(-1)
    ranks = torch.cumsum(flat_mask, dim=0) - 1
    # False rows collapse into the discard slot num_src_rows; a mask/src
    # row-count mismatch device-asserts in scatter_/index_copy_ (poison init).
    ranks = ranks.masked_fill(~flat_mask, num_src_rows)
    rows = torch.full(
        (num_src_rows + 1,), dest.size(0), dtype=torch.long, device=dest.device
    )
    rows.scatter_(0, ranks, torch.arange(flat_mask.numel(), device=dest.device))
    dest.index_copy_(0, rows[:num_src_rows], src)


def _fill_mm_placeholder_token_ids(
    input_ids: torch.Tensor,
    mm_inputs_list: List[MultimodalInputs],
    modalities: List[Modality],
    masks: List[Optional[torch.Tensor]],
) -> None:
    for modality, mask in zip(modalities, masks):
        if mask is None:
            continue
        # One processor config per server: requests that carry the id agree.
        token_ids = (
            _mm_placeholder_token_id(mm_inputs=mm_inputs, modality=modality)
            for mm_inputs in mm_inputs_list
        )
        token_id = next((t for t in token_ids if t is not None), None)
        if token_id is not None:
            input_ids.masked_fill_(mask.view(input_ids.shape), token_id)


def _sorted_pad_values_tensor(
    items: List[MultimodalDataItem], device: torch.device
) -> torch.Tensor:
    # Sorted for the searchsorted lookup in _get_multimodal_mask.
    pad_values = sorted(value for item in items for value in item.padding_values())
    if device.type == "cuda":
        # Pinned staging keeps the placeholder copy asynchronous on CUDA.
        pad_values_cpu = torch.tensor(
            pad_values, dtype=torch.int64, device="cpu", pin_memory=True
        )
        return pad_values_cpu.to(device, non_blocking=True)
    return torch.as_tensor(pad_values, device=device)


def _fill_mm_placeholder_token_ids_from_pad_values(
    input_ids: torch.Tensor, mm_inputs_list: List[MultimodalInputs]
) -> None:
    items = [
        item
        for mm_inputs in mm_inputs_list
        for item in mm_inputs.mm_items
        if item is not None
    ]
    modalities, masks = [], []
    for modality in Modality.all():
        modality_items = [item for item in items if item.is_modality(modality=modality)]
        if modality_items:
            pad_values = _sorted_pad_values_tensor(
                items=modality_items, device=input_ids.device
            )
            modalities.append(modality)
            masks.append(mm_schedule._get_multimodal_mask(input_ids, pad_values))
    _fill_mm_placeholder_token_ids(
        input_ids=input_ids,
        mm_inputs_list=mm_inputs_list,
        modalities=modalities,
        masks=masks,
    )


def _active_mm_items(
    mm_inputs: MultimodalInputs, extend_prefix_len: int
) -> List[MultimodalDataItem]:
    """Items still eligible for embedding on this chunk, skipping committed
    items whose payloads were evicted by a streaming session."""
    if mm_inputs.released_mm_before_pos <= 0:
        return [item for item in mm_inputs.mm_items if item is not None]
    if extend_prefix_len >= mm_inputs.released_mm_before_pos:
        return [
            item
            for item in mm_inputs.mm_items
            if item is not None and not item.session_mm_released
        ]
    return [
        item
        for item in mm_inputs.mm_items
        if item is not None
        and not (
            item.session_mm_released
            and item.offsets
            and max(stop for _, stop in item.offsets) < extend_prefix_len
        )
    ]


def embed_mm_inputs(
    mm_inputs_list: List[MultimodalInputs],
    extend_prefix_lens: List[int],
    extend_seq_lens: List[int],
    input_ids: torch.Tensor,
    input_embedding: nn.Embedding,
    multimodal_model: nn.Module = None,
    data_embedding_func_mapping: Dict[Modality, DataEmbeddingFunc] = None,
    placeholder_tokens: dict[Modality, List[int]] = None,
    use_deepstack: Dict[Modality, bool] = {},
    owner_rids: Optional[List[str]] = None,
    per_req_items: Optional[List[List[MultimodalDataItem]]] = None,
) -> Optional[torch.Tensor]:
    """
    Embed multimodal inputs and integrate them with text token embeddings.

    Args:
        mm_inputs_list: List of multimodal inputs to process
        extend_prefix_lens: Prefix lengths for each request
        extend_seq_lens: Sequence lengths for each request
        input_ids: Input token IDs tensor
        input_embedding: Embedding layer for text tokens
        placeholder_tokens: Token IDs for multimodal placeholders (uses pad_values if None)
        owner_rids: Request ids aligned with mm_inputs_list, if known

    Returns:
        Combined embedding tensor with multimodal content integrated
    """
    other_info = {}
    if mm_inputs_list is None:
        return None

    # 1. Calculate the multimodal data which exists in input_ids, with the help of pad_values
    # we assume that multimodal data are represented with its pad_values in input_ids
    item_flatten_list = []
    if per_req_items is None:
        per_req_items = []
        for mm_inputs, prefix_len in zip(mm_inputs_list, extend_prefix_lens):
            req_items = _active_mm_items(mm_inputs, prefix_len)
            per_req_items.append(req_items)
            item_flatten_list.extend(req_items)
    else:
        for req_items in per_req_items:
            item_flatten_list.extend(req_items)

    # deepstack_embeddings: per-modality
    modalities, embeddings, masks, deepstack_embeddings = [], [], [], []

    # 2. Get multimodal embedding separately
    # Try get mm embedding if any
    for modality in Modality.all():
        items = [
            item for item in item_flatten_list if item.is_modality(modality=modality)
        ]
        embedder = (
            None
            if data_embedding_func_mapping is None
            else data_embedding_func_mapping.get(modality, None)
        )
        if embedder is None:
            # "image", "video", etc
            modality_id = modality.name.lower()
            embedder = getattr(multimodal_model, f"get_{modality_id}_feature", None)
        if len(items) != 0:
            assert embedder is not None, f"no embedding method found for {modality}"
            placeholder_tensor = _sorted_pad_values_tensor(
                items=items, device=input_ids.device
            )
            # calculate per request items length offset
            items_size = [0]
            items_offsets = []
            for req_items in per_req_items:
                mm_items = [
                    item for item in req_items if item.is_modality(modality=modality)
                ]
                items_size.append(items_size[-1] + len(mm_items))
                items_offsets.append(
                    flatten_nested_list([item.offsets for item in mm_items])
                )

            # TODO(esarafian): when EVS prunes tokens this returns a new
            # input_ids, so forward_batch.input_ids keeps the pad values there
            # and per-layer embeddings still differ from HF.
            embedding, mask, input_ids = get_embedding_and_mask(
                data_embedding_func=embedder,
                embedding_items=items,
                placeholder_tensor=placeholder_tensor,
                input_ids=input_ids,
                items_size=items_size,
                prefix_length=extend_prefix_lens,
                extend_length=extend_seq_lens,
                items_offset_list=items_offsets,
                owner_rids=owner_rids,
            )

            if use_deepstack.get(modality, None) and embedding is not None:
                embedding, deepstack_embedding = (
                    multimodal_model.separate_deepstack_embeds(embedding)
                )
                deepstack_embeddings += [deepstack_embedding]
            else:
                deepstack_embeddings += [None]
            modalities += [modality]
            embeddings += [embedding]
            masks += [mask]

    # 3. Get input embeddings
    # Models may read input_ids after this routine (e.g. per-layer N-gram
    # embeddings); give multimodal positions their placeholder token id.
    _fill_mm_placeholder_token_ids(
        input_ids=input_ids,
        mm_inputs_list=mm_inputs_list,
        modalities=modalities,
        masks=masks,
    )
    vocab_size = input_embedding.num_embeddings
    # Important: clamp after getting original multimodal regions
    # Clamp input ids. This is because the input_ids for the multimodal tokens are
    # filled with the hash values of the multimodal for the prefix matching in the radix attention.
    # There values are useless because their embeddings will be replaced by vision embeddings anyway.
    input_ids.clamp_(min=0, max=vocab_size - 1)
    input_embeds = input_embedding(input_ids)

    # deepstack embedding
    if use_deepstack:
        num_deepstack_embeddings = len(multimodal_model.deepstack_visual_indexes)

        deepstack_embedding_shape = input_embeds.shape[:-1] + (
            input_embeds.shape[-1] * num_deepstack_embeddings,
        )
        # a zero-filled embedding, with the same length of input_embeds, but different hidden_size
        input_deepstack_embeds = torch.zeros(
            deepstack_embedding_shape,
            device=input_embeds.device,
            dtype=input_embeds.dtype,
        )

        other_info["input_deepstack_embeds"] = input_deepstack_embeds

    # 4. scatter embeddings into input embedding
    for i, modality, embedding, mask in zip(
        range(len(embeddings)), modalities, embeddings, masks
    ):
        if embedding is None or mask is None:
            continue
        _scatter_mm_embedding(dest=input_embeds, mask=mask, src=embedding)
        if use_deepstack.get(modality, None):
            _scatter_mm_embedding(
                dest=input_deepstack_embeds, mask=mask, src=deepstack_embeddings[i]
            )

    return input_embeds, other_info


def _embed_mm_inputs_with_split(
    mm_inputs_list: List[MultimodalInputs],
    extend_prefix_lens: List[int],
    extend_seq_lens: List[int],
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    input_embedding: nn.Embedding,
    multimodal_model: nn.Module = None,
    data_embedding_func_mapping: Dict[Modality, DataEmbeddingFunc] = None,
    placeholder_tokens: dict[Modality, List[int]] = None,
    use_deepstack: Dict[Modality, bool] = {},
    owner_rids: Optional[List[str]] = None,
):
    """Split batch into precomputed vs non-precomputed, embed each group, merge back."""
    precomputed_req_indices = []
    non_precomputed_req_indices = []
    active_items_per_req = [
        _active_mm_items(mm_input, extend_prefix_lens[idx])
        for idx, mm_input in enumerate(mm_inputs_list)
    ]
    for idx, items in enumerate(active_items_per_req):
        if items and all(
            getattr(item, "precomputed_embeddings", None) is not None for item in items
        ):
            precomputed_req_indices.append(idx)
        else:
            non_precomputed_req_indices.append(idx)

    embed_kwargs = dict(
        multimodal_model=multimodal_model,
        input_embedding=input_embedding,
        data_embedding_func_mapping=data_embedding_func_mapping,
        placeholder_tokens=placeholder_tokens,
        use_deepstack=use_deepstack,
    )

    if not precomputed_req_indices or not non_precomputed_req_indices:
        return embed_mm_inputs(
            mm_inputs_list=mm_inputs_list,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=extend_seq_lens,
            input_ids=input_ids,
            owner_rids=owner_rids,
            per_req_items=active_items_per_req,
            **embed_kwargs,
        )

    all_seq_lens = forward_batch.extend_seq_lens_cpu
    mm_batch_indices = [
        i for i, mm in enumerate(forward_batch.mm_inputs) if mm is not None
    ]
    token_starts = []
    cumulative = 0
    for sl in all_seq_lens:
        token_starts.append(cumulative)
        cumulative += sl

    vocab_size = input_embedding.num_embeddings
    input_embeds = input_embedding(input_ids.clamp(min=0, max=vocab_size - 1))
    other_info = {}

    input_deepstack_embeds = None
    if use_deepstack and multimodal_model is not None:
        num_deepstack_embeddings = len(multimodal_model.deepstack_visual_indexes)
        input_deepstack_embeds = torch.zeros(
            input_ids.shape[0],
            input_embedding.embedding_dim * num_deepstack_embeddings,
            device=input_ids.device,
            dtype=input_embedding.weight.dtype,
        )
        other_info["input_deepstack_embeds"] = input_deepstack_embeds

    for group_req_indices in [precomputed_req_indices, non_precomputed_req_indices]:
        sub_mm_inputs = [mm_inputs_list[i] for i in group_req_indices]
        sub_prefix_lens = [extend_prefix_lens[i] for i in group_req_indices]
        sub_seq_lens = [extend_seq_lens[i] for i in group_req_indices]
        group_batch_indices = [mm_batch_indices[i] for i in group_req_indices]
        sub_slices = [
            input_ids[token_starts[bi] : token_starts[bi] + all_seq_lens[bi]]
            for bi in group_batch_indices
        ]
        sub_input_ids = torch.cat(sub_slices)

        sub_embeds, sub_info = embed_mm_inputs(
            mm_inputs_list=sub_mm_inputs,
            extend_prefix_lens=sub_prefix_lens,
            extend_seq_lens=sub_seq_lens,
            input_ids=sub_input_ids,
            owner_rids=(
                None
                if owner_rids is None
                else [owner_rids[i] for i in group_req_indices]
            ),
            per_req_items=[active_items_per_req[i] for i in group_req_indices],
            **embed_kwargs,
        )

        offset = 0
        for bi in group_batch_indices:
            req_len = all_seq_lens[bi]
            start = token_starts[bi]
            input_embeds[start : start + req_len] = sub_embeds[
                offset : offset + req_len
            ]
            # embed_mm_inputs rewrote the torch.cat copy; mirror it into input_ids.
            input_ids[start : start + req_len] = sub_input_ids[
                offset : offset + req_len
            ]
            if (
                input_deepstack_embeds is not None
                and "input_deepstack_embeds" in sub_info
            ):
                input_deepstack_embeds[start : start + req_len] = sub_info[
                    "input_deepstack_embeds"
                ][offset : offset + req_len]
            offset += req_len

    return input_embeds, other_info


def _collect_embedding_pool_leases(
    mm_inputs_list: List[MultimodalInputs],
) -> List[Tuple[torch.device, Any]]:
    """Collect active EmbeddingPool leases for device-resident precomputed embeddings."""
    leases: List[Tuple[torch.device, Any]] = []
    for mm_input_obj in mm_inputs_list:
        for mm_item in mm_input_obj.mm_items:
            precomputed = mm_item.precomputed_embeddings
            if (
                isinstance(precomputed, torch.Tensor)
                and precomputed.device.type != "cpu"
                and mm_item.keep_device_embedding
            ):
                lease = mm_item.get_embedding_pool_lease()
                if lease is not None:
                    leases.append((precomputed.device, lease))
    return leases


def _record_embedding_pool_leases(leases: List[Tuple[torch.device, Any]]) -> None:
    """Fence EmbeddingPool slot recycling behind each consuming device stream."""
    synced_devices = set()
    first_err: Optional[Exception] = None
    for device, lease in leases:
        device_mod = torch.get_device_module(device)
        stream = device_mod.current_stream(device)
        try:
            lease.record_use(stream)
        except Exception as err:
            if first_err is None:
                first_err = err
            # If event creation/recording fails after reads were queued, synchronize
            # the consuming stream so the segment cannot be reused while reads run.
            if device not in synced_devices:
                stream.synchronize()
                synced_devices.add(device)
    if first_err is not None:
        raise first_err


def offload_mm_features_to_host(mm_inputs_list, device: torch.device) -> None:
    """Move a batch's CUDA media features (and, language-only, precomputed
    embeddings) to the host after its merge; mm_schedule waits on the event."""
    language_only = get_disagg().language_only
    stream = torch.cuda.current_stream(device)
    offloaded = False
    for mm_input_obj in mm_inputs_list:
        if mm_input_obj is None:
            continue
        for mm_item in mm_input_obj.mm_items:
            feature = mm_item.feature
            if isinstance(feature, torch.Tensor) and feature.is_cuda:
                # The transport reconstructed this block on the scheduler stream
                # and nothing else pins it to ours: without record_stream the
                # allocator recycles it into the next scheduler allocation while
                # the encoder read and this copy are still queued here.
                feature.record_stream(stream)
                mm_item.feature = feature.to("cpu", non_blocking=True)
                offloaded = True
            if language_only:
                precomputed = mm_item.precomputed_embeddings
                if (
                    isinstance(precomputed, torch.Tensor)
                    and precomputed.is_cuda
                    and not mm_item.keep_device_embedding
                ):
                    precomputed.record_stream(stream)
                    mm_item.precomputed_embeddings = precomputed.to(
                        "cpu", non_blocking=True
                    )
                    offloaded = True
    if offloaded:
        if mm_schedule.host_offload_event is None:
            mm_schedule.host_offload_event = torch.cuda.Event()
        mm_schedule.host_offload_event.record(stream)


def require_vision_tower(tower: Any, model_name: str = "Model") -> Any:
    """Fail fast if a vision-encoding entrypoint is called without a vision tower."""
    if tower is None:
        raise RuntimeError(
            f"{model_name} has no vision tower loaded on this worker "
            "(skipped in language-model-only, language-only, or pure PD decode mode)."
        )
    return tower


def prepare_mm_inputs(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    language_model: nn.Module,
    kwargs: dict,
    multimodal_model: Optional[nn.Module] = None,
    data_embedding_funcs: Dict[Modality, DataEmbeddingFunc] = None,
    placeholder_tokens: Optional[dict[Modality, List[int]]] = None,
    use_deepstack: Dict[Modality, bool] = {},
    feature_dtypes: Optional[Dict[Modality, torch.dtype]] = None,
) -> Optional[torch.Tensor]:
    """Prepare full-sequence embeddings without running the language model.

    Preserve multimodal cache/offload bookkeeping and the MTP embedding copy.
    Additional language-model inputs, such as DeepStack features, update kwargs.
    Non-first pipeline ranks consume proxy tensors and return no embeddings;
    they still write the placeholder token ids into input_ids.
    """
    assert hasattr(language_model, "get_input_embeddings")
    embed_tokens = language_model.get_input_embeddings()
    is_mm_extend = (
        not forward_batch.forward_mode.is_decode()
        and not forward_batch.forward_mode.is_target_verify()
        and forward_batch.contains_mm_inputs()
    )
    if not hasattr(language_model, "pp_group") or language_model.pp_group.is_first_rank:
        if is_mm_extend:
            mm_inputs_list = [
                mm_input for mm_input in forward_batch.mm_inputs if mm_input is not None
            ]
            extend_prefix_lens = [
                prefix_len
                for i, prefix_len in enumerate(forward_batch.extend_prefix_lens_cpu)
                if forward_batch.mm_inputs[i] is not None
            ]
            extend_seq_lens = [
                seq_len
                for i, seq_len in enumerate(forward_batch.extend_seq_lens_cpu)
                if forward_batch.mm_inputs[i] is not None
            ]
            if feature_dtypes:
                for mm_input, pref, seq in zip(
                    mm_inputs_list, extend_prefix_lens, extend_seq_lens
                ):
                    end = pref + seq
                    for item in mm_input.mm_items:
                        dtype = feature_dtypes.get(item.modality)
                        feature = item.feature
                        if (
                            dtype is not None
                            and isinstance(feature, torch.Tensor)
                            and feature.is_cuda
                            and feature.dtype != dtype
                        ):
                            # Fully cached (or later-chunk) items embed nothing
                            # here; the encoder casts them when they are used.
                            if item.offsets and not any(
                                start < end and stop >= pref
                                for start, stop in item.offsets
                            ):
                                del feature
                                continue
                            # The cast may still read the source after replacing it.
                            feature.record_stream(
                                torch.cuda.current_stream(feature.device)
                            )
                            item.feature = feature.to(dtype=dtype)
                        del feature
            owner_rids = (
                None
                if forward_batch.rids is None
                else [
                    rid
                    for i, rid in enumerate(forward_batch.rids)
                    if forward_batch.mm_inputs[i] is not None
                ]
            )
            server_args = get_server_args()
            # Makes VLM profiles directly attributable: this range includes
            # encoder/ViT execution and multimodal feature placement, while
            # the language model range below excludes both.
            pool_leases = _collect_embedding_pool_leases(mm_inputs_list)
            try:
                with torch.profiler.record_function("sglang.vlm.mm_embedding"):
                    if server_args and get_disagg().enable_adaptive_dispatch_to_encoder:
                        # Split by precomputed vs non-precomputed so get_embedding_and_mask only sees uniform batches
                        input_embeds, other_info = _embed_mm_inputs_with_split(
                            mm_inputs_list=mm_inputs_list,
                            extend_prefix_lens=extend_prefix_lens,
                            extend_seq_lens=extend_seq_lens,
                            input_ids=input_ids,
                            forward_batch=forward_batch,
                            input_embedding=embed_tokens,
                            multimodal_model=multimodal_model,
                            data_embedding_func_mapping=data_embedding_funcs,
                            placeholder_tokens=placeholder_tokens,
                            use_deepstack=use_deepstack,
                            owner_rids=owner_rids,
                        )
                    else:
                        input_embeds, other_info = embed_mm_inputs(
                            mm_inputs_list=mm_inputs_list,
                            extend_prefix_lens=extend_prefix_lens,
                            extend_seq_lens=extend_seq_lens,
                            input_ids=input_ids,
                            input_embedding=embed_tokens,
                            multimodal_model=multimodal_model,
                            data_embedding_func_mapping=data_embedding_funcs,
                            placeholder_tokens=placeholder_tokens,
                            use_deepstack=use_deepstack,
                            owner_rids=owner_rids,
                        )
            finally:
                # Fence even on partial-batch errors where earlier async reads were queued.
                if pool_leases:
                    _record_embedding_pool_leases(pool_leases)

            # add for qwen3_vl deepstack
            if use_deepstack:
                kwargs["input_deepstack_embeds"] = other_info["input_deepstack_embeds"]
            # Offload GPU features to CPU instead of discarding them to balance memory
            # efficiency and data persistence.
            # In chunked-prefill, a request is processed across multiple batches, and
            # the original multimodal data must remain accessible until the entire
            # prefill phase is complete. Since the multimodal embedding cache is
            # best-effort, offloading to CPU ensures we have a reliable fallback
            # if a cache miss occurs in subsequent chunks, while still freeing up
            # critical GPU memory.
            if mm_inputs_list and input_embeds.is_cuda:
                offload_mm_features_to_host(mm_inputs_list, input_embeds.device)
            forward_batch.mm_inputs = None
            forward_batch.mm_input_embeds = (
                input_embeds.clone()
                if forward_batch.spec_algorithm is not None
                and forward_batch.spec_algorithm.is_eagle()
                else input_embeds
            )
        else:
            input_embeds = embed_tokens(input_ids)
        # Copy to pre-allocated buffer if available (for CUDA graph address stability)
        if forward_batch.input_embeds is not None:
            forward_batch.input_embeds.copy_(input_embeds)
            input_embeds = forward_batch.input_embeds
    else:
        if is_mm_extend:
            _fill_mm_placeholder_token_ids_from_pad_values(
                input_ids=input_ids,
                mm_inputs_list=[
                    mm_input
                    for mm_input in forward_batch.mm_inputs
                    if mm_input is not None
                ],
            )
        input_embeds = None
    return input_embeds


def general_mm_embed_routine(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    language_model: nn.Module,
    multimodal_model: Optional[nn.Module] = None,
    data_embedding_funcs: Dict[Modality, DataEmbeddingFunc] = None,
    placeholder_tokens: Optional[dict[Modality, List[int]]] = None,
    use_deepstack: Dict[Modality, bool] = {},
    feature_dtypes: Optional[Dict[Modality, torch.dtype]] = None,
    **kwargs,
) -> torch.Tensor:
    """
    Process multimodal inputs and forward through language model.

    Args:
        input_ids: Input token IDs tensor
        forward_batch: Batch information for model forward pass
        language_model: Base language model to use
        data_embedding_funcs: A dictionary mapping from modality type to the corresponding embedding function.
        placeholder_tokens: Token IDs for multimodal placeholders
        use_deepstack: Whether to use deepstack embeddings for each modality, default False
        feature_dtypes: Optional per-modality dtypes for preparing CUDA features before cache lookup.
        **kwargs: Additional arguments passed to language model

    Returns:
        Hidden states from language model forward pass
    """
    input_embeds = prepare_mm_inputs(
        input_ids,
        forward_batch,
        language_model,
        kwargs,
        multimodal_model,
        data_embedding_funcs,
        placeholder_tokens,
        use_deepstack,
        feature_dtypes,
    )

    with torch.profiler.record_function("sglang.vlm.language_model_prefill"):
        hidden_states = language_model(
            input_ids=None,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            **kwargs,
        )
    return hidden_states


def data_hash(data) -> int:
    hash_bytes = hashlib.sha256(data).digest()[:8]
    return int.from_bytes(hash_bytes, byteorder="big", signed=False)


def tensor_hash(tensor_list) -> int:
    """Compatibility scalar; cache identities must use hash_feature_digest."""
    return int.from_bytes(structured_digest(tensor_list)[:8], "big")


def _identity_data(value):
    if isinstance(value, ShmPointerMMData):
        # Reading must not consume the handle needed by the encoder later.
        return value.tensor
    if isinstance(value, CachedShmFeatureRef):
        raise RuntimeError("Multimodal identity must be computed before SHM caching")
    if isinstance(value, CudaIpcTensorTransportProxy):
        raise RuntimeError("Multimodal identity must be computed before CUDA transport")
    if isinstance(value, list):
        return [_identity_data(part) for part in value]
    if isinstance(value, tuple):
        return tuple(_identity_data(part) for part in value)
    if isinstance(value, dict):
        return {key: _identity_data(part) for key, part in value.items()}
    return value


def hash_feature_digest(value) -> bytes:
    """Hash actual transport contents, never its address or a scalar hint."""
    return structured_digest(_identity_data(value))


_DEFAULT_HASH_FEATURE_DIGEST = hash_feature_digest


def hash_feature_digests(values) -> list[bytes]:
    """Hash multiple transport payloads with one batched GPU digest sync."""
    if not values:
        return []
    if len(values) == 1 or hash_feature_digest is not _DEFAULT_HASH_FEATURE_DIGEST:
        return [hash_feature_digest(value) for value in values]
    return structured_digests([_identity_data(value) for value in values])


def hash_feature(value) -> int:
    """Legacy scalar hash. Embedding and prefix caches use the full digest."""
    return int.from_bytes(hash_feature_digest(value)[:8], "big")


def extend_mrope_positions_for_retracted_request(
    mrope_positions: torch.Tensor, output_ids_len: int
) -> torch.Tensor:
    """
    Extend mrope_positions for retracted requests by appending positions for output_ids.

    When a request is retracted and has multimodal inputs with mrope_positions,
    we need to extend the positions to cover the output_ids that were already generated.
    For pure text tokens, all three dimensions use the same incremental sequence.

    Args:
        mrope_positions: The original mrope positions tensor, shape (3, origin_input_ids_len)
        output_ids_len: The number of output tokens to generate positions for

    Returns:
        Extended mrope_positions tensor with shape (3, origin_input_ids_len + output_ids_len)
    """
    if output_ids_len <= 0:
        return mrope_positions

    # Get the last position value corresponding to origin_input_ids
    # mrope_positions shape: (3, origin_input_ids_len)
    last_position = mrope_positions[:, -1]  # shape: (3,)

    # Generate pure text mrope positions for output_ids
    # All three dimensions for pure text are the same incremental sequence
    start_pos = last_position[0] + 1  # Start from last position + 1
    output_positions = (
        torch.arange(
            start_pos,
            start_pos + output_ids_len,
            dtype=torch.int64,
            device=mrope_positions.device,
        )
        .unsqueeze(0)
        .expand(3, -1)
    )  # shape: (3, output_ids_len)

    # Concatenate to the original mrope_positions
    return torch.cat([mrope_positions, output_positions], dim=1)


def _get_length(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.shape[0] if value.ndim > 0 else None
    if isinstance(value, np.ndarray):
        return value.shape[0] if value.ndim > 0 else None
    if isinstance(value, (list, tuple)):
        return len(value)
    return None


def _is_rank2_grid(value):
    """True if `value` is a rank-2 grid ([N, dims]) suitable for per-row prod.

    Tensors/arrays must have ndim == 2; nested lists/tuples must have each row
    be a sequence. Anything flat (1-D / scalars) is rejected so callers fall
    back to a simple split instead of mis-collapsing it with prod(dim=-1).
    """
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return value.ndim == 2
    if isinstance(value, (list, tuple)):
        return len(value) > 0 and all(
            isinstance(row, (list, tuple, torch.Tensor, np.ndarray)) for row in value
        )
    return False


def _slice_value(value, start, end):
    if isinstance(value, torch.Tensor):
        return value[start:end]
    if isinstance(value, np.ndarray):
        return value[start:end]
    if isinstance(value, list):
        return value[start:end]
    if isinstance(value, tuple):
        return value[start:end]
    try:
        return value[start:end]
    except Exception:
        return value


def _slice_model_data(
    data: dict,
    index: int,
    start: int,
    end: int,
    num_items: int,
    total_feature_len: Optional[int],
):
    sliced = {}
    for key, value in data.items():
        length = _get_length(value)
        if length == num_items:
            sliced[key] = _slice_value(value, index, index + 1)
        elif total_feature_len is not None and length == total_feature_len:
            sliced[key] = _slice_value(value, start, end)
        else:
            sliced[key] = value
    return sliced


def _compute_patch_slices(model_specific_data: dict, num_items: int) -> tuple:
    """Compute per-item patch slice boundaries from 'num_patches' metadata.

    Returns (patch_slices, total_num_patches) where patch_slices is a list of
    (start, end) tuples for each item, or (None, None) if not applicable.
    This function can be replaced or extended by model-specific plugins that
    need custom patch-level splitting logic.
    """
    num_patches = model_specific_data.get("num_patches")
    if _get_length(num_patches) != num_items:
        return None, None

    if isinstance(num_patches, torch.Tensor):
        patch_counts = [int(x) for x in num_patches.flatten().cpu().tolist()]
    elif isinstance(num_patches, np.ndarray):
        patch_counts = [int(x) for x in num_patches.reshape(-1).tolist()]
    else:
        patch_counts = [
            int(x.item()) if isinstance(x, torch.Tensor) else int(x)
            for x in num_patches
        ]

    if not all(count >= 0 for count in patch_counts):
        return None, None

    patch_slices = []
    patch_start = 0
    for count in patch_counts:
        patch_end = patch_start + count
        patch_slices.append((patch_start, patch_end))
        patch_start = patch_end
    return patch_slices, patch_start


# Keys whose dim-0 aligns with total patch count rather than num_items.
_PATCH_ALIGNED_KEYS = frozenset(("patch_pixel_values", "patch_newline_mask"))


def _split_model_data_for_item(
    model_specific_data: dict,
    index: int,
    num_items: int,
    patch_slices,
    total_num_patches,
) -> dict:
    """Split model_specific_data for a single item during simple-split expansion.

    This function encapsulates the per-item splitting logic for model-specific
    data fields. It handles three categories:
      1. Patch-aligned fields (dim-0 == total_num_patches): sliced by patch boundaries.
      2. Item-aligned fields (dim-0 == num_items): sliced by item index.
      3. Shared/scalar fields: copied as-is.

    To support additional models, extend `_PATCH_ALIGNED_KEYS` or override this
    function with a model-specific variant.
    """
    new_data = {}
    for k, v in model_specific_data.items():
        if (
            k in _PATCH_ALIGNED_KEYS
            and patch_slices is not None
            and _get_length(v) == total_num_patches
        ):
            patch_start, patch_end = patch_slices[index]
            new_data[k] = _slice_value(v, patch_start, patch_end)
        elif isinstance(v, (list, tuple)) and len(v) == num_items:
            new_data[k] = [v[index]]
        elif (
            isinstance(v, (torch.Tensor, np.ndarray))
            and len(v.shape) > 0
            and v.shape[0] == num_items
        ):
            new_data[k] = v[index : index + 1]
        else:
            new_data[k] = v
    return new_data


def _try_simple_split(item, num_items, expanded_mm_items):
    """Try to split a bundled item by matching feature dim-0 to offset count.
    Returns True if split succeeded, False otherwise."""
    feature = item.feature if item.feature is not None else item.precomputed_embeddings
    if feature is None:
        return False

    if isinstance(feature, (torch.Tensor, np.ndarray)):
        feature_count = feature.shape[0]
    elif isinstance(feature, (list, tuple)):
        feature_count = len(feature)
    else:
        return False

    if feature_count != num_items:
        return False

    patch_slices, total_num_patches = _compute_patch_slices(
        item.model_specific_data, num_items
    )

    for i in range(num_items):
        new_item = copy.copy(item)
        if item.feature is not None:
            if isinstance(item.feature, (list, tuple)):
                new_item.feature = [item.feature[i]]
            else:
                new_item.feature = item.feature[i : i + 1]
        if item.precomputed_embeddings is not None:
            if isinstance(item.precomputed_embeddings, (list, tuple)):
                new_item.precomputed_embeddings = [item.precomputed_embeddings[i]]
            else:
                new_item.precomputed_embeddings = item.precomputed_embeddings[i : i + 1]
        new_item.offsets = [item.offsets[i]]
        new_item.model_specific_data = _split_model_data_for_item(
            item.model_specific_data, i, num_items, patch_slices, total_num_patches
        )
        new_item.clear_identity()
        expanded_mm_items.append(new_item)
    return True


def get_new_expanded_mm_items(original_mm_items):
    expanded_mm_items = []
    for item in original_mm_items:
        is_bundled = item.offsets is not None and len(item.offsets) > 1

        if is_bundled:
            num_items = len(item.offsets)

            if item.is_image():
                # MoonViT-style models (e.g. LocateAnything) carry per-image
                # grids under `image_grid_hws` ([h, w]) rather than
                # `image_grid_thw` ([t, h, w]); both encode dim-0 patch counts
                # via prod over the last axis, so accept either key. (Use an
                # explicit None check, not `a or b`: the value is a multi-element
                # tensor whose truthiness is ambiguous.)
                image_grid_thw = item.model_specific_data.get("image_grid_thw")
                if image_grid_thw is None:
                    image_grid_thw = item.model_specific_data.get("grid_thws")
                if image_grid_thw is None:
                    image_grid_thw = item.model_specific_data.get("image_grid_hws")
                grid_len = _get_length(image_grid_thw)
                if image_grid_thw is None or grid_len != num_items:
                    # No grid info — fall back to simple split by feature dim-0
                    if not _try_simple_split(item, num_items, expanded_mm_items):
                        expanded_mm_items.append(item)
                    continue

                # The grid must be rank-2 ([N, dims]) so `prod` over the last
                # axis yields one patch count per image. A flat 1-D grid (e.g.
                # `tensor([h, w])` with num_items==2) would pass the length check
                # above but `prod(dim=-1)` collapses it to a scalar and mis-splits.
                # The HF processor always emits rank-2, so this only guards the
                # degenerate case — fall back to simple split rather than corrupt
                # the slice boundaries.
                if not _is_rank2_grid(image_grid_thw):
                    if not _try_simple_split(item, num_items, expanded_mm_items):
                        expanded_mm_items.append(item)
                    continue

                if isinstance(image_grid_thw, torch.Tensor):
                    patches_per_item = (
                        torch.prod(image_grid_thw, dim=-1).long().tolist()
                    )
                else:
                    patches_per_item = [int(np.prod(grid)) for grid in image_grid_thw]

                cumulative = torch.cumsum(
                    torch.tensor(patches_per_item, dtype=torch.long), dim=0
                )
                slice_indices = [0] + cumulative.tolist()

                feature_len = _get_length(item.feature)
                if feature_len is None:
                    feature_len = _get_length(item.precomputed_embeddings)
                if feature_len is None or slice_indices[-1] != feature_len:
                    expanded_mm_items.append(item)
                    continue

                total_feature_len = feature_len
                for i in range(num_items):
                    start, end = slice_indices[i], slice_indices[i + 1]
                    new_item = copy.copy(item)
                    if item.feature is not None:
                        new_item.feature = _slice_value(item.feature, start, end)
                    if item.precomputed_embeddings is not None:
                        new_item.precomputed_embeddings = _slice_value(
                            item.precomputed_embeddings, start, end
                        )
                    new_item.offsets = [item.offsets[i]]
                    new_item.model_specific_data = _slice_model_data(
                        item.model_specific_data,
                        index=i,
                        start=start,
                        end=end,
                        num_items=num_items,
                        total_feature_len=total_feature_len,
                    )
                    new_item.clear_identity()
                    expanded_mm_items.append(new_item)

            elif item.is_video():
                video_grid_thw = item.model_specific_data.get("video_grid_thw")
                if video_grid_thw is None:
                    if not _try_simple_split(item, num_items, expanded_mm_items):
                        expanded_mm_items.append(item)
                    continue

                # video_grid_thw shape: [num_videos, 3] where each row is [T, H, W]
                # When T > 1, item.offsets contains frames (num_items = total frames)
                # grid_len = num_videos, num_items = sum(T for each video) = total frames
                grid_len = _get_length(video_grid_thw)
                num_videos = grid_len

                # Calculate total frames and frames per video
                if isinstance(video_grid_thw, torch.Tensor):
                    frames_per_video = video_grid_thw[:, 0].long().tolist()
                else:
                    frames_per_video = [int(grid[0]) for grid in video_grid_thw]
                total_frames = sum(frames_per_video)

                # num_items should equal total_frames when T > 1
                if num_items != total_frames:
                    expanded_mm_items.append(item)
                    continue

                # Calculate patches per video: T * H * W for each video
                if isinstance(video_grid_thw, torch.Tensor):
                    patches_per_video = (
                        torch.prod(video_grid_thw, dim=-1).long().tolist()
                    )
                else:
                    patches_per_video = [int(np.prod(grid)) for grid in video_grid_thw]

                # Calculate cumulative patches to get slice indices for each video
                cumulative = torch.cumsum(
                    torch.tensor(patches_per_video, dtype=torch.long), dim=0
                )
                slice_indices = [0] + cumulative.tolist()

                feature_len = _get_length(item.feature)
                if feature_len is None:
                    feature_len = _get_length(item.precomputed_embeddings)
                if feature_len is None or slice_indices[-1] != feature_len:
                    expanded_mm_items.append(item)
                    continue

                total_feature_len = feature_len
                # Group frames by video: calculate frame indices for each video
                frame_start_indices = [0]
                for i in range(num_videos):
                    frame_start_indices.append(
                        frame_start_indices[-1] + frames_per_video[i]
                    )

                # Expand each video into a separate item
                for video_idx in range(num_videos):
                    start, end = (
                        slice_indices[video_idx],
                        slice_indices[video_idx + 1],
                    )
                    frame_start, frame_end = (
                        frame_start_indices[video_idx],
                        frame_start_indices[video_idx + 1],
                    )

                    new_item = copy.copy(item)
                    if item.feature is not None:
                        new_item.feature = _slice_value(item.feature, start, end)
                    if item.precomputed_embeddings is not None:
                        new_item.precomputed_embeddings = _slice_value(
                            item.precomputed_embeddings, start, end
                        )
                    # Group offsets for this video (all frames of this video)
                    new_item.offsets = item.offsets[frame_start:frame_end]
                    # For video_grid_thw, slice the corresponding row [T, H, W] for this video
                    new_item.model_specific_data = _slice_model_data(
                        item.model_specific_data,
                        index=video_idx,
                        start=start,
                        end=end,
                        num_items=num_videos,
                        total_feature_len=total_feature_len,
                    )
                    new_item.clear_identity()
                    expanded_mm_items.append(new_item)
            else:
                if not _try_simple_split(item, num_items, expanded_mm_items):
                    expanded_mm_items.append(item)

        else:
            expanded_mm_items.append(item)
    return expanded_mm_items


class ShmPointerMMData:
    """
    Wraps a tensor to be sent via a shared memory handle.
    This acts as a "pointer" to the tensor data across process boundaries.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        precomputed_hash: Optional[int] = None,
        *,
        use_pwrite: bool = False,
    ):
        self._shm_handle = None
        self.tensor = None
        self._materialization_error = None
        if not tensor.is_cpu:
            tensor = tensor.cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self.shape = tensor.shape
        self.dtype = tensor.dtype
        self.precomputed_hash = precomputed_hash
        nbytes = tensor.numel() * tensor.element_size()
        if shared_memory._USE_POSIX:
            if use_pwrite and sys.platform == "linux":
                self._pwrite_posix_segment(tensor, nbytes)
            else:
                self._create_posix_segment(tensor, nbytes)
            return
        shm = shared_memory.SharedMemory(
            create=True, size=nbytes, name=make_shm_name("mm")
        )
        try:
            dst = torch.frombuffer(shm.buf, dtype=torch.uint8)
            dst.copy_(tensor.view(torch.uint8).reshape(-1))
        except BaseException:
            shm.close()
            shm.unlink()
            raise
        self.shm_name = shm.name
        shm.close()

    def _create_posix_segment(self, tensor: torch.Tensor, nbytes: int) -> None:
        if nbytes <= 0:
            raise ValueError("Shared memory features must not be empty")
        self.shm_name = make_shm_name("mm")
        name = f"/{self.shm_name}"
        resource_tracker.ensure_running()
        fd = shared_memory._posixshmem.shm_open(
            name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600
        )
        mapping = None
        dst = None
        registered = False
        try:
            resource_tracker.register(name, "shared_memory")
            registered = True
            os.ftruncate(fd, nbytes)
            if sys.platform == "linux":
                # SharedMemory only ftruncates the segment, so tmpfs pages are
                # allocated lazily at write time; if /dev/shm fills up mid-copy
                # the process is killed with SIGBUS. Reserving the pages up
                # front turns exhaustion into a catchable OSError (ENOSPC).
                os.posix_fallocate(fd, 0, nbytes)
            mapping = mmap.mmap(fd, nbytes)
            dst = torch.frombuffer(mapping, dtype=torch.uint8)
            dst.copy_(tensor.view(torch.uint8).reshape(-1))
            dst = None
            mapping.close()
            mapping = None
            os.close(fd)
            fd = -1
        except BaseException:
            try:
                shared_memory._posixshmem.shm_unlink(name)
            except FileNotFoundError:
                pass
            if registered:
                resource_tracker.unregister(name, "shared_memory")
            raise
        finally:
            dst = None
            if mapping is not None:
                try:
                    mapping.close()
                except Exception:
                    logger.warning(
                        "Failed to close a multimodal SHM mapping", exc_info=True
                    )
            if fd >= 0:
                os.close(fd)

    def _pwrite_posix_segment(self, tensor: torch.Tensor, nbytes: int) -> None:
        """Write the segment with pwrite, for callers off the main thread.

        A torch copy there starts an OpenMP pool per calling thread. pwrite needs
        no mapping, so a full /dev/shm raises ENOSPC instead of SIGBUS.
        """
        if nbytes <= 0:
            raise ValueError("Shared memory features must not be empty")
        self.shm_name = make_shm_name("mm")
        name = f"/{self.shm_name}"
        resource_tracker.ensure_running()
        fd = shared_memory._posixshmem.shm_open(
            name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600
        )
        registered = False
        try:
            resource_tracker.register(name, "shared_memory")
            registered = True
            source = memoryview(tensor.detach().reshape(-1).view(torch.uint8).numpy())
            offset = 0
            while offset < nbytes:
                written = os.pwrite(fd, source[offset:], offset)
                if written <= 0:
                    raise OSError(errno.EIO, "Short pwrite to shared memory segment")
                offset += written
        except BaseException:
            try:
                shared_memory._posixshmem.shm_unlink(name)
            except FileNotFoundError:
                pass
            if registered:
                resource_tracker.unregister(name, "shared_memory")
            raise
        finally:
            os.close(fd)

    def __getstate__(self):
        return {
            "shm_name": self.shm_name,
            "shape": self.shape,
            "dtype": self.dtype,
            "precomputed_hash": self.precomputed_hash,
        }

    def __setstate__(self, state):
        self.shm_name = state["shm_name"]
        self.shape = state["shape"]
        self.dtype = state["dtype"]
        self.precomputed_hash = state.get("precomputed_hash")
        self._shm_handle = None
        self.tensor = None
        self._materialization_error = None

        # keep deserialization infallible so all TP ranks finish the broadcast
        handle = None
        tensor = None
        try:
            handle = shared_memory.SharedMemory(name=self.shm_name)
            tensor = torch.frombuffer(handle.buf, dtype=self.dtype)
            self.tensor = tensor.reshape(self.shape)
            self._shm_handle = handle
        except Exception as error:
            tensor = None
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    logger.warning(
                        "Failed to close a malformed multimodal SHM handle",
                        exc_info=True,
                    )
            self._materialization_error = f"{type(error).__name__}: {error}"

    def materialize(self) -> torch.Tensor:
        """Return independently writable storage, then release the SHM handle.

        On Linux the tensor owns a private copy-on-write mapping. Reading the
        pixels needs no clone, and writes remain local to this receiver just
        as with the old clone. torch.frombuffer keeps the mapping alive until
        the tensor and all derived views are released. Other platforms retain
        the clone path.
        """
        try:
            if self._materialization_error is not None:
                raise RuntimeError(self._materialization_error)
            if sys.platform == "linux":
                nbytes = self.tensor.numel() * self.tensor.element_size()
                owned = mmap.mmap(self._shm_handle._fd, nbytes, access=mmap.ACCESS_COPY)
                try:
                    tensor = torch.frombuffer(owned, dtype=self.dtype).reshape(
                        self.shape
                    )
                except BaseException:
                    owned.close()
                    raise
                if nbytes >= MIN_STAGED_H2D_BYTES:
                    track_shm_mapping(tensor=tensor, mapping=owned)
                return tensor
            return self.tensor.clone()
        finally:
            self.close_and_unlink()

    def close_and_unlink(self) -> None:
        """Release this rank's view and unlink the shared feature segment."""
        handle = self._shm_handle
        self._shm_handle = None
        self.tensor = None
        if handle is None and shared_memory._USE_POSIX:
            # shm_unlink needs no new descriptor, including after a receiver
            # failed to open the segment at its file-descriptor limit.
            name = f"/{self.shm_name.lstrip('/')}"
            try:
                shared_memory._posixshmem.shm_unlink(name)
                # A failed open may not register this name in an independent
                # receiver's tracker. Its registry is a set, so ensure membership
                # before removing the successfully unlinked name.
                resource_tracker.register(name, "shared_memory")
                resource_tracker.unregister(name, "shared_memory")
            except FileNotFoundError:
                pass  # Only the rank that unlinks unregisters the name.
            except OSError:
                logger.warning(
                    "Failed to unlink a multimodal SHM segment", exc_info=True
                )
            return
        if handle is None:
            try:
                handle = shared_memory.SharedMemory(name=self.shm_name)
            except FileNotFoundError:
                return
            except OSError:
                logger.warning(
                    "Failed to reopen a multimodal SHM segment for cleanup",
                    exc_info=True,
                )
                return
        try:
            try:
                handle.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning(
                    "Failed to unlink a multimodal SHM segment",
                    exc_info=True,
                )
        finally:
            try:
                handle.close()
            except Exception:
                logger.warning(
                    "Failed to close a multimodal SHM handle",
                    exc_info=True,
                )

    def __del__(self):
        # Only close; never unlink. Unlinking is materialize()'s job.
        if self._shm_handle is not None:
            self.tensor = None
            self._shm_handle.close()
            self._shm_handle = None


def _get_is_default_transport():
    global _is_default_tensor_transport
    if _is_default_tensor_transport is None:
        _is_default_tensor_transport = determine_tensor_transport_mode() == "default"
    return _is_default_tensor_transport


_ANY_SHM_HANDLE_TYPES = (ShmPointerMMData, CachedShmFeatureRef)


def _model_specific_shm_values(item):
    """Yield the ``model_specific_data`` entries that are SHM pointers."""
    data = item.model_specific_data
    if not data:
        return
    for key, value in data.items():
        if isinstance(value, ShmPointerMMData):
            yield key, value


def _compact_inline_tensors(value, memo=None):
    """Keep pickle from serializing a CPU view's entire backing storage.

    Per-image slices can share the storage of a whole image batch. PyTorch's
    pickle reducer serializes that storage for each distinct Tensor, even when
    the slice is contiguous. Only compact oversized CPU storage at the inline
    transport boundary; SHM and GPU transport features need no such copy.
    """
    if memo is None:
        memo = {}
    if type(value) is torch.Tensor:
        if (
            value.is_cpu
            and value.layout == torch.strided
            and value.untyped_storage().nbytes() > value.numel() * value.element_size()
        ):
            key = id(value)
            if key not in memo:
                memo[key] = value.clone(memory_format=torch.contiguous_format)
            return memo[key]
        return value
    if isinstance(value, list):
        return [_compact_inline_tensors(item, memo) for item in value]
    if isinstance(value, tuple):
        return tuple(_compact_inline_tensors(item, memo) for item in value)
    if isinstance(value, dict):
        return {key: _compact_inline_tensors(item, memo) for key, item in value.items()}
    return value


def _wrap_shm_or_inline(
    tensor: torch.Tensor,
    precomputed_hash: Optional[int] = None,
    pending_handles: Optional[list] = None,
):
    """Wrap a tensor in ShmPointerMMData, falling back to inline (pickled)
    transport when shared memory cannot be allocated, e.g. /dev/shm is full
    under a burst of multimodal requests."""
    pointer = try_wrap_shm(
        tensor, precomputed_hash=precomputed_hash, pending_handles=pending_handles
    )
    return _compact_inline_tensors(tensor) if pointer is None else pointer


def try_wrap_shm(
    tensor: torch.Tensor,
    *,
    precomputed_hash: Optional[int] = None,
    pending_handles: Optional[list] = None,
    use_pwrite: bool = False,
) -> Optional[ShmPointerMMData]:
    """The tensor's segment, or None when shared memory cannot be allocated."""
    try:
        pointer = ShmPointerMMData(
            tensor, precomputed_hash=precomputed_hash, use_pwrite=use_pwrite
        )
    except OSError as e:
        print_warning_once(
            f"Failed to allocate shared memory for multimodal feature transport "
            f"({e}); falling back to inline transport. "
            f"Consider increasing /dev/shm size."
        )
        return None
    if pending_handles is not None:
        try:
            pending_handles.append(pointer)
        except BaseException:
            pointer.close_and_unlink()
            raise
    return pointer


# Takes (tensor, precomputed_hash) and returns what replaces the tensor.
_WrapOne = Callable[[torch.Tensor, Optional[int]], Any]


def _wrap_tensor_or_list(value, wrap_one: _WrapOne, precomputed_hash=None):
    """Wrap a CPU tensor (or list of CPU tensors) in ShmPointerMMData.

    ``precomputed_hash`` is only forwarded for the single-tensor case.
    For list features the item-level hash covers all elements jointly,
    so per-element hashes are not applicable.
    """
    if isinstance(value, torch.Tensor) and value.is_cpu:
        return wrap_one(value, precomputed_hash)
    elif isinstance(value, (list, tuple)):
        wrapped = [
            (wrap_one(t, None) if isinstance(t, torch.Tensor) and t.is_cpu else t)
            for t in value
        ]
        return type(value)(wrapped) if isinstance(value, tuple) else wrapped
    return value


def _is_placeholder_crop(item) -> bool:
    """Whether ``images_crop`` is an all-zero placeholder the model discards.

    A crop-free mode emits a zero tensor and marks the page ``has_local_crops``
    False; the vision path then rebuilds its own zeros from the shape alone, so
    the payload is never read.
    """
    crops = item.model_specific_data.get("has_local_crops")
    if crops is None:
        return False
    if isinstance(crops, torch.Tensor):
        crops = crops.tolist()
    if not isinstance(crops, (list, tuple)):
        crops = [crops]
    if not crops:
        return False
    return not any(bool(c) for c in crops)


def _placeholder_crop(tensor: torch.Tensor) -> torch.Tensor:
    """A zero-stride view carrying ``tensor``'s shape at one element of storage.

    Sending the real zeros would publish a segment per page (12.6 MB in a
    crop-free mode) for data nothing reads; the view keeps the shape every
    consumer indexes and pickles to a few hundred bytes.
    """
    return torch.zeros(1, dtype=tensor.dtype, device=tensor.device).expand(tensor.shape)


# Arbitrary floor; smaller ``model_specific_data`` tensors are pickled inline.
_SHM_MODEL_DATA_MIN_BYTES = 1 << 20


def _model_data_to_wrap(item):
    """Yield the ``model_specific_data`` entries wrapping touches, and whether each
    is a placeholder crop that is replaced rather than written."""
    data = item.model_specific_data
    if not data:
        return
    placeholder = _is_placeholder_crop(item)
    for key, value in data.items():
        if not isinstance(value, torch.Tensor) or not value.is_cpu:
            continue
        if value.numel() * value.element_size() < _SHM_MODEL_DATA_MIN_BYTES:
            continue
        yield key, value, placeholder and key == "images_crop"


def _wrap_model_specific_data(item, wrap_one: _WrapOne) -> None:
    """Wrap large ``model_specific_data`` tensors, in a fresh dict.

    The dict is replaced rather than mutated: ``copy.copy`` on an item shares
    it, so writing in place would alias two requests onto one segment and the
    first unlink would pull it out from under the second.
    """
    wrapped = None
    for key, value, is_placeholder in _model_data_to_wrap(item):
        if wrapped is None:
            wrapped = dict(item.model_specific_data)
        wrapped[key] = (
            _placeholder_crop(value) if is_placeholder else wrap_one(value, None)
        )
    if wrapped is not None:
        item.model_specific_data = wrapped


def _uses_shm_transport() -> bool:
    return not (_get_is_default_transport() or get_serving().skip_tokenizer_init)


def _wraps_model_specific_data(mm_inputs) -> bool:
    return bool(mm_inputs.shm_model_specific_data)


def _unique_mm_items(mm_inputs):
    # The write plan and in-place wrapping must visit each object once, even
    # when a failed SHM allocation leaves a CPU tensor on the item.
    seen = set()
    for item in mm_inputs.mm_items:
        if id(item) not in seen:
            seen.add(id(item))
            yield item


def _iter_cpu_field_tensors(val):
    if isinstance(val, torch.Tensor) and val.is_cpu:
        yield -1, val
    elif isinstance(val, (list, tuple)):
        for i, t in enumerate(val):
            if isinstance(t, torch.Tensor) and t.is_cpu:
                yield i, t


def _iter_shm_feature_candidates(
    obj, *, include_model_data: bool = True
) -> list[tuple[Optional[bytes], int, float]]:
    """Return ``(cache_key_or_None, nbytes, max_entry_fraction)`` for every CPU tensor ``wrap_shm_features`` writes."""
    if not obj.mm_inputs or not _uses_shm_transport():
        return []
    out: list[tuple[Optional[bytes], int, float]] = []
    wrap_md = include_model_data and _wraps_model_specific_data(obj.mm_inputs)
    for item in _unique_mm_items(obj.mm_inputs):
        ident = item.identity
        frac = VIDEO_CACHE_MAX_ENTRY_FRACTION if item.is_video() else 1.0
        for tag, val in (
            (FIELD_FEATURE, item.feature),
            (FIELD_PRECOMPUTED_EMBEDDINGS, item.precomputed_embeddings),
        ):
            for idx, t in _iter_cpu_field_tensors(val):
                key = (
                    make_feature_cache_key(ident, tag, t.shape, t.dtype, elem_index=idx)
                    if ident is not None
                    else None
                )
                out.append((key, t.numel() * t.element_size(), frac))
        if wrap_md:
            for _k, val, is_ph in _model_data_to_wrap(item):
                if not is_ph:
                    out.append((None, val.numel() * val.element_size(), 1.0))
    return out


def plan_shm_feature_bytes(
    obj,
    *,
    shm_cache_sender: Optional[ShmFeatureSenderCache] = None,
    shm_cache_generation: Optional[int] = None,
    assumed_promoted: Optional[dict[bytes, int]] = None,
    assumed_seen: Optional[set[bytes]] = None,
) -> int:
    """Estimate new /dev/shm bytes needed for ``obj`` without mutating it or the cache."""
    cands = _iter_shm_feature_candidates(obj)
    if not cands:
        return 0
    if shm_cache_sender is None:
        return sum(nb for _, nb, _ in cands)
    return shm_cache_sender.plan_bytes(
        cands,
        expected_generation=shm_cache_generation,
        assumed_promoted=assumed_promoted,
        assumed_seen=assumed_seen,
    )


def wrap_cached_shm_features(
    obj,
    *,
    shm_cache_sender: Optional[ShmFeatureSenderCache],
    shm_cache_leases: Optional[list],
    shm_cache_generation: Optional[int] = None,
    allow_promote: bool = True,
    budget_lease=None,
    budget_handles: Optional[list] = None,
) -> None:
    """Replace eligible CPU feature tensors with CachedShmFeatureRef in place."""
    if (
        not obj.mm_inputs
        or not _uses_shm_transport()
        or shm_cache_sender is None
        or shm_cache_leases is None
        or not shm_cache_sender.enabled
    ):
        return
    admit = False
    if allow_promote:
        cands = _iter_shm_feature_candidates(obj, include_model_data=False)
        admit = shm_cache_sender.begin_request(
            [k for k, _, _ in cands if k is not None],
            expected_generation=shm_cache_generation,
        )

    def try_one(
        ident: bytes,
        tag: int,
        t: torch.Tensor,
        h: Optional[int],
        max_entry_fraction: float,
        idx: int = -1,
    ):
        key = make_feature_cache_key(ident, tag, t.shape, t.dtype, elem_index=idx)
        ref = shm_cache_sender.try_wrap_tensor(
            cache_key=key,
            tensor=t,
            precomputed_hash=h,
            admit_new=admit,
            leases=shm_cache_leases,
            expected_generation=shm_cache_generation,
            budget_lease=budget_lease,
            budget_handles=budget_handles,
            max_entry_fraction=max_entry_fraction,
        )
        return t if ref is None else ref

    for item in _unique_mm_items(obj.mm_inputs):
        if item.identity is None:
            continue
        frac = VIDEO_CACHE_MAX_ENTRY_FRACTION if item.is_video() else 1.0
        for tag in (FIELD_FEATURE, FIELD_PRECOMPUTED_EMBEDDINGS):
            val = item.feature if tag == FIELD_FEATURE else item.precomputed_embeddings
            if isinstance(val, torch.Tensor) and val.is_cpu:
                w = try_one(item.identity, tag, val, item.hash, frac)
            elif isinstance(val, (list, tuple)):
                seq = [
                    try_one(item.identity, tag, e, None, frac, i)
                    if isinstance(e, torch.Tensor) and e.is_cpu
                    else e
                    for i, e in enumerate(val)
                ]
                w = type(val)(seq) if isinstance(val, tuple) else seq
            else:
                continue
            if tag == FIELD_FEATURE:
                item.feature = w
            else:
                item.precomputed_embeddings = w


def shm_feature_writes(obj) -> List[Tuple[torch.Tensor, Optional[int]]]:
    """The (tensor, precomputed hash) pairs ``wrap_shm_features`` writes to
    shared memory for ``obj``, in the order it writes them."""
    if not obj.mm_inputs or not _uses_shm_transport():
        return []
    writes = []

    def record(tensor, precomputed_hash):
        writes.append((tensor, precomputed_hash))

    wrap_model_data = _wraps_model_specific_data(obj.mm_inputs)
    for item in _unique_mm_items(obj.mm_inputs):
        for value in (item.feature, item.precomputed_embeddings):
            if value is not None:
                _wrap_tensor_or_list(value, record, item.hash)
        if wrap_model_data:
            for _key, value, is_placeholder in _model_data_to_wrap(item):
                if not is_placeholder:
                    record(value, None)
    return writes


def wrap_shm_features(
    obj,
    *,
    pending_handles: Optional[list] = None,
    written: Optional[Iterator] = None,
    force_inline: bool = False,
    shm_cache_sender: Optional[ShmFeatureSenderCache] = None,
    shm_cache_leases: Optional[list] = None,
    shm_cache_generation: Optional[int] = None,
):
    """
    Wrap multimodal features in SHM pointers, or compact inline CPU storage.

    ``written`` yields, in ``shm_feature_writes`` order, the results of
    ``try_wrap_shm`` already run for this request's tensors. ``force_inline``
    skips shared memory allocation and compacts CPU features for inline
    transport while preserving crop-free placeholder compaction.
    """
    use_shm = not force_inline and _uses_shm_transport()
    if use_shm and shm_cache_sender is not None and shm_cache_leases is not None:
        wrap_cached_shm_features(
            obj,
            shm_cache_sender=shm_cache_sender,
            shm_cache_leases=shm_cache_leases,
            shm_cache_generation=shm_cache_generation,
        )

    def wrap_one(tensor, precomputed_hash):
        if force_inline:
            return _compact_inline_tensors(tensor)
        if written is not None:
            pointer = next(written)
            return _compact_inline_tensors(tensor) if pointer is None else pointer
        return _wrap_shm_or_inline(
            tensor, precomputed_hash=precomputed_hash, pending_handles=pending_handles
        )

    if obj.mm_inputs:
        inline_memo = {}
        wrap_model_data = _uses_shm_transport() and _wraps_model_specific_data(
            obj.mm_inputs
        )
        for item in _unique_mm_items(obj.mm_inputs):
            item_hash = item.hash
            if item.feature is not None:
                item.feature = (
                    _wrap_tensor_or_list(item.feature, wrap_one, item_hash)
                    if use_shm
                    else _compact_inline_tensors(item.feature, inline_memo)
                )
            if item.precomputed_embeddings is not None:
                item.precomputed_embeddings = (
                    _wrap_tensor_or_list(
                        item.precomputed_embeddings, wrap_one, item_hash
                    )
                    if use_shm
                    else _compact_inline_tensors(
                        item.precomputed_embeddings, inline_memo
                    )
                )
            if wrap_model_data:
                _wrap_model_specific_data(item, wrap_one)
            # Compact remaining inline tensors after the optional SHM wrapping.
            # SHM pointers and shape-only placeholder crops stay unchanged.
            item.model_specific_data = _compact_inline_tensors(
                item.model_specific_data, inline_memo
            )
    return obj


def _classify_field_shm(feat) -> tuple[bool, bool]:
    vals = feat if isinstance(feat, (list, tuple)) else (feat,)
    has_any = False
    for t in vals:
        if isinstance(t, ShmPointerMMData):
            return True, True
        if isinstance(t, CachedShmFeatureRef):
            has_any = True
    return has_any, False


def classify_shm_features(recv_reqs, *, stop_on_any: bool = False) -> tuple[bool, bool]:
    """Return ``(has_any_shm, has_oneshot_shm)`` in a single pass over ``recv_reqs``."""
    has_any = False
    for req in recv_reqs:
        if isinstance(req, BaseBatchReq):
            sub_any, sub_one = classify_shm_features(req.batch, stop_on_any=stop_on_any)
            if sub_one or (stop_on_any and sub_any):
                return True, sub_one
            has_any = has_any or sub_any
        elif isinstance(
            req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
        ) and isinstance(req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)):
            for item in req.mm_inputs.mm_items:
                if next(_model_specific_shm_values(item), None) is not None:
                    return True, True
                for val in (item.feature, item.precomputed_embeddings):
                    f_any, f_one = _classify_field_shm(val)
                    if f_one or (stop_on_any and f_any):
                        return True, f_one
                    has_any = has_any or f_any
    return has_any, False


def has_shm_features(recv_reqs):
    """Return True if any request in the list contains an SHM feature handle."""
    return classify_shm_features(recv_reqs, stop_on_any=True)[0]


def has_oneshot_shm_features(recv_reqs) -> bool:
    """Return True if any request contains a one-shot ShmPointerMMData that unlinks on materialize."""
    return classify_shm_features(recv_reqs)[1]


def _discard_tensor_or_list(value) -> None:
    if isinstance(value, ShmPointerMMData):
        value.close_and_unlink()
    elif isinstance(value, (list, tuple)):
        for tensor in value:
            if isinstance(tensor, ShmPointerMMData):
                tensor.close_and_unlink()


def discard_shm_features(obj) -> None:
    """Release SHM features that will not be consumed by this request."""
    if isinstance(obj, BaseBatchReq):
        for sub_obj in obj.batch:
            discard_shm_features(sub_obj)
        return
    if not isinstance(obj, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
        return
    if not isinstance(obj.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)):
        return
    if isinstance(obj.mm_inputs, MultimodalProcessorOutput):
        obj.mm_inputs = decode_object_fields(obj.mm_inputs)
    for item in obj.mm_inputs.mm_items:
        _discard_tensor_or_list(item.feature)
        _discard_tensor_or_list(item.precomputed_embeddings)
        # Rejecting a request must release its crop segments too, or each one
        # leaks a multi-megabyte /dev/shm allocation. Cached SHM refs are
        # sender-owned and are never unlinked by receivers.
        for _key, value in _model_specific_shm_values(item):
            value.close_and_unlink()


def strip_mm_features_for_pp_relay(reqs: List) -> List:
    """Copy requests for the next PP stage without raw multimodal features.

    Only the first PP rank embeds multimodal inputs; later ranks need just the pad
    values, which come from the item hash, so hashed items drop their feature tensor.
    """
    return [_strip_mm_features(req) for req in reqs]


def _strip_mm_features(req):
    if isinstance(req, BaseBatchReq):
        return msgspec.structs.replace(
            req, batch=[_strip_mm_features(sub_req) for sub_req in req.batch]
        )
    if not isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
        return req
    if not isinstance(req.mm_inputs, MultimodalProcessorOutput):
        return req
    items = req.mm_inputs.mm_items
    if not any(item.hash is not None and item.feature is not None for item in items):
        return req
    # An unhashed item keeps its feature: the next stage hashes it to derive the pad value.
    stripped_items = [
        msgspec.structs.replace(item, feature=None) if item.hash is not None else item
        for item in items
    ]
    stripped_mm_inputs = msgspec.structs.replace(req.mm_inputs, mm_items=stripped_items)
    return msgspec.structs.replace(req, mm_inputs=stripped_mm_inputs)


def _iter_cached_refs(mm_inputs):
    for item in _unique_mm_items(mm_inputs):
        for f in (item.feature, item.precomputed_embeddings):
            vals = f if isinstance(f, (list, tuple)) else (f,)
            for x in vals:
                if isinstance(x, CachedShmFeatureRef):
                    yield x


def _collect_cached_ref_keys(mm_inputs) -> set[tuple[str, bytes]]:
    return {(x.sender_id, x.cache_key) for x in _iter_cached_refs(mm_inputs)}


def refresh_cached_shm_refs(obj, shm_cache_sender: ShmFeatureSenderCache) -> None:
    """Re-stamp sequence metadata on cached refs after an async one-shot write."""
    if obj.mm_inputs:
        for ref in _iter_cached_refs(obj.mm_inputs):
            shm_cache_sender.refresh_ref_seq(ref)


def _unwrap_tensor_or_list(
    value, *, protected_keys: Optional[set[tuple[str, bytes]]] = None
):
    """Restore ShmPointerMMData and CachedShmFeatureRef wrappers back into tensors."""

    def mat(x):
        if isinstance(x, ShmPointerMMData):
            return x.materialize()
        if isinstance(x, CachedShmFeatureRef):
            return get_mm_shm_receiver_cache().resolve(x, protected_keys=protected_keys)
        return x

    if isinstance(value, _ANY_SHM_HANDLE_TYPES):
        return mat(value)
    if isinstance(value, (list, tuple)):
        seq = [mat(t) if isinstance(t, _ANY_SHM_HANDLE_TYPES) else t for t in value]
        return type(value)(seq) if isinstance(value, tuple) else seq
    return value


def unwrap_shm_features(obj):
    """
    Restore ShmPointerMMData and CachedShmFeatureRef wrappers back into tensors.
    Handles both single requests and batch requests.
    """
    if _get_is_default_transport() or get_serving().skip_tokenizer_init:
        return obj
    # Handle batch requests
    if isinstance(obj, BaseBatchReq):
        for sub_obj in obj.batch:
            unwrap_shm_features(sub_obj)
        return obj
    # Handle single requests
    if isinstance(
        obj, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
    ) and isinstance(obj.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)):
        unwrap_shm_mm_inputs(obj.mm_inputs)
    return obj


def unwrap_shm_mm_inputs(mm_inputs):
    """Restore the SHM handles of one request's processed multimodal inputs into
    tensors: ``unwrap_shm_features``'s step for a generate request, and the
    whole of it for a request type of a caller's own that carries such inputs."""
    if _get_is_default_transport() or get_serving().skip_tokenizer_init:
        return mm_inputs
    protected_keys = _collect_cached_ref_keys(mm_inputs)
    for item in mm_inputs.mm_items:
        if item.feature is not None:
            item.feature = _unwrap_tensor_or_list(
                item.feature, protected_keys=protected_keys
            )
        if item.precomputed_embeddings is not None:
            item.precomputed_embeddings = _unwrap_tensor_or_list(
                item.precomputed_embeddings, protected_keys=protected_keys
            )
        # Fresh dict, for the same copy.copy aliasing reason as the wrap.
        unwrapped = None
        for key, value in _model_specific_shm_values(item):
            if unwrapped is None:
                unwrapped = dict(item.model_specific_data)
            unwrapped[key] = value.materialize()
        if unwrapped is not None:
            item.model_specific_data = unwrapped
    return mm_inputs
