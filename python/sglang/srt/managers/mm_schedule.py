"""Multimodal embedding scheduling and cache coordination."""

import bisect
import logging
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.evs import EVSEmbeddingResult
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.runtime_context import get_mm, get_parallel, get_schedule
from sglang.srt.utils import is_hip, is_npu, is_xpu
from sglang.srt.utils.async_probe import maybe_assert_sum

logger = logging.getLogger(__name__)

_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()

embedding_cache: Optional[MultiModalStaticCache] = None
host_offload_event: Optional[torch.cuda.Event] = None

MultimodalEmbeddingError = Tuple[int, int, int]


def init_mm_embedding_cache(max_size: int = 0, host_size: int = 0):
    global embedding_cache
    embedding_cache = MultiModalStaticCache(max_size, host_size)


def clear_mm_embedding_cache() -> None:
    if embedding_cache is not None:
        embedding_cache.clear()
    drop_held_video_tails()


def get_embedding_chunk(
    embedding: torch.Tensor,
    extend_prefix_len: int,
    extend_seq_len: int,
    items_offset: List[Tuple[int, int]],
) -> Tuple[torch.Tensor, int, int]:
    """
    Extract a chunk of embeddings based on the specified prefix length, sequence length, and offset ranges.

    Args:
        embedding: The full embedding tensor to extract a chunk from
        extend_prefix_len: The starting position (prefix length) for extraction
        extend_seq_len: The number of tokens to extract
        items_offset: List of [start, end] offset ranges for multimodal items in the input sequence

    Returns:
        A tuple containing:
        - The extracted embedding chunk as a tensor
        - The start index used for extraction
        - The end index used for extraction

    Note:
        If there's no overlap between the requested range and the offset ranges,
        an empty tensor is returned with zeros for start and end indices.
    """
    start_index, end_index = 0, 0
    extend_start_index = extend_prefix_len
    extend_end_index = extend_prefix_len + extend_seq_len - 1

    for start, end in items_offset:
        if extend_start_index >= start and extend_start_index <= end:
            start_index += extend_start_index - start
        elif extend_start_index > end:
            start_index += end - start + 1

        if extend_end_index >= start and extend_end_index <= end:
            end_index += extend_end_index - start + 1
        elif extend_end_index > end:
            end_index += end - start + 1
    # some models' embedding is 3-dim, reshape it to 2-dim
    embedding = embedding.reshape(-1, embedding.shape[-1])
    embedding_chunk = embedding[start_index:end_index]
    return embedding_chunk, start_index, end_index


def _get_precomputed_embedding(
    items: List[MultimodalDataItem],
    items_size: List[int],
    prefix_length: List[int],
    extend_length: List[int],
    items_offset_list: List[List[Tuple[int, int]]],
    embedding_dim: int,
) -> Tuple[Optional[torch.Tensor], List[MultimodalEmbeddingError]]:
    """
    If all items have precomputed_embeddings, return their concatenation.
    If some but not all have precomputed_embeddings, raise NotImplementedError.
    If none have precomputed_embeddings, return None.
    """
    if host_offload_event is not None and any(
        isinstance(item.precomputed_embeddings, torch.Tensor)
        and item.precomputed_embeddings.is_cpu
        for item in items
    ):
        host_offload_event.synchronize()
    precomputed_embeddings = []
    errors = []
    max_iterations = min(len(items_size) - 1, len(prefix_length))

    for i in range(max_iterations):
        if items_size[i] == items_size[i + 1]:
            continue

        items_per_req = items[items_size[i] : items_size[i + 1]]
        extend_len = extend_length[i] if i < len(extend_length) else 0

        if any(item.precomputed_embeddings is None for item in items_per_req):
            chunk = None
        else:
            chunk = []
            for item in items_per_req:
                part = item.precomputed_embeddings
                expected = sum(end - start + 1 for start, end in item.offsets)
                actual = (
                    _embedding_token_count(part)
                    if part.ndim >= 2 and part.shape[-1] == embedding_dim
                    else -1
                )
                if actual != expected:
                    if not errors or errors[-1][0] != i:
                        errors.append((i, expected, actual))
                    part = part.new_zeros((expected, embedding_dim))
                chunk.append(
                    get_embedding_chunk(
                        part, prefix_length[i], extend_len, item.offsets
                    )[0]
                )

        if chunk is None and len(items_per_req) > 1:
            return None, []
        precomputed_embeddings.append(chunk)

    if any(feature is not None for feature in precomputed_embeddings):
        if not all(feature is not None for feature in precomputed_embeddings):
            raise NotImplementedError(
                "MM inputs where only some items are precomputed."
            )

        precomputed_embeddings = [
            tensor for chunks in precomputed_embeddings for tensor in chunks
        ]
        # Normalize device across chunks before concat.
        target_device = next(
            (t.device for t in precomputed_embeddings if t.is_cuda),
            precomputed_embeddings[0].device,
        )
        precomputed_embeddings = [
            t if t.device == target_device else t.to(target_device, non_blocking=True)
            for t in precomputed_embeddings
        ]
        result = (
            precomputed_embeddings[0]
            if len(precomputed_embeddings) == 1
            else torch.concat(precomputed_embeddings)
        )
        # some models embedding is 3-dim, reshape it to 2-dim (similar to get_embedding_chunk)
        result = result.reshape(-1, result.shape[-1])
        return result, errors
    return None, []


# A modality's embedding function. May return the combined [tokens, hidden]
# tensor, an EVSEmbeddingResult, or one tensor per input item. The per-item
# form lets encoders that naturally produce per-item outputs (e.g. a wav
# AutoEncoder looping over clips) skip an encoder-side torch.cat that
# per-item consumers (_get_chunked_embedding_by_item) would immediately
# split back apart — and each cached entry then owns its storage instead of
# being a view pinning the concatenated buffer.
DataEmbeddingFunc = Callable[
    [List[MultimodalDataItem]],
    torch.Tensor | List[torch.Tensor] | EVSEmbeddingResult,
]


class PrefetchedEmbeddingFunc(ABC):
    """A ``DataEmbeddingFunc`` that already holds some items' embeddings.

    The per-image paths take a held embedding in place of a vision pass.
    """

    @abstractmethod
    def __call__(
        self, items: List[MultimodalDataItem]
    ) -> torch.Tensor | List[torch.Tensor] | EVSEmbeddingResult:
        """Encode ``items`` that hold no embedding."""

    @abstractmethod
    def has_prefetched(self) -> bool:
        """Whether any embedding is held; lets the lookups below be skipped."""

    @abstractmethod
    def prefetched(
        self, item_key: Optional[bytes], token_count: int
    ) -> Optional[torch.Tensor]:
        """The held ``[token_count, hidden]`` embedding of an item, or None."""


def _prefetched_source(
    data_embedding_func: DataEmbeddingFunc,
) -> Optional[PrefetchedEmbeddingFunc]:
    if (
        isinstance(data_embedding_func, PrefetchedEmbeddingFunc)
        and data_embedding_func.has_prefetched()
    ):
        return data_embedding_func
    return None


def _flatten_embedding_result(
    embedding: torch.Tensor | List[torch.Tensor],
) -> torch.Tensor:
    """Normalize a DataEmbeddingFunc result to one [tokens, hidden] tensor."""
    if isinstance(embedding, list):
        if not embedding:
            raise ValueError(
                "DataEmbeddingFunc returned an empty per-item list; expected "
                "one entry per input item"
            )
        flat = [e.reshape(-1, e.shape[-1]) for e in embedding]
        return flat[0] if len(flat) == 1 else torch.cat(flat, dim=0)
    return embedding


def _embedding_token_count(embedding: torch.Tensor) -> int:
    """Return the number of multimodal tokens represented by an embedding."""
    # Vision encoders may return [tokens, hidden] or a higher-rank tensor.  The
    # scheduler always consumes the flattened token dimension.
    return embedding.reshape(-1, embedding.shape[-1]).shape[0]


def _pad_short_embedding(embedding: torch.Tensor, expected_tokens: int) -> torch.Tensor:
    embedding = embedding.reshape(-1, embedding.shape[-1])
    if embedding.shape[0] >= expected_tokens:
        return embedding
    return torch.cat(
        [
            embedding,
            embedding.new_zeros(
                expected_tokens - embedding.shape[0], embedding.shape[1]
            ),
        ],
        dim=0,
    )


def _validate_per_item_embeddings(
    data_embedding_func: DataEmbeddingFunc,
    items: List[MultimodalDataItem],
    embedding: torch.Tensor | List[torch.Tensor],
    token_counts: List[int],
    embedding_dim: int,
    device: torch.device,
) -> Tuple[List[torch.Tensor], Dict[int, Tuple[int, int]]]:
    """validate fresh outputs before cache admission; fillers are never cached"""
    if isinstance(embedding, list):
        retry = len(embedding) != len(items)
        outputs = embedding
    elif embedding.ndim < 2:
        retry = True
        outputs = []
    else:
        embedding = embedding.reshape(-1, embedding.shape[-1])
        retry = (
            embedding.shape[0] != sum(token_counts)
            or embedding.shape[1] != embedding_dim
        )
        outputs = [] if retry else list(embedding.split(token_counts))

    # every participating rank must agree before re-entering a TP-aware encoder
    parallel = get_parallel()
    groups = []
    if parallel.attn_tp_size > 1:
        groups.append(parallel.attn_tp_group)
    if parallel.attn_cp_size > 1 and all(
        parallel.attn_cp_group.device_group is not group.device_group
        for group in groups
    ):
        groups.append(parallel.attn_cp_group)
    if groups:
        retry_tensor = torch.tensor(int(retry), device=device)
        for group in groups:
            torch.distributed.all_reduce(
                retry_tensor,
                op=torch.distributed.ReduceOp.MAX,
                group=group.device_group,
            )
        retry = bool(retry_tensor.item())

    # a combined mismatch has no reliable item boundaries; retry each owner
    if retry:
        outputs = []
        for item in items:
            output = data_embedding_func([item])
            if isinstance(output, list):
                output = output[0] if len(output) == 1 else None
            outputs.append(output)

    errors = {}
    for i, (output, expected) in enumerate(zip(outputs, token_counts, strict=True)):
        actual = (
            -1
            if output is None or output.ndim < 2 or output.shape[-1] != embedding_dim
            else _embedding_token_count(output)
        )
        if actual != expected:
            errors[i] = (expected, actual)
            # the caller supplies the width even when the encoder returned []
            outputs[i] = (
                torch.zeros(expected, embedding_dim, device=device)
                if output is None
                else output.new_zeros((expected, embedding_dim))
            )
        else:
            outputs[i] = output.reshape(-1, output.shape[-1])
    return outputs, errors


def _discard_mismatched_cached_embedding(
    cache_key: Optional[int],
    expected_token_count: int,
    cached_token_count: int,
) -> None:
    """Log and remove a cache entry that cannot serve the current item."""
    logger.warning(
        "Discarding cached multimodal embedding due to a token-count mismatch: "
        "cache_key=%s, expected_tokens=%d, cached_tokens=%d. Recomputing embedding.",
        cache_key,
        expected_token_count,
        cached_token_count,
    )
    embedding_cache.free(cache_key, None)


def _can_skip_pre_embed_feature_move(data_embedding_func: DataEmbeddingFunc) -> bool:
    """Models that materialize and batch visual features inside their encoder.

    instead of performing multiple H2D for each mm feature from all mm_items (followed by concatenation on device),
    for some models which internally performs H2D on concated mm feature, these small H2D calls could be replaced with a single big H2D
    """
    owner = getattr(data_embedding_func, "__self__", None)
    if owner is None:
        return False
    if getattr(data_embedding_func, "__name__", None) not in (
        "get_image_feature",
        "get_video_feature",
    ):
        return False
    return owner.__class__.__name__ in {
        "Qwen3VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    }


def _move_items_to_device(
    items: List[MultimodalDataItem],
    device: torch.device,
    data_embedding_func: DataEmbeddingFunc,
) -> None:
    """Wait for feature readiness and upload unless the encoder defers the move."""
    defer_move = _can_skip_pre_embed_feature_move(data_embedding_func)
    if host_offload_event is not None and any(
        isinstance(item.feature, torch.Tensor) and item.feature.is_cpu for item in items
    ):
        if defer_move or device.type != "cuda":
            # Deferred encoders can read CPU subsets of a mixed-device batch.
            host_offload_event.synchronize()
        else:
            torch.cuda.current_stream(device).wait_event(host_offload_event)
    if defer_move:
        return
    for item in items:
        if isinstance(item.feature, torch.Tensor) and item.feature.device != device:
            item.feature = item.feature.to(device, non_blocking=True)


def _item_overlap(
    item: MultimodalDataItem, chunk_start: int, chunk_end: int
) -> Optional[int]:
    """Token count of an item with several runs, or None if none intersects the chunk."""
    if len(item.offsets) == 1:
        start, end = item.offsets[0]
        return end - start + 1 if end >= chunk_start and start < chunk_end else None
    if any(end >= chunk_start and start < chunk_end for start, end in item.offsets):
        return sum(end - start + 1 for start, end in item.offsets)
    return None


def _slice_item_chunk(
    emb: torch.Tensor, item: MultimodalDataItem, chunk_start: int, chunk_len: int
) -> torch.Tensor:
    if len(item.offsets) == 1:
        start, end = item.offsets[0]
        local_start = max(start, chunk_start) - start
        return emb[local_start : min(end + 1, chunk_start + chunk_len) - start]
    return get_embedding_chunk(emb, chunk_start, chunk_len, item.offsets)[0]


def _get_chunked_embedding_full(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items_per_req: List[MultimodalDataItem],
    items_offset: List[Tuple[int, int]],
    extend_prefix_len: int,
    extend_seq_len: int,
    input_ids: torch.Tensor,
    device: torch.device,
    embedding_dim: int,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[Tuple[int, int]]]:
    """
    Fallback: encode all items at once, cache combined result, extract chunk.
    Used for non-bundled items or EVS results.
    """
    item_hashes = [item.cache_key for item in embedding_items_per_req]
    embedding_items_hash = MultiModalStaticCache.combine_hashes(item_hashes)
    embedding_per_req = embedding_cache.get(
        item_hashes, combined_hash=embedding_items_hash
    )

    # A compact feature hash can collide for inputs with different token
    # counts.  Never feed a stale cache entry into the scheduler: the length
    # mismatch would otherwise surface much later in _adjust_embedding_length
    # as an unrecoverable prefill crash.
    if embedding_per_req is not None and not isinstance(
        embedding_per_req, EVSEmbeddingResult
    ):
        expected_token_count = sum(end - start + 1 for start, end in items_offset)
        cached_token_count = _embedding_token_count(embedding_per_req.embedding)
        if cached_token_count != expected_token_count:
            _discard_mismatched_cached_embedding(
                embedding_items_hash, expected_token_count, cached_token_count
            )
            embedding_per_req = None

    error = None
    fresh_embedding = embedding_per_req is None
    if fresh_embedding:
        _move_items_to_device(embedding_items_per_req, device, data_embedding_func)
        embedding = data_embedding_func(embedding_items_per_req)
        if isinstance(embedding, EVSEmbeddingResult):
            embedding_per_req = embedding
        else:
            expected_token_count = sum(end - start + 1 for start, end in items_offset)
            parts = embedding if isinstance(embedding, list) else [embedding]
            invalid_shape = any(
                part.ndim < 2 or part.shape[-1] != embedding_dim for part in parts
            )
            invalid_count = isinstance(embedding, list) and len(parts) != len(
                embedding_items_per_req
            )
            if invalid_shape or invalid_count:
                actual_token_count = -1
            else:
                embedding = _flatten_embedding_result(embedding)
                actual_token_count = _embedding_token_count(embedding)
            if actual_token_count != expected_token_count:
                error = (expected_token_count, actual_token_count)
                # a bundled result cannot be split reliably after a mismatch
                embedding = torch.zeros(
                    expected_token_count, embedding_dim, device=device
                )
            embedding_per_req = EmbeddingResult(embedding=embedding)
        if error is None:
            embedding_cache.set(embedding_items_hash, embedding_per_req)

    # Cache hits retain raw-input leases until request cleanup for eviction/re-prefill.

    if isinstance(embedding_per_req, EVSEmbeddingResult):
        item = embedding_items_per_req[0]
        input_ids, items_offset = (
            embedding_per_req.redistribute_pruned_frames_placeholders(
                input_ids,
                items_offset,
                item=item,
                extend_prefix_len=extend_prefix_len,
                extend_seq_len=extend_seq_len,
            )
        )

    embedding_per_req_chunk, _, _ = get_embedding_chunk(
        embedding=embedding_per_req.embedding,
        extend_prefix_len=extend_prefix_len,
        extend_seq_len=extend_seq_len,
        items_offset=items_offset,
    )
    return embedding_per_req_chunk, input_ids, error


@dataclass
class PerImageRequestInfo:
    """Metadata for a single request using the per-image encoding path."""

    req_idx: int
    items: List[MultimodalDataItem]
    items_offset: List[Tuple[int, int]]
    extend_prefix_len: int
    extend_seq_len: int
    overlapping: List[Tuple[int, MultimodalDataItem, int]] = field(default_factory=list)


def _batch_encode_per_image_misses(
    data_embedding_func: DataEmbeddingFunc,
    per_image_requests: List[PerImageRequestInfo],
    device: torch.device,
    embedding_dim: int,
) -> Tuple[
    Dict[Tuple[bytes, int], torch.Tensor],
    Dict[Tuple[bytes, int], Tuple[int, int]],
]:
    """
    Collect cache misses across ALL per-image requests, deduplicate by hash and
    expected token count, encode in a single ViT call, and populate the cache.

    Returns:
        hash_to_embedding: mapping from (item.cache_key, token_count) to its full
            embedding tensor.  Including the token count prevents two
            colliding hashes with different placeholder spans from being
            deduplicated within the same batch.
    """
    unique_misses: Dict[Tuple[bytes, int], Tuple[MultimodalDataItem, int]] = {}
    hash_to_embedding: Dict[Tuple[bytes, int], torch.Tensor] = {}
    malformed_embeddings: Dict[Tuple[bytes, int], Tuple[int, int]] = {}

    prefetched = _prefetched_source(data_embedding_func)
    # Phase 1a: find overlapping items per request and collect cache misses
    for req_info in per_image_requests:
        chunk_start = req_info.extend_prefix_len
        chunk_end = chunk_start + req_info.extend_seq_len  # exclusive
        overlapping = []
        if req_info.extend_seq_len > 0:
            for idx, item in enumerate(req_info.items):
                token_count = _item_overlap(item, chunk_start, chunk_end)
                if token_count is not None:
                    overlapping.append((idx, item, token_count))
        req_info.overlapping = overlapping

        for _idx, item, expected_token_count in overlapping:
            cache_key = (item.cache_key, expected_token_count)
            if cache_key in hash_to_embedding:
                continue
            if prefetched is not None:
                early = prefetched.prefetched(item.cache_key, expected_token_count)
                if early is not None:
                    hash_to_embedding[cache_key] = early
                    continue
            cached = embedding_cache.get_single(item.cache_key)
            if cached is not None:
                cached_embedding = cached.embedding
                cached_token_count = _embedding_token_count(cached_embedding)
                if cached_token_count == expected_token_count:
                    hash_to_embedding[cache_key] = cached_embedding
                else:
                    _discard_mismatched_cached_embedding(
                        item.cache_key, expected_token_count, cached_token_count
                    )
                    unique_misses[cache_key] = (item, expected_token_count)
            elif cache_key not in unique_misses:
                if (
                    item.offsets[0][0] >= chunk_start
                    and item.offsets[-1][1] < chunk_end
                    and item.can_defer_cuda_ipc_feature_reconstruction()
                ):
                    item.model_specific_data[BORROW_CUDA_IPC_FEATURE_KEY] = True
                unique_misses[cache_key] = (item, expected_token_count)

    # Phase 1b: single ViT call for all unique cache misses
    if unique_misses:
        ordered_cache_keys = list(unique_misses.keys())
        miss_items = [unique_misses[key][0] for key in ordered_cache_keys]
        token_counts = [unique_misses[key][1] for key in ordered_cache_keys]

        _move_items_to_device(miss_items, device, data_embedding_func)
        all_miss_embedding = data_embedding_func(miss_items)
        split_embeddings, errors = _validate_per_item_embeddings(
            data_embedding_func,
            miss_items,
            all_miss_embedding,
            token_counts,
            embedding_dim,
            device,
        )
        for i, (cache_key, emb) in enumerate(zip(ordered_cache_keys, split_embeddings)):
            if i in errors:
                malformed_embeddings[cache_key] = errors[i]
            elif embedding_cache.set(cache_key[0], EmbeddingResult(embedding=emb)):
                cached = embedding_cache.get_single(cache_key[0])
                if _embedding_token_count(cached.embedding) == cache_key[1]:
                    emb = cached.embedding
            # Keep a local ref (no extra GPU memory) so assembly never fails due to LRU eviction.
            hash_to_embedding[cache_key] = emb

    return hash_to_embedding, malformed_embeddings


def _get_chunked_embedding_by_item(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items_per_req: List[MultimodalDataItem],
    extend_prefix_len: int,
    extend_seq_len: int,
    device: torch.device,
    embedding_dim: int,
    *,
    cache_fresh_rows: bool = True,
) -> Tuple[List[torch.Tensor], Optional[Tuple[int, int]]]:
    """
    Return ordered item slices for one request's chunk.
    Items must already be split per image; an audio item may span several runs.
    """
    chunk_start = extend_prefix_len
    chunk_end = extend_prefix_len + extend_seq_len  # exclusive

    if extend_seq_len <= 0:
        return [], None

    overlapping = []
    for idx, item in enumerate(embedding_items_per_req):
        token_count = _item_overlap(item, chunk_start, chunk_end)
        if token_count is not None:
            overlapping.append((idx, item, token_count))

    if not overlapping:
        return [], None

    cached_embeddings = {}
    miss_items = []
    malformed = None
    prefetched = _prefetched_source(data_embedding_func)
    for idx, item, expected_token_count in overlapping:
        if prefetched is not None:
            early = prefetched.prefetched(item.cache_key, expected_token_count)
            if early is not None:
                cached_embeddings[idx] = early
                continue
        if not cache_fresh_rows and not embedding_cache.current_size:
            miss_items.append((idx, item, expected_token_count))
            continue
        cached = embedding_cache.get_single(item.cache_key)
        if cached is not None:
            cached_embedding = cached.embedding
            cached_token_count = _embedding_token_count(cached_embedding)
            if cached_token_count == expected_token_count:
                cached_embeddings[idx] = cached_embedding
            else:
                _discard_mismatched_cached_embedding(
                    item.cache_key, expected_token_count, cached_token_count
                )
                miss_items.append((idx, item, expected_token_count))
        else:
            miss_items.append((idx, item, expected_token_count))

    if miss_items:
        miss_item_list = [item for _, item, _ in miss_items]
        _move_items_to_device(miss_item_list, device, data_embedding_func)
        all_miss_embedding = data_embedding_func(miss_item_list)
        token_counts = [n for _, _, n in miss_items]
        split_embeddings, errors = _validate_per_item_embeddings(
            data_embedding_func,
            miss_item_list,
            all_miss_embedding,
            token_counts,
            embedding_dim,
            device,
        )
        for i, ((idx, item, expected_token_count), emb) in enumerate(
            zip(miss_items, split_embeddings)
        ):
            if i in errors:
                malformed = errors[i]
            elif cache_fresh_rows and embedding_cache.set(
                item.cache_key, EmbeddingResult(embedding=emb)
            ):
                cached = embedding_cache.get_single(item.cache_key)
                if _embedding_token_count(cached.embedding) == expected_token_count:
                    emb = cached.embedding
            cached_embeddings[idx] = emb

    chunks = [
        _slice_item_chunk(cached_embeddings[idx], item, chunk_start, extend_seq_len)
        for idx, item, _ in overlapping
    ]
    return chunks, malformed


def _assemble_per_image_chunk(
    overlapping: List[Tuple[int, MultimodalDataItem, int]],
    hash_to_embedding: Dict[Tuple[bytes, int], torch.Tensor],
    extend_prefix_len: int,
    extend_seq_len: int,
) -> List[torch.Tensor]:
    """
    Return ordered item slices for one request from pre-computed embeddings.
    All overlapping items must already have their embeddings in hash_to_embedding.
    """
    return [
        _slice_item_chunk(
            hash_to_embedding[(item.cache_key, token_count)],
            item,
            extend_prefix_len,
            extend_seq_len,
        )
        for _idx, item, token_count in overlapping
    ]


# ===== Long videos encoded by frame group =====
# For a model whose vision tower encodes each frame group on its own: only the
# groups a chunk touches, where the whole-video path would encode all of them.


class _HeldVideoTail(msgspec.Struct, frozen=True, kw_only=True):
    """The rows of a frame group past a chunk end, for the next chunk of its owner."""

    item_key: bytes
    group: int
    chunk_start: int
    epoch: int
    rows: Any


# One entry per request, keyed by rid: only the chunk boundary of the request's
# chunked prefill can cut a frame group.
_held_video_tails: Dict[str, _HeldVideoTail] = {}
# Bumped whenever the weights or the cache may have changed under a held tail.
_held_video_tail_epoch = 0
# Arbitrary: a 704x1280 frame group of Qwen3-VL-4B is 880 tokens, 17.2 MiB.
# A larger tail is not held, and the next chunk encodes its group again.
_MAX_HELD_VIDEO_TAIL_BYTES = 64 << 20
# Arbitrary: with the ViT CUDA graph on, every call takes this many frame
# groups, so one video resolution captures one graph shape.
_FRAME_GROUPS_PER_GRAPH_CALL = 4


def release_held_video_tail(rid: str) -> None:
    _held_video_tails.pop(rid, None)


def drop_held_video_tails() -> None:
    global _held_video_tail_epoch
    _held_video_tails.clear()
    _held_video_tail_epoch += 1


def _take_held_video_tail(
    owner_rid: Optional[str], item_key: bytes, group: int, chunk_start: int
) -> Optional[torch.Tensor]:
    if owner_rid is None:
        return None
    tail = _held_video_tails.pop(owner_rid, None)
    if tail is None or (
        tail.item_key,
        tail.group,
        tail.chunk_start,
        tail.epoch,
    ) != (item_key, group, chunk_start, _held_video_tail_epoch):
        return None
    return tail.rows


def _hold_video_tail(
    owner_rid: Optional[str],
    item_key: bytes,
    group: int,
    chunk_start: int,
    rows: torch.Tensor,
) -> None:
    if owner_rid is None:
        return
    if rows.numel() * rows.element_size() > _MAX_HELD_VIDEO_TAIL_BYTES:
        _held_video_tails.pop(owner_rid, None)
        return
    # A copy, so the rest of the encoder output it came from can be freed.
    _held_video_tails[owner_rid] = _HeldVideoTail(
        item_key=item_key,
        group=group,
        chunk_start=chunk_start,
        epoch=_held_video_tail_epoch,
        rows=rows.clone(),
    )


def _video_frame_group_temporal_patches(
    data_embedding_func: DataEmbeddingFunc,
) -> Optional[int]:
    """Read from the encoder's own class: a subclass is validated on its own."""
    if not isinstance(data_embedding_func, types.MethodType):
        return None
    return type(data_embedding_func.__self__).__dict__.get(
        "video_frame_group_temporal_patches"
    )


def _video_split_min_tokens() -> Optional[int]:
    min_tokens = envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.get()
    if min_tokens is None:
        min_tokens = get_schedule().chunked_prefill_size
    return min_tokens if min_tokens is not None and min_tokens > 0 else None


def _video_grid(item: MultimodalDataItem) -> Optional[Tuple[int, int, int]]:
    grid = item.model_specific_data.get("video_grid_thw")
    if not isinstance(grid, torch.Tensor) or tuple(grid.shape) != (1, 3):
        return None
    t, h, w = (int(v) for v in grid[0].tolist())
    return t, h, w


def _groupable_video_grid(item: MultimodalDataItem) -> Optional[Tuple[int, int, int]]:
    if (
        not item.is_video()
        or item.precomputed_embeddings is not None
        # Only the encoding rank reconstructs a deferred feature.
        or item.model_specific_data.get(
            DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, False
        )
    ):
        return None
    grid = _video_grid(item)
    if grid is None:
        return None
    t, h, w = grid
    span_tokens = {end - start + 1 for start, end in item.offsets}
    # One placeholder run per temporal patch, all of one size.
    if (
        t >= 1
        and len(item.offsets) == t
        and len(span_tokens) == 1
        and (h * w) % span_tokens.pop() == 0
    ):
        return grid
    return None


class _FrameGroupRequest(msgspec.Struct, frozen=True, kw_only=True):
    req_idx: int
    owner_rid: Optional[str]
    items: List[Any]
    split: List[bool]
    clip_runs: Dict[int, int]
    dp_packs: bool
    temporal_patches_per_group: int
    chunk_start: int
    chunk_end: int


def _plan_frame_groups(
    data_embedding_func: DataEmbeddingFunc,
    req_info: "PerImageRequestInfo",
    owner_rid: Optional[str],
) -> Optional[_FrameGroupRequest]:
    """Decide from metadata alone, which every rank holds alike: the encoder
    class's declaration, offsets, video_grid_thw, the deferral marker, the cache
    size and the chunk size. A feature differs by rank and is never read."""
    temporal_patches = _video_frame_group_temporal_patches(data_embedding_func)
    if temporal_patches is None:
        return None
    min_tokens = _video_split_min_tokens()
    if min_tokens is None:
        return None
    items = req_info.items
    tokens = sum(end - start + 1 for item in items for start, end in item.offsets)
    if tokens <= min_tokens:
        return None
    # The whole-video path caches the request's videos as one entry.
    bytes_per_token = data_embedding_func.__self__.video_embedding_bytes_per_token()
    if tokens * bytes_per_token <= embedding_cache.max_size:
        return None
    chunk_start = req_info.extend_prefix_len
    chunk_end = chunk_start + req_info.extend_seq_len
    split = []
    clip_runs = None
    run_start = 0
    has_split = False
    shards = None
    run_work = None
    for i, item in enumerate(items):
        grid = _groupable_video_grid(item)
        eligible = grid is not None
        long_clip = eligible and len(item.offsets) > 1
        if shards is None and eligible and len(items) > 1:
            if (
                envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
                or envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.get() is not None
            ):
                shards = 0
            else:
                shards = (
                    get_parallel().attn_tp_size if get_mm().mm_enable_dp_encoder else 1
                )
                clip_runs = {}
        # A single patch can straddle several chunks too. Use the request's
        # bounded tail for it without inserting cold rows into the shared LRU.
        partial_patch = False
        if eligible and not long_clip and owner_rid is not None:
            start, end = item.offsets[0]
            partial_patch = start < chunk_start <= end or start < chunk_end <= end
        split.append(long_clip or partial_patch)
        has_split |= long_clip
        if len(items) == 1 or shards == 0:
            continue
        if (
            not eligible
            or item.offsets[0][0] < chunk_start
            or item.offsets[-1][1] >= chunk_end
        ):
            run_start = i + 1
            continue
        if shards > 1:
            # Balance by frames and rows per frame, independent of orientation.
            if not long_clip:
                run_start = i + 1
                continue
            work = (grid[0], grid[1] * grid[2])
            if i == run_start or work != run_work:
                run_start = i
                run_work = work
            if (i + 1 - run_start) % shards == 0:
                clip_runs[run_start] = i + 1
        elif i > run_start:
            split[i - 1] = split[i] = True
            clip_runs[run_start] = i + 1
        elif long_clip:
            clip_runs[i] = i + 1
    if not has_split:
        return None
    return _FrameGroupRequest(
        req_idx=req_info.req_idx,
        owner_rid=owner_rid,
        items=items,
        split=split,
        clip_runs=clip_runs or {},
        dp_packs=shards is not None and shards > 1,
        temporal_patches_per_group=temporal_patches,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
    )


def _tokens_before(spans: List[Tuple[int, int]], position: int) -> int:
    return sum(max(0, min(end + 1, position) - start) for start, end in spans)


def _frame_group_item(
    item: MultimodalDataItem, first_patch: int, num_patches: int
) -> MultimodalDataItem:
    t, h, w = _video_grid(item)
    rows = h * w
    feature = item.feature
    # Any transport proxy but a deferred one was reconstructed on receipt.
    assert isinstance(feature, torch.Tensor), type(feature)
    assert feature.shape[0] == t * rows, (tuple(feature.shape), (t, h, w))
    group = MultimodalDataItem(
        modality=item.modality,
        offsets=item.offsets[first_patch : first_patch + num_patches],
        feature=feature.narrow(0, first_patch * rows, num_patches * rows),
        model_specific_data={
            "video_grid_thw": item.model_specific_data["video_grid_thw"].new_tensor(
                [[num_patches, h, w]]
            )
        },
    )
    group.set_identity(
        structured_digest(
            ("video_frame_group", item.cache_key, first_patch, num_patches)
        )
    )
    return group


def _frame_group_pack_items(
    item: MultimodalDataItem, pack: range, per_group: int
) -> List[MultimodalDataItem]:
    """A pack as one shorter video per encoder shard, so each shard's tower takes
    the whole-video path of main, on fewer frames."""
    t = _video_grid(item)[0]
    shards = get_parallel().attn_tp_size if get_mm().mm_enable_dp_encoder else 1
    shards = min(shards, len(pack))
    bounds = [pack.start + len(pack) * k // shards for k in range(shards + 1)]
    return [
        _frame_group_item(
            item, first * per_group, min(stop * per_group, t) - first * per_group
        )
        for first, stop in zip(bounds, bounds[1:])
    ]


def _frame_group_packs(
    groups: range, num_groups: int, group_patches: int
) -> List[range]:
    """The encoder calls that cover the needed frame groups, as group ranges."""
    if not groups:
        return []
    graph = envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
    max_patches = envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.get()
    if max_patches is not None:
        per_call = max(1, max_patches // group_patches)
    elif graph:
        per_call = _FRAME_GROUPS_PER_GRAPH_CALL
    else:
        return [groups]
    packs = []
    for start in range(groups.start, groups.stop, per_call):
        stop = min(start + per_call, groups.stop)
        if graph and stop - start < per_call:
            # A shorter call would capture a graph of its own: take a full pack of
            # the video around the remainder, encoding up to per_call - 1 extra groups.
            start = max(0, min(start, num_groups - per_call))
            stop = min(start + per_call, num_groups)
        packs.append(range(start, stop))
    return packs


def _encode_frame_group_pack(
    data_embedding_func: DataEmbeddingFunc,
    pack_items: List[MultimodalDataItem],
    device: torch.device,
) -> torch.Tensor:
    _move_items_to_device(pack_items, device, data_embedding_func)
    embedding = data_embedding_func(pack_items)
    if isinstance(embedding, list):
        assert len(embedding) == len(pack_items), (len(embedding), len(pack_items))
        embedding = torch.cat([e.reshape(-1, e.shape[-1]) for e in embedding])
    return embedding.reshape(-1, embedding.shape[-1])


def _encode_frame_groups(
    data_embedding_func: DataEmbeddingFunc,
    item: MultimodalDataItem,
    groups: range,
    per_group: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    t, h, w = _video_grid(item)
    num_groups = -(-t // per_group)
    encoded: Dict[int, torch.Tensor] = {}
    for pack in _frame_group_packs(groups, num_groups, per_group * h * w):
        rows = _encode_frame_group_pack(
            data_embedding_func,
            _frame_group_pack_items(item, pack, per_group),
            device,
        )
        group_tokens = [
            sum(
                end - start + 1
                for start, end in item.offsets[g * per_group : (g + 1) * per_group]
            )
            for g in pack
        ]
        for group, group_rows in zip(pack, torch.split(rows, group_tokens, dim=0)):
            if group in groups:
                encoded.setdefault(group, group_rows)
    return encoded


def _cached_single_patch(item: MultimodalDataItem) -> Optional[torch.Tensor]:
    cached = embedding_cache.get_single(item.cache_key)
    lo, hi = item.offsets[0]
    if cached is not None and _embedding_token_count(cached.embedding) == hi - lo + 1:
        return cached.embedding.reshape(-1, cached.embedding.shape[-1])
    return None


def _video_chunk_by_frame_group(
    data_embedding_func: DataEmbeddingFunc,
    item: MultimodalDataItem,
    request: _FrameGroupRequest,
    device: torch.device,
) -> List[torch.Tensor]:
    """The video's rows in the chunk, one slice per frame group the chunk touches."""
    spans = item.offsets
    t = _video_grid(item)[0]
    per_group = request.temporal_patches_per_group
    chunk_start, chunk_end = request.chunk_start, request.chunk_end
    first_span = bisect.bisect_left(spans, chunk_start, key=lambda span: span[1])
    if first_span == t or spans[first_span][0] >= chunk_end:
        return []
    if t == 1 and embedding_cache.current_size:
        rows = _cached_single_patch(item)
        if rows is not None:
            return [_slice_item_chunk(rows, item, chunk_start, chunk_end - chunk_start)]
    end_group = first_span // per_group
    while end_group * per_group < t and spans[end_group * per_group][0] < chunk_end:
        end_group += 1
    touched = range(first_span // per_group, end_group)

    held = None
    if spans[touched[0] * per_group][0] < chunk_start:
        held = _take_held_video_tail(
            request.owner_rid, item.cache_key, touched[0], chunk_start
        )
    encoded = _encode_frame_groups(
        data_embedding_func,
        item,
        touched[1:] if held is not None else touched,
        per_group,
        device,
    )

    slices = []
    for group in touched:
        group_spans = spans[group * per_group : (group + 1) * per_group]
        lo = _tokens_before(group_spans, chunk_start)
        hi = _tokens_before(group_spans, chunk_end)
        rows = held[: hi - lo] if group not in encoded else encoded[group][lo:hi]
        rest = held[hi - lo :] if group not in encoded else encoded[group][hi:]
        slices.append(rows)
        if rest.shape[0] > 0:
            _hold_video_tail(request.owner_rid, item.cache_key, group, chunk_end, rest)
    return slices


def _encode_frame_group_request(
    data_embedding_func: DataEmbeddingFunc,
    request: _FrameGroupRequest,
    device: torch.device,
    embedding_dim: int,
) -> Tuple[List[torch.Tensor], Optional[Tuple[int, int]]]:
    """The request's chunk slices in item order: a split video by frame group,
    its other videos per item through the cache."""
    chunk_len = request.chunk_end - request.chunk_start
    whole = [item for item, split in zip(request.items, request.split) if not split]
    whole_chunks, malformed = _get_chunked_embedding_by_item(
        data_embedding_func,
        whole,
        request.chunk_start,
        chunk_len,
        device,
        embedding_dim,
        cache_fresh_rows=False,
    )
    whole_slices = iter(whole_chunks)
    slices = []
    run_end = 0
    for i, (item, split) in enumerate(zip(request.items, request.split)):
        if i < run_end:
            continue
        if i in request.clip_runs:
            # These rows are already in prompt order. The request exceeds the
            # cache budget, so keep the pack together and out of the shared LRU.
            run_end = request.clip_runs[i]
            clips = request.items[i:run_end]
            # A one-patch clip can already be in the shared per-item cache.
            # Keep hits in prompt order and encode only the remaining rows.
            if request.dp_packs or not embedding_cache.current_size:
                slices.append(
                    _encode_frame_group_pack(data_embedding_func, clips, device)
                )
                continue
            hits = {}
            for k, clip in enumerate(clips):
                if len(clip.offsets) == 1:
                    rows = _cached_single_patch(clip)
                    if rows is not None:
                        hits[k] = rows
            if not hits:
                slices.append(
                    _encode_frame_group_pack(data_embedding_func, clips, device)
                )
                continue
            misses = [clip for k, clip in enumerate(clips) if k not in hits]
            encoded = iter(())
            if misses:
                rows = _encode_frame_group_pack(data_embedding_func, misses, device)
                if len(misses) == 1:
                    encoded = iter((rows,))
                else:
                    # _groupable_video_grid already validated uniform spans.
                    lengths = [
                        len(c.offsets) * (c.offsets[0][1] - c.offsets[0][0] + 1)
                        for c in misses
                    ]
                    encoded = iter(rows.split(lengths))
            slices.extend(
                hits[k] if k in hits else next(encoded) for k in range(len(clips))
            )
        elif split:
            slices.extend(
                _video_chunk_by_frame_group(data_embedding_func, item, request, device)
            )
        elif _item_overlap(item, request.chunk_start, request.chunk_end) is not None:
            slices.append(next(whole_slices))
    return slices, malformed


def _get_chunked_prefill_embedding(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items: List[MultimodalDataItem],
    items_size: List[int],
    prefix_length: List[int],
    extend_length: List[int],
    items_offset_list: List[List[Tuple[int, int]]],
    input_ids: torch.Tensor,
    embedding_dim: int,
    owner_rids: Optional[List[str]] = None,
) -> tuple[torch.Tensor | None, torch.Tensor, List[MultimodalEmbeddingError]]:
    """
    Chunked prefill embedding: encode items across all requests and extract
    per-request chunks. Images from all requests are batched into a single
    ViT call for efficiency.
    """
    device = input_ids.device
    # FIXME(Xinyuan): temporary workaround for eagle3
    max_iterations = min(len(items_size) - 1, len(prefix_length))

    # Phase 0: classify requests into per-image vs full/EVS path
    per_image_requests = []  # batched ViT encoding
    full_path_requests = []  # per-request encoding (EVS etc.)
    frame_group_requests = []  # long videos, per request
    all_chunks: List[Tuple[int, torch.Tensor]] = []
    errors: List[MultimodalEmbeddingError] = []

    for i in range(max_iterations):
        if items_size[i] == items_size[i + 1]:
            continue
        embedding_items_per_req = embedding_items[items_size[i] : items_size[i + 1]]
        items_offset = items_offset_list[i]
        assert items_offset is not None, items_offset

        extend_prefix_len = prefix_length[i]
        extend_seq_len = extend_length[i] if i < len(extend_length) else 0
        if extend_seq_len <= 0:
            continue

        # Multi-span items (e.g. videos) use the full encoder path below.
        # Do not encode them for chunks before, after, or between their spans.
        if not any(
            end >= extend_prefix_len and start < extend_prefix_len + extend_seq_len
            for start, end in items_offset
        ):
            continue

        req_info = PerImageRequestInfo(
            req_idx=i,
            items=embedding_items_per_req,
            items_offset=items_offset,
            extend_prefix_len=extend_prefix_len,
            extend_seq_len=extend_seq_len,
        )

        # Audio items may span several runs (interleaved with transcript text).
        is_per_image = all(
            len(item.offsets) == 1 or item.is_audio()
            for item in embedding_items_per_req
        )
        if is_per_image:
            if _is_hip or _is_xpu:
                # ROCm CI regressed with one large cross-request ViT batch; keep
                # the previous per-request path on HIP/XPU while CUDA and NPU use batching.
                chunk_slices, error = _get_chunked_embedding_by_item(
                    data_embedding_func,
                    embedding_items_per_req,
                    extend_prefix_len,
                    extend_seq_len,
                    device,
                    embedding_dim,
                )
                all_chunks.extend((i, chunk) for chunk in chunk_slices)
                if error is not None:
                    errors.append((i, *error))
            else:
                per_image_requests.append(req_info)
        else:
            frame_group_request = _plan_frame_groups(
                data_embedding_func,
                req_info,
                owner_rid=None if owner_rids is None else owner_rids[i],
            )
            if frame_group_request is None:
                full_path_requests.append(req_info)
            else:
                frame_group_requests.append(frame_group_request)

    # Phase 1: batch encode all per-image cache misses in ONE ViT call
    hash_to_embedding: Dict[Tuple[bytes, int], torch.Tensor] = {}
    malformed_embeddings: Dict[Tuple[bytes, int], Tuple[int, int]] = {}
    if per_image_requests:
        hash_to_embedding, malformed_embeddings = _batch_encode_per_image_misses(
            data_embedding_func, per_image_requests, device, embedding_dim
        )

    # Phase 2: assemble per-request chunks in original request order
    for req_info in per_image_requests:
        chunk_slices = _assemble_per_image_chunk(
            req_info.overlapping,
            hash_to_embedding,
            req_info.extend_prefix_len,
            req_info.extend_seq_len,
        )
        for _, item, expected_tokens in req_info.overlapping:
            malformed = malformed_embeddings.get((item.cache_key, expected_tokens))
            if malformed is not None:
                errors.append((req_info.req_idx, *malformed))
                break
        all_chunks.extend((req_info.req_idx, chunk) for chunk in chunk_slices)

    for req_info in full_path_requests:
        chunk_embedding, input_ids, error = _get_chunked_embedding_full(
            data_embedding_func,
            req_info.items,
            req_info.items_offset,
            req_info.extend_prefix_len,
            req_info.extend_seq_len,
            input_ids,
            device,
            embedding_dim,
        )
        if chunk_embedding is not None:
            all_chunks.append((req_info.req_idx, chunk_embedding))
        if error is not None:
            errors.append((req_info.req_idx, *error))

    for request in frame_group_requests:
        chunks, error = _encode_frame_group_request(
            data_embedding_func, request, device, embedding_dim
        )
        if error is not None:
            errors.append((request.req_idx, *error))
        all_chunks.extend((request.req_idx, chunk) for chunk in chunks)

    # Sort by original request index to maintain correct output order
    all_chunks.sort(key=lambda x: x[0])
    embedding_list = [chunk for _, chunk in all_chunks]

    if len(embedding_list) == 0:
        return None, input_ids, errors
    if len(embedding_list) == 1:
        return embedding_list[0], input_ids, errors
    return torch.concat(embedding_list, dim=0), input_ids, errors


def _get_multimodal_mask(
    input_ids: torch.Tensor, placeholder_tensor: torch.Tensor
) -> torch.Tensor:
    # placeholder_tensor arrives sorted from embed_mm_inputs. torch.isin
    # brute-forces only while P < 10 * N**0.145 (P placeholders, N ids); past
    # that it sorts with unique(), whose count syncs the host. The sorted
    # lookup never syncs.
    assert placeholder_tensor.numel() > 0
    placeholders = placeholder_tensor.to(input_ids.dtype)
    idx = torch.searchsorted(placeholders, input_ids)
    idx.clamp_(max=placeholders.numel() - 1)
    return (placeholders[idx] == input_ids).unsqueeze(-1)


def _count_mm_tokens_in_extend(
    prefix_length: List[int],
    extend_length: List[int],
    items_offset_list: List[List[Tuple[int, int]]],
) -> int:
    """Count MM placeholders from host offsets without reading back the GPU mask."""
    num_mm_tokens = 0
    for i, (extend_start, items_offset) in enumerate(
        zip(prefix_length, items_offset_list)
    ):
        extend_end = extend_start + (extend_length[i] if i < len(extend_length) else 0)
        for item_start, item_end in items_offset:
            overlap_start = max(item_start, extend_start)
            overlap_end = min(item_end + 1, extend_end)
            num_mm_tokens += max(overlap_end - overlap_start, 0)

    return num_mm_tokens


def _adjust_embedding_length(
    embedding: torch.Tensor,
    num_mm_tokens_in_input_ids: int,
    logger,
) -> torch.Tensor:
    num_mm_tokens_in_embedding = embedding.shape[0]
    if num_mm_tokens_in_input_ids != num_mm_tokens_in_embedding:
        logger.warning(
            f"Number of tokens in multimodal embedding does not match those in the input text. "
            f"Got {num_mm_tokens_in_input_ids} tokens in the text but {num_mm_tokens_in_embedding} "
            f"tokens from multimodal embeddings."
        )
        if num_mm_tokens_in_input_ids < num_mm_tokens_in_embedding:
            chunked_prefill_size = get_schedule().chunked_prefill_size
            if chunked_prefill_size != -1:
                logger.warning(
                    "You may want to avoid this issue by raising `chunked_prefill_size`, or disabling chunked prefill"
                )
            # extract from the end: this is a compromise
            if embedding.dim() == 2:
                embedding = embedding[-num_mm_tokens_in_input_ids:, :]
            else:
                num_multimodal = num_mm_tokens_in_input_ids // embedding.shape[0]
                embedding = embedding[-num_multimodal:, :]
        else:
            raise RuntimeError(
                f"Insufficient multimodal embedding length: {num_mm_tokens_in_input_ids=} vs {num_mm_tokens_in_embedding=}. This is an internal error"
            )
    return embedding


def get_embedding_and_mask(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items: List[MultimodalDataItem],
    placeholder_tensor: torch.Tensor,
    input_ids: torch.Tensor,
    items_size: List[int],
    prefix_length: List[int],
    extend_length: List[int],
    items_offset_list: List[List[Tuple[int, int]]],
    embedding_dim: int,
    owner_rids: Optional[List[str]] = None,
) -> Tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    List[MultimodalEmbeddingError],
]:
    """
    Generate multimodal embeddings and create a mask for identifying their positions in the input sequence.

    Args:
        data_embedding_func: Function that generates embeddings for multimodal items
        embedding_items: List of multimodal items to embed
        placeholder_tensor: Tensor containing token IDs that serve as placeholders for multimodal content
        input_ids: The input token IDs tensor
        items_size: Cumulative sizes of multimodal items per request
        prefix_length: Prefix lengths for each request
        extend_length: Sequence lengths for each request
        items_offset_list: List of offset ranges for multimodal items in each request
        owner_rids: Request ids in request order, if known; only then is a frame
            group cut by a chunk end held for the owner's next chunk

    Returns:
        A tuple containing:
        - The generated embeddings tensor
        - A boolean mask tensor indicating where these embeddings should be placed
        - If EVS is used, the pruned input ids tensor; otherwise, the original input ids tensor
    """
    original_input_ids = input_ids
    num_mm_tokens_in_input_ids = _count_mm_tokens_in_extend(
        prefix_length,
        extend_length,
        items_offset_list,
    )

    # 1. Get embedding
    embedding, errors = _get_precomputed_embedding(
        embedding_items,
        items_size,
        prefix_length,
        extend_length,
        items_offset_list,
        embedding_dim,
    )
    if embedding is None:
        embedding, input_ids, errors = _get_chunked_prefill_embedding(
            data_embedding_func,
            embedding_items,
            items_size,
            prefix_length,
            extend_length,
            items_offset_list,
            input_ids,
            embedding_dim,
            owner_rids=owner_rids,
        )
        if embedding is None:
            return None, None, input_ids, errors
    # 2. Get mask
    if _is_npu:
        torch.npu.current_stream().synchronize()
    special_multimodal_mask = _get_multimodal_mask(input_ids, placeholder_tensor)
    # 3. Adjust embedding length if needed
    if input_ids is not original_input_ids:
        # EVS rewrites placeholder spans after pruning, making the original offsets stale.
        num_mm_tokens_in_input_ids = special_multimodal_mask.sum().item()
    else:
        maybe_assert_sum(
            special_multimodal_mask,
            num_mm_tokens_in_input_ids,
            "MM placeholder count derived from offsets does not match input_ids",
        )
    embedding = _adjust_embedding_length(embedding, num_mm_tokens_in_input_ids, logger)
    return embedding, special_multimodal_mask, input_ids, errors
