"""Multimodal embedding scheduling and cache coordination."""

import bisect
import logging
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Hashable, List, Optional, Tuple

import msgspec
import numpy as np
import torch

from sglang.srt.disaggregation.encoder.effective_mode import (
    EPD_SEG_CACHE_REF_KEY,
    EPD_SEG_DTYPE_KEY,
    EPD_SEG_HIDDEN_KEY,
    EPD_SEG_OWNER_KEY,
    EPD_SEG_RELEASED_KEY,
    is_epd_segmented_item,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.evs import EVSEmbeddingResult
from sglang.srt.multimodal.mm_utils import get_dp_encoder_lb_assignment
from sglang.srt.multimodal.transport.cuda_ipc import (
    BORROW_CUDA_IPC_FEATURE_KEY,
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    DP_ENCODER_RANK_KEY,
    CudaIpcTensorTransportProxy,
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


def init_mm_embedding_cache(max_size: int = 0, host_size: int = 0):
    global embedding_cache
    embedding_cache = MultiModalStaticCache(max_size, host_size)
    _prefill_rows.clear()


def clear_mm_embedding_cache() -> None:
    if embedding_cache is not None:
        embedding_cache.clear()
    drop_held_video_tails()


def get_embedding_chunk(
    embedding: torch.Tensor,
    extend_prefix_len: int,
    extend_seq_len: int,
    items_offset: List[Tuple[int, int]],
    first_row: int = 0,
) -> Tuple[torch.Tensor, int, int]:
    """
    Extract a chunk of embeddings based on the specified prefix length, sequence length, and offset ranges.

    Args:
        embedding: The full embedding tensor to extract a chunk from
        extend_prefix_len: The starting position (prefix length) for extraction
        extend_seq_len: The number of tokens to extract
        items_offset: List of [start, end] offset ranges for multimodal items in the input sequence
        first_row: Index of the first row that `embedding` still holds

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
    assert (
        0 <= first_row <= start_index <= end_index <= first_row + embedding.shape[0]
    ), f"{first_row=} {start_index=} {end_index=} {embedding.shape=}"
    embedding_chunk = embedding[start_index - first_row : end_index - first_row]
    return embedding_chunk, start_index, end_index


def _get_precomputed_embedding(
    items: List[MultimodalDataItem],
    items_size: List[int],
    prefix_length: List[int],
    extend_length: List[int],
    items_offset_list: List[List[Tuple[int, int]]],
) -> Optional[torch.Tensor]:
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
    max_iterations = min(len(items_size) - 1, len(prefix_length))

    for i in range(max_iterations):
        if items_size[i] == items_size[i + 1]:
            continue

        items_per_req = items[items_size[i] : items_size[i + 1]]
        extend_len = extend_length[i] if i < len(extend_length) else 0

        if any(item.precomputed_embeddings is None for item in items_per_req):
            chunk = None
        else:
            chunk = [
                get_embedding_chunk(
                    item.precomputed_embeddings,
                    prefix_length[i],
                    extend_len,
                    item.offsets,
                )[0]
                for item in items_per_req
            ]

        if chunk is None and len(items_per_req) > 1:
            return None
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
        return result
    return None


def _epd_seg_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, str(name).rsplit(".", 1)[-1], None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Invalid EPD segment dtype {name!r}")
    return dtype


def _get_segmented_precomputed_embedding(
    items: List[MultimodalDataItem],
    items_size: List[int],
    prefix_length: List[int],
    extend_length: List[int],
    *,
    tp_group_override=None,
    device_override: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    """Rebuild the extend-range embedding rows of a segmented EPD batch."""
    seg_item = next((it for it in items if is_epd_segmented_item(it)), None)
    if seg_item is None:
        return None

    if tp_group_override is not None:
        group = tp_group_override
    else:
        tp_group = None
        try:
            tp_group = get_parallel().tp_group
        except (RuntimeError, AttributeError, ValueError):
            pass
        if tp_group is not None:
            group = tp_group
        else:
            from sglang.srt.distributed.parallel_state import get_tp_group

            group = get_tp_group()
    my_rank = group.rank_in_group
    world = group.world_size
    hidden = int(seg_item.model_specific_data[EPD_SEG_HIDDEN_KEY])
    dtype = _epd_seg_dtype(seg_item.model_specific_data[EPD_SEG_DTYPE_KEY])
    device = (
        device_override
        if device_override is not None
        else torch.device("cuda", torch.cuda.current_device())
    )

    pieces = []
    rows_per_rank = [0] * world
    max_iterations = min(len(items_size) - 1, len(prefix_length))
    for i in range(max_iterations):
        if items_size[i] == items_size[i + 1]:
            continue
        ext_lo = prefix_length[i]
        ext_hi = ext_lo + (extend_length[i] if i < len(extend_length) else 0) - 1
        for item in items[items_size[i] : items_size[i + 1]]:
            owner = (
                int(item.model_specific_data[EPD_SEG_OWNER_KEY])
                if is_epd_segmented_item(item)
                else None
            )
            base = 0
            for start, end in item.offsets:
                lo, hi = max(start, ext_lo), min(end, ext_hi)
                if lo <= hi:
                    if owner is not None and item.model_specific_data.get(
                        EPD_SEG_RELEASED_KEY
                    ):
                        raise RuntimeError(
                            "EPD segmented item embeddings were already released; cannot re-prefill"
                        )
                    if owner is None and item.precomputed_embeddings is None:
                        raise NotImplementedError(
                            "EPD segmented batch mixed with non-precomputed MM items."
                        )
                    n = hi - lo + 1
                    row_lo = base + lo - start
                    pos = None
                    if owner is not None:
                        pos = rows_per_rank[owner]
                        rows_per_rank[owner] += n
                    pieces.append((item, row_lo, row_lo + n, owner, pos))
                base += end - start + 1

    from sglang.srt.distributed.parallel_state import GroupCoordinator

    max_rows = max(rows_per_rank)
    non_zero_owners = [r for r, cnt in enumerate(rows_per_rank) if cnt > 0]
    use_sole_broadcast = (
        world > 1 and len(non_zero_owners) == 1 and isinstance(group, GroupCoordinator)
    )
    gathered = None
    if max_rows > 0:
        local = torch.empty((max_rows, hidden), dtype=dtype, device=device)
        for item, row_lo, row_hi, owner, pos in pieces:
            if owner != my_rank:
                continue
            cache_ref = item.model_specific_data.get(EPD_SEG_CACHE_REF_KEY)
            if cache_ref is not None:
                cache_ref.copy_rows_to_gpu(row_lo, row_hi, local, pos)
            else:
                src = item.precomputed_embeddings
                if src is None:
                    raise RuntimeError(
                        "EPD segment owner rank is missing its cached embedding"
                    )
                src = src.reshape(-1, src.shape[-1])
                local[pos : pos + row_hi - row_lo].copy_(
                    src[row_lo:row_hi], non_blocking=True
                )

        if use_sole_broadcast:
            gathered = group.broadcast(local, src=non_zero_owners[0])
        elif world > 1:
            gathered = group.all_gather(local, dim=0)
        else:
            gathered = local

    out = []
    for item, row_lo, row_hi, owner, pos in pieces:
        if owner is None:
            src = item.precomputed_embeddings
            src = src.reshape(-1, src.shape[-1])
            out.append(src[row_lo:row_hi].to(device, non_blocking=True))
        else:
            base = pos if use_sole_broadcast else owner * max_rows + pos
            out.append(gathered[base : base + row_hi - row_lo])
    if not out:
        return torch.empty((0, hidden), dtype=dtype, device=device)
    return torch.cat(out) if len(out) > 1 else out[0]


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

    @abstractmethod
    def holds_for(self, rid: Optional[str], item_key: Optional[bytes]) -> bool:
        """Whether the item stays available until ``rid`` finishes."""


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
    emb: torch.Tensor,
    item: MultimodalDataItem,
    chunk_start: int,
    chunk_len: int,
    first_row: int = 0,
) -> Tuple[torch.Tensor, int]:
    if len(item.offsets) == 1:
        start, end = item.offsets[0]
        local_start = max(start, chunk_start) - start
        local_end = min(end + 1, chunk_start + chunk_len) - start
        assert 0 <= first_row <= local_start <= local_end <= first_row + emb.shape[0], (
            f"{first_row=} {local_start=} {local_end=} {emb.shape=}"
        )
        return emb[local_start - first_row : local_end - first_row], local_end
    chunk, _, end_row = get_embedding_chunk(
        embedding=emb,
        extend_prefix_len=chunk_start,
        extend_seq_len=chunk_len,
        items_offset=item.offsets,
        first_row=first_row,
    )
    return chunk, end_row


class _PrefillRows(msgspec.Struct, frozen=True):
    result: EmbeddingResult
    first_row: int = 0  # offset in the original embedding
    next_token: int = 0  # first prompt position these rows can still serve
    is_copy: bool = False  # privately owned slice


# Requests with identical media can advance through the prompt independently.
_prefill_rows: Dict[str, Dict[tuple, _PrefillRows]] = {}


def _rows_key(
    owner: Optional[str],
    kind: str,
    items: List[MultimodalDataItem],
    offsets,
) -> Optional[tuple]:
    if owner is None:
        return None
    return owner, (
        kind,
        items[0].modality,
        tuple(item.cache_key for item in items),
        tuple(tuple(run) for run in offsets),
    )


def _find_prefill_rows(
    key: Optional[tuple], chunk_start: int
) -> Optional[_PrefillRows]:
    if key is None:
        return None
    rid, item_key = key
    by_item = _prefill_rows.get(rid)
    kept = by_item.get(item_key) if by_item else None
    if kept is None or kept.next_token > chunk_start:
        return None
    return kept


def _keep_prefill_rows(
    key: Optional[tuple],
    rows: _PrefillRows,
    end_row: int,
    chunk_end: int,
    last_token: int,
    cache_hash: Hashable,
) -> None:
    if key is None:
        return
    rid, item_key = key
    if last_token < chunk_end:
        by_item = _prefill_rows.get(rid)
        if by_item and by_item.get(item_key) is rows:
            del by_item[item_key]
            if not by_item:
                del _prefill_rows[rid]
        return
    result, first_row, is_copy = rows.result, rows.first_row, rows.is_copy
    read = end_row - first_row
    if is_copy:
        # Bound storage to twice the unread rows.
        renew = 2 * read >= _embedding_token_count(result.embedding)
    else:
        # The encoder may reuse its output buffer.
        cached = embedding_cache.peek(cache_hash)
        renew = cached is None or cached.embedding is not result.embedding
    if renew:
        flat = result.embedding.reshape(-1, result.embedding.shape[-1])
        result = replace(result, embedding=flat[read:].clone())
        first_row, is_copy = end_row, True
    _prefill_rows.setdefault(rid, {})[item_key] = _PrefillRows(
        result=result,
        first_row=first_row,
        next_token=chunk_end,
        is_copy=is_copy,
    )


def _item_rows_key(
    owner: Optional[str],
    item: MultimodalDataItem,
    chunk_start: int,
    chunk_end: int,
    prefetched: Optional[PrefetchedEmbeddingFunc],
) -> Optional[tuple]:
    if item.offsets[0][0] >= chunk_start and item.offsets[-1][1] < chunk_end:
        return None
    # Another request's prefetched page can disappear between chunks.
    if prefetched is not None and prefetched.holds_for(owner, item.cache_key):
        return None
    return _rows_key(owner=owner, kind="item", items=[item], offsets=item.offsets)


def _item_prefill_chunk(
    item: MultimodalDataItem,
    key: Optional[tuple],
    kept: Optional[_PrefillRows],
    emb: Optional[torch.Tensor],
    chunk_start: int,
    chunk_len: int,
) -> torch.Tensor:
    chunk_end = chunk_start + chunk_len
    last_token = item.offsets[-1][1]
    if kept is not None:
        rows = kept
    elif last_token < chunk_end or key is None:
        return _slice_item_chunk(
            emb=emb, item=item, chunk_start=chunk_start, chunk_len=chunk_len
        )[0]
    else:
        rows = _PrefillRows(result=EmbeddingResult(embedding=emb))
    chunk, end_row = _slice_item_chunk(
        emb=rows.result.embedding,
        item=item,
        chunk_start=chunk_start,
        chunk_len=chunk_len,
        first_row=rows.first_row,
    )
    _keep_prefill_rows(
        key=key,
        rows=rows,
        end_row=end_row,
        chunk_end=chunk_end,
        last_token=last_token,
        cache_hash=item.cache_key,
    )
    return chunk


def _get_chunked_embedding_full(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items_per_req: List[MultimodalDataItem],
    items_offset: List[Tuple[int, int]],
    extend_prefix_len: int,
    extend_seq_len: int,
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    owner: Optional[str] = None,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """
    Fallback: encode all items at once, cache combined result, extract chunk.
    Used for non-bundled items or EVS results.
    """
    item_hashes = [item.cache_key for item in embedding_items_per_req]
    embedding_items_hash = MultiModalStaticCache.combine_hashes(item_hashes)
    rows_key = _rows_key(
        owner=owner, kind="full", items=embedding_items_per_req, offsets=items_offset
    )
    rows = _find_prefill_rows(key=rows_key, chunk_start=extend_prefix_len)
    embedding_per_req = (
        rows.result
        if rows is not None
        else embedding_cache.get(item_hashes, combined_hash=embedding_items_hash)
    )

    # A compact feature hash can collide for inputs with different token
    # counts.  Never feed a stale cache entry into the scheduler: the length
    # mismatch would otherwise surface much later in _adjust_embedding_length
    # as an unrecoverable prefill crash.
    if (
        rows is None
        and embedding_per_req is not None
        and not isinstance(embedding_per_req, EVSEmbeddingResult)
    ):
        expected_token_count = sum(end - start + 1 for start, end in items_offset)
        cached_token_count = _embedding_token_count(embedding_per_req.embedding)
        if cached_token_count != expected_token_count:
            _discard_mismatched_cached_embedding(
                embedding_items_hash, expected_token_count, cached_token_count
            )
            embedding_per_req = None

    if embedding_per_req is None:
        _move_items_to_device(embedding_items_per_req, device, data_embedding_func)
        embedding = data_embedding_func(embedding_items_per_req)
        if isinstance(embedding, list):
            # This path caches the combined per-request embedding, so the
            # per-item form is flattened here.
            embedding = _flatten_embedding_result(embedding)
        embedding_per_req = (
            EmbeddingResult(embedding=embedding)
            if isinstance(embedding, torch.Tensor)
            else embedding
        )
        if embedding_cache.set(embedding_items_hash, embedding_per_req):
            cached = embedding_cache.peek(embedding_items_hash)
            # Reuse the cache clone to avoid a second copy.
            if cached.embedding.shape == embedding_per_req.embedding.shape:
                embedding_per_req = cached

    # cache hits keep raw-input leases until request cleanup for eviction/re-prefill

    if rows is None:
        rows = _PrefillRows(result=embedding_per_req)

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

    embedding_per_req_chunk, _, end_row = get_embedding_chunk(
        embedding=embedding_per_req.embedding,
        extend_prefix_len=extend_prefix_len,
        extend_seq_len=extend_seq_len,
        items_offset=items_offset,
        first_row=rows.first_row,
    )
    _keep_prefill_rows(
        key=rows_key,
        rows=rows,
        end_row=end_row,
        chunk_end=extend_prefix_len + extend_seq_len,
        last_token=max(end for _, end in items_offset),
        cache_hash=embedding_items_hash,
    )
    return embedding_per_req_chunk, input_ids


@dataclass
class PerImageRequestInfo:
    """Metadata for a single request using the per-image encoding path."""

    req_idx: int
    items: List[MultimodalDataItem]
    items_offset: List[Tuple[int, int]]
    extend_prefix_len: int
    extend_seq_len: int
    owner: Optional[str] = None
    overlapping: List[
        Tuple[MultimodalDataItem, int, Optional[tuple], Optional[_PrefillRows]]
    ] = field(default_factory=list)


# Per-rank vision patch ceiling for per-image ViT batches when
# SGLANG_MM_VIT_MAX_PATCHES_PER_CALL is unset. Five 1080p Qwen-VL images
# (~40,800 patches) keep normal 8192-token chunked-prefill batches (up to 4
# full images plus 1 boundary-overlapping image) in a single ViT call while
# splitting larger multi-turn bursts that otherwise cause multi-GiB
# caching-allocator fragmentation.
_DEFAULT_IMAGE_VIT_MAX_PATCHES_PER_CALL = 40960


def _image_vit_max_patches_per_rank() -> Optional[int]:
    """Per-rank patch ceiling for per-image ViT batches, or None when disabled."""
    configured = envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.get()
    if configured is None:
        return _DEFAULT_IMAGE_VIT_MAX_PATCHES_PER_CALL
    if configured <= 0:
        return None
    return configured


def _image_vit_dp_shards(data_embedding_func: DataEmbeddingFunc) -> int:
    """Return active DP encoder shard count for encoders that shard image items."""
    owner = getattr(data_embedding_func, "__self__", None)
    if (
        owner is None
        or getattr(data_embedding_func, "__name__", None) != "get_image_feature"
        or not bool(getattr(owner, "use_data_parallel", False))
    ):
        return 1
    return max(1, get_parallel().attn_tp_size)


def _grid_patch_count(grid: Any) -> Optional[int]:
    """Sum patch products across rows of a tensor, NumPy array, or sequence grid."""
    if isinstance(grid, torch.Tensor):
        if grid.ndim >= 1 and grid.numel() > 0:
            return max(1, int(grid.prod(dim=-1).sum().item()))
        return None
    if isinstance(grid, np.ndarray):
        if grid.ndim >= 1 and grid.size > 0:
            return max(1, int(np.prod(grid, axis=-1).sum()))
        return None
    if not isinstance(grid, (list, tuple)) or not grid:
        return None
    # Match mm_utils.get_new_expanded_mm_items row-product handling for nested
    # sequences of lists, tuples, NumPy arrays, or tensors, plus flat 1D grids.
    first = grid[0]
    if isinstance(first, (int, np.integer)):
        return max(1, int(np.prod(grid)))
    total = 0
    for row in grid:
        if isinstance(row, torch.Tensor):
            if row.numel() > 0:
                total += int(row.prod().item())
        else:
            total += int(np.prod(row))
    return total if total > 0 else None


def _item_vision_patches(
    item: MultimodalDataItem, expected_token_count: int
) -> Optional[int]:
    """Estimate vision patches from replicated host metadata only.

    Never reads ``item.feature`` so every TP/DP-encoder rank computes identical
    chunk boundaries even when features are deferred on some ranks.
    """
    if not item.is_image():
        return None
    data = item.model_specific_data
    if data:
        for key in ("image_grid_thw", "grid_thws", "image_grid_hws"):
            grid = data.get(key)
            if grid is None:
                continue
            count = _grid_patch_count(grid)
            if count is not None:
                return count
    # Non-grid vision models (e.g. InternVL, Gemma, DeepSeek-V4.1, MuseSpark):
    # assume standard 2x2 spatial merge when only placeholder count is known.
    return max(1, expected_token_count * 4)


def _dp_chunk_peak_rank_load(
    costs: List[int],
    pinned_ranks: Optional[List[Optional[int]]],
    dp_shards: int,
) -> int:
    _, _, loads_per_gpu = get_dp_encoder_lb_assignment(
        costs, dp_shards, pinned_ranks=pinned_ranks
    )
    return max(loads_per_gpu)


def _dp_unpinned_fits_without_lb(
    total: int, max_cost: int, max_patches_per_rank: int, dp_shards: int
) -> bool:
    """Upper bound on greedy least-loaded rank load when no item is pinned.

    Before placing any item ``c``, the least-loaded rank holds at most
    ``(total - c) // dp_shards``, so after placing ``c <= max_cost`` every rank
    stays within ``(total + (dp_shards - 1) * max_cost) // dp_shards``.
    """
    return (total + (dp_shards - 1) * max_cost) // dp_shards <= max_patches_per_rank


def _partition_dp_image_miss_chunks(
    patches: List[int],
    pinned: Optional[List[Optional[int]]],
    total_patches: int,
    max_patches_per_rank: int,
    dp_shards: int,
) -> List[Tuple[int, int]]:
    """Partition image patches across DP encoder shards with per-rank load checks."""
    n = len(patches)
    max_aggregate = max_patches_per_rank * dp_shards
    chunks: List[Tuple[int, int]] = []
    start = 0
    remaining_patches = total_patches

    def _slice_fits(end_idx: int, slice_sum: int, slice_max: int) -> bool:
        if slice_sum <= max_patches_per_rank:
            return True
        if slice_sum > max_aggregate:
            return False
        if pinned is None and _dp_unpinned_fits_without_lb(
            slice_sum, slice_max, max_patches_per_rank, dp_shards
        ):
            return True
        cand_pinned = pinned[start:end_idx] if pinned is not None else None
        return (
            _dp_chunk_peak_rank_load(patches[start:end_idx], cand_pinned, dp_shards)
            <= max_patches_per_rank
        )

    while start < n:
        if start == n - 1 or remaining_patches <= max_patches_per_rank:
            chunks.append((start, n))
            break
        if remaining_patches <= max_aggregate and _slice_fits(
            n, remaining_patches, max(patches[start:n]) if pinned is None else 0
        ):
            chunks.append((start, n))
            break

        # Full remaining suffix exceeds the per-rank cap: advance to the longest
        # prefix [start:end] (end < n) whose peak rank load stays within cap.
        end = start + 1
        prefix_sum = patches[start]
        prefix_max = patches[start]
        while end < n - 1:
            next_end = end + 1
            cost = patches[end]
            next_sum = prefix_sum + cost
            next_max = cost if cost > prefix_max else prefix_max
            if _slice_fits(next_end, next_sum, next_max):
                end = next_end
                prefix_sum = next_sum
                prefix_max = next_max
            else:
                break
        chunks.append((start, end))
        remaining_patches -= prefix_sum
        start = end
    return chunks


def _partition_image_miss_chunks(
    miss_items: List[MultimodalDataItem],
    token_counts: List[int],
    max_patches_per_rank: Optional[int],
    *,
    dp_shards: int = 1,
) -> List[Tuple[int, int]]:
    """Return contiguous (start, end) slices whose per-rank image patches stay within cap."""
    n = len(miss_items)
    if n <= 1 or max_patches_per_rank is None:
        return [(0, n)] if n > 0 else []

    patches = [
        _item_vision_patches(item, tok_count) or 0
        for item, tok_count in zip(miss_items, token_counts)
    ]
    total_patches = sum(patches)
    if total_patches <= max_patches_per_rank:
        return [(0, n)]

    if dp_shards > 1:
        pinned = [
            item.model_specific_data.get(DP_ENCODER_RANK_KEY) for item in miss_items
        ]
        return _partition_dp_image_miss_chunks(
            patches,
            pinned if any(rank is not None for rank in pinned) else None,
            total_patches,
            max_patches_per_rank,
            dp_shards,
        )

    chunks: List[Tuple[int, int]] = []
    start = 0
    acc = 0
    for idx, cost in enumerate(patches):
        if idx > start and acc + cost > max_patches_per_rank:
            chunks.append((start, idx))
            start = idx
            acc = cost
        else:
            acc += cost
    chunks.append((start, n))
    return chunks


def _encode_miss_chunk(
    data_embedding_func: DataEmbeddingFunc,
    chunk_items: List[MultimodalDataItem],
    chunk_token_counts: List[int],
    device: torch.device,
) -> List[torch.Tensor]:
    """Encode one bounded miss chunk and return one [tokens, hidden] tensor per item."""
    _move_items_to_device(chunk_items, device, data_embedding_func)
    chunk_embedding = data_embedding_func(chunk_items)

    if isinstance(chunk_embedding, list):
        # Per-item embeddings: no split needed, and each cache entry owns
        # its storage (a torch.split view would pin the whole concatenated
        # buffer for as long as any single item stays cached).
        assert len(chunk_embedding) == len(chunk_items), (
            f"per-item embedding count {len(chunk_embedding)} != "
            f"cache-miss item count {len(chunk_items)}"
        )
        return [emb.reshape(-1, emb.shape[-1]) for emb in chunk_embedding]

    chunk_embedding = chunk_embedding.reshape(-1, chunk_embedding.shape[-1])
    return list(torch.split(chunk_embedding, chunk_token_counts, dim=0))


def _encode_image_misses_in_chunks(
    data_embedding_func: DataEmbeddingFunc,
    miss_items: List[MultimodalDataItem],
    token_counts: List[int],
    device: torch.device,
) -> List[torch.Tensor]:
    """Encode image misses in patch-bounded ViT chunks, preserving item order."""
    # Skip the planner up front for single misses and non-image modalities.
    # Callers group misses by modality, so inspecting miss_items[0] suffices.
    if len(miss_items) <= 1 or not miss_items[0].is_image():
        return _encode_miss_chunk(data_embedding_func, miss_items, token_counts, device)

    chunks = _partition_image_miss_chunks(
        miss_items,
        token_counts,
        _image_vit_max_patches_per_rank(),
        dp_shards=_image_vit_dp_shards(data_embedding_func),
    )
    if len(chunks) == 1:
        return _encode_miss_chunk(data_embedding_func, miss_items, token_counts, device)

    split_embeddings: List[torch.Tensor] = []
    for start, end in chunks:
        split_embeddings.extend(
            _encode_miss_chunk(
                data_embedding_func,
                miss_items[start:end],
                token_counts[start:end],
                device,
            )
        )
    return split_embeddings


def _batch_encode_per_image_misses(
    data_embedding_func: DataEmbeddingFunc,
    per_image_requests: List[PerImageRequestInfo],
    device: torch.device,
) -> Dict[Tuple[bytes, int], torch.Tensor]:
    """
    Collect cache misses across ALL per-image requests, deduplicate by hash and
    expected token count, encode in patch-bounded ViT calls, and populate the cache.

    Returns:
        hash_to_embedding: mapping from (item.cache_key, token_count) to its full
            embedding tensor.  Including the token count prevents two
            colliding hashes with different placeholder spans from being
            deduplicated within the same batch.
    """
    unique_misses: Dict[Tuple[bytes, int], Tuple[MultimodalDataItem, int]] = {}
    hash_to_embedding: Dict[Tuple[bytes, int], torch.Tensor] = {}

    prefetched = _prefetched_source(data_embedding_func)
    # Phase 1a: find overlapping items per request and collect cache misses
    for req_info in per_image_requests:
        chunk_start = req_info.extend_prefix_len
        chunk_end = chunk_start + req_info.extend_seq_len  # exclusive
        overlapping = []
        if req_info.extend_seq_len > 0:
            for item in req_info.items:
                token_count = _item_overlap(item, chunk_start, chunk_end)
                if token_count is not None:
                    key = _item_rows_key(
                        owner=req_info.owner,
                        item=item,
                        chunk_start=chunk_start,
                        chunk_end=chunk_end,
                        prefetched=prefetched,
                    )
                    kept = _find_prefill_rows(key=key, chunk_start=chunk_start)
                    overlapping.append((item, token_count, key, kept))
        req_info.overlapping = overlapping

        for item, expected_token_count, _key, kept in overlapping:
            if kept is not None:
                continue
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

    # Phase 1b: encode unique cache misses in patch-bounded ViT call(s)
    if unique_misses:
        ordered_cache_keys = list(unique_misses.keys())
        miss_items = [unique_misses[key][0] for key in ordered_cache_keys]
        token_counts = [unique_misses[key][1] for key in ordered_cache_keys]

        split_embeddings = _encode_image_misses_in_chunks(
            data_embedding_func, miss_items, token_counts, device
        )
        for cache_key, emb in zip(ordered_cache_keys, split_embeddings):
            if embedding_cache.set(cache_key[0], EmbeddingResult(embedding=emb)):
                cached = embedding_cache.get_single(cache_key[0])
                if _embedding_token_count(cached.embedding) == cache_key[1]:
                    emb = cached.embedding
            # Keep a local ref (no extra GPU memory) so assembly never fails due to LRU eviction.
            hash_to_embedding[cache_key] = emb

    return hash_to_embedding


def _get_chunked_embedding_by_item(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items_per_req: List[MultimodalDataItem],
    extend_prefix_len: int,
    extend_seq_len: int,
    device: torch.device,
    *,
    owner: Optional[str] = None,
    cache_fresh_rows: bool = True,
) -> List[torch.Tensor]:
    """
    Return ordered item slices for one request's chunk.
    Items must already be split per image; an audio item may span several runs.
    """
    chunk_start = extend_prefix_len
    chunk_end = extend_prefix_len + extend_seq_len  # exclusive

    if extend_seq_len <= 0:
        return []

    prefetched = _prefetched_source(data_embedding_func)
    overlapping = []
    for idx, item in enumerate(embedding_items_per_req):
        token_count = _item_overlap(item, chunk_start, chunk_end)
        if token_count is not None:
            key = _item_rows_key(
                owner=owner,
                item=item,
                chunk_start=chunk_start,
                chunk_end=chunk_end,
                prefetched=prefetched,
            )
            kept = _find_prefill_rows(key=key, chunk_start=chunk_start)
            overlapping.append((idx, item, token_count, key, kept))

    if not overlapping:
        return []

    cached_embeddings = {}
    miss_items = []
    for idx, item, expected_token_count, _key, kept in overlapping:
        if kept is not None:
            continue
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
        token_counts = [n for _, _, n in miss_items]
        split_embeddings = _encode_image_misses_in_chunks(
            data_embedding_func, miss_item_list, token_counts, device
        )

        for (idx, item, expected_token_count), emb in zip(miss_items, split_embeddings):
            if cache_fresh_rows and embedding_cache.set(
                item.cache_key, EmbeddingResult(embedding=emb)
            ):
                cached = embedding_cache.get_single(item.cache_key)
                if _embedding_token_count(cached.embedding) == expected_token_count:
                    emb = cached.embedding
            cached_embeddings[idx] = emb

    return [
        _item_prefill_chunk(
            item=item,
            key=key,
            kept=kept,
            emb=cached_embeddings.get(idx),
            chunk_start=chunk_start,
            chunk_len=extend_seq_len,
        )
        for idx, item, _, key, kept in overlapping
    ]


def _assemble_per_image_chunk(
    req_info: PerImageRequestInfo,
    hash_to_embedding: Dict[Tuple[bytes, int], torch.Tensor],
) -> List[torch.Tensor]:
    """Assemble slices in request order from kept rows and batched embeddings."""
    return [
        _item_prefill_chunk(
            item=item,
            key=key,
            kept=kept,
            emb=hash_to_embedding.get((item.cache_key, token_count)),
            chunk_start=req_info.extend_prefix_len,
            chunk_len=req_info.extend_seq_len,
        )
        for item, token_count, key, kept in req_info.overlapping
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
    _prefill_rows.pop(rid, None)


def drop_held_video_tails() -> None:
    global _held_video_tail_epoch
    _held_video_tails.clear()
    _held_video_tail_epoch += 1
    _prefill_rows.clear()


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


def _is_deferred(item: MultimodalDataItem) -> bool:
    return item.model_specific_data.get(
        DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY, False
    )


def _groupable_video_grid(item: MultimodalDataItem) -> Optional[Tuple[int, int, int]]:
    if (
        not item.is_video()
        or item.precomputed_embeddings is not None
        # Only the encoding rank reconstructs a deferred feature; on a single
        # GPU that is this rank.
        or (_is_deferred(item) and get_parallel().tp_size != 1)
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
    class's declaration, offsets, video_grid_thw, the deferral marker, the TP
    size, the cache size and the chunk size. A feature differs by rank and is
    never read."""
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
            return [
                _slice_item_chunk(
                    emb=rows,
                    item=item,
                    chunk_start=chunk_start,
                    chunk_len=chunk_end - chunk_start,
                )[0]
            ]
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
) -> List[torch.Tensor]:
    """The request's chunk slices in item order: a split video by frame group,
    its other videos per item through the cache."""
    chunk_len = request.chunk_end - request.chunk_start
    single_gpu = get_parallel().tp_size == 1
    whole = []
    for item, split in zip(request.items, request.split):
        # Release all deferred leases on the first chunk, even for cached videos.
        if (
            single_gpu
            and isinstance(item.feature, CudaIpcTensorTransportProxy)
            and _is_deferred(item)
        ):
            item.reconstruct(
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
        if not split:
            whole.append(item)
    whole_slices = iter(
        _get_chunked_embedding_by_item(
            data_embedding_func,
            whole,
            request.chunk_start,
            chunk_len,
            device,
            cache_fresh_rows=False,
        )
    )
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
    return slices


def _get_chunked_prefill_embedding(
    data_embedding_func: DataEmbeddingFunc,
    embedding_items: List[MultimodalDataItem],
    items_size: List[int],
    prefix_length: List[int],
    extend_length: List[int],
    items_offset_list: List[List[Tuple[int, int]]],
    input_ids: torch.Tensor,
    owner_rids: Optional[List[str]] = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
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
            owner=None if owner_rids is None else owner_rids[i],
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
                chunk_slices = _get_chunked_embedding_by_item(
                    data_embedding_func,
                    embedding_items_per_req,
                    extend_prefix_len,
                    extend_seq_len,
                    device,
                    owner=req_info.owner,
                )
                all_chunks.extend((i, chunk) for chunk in chunk_slices)
            else:
                per_image_requests.append(req_info)
        else:
            frame_group_request = _plan_frame_groups(
                data_embedding_func,
                req_info,
                owner_rid=req_info.owner,
            )
            if frame_group_request is None:
                full_path_requests.append(req_info)
            else:
                frame_group_requests.append(frame_group_request)

    # Phase 1: batch encode all per-image cache misses in ONE ViT call
    hash_to_embedding: Dict[Tuple[bytes, int], torch.Tensor] = {}
    if per_image_requests:
        hash_to_embedding = _batch_encode_per_image_misses(
            data_embedding_func, per_image_requests, device
        )

    # Phase 2: assemble per-request chunks in original request order
    for req_info in per_image_requests:
        chunk_slices = _assemble_per_image_chunk(
            req_info=req_info, hash_to_embedding=hash_to_embedding
        )
        all_chunks.extend((req_info.req_idx, chunk) for chunk in chunk_slices)

    for req_info in full_path_requests:
        chunk_embedding, input_ids = _get_chunked_embedding_full(
            data_embedding_func,
            req_info.items,
            req_info.items_offset,
            req_info.extend_prefix_len,
            req_info.extend_seq_len,
            input_ids,
            device,
            owner=req_info.owner,
        )
        if chunk_embedding is not None:
            all_chunks.append((req_info.req_idx, chunk_embedding))

    for request in frame_group_requests:
        all_chunks.extend(
            (request.req_idx, chunk)
            for chunk in _encode_frame_group_request(
                data_embedding_func, request, device
            )
        )

    # Sort by original request index to maintain correct output order
    all_chunks.sort(key=lambda x: x[0])
    embedding_list = [chunk for _, chunk in all_chunks]

    if len(embedding_list) == 0:
        return None, input_ids
    if len(embedding_list) == 1:
        return embedding_list[0], input_ids
    return torch.concat(embedding_list, dim=0), input_ids


def _get_multimodal_mask(
    input_ids: torch.Tensor, placeholder_tensor: torch.Tensor
) -> torch.Tensor:
    if input_ids.numel() == 0 or placeholder_tensor.numel() == 0:
        return torch.zeros(
            (*input_ids.shape, 1), dtype=torch.bool, device=input_ids.device
        )
    # placeholder_tensor arrives sorted from embed_mm_inputs. torch.isin
    # brute-forces only while P < 10 * N**0.145 (P placeholders, N ids); past
    # that it sorts with unique(), whose count syncs the host. The sorted
    # lookup never syncs.
    placeholders = placeholder_tensor.to(device=input_ids.device, dtype=input_ids.dtype)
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
    owner_rids: Optional[List[str]] = None,
) -> Tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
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
        owner_rids: Request IDs in batch order. Required to retain rows across chunks.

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
    embedding = _get_segmented_precomputed_embedding(
        embedding_items, items_size, prefix_length, extend_length
    )
    if embedding is None:
        embedding = _get_precomputed_embedding(
            embedding_items, items_size, prefix_length, extend_length, items_offset_list
        )
    if embedding is None:
        embedding, input_ids = _get_chunked_prefill_embedding(
            data_embedding_func,
            embedding_items,
            items_size,
            prefix_length,
            extend_length,
            items_offset_list,
            input_ids,
            owner_rids=owner_rids,
        )
        if embedding is None:
            return None, None, input_ids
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
    return embedding, special_multimodal_mask, input_ids
