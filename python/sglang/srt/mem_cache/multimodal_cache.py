import abc
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Hashable, List, Optional

import torch

from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator


class MultimodalCache(abc.ABC):
    @abc.abstractmethod
    def __init__(
        self,
    ): ...

    @staticmethod
    def combine_hashes(mm_hashes: List[Hashable]) -> Optional[tuple]:
        """
        Keep the ordered identities themselves as the equality key.
        """
        if not mm_hashes:
            return None
        return tuple(mm_hashes)

    @abc.abstractmethod
    def get(
        self, mm_hashes: List[Hashable], combined_hash: Optional[tuple] = None
    ) -> Optional[torch.Tensor]:
        """
        Extract the embedding with the hash-ids of the queried items. Try combined hash first, if missed, fallback to individual hashes
        The returned tensor may not be contiguous
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def set(
        self,
        mm_hash: Hashable,
        embedding: torch.Tensor,
        mm_embedding_allocator: BaseTokenToKVPoolAllocator,
    ) -> bool:
        """
        Set the embedding to the pre-allocated locations with a hash id
        """
        raise NotImplementedError()

    @abc.abstractmethod
    def has(self, mm_hash: Hashable) -> bool:
        raise NotImplementedError()

    @abc.abstractmethod
    def free(
        self, mm_hash: Hashable, mm_embedding_allocator: BaseTokenToKVPoolAllocator
    ) -> bool:
        raise NotImplementedError()

    @abc.abstractmethod
    def clear(self):
        raise NotImplementedError()

    @abc.abstractmethod
    def available_size(self):
        raise NotImplementedError()


def _get_tensor_size(embedding: torch.Tensor):
    return embedding.untyped_storage().nbytes()


@dataclass(kw_only=True)
class EmbeddingResult:
    embedding: torch.Tensor


class _HostTier:
    """Pinned host copies of the embeddings the device LRU evicts.

    One pinned buffer, allocated at boot, is filled in ring order. A spill copies
    an embedding there on a side stream after the caller's stream. It is a byte
    copy, so each copy is bitwise equal to the evicted embedding
    (test_mm_embedding_host_tier.py).
    """

    def __init__(self, nbytes: int):
        pin = torch.cuda.is_available()
        self.buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        self.stream: Optional[torch.cuda.Stream] = None
        self.head = 0
        # key -> (offset, nbytes, dtype, shape, device, spill event)
        self.index: OrderedDict[Hashable, tuple] = OrderedDict()

    def _claim(self, n: int) -> int:
        """Ring offset for an n-byte copy; drops the copies it overlaps."""
        start = self.head if self.head + n <= self.buf.numel() else 0
        for k, e in list(self.index.items()):
            if e[0] < start + n and start < e[0] + e[1]:
                del self.index[k]
        self.head = -(-(start + n) // 512) * 512
        return start

    def _copyable(self, entry: EmbeddingResult, n: int) -> bool:
        """Copy only a plain EmbeddingResult whose contiguous CUDA tensor fits."""
        if type(entry) is not EmbeddingResult or not entry.embedding.is_cuda:
            return False
        return entry.embedding.is_contiguous() and 0 < n <= self.buf.numel()

    def spill(self, key: Hashable, entry: EmbeddingResult) -> bool:
        t = entry.embedding
        n = t.numel() * t.element_size()
        if not self._copyable(entry, n):
            return False
        start = self._claim(n)
        if self.stream is None:
            self.stream = torch.cuda.Stream(t.device)
        self.stream.wait_stream(torch.cuda.current_stream(t.device))
        with torch.cuda.stream(self.stream):
            dst = self.buf[start : start + n].view(t.dtype).view(t.shape)
            dst.copy_(t, non_blocking=True)
        event = self.stream.record_event()
        t.record_stream(self.stream)
        self.index[key] = (start, n, t.dtype, t.shape, t.device, event)
        return True

    def get(self, key: Hashable) -> Optional[torch.Tensor]:
        """Return a compact CPU copy after its asynchronous spill completes."""
        entry = self.index.get(key)
        if entry is None:
            return None
        start, n, dtype, shape, device, event = entry
        if event is not None:
            event.synchronize()
        # The ring address will be reused by a later spill, so the caller must
        # not retain a view into it.
        tensor = self.buf[start : start + n].view(dtype).view(shape).clone()
        try:
            # Preserve asynchronous H2D copies on the readback path. Some
            # runtimes cannot pin memory, so keep a pageable fallback.
            with torch.cuda.device(device):
                return tensor.pin_memory()
        except (RuntimeError, AttributeError):
            return tensor

    def discard(self, key: Hashable) -> bool:
        return self.index.pop(key, None) is not None

    def clear(self) -> None:
        self.index.clear()
        self.head = 0


class MultiModalStaticCache(MultimodalCache):
    """
    A server-level cache for multimodal embedding.
    Embeddings are computed prior, and this cache does not really pre-alloc
    """

    def __init__(
        self,
        max_size: int,
        host_size: int = 0,
    ):
        super().__init__()
        self.max_size = max_size
        self.mm_cache: OrderedDict[Hashable, EmbeddingResult] = OrderedDict()
        self.current_size = 0
        # SGLANG_VLM_HOST_CACHE_SIZE_MB; a 0-size LRU never evicts, so it gets none.
        self.host_tier = _HostTier(host_size) if min(host_size, max_size) > 0 else None

    def get(
        self, mm_hashes: List[Hashable], combined_hash: Optional[tuple] = None
    ) -> Optional[EmbeddingResult]:
        if combined_hash is None:
            combined_hash = self.combine_hashes(mm_hashes)
        # MultiModalStaticCache does not fallback to individual item lookup

        embedding = self.mm_cache.get(combined_hash)
        if embedding is not None:
            self.mm_cache.move_to_end(combined_hash)
            return embedding
        if self.host_tier is None or combined_hash is None:
            return None
        host_embedding = self.host_tier.get(combined_hash)
        return (
            EmbeddingResult(embedding=host_embedding)
            if host_embedding is not None
            else None
        )

    def set(
        self,
        mm_hash: Hashable,
        embedding: EmbeddingResult,
        loc: Optional[torch.Tensor] = None,
    ) -> bool:
        assert isinstance(embedding, EmbeddingResult), embedding
        if mm_hash in self.mm_cache:
            self.mm_cache.move_to_end(mm_hash)
            return True
        if self.host_tier is not None and mm_hash in self.host_tier.index:
            return True
        tensor = embedding.embedding
        storage_size = _get_tensor_size(tensor)
        data_size = min(storage_size, tensor.element_size() * tensor.numel())
        # An uncacheable video must not evict useful entries on every chunk.
        if data_size > self.max_size:
            # Unlike an LRU eviction, an entry larger than the whole device
            # budget never reaches the eviction loop. Try the host tier
            # directly so default-size deployments can still cache large media.
            return self.host_tier is not None and self.host_tier.spill(
                mm_hash, embedding
            )
        while self.current_size + data_size > self.max_size:
            if not self.mm_cache:
                return False
            lru_hash, lru_embedding = self.mm_cache.popitem(last=False)
            self.current_size -= _get_tensor_size(lru_embedding.embedding)
            if self.host_tier is not None:
                self.host_tier.spill(lru_hash, lru_embedding)

        if storage_size > data_size:
            # Clone admitted slices so one cached item cannot retain a whole batch.
            embedding = replace(embedding, embedding=tensor.clone())
        data_size = _get_tensor_size(embedding.embedding)
        self.mm_cache[mm_hash] = embedding
        self.current_size += data_size
        return True

    def get_single(
        self, mm_hash: Hashable, *, allow_host: bool = True
    ) -> Optional[EmbeddingResult]:
        """Get a single cached embedding by its hash (no combine_hashes).

        ``allow_host=False`` is for immediate post-``set`` use, where the
        caller already holds the device tensor and must not pay for a host
        readback.
        """
        embedding = self.mm_cache.get(mm_hash)
        if embedding is not None:
            self.mm_cache.move_to_end(mm_hash)
            return embedding
        if not allow_host or self.host_tier is None:
            return None
        host_embedding = self.host_tier.get(mm_hash)
        return (
            EmbeddingResult(embedding=host_embedding)
            if host_embedding is not None
            else None
        )

    def has(self, mm_hash: Hashable) -> bool:
        return mm_hash in self.mm_cache or (
            self.host_tier is not None and mm_hash in self.host_tier.index
        )

    def free(
        self, mm_hash: Hashable, mm_embedding_allocator: BaseTokenToKVPoolAllocator
    ) -> bool:
        removed = False
        if mm_hash in self.mm_cache:
            old_embedding = self.mm_cache.pop(mm_hash)
            self.current_size -= _get_tensor_size(old_embedding.embedding)
            removed = True
        if self.host_tier is not None:
            removed = self.host_tier.discard(mm_hash) or removed
        return removed

    def clear(self):
        self.mm_cache.clear()
        self.current_size = 0
        if self.host_tier is not None:
            self.host_tier.clear()

    def __len__(self):
        host_entries = len(self.host_tier.index) if self.host_tier is not None else 0
        return len(self.mm_cache) + host_entries

    def available_size(self):
        return self.__len__()
