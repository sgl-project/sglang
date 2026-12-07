import abc
import logging
import math
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Hashable, List, Optional

import torch

from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator

logger = logging.getLogger(__name__)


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


def embedding_token_count(tensor: torch.Tensor) -> int:
    """Tokens the embedding stands for, flattened over the leading dimensions."""
    return tensor.reshape(-1, tensor.shape[-1]).shape[0]


def _bytes_per_token(tensor: torch.Tensor) -> int:
    """Bytes one visual token occupies in the cache.

    Measured from the tensor rather than read from the model config: models with
    deepstack features store the merger output concatenated with the per-layer
    features, so the width differs per model family.
    """
    return tensor.shape[-1] * tensor.element_size()


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count, keeping sub-megabyte values readable."""
    mib = 1024 * 1024
    if num_bytes >= mib:
        return f"{num_bytes / mib:.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


@dataclass(kw_only=True)
class EmbeddingResult:
    embedding: torch.Tensor


class MultiModalStaticCache(MultimodalCache):
    """
    A server-level cache for multimodal embedding.
    Embeddings are computed prior, and this cache does not really pre-alloc
    """

    def __init__(
        self,
        max_size: int,
        elastic_ceiling: Optional[int] = None,
        free_reserve_bytes: int = 512 * 1024 * 1024,
        host_max_size: Optional[int] = None,
    ):
        super().__init__()
        self.max_size = max_size
        # Elastic policy: grow up to elastic_ceiling for an oversized entry when
        # a free-VRAM guard passes, and evict back down to floor_size under
        # pressure. None keeps the budget fixed.
        self.elastic_ceiling = elastic_ceiling
        self.floor_size = max_size
        self.free_reserve_bytes = free_reserve_bytes
        # Host spill tier: entries the device budget refuses are kept in host
        # RAM, so a later use pays an H2D copy instead of a re-encode.
        self.host_max_size = host_max_size
        self.host_cache: OrderedDict[Hashable, EmbeddingResult] = OrderedDict()
        self.host_size = 0
        self.mm_cache: OrderedDict[Hashable, EmbeddingResult] = OrderedDict()
        self.current_size = 0
        # Width of a cached visual token, learned from the first embedding seen.
        self.bytes_per_token: Optional[int] = None
        # Keys already logged, one set per message, to keep the log quiet.
        self._warned_refusals: set = set()
        self._logged_budgets: set = set()
        self._logged_spills: set = set()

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
        return self._host_get(combined_hash)

    def _host_get(self, mm_hash: Hashable) -> Optional[EmbeddingResult]:
        """Look an embedding up in the host tier.

        The CPU tensor is returned as-is; callers already normalise device, so
        the H2D copy happens on the existing transfer path. A host hit is not
        promoted back to device memory, which would recreate the pressure the
        tier exists to avoid.
        """
        embedding = self.host_cache.get(mm_hash)
        if embedding is not None:
            self.host_cache.move_to_end(mm_hash)
        return embedding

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
        if mm_hash in self.host_cache:
            self.host_cache.move_to_end(mm_hash)
            return True
        tensor = embedding.embedding
        storage_size = _get_tensor_size(tensor)
        data_size = min(storage_size, tensor.element_size() * tensor.numel())
        bytes_per_token = _bytes_per_token(tensor)
        # Learn the width from every entry, including a refused one: a refusal
        # message reports the capacity in tokens.
        self.bytes_per_token = bytes_per_token
        # An uncacheable video must not evict useful entries on every chunk.
        if data_size > self.max_size:
            if not self._try_elastic_admit(tensor.device, data_size):
                if self._try_host_spill(mm_hash, tensor, data_size, bytes_per_token):
                    return True
                self._report_oversized_entry(tensor, data_size, bytes_per_token)
                return False
        while self.current_size + data_size > self.max_size:
            if not self.mm_cache:
                # The entry fits on its own, but the budget is held by entries
                # that cannot be evicted, so the fix is a larger budget.
                if self._try_host_spill(mm_hash, tensor, data_size, bytes_per_token):
                    return True
                self._report_exhausted_budget(tensor, data_size, bytes_per_token)
                return False
            lru_hash, lru_embedding = self.mm_cache.popitem(last=False)
            lru_size = _get_tensor_size(lru_embedding.embedding)
            self.current_size -= lru_size
            self._spill_evicted(lru_hash, lru_embedding, lru_size)

        if storage_size > data_size:
            # Clone admitted slices so one cached item cannot retain a whole batch.
            embedding = replace(embedding, embedding=tensor.clone())
        data_size = _get_tensor_size(embedding.embedding)
        self.mm_cache[mm_hash] = embedding
        self.current_size += data_size
        return True

    def _try_elastic_admit(self, device: torch.device, data_size: int) -> bool:
        """Grow the budget to admit an oversized entry, if the guard allows it.

        Growing reserves nothing, so the guard is free device memory beyond
        ``free_reserve_bytes``, kept for the vision encoder's activations. When
        it fails, the cache evicts down to ``floor_size`` and retries: the
        evicted entries are the memory that was failing the guard.
        """
        if self.elastic_ceiling is None or data_size > self.elastic_ceiling:
            return False
        if not self._guard_passes(device, data_size):
            if self.current_size <= self.floor_size or not self._evict_to_floor():
                return False
            if not self._guard_passes(device, data_size):
                return False
        self.max_size = max(self.max_size, self.current_size + data_size)
        if self.max_size not in self._logged_budgets:
            self._logged_budgets.add(self.max_size)
            logger.info(
                "Elastic embedding cache: budget raised to %s "
                "(floor %s, ceiling %s, free-VRAM reserve %s).",
                _format_bytes(self.max_size),
                _format_bytes(self.floor_size),
                _format_bytes(self.elastic_ceiling),
                _format_bytes(self.free_reserve_bytes),
            )
        return True

    def _guard_passes(self, device: torch.device, data_size: int) -> bool:
        """True if the entry fits beyond the reserve. Unmeasurable memory passes."""
        free_bytes = self._device_free_bytes(device)
        if free_bytes is None:
            return True
        return free_bytes - self.free_reserve_bytes >= data_size

    @staticmethod
    def _device_free_bytes(device: torch.device) -> Optional[int]:
        """Headroom the allocator can hand out without starving the encoder.

        ``mem_get_info`` undercounts: blocks the model released but the CUDA
        caching allocator still holds count as used by the driver until
        ``empty_cache()``, and an admission would reuse exactly those. Add the
        releasable part. The estimate errs high on fragmented blocks, which the
        reserve absorbs.
        """
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            free_bytes += torch.cuda.memory_reserved(device)
            free_bytes -= torch.cuda.memory_allocated(device)
            return free_bytes
        except RuntimeError:
            return None

    def _evict_to_floor(self) -> bool:
        """Evict LRU entries down to the floor budget, returning whether it ran.

        Evicted entries move to the host tier when one is configured, and the
        caching allocator's blocks are returned so the guard sees the space.
        """
        evicted = False
        while self.current_size > self.floor_size and self.mm_cache:
            lru_hash, lru_embedding = self.mm_cache.popitem(last=False)
            lru_size = _get_tensor_size(lru_embedding.embedding)
            self.current_size -= lru_size
            self._spill_evicted(lru_hash, lru_embedding, lru_size)
            evicted = True
        self.max_size = max(self.floor_size, self.current_size)
        if evicted and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return evicted

    def _spill_evicted(
        self, mm_hash: Hashable, embedding: EmbeddingResult, data_size: int
    ) -> bool:
        """Keep an entry that lost its device slot in the host tier, if enabled."""
        if self.host_max_size is None:
            return False
        return self._try_host_spill(
            mm_hash,
            embedding.embedding,
            data_size,
            _bytes_per_token(embedding.embedding),
        )

    def _try_host_spill(
        self,
        mm_hash: Hashable,
        tensor: torch.Tensor,
        data_size: int,
        bytes_per_token: int,
    ) -> bool:
        """Admit an entry the device tier cannot keep into the host-RAM tier.

        False when the tier is disabled or the entry exceeds it, in which case
        the caller reports the refusal. The stored tensor is a detached CPU
        copy, so a batch slice cannot retain the whole batch, pinned when the
        runtime allows it to keep the per-use H2D copy a fast DMA.
        """
        if self.host_max_size is None or data_size > self.host_max_size:
            return False
        host_tensor = tensor.detach().to("cpu")
        logical_size = host_tensor.numel() * host_tensor.element_size()
        try:
            host_tensor = host_tensor.pin_memory()
        except (RuntimeError, AttributeError):
            pass  # Pageable memory is slower to copy but works.
        if _get_tensor_size(host_tensor) > logical_size:
            # Compact CPU views so the host tier does not retain the full batch storage.
            host_tensor = host_tensor.clone()
        old = self.host_cache.pop(mm_hash, None)
        if old is not None:
            self.host_size -= _get_tensor_size(old.embedding)
        while self.host_size + data_size > self.host_max_size and self.host_cache:
            _, lru_embedding = self.host_cache.popitem(last=False)
            self.host_size -= _get_tensor_size(lru_embedding.embedding)
        self.host_cache[mm_hash] = EmbeddingResult(embedding=host_tensor)
        self.host_size += _get_tensor_size(host_tensor)
        if bytes_per_token not in self._logged_spills:
            self._logged_spills.add(bytes_per_token)
            logger.info(
                "Multimodal embedding of %d visual tokens (%s) did not fit in "
                "the %s device cache budget; cached in host RAM instead. Each "
                "use copies it over PCIe, which is far cheaper than "
                "re-encoding. Raise SGLANG_VLM_CACHE_SIZE_MB to keep it in "
                "device memory, or SGLANG_VLM_CACHE_HOST_MB to resize the "
                "host tier.",
                embedding_token_count(tensor),
                _format_bytes(data_size),
                _format_bytes(self.max_size),
            )
        return True

    def _report_oversized_entry(
        self, tensor: torch.Tensor, data_size: int, bytes_per_token: int
    ) -> None:
        """Warn that an entry was refused for exceeding the budget, once per width."""
        if bytes_per_token in self._warned_refusals:
            return
        self._warned_refusals.add(bytes_per_token)
        mib = 1024 * 1024
        capacity_tokens = self.max_size // max(bytes_per_token, 1)
        needed_mib = math.ceil(data_size / mib)
        message = (
            f"Multimodal embedding of {embedding_token_count(tensor)} visual "
            f"tokens needs {_format_bytes(data_size)} ({bytes_per_token} "
            f"bytes/token), but the embedding cache budget is "
            f"{_format_bytes(self.max_size)} and holds at most "
            f"{capacity_tokens} tokens at this width. This entry is not cached, "
            f"so it is re-encoded for every prefill chunk. Raise "
            f"SGLANG_VLM_CACHE_SIZE_MB to at least {needed_mib} to admit it "
            f"(shortfall {_format_bytes(max(data_size - self.max_size, 0))}); "
            f"note that the cache budget is reserved out of the KV cache."
        )
        if self.elastic_ceiling is not None:
            message += (
                " The elastic policy could not admit it either: the ceiling is "
                f"{_format_bytes(self.elastic_ceiling)} and the free-VRAM guard "
                f"({_format_bytes(self.free_reserve_bytes)} reserve) found "
                "insufficient headroom. Free GPU memory, or lower the reserve "
                "via SGLANG_VLM_CACHE_FREE_RESERVE_MB."
            )
        if self.host_max_size is None:
            message += (
                " Setting SGLANG_VLM_CACHE_HOST_MB enables a host-RAM tier "
                "that caches entries too large for the device budget."
            )
        else:
            message += (
                f" The host-RAM tier ({_format_bytes(self.host_max_size)} "
                "via SGLANG_VLM_CACHE_HOST_MB) could not hold it either."
            )
        logger.warning(message)

    def _report_exhausted_budget(
        self, tensor: torch.Tensor, data_size: int, bytes_per_token: int
    ) -> None:
        """Warn that the entry fits the budget but found it fully held, once per width."""
        key = ("exhausted", bytes_per_token)
        if key in self._warned_refusals:
            return
        self._warned_refusals.add(key)
        logger.warning(
            "Multimodal embedding of %d visual tokens (%s) was not cached "
            "because the embedding cache budget of %s is already in use. "
            "It is re-encoded for every prefill chunk; raise "
            "SGLANG_VLM_CACHE_SIZE_MB to cache it alongside the other images.",
            embedding_token_count(tensor),
            _format_bytes(data_size),
            _format_bytes(self.max_size),
        )

    def get_single(self, mm_hash: Hashable) -> Optional[EmbeddingResult]:
        """Get a single cached embedding by its hash (no combine_hashes)."""
        embedding = self.mm_cache.get(mm_hash)
        if embedding is not None:
            self.mm_cache.move_to_end(mm_hash)
            return embedding
        return self._host_get(mm_hash)

    def has(self, mm_hash: Hashable) -> bool:
        return mm_hash in self.mm_cache or mm_hash in self.host_cache

    def free(
        self, mm_hash: Hashable, mm_embedding_allocator: BaseTokenToKVPoolAllocator
    ) -> bool:
        if mm_hash in self.mm_cache:
            old_embedding = self.mm_cache.pop(mm_hash)
            self.current_size -= _get_tensor_size(old_embedding.embedding)
            return True
        if mm_hash in self.host_cache:
            old_embedding = self.host_cache.pop(mm_hash)
            self.host_size -= _get_tensor_size(old_embedding.embedding)
            return True
        return False

    def clear(self):
        self.mm_cache.clear()
        self.current_size = 0
        self.host_cache.clear()
        self.host_size = 0

    def __len__(self):
        return len(self.mm_cache) + len(self.host_cache)

    def available_size(self):
        return self.__len__()
