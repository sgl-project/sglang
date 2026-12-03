import dataclasses
import logging
from typing import Optional

import torch

from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    HostTensorAllocator,
    _cuda_host_unregister,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.utils import is_cuda, is_hip

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_hip = is_hip()

_GB = 1024 * 1024 * 1024
_MB = 1024 * 1024


def get_tensor_size_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class BaseDeviceCache:
    def __init__(
        self,
        max_batch_size: int,
        num_layers: int,
        topk_size: int,
        device: str,
        name: str,
    ):
        self.buffer = torch.zeros(
            (max_batch_size, num_layers, topk_size),
            dtype=torch.int32,
            device=device,
        )
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.name = name
        self._log_allocation()

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        batch = topk_indices.shape[0]
        self.buffer[:batch, layer_id, :] = topk_indices

    def get_buffer_size_bytes(self):
        return get_tensor_size_bytes(self.buffer)

    def _log_allocation(self):
        size_mb = self.get_buffer_size_bytes() / _MB
        logger.info(
            f"DeviceCache[{self.name}] allocated: shape={tuple(self.buffer.shape)}, "
            f"size={size_mb:.2f} MB"
        )


class BaseHostCache:
    def __init__(
        self,
        num_tokens: int,
        num_layers: int,
        topk_size: int,
        name: str,
        device: str,
        dtype: torch.dtype = torch.int32,
    ):
        alloc = ALLOC_MEMORY_FUNCS[device]
        self.buffer = alloc(
            (num_tokens, num_layers, topk_size),
            dtype=dtype,
            device="cpu",
            pin_memory=True,
            allocator=HostTensorAllocator(),
        )
        self.buffer.zero_()
        self.num_tokens = num_tokens
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.name = name
        self._log_allocation()

    def write(self, slots: torch.Tensor, rows: torch.Tensor) -> None:
        self.buffer[slots] = rows

    def read(self, slots: torch.Tensor) -> torch.Tensor:
        return self.buffer[slots]

    def destroy(self):
        if self.buffer is None:
            return
        if _is_cuda or _is_hip:
            _cuda_host_unregister(self.buffer)
        self.buffer = None

    def get_buffer_size_bytes(self):
        return get_tensor_size_bytes(self.buffer)

    def _log_allocation(self):
        size_gb = self.get_buffer_size_bytes() / _GB
        logger.info(
            f"HostCache[{self.name}] allocated: shape={tuple(self.buffer.shape)}, "
            f"size={size_gb:.2f} GB"
        )


class PinnableHostCache(BaseHostCache):
    """A host cache whose rows can outlive the KV slots that wrote them.

    Every slot points at one row, at first the row of its own index. `pin` keeps
    the rows some slots point at from being overwritten: the next `write` to such a
    slot lands on a spare row, and the pinned row stays in `buffer` under its row id
    until every pin on it is undone. At most `num_spare_rows` distinct rows are
    pinned at a time, so a write never runs out of spare rows. Not thread-safe.
    """

    def __init__(
        self,
        num_tokens: int,
        num_spare_rows: int,
        num_layers: int,
        topk_size: int,
        name: str,
        device: str,
        dtype: torch.dtype = torch.int32,
    ):
        num_rows = num_tokens + num_spare_rows
        super().__init__(
            num_tokens=num_rows,
            num_layers=num_layers,
            topk_size=topk_size,
            name=name,
            device=device,
            dtype=dtype,
        )
        self.num_spare_rows = num_spare_rows
        self.num_pinned_rows = 0
        self._row_of_slot = torch.arange(num_tokens, dtype=torch.int32)
        self._pins = torch.zeros(num_rows, dtype=torch.int32)
        # Pinned rows no slot points at any more; they return to _free_rows once unpinned.
        self._orphaned = torch.zeros(num_rows, dtype=torch.bool)
        self._free_rows = torch.arange(num_tokens, num_rows, dtype=torch.int32)
        self._num_free_rows = num_spare_rows

    def write(self, slots: torch.Tensor, rows: torch.Tensor) -> None:
        """Store one row per slot; `slots` must be distinct."""
        row_ids = self._row_of_slot[slots]
        if self.num_pinned_rows:
            pinned = self._pins[row_ids] > 0
            num_pinned = int(pinned.sum())
            if num_pinned:
                spare = self._free_rows[
                    self._num_free_rows - num_pinned : self._num_free_rows
                ]
                self._num_free_rows -= num_pinned
                self._orphaned[row_ids[pinned]] = True
                row_ids[pinned] = spare
                self._row_of_slot[slots[pinned]] = spare
        self.buffer[row_ids] = rows

    def read(self, slots: torch.Tensor) -> torch.Tensor:
        return self.buffer[self._row_of_slot[slots]]

    def pin(self, slots: torch.Tensor) -> Optional[torch.Tensor]:
        """Pin the rows the distinct `slots` point at and return their row ids for
        `unpin`, or None, pinning nothing, when that would pin more than
        `num_spare_rows` distinct rows."""
        row_ids = self._row_of_slot[slots]
        num_newly_pinned = int((self._pins[row_ids] == 0).sum())
        if self.num_pinned_rows + num_newly_pinned > self.num_spare_rows:
            return None
        self._pins[row_ids] += 1
        self.num_pinned_rows += num_newly_pinned
        return row_ids

    def store(self, rows: torch.Tensor) -> Optional[torch.Tensor]:
        """Keep `rows`, which no slot wrote, pinned under the returned row ids for
        `unpin`, or return None, keeping nothing, when that would pin more than
        `num_spare_rows` distinct rows."""
        num_rows = rows.shape[0]
        if self.num_pinned_rows + num_rows > self.num_spare_rows:
            return None
        row_ids = self._free_rows[
            self._num_free_rows - num_rows : self._num_free_rows
        ].clone()
        self._num_free_rows -= num_rows
        self.buffer[row_ids] = rows
        self._pins[row_ids] = 1
        self._orphaned[row_ids] = True
        self.num_pinned_rows += num_rows
        return row_ids

    def pin_rows(self, row_ids: torch.Tensor) -> None:
        """Add a pin on each of the distinct, already pinned `row_ids`; `unpin` undoes it."""
        self._pins[row_ids] += 1

    def unpin(self, row_ids: torch.Tensor) -> None:
        """Undo one `pin` that returned the distinct `row_ids`."""
        self._pins[row_ids] -= 1
        unpinned = row_ids[self._pins[row_ids] == 0]
        self.num_pinned_rows -= unpinned.numel()
        freed = unpinned[self._orphaned[unpinned]]
        self._orphaned[freed] = False
        self._free_rows[self._num_free_rows : self._num_free_rows + freed.numel()] = (
            freed
        )
        self._num_free_rows += freed.numel()


@dataclasses.dataclass
class TopkCaptureOutput:
    """Holds GPU tensors captured during forward for overlap scheduling.
    map_device_tensors() D2H-copies them before copy_done.record() (may run on
    the dedicated result-copy stream); finalize() runs after copy_done.synchronize().
    """

    out_cache_loc: torch.Tensor
    topk: torch.Tensor
    host_cache: Optional[BaseHostCache]

    def map_device_tensors(self, fn):
        # Device-tensor fields only; caller injects the copy+safety primitive
        # (see GenerationBatchResult.copy_to_cpu).
        self.out_cache_loc = fn(self.out_cache_loc)
        self.topk = fn(self.topk)

    def finalize(self):
        self.host_cache.write(self.out_cache_loc, self.topk)


class BaseTopkCapturer:
    def __init__(
        self,
        num_tokens: int,
        max_batch_size: int,
        num_layers: int,
        topk_size: int,
        device: str,
        name: str,
        device_topk_size: Optional[int] = None,
        allocate_host_cache: bool = True,
        allocate_device_cache: bool = True,
        host_dtype: torch.dtype = torch.int32,
        num_spare_host_rows: int = 0,
    ):
        """device_topk_size defaults to topk_size; pass a different value when
        the device buffer needs extra columns (e.g. fused shared experts) that
        are dropped before writing to host_cache via [:topk_size] truncation.
        Without a device cache, forwards capture and copy nothing; without a
        host cache, callers must check has_host_cache before get_topk.
        host_dtype narrows the host cache; _canonicalize_rows must then emit it.
        With num_spare_host_rows the host cache is a PinnableHostCache.
        """
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.device_topk_size = (
            device_topk_size if device_topk_size is not None else topk_size
        )

        host_cache_kwargs = dict(
            num_tokens=num_tokens,
            num_layers=num_layers,
            topk_size=topk_size,
            name=name,
            device=device,
            dtype=host_dtype,
        )
        if not allocate_host_cache:
            self.host_cache = None
        elif num_spare_host_rows:
            self.host_cache = PinnableHostCache(
                num_spare_rows=num_spare_host_rows, **host_cache_kwargs
            )
        else:
            self.host_cache = BaseHostCache(**host_cache_kwargs)
        self.device_cache = (
            BaseDeviceCache(
                max_batch_size=max_batch_size,
                num_layers=num_layers,
                topk_size=self.device_topk_size,
                device=device,
                name=name,
            )
            if allocate_device_cache
            else None
        )

    @property
    def has_host_cache(self) -> bool:
        return self.host_cache is not None

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        self.device_cache.capture(layer_id, topk_indices)

    def destroy(self):
        if self.has_host_cache:
            self.host_cache.destroy()

    def _get_local_slice(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
    ) -> torch.Tensor:
        """Return the device_cache slice for this forward batch, GPU-resident.

        Default assumes per-rank-local capture: each rank writes [:local_num_tokens)
        to its own device_cache. Subclasses with global-tensor capture semantics
        (e.g. shared cuda graph buffer indexed by dp_rank) should override and
        consume can_run_graph / cuda_graph_batch.
        """
        del can_run_graph, cuda_graph_batch  # reserved for subclass override
        num_tokens = forward_batch.out_cache_loc.shape[0]
        return self.device_cache.buffer[:num_tokens, :, : self.topk_size]

    def _canonicalize_rows(self, slice_gpu: torch.Tensor) -> torch.Tensor:
        """Hook applied to the per-forward device slice before the D2H copy; returns
        the host cache dtype, either the slice itself or a freshly allocated tensor."""
        return slice_gpu

    def get_topk(
        self,
        req_pool_idx: int,
        seqlen: int,
        req_to_token_pool: ReqToTokenPool,
        start_len: int = 0,
    ) -> torch.Tensor:
        if not self.has_host_cache:
            raise RuntimeError(
                f"{type(self).__name__} keeps no host cache on this rank; "
                "check has_host_cache before get_topk."
            )
        if start_len < 0:
            raise ValueError(f"{start_len=} must be non-negative")
        start_len = min(start_len, seqlen - 1)
        cache_pool_idx = (
            req_to_token_pool.req_to_token[req_pool_idx][start_len : seqlen - 1]
            .cpu()
            .clone()
        )
        return self.host_cache.read(cache_pool_idx)

    def on_forward_end(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
        no_copy_to_cpu: bool = False,
    ) -> Optional[TopkCaptureOutput]:
        """If no_copy_to_cpu is True, return a TopkCaptureOutput holding GPU tensors so
        the overlap thread can do non-blocking D2H + finalize itself. Otherwise sync
        D2H inline and return None (legacy non-overlap path).
        """
        if self.device_cache is None:
            return None
        slice_gpu = self._get_local_slice(
            forward_batch, can_run_graph, cuda_graph_batch
        )
        # get_topk reads req_to_token IDs; attention may have rebound the write
        # loc to physical IDs, which are neither stable nor the same space.
        out_cache_loc = forward_batch.out_cache_loc_virtual
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        else:
            # Kernel batches may be padded; only real request tokens are stored.
            slice_gpu = slice_gpu[: out_cache_loc.shape[0]]
        out_cache_loc = out_cache_loc[: slice_gpu.shape[0]]
        rows = self._canonicalize_rows(slice_gpu)
        if no_copy_to_cpu:
            # Clone before the next overlapping forward reuses these buffers; a hook
            # that already returned a fresh tensor needs no second copy.
            return TopkCaptureOutput(
                out_cache_loc=out_cache_loc.clone(),
                topk=rows.clone() if rows is slice_gpu else rows,
                host_cache=self.host_cache,
            )
        out_cache_loc_cpu = out_cache_loc.cpu()
        self.host_cache.write(out_cache_loc_cpu, rows.cpu())
        return None
