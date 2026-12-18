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
from sglang.srt.state_capturer import hicache_carry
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


@dataclasses.dataclass
class TopkCaptureOutput:
    """Holds GPU tensors captured during forward for overlap scheduling.
    map_device_tensors() D2H-copies them before copy_done.record() (may run on
    the dedicated result-copy stream); finalize() runs after copy_done.synchronize().
    """

    out_cache_loc: torch.Tensor
    topk: torch.Tensor
    host_cache: Optional[BaseHostCache]
    # Lets HiCache carry defer backups of rows this output has not written yet;
    # 0 when nothing waits on it (no host cache here, or released).
    carry_output_id: int = 0

    def __post_init__(self):
        if self.host_cache is None:
            return
        if not self.carry_output_id:
            self.carry_output_id = hicache_carry.register_output()
        hicache_carry.track_output(self, self.carry_output_id)

    def take_carry_output_id(self) -> int:
        """Hand this output's carry id to the output that will write its rows."""
        output_id, self.carry_output_id = self.carry_output_id, 0
        hicache_carry.untrack_output(output_id)
        return output_id

    def release(self) -> None:
        """For an output dropped without finalize(): it writes no rows."""
        hicache_carry.release_output(self.take_carry_output_id())

    def map_device_tensors(self, fn):
        # Device-tensor fields only; caller injects the copy+safety primitive
        # (see GenerationBatchResult.copy_to_cpu).
        self.out_cache_loc = fn(self.out_cache_loc)
        self.topk = fn(self.topk)

    def finalize(self):
        self.host_cache.buffer[self.out_cache_loc] = self.topk
        hicache_carry.release_output(self.take_carry_output_id())


class BaseTopkCapturer:
    def __init__(
        self,
        num_tokens: int,
        max_batch_size: int,
        num_layers: int,
        topk_size: int,
        device: str,
        name: str,
        no_copy_to_cpu: bool,
        device_topk_size: Optional[int] = None,
        allocate_host_cache: bool = True,
        allocate_device_cache: bool = True,
        host_dtype: torch.dtype = torch.int32,
    ):
        """device_topk_size defaults to topk_size; pass a different value when
        the device buffer needs extra columns (e.g. fused shared experts) that
        are dropped before writing to host_cache via [:topk_size] truncation.
        Without a device cache, forwards capture and copy nothing; without a
        host cache, callers must check has_host_cache before get_topk.
        no_copy_to_cpu leaves each capture on the device for the caller to move.
        host_dtype narrows the host cache; _canonicalize_rows must then emit it.
        """
        self.no_copy_to_cpu = no_copy_to_cpu
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.device_topk_size = (
            device_topk_size if device_topk_size is not None else topk_size
        )

        self.host_cache = (
            BaseHostCache(
                num_tokens=num_tokens,
                num_layers=num_layers,
                topk_size=topk_size,
                name=name,
                device=device,
                dtype=host_dtype,
            )
            if allocate_host_cache
            else None
        )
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
        return self.host_cache.buffer[cache_pool_idx]

    def on_forward_end(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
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
        if self.no_copy_to_cpu:
            # Clone before the next overlapping forward reuses these buffers; a hook
            # that already returned a fresh tensor needs no second copy.
            return TopkCaptureOutput(
                out_cache_loc=out_cache_loc.clone(),
                topk=rows.clone() if rows is slice_gpu else rows,
                host_cache=self.host_cache,
            )
        out_cache_loc_cpu = out_cache_loc.cpu()
        self.host_cache.buffer[out_cache_loc_cpu] = rows.cpu()
        return None
