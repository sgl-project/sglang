"""How preprocessed multimodal features reach the scheduler."""

import asyncio
import functools
import threading
from typing import Iterable, List, Optional

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.transport.cuda_ipc import (
    MM_FEATURE_CACHE_SIZE,
    MM_ITEM_MEMORY_POOL_RECYCLE_INTERVAL,
    CudaIpcTensorTransportProxy,
    MmItemMemoryPool,
    get_mm_feature_pool_size_per_worker,
)
from sglang.srt.multimodal.transport.host_copy import copy_to_host
from sglang.srt.multimodal.transport.memory_pool import get_mm_feature_consumer_count
from sglang.srt.multimodal.transport.shared_feature import prepare_feature_sharing
from sglang.srt.runtime_context import get_serving
from sglang.srt.utils import envs, logger


def keeps_mm_features_on_device(mm_feature_transport: str) -> bool:
    """Whether a feature transport expects processor outputs to stay on GPU."""
    return mm_feature_transport in ("cuda_ipc", "cuda_vmm")


class MultimodalFeatureTransport:
    """Prepares a processor's features for the scheduler: on CPU or in GPU memory.

    `cuda_ipc` holds a CUDA IPC pool from its first use.
    """

    def __init__(
        self, mm_feature_transport: str, *, base_gpu_id: int, skip_mm_pool: bool
    ):
        self.mm_feature_transport = (
            mm_feature_transport
            if mm_feature_transport in ("cpu", "cuda_ipc", "cuda_vmm")
            else "cpu"
        )
        self.use_cuda_ipc = self.mm_feature_transport == "cuda_ipc"
        self.keep_mm_features_on_device = keeps_mm_features_on_device(
            self.mm_feature_transport
        )
        self.use_ipc_pool_handle_cache = (
            self.use_cuda_ipc and envs.SGLANG_USE_IPC_POOL_HANDLE_CACHE.get()
        )
        # Allocated by get_cuda_ipc_pool, never here: KV sizing reserves the pool as
        # memory that arrives after the scheduler has read the GPU's free memory.
        self.cudaipc_mmfeature_pool: Optional[MmItemMemoryPool] = None
        self._owns_cuda_ipc_pool = self.use_cuda_ipc and not skip_mm_pool
        self._base_gpu_id = base_gpu_id
        self._cuda_ipc_pool_lock = threading.Lock()
        if self._owns_cuda_ipc_pool:
            # The reservation covers the pool, not this process's CUDA context;
            # the context is created here, where KV sizing sees it as used memory.
            _create_cuda_context(base_gpu_id)

    def get_cuda_ipc_pool(self) -> Optional[MmItemMemoryPool]:
        """The CUDA IPC pool, allocated by the first call; None without one."""
        if self.cudaipc_mmfeature_pool is None and self._owns_cuda_ipc_pool:
            with self._cuda_ipc_pool_lock:
                if self.cudaipc_mmfeature_pool is None:
                    self.cudaipc_mmfeature_pool = _create_cuda_ipc_pool(
                        self._base_gpu_id
                    )
        return self.cudaipc_mmfeature_pool

    def device_feature_budget_bytes(self) -> int:
        """Bytes of GPU features this worker's transport pool holds at once."""
        if not self.keep_mm_features_on_device:
            return 0
        if self.use_cuda_ipc and self.cudaipc_mmfeature_pool is None:
            return 0
        return get_mm_feature_pool_size_per_worker(
            MM_FEATURE_CACHE_SIZE, get_serving().tokenizer_worker_num
        )
        # Set by prepare_cached_feature_sharing, for a processor with a cache.
        self.shares_cached_features = False

    def prepare_cached_feature_sharing(self, *, transport_mode: str) -> None:
        """Let a preprocess cache's features reach the scheduler without a copy per hit.

        Applies only when the processor's requests send CPU features as
        shared-memory segments. A processor built with the "default" transport
        mode runs in the process that uses its features, such as the Rust
        server's Python fallback or a scheduler rank, and never sends them as
        segments.
        """
        from sglang.srt.managers.mm_utils import sends_features_through_shm

        self.shares_cached_features = (
            transport_mode != "default"
            and not self.keep_mm_features_on_device
            and sends_features_through_shm()
        )
        if self.shares_cached_features:
            prepare_feature_sharing(
                processes=max(int(get_serving().tokenizer_worker_num), 1)
            )

    def precompute_hashes_before_cpu_transfer(
        self, mm_items: List[MultimodalDataItem]
    ) -> None:
        """Hash features in place, then move them to the CPU unless kept on GPU."""
        for item in mm_items:
            item.set_pad_value()
            if not self.keep_mm_features_on_device:
                item.feature = move_feature_to_cpu(item.feature)
                item.precomputed_embeddings = move_feature_to_cpu(
                    item.precomputed_embeddings
                )

    def prepare_mm_items_for_transport(
        self, mm_items: List[MultimodalDataItem]
    ) -> List[MultimodalDataItem]:
        """Wrap final GPU features, rolling back every lease if one wrap fails."""
        if not self.use_cuda_ipc:
            return mm_items

        for item in mm_items:
            # Never reconstruct/consume an IPC lease merely to hash its contents.
            # Leave namespace binding to finalization: fast paths may have
            # already built padding, which must change together with identity.
            item.set_pad_value()

        # Pool misses fall back to plain CPU tensors. The scheduler copies out
        # and releases each successful pool slice.
        updates = []
        try:
            for item in mm_items:
                fields = (
                    ("feature", item.feature),
                    ("precomputed_embeddings", item.precomputed_embeddings),
                )
                for field, tensor in fields:
                    if not isinstance(tensor, torch.Tensor):
                        continue
                    wrapped = self._wrap_tensor_for_cuda_ipc(tensor)
                    setattr(item, field, wrapped)
                    updates.append((item, field, tensor, wrapped))
        except BaseException as error:
            rollback_errors = []
            for item, field, tensor, wrapped in reversed(updates):
                try:
                    if isinstance(wrapped, CudaIpcTensorTransportProxy):
                        self.cudaipc_mmfeature_pool.cancel_proxy(wrapped)
                except BaseException as rollback_error:
                    rollback_errors.append(rollback_error)
                finally:
                    setattr(item, field, tensor)
            if rollback_errors:
                error.add_note(
                    f"{len(rollback_errors)} CUDA IPC rollback operation(s) also failed"
                )
                raise error from rollback_errors[0]
            raise
        return mm_items

    def _wrap_tensor_for_cuda_ipc(self, tensor: torch.Tensor):
        """helper function to turn a tensor into a cuda-ipc tensor"""
        if not tensor.is_cuda:
            return tensor

        proxy = self.get_cuda_ipc_pool().wrap_tensor(
            tensor,
            use_pool_handle_cache=self.use_ipc_pool_handle_cache,
        )
        return proxy if proxy is not None else tensor.cpu()


def _create_cuda_context(base_gpu_id: int) -> None:
    # zeros, not empty: the first kernel loads its image into the context,
    # about 90 MiB that an allocation alone leaves for after KV sizing (H200).
    torch.zeros(1, dtype=torch.uint8, device=f"cuda:{base_gpu_id}")


async def move_cuda_ipc_features_to_host(
    *,
    mm_inputs_batch: Iterable[Optional[MultimodalProcessorOutput]],
    pool: Optional[MmItemMemoryPool],
) -> None:
    """Replace each published feature with a host copy and return its lease."""
    updates = [
        (item, field, value)
        for mm_inputs in mm_inputs_batch
        if mm_inputs is not None
        for item in mm_inputs.mm_items
        for field, value in (
            ("feature", item.feature),
            ("precomputed_embeddings", item.precomputed_embeddings),
        )
        if isinstance(value, CudaIpcTensorTransportProxy)
    ]
    if updates:
        # Only this job returns the leases; a cancelled caller must not drop it
        # from the executor queue before a worker starts it.
        future = asyncio.get_running_loop().run_in_executor(
            None, functools.partial(_move_proxies_to_host, pool=pool, updates=updates)
        )
        await asyncio.shield(future)


def _move_proxies_to_host(*, pool: MmItemMemoryPool, updates) -> None:
    for index, (item, field, proxy) in enumerate(updates):
        try:
            setattr(item, field, pool.move_proxy_to_host(proxy))
        except BaseException:
            for _, _, pending in updates[index:]:
                try:
                    pool.cancel_proxy(pending)
                except Exception:
                    logger.warning(
                        "Failed to return a CUDA IPC pool lease", exc_info=True
                    )
            raise


def _create_cuda_ipc_pool(base_gpu_id: int) -> MmItemMemoryPool:
    # SGLANG_MM_FEATURE_CACHE_MB is the total pool budget across all
    # tokenizer workers. Each worker gets an equal share so that adding
    # workers doesn't multiply the GPU-side footprint.
    worker_num = get_serving().tokenizer_worker_num
    per_worker_pool_size = get_mm_feature_pool_size_per_worker(
        MM_FEATURE_CACHE_SIZE, worker_num
    )
    total_pool_size = per_worker_pool_size * worker_num
    logger.info(
        "CUDA IPC multimodal feature pools reserve %.0f MiB total on "
        "GPU %d (%.0f MiB per tokenizer worker × %d; configured "
        "budget %.0f MiB).",
        total_pool_size / (1024 * 1024),
        base_gpu_id,
        per_worker_pool_size / (1024 * 1024),
        worker_num,
        MM_FEATURE_CACHE_SIZE / (1024 * 1024),
    )
    cudaipc_mmfeature_pool = MmItemMemoryPool(
        per_worker_pool_size,
        MM_ITEM_MEMORY_POOL_RECYCLE_INTERVAL,
        base_gpu_id,
        get_mm_feature_consumer_count(),
    )
    return cudaipc_mmfeature_pool


def move_feature_to_cpu(value):
    if isinstance(value, torch.Tensor):
        return copy_to_host(value)
    if isinstance(value, list):
        return [move_feature_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(move_feature_to_cpu(v) for v in value)
    return value
