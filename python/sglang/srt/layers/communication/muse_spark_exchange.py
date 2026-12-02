"""Muse Spark large-prefill exchange on SM90, TP 8 / EP 8 (opt-in).

A prefill pass whose ``rows x hidden x 2`` bytes exceed the custom all-reduce's size
cap leaves that communicator: the per-rank BF16 addends are summed by the generic
all-reduce. With ``SGLANG_ENABLE_MUSE_SPARK_EXCHANGE=1`` the model reserves one
symmetric buffer that every rank maps through an NVLink multicast address. Producers
(attention output projection, dense MLP, post-expert finalizer) write their addend
into it, and one kernel per rank reduces it in place: ``out = sum over ranks`` with
FP32 accumulation and one rounding (``multimem.ld_reduce`` / ``multimem.st``). The
sum's order is the interconnect's, not the generic all-reduce's, so bits can differ;
``SGLANG_ENABLE_MUSE_SPARK_LARGE_FP32_SUMS=0`` keeps the buffer but sums with the
existing all-reduce.

The buffer is a private :class:`SymmetricBuffer` laid out
``[output | reduce semaphores | owner semaphores]``: it holds data across kernels, which
the shared workspace's pull staging does not allow, and its semaphores are not shared
with the custom all-reduce.
"""

from __future__ import annotations

import atexit
import logging
from functools import lru_cache
from typing import Dict, Optional

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

MB = 1024 * 1024
# A fixed budget, not a model-shape constant.
MAX_OUTPUT_BYTES = 368 * MB
_SEMAPHORE_BYTES = 128
_REDUCE_BLOCKS = 32
_ALIGN_BYTES = 4096
# Sub-features of the exchange, for tests: row-owned pre-expert projection / router,
# and the narrow exchange of the attention output.
ROW_POOLER = True
NARROW_ATTENTION = True

# One exchange per TP group, by GroupCoordinator.unique_name.
_EXCHANGES: Dict[str, LargeMulticast] = {}


@lru_cache(maxsize=1)
def exchange_options():
    """(exchange enabled, sums made by the multicast kernel)."""
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_EXCHANGE.get(),
        envs.SGLANG_ENABLE_MUSE_SPARK_LARGE_FP32_SUMS.get(),
    )


def exchange_layout_supported(
    *,
    enabled,
    cuda,
    world_size,
    major,
    attention_tp,
    attention_dp,
    expert_ep,
    deterministic,
    muse_model=False,
):
    """The layout the exchange was written and measured for; anything else declines."""
    return bool(
        enabled
        and cuda
        and muse_model
        and world_size == 8
        and major == 9
        and attention_tp == world_size
        and attention_dp == 1
        and expert_ep == world_size
        and not deterministic
    )


@cache_once
def _module(world_size):
    args = make_cpp_args(torch.bfloat16, world_size, is_arch_support_pdl())
    return load_jit(
        "muse_spark_large_multicast",
        *args,
        cuda_files=["muse_spark/large_multicast.cuh"],
        cuda_wrappers=[("run", f"LargeMulticastKernel<{args}>::run")],
    )


def get_large_multicast(group_name: Optional[str] = None) -> Optional[LargeMulticast]:
    """The exchange of a TP group (default: the current one), or None."""
    if not _EXCHANGES:
        return None
    if group_name is None:
        from sglang.srt.runtime_context import get_parallel

        try:
            group_name = get_parallel().tp_group.unique_name
        except (RuntimeError, AttributeError, AssertionError):
            return None
    return _EXCHANGES.get(group_name)


def enable_large_multicast(group, output_capacity: int) -> Optional[LargeMulticast]:
    """Reserve the exchange buffer on ``group`` (a GroupCoordinator); collective.

    Every rank of a supported layout reaches this at model construction with the same
    arguments. Returns None, on every rank alike, when the group has no custom
    all-reduce v2 with a pull plane, no multicast mapping, or the capacity does not
    exceed the all-reduce's own size cap.
    """
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        is_multicast_supported,
    )

    existing = _EXCHANGES.get(group.unique_name)
    if existing is not None:
        return existing
    enabled, fp32_sums = exchange_options()
    comm = group.ca_comm
    if (
        not enabled
        or not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
        or not comm._has_pull
        or comm.world_size != 8
        or torch.cuda.get_device_capability(comm.device)[0] != 9
    ):
        return None
    output_capacity = min(int(output_capacity), MAX_OUTPUT_BYTES)
    if output_capacity <= comm.max_size:
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Enable the Muse Spark exchange before CUDA graph capture")
    # upstream's collective probe: every rank really gets a multicast mapping
    if not is_multicast_supported(comm.group, comm.device):
        return None
    implementation = LargeMulticast if fp32_sums else StockSumWorkspace
    exchange = implementation(comm, output_capacity)
    if not _EXCHANGES:
        atexit.register(close_exchanges)
    _EXCHANGES[group.unique_name] = exchange
    return exchange


def close_exchanges() -> None:
    for exchange in list(_EXCHANGES.values()):
        try:
            exchange.close()
        except Exception:
            pass
    _EXCHANGES.clear()


class LargeMulticast:
    """The exchange buffer of one TP group on one rank, and its in-place reduction."""

    reduce_sums = True

    def __init__(self, comm, output_bytes: int):
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
        )

        self.comm = comm
        self.rank, self.world_size = comm.rank, comm.world_size
        counts = [None] * comm.world_size
        dist.all_gather_object(
            counts,
            torch.cuda.get_device_properties(comm.device).multi_processor_count,
            group=comm.group,
        )
        self.num_blocks = min(_REDUCE_BLOCKS, min(counts))
        self.owner_blocks = min(counts)
        output_bytes = (output_bytes + _ALIGN_BYTES - 1) // _ALIGN_BYTES * _ALIGN_BYTES
        reduce_bytes = self.num_blocks * _SEMAPHORE_BYTES
        owner_bytes = self.owner_blocks * _SEMAPHORE_BYTES
        self._buffer = SymmetricBuffer(
            comm.group, comm.device, output_bytes + reduce_bytes + owner_bytes
        )
        multicast = int(self._buffer.multicast_ptr)
        if multicast == 0:
            # the probe got a mapping but this allocation did not (as symm_workspace)
            raise RuntimeError("Muse Spark exchange: no multicast mapping")
        slab = self._buffer.slabs[comm.rank]
        self.output_tensor = slab[:output_bytes]
        self.output_mc = multicast
        self.semaphore_tensor = slab[output_bytes : output_bytes + reduce_bytes]
        self.semaphore_mc = multicast + output_bytes
        self.owner_semaphores = slab[output_bytes + reduce_bytes :]
        self.owner_semaphore_mc = multicast + output_bytes + reduce_bytes
        # [multicast, peer 0, ..., peer world_size - 1] of the output buffer
        self.addresses = torch.tensor(
            [multicast]
            + [self._buffer.slabs[r].data_ptr() for r in range(comm.world_size)],
            dtype=torch.uint64,
            device=comm.device,
        )
        self.module = _module(comm.world_size)
        torch.cuda.synchronize(comm.device)
        dist.barrier(group=comm.group)
        if comm.rank == 0:
            logger.info(
                "Muse Spark exchange: %.0f MB symmetric output buffer, %d + %d semaphores, "
                "sums by %s",
                output_bytes / MB,
                self.num_blocks,
                self.owner_blocks,
                "multicast load-reduce"
                if self.reduce_sums
                else "the existing all-reduce",
            )

    def output(self, rows, hidden, dtype):
        """A [rows, hidden] view of the buffer for a producer, or None to decline."""
        nbytes = rows * hidden * 2
        if (
            dtype != torch.bfloat16
            or self.output_tensor is None
            or nbytes <= self.comm.max_size
            or nbytes > self.output_tensor.nbytes
        ):
            return None
        from sglang.srt.runtime_context import get_forward

        if getattr(get_forward(), "sp_active", False):
            return None
        return self.output_tensor[:nbytes].view(dtype).view(rows, hidden)

    def is_output(self, tensor) -> bool:
        return (
            self.output_tensor is not None
            and tensor.data_ptr() == self.output_tensor.data_ptr()
            and tensor.nbytes <= self.output_tensor.nbytes
        )

    def reduce(self, tensor):
        """In place: ``tensor`` (a view from :meth:`output`) becomes the sum over ranks."""
        if not self.is_output(tensor) or tensor.nbytes % 16:
            raise ValueError("The multicast reduction needs the reserved output buffer")
        self.module.run(
            tensor,
            self.addresses,
            self.semaphore_tensor,
            self.semaphore_mc,
            self.num_blocks,
            self.rank,
        )
        return tensor

    def close(self):
        if self._buffer is None:
            return
        buffer, self._buffer = self._buffer, None
        # drop every view before the memory
        self.output_tensor = self.semaphore_tensor = self.owner_semaphores = None
        torch.cuda.synchronize(self.comm.device)
        buffer.close()


class StockSumWorkspace(LargeMulticast):
    """The buffer and the row-owned pass, with every sum made by the existing all-reduce."""

    reduce_sums = False

    def output(self, rows, hidden, dtype):
        return None


@register_custom_op(mutates_args=["tensor"])
def large_all_reduce_inplace(tensor: torch.Tensor, group_name: str) -> None:
    from sglang.srt.distributed.parallel_state import _groups

    group = _groups[group_name]()
    if group is None:
        raise RuntimeError("All-reduce group was destroyed")
    large = _EXCHANGES.get(group_name)
    if (
        large is not None
        and large.reduce_sums
        and tensor.dtype == torch.bfloat16
        and tensor.nbytes > group.ca_comm.max_size
        and tensor.nbytes % 16 == 0
        and tensor.is_contiguous()
        and large.is_output(tensor)
    ):
        large.reduce(tensor)
        return
    result = group.all_reduce(tensor)
    if result is not tensor:
        tensor.copy_(result)
