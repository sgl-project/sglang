# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/custom_all_reduce.py

import ctypes
import logging
from contextlib import contextmanager
from functools import partial
from typing import Any, List, Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import sglang.srt.distributed.device_communicators.custom_all_reduce_ops as ops
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    can_use_custom_all_reduce_with_nvlink,
    is_weak_contiguous,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.utils import (
    get_bool_env_var,
    is_cuda,
    is_hip,
    is_musa,
    log_info_on_rank0,
)

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()

logger = logging.getLogger(__name__)


class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8]
    # The kernels throw on other dtypes (csrc/allreduce/custom_all_reduce.cu, .hip).
    _SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
    _MAX_CAR_SIZE = 8192 * 1024
    if _is_hip:
        # crossover is at 16MB buffer size for ROCm
        _MAX_CAR_SIZE = 2 * 8192 * 1024
    if _is_musa:
        # crossover is at 128MB buffer size for MUSA
        _MAX_CAR_SIZE = 16 * 8196 * 1024

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        max_size=_MAX_CAR_SIZE,
        enable_register_for_capturing: bool = True,
    ) -> None:
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bind to f"cuda:{local_rank}".
            enable_register_for_capturing: directly register graph-owned input
                buffers instead of staging them through the shared input buffer.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        self._IS_CAPTURING = False
        self.disabled = True  # This can be modified in-place by context manager in piecewise cuda graph runner
        self.original_disabled = True  # To store the original state
        self.use_amd_deterministic_impl = _use_amd_deterministic_impl()

        if not ops.IS_CUSTOM_AR_AVAILABLE:
            # disable because of missing custom allreduce library
            # e.g. in a non-cuda environment
            return

        rank = dist.get_rank(group=group)
        world_size = dist.get_world_size(group=group)

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        full_nvlink = can_use_custom_all_reduce_with_nvlink(
            group=group,
            device=device,
            supported_world_size=self._SUPPORTED_WORLD_SIZES,
            cls_name="CustomAllreduce",
        )
        if full_nvlink is None:
            return  # fail to get nvlink status

        self.group = group
        self.max_size = max_size
        self.rank = rank
        self.world_size = world_size
        self.full_nvlink = full_nvlink
        # Only the ROCm path takes its IPC staging buffer from the caching
        # allocator; the CUDA path uses cudaMalloc and does not check it.
        expandable_segments = False

        if not _is_hip:
            # Buffers memory are owned by this Python class and passed to C++.
            # Meta data composes of two parts: meta data for synchronization and a
            # temporary buffer for storing intermediate allreduce results.
            self.meta_ptrs = self.create_shared_buffer(
                ops.meta_size() + max_size, group=group
            )
            # This is a pre-registered IPC buffer. In eager mode, input tensors
            # are first copied into this buffer before allreduce is performed
            self.buffer_ptrs = self.create_shared_buffer(max_size, group=group)
            # This is a buffer for storing the tuples of pointers pointing to
            # IPC buffers from all ranks. Each registered tuple has size of
            # 8*world_size bytes where world_size is at most 8. Allocating 8MB
            # is enough for 131072 such tuples. The largest model I've seen only
            # needs less than 10000 of registered tuples.
            self.rank_data = torch.empty(
                max_size, dtype=torch.uint8, device=self.device
            )
            self._ptr = ops.init_custom_ar(
                self.meta_ptrs, self.rank_data, rank, self.full_nvlink
            )
            ops.register_buffer(self._ptr, self.buffer_ptrs)
        else:
            # meta data buffers need to be "uncached" for signal on MI200
            self.meta = ops.allocate_meta_buffer(ops.meta_size() + max_size)
            allocator_settings = _allocator_settings()
            expandable_segments = bool(allocator_settings.get("expandable_segments"))
            # `self.buffer` is exported with hipIpcGetMemHandle, which rejects
            # the VMM-backed memory of an expandable segment.
            with _expandable_segments_disabled(allocator_settings):
                self.buffer = torch.empty(
                    max_size, dtype=torch.uint8, device=self.device
                )
            handle = ops.get_meta_buffer_ipc_handle(self.meta)
            shard_data = (
                bytes(handle),  # ipc handle to base ptr
                0,  # offset of base ptr
            )
            handles, offsets = self._gather_ipc_meta(shard_data)
            self.rank_data = torch.empty(
                max_size, dtype=torch.uint8, device=self.device
            )
            self._ptr = ops.init_custom_ar(
                self.meta, self.rank_data, handles, offsets, rank, self.full_nvlink
            )
            self.register_buffer(self.buffer)

        self.disabled = False
        self.original_disabled = False  # Ensure original_disabled == disabled
        self.tms_cudagraph = envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        # Tensors captured into a graph come from the caching allocator, so with
        # expandable segments they cannot be exported to peers either; copy them
        # into the pre-registered `self.buffer` instead.
        self.enable_register_for_capturing = enable_register_for_capturing and not (
            self.tms_cudagraph or expandable_segments
        )

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int, group: Optional[ProcessGroup] = None
    ) -> List[int]:
        """
        Creates a shared buffer and returns a list of pointers
        representing the buffer on all processes in the group.
        """
        lib = CudaRTLibrary()
        pointer = lib.cudaMalloc(size_in_bytes)
        if _is_musa:
            lib.cudaMemset(pointer, 0, size_in_bytes)
        handle = lib.cudaIpcGetMemHandle(pointer)
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: List[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer.value)  # type: ignore
            else:
                pointers.append(lib.cudaIpcOpenMemHandle(h).value)  # type: ignore

        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: List[int], group: Optional[ProcessGroup] = None
    ) -> None:
        rank = dist.get_rank(group=group)
        lib = CudaRTLibrary()
        lib.cudaFree(ctypes.c_void_p(pointers[rank]))

    @contextmanager
    def capture(self):
        """
        The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()

    def _get_ipc_meta(self, inp: torch.Tensor):
        # _share_cuda_() doesn't accept meta buffer not allocated from
        # PyTorch cache allocator, use direct HIP call to get IPC handle
        handle = ops.get_meta_buffer_ipc_handle(inp)
        shard_data = (
            bytes(handle),  # ipc handle to base ptr
            0,  # offset of base ptr
        )
        return self._gather_ipc_meta(shard_data)

    def _gather_ipc_meta(self, shard_data):
        # Note: don't use `[[None]] * self.world_size` here
        # because it will create a list of the same reference
        all_data: List[Optional[Any]] = [[None] for i in range(self.world_size)]
        all_data[self.rank][0] = shard_data

        ranks = dist.get_process_group_ranks(group=self.group)
        ranks.sort()
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )

        # we cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.

        handles = []
        offsets = []
        for i in range(len(all_data)):
            handles.append(all_data[i][0][0])  # type: ignore
            offsets.append(all_data[i][0][1])  # type: ignore
        return handles, offsets

    def register_buffer(self, inp: torch.Tensor):
        handles, offsets = self._get_ipc_meta(inp)
        ops.register_buffer(self._ptr, inp, handles, offsets)

    def register_graph_buffers(self):
        if _is_hip:
            handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
            handles, offsets = self._gather_ipc_meta((bytes(handle), offset))
            log_info_on_rank0(logger, f"Registering {len(offset)} cuda graph addresses")
            ops.register_graph_buffers(self._ptr, handles, offsets)
        else:
            handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
            log_info_on_rank0(logger, f"Registering {len(offset)} cuda graph addresses")
            # We cannot directly use `dist.all_gather_object` here
            # because it is incompatible with `gloo` backend under inference mode.
            # see https://github.com/pytorch/pytorch/issues/126032 for details.
            all_data = [
                [None, None] for _ in range(dist.get_world_size(group=self.group))
            ]
            all_data[self.rank] = [handle, offset]
            ranks = sorted(dist.get_process_group_ranks(group=self.group))
            for i, rank in enumerate(ranks):
                dist.broadcast_object_list(
                    all_data[i], src=rank, group=self.group, device="cpu"
                )
            # Unpack list of tuples to tuple of lists.
            handles = [d[0] for d in all_data]  # type: ignore
            offsets = [d[1] for d in all_data]  # type: ignore
            ops.register_graph_buffers(self._ptr, handles, offsets)

    def should_custom_ar(self, inp: torch.Tensor):
        if self.disabled:
            return False
        if inp.dtype not in self._SUPPORTED_DTYPES:
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if not _is_hip:
            if self.world_size == 2 or self.full_nvlink:
                return inp_size <= self.max_size
            return False

        if _is_hip:
            if self.use_amd_deterministic_impl:
                return True
            if self.full_nvlink:
                return inp_size <= self.max_size
            return False

        return False

    def _all_reduce_impl(self, inp: torch.Tensor, registered: bool):
        out = torch.empty_like(inp)
        if not _is_hip:  # CUDA-like
            if registered:
                ops.all_reduce(self._ptr, inp, out, 0, 0)
            else:
                ops.all_reduce(
                    self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
                )
        elif self.use_amd_deterministic_impl:
            inp_size = inp.numel() * inp.element_size()
            if inp_size <= self.max_size:
                reg_buffer = self.buffer.view(inp.dtype)[: inp.numel()]
                ops.deterministic_all_reduce_unreg(self._ptr, inp, reg_buffer, out)
            else:
                self._deterministic_all_reduce_oversized(inp, out)
        else:  # normal AMD ROCm path
            if registered:
                ops.all_reduce_reg(self._ptr, inp, out)
            else:
                ops.all_reduce_unreg(self._ptr, inp, self.buffer, out)
        return out

    def _deterministic_all_reduce_oversized(
        self, inp: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Reduce an input larger than `self.buffer` one piece at a time.

        Registering the input instead would be cheaper per call, but each
        registration permanently consumes a `rank_data` slot, so a server that
        keeps seeing oversized inputs (a large `chunked_prefill_size` is enough
        to produce one per forward pass) eventually dies with "Rank data buffer
        is overflowed". Splitting cannot change the result of any element: an
        all-reduce is elementwise, and the 1-stage kernel accumulates ranks in
        a fixed order regardless of how many elements it is given.
        """
        # `should_custom_ar` only guarantees weak contiguity, so alias the flat
        # memory span the kernel reads rather than going through `view`.
        flat_inp = inp.as_strided((inp.numel(),), (1,))
        flat_out = out.as_strided((out.numel(),), (1,))
        reg_buffer = self.buffer.view(inp.dtype)
        # `max_size` is a multiple of 16 bytes, so every piece keeps the 16-byte
        # size and alignment the kernel requires.
        chunk = self.max_size // inp.element_size()
        for beg in range(0, flat_inp.numel(), chunk):
            piece = flat_inp[beg : beg + chunk]
            ops.deterministic_all_reduce_unreg(
                self._ptr,
                piece,
                reg_buffer[: piece.numel()],
                flat_out[beg : beg + chunk],
            )

    def custom_all_reduce(self, input: torch.Tensor) -> Optional[torch.Tensor]:
        """The main allreduce API that provides support for cuda graph."""
        # When custom allreduce is disabled, this will be None.
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self._all_reduce_impl(
                    input, registered=self.enable_register_for_capturing
                )
            else:
                # Could be warmup OR piecewise cuda graph split op execution.
                # In piecewise cuda graph, split ops run eagerly outside the graph
                # but _IS_CAPTURING is still True. We need to do real all-reduce.
                if is_in_tc_piecewise_cuda_graph():
                    # Split op execution - do real all-reduce
                    return self._all_reduce_impl(input, registered=False)
                else:
                    # True warmup - mimic the allocation pattern since custom
                    # allreduce is out-of-place.
                    return torch.zeros_like(input)
        else:
            return self._all_reduce_impl(input, registered=False)

    def close(self):
        if not self.disabled and self._ptr:
            if ops is not None:
                ops.dispose(self._ptr)
            if _is_cuda:
                self.free_shared_buffer(self.meta_ptrs)
                self.free_shared_buffer(self.buffer_ptrs)
            self._ptr = 0

    def __del__(self):
        self.close()


def dispatch_custom_allreduce(
    group: ProcessGroup,
    device: torch.device,
):
    """Return the custom all-reduce class to use.

    The JIT-compiled CustomAllReduceV2 is the default on CUDA and, on ROCm
    gfx1250, for single-node all-SPX groups of 2 or 4 ranks (see
    default_on_gfx1250), where deterministic inference and DP attention keep
    the AITER / 1-stage path unless
    SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2 is set. Other ROCm archs use v2 only
    with SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2=1. Multi-node v2 is admitted only
    for a single NVLink clique, or on ROCm a single gfx1250 fabric clique (see
    can_use_custom_all_reduce_v2); other cross-node groups fall back to NCCL.

    Otherwise CUDA uses the legacy CustomAllreduce. ROCm uses sglang's
    CustomAllreduce with 1-stage AR enabled, else AiterCustomAllreduce if
    available. Either is built for copy-in graph capture when DP lanes may
    replay different graphs (see _enable_register_for_capturing).
    """
    if _use_custom_all_reduce_v2(group, device):
        from .custom_all_reduce_v2 import (
            CustomAllReduceV2,
            can_use_custom_all_reduce_v2,
        )

        if can_use_custom_all_reduce_v2(group=group, device=device):
            if _is_hip:
                log_info_on_rank0(logger, "[AR] Using CustomAllReduceV2 (JIT)")
            else:
                logger.debug("[AR] Using CustomAllReduceV2 (JIT-compiled)")
            return CustomAllReduceV2

    if _is_cuda or _is_musa:
        return CustomAllreduce

    assert _is_hip

    enable_register_for_capturing = _enable_register_for_capturing()

    if envs.SGLANG_USE_1STAGE_ALLREDUCE.is_set():
        if envs.SGLANG_USE_1STAGE_ALLREDUCE.get():
            logger.debug(
                "[AR] All-reduce: 1-stage kernel (SGLANG_USE_1STAGE_ALLREDUCE=1)"
            )
        else:
            logger.debug("[AR] All-reduce: default (SGLANG_USE_1STAGE_ALLREDUCE=0)")
    elif envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        logger.debug(
            "[AR] All-reduce: 1-stage kernel (deterministic inference enabled)"
        )
    else:
        logger.debug("[AR] All-reduce: default")

    # On AMD with 1-stage AR, use sglang's CustomAllreduce
    # (AiterCustomAllreduce doesn't have deterministic_all_reduce method)
    if _use_amd_deterministic_impl():
        return partial(
            CustomAllreduce,
            enable_register_for_capturing=enable_register_for_capturing,
        )

    if get_bool_env_var("SGLANG_USE_AITER_AR", default="true"):
        try:
            from aiter.dist.device_communicators.custom_all_reduce import (
                CustomAllreduce as AiterCustomAllreduce,
            )

            logger.info("[AR] Using AiterCustomAllreduce (AMD default)")
            return partial(
                AiterCustomAllreduce,
                enable_register_for_capturing=enable_register_for_capturing,
            )
        except ImportError as e:
            logger.warning(
                "[AR] Aiter custom all-reduce not available; "
                "falling back to sglang CustomAllreduce. Details: %s",
                e,
            )
            return partial(
                CustomAllreduce,
                enable_register_for_capturing=enable_register_for_capturing,
            )

    return partial(
        CustomAllreduce,
        enable_register_for_capturing=enable_register_for_capturing,
    )


def _use_custom_all_reduce_v2(group: ProcessGroup, device: torch.device) -> bool:
    """Whether dispatch tries CustomAllReduceV2 before the platform default."""
    use_v2 = envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2
    if _is_cuda:
        return use_v2.get()
    if not _is_hip:
        return False
    if use_v2.is_set():
        return use_v2.get()
    from .custom_all_reduce_v2 import _is_gfx1250, default_on_gfx1250

    if not _is_gfx1250(device):
        return False
    if _use_amd_deterministic_impl() or _uses_aiter_only_collectives():
        return False
    return default_on_gfx1250(group, device)


def _uses_aiter_only_collectives() -> bool:
    """Whether the run relies on AITER collectives CustomAllReduceV2 lacks.

    DP attention uses the reduce-scatter DP-MoE combine
    (SGLANG_DP_USE_REDUCE_SCATTER), which falls back to RCCL with v2. AITER
    all-reduce fusion does not count: v2 fuses the all-reduce with the residual
    add and RMSNorm on gfx1250, and a per-group quant then runs separately.
    """
    from sglang.srt.runtime_context import get_context, get_parallel

    # unknown config: keep the platform default
    if not get_context().is_config_namespace_published("exec"):
        return True
    return get_parallel().attn_dp_enabled


def dsa_dp_ranks_replay_one_graph() -> bool:
    """Whether HIP DSA DP-attention ranks register CUDA-graph inputs by pointer, so
    every rank must replay the same graph variant. Read off the TP group's built
    communicator; under copy-in (see _enable_register_for_capturing), off HIP, and
    for other backends each rank picks its own variant."""
    if not _is_hip:
        return False

    from sglang.srt.runtime_context import (
        attention_backends,
        get_context,
        get_parallel,
    )

    from .custom_all_reduce_v2 import CustomAllReduceV2

    if not get_context().is_config_namespace_published("exec"):
        return False
    parallel = get_parallel()
    _prefill_backend, decode_backend = attention_backends()
    if not (parallel.attn_dp_enabled and decode_backend in ("dsa", "nsa")):
        return False
    comm = parallel.tp_group.ca_comm
    # CustomAllReduceV2 does not register graph inputs on ROCm.
    return (
        comm is not None
        and not isinstance(comm, CustomAllReduceV2)
        and not comm.disabled
        and comm.enable_register_for_capturing
    )


def _enable_register_for_capturing() -> bool:
    """Whether custom AR may bind graph-owned input pointers directly.

    Direct registration bakes a peer-pointer tuple for one captured graph into
    each custom-AR call, so every rank must replay the same graph. DSA
    DP-attention lanes on HIP do: they select the decode variant from the bound
    the scheduler's MLP sync gathers (graph_variants.dp_decode_max_seq_len) and
    capture one target-verify graph. Copy-in, one pre-registered address per
    rank across every graph, keeps independently selected variants compatible:
    without that gather (SGLANG_SCHEDULER_SKIP_ALL_GATHER), when
    SGLANG_OPT_DSA_DP_DIRECT_REGISTER is off, and with LoRA, whose dual graphs
    are selected per rank. Only HIP reads this.
    """
    if envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get():
        return False

    from sglang.srt.runtime_context import (
        attention_backends,
        get_context,
        get_lora,
        get_parallel,
    )

    # Before publish there is no backend to check; raising here would make the
    # caller drop custom AR for the group.
    if not get_context().is_config_namespace_published("exec"):
        return True

    _prefill_backend, decode_backend = attention_backends()
    # "nsa" is the deprecated alias for "dsa".
    if (
        get_parallel().attn_dp_enabled
        and decode_backend in ("dsa", "nsa")
        and (
            not _is_hip
            or envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
            or not envs.SGLANG_OPT_DSA_DP_DIRECT_REGISTER.get()
            or get_lora().enable_lora
        )
    ):
        logger.info(
            "[AR] DSA with DP attention: custom all-reduce, all-gather and "
            "reduce-scatter use copy-in buffers during CUDA graph capture"
        )
        return False
    return True


def _allocator_settings() -> dict:
    """Return the caching allocator's current settings, or `{}` for another backend.

    Only the native backend has expandable segments, and the cudaMallocAsync
    backend raises on `_snapshot()`.
    """
    if torch.cuda.get_allocator_backend() != "native":
        return {}
    # torch only gained a direct getter for these in 2.12; the snapshot carries
    # them on every version the ROCm images ship.
    return torch.cuda.memory._snapshot().get("allocator_settings", {})


@contextmanager
def _expandable_segments_disabled(settings: dict):
    """Allocate from regular segments inside the block, then restore the settings.

    `settings` is the current configuration, as returned by `_allocator_settings()`.
    """
    if not settings.get("expandable_segments"):
        yield
        return
    # Every call resets max_split_size_mb, roundup_power2_divisions and
    # garbage_collection_threshold unless it names them, so restore the last
    # configuration string, re-enabling expandable segments in case it did not.
    last_config = settings.get("PYTORCH_CUDA_ALLOC_CONF")
    restore = ",".join(filter(None, [last_config, "expandable_segments:True"]))
    torch.cuda.memory._set_allocator_settings("expandable_segments:False")
    try:
        yield
    finally:
        torch.cuda.memory._set_allocator_settings(restore)


def _use_amd_deterministic_impl() -> bool:
    if not _is_hip:  # CUDA is always deterministic
        return False
    if envs.SGLANG_USE_1STAGE_ALLREDUCE.is_set():
        return envs.SGLANG_USE_1STAGE_ALLREDUCE.get()
    else:
        return envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
