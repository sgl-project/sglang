# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/pynccl.py

import logging
from contextlib import contextmanager
from typing import Optional, Union

# ===================== import region =====================
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclConfig_t,
    ncclDataTypeEnum,
    ncclRedOpTypeEnum,
    ncclUniqueId,
    ncclWaitSignalDesc_t,
    ncclWindow_t,
)
from sglang.srt.distributed.utils import StatelessProcessGroup
from sglang.srt.utils.device import get_current_device_stream_fast

logger = logging.getLogger(__name__)


class PyNcclCommunicator:
    def __init__(
        self,
        group: Union[ProcessGroup, StatelessProcessGroup],
        device: Union[int, str, torch.device],
        library_path: Optional[str] = None,
        is_symmetric_memory_enabled: bool = False,
        cta_policy: Optional[int] = None,
        num_rma_ctx: Optional[int] = None,
    ):
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyNcclCommunicator to. If None,
                it will be bind to f"cuda:{local_rank}".
            library_path: the path to the NCCL library. If None, it will
                use the default library path.
            is_symmetric_memory_enabled: whether symmetric memory is enabled.
            cta_policy: ncclConfig_t.CTAPolicy for this communicator, e.g.
                NCCL_CTA_POLICY_ZERO; None keeps the NCCL default.
                The global NCCL_CTA_POLICY environment variable overrides it.
            num_rma_ctx: ncclConfig_t.numRmaCtx, the number of one-sided RMA
                contexts (put_signal / signal / wait_signal); None keeps the
                NCCL default.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.
        """
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1:
            self.available = False
            self.disabled = True
            return
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception:
            # disable because of missing NCCL library
            # e.g. in a non-GPU environment
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False

        self.nccl_version = self.nccl.ncclGetRawVersion()
        if self.rank == 0:
            logger.info("sglang is using nccl==%s", self.nccl.ncclGetVersion())

        if self.rank == 0:
            # get the unique id from NCCL
            self.unique_id = self.nccl.ncclGetUniqueId()
        else:
            # construct an empty unique id
            self.unique_id = ncclUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # nccl communicator and stream will use this device
        # `torch.cuda.device` is a context manager that changes the
        # current cuda device to the specified one
        with torch.cuda.device(device):
            if (
                is_symmetric_memory_enabled
                or cta_policy is not None
                or num_rma_ctx is not None
            ):
                config = ncclConfig_t.create()
                if is_symmetric_memory_enabled:
                    # When symmetric memory is enabled, disable internal
                    # NCCL cuda event synchronizations to improve performance.
                    config.graphUsageMode = 1
                if cta_policy is not None:
                    config.CTAPolicy = cta_policy
                if num_rma_ctx is not None:
                    config.numRmaCtx = num_rma_ctx
                self.comm: ncclComm_t = self.nccl.ncclCommInitRankConfig(
                    self.world_size, self.unique_id, self.rank, config
                )
            else:
                self.comm: ncclComm_t = self.nccl.ncclCommInitRank(
                    self.world_size, self.unique_id, self.rank
                )
            warmup_stream = torch.cuda.Stream()

            # A small all_reduce for warmup.
            with torch.cuda.stream(warmup_stream):
                data = torch.zeros(1, device=device)
                self.all_reduce(data)
            warmup_stream.synchronize()
            del data

        # by default it is disabled, e.g. in profiling models and prefill phase.
        # to use it, use under `with obj.change_state(enable=True)`, usually
        # when we are using CUDA graph.
        self.disabled = True

    def _resolve_stream(self) -> torch.cuda.Stream:
        """Return the current device stream used for NCCL calls."""
        return get_current_device_stream_fast()

    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream: Optional[torch.cuda.Stream] = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if stream is None:
            stream = self._resolve_stream()
        self.nccl.ncclAllReduce(
            buffer_type(tensor.data_ptr()),
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def outplace_all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: Optional[torch.Tensor] = None,
        op: ReduceOp = ReduceOp.SUM,
    ) -> Optional[torch.Tensor]:
        if self.disabled:
            return None
        assert in_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}"
        )

        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)

        stream = self._resolve_stream()
        self.nccl.ncclAllReduce(
            buffer_type(in_tensor.data_ptr()),  # sendbuff
            buffer_type(out_tensor.data_ptr()),  # recvbuff - DIFFERENT pointer
            in_tensor.numel(),
            ncclDataTypeEnum.from_torch(in_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )
        return out_tensor

    def all_gather(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: Optional[list[int]] = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        stream = self._resolve_stream()

        if sizes is not None:
            split_offset = 0

            self.nccl.ncclGroupStart()
            for root, split_size in enumerate(sizes):
                dst_slice = output_tensor[split_offset : split_offset + split_size]
                self.nccl.ncclBroadcast(
                    buffer_type(input_tensor.data_ptr()),
                    buffer_type(dst_slice.data_ptr()),
                    dst_slice.numel(),
                    ncclDataTypeEnum.from_torch(input_tensor.dtype),
                    root,
                    self.comm,
                    cudaStream_t(stream.cuda_stream),
                )
                split_offset += split_size
            self.nccl.ncclGroupEnd()
        else:
            self.nccl.ncclAllGather(
                buffer_type(input_tensor.data_ptr()),
                buffer_type(output_tensor.data_ptr()),
                input_tensor.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                self.comm,
                cudaStream_t(stream.cuda_stream),
            )

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        sizes: Optional[list[int]] = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        stream = self._resolve_stream()

        if sizes is not None:
            split_offset = 0
            self.nccl.ncclGroupStart()
            for root, split_size in enumerate(sizes):
                chunk = input_tensor[split_offset : split_offset + split_size, ...]

                self.nccl.ncclReduce(
                    buffer_type(chunk.data_ptr()),
                    buffer_type(output_tensor.data_ptr()),
                    chunk.numel(),
                    ncclDataTypeEnum.from_torch(input_tensor.dtype),
                    ncclRedOpTypeEnum.from_torch(op),
                    root,
                    self.comm,
                    cudaStream_t(stream.cuda_stream),
                )
                split_offset += split_size
            self.nccl.ncclGroupEnd()
        else:
            self.nccl.ncclReduceScatter(
                buffer_type(input_tensor.data_ptr()),
                buffer_type(output_tensor.data_ptr()),
                output_tensor.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                ncclRedOpTypeEnum.from_torch(op),
                self.comm,
                cudaStream_t(stream.cuda_stream),
            )

    def send(self, tensor: torch.Tensor, dst: int):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        stream = self._resolve_stream()
        self.nccl.ncclSend(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            dst,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def recv(self, tensor: torch.Tensor, src: int):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        stream = self._resolve_stream()
        self.nccl.ncclRecv(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def all_to_all_single(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
    ):
        """All-to-All over the flattened leading dim: each rank sends the i-th
        equal-sized chunk to rank i and receives rank i's chunk into output
        position i. Uses ncclGroupStart/End to fuse the sends/recvs into a
        single NCCL operation, which is CUDA-graph-capturable (used by the DCP
        a2a communication backend)."""
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        assert output_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the output tensor is on {output_tensor.device}"
        )
        stream = self._resolve_stream()
        # Equal-split all-to-all: fail loudly instead of silently truncating the tail.
        assert input_tensor.numel() == output_tensor.numel(), (
            f"all_to_all_single: input numel ({input_tensor.numel()}) != output "
            f"numel ({output_tensor.numel()})"
        )
        assert input_tensor.numel() % self.world_size == 0, (
            f"all_to_all_single: input numel ({input_tensor.numel()}) not "
            f"divisible by world_size ({self.world_size})"
        )
        chunk_size = input_tensor.numel() // self.world_size
        dtype = ncclDataTypeEnum.from_torch(input_tensor.dtype)
        self.nccl.ncclGroupStart()
        for i in range(self.world_size):
            send_buf = input_tensor.narrow(0, i * chunk_size, chunk_size)
            self.nccl.ncclSend(
                buffer_type(send_buf.data_ptr()),
                chunk_size,
                dtype,
                i,
                self.comm,
                cudaStream_t(stream.cuda_stream),
            )
            recv_buf = output_tensor.narrow(0, i * chunk_size, chunk_size)
            self.nccl.ncclRecv(
                buffer_type(recv_buf.data_ptr()),
                chunk_size,
                dtype,
                i,
                self.comm,
                cudaStream_t(stream.cuda_stream),
            )
        self.nccl.ncclGroupEnd()

    def broadcast(self, tensor: torch.Tensor, src: int):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        stream = self._resolve_stream()

        if src == self.rank:
            sendbuff = buffer_type(tensor.data_ptr())
            # NCCL requires the sender also to have a receive buffer
            recvbuff = buffer_type(tensor.data_ptr())
        else:
            sendbuff = buffer_type()
            recvbuff = buffer_type(tensor.data_ptr())
        self.nccl.ncclBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def register_comm_window_raw(self, ptr: int, size: int):
        return self.nccl.ncclCommWindowRegister(self.comm, buffer_type(ptr), size, 1)

    def deregister_comm_window(self, window):
        return self.nccl.ncclCommWindowDeregister(self.comm, window)

    @property
    def supports_rma(self) -> bool:
        return self.available and self.nccl.supports_rma

    # The one-sided RMA calls ignore `disabled`: a skipped put or signal would
    # leave the peer's wait_signal blocking its stream forever.
    def put_signal(
        self,
        src: torch.Tensor,
        *,
        peer: int,
        peer_window: ncclWindow_t,
        peer_offset: int,
        sig_idx: int = 0,
        ctx: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Write the bytes of contiguous `src` into `peer`'s registered window
        at `peer_offset`, then post one signal to `peer`; enqueued on `stream`.

        NCCL registers both ends, so `src` must also live in a window of this
        communicator (`allocate_symmetric_window`). A plain contiguous CUDA
        tensor passes the checks below and then fails inside `ncclPutSignal`."""
        assert src.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the source tensor is on {src.device}"
        )
        assert src.is_contiguous(), "put_signal needs a contiguous source"
        stream = stream if stream is not None else self._resolve_stream()
        self.nccl.ncclPutSignal(
            buffer_type(src.data_ptr()),
            src.numel() * src.element_size(),
            ncclDataTypeEnum.ncclUint8,
            peer,
            peer_window,
            peer_offset,
            sig_idx,
            ctx,
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def signal(
        self,
        *,
        peer: int,
        sig_idx: int = 0,
        ctx: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Post one signal to `peer` without data; enqueued on `stream`."""
        stream = stream if stream is not None else self._resolve_stream()
        self.nccl.ncclSignal(
            peer, sig_idx, ctx, self.comm, cudaStream_t(stream.cuda_stream)
        )

    def wait_signal(
        self,
        *,
        peer: int,
        op_cnt: int = 1,
        sig_idx: int = 0,
        ctx: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Make `stream` wait for `op_cnt` more signals from `peer`."""
        stream = stream if stream is not None else self._resolve_stream()
        self.nccl.ncclWaitSignal(
            [ncclWaitSignalDesc_t(opCnt=op_cnt, peer=peer, sigIdx=sig_idx, ctx=ctx)],
            self.comm,
            cudaStream_t(stream.cuda_stream),
        )

    def group_start(self):
        self.nccl.ncclGroupStart()

    def group_end(self):
        self.nccl.ncclGroupEnd()

    @contextmanager
    def change_state(self, enable: Optional[bool] = None):
        """
        A context manager to change the enabled state of the communicator.
        """
        if enable is None:
            # guess a default value when not specified
            enable = self.available
        elif enable and not self.available:
            raise RuntimeError("Cannot enable an unavailable PyNccl communicator.")

        old_disable = self.disabled
        self.disabled = not enable
        try:
            yield
        finally:
            self.disabled = old_disable
