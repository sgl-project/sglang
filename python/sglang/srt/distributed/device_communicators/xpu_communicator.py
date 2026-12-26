# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/device_communicators/xpu_communicator.py

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard import (
    record_arc_allreduce,
)
from sglang.srt.utils import is_xpu


def xpu_all_reduce_in_place(tensor: torch.Tensor, group: ProcessGroup) -> None:
    """In-place all-reduce on XPU.

    oneCCL reduces bf16 tensors in bf16 along the ring/tree, which accumulates
    bf16 rounding error and can suffer catastrophic cancellation across TP
    ranks. Upcasting bf16 to fp32 before the collective matches CUDA's
    custom_all_reduce fp32 accumulation; ``record_arc_allreduce`` tracks the
    buffer actually handed to oneCCL so the ARC LL256 graph guard pads the
    right byte size.
    """
    if tensor.dtype == torch.bfloat16:
        tmp = tensor.float()
        dist.all_reduce(tmp, group=group)
        record_arc_allreduce(group, tmp)
        tensor.copy_(tmp)
        return
    dist.all_reduce(tensor, group=group)
    record_arc_allreduce(group, tensor)


class XpuCommunicator:
    def __init__(self, group: ProcessGroup):
        if not is_xpu():
            self.disabled = True
            return
        self.disabled = False
        self.group = group
        self.world_size = dist.get_world_size(self.group)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        xpu_all_reduce_in_place(x, self.group)
        return x
