# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/bf214ca22625e311a2c4c0dfbf7af19128f4919c/vllm/distributed/device_communicators/symm_mem.py
import logging
from typing import Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.distributed.device_communicators.all_reduce_utils import (
    TORCH_SYMM_MEM_ALL_REDUCE_CUTOFFS,
    TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES,
    TORCH_SYMM_MEM_ALL_REDUCE_TWO_SHOT_MIN_BYTES,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_cuda

try:
    import torch.distributed._symmetric_memory as torch_symm_mem

    _is_cuda = is_cuda()

    torch_symm_mem_available = False
    if _is_cuda:
        torch_symm_mem_available = True
except ImportError:
    torch_symm_mem_available = False


logger = logging.getLogger(__name__)


def _device_entry(table: dict, capability: Tuple[int, int]):
    """Entry keyed by the exact (major, minor) capability, else by the major."""
    return table.get(capability, table.get(capability[0]))


class TorchSymmMemCommunicator:
    """
    Thin wrapper around torch-symmetric-memory collectives.

    This communicator:
      - Validates device capability and world size.
      - Allocates a shared symmetric buffer.
      - Chooses between 'multimem' and 'two-shot' all-reduce kernels.
      - Exposes a fast-path all_reduce() compatible with bfloat16 inputs.

    If any prerequisite is not met, the instance remains disabled and will
    decline to perform symmetric-memory all-reduce.
    """

    # Mapping: compute capability major, or a (major, minor) pair that
    # overrides it -> world sizes whose all_reduce() uses multimem, below
    # TORCH_SYMM_MEM_ALL_REDUCE_TWO_SHOT_MIN_BYTES where that lists one.
    # World sizes not listed use two-shot. Only all_reduce() reads these;
    # callers that run multimem on ``self.buffer`` themselves are not affected.
    _WORLD_SIZES_MULTIMEM = {
        9: [4, 6, 8],
        10: [4, 6, 8],
    }

    def __init__(self, group: ProcessGroup, device: Union[int, str, torch.device]):
        """
        Args:
            group: Torch process group used for rendezvous and naming.
            device: Target CUDA device (index, 'cuda:X', or torch.device).
        """

        self.disabled = True
        self.buffer = None
        self.max_size = 0
        # Byte limit of the fast path in should_torch_symm_mem_allreduce().
        self.all_reduce_max_size = 0
        # all_reduce() inputs with at least this many elements use two-shot,
        # smaller ones multimem.
        self.two_shot_min_numel = 0

        if not torch_symm_mem_available:
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        torch.cuda.set_device(device)
        self.dtype = torch.bfloat16
        self.device = device
        self.group = group
        self.world_size = dist.get_world_size(self.group)
        capability = tuple(torch.cuda.get_device_capability(device))
        self.device_capability = capability[0]
        supported_max_sizes = TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES.get(
            self.device_capability
        )
        if supported_max_sizes is None:
            logger.warning(
                "TorchSymmMemCommunicator: Device capability %s not supported, "
                "communicator is not available.",
                self.device_capability,
            )
            return
        if self.world_size not in supported_max_sizes:
            logger.warning(
                "TorchSymmMemCommunicator: World size %d not supported, "
                "communicator is not available.",
                self.world_size,
            )
            return
        self.max_size = supported_max_sizes[self.world_size]
        # Keep the JIT all-reduce buffer above the largest prefill payload
        # ([16384, 6144] bf16 = 192 MiB), including room for tail regions.
        if envs.SGLANG_OPT_USE_INKLING_CUSTOM_AR.get():
            self.max_size = max(self.max_size, 256 * 1024 * 1024)

            if (
                get_exec().comm.enable_scattered_sconv
                or envs.SGLANG_OPT_USE_INKLING_FUSED_AR_SCONV.get()
            ):
                # Fused extend kernels are out-of-place, so OUT must hold the
                # same maximum prefill payload as IN, including tail regions.
                self.max_size = max(self.max_size, 512 * 1024 * 1024)
        cutoff = (
            _device_entry(TORCH_SYMM_MEM_ALL_REDUCE_CUTOFFS, capability) or {}
        ).get(self.world_size, self.max_size)
        self.all_reduce_max_size = min(self.max_size, cutoff)
        if self.world_size in (
            _device_entry(self._WORLD_SIZES_MULTIMEM, capability) or ()
        ):
            two_shot_min_bytes = (
                _device_entry(TORCH_SYMM_MEM_ALL_REDUCE_TWO_SHOT_MIN_BYTES, capability)
                or {}
            ).get(self.world_size, self.max_size)
            self.two_shot_min_numel = two_shot_min_bytes // self.dtype.itemsize
        self.buffer = torch_symm_mem.empty(
            self.max_size // self.dtype.itemsize,
            device=self.device,
            dtype=self.dtype,
        )
        handle = torch_symm_mem.rendezvous(self.buffer, self.group.group_name)
        if handle.multicast_ptr == 0:
            logger.warning(
                "TorchSymmMemCommunicator: torch symmetric memory "
                "multicast operations are not supported."
            )
            self.buffer = None
            self.disabled = True
            return
        self.disabled = False

    def _fits(self, inp: torch.Tensor, limit: int) -> bool:
        if self.disabled:
            return False
        if inp.device != self.device:
            return False
        if inp.dtype != self.dtype:
            return False
        inp_size = inp.numel() * inp.element_size()
        # enforce 4-byte alignment
        if inp_size % 4 != 0:
            return False
        return inp_size < limit

    def fits_buffer(self, inp: torch.Tensor) -> bool:
        """
        Whether a tensor can be staged in the symmetric-memory buffer.

        Conditions:
          - Communicator must be enabled.
          - dtype must be bfloat16 (matches kernel + buffer dtype).
          - Total byte size must be 4-byte aligned (hardware requirement).
          - Payload must be smaller than the symmetric-memory max size.

        For callers that run their own kernels on ``self.buffer``; it ignores
        the all_reduce() cutoff.
        """
        return self._fits(inp, self.max_size)

    def should_torch_symm_mem_allreduce(self, inp: torch.Tensor):
        """
        Fast-path eligibility check for all_reduce(): ``fits_buffer(inp)``
        with the payload also below the per-device cutoff
        (TORCH_SYMM_MEM_ALL_REDUCE_CUTOFFS), so larger inputs take the
        default all-reduce.

        Returns:
            True if the symmetric-memory path can handle this tensor.
        """
        return self._fits(inp, self.all_reduce_max_size)

    def all_reduce(
        self, inp: torch.Tensor, *, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """
        Perform an in-place sum all-reduce via torch symmetric memory.

        Args:
            inp: Input tensor on the target CUDA device (bfloat16).
            out: Optional output tensor; if omitted, a new tensor is allocated.

        Returns:
            The reduced tensor (same shape as inp), or None if disabled.

        Implementation details:
            - Stages 'inp' into the symmetric buffer.
            - Selects 'multimem' or 'two_shot' by topology and input size.
            - Writes the result into 'out' and returns it.
        """
        if not self.should_torch_symm_mem_allreduce(inp):
            return None
        if out is None:
            out = torch.empty_like(inp)
        n = inp.numel()
        self.buffer[:n].copy_(inp.view(-1))
        if n < self.two_shot_min_numel:
            torch.ops.symm_mem.multimem_all_reduce_(
                self.buffer[:n], "sum", self.group.group_name
            )
        else:
            torch.ops.symm_mem.two_shot_all_reduce_(
                self.buffer[:n], "sum", self.group.group_name
            )
        out.copy_(self.buffer[:n].view(out.shape))
        return out
