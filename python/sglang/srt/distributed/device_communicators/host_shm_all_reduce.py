# SPDX-License-Identifier: Apache-2.0
"""Host-mapped POSIX shared-memory small-message all-reduce fallback (ROCm & CUDA)."""

import logging
import os
import uuid
from typing import Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication.host_shm_all_reduce import (
    host_shm_ar_all_reduce,
    host_shm_ar_destroy,
    host_shm_ar_init,
    host_shm_ar_max_size,
    host_shm_ar_unlink,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.utils import is_cuda, is_hip

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class HostShmAllreduce:
    """Small-message host-mapped shared-memory all-reduce fallback for non-P2P /
    non-XGMI single-node multi-GPU topologies (ROCm HIP & NVIDIA CUDA).

    Activates only when higher-priority P2P/NVLink/XGMI custom all-reduce
    backends are unavailable, for contiguous FP16/BF16/FP32 tensors <= 256 KB.
    Uses immediately-unlinked /dev/shm memory (crash-safe, zero leak), canonical
    rank-order FP32 reduction (100% bitwise identical across ranks), and
    GPU-side self-incrementing step counters for zero-registration CUDA/HIP
    Graph capture.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        max_size: Optional[int] = None,
    ) -> None:
        self._ptr: int = 0
        self.group = group
        self.disabled = True
        self.max_size = 0

        if not (is_cuda() or is_hip()):
            return

        self.world_size = dist.get_world_size(group=self.group)
        self.rank = dist.get_rank(group=self.group)
        if self.world_size not in (2, 4, 8):
            return

        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.info("HostShmAllreduce disabled: ranks are not on the same node.")
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device = device

        try:
            hw_max_size = host_shm_ar_max_size()
        except Exception as e:
            logger.warning("HostShmAllreduce JIT compilation failed: %s", e)
            return

        self.max_size = (
            min(int(max_size), hw_max_size) if max_size is not None else hw_max_size
        )

        shm_name_list = (
            [f"/sglang_host_shm_ar_{os.getpid()}_{uuid.uuid4().hex[:8]}"]
            if self.rank == 0
            else [None]
        )
        dist.broadcast_object_list(shm_name_list, src=0, group=self.group)
        shm_name = shm_name_list[0]
        assert isinstance(shm_name, str)

        try:
            with torch.cuda.device(self.device):
                if self.rank == 0:
                    self._ptr = host_shm_ar_init(
                        shm_name, self.rank, self.world_size, True
                    )
                dist.barrier(group=self.group)
                if self.rank != 0:
                    self._ptr = host_shm_ar_init(
                        shm_name, self.rank, self.world_size, False
                    )
                dist.barrier(group=self.group)
                if self.rank == 0:
                    host_shm_ar_unlink(shm_name)
        except Exception as e:
            logger.warning(
                "HostShmAllreduce init failed, falling back to NCCL/RCCL: %s", e
            )
            if self.rank == 0:
                try:
                    host_shm_ar_unlink(shm_name)
                except Exception:
                    pass
            self.close()
            return

        if not self._run_self_test():
            logger.warning(
                "HostShmAllreduce startup coherency self-test failed; disabling."
            )
            self.close()
            return

        self.disabled = False
        if self.rank == 0:
            logger.info(
                "[AR] HostShmAllreduce enabled as non-P2P small-message fallback "
                "(world_size=%d, max_size=%d KB).",
                self.world_size,
                self.max_size // 1024,
            )

    def _run_self_test(self) -> bool:
        ok = True
        try:
            with torch.cuda.device(self.device):
                gen = torch.Generator(device="cpu").manual_seed(1337 + self.rank)
                x = torch.randn((256,), generator=gen, dtype=torch.bfloat16).to(
                    self.device
                )
                ref_cpu = x.detach().cpu().float()
                dist.all_reduce(ref_cpu, group=self.group)
                ref = ref_cpu.to(dtype=torch.bfloat16)

                out = torch.empty_like(x)
                host_shm_ar_all_reduce(self._ptr, x, out)
                torch.cuda.synchronize(self.device)

                out_cpu = out.cpu()
                if not torch.allclose(out_cpu, ref, atol=2e-2, rtol=2e-2):
                    ok = False
                gathered = [torch.empty_like(out_cpu) for _ in range(self.world_size)]
                dist.all_gather(gathered, out_cpu, group=self.group)
                if not all(torch.equal(gathered[0], g) for g in gathered[1:]):
                    ok = False
        except Exception as e:
            logger.warning("HostShmAllreduce self-test exception: %s", e)
            ok = False

        status = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=self.group)
        return bool(status.item() == 1)

    def should_host_shm_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if inp.dtype not in _SUPPORTED_DTYPES:
            return False
        if not inp.is_contiguous():
            return False
        nbytes = inp.numel() * inp.element_size()
        return 0 < nbytes <= self.max_size

    def host_shm_all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        host_shm_ar_all_reduce(self._ptr, inp, out)
        return out

    def close(self) -> None:
        if self._ptr:
            host_shm_ar_destroy(self._ptr)
            self._ptr = 0
        self.disabled = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
