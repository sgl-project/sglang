"""Runtime state of the DeepSeek-V4.1-Flash fused-communication MoE kernels (``sglang.kernels.ops.communication.dsv41_fused_comm_moe``):
the symmetric-memory workspace of the EP group, which the kernel calls take as an argument."""

from __future__ import annotations

import torch

from sglang.kernels.ops.communication import dsv41_fused_comm_moe as kernels


class Workspace:
    """Symmetric buffers of the kernels: gathered rows, staging of the partial sums and flags (130 MiB per rank), and the
    compiled kernels. Collective: every rank of the EP group builds it once, in the same order. A rank that cannot allocate
    the buffers makes every rank raise (no rank waits for a peer that has given up)."""

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        rank: int,
        device: torch.device,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        try:
            xg = symm_mem.empty((kernels.XG_BYTES,), dtype=torch.uint8, device=device)
            stg = symm_mem.empty(
                (kernels.STG_ELEMS,), dtype=torch.bfloat16, device=device
            )
            flags = symm_mem.empty((kernels.F_INTS,), dtype=torch.int32, device=device)
            error = None
        except Exception as e:  # reported on every rank below
            error = e
        ok = torch.tensor([error is None], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN, group=group)
        if not bool(ok.item()):
            why = f"rank {rank}: {error!r}" if error is not None else "on another rank"
            raise RuntimeError(
                "DeepSeek-V4.1 fused-communication MoE: the symmetric-memory workspace could not be allocated "
                f"({why}). It needs CUDA symmetric memory over NVLink between the 4 GPUs of one node; to run "
                "without it, choose another --moe-a2a-backend."
            ) from error
        flags.zero_()
        torch.cuda.synchronize(device)
        handles = [symm_mem.rendezvous(t, group.group_name) for t in (xg, stg, flags)]
        if handles[0].world_size != kernels.W:
            raise ValueError(
                f"fused-comm MoE needs an EP group of {kernels.W} ranks, got {handles[0].world_size}"
            )
        ptr = lambda h, dt: [
            h.get_buffer(r, (1,), dt).data_ptr() for r in range(kernels.W)
        ]
        self.group = group
        self.rank = rank
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.xg = ptr(handles[0], torch.uint8)
        self.stg = ptr(handles[1], torch.bfloat16)
        self.fl = ptr(handles[2], torch.int32)
        self.flags = flags
        self.work_d = {}  # scratch bytes per row count
        self._keep = (xg, stg, handles)
        kernels.build()
        torch.cuda.synchronize(device)
