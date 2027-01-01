# SPDX-License-Identifier: Apache-2.0
"""Sharded prefill residuals on SM90 TP8."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.communication import fused_all_reduce
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceLease,
    WorkspaceRequest,
    is_multicast_supported,
    request_group_workspace,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

_PULL_BLOCKS = 48
_HIDDEN_SIZE = 4096


class LingPrefillNorm:
    """Use the TP group's pull plane on the same stream as its other collectives.

    NVLS sums in FP32 and rounds once to BF16. NCCL BF16 ring can round at
    intermediate hops. Enabling this path changes reduction numerics.
    """

    @classmethod
    def create(
        cls, group: GroupCoordinator, *, max_rows: int
    ) -> LingPrefillNorm | None:
        """Reserve staging during model construction, before workspace finalization."""
        execution = get_exec()
        if (
            group.world_size != 8
            or group.device.type != "cuda"
            or not current_arch().is_sm(9, 0)
            or execution.comm.disable_custom_all_reduce
            or execution.deterministic.enable_deterministic_inference
            or is_batch_invariant_mode_enabled()
            or not is_multicast_supported(group.cpu_group, group.device)
        ):
            return None
        if not 4096 <= max_rows <= 20480:
            raise ValueError("Ling prefill norm supports 4096 to 20480 rows")
        lease = request_group_workspace(
            group,
            WorkspaceRequest(
                owner="ling_prefill_norm",
                pull_bytes=max_rows * _HIDDEN_SIZE * 2,
                semaphores=_PULL_BLOCKS,
            ),
        )
        if lease is None or not lease.has_multicast:
            return None
        return cls(group.device_group, lease, max_rows)

    def __init__(self, group: dist.ProcessGroup, lease: WorkspaceLease, max_rows: int):
        self.group = group
        self.lease = lease
        self.rank = lease.rank
        self.max_rows = max_rows

    def shard(self, full):
        rows = full.shape[0]
        count = (rows + self.lease.world_size - 1) // self.lease.world_size
        first = self.rank * count
        local = full[first : first + count]
        if local.shape[0] < count:
            local = torch.nn.functional.pad(local, (0, 0, 0, count - local.shape[0]))
        return local

    def gather(self, local, rows):
        full = local.new_empty((local.shape[0] * self.lease.world_size, _HIDDEN_SIZE))
        dist.all_gather_into_tensor(full, local, group=self.group)
        return full[:rows]

    def reduce_norm(self, partial, local, norm):
        rows = partial.shape[0]
        assert partial.shape == (rows, _HIDDEN_SIZE) and partial.dtype == torch.bfloat16
        assert 4096 <= rows <= self.max_rows
        data = self.lease.data
        staged = data.pull_buffers[self.rank][: partial.nbytes].view(partial.dtype)
        staged = staged.view_as(partial)
        staged.copy_(partial)
        fused_all_reduce.pull.all_reduce_residual_norm(
            self.lease.get_communicator(pull_blocks=_PULL_BLOCKS),
            staged,
            data.pull_mc,
            local,
            norm.weight,
            norm.variance_epsilon,
            num_blocks=_PULL_BLOCKS,
        )
        # Other TP collectives may reuse the staging buffer before the last consumer.
        return staged.clone()


class PrefillResidual:
    """Carry only owned rows between sparse layers in a single eager forward."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.local = None

    def prepare(self, layer, hidden, batch, capture):
        boundary = layer.attn_boundary
        if self.local is None:
            hidden = boundary.prepare(hidden, batch, capture_gathered=capture)
            # The boundary's residual may be retained by a DSpark capture.
            self.local = self.workspace.shard(
                residual_batch.written_residual(batch)
            ).clone()
            return hidden

        assert capture is None
        hidden = self.normalize(hidden, layer.input_layernorm)
        adapter = boundary.entry(batch).attn_input_adapter
        if adapter is not None:
            hidden = adapter(hidden, batch, boundary.plan.qkv_latent_func)
        return hidden

    def normalize(self, hidden, norm):
        return self.workspace.reduce_norm(hidden, self.local, norm)

    def flush(self, batch, rows):
        residual_batch.stream_of(batch).write(self.workspace.gather(self.local, rows))
        self.local = None
