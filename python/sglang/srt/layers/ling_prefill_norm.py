# SPDX-License-Identifier: Apache-2.0
"""Sharded prefill residuals on SM90 TP8."""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from sglang.kernels.ops.communication.ling_prefill_norm import ling_prefill_norm
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch


class LingPrefillNorm:
    """One workspace per model. All ranks must invoke it on the same stream order.

    Input and output use separate multicast mappings. An entry fence protects
    both the freshly staged input and the previous output's local consumers.
    An exit fence publishes the complete output before any consumer reads it.
    Returned normalized activations expire at the next call. The residual and
    all gathered snapshots own storage outside this workspace.

    NVLS sums in FP32 and rounds once to BF16. NCCL BF16 ring can round at
    intermediate hops. Enabling this path changes reduction numerics.
    """

    def __init__(self, group, rank, device, *, max_rows=16384):
        if group.size() != 8 or torch.cuda.get_device_capability(device) != (9, 0):
            raise ValueError("Ling prefill norm requires an SM90 TP8 group")
        if not 4096 <= max_rows <= 20480:
            raise ValueError("Ling prefill norm supports 4096 to 20480 rows")
        self.group = group
        self.rank = rank
        self.max_rows = max_rows
        # A partial allocation failure must not strand peers in rendezvous.
        ready = torch.ones((), device=device, dtype=torch.int32)
        try:
            with torch.inference_mode(False):
                self.rs_buf = symm.empty(
                    (max_rows, 4096), dtype=torch.bfloat16, device=device
                )
                self.ag_buf = symm.empty(
                    (max_rows, 4096), dtype=torch.bfloat16, device=device
                )
        except torch.OutOfMemoryError:
            ready.zero_()
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        if not ready.item():
            self.available = False
            return
        self.rs_hdl = symm.rendezvous(self.rs_buf, group=group)
        self.ag_hdl = symm.rendezvous(self.ag_buf, group=group)
        valid = bool(self.rs_hdl.multicast_ptr and self.ag_hdl.multicast_ptr)
        ready.fill_(int(valid))
        dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
        self.available = bool(ready.item())

    def shard(self, full):
        rows = full.shape[0]
        count = (rows + 7) // 8
        first = self.rank * count
        local = full[first : first + count]
        if local.shape[0] < count:
            local = torch.nn.functional.pad(local, (0, 0, 0, count - local.shape[0]))
        return local

    def gather(self, local, rows):
        full = local.new_empty((local.shape[0] * 8, 4096))
        dist.all_gather_into_tensor(full, local, group=self.group)
        return full[:rows]

    def reduce_norm(self, partial, local, norm):
        rows = partial.shape[0]
        assert partial.shape == (rows, 4096) and partial.dtype == torch.bfloat16
        if not self.available or not 4096 <= rows <= self.max_rows:
            raise ValueError(
                "Ling NVLS norm unavailable or batch exceeds workspace bounds"
            )
        self.rs_buf[:rows].copy_(partial)
        ling_prefill_norm(
            local,
            norm.weight,
            self.rs_hdl,
            self.ag_hdl,
            self.rank,
            rows,
            norm.variance_epsilon,
        )
        return self.ag_buf[:rows]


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
