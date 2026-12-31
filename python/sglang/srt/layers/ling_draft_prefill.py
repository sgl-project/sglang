# SPDX-License-Identifier: Apache-2.0
"""Partition the replicated Ling draft projection across a single SM90 TP group."""

import msgspec
import torch
import torch.distributed as dist
import torch.nn.functional as F


class DraftPrefillRows(msgspec.Struct, frozen=True):
    group: dist.ProcessGroup
    rank: int
    rows: int

    @property
    def width(self):
        return (self.rows + 7) // 8

    def select(self, hidden):
        # Pad only the last rank. Every rank runs the same GEMM shape.
        start = self.rank * self.width
        local = hidden[start : start + self.width]
        if local.shape[0] != self.width:
            local = F.pad(local, (0, 0, 0, self.width - local.shape[0]))
        return local

    def gather(self, context):
        # Preserve the full GEMM shape for every subsequent KV projection.
        # Discard wire padding before indexing positions or writing to the pool.
        result = context.new_empty((self.width * 8, context.shape[-1]))
        dist.all_gather_into_tensor(result, context.contiguous(), group=self.group)
        return result[: self.rows]


def draft_prefill_rows(model, hidden):
    """Both incoming target features and the draft projection are replicated."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.moe import is_tbo_enabled
    from sglang.srt.runtime_context import get_exec, get_lora, get_parallel

    # Smaller shards can change the BF16 split-K reduction order.
    if (
        hidden.ndim != 2
        or not 8192 <= hidden.shape[0] <= 20480
        or hidden.shape[1] != 12288
        or hidden.dtype != torch.bfloat16
        or not hidden.is_cuda
        or torch.cuda.get_device_capability(hidden.device) != (9, 0)
        or torch.cuda.is_current_stream_capturing()
        or torch.is_autocast_enabled("cuda")
        or torch.is_grad_enabled()
        or is_batch_invariant_mode_enabled()
        or is_tbo_enabled()
        or is_dp_attention_enabled()
        or get_lora().enable_lora
        or get_exec().deterministic.enable_deterministic_inference
        or get_exec().offload.cpu_offload_gb > 0
        or get_exec().offload.offload_group_size > 0
    ):
        return None
    p = get_parallel()
    if (
        p.tp_size != 8
        or p.pp_size != 1
        or p.nnodes != 1
        or p.attn_cp_size != 1
        or p.attn_tp_size != 8
        or p.dwdp_size != 1
        or p.dcp_enabled
        or p.tp_group.ranks != p.attn_tp_group.ranks
        or p.tp_group.world_size != 8
        or p.tp_group.rank_in_group != p.tp_rank
        or len(model.layers) != 3
        or model.target_proj.weight.shape != (4096, 12288)
        or model.target_proj.weight.dtype != torch.bfloat16
        or model.target_proj._forward_hooks
        or model.target_proj._forward_pre_hooks
        or model.target_norm._forward_hooks
        or model.target_norm._forward_pre_hooks
    ):
        return None
    return DraftPrefillRows(p.tp_group.device_group, p.tp_rank, hidden.shape[0])
