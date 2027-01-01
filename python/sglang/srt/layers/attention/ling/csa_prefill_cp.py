"""SM90 TP8 CSA: transpose TP head shards to interleaved query rows and back."""

import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_parallel, get_schedule

logger = logging.getLogger(__name__)


class QueryHeadCP:
    @classmethod
    def create(cls, runner):
        if not current_arch().is_sm(9, 0):
            return None

        from sglang.srt.layers.moe import is_tbo_enabled

        p = get_parallel()
        if (
            p.tp_size != 8
            or p.attn_tp_size != 8
            or p.pp_size != 1
            or p.nnodes != 1
            or p.dcp_enabled
            or p.moe_ep_size != 1
            or p.dwdp_size != 1
            or is_tbo_enabled()
            or runner.model_config.num_attention_heads != 64
            or runner.model_config.kv_lora_rank != 512
            or runner.model_config.qk_rope_head_dim != 64
            or runner.kv_cache_dtype != torch.bfloat16
        ):
            return None
        rows = get_schedule().chunked_prefill_size or 0
        return cls(p.attn_tp_group, min(20480, max(4096, rows)))

    def __init__(self, group, max_rows):
        self.group = group.device_group
        self.rank = group.rank_in_group
        self.size = group.world_size
        self.max_rows = max_rows
        from sglang.srt.layers.communication.shard_q_exchange import ShardQExchange

        self.peer = ShardQExchange.preallocate(
            group, max_rows=max_rows, q_bytes=8 * 576 * 2, out_bytes=8 * 512 * 2
        )
        self.verify = self.peer is not None
        logger.info(
            "Ling SM90 query-head CP: TP%d, P2P=%s, verify=%s, max_rows=%d",
            self.size,
            self.peer is not None,
            self.verify,
            self.max_rows,
        )

    def enabled(self, mode, rows):
        if mode.is_target_verify():
            return self.verify and 96 <= rows <= self.max_rows
        return (
            mode.is_extend_without_speculative()
            and rows >= 256
            and not is_in_prefill_graph_scope()
        )

    def _all_to_all(self, data):
        recv = torch.empty_like(data)
        dist.all_to_all_single(recv, data, group=self.group)
        return recv

    def run(self, q, q_rope, kv, slots, scale):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_fwd,
        )

        rows = len(q)
        local = (rows + 7) // 8
        if len(slots) == rows:
            slots = slots[self.rank :: 8].contiguous()
        if len(slots) < local:
            slots = F.pad(slots, (0, 0, 0, local - len(slots)), value=-1)
        query = torch.cat((q, q_rope.expand(-1, q.size(1), -1)), dim=-1)
        if self.peer is not None and rows <= self.max_rows:
            gathered = self.peer.exchange_q(
                query, None, max_count=local, count=local, interleaved=True
            )
            values, _, _ = flash_mla_sparse_fwd(
                gathered, kv, slots.unsqueeze(1), scale, 512
            )
            return self.peer.exchange_out(
                values, row0=self.rank, rows=rows, interleaved=True
            ).clone()

        # Global row i belongs to rank i % 8. Invert the same transpose for V.
        if rows % 8:
            query = F.pad(query, (0, 0, 0, 0, 0, local * 8 - rows))
        send = query.view(local, 8, 8, 576).transpose(0, 1).contiguous()
        gathered = self._all_to_all(send).transpose(0, 1).reshape(local, 64, 576)
        del query, send
        values, _, _ = flash_mla_sparse_fwd(
            gathered, kv, slots.unsqueeze(1), scale, 512
        )
        del gathered
        send = values.view(local, 8, 8, 512).transpose(0, 1).contiguous()
        del values
        return self._all_to_all(send).transpose(0, 1).reshape(-1, 8, 512)[:rows]
