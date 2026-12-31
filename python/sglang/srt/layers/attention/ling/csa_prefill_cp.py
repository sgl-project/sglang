"""SM90 TP8 CSA: transpose TP head shards to interleaved query rows and back."""

import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_parallel, get_schedule

logger = logging.getLogger(__name__)


class QueryHeadCP:
    @classmethod
    def create(cls, runner):
        if not envs.SGLANG_ENABLE_LING_CSA_PREFILL_QUERY_HEAD_CP.get():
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
            or torch.cuda.get_device_capability() != (9, 0)
        ):
            logger.warning(
                "Ling query-head CP requires a single SM90 TP8 group with replicated BF16 KV"
            )
            return None
        rows = get_schedule().chunked_prefill_size or 0
        return cls(p.attn_tp_group, min(20480, max(4096, rows)))

    def __init__(self, group, max_rows):
        self.group = group.device_group
        self.rank = group.rank_in_group
        self.size = group.world_size
        self.max_rows = max_rows
        self.peer = None
        if envs.SGLANG_LING_CSA_PREFILL_CP_SYMM_P2P.get():
            self.peer = self._allocate(group.cpu_group)
        self.verify = (
            self.peer is not None
            and envs.SGLANG_ENABLE_LING_CSA_VERIFY_QUERY_HEAD_CP.get()
        )
        logger.info(
            "Ling SM90 query-head CP: TP%d, P2P=%s, verify=%s, max_rows=%d",
            self.size,
            self.peer is not None,
            self.verify,
            self.max_rows,
        )

    def _allocate(self, cpu_group):
        # Reserve both workspaces before capture. All ranks must agree on fallback.
        def ready(ok):
            with torch.inference_mode(False):
                flag = torch.tensor(int(ok), dtype=torch.int32, device="cpu")
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
                return bool(flag.item())

        try:
            import torch.distributed._symmetric_memory as symm

            with torch.inference_mode(False):
                required = 128 * self.size * 4
                if symm.get_signal_pad_size() < required:
                    symm.set_signal_pad_size(required)
                self.max_blocks = min(
                    128, symm.get_signal_pad_size() // (4 * self.size)
                )
                device = torch.device("cuda", torch.cuda.current_device())
                q = symm.empty(
                    ((self.max_rows + 7) // 8, 64, 576),
                    dtype=torch.bfloat16,
                    device=device,
                )
                out = symm.empty(
                    (self.max_rows, 8, 512), dtype=torch.bfloat16, device=device
                )
        except (ImportError, RuntimeError, AttributeError) as exc:
            logger.warning("Ling CSA symmetric buffer allocation failed: %s", exc)
            q = out = None
        if not ready(q is not None and out is not None and self.max_blocks > 0):
            return None
        handles = []
        for buf in (q, out):
            # Rendezvous itself is collective. A failed process group cannot
            # safely run another collective to negotiate a fallback.
            handle = symm.rendezvous(buf, group=self.group)
            if not ready(
                bool(handle and handle.buffer_ptrs_dev and handle.signal_pad_ptrs_dev)
            ):
                return None
            handles.append(handle)
        return (q, out, *handles)

    def prefill(self, mode, rows):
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
            from sglang.kernels.ops.communication.ling_query_head import (
                p2p_push_cohort_out_to_interleaved,
                p2p_push_interleaved_q_to_cohort,
            )

            qbuf, obuf, qh, oh = self.peer
            p2p_push_interleaved_q_to_cohort(
                query,
                qh.buffer_ptrs_dev,
                qh.signal_pad_ptrs_dev,
                self.rank,
                8,
                local,
                8,
                8,
                self.max_blocks,
            )
            values, _, _ = flash_mla_sparse_fwd(
                qbuf[:local], kv, slots.unsqueeze(1), scale, 512
            )
            p2p_push_cohort_out_to_interleaved(
                values,
                oh.buffer_ptrs_dev,
                oh.signal_pad_ptrs_dev,
                self.rank,
                8,
                local,
                rows,
                8,
                8,
                self.max_blocks,
            )
            # The next layer reuses peer storage, including during graph replay.
            return obuf[:rows].clone()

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
