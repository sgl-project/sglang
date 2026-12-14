"""CAMP2P with an attention-local V4 router or an FFN-side V2/V4.1 router.

The two-rank A2E/E2A channel uses the native F-first numbering. Its F
endpoint owns expert shard zero. On the separate FFN group the endpoint
broadcasts the activation and routing, then reduces partial expert sums.
"""

import torch
import torch.distributed as dist

from sglang.srt.hardware_backend.npu.moe.routing import (
    INT8_QUANT_MODE,
    npu_moe_init_routing,
    npu_moe_token_unpermute,
)

from .cam import CAM
from .packets import Packets


class SyncCAM(CAM):
    def _connect(self, store, port, timeout):
        self.ep = None
        self.pairs = {}
        self.groups = []
        sources = self.cfg.attention
        self.shard = self.rank - sources
        self.packets = Packets(self.store, self.rank, sources, self.cfg.ffn)
        self.route_on_ffn = self.shape.route_on_ffn
        for source in range(sources):
            if self.rank not in (source, sources):
                continue
            wire = int(self.rank == source)
            group = self._group(
                dist.PrefixStore(f"pair/{source}", store),
                2,
                wire,
                f"sglang_a2e_{port}_{source}",
                timeout,
            )
            self.groups.append(group)
            name = group._get_backend(torch.device("npu")).get_hccl_comm_name(
                wire, init_comm=True
            )
            self.pairs[source] = (
                self.shape.hidden,
                self.shape.topk,
                1,
                1,
                wire,
                name,
                8,
            )
        if self.shard >= 0 and self.cfg.ffn > 1:
            self.ep = self._group(
                dist.PrefixStore("ep", store),
                self.cfg.ffn,
                self.shard,
                f"sglang_afd_ep_{port}",
                timeout,
            )

    def _warmup(self):
        if self.shard >= 0:
            for _ in range(self.cfg.attention):
                self.transaction(None)
        else:
            x = self.anchor.new_ones((1, self.shape.hidden))
            ids = torch.arange(self.shape.topk, device=x.device, dtype=torch.int32)[
                None, :
            ]
            weights = torch.full_like(ids, 1 / self.shape.topk, dtype=torch.float32)
            if self.route_on_ffn:
                ids = weights = None
            torch.testing.assert_close(
                self.combine(self.dispatch(0, x, ids, weights)), x
            )
        torch.npu.synchronize()
        self.fence("ready")

    def dispatch(self, layer, x, ids, weights):
        if (
            x.ndim != 2
            or x.shape[1] != self.shape.hidden
            or not 0 < len(x) <= self.cfg.max_tokens
            or x.dtype != torch.bfloat16
        ):
            raise ValueError("CAMP2P needs 1..max_tokens BF16 rows")
        if self.route_on_ffn:
            if ids is not None or weights is not None:
                raise ValueError("The FFN computes routing for this model")
        elif ids.shape != weights.shape or ids.shape != (len(x), self.shape.topk):
            raise ValueError("Invalid CAMP2P routing")
        self.packets.send(len(x), layer, torch.npu.is_current_stream_capturing())
        x = x.contiguous()
        result = self.ops.a2e(
            x, ids, weights, len(x), *self.pairs[self.rank], int(not self.route_on_ffn)
        )
        return x, result[3]

    def combine(self, pending):
        x, sizes = pending
        return self.ops.e2a(x, sizes, len(x), *self.pairs[self.rank])

    def transaction(self, executor):
        source, n, layer = self.packets.receive()
        shape = self.shape
        if (
            source >= self.cfg.attention
            or not 0 < n <= self.cfg.max_tokens
            or layer >= shape.layers + self.cfg.draft_layers
        ):
            raise ValueError("Invalid CAMP2P header")
        if self.shard == 0:
            x, ids, weights, sizes, _ = self.ops.a2e(
                self.anchor.new_empty((0,)),
                self.anchor.new_empty((0,), dtype=torch.int32),
                self.anchor.new_empty((0,), dtype=torch.float32),
                n,
                *self.pairs[source],
                int(not self.route_on_ffn),
            )
        else:
            x = self.anchor.new_empty((n, shape.hidden))
            ids = self.anchor.new_empty((n, shape.topk), dtype=torch.int32)
            weights = self.anchor.new_empty((n, shape.topk), dtype=torch.float32)
        if self.ep is not None:
            for tensor in (x,) if self.route_on_ffn else (x, ids, weights):
                self.ep.broadcast(tensor, 0).wait()
        info = torch.tensor([n, source, layer], device=x.device, dtype=torch.int64)
        if executor is None:
            # The first packet establishes all windows before real requests.
            if not self.route_on_ffn:
                torch.testing.assert_close(
                    ids.cpu(), torch.arange(shape.topk, dtype=torch.int32)[None, :]
                )
                torch.testing.assert_close(
                    weights.cpu(), torch.full((1, shape.topk), 1 / shape.topk)
                )
            out = x
        else:
            if self.route_on_ffn:
                ids, weights = executor.route(x, layer)
            bf16 = self.cfg.expert_quant == "bf16"
            width = shape.experts // self.cfg.ffn
            lo = self.shard * width
            local = (ids >= lo) & (ids < lo + width)
            routed = npu_moe_init_routing(
                x,
                ids,
                shape.experts,
                quant_mode=-1 if bf16 else INT8_QUANT_MODE,
                active_expert_range=[lo, lo + width],
            )
            if bf16:
                values = executor(routed.hidden_states, routed.expert_tokens, layer)
            else:
                values = executor(
                    routed.hidden_states, routed.scale, routed.expert_tokens, info
                )
            out = npu_moe_token_unpermute(
                values, routed.expanded_row_idx, weights.masked_fill(~local, 0)
            )
            if self.ep is not None:
                self.ep.allreduce(out).wait()
        if self.shard == 0:
            self.ops.e2a(out, sizes, n, *self.pairs[source])
        return info

    def close(self):
        torch.npu.synchronize()
        self.fence("done")
        for group in (self.ep, *self.groups):
            if group is not None:
                dist.destroy_process_group(group)
