"""CAMP2P with an attention-local V4 router or an FFN-side V2/V4/V4.1 router.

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
from .packets import HEADER, Packets


class SyncCAM(CAM):
    def _connect(self, store, port, timeout):
        self.ep = None
        self.pairs = {}
        self.groups = []
        sources = self.cfg.attention
        self.shard = self.rank - sources
        if self.shard >= 0:
            self.owned = self.cfg.expert_range(self.shape.experts, self.shard)
        self.packets = Packets(self.store, self.rank, sources, self.cfg.ffn)
        self.route_on_ffn = self.shape.route_on_ffn
        self.graphs = {}
        self.replays = 0
        self.pool = None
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
            if self.shard == 0:
                # The receiving side of A2E only needs typed placeholders.
                # Its outputs are allocated independently on every call.
                self.recv_args = tuple(
                    self.anchor.new_empty((0,), dtype=dtype)
                    for dtype in (self.anchor.dtype, torch.int32, torch.float32)
                )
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
                self.combine(
                    self.dispatch(
                        0,
                        x,
                        ids,
                        weights,
                        input_ids=torch.zeros(1, device=x.device, dtype=torch.int32)
                        if self.shape.hash_layers
                        else None,
                    )
                ),
                x,
            )
        torch.npu.synchronize()
        self.fence("ready")

    def dispatch(self, layer, x, ids, weights, *, input_ids=None):
        if (
            x.ndim != 2
            or x.shape[1] != self.shape.hidden
            or not 0 < len(x) <= self.cfg.max_tokens
            or x.dtype != torch.bfloat16
        ):
            raise ValueError("CAMP2P needs 1..max_tokens BF16 rows")
        hash_layer = layer < self.shape.hash_layers
        if hash_layer:
            if (
                input_ids is None
                or input_ids.numel() != len(x)
                or ids is not None
                or weights is not None
            ):
                raise ValueError("CAMP2P hash gate needs one token ID per activation")
            # A2E's IDs lane is [rows, topk]. Hash layers transport token
            # identity instead of routes. No contribution from the scales.
            ids = (
                input_ids.reshape(-1, 1).int().expand(-1, self.shape.topk).contiguous()
            )
            weights = torch.zeros_like(ids, dtype=torch.float32)
        elif input_ids is not None:
            raise ValueError("Token IDs are only valid for hash gates")
        elif self.route_on_ffn:
            if ids is not None or weights is not None:
                raise ValueError("The FFN computes routing for this model")
        elif ids.shape != weights.shape or ids.shape != (len(x), self.shape.topk):
            raise ValueError("Invalid CAMP2P routing")
        self.packets.send(len(x), layer, torch.npu.is_current_stream_capturing())
        x = x.contiguous()
        result = self.ops.a2e(
            x,
            ids,
            weights,
            len(x),
            *self.pairs[self.rank],
            int(hash_layer or not self.route_on_ffn),
        )
        return x, result[3]

    def combine(self, pending):
        x, sizes = pending
        return self.ops.e2a(x, sizes, len(x), *self.pairs[self.rank])

    def transaction(self, executor):
        return self._execute(executor, *self.packets.receive())

    def _execute(self, executor, source, n, layer, info=None):
        shape = self.shape
        if (
            source >= self.cfg.attention
            or not 0 < n <= self.cfg.max_tokens
            or layer >= shape.layers + self.cfg.draft_layers
        ):
            raise ValueError("Invalid CAMP2P header")
        hash_layer = layer < shape.hash_layers
        if self.shard == 0:
            x, ids, weights, sizes, _ = self.ops.a2e(
                *self.recv_args,
                n,
                *self.pairs[source],
                int(hash_layer or not self.route_on_ffn),
            )
        else:
            x = self.anchor.new_empty((n, shape.hidden))
            if hash_layer or not self.route_on_ffn:
                ids = self.anchor.new_empty((n, shape.topk), dtype=torch.int32)
            if not self.route_on_ffn:
                weights = self.anchor.new_empty((n, shape.topk), dtype=torch.float32)
        if self.ep is not None:
            tensors = (
                (x, ids)
                if hash_layer
                else (x,)
                if self.route_on_ffn
                else (x, ids, weights)
            )
            for tensor in tensors:
                self.ep.broadcast(tensor, 0).wait()
        if info is None:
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
            if hash_layer:
                ids, weights = executor.route(x, layer, ids[:, 0].contiguous())
            elif self.route_on_ffn:
                ids, weights = executor.route(x, layer)
            bf16 = self.cfg.expert_quant == "bf16"
            lo, hi = self.owned.start, self.owned.stop
            local = (ids >= lo) & (ids < hi)
            routed = npu_moe_init_routing(
                x,
                ids,
                shape.experts,
                quant_mode=-1 if bf16 else INT8_QUANT_MODE,
                active_expert_range=[lo, hi],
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

    def serve_packet(self, executor, stream):
        # Control traffic belongs to the host. Only capture a complete sequence
        # recorded by A. Eager A sends one header at a time, with live sizes.
        # The wire bytes already encode the exact ordered sequence of
        # (source, rows, layer). Only unpack it on the first replay.
        packet = self.packets.receive_packet()
        if len(packet) == HEADER.size:
            return self._execute(executor, *HEADER.unpack(packet)), 1
        entry = self.graphs.get(packet)
        first = entry is None
        if first:
            batch = tuple(HEADER.iter_unpack(packet))
            if len(self.graphs) >= 32:
                for header in batch:
                    info = self._execute(executor, *header)
                return info, len(batch)
            # Static source, row count and layer select both the HCCL channel
            # and the weights. Inputs themselves are received again on replay.
            meta = torch.tensor(
                [(rows, src, layer) for src, rows, layer in batch],
                device=self.anchor.device,
                dtype=torch.int64,
            )
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream, pool=self.pool):
                for i, header in enumerate(batch):
                    self._execute(executor, *header, info=meta[i])
            self.pool = graph.pool()
            self.graphs[packet] = entry = (graph, meta, batch)
            if self.shard == 0:
                print(
                    f"CAMP2P FFN graph captured source={batch[0][0]} rows={batch[0][1]} "
                    f"operations={len(batch)} graphs={len(self.graphs)}",
                    flush=True,
                )
        graph, meta, batch = entry
        graph.replay()
        self.replays += 1
        if self.shard == 0 and (first or self.replays % 128 == 0):
            print(
                f"CAMP2P FFN graph replay={self.replays} source={batch[0][0]} rows={batch[0][1]}",
                flush=True,
            )
        return meta[-1], len(batch)

    def close(self):
        torch.npu.synchronize()
        self.graphs.clear()
        self._close_groups(self.ep, *self.groups)
