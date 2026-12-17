"""A3 Pull transport via the pinned afd_ascend native Mega operator.

The native ABI is defined by afd_pull_layout.h and torch_binding_mega_moe_pull.cpp
in vllm-project/afd-plugin. One source is one independent TP=1 window.
"""

import secrets

import torch

from .cam import CAM
from .packets import record_mega

_PULL_ID = 0x41464401
_FAILURE_WORD = 24


class MegaCAM(CAM):
    def _warmup(self):
        cfg, shape = self.cfg, self.shape
        if self.rank == 0:
            self._barrier.set("session", str(secrets.randbelow(2**60 - 1) + 1))
        epoch = int(self._barrier.get("session"))
        self.layers = shape.layers + cfg.draft_layers
        self.args = self.ops.afd_mega_pull_init(
            self.anchor,
            [cfg.max_tokens, *self.common[:-1], 1],
            list(range(self.layers)),
            epoch,
            self.name,
        )
        if self.rank >= cfg.attention:
            experts = shape.experts // cfg.ffn
            capacity = cfg.max_tokens * shape.topk
            size = self.ops.afd_mega_moe_pull_workspace_size(
                capacity, shape.hidden, shape.width, experts, 1
            )
            self.scratch = torch.empty(
                size, dtype=torch.uint8, device=self.anchor.device
            )
            self.layer_map = torch.arange(
                self.layers, dtype=torch.int64, device=self.anchor.device
            )
            # TP=1, per-channel INT4 (1) or INT8 (2). Native scratch starts with
            # [rows, source, layer, ...], including on graph replay.
            self.layout = [
                cfg.max_tokens,
                shape.hidden,
                shape.width,
                shape.topk,
                cfg.ffn,
                cfg.attention,
                experts,
                self.rank,
                cfg.ffn + cfg.attention,
                1,
                capacity,
                2 if cfg.w8a8_unclipped else 1,
                1,
                self.layers,
            ]
            self.info = self.scratch[:24].view(torch.int64)
        torch.npu.synchronize()
        self.check_status()
        self.fence("ready")

    def check_status(self):
        status = self.args.view(torch.int64)[_FAILURE_WORD].item()
        if status:
            raise RuntimeError(f"AFD Mega transaction failed with status {status}")

    def dispatch(self, layer, x, ids, weights):
        self.ops.afd_mega_dispatch_send(
            x.contiguous(),
            ids,
            self.args,
            _PULL_ID,
            self.cfg.max_tokens,
            len(x),
            *self.common,
            layer,
            1,
            1,
            self.name,
        )
        return ids, weights

    def combine(self, pending):
        ids, weights = pending
        out = self.ops.afd_mega_combine_recv(
            self.anchor,
            ids,
            weights,
            self.args,
            _PULL_ID,
            len(ids),
            *self.common,
            self.name,
            self.cfg.max_tokens,
            1,
        )
        if torch.npu.is_current_stream_capturing():
            # Pull::FAILURE is sticky for this session. Read it once after
            # replay, since .item() would synchronize inside graph capture.
            record_mega(self)
        else:
            self.check_status()
        return out

    def transaction(self, bank):
        # The routed scaling factor remains the responsibility of SGLang's
        # attention worker, just like for the layered executor.
        self.ops.afd_mega_moe_pull_native(
            self.anchor,
            self.args,
            self.layer_map,
            self.scratch,
            bank.up.weights,
            bank.down.weights,
            bank.up.scales,
            bank.down.scales,
            bank.up.bias,
            [] if self.cfg.w8a8_unclipped else bank.down.bias,
            self.layout,
            self.name,
            1.0,
            0.0 if self.cfg.w8a8_unclipped else self.shape.limit,
        )
        return self.info
