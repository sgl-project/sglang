"""Attention owns shared experts and scaling, and routing for Async CAM."""

import logging
import time
from functools import lru_cache

import torch

from sglang.srt.runtime_context import get_disagg, get_parallel

from .config import AFDConfig, Shape


@lru_cache(maxsize=1)
def connection(cfg, shape, rank):
    if cfg.elastic_dir:
        from .elastic import ElasticCAM

        return ElasticCAM(cfg, shape, rank)
    from .cam import open_cam

    return open_cam(cfg, shape, rank)


def static_idle_probe(model):
    """One source can unblock every receiver, including zero-route shards."""
    from .cam import IDLE_CHECK_SECONDS

    first = next(m for m in model.modules() if isinstance(m, RemoteExperts))
    if (
        first.rank
        or first.cfg.transport != "async"
        or first.cfg.elastic_dir
        or first.cfg.executor == "mega"
    ):
        return None

    link = first.link
    previous = 0
    deadline = time.monotonic() + IDLE_CHECK_SECONDS

    def on_idle(forwards):
        nonlocal previous, deadline
        now = time.monotonic()
        if now < deadline:
            return
        # Run on the scheduler thread outside capture/replay. Never inject
        # a dispatch between a real graph's dispatch and combine.
        if forwards == previous:
            torch.npu.synchronize()
            link.send_probe(0)
            torch.npu.current_stream().synchronize()
            logging.getLogger(__name__).info(
                "AFD static idle probe completed on EP %d", link.cfg.ffn
            )
        previous = forwards
        deadline = now + IDLE_CHECK_SECONDS

    return on_idle


class RemoteExperts(torch.nn.Module):
    num_local_experts = 0
    should_fuse_routed_scaling_factor_in_topk = False

    def __init__(self, moe, routing_method_type):
        super().__init__()
        cfg = AFDConfig.parse(get_disagg().afd_config)
        p = get_parallel()
        if (
            moe.num_fused_shared_experts
            or not moe.moe_a2a_backend.is_none()
            or moe.moe_ep_size != 1
        ):
            raise ValueError(
                "AFD requires --disable-shared-experts-fusion --moe-a2a-backend none and EP=1 on A"
            )
        if p.pp_size != 1 or p.attn_cp_size != 1:
            raise ValueError("AFD requires PP=CP=1 on A")
        self.runner_backend = moe.moe_runner_backend
        self.routing_method_type = routing_method_type
        self.cfg = cfg
        self.sync_before_dispatch = cfg.transport == "camp2p" and p.tp_size > 1
        self.shape = Shape.from_model(moe.config, cfg)
        self.rank = cfg.source_rank(
            p.tp_rank, p.tp_size, p.dp_rank if p.dp_size > 1 else 0, p.dp_size
        )
        self.layer = moe.layer_id - self.shape.dense
        if moe.is_nextn:
            if not 0 <= self.layer < cfg.draft_layers:
                raise ValueError("Reserve the draft stages in afd_config.draft_layers")
            self.layer += self.shape.layers
        if not 0 <= self.layer < self.shape.layers + cfg.draft_layers:
            raise ValueError("Invalid AFD layer")
        # Join before DSV4 custom AiCPU initialization and graph capture,
        # including ranks that have no tokens in the first batch.
        self.link = connection(self.cfg, self.shape, self.rank)

    def forward(self, moe, x, batch, input_ids):
        return self.finish(self.start(moe, x, batch, input_ids))

    def start(self, moe, x, batch, input_ids):
        if not len(x):
            return [x], None, None
        link = self.link
        if self.sync_before_dispatch:
            # The CPU can enqueue layer L+1 while the device is still in
            # layer L. A header must never get ahead of a TP collective
            # whose peers still need the serial FFN to finish layer L.
            # All slices below belong to this same ready activation.
            torch.npu.current_stream().synchronize()
        hash_layer = self.layer < self.shape.hash_layers
        if hash_layer:
            if input_ids is None or input_ids.numel() != len(x):
                raise ValueError("V4 hash routing requires one input ID per row")
            input_ids = input_ids.reshape(-1)
        elif not self.shape.route_on_ffn:
            logits = moe.gate(x, forward_batch=batch)
            kwargs = {"input_ids": input_ids} if moe.is_hash else {}
            topk = moe.topk(x, logits, **kwargs)
            ids = topk.topk_ids.int().contiguous()
            weights = topk.topk_weights.float().contiguous()
        parts = []
        pending = None
        for start in range(0, len(x), self.cfg.max_tokens):
            if pending is not None:
                parts.append(link.combine(pending))
            rows = slice(start, start + self.cfg.max_tokens)
            if hash_layer:
                pending = link.dispatch(
                    self.layer,
                    x[rows],
                    None,
                    None,
                    input_ids=input_ids[rows],
                )
            elif self.shape.route_on_ffn:
                pending = link.dispatch(self.layer, x[rows], None, None)
            else:
                pending = link.dispatch(self.layer, x[rows], ids[rows], weights[rows])
            if not start:
                shared = moe._forward_shared_experts(x)
        return parts, pending, shared

    def finish(self, work):
        parts, pending, shared = work
        if pending is not None:
            parts.append(self.link.combine(pending))
        return parts[0] if len(parts) == 1 else torch.cat(parts), shared
