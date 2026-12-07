# SPDX-License-Identifier: Apache-2.0
"""Ergo's target verify of 1 to 8 requests (7 to 56 rows) on gfx950 at TP 4 with each MoE layer run as one
persistent launch, the static path wherever the shapes fit (``launches``, ``layer_run``): ``ergo_lowb_swa_segment`` with
``moe``, ``tail`` and ``front`` for a sliding-window layer, ``ergo_lowb_global_layer`` for a global one. The launches
run both all-reduces of their layers; the layers outside them (layer 0, the last close) keep the model's own path, layer
boundary kernels included.

Launch L runs layer L-1's routes (every workgroup, from layer L-1's router logits), routed experts, shared down and
route sum, layer L-1's MoE out-norm with layer L's attention norm, then layer L's attention, block norm and lowb's MoE
front (router logits and shared-up rows: ``sgl_amd_mono.ergo.gfx950.layer``'s span). At 3 to 8 requests (21 to
56 rows, the launches' wide layout) the routed experts run between the launches instead, on moe's experts kernel
(``ergo_decode_experts``, as int-v2 runs them) over the routes launch L-1's front sorted (its row owners route from
the logits): launch L starts with layer L-1's route sum and shared down from that kernel's outputs. The dense layer 0
runs on the model's own forward. The first launch (layer 1, or a window's first sliding-window layer) starts without the MoE
tail: the model's input stream and attention input go in instead. A global layer launches only after a launched
layer. Before a layer that is not launched, and after the window's last layer, the pending layer's FFN runs on the
model's own path (its FFN parts and the out-norm kernel): a launched layer's FFN thus runs in the next launch, or in
that close.

All-reduces: at TP 4 on 4 processes the launches run both all-reduces in the launch on ar-glue's stages (``ArStages``,
one a device; its epoch advances once a step, at the step's start, a captured add in a graph), and a close sums its
MoE parts with the attention TP group's all-reduce. On one GPU standing in for a TP 4 rank (the single-GPU tier: its
groups' collectives pass this rank's partial through), the launches pass their partials through too. The MoE stages
route this rank's experts (the AR stages' rank; on one GPU, rank 0's).

Step state (``LayerRun``, one per row count; the states are the device's, shared by every row count: a step runs one
row count and the tags only grow, so each state serves every row count's launches): one ``SegState`` whose launches
are the window's sliding-window launches in order (its tag is ``step * launches + index + 1``; the last launch's
captured add advances the step), one ``GlobalState`` for the global launches (indexed by layer id; its tag is
``step * (last global layer + 1) + layer + 1``), and an uncached scratch for the MoE stages of each launch kind (its
tags tell its launches apart: they grow from launch to launch of one kind, while the two kinds' tags interleave). Each launch's front outputs (router logits, shared-up rows) are fresh allocations that
live until the next launch or close reads them. The FFN input rows sit in the launch state's one buffer: launch L+1's
experts load them before any workgroup passes the out-norm, so before a block norm on that state overwrites them.

``layer_routes(layer, rows, routes)``: a tier that forces routes replaces it (module attribute) with one that returns
its tables in the same format; a launch's MoE stages (sliding-window or global) then read that table instead of
routing from the logits.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

ROWS = (7, 14, 21, 28, 35, 42, 49, 56)
WIDE = 21  # rows from which the launches take the wide layout (the experts run between them)
ROUTE_KEYS = ("ids", "weights", "sorted_ids", "expert_ids", "num_post")
FRONT_AHEAD = 2  # front items an O workgroup issues into the attention window
# The deadline of every guarded wait in a launch (and of a step's first wait). Some of those waits follow the
# in-launch all-reduces, so they also wait for the slowest rank: a rank that stalls (a host pause, a slow step) only
# makes the launch wait, far past any stall measured while serving (one first-call build: 3.3 s), while a real
# deadlock still stops the launch with its wait's site in the guard word.
DEADLINE_S = 60.0


def layer_routes(layer: int, rows: int, routes: dict) -> dict:
    """The routes layer ``layer``'s experts read at ``rows`` rows: ``ids`` (local, -1 another rank's), ``weights``,
    ``sorted_ids``, ``expert_ids`` and ``num_post`` (``moe_align_block_size``'s format). ``routes``: the launch's
    own; a launch that routes from the router logits writes them there. Another table handed back (forced routes)
    is what the experts then read."""
    return routes


def colocate_front_weights(ffn) -> None:
    """The MoE layer's router gate right after its shared-up weight in one allocation (both parameters become views of
    it; values unchanged), so lowb's front reaches this rank's shared-up slice and the gate through one buffer
    descriptor. Before any graph is captured: it moves both weights."""
    up, gate = ffn.shared_up_proj.weight, ffn.gate_kernel
    assert up.dtype == gate.dtype == torch.bfloat16 and up.shape[1] == gate.shape[1]
    both = torch.empty((up.shape[0] + gate.shape[0], up.shape[1]), dtype=up.dtype, device=up.device)
    both[: up.shape[0]].copy_(up.data)
    both[up.shape[0] :].copy_(gate.data)
    up.data, gate.data = both[: up.shape[0]], both[up.shape[0] :]


def is_swa(block) -> bool:
    """Whether the decoder block's attention is sliding-window (local, with RoPE)."""
    return block.attention.rotary_emb is not None


def launches_ffn(ffn) -> bool:
    """Whether a MoE layer's FFN has the shapes the launches are built for: gfx950 (256 CUs), attention TP 4 with the
    shared expert sharded over it and lowb's front and MoE stages' expert and slice shapes."""
    from sgl_amd_mono.ergo.gfx950 import moe_stream as em
    from sglang.srt.utils import is_gfx95_supported, is_hip

    return (
        is_hip()
        and is_gfx95_supported()
        and ffn.attn_tp_size == 4
        and ffn.decode_shard_shared
        and ffn.front_shared_width > 0
        and em.supported(ffn.end_local_expert_id - ffn.first_local_expert_id, ffn.gate_kernel.shape[1],
                         ffn.topk_router.topk_config.top_k, ffn.front_shared_width)
    )


def launches(block) -> bool:
    """Whether the decoder block can run as a launch: a MoE layer (``launches_ffn``) whose attention has the launches'
    shapes (16 query heads, 2 K/V heads of 128 at this TP shard, hidden 8192). A global one also needs a launched layer
    before it (``LayerRun``)."""
    from sglang.srt.models.ergo import ErgoMoEFeedForward

    ffn, attn = block.feed_forward, block.attention
    return (
        isinstance(ffn, ErgoMoEFeedForward)
        and launches_ffn(ffn)
        and attn.wqkv.num_heads == 16
        and attn.wqkv.num_kv_heads == 2
        and attn.head_dim == 128
        and attn.wo.weight.shape[0] == 8192
    )


class LayerRun:
    """The launches of one row count over the window's ``blocks`` (in order)."""

    def __init__(self, blocks, rows: int, device: torch.device):
        assert rows in ROWS, rows
        self.rows = rows
        # a global layer's launch starts with the layer before's MoE tail: it runs only after a launched layer
        launched = []
        for i, b in enumerate(blocks):
            if launches(b) and (is_swa(b) or (i > 0 and blocks[i - 1].layer_id in launched)):
                launched.append(b.layer_id)
        self.index = {lid: i for i, lid in enumerate(launched)}
        swa = [b.layer_id for b in blocks if b.layer_id in self.index and is_swa(b)]
        glo = [lid for lid in launched if lid not in swa]
        # the sliding-window launches: their places in order; the global ones: their layer ids (the global launch
        # alternates its attention rows' copies by layer // 4, consecutive global layers being 4 apart)
        self.swa_index = {lid: i for i, lid in enumerate(swa)}
        self.seg, self.glob, self.moe_scratch = _states(device, len(swa), glo[-1] + 1 if glo else 0)
        self.ars = ar_stages(device)
        self.rank = 0
        self.sync = None
        if self.ars is not None:
            import torch.distributed as dist

            from sglang.srt.runtime_context import get_parallel

            group = get_parallel().attn_tp_group
            self.rank = group.rank_in_group
            # a launch's waits on its peers' stages have deadlines: every rank runs it only once every rank has built
            # it (a first call builds the kernel, which can take seconds and longer on one rank than another)
            self.sync = functools.partial(dist.barrier, group=group.cpu_group)
        self.fronts = {}
        self.route_out = None  # the routes a launch's MoE stages write (workgroup 0's)
        self.pending = None  # (block, front outputs) of the launched layer whose MoE tail has not run
        self.batch = None  # the step's forward batch (a close runs the model's FFN on it)
        self.after = {}  # layer -> the residual stream after its FFN, once known

    def launched(self, block) -> bool:
        return block.layer_id in self.index

    def _front(self, block) -> dict:
        lid = block.layer_id
        if lid not in self.fronts:
            ffn = block.feed_forward
            shared_up = ffn._shared_quarter_weights()[0]
            self.fronts[lid] = dict(
                branch_norm=block.post_attention_norm.weight,
                branch_coefficient=block.post_attention_residual.branch_coefficient,
                residual_coefficient=block.post_attention_residual.residual_coefficient,
                next_norm=block.ffn_norm.weight,
                eps=block.post_attention_norm.eps,
                gate=ffn.gate_kernel,
                bias=ffn.router_bias,
                shared_up=shared_up,
                # lowb's front: router logits out, routed by the next launch's every workgroup
                lowb=True,
                scale=ffn.routed_scaling_factor,
                num_local=ffn.end_local_expert_id - ffn.first_local_expert_id,
                first_local=ffn.first_local_expert_id,
                ahead=FRONT_AHEAD,
                sh_whole=True,
            )
        return self.fronts[lid]

    def _moe(self, block, fouts, swa: bool) -> dict:
        """Layer ``block``'s MoE stages' inputs in a sliding-window (``swa``) or global launch: its FFN input rows, weights, shared-up rows and routes: its router
        logits and bias, from which the stages route into ``route_out``, or a ``layer_routes`` table when the tier
        hands one back (forced routes). In the wide layout: its routed experts run here, on moe's experts kernel over
        the routes its launch's front sorted (or the forced table), and the inputs are that kernel's outputs with the
        routes, the shared-up rows and the shared down weight."""
        from sgl_amd_mono.ergo.gfx950 import moe_stream as em

        ffn = block.feed_forward
        experts = ffn.experts
        if self.rows >= WIDE:
            from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import ergo_decode_experts

            routes = layer_routes(block.layer_id, self.rows, {kk: fouts[kk] for kk in ROUTE_KEYS})
            rows_out, sumsq = ergo_decode_experts(
                fouts["x"], experts.w13_weight, experts.w2_weight, experts.w13_weight_scale,
                experts.w2_weight_scale, *(routes[kk] for kk in ("ids", "sorted_ids", "expert_ids", "num_post")))  # fmt: skip
            return dict(
                routes=rows_out,
                sumsq=sumsq,
                ids=routes["ids"],
                weights=routes["weights"],
                norm_scale=ffn.expert_output_norm.scale[ffn.first_local_expert_id : ffn.end_local_expert_id],
                shared_mid=fouts["shared"],
                shared_down=ffn._shared_quarter_weights()[1],
                eps=ffn.rms_norm_eps,
            )
        if self.route_out is None:
            dev = fouts["logits"].device
            cap = em.sort_capacity(self.rows * em.TOP_K, em.NUM_LOCAL)
            self.route_out = dict(
                ids=torch.empty((self.rows, em.TOP_K), dtype=torch.int32, device=dev),
                weights=torch.empty((self.rows, em.TOP_K), dtype=torch.float32, device=dev),
                sorted_ids=torch.empty((cap,), dtype=torch.int32, device=dev),
                expert_ids=torch.empty((-(-cap // em.BLOCK_M),), dtype=torch.int32, device=dev),
                num_post=torch.empty((1,), dtype=torch.int32, device=dev),
            )
        routes = dict(self.route_out, logits=fouts["logits"], bias=ffn.router_bias)
        table = layer_routes(block.layer_id, self.rows, self.route_out)
        if table is not self.route_out:
            routes = table
        return dict(
            x=fouts["x"],
            w1=experts.w13_weight,
            w1_scale=experts.w13_weight_scale,
            w2=experts.w2_weight,
            w2_scale=experts.w2_weight_scale,
            norm_scale=ffn.expert_output_norm.scale[ffn.first_local_expert_id : ffn.end_local_expert_id],
            shared_down=ffn._shared_quarter_weights()[1],
            shared_in=fouts["shared"],
            scratch=self.moe_scratch[swa],
            eps=ffn.rms_norm_eps,
            **routes,
        )

    def begin_step(self) -> None:
        """Once a step, before its first launch: the AR stages' epoch (their cells' and boxes' tags)."""
        if self.ars is not None:
            self.ars.begin_step()

    def _ar(self, layer_id: int) -> Optional[dict]:
        """The launch's AR stages (slot: the layer's place among the step's launches, from 1), or None (one GPU)."""
        if self.ars is None:
            return None
        return dict(peers=self.ars.peers, epoch=self.ars.epoch, slot=self.index[layer_id] + 1, rank=self.rank,
                    sync=self.sync)

    def launch(self, block, residual_stream, attention_input, positions, forward_batch):
        """Launch L of ``block``: the pending MoE tail (if any), the attention, block norm and front of ``block``.
        Returns the stream after the attention blend and the FFN input rows (what the model's own forward would
        hand its FFN)."""
        from sgl_amd_mono.ergo.gfx950.global_segment import ergo_lowb_global_layer
        from sgl_amd_mono.ergo.gfx950.swa_segment import ergo_lowb_swa_segment
        from sglang.srt.model_executor.forward_context import get_attn_backend

        self.batch = forward_batch
        attn = block.attention
        inputs = get_attn_backend().segment_inputs(attn.attn, forward_batch)
        assert inputs is not None, "the layer launch runs target verify on an FP8 KV pool only"
        k_cache, v_cache, cache_loc, kv_indptr, kv_indices = inputs
        front = dict(self._front(block))
        tail = moe = None
        dev = attention_input.device
        swa = is_swa(block)
        if self.pending is None:
            x = attention_input.contiguous()
            front["residual"] = residual_stream.contiguous()
        else:
            prev, pf = self.pending
            x = torch.empty((self.rows, attention_input.shape[1]), dtype=torch.bfloat16, device=dev)
            front["residual"] = torch.empty((self.rows, x.shape[1]), dtype=torch.float32, device=dev)
            tail = dict(
                shared=torch.empty_like(front["residual"]),
                routed=torch.empty_like(front["residual"]),
                residual=pf["residual"],
                shared_norm=prev.feed_forward.shared_expert_output_norm.scale,
                branch_norm=prev.post_ffn_norm.weight,
                branch_coefficient=prev.post_ffn_residual.branch_coefficient,
                residual_coefficient=prev.post_ffn_residual.residual_coefficient,
                next_norm=block.attention_norm.weight,
            )
            moe = self._moe(prev, pf, swa)
            self.after[prev.layer_id] = front["residual"]
        args = (x, attn.wqkv.weight, attn.wo.weight, attn.q_norm.weight, attn.k_norm.weight, attn.q_norm.eps)
        kw = dict(k_cache=k_cache, v_cache=v_cache, cache_loc=cache_loc, kv_indptr=kv_indptr, kv_indices=kv_indices,
                  sm_scale=attn.attn.scaling, front=front, tail=tail, moe=moe, ar=self._ar(block.layer_id))
        if swa:
            out = ergo_lowb_swa_segment(
                *args, positions=positions, cos_sin_cache=attn.rotary_emb.cos_sin_cache, state=self.seg,
                layer=self.swa_index[block.layer_id], **kw)  # fmt: skip
        else:
            assert tail is not None, "a global launch starts with the layer before's MoE tail"
            out = ergo_lowb_global_layer(*args, state=self.glob, layer=block.layer_id, **kw)
        fouts = out[5]
        self.pending = (block, fouts)
        return fouts["residual"], fouts["x"]

    def close(self, next_norm) -> tuple[torch.Tensor, torch.Tensor]:
        """The pending MoE tail on the model's own path (the FFN's parts, all-reduced, and the out-norm kernel): the
        stream after that layer's FFN and ``next_norm`` of it (bf16)."""
        from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_moe_out_norm_residual_norm

        prev, pf = self.pending
        self.pending = None
        shared, routed = prev.feed_forward.forward_parts(pf["x"], self.batch)
        residual, hidden = ergo_moe_out_norm_residual_norm(
            shared,
            routed,
            pf["residual"],
            shared_norm_weight=prev.feed_forward.shared_expert_output_norm.scale,
            branch_norm_weight=prev.post_ffn_norm.weight,
            branch_coefficient=prev.post_ffn_residual.branch_coefficient,
            residual_coefficient=prev.post_ffn_residual.residual_coefficient,
            next_norm_weight=next_norm.weight,
            eps=prev.post_ffn_norm.eps,
            compute_dtype=torch.bfloat16,
        )
        self.after[prev.layer_id] = residual
        return residual, hidden


_STATES = {}


def _states(device: torch.device, swa_launches: int, global_launches: int) -> tuple:
    """The device's launch states for a window of ``swa_launches`` sliding-window launches and global launches up to
    layer ``global_launches - 1`` (None where there are none) and the MoE stages' uncached scratch of the
    sliding-window launches (True) and of the global ones (False), built on first use and shared by every row count's
    ``LayerRun``."""
    from sgl_amd_mono.ergo.gfx950 import global_segment as glob
    from sgl_amd_mono.ergo.gfx950 import moe_stream as em
    from sgl_amd_mono.ergo.gfx950 import swa_segment as seg
    from sgl_amd_mono.ergo.gfx950 import sync as sy

    key = (str(device), swa_launches, global_launches)
    if key not in _STATES:
        _STATES[key] = (
            seg.SegState(device, launches_per_step=swa_launches, deadline_s=DEADLINE_S, entry_deadline_s=DEADLINE_S)
            if swa_launches
            else None,
            glob.GlobalState(
                device, launches_per_step=global_launches, deadline_s=DEADLINE_S, entry_deadline_s=DEADLINE_S
            )
            if global_launches
            else None,
            {swa: sy.alloc_uncached(em.scratch_offsets(em.MAX_ROWS)["total"]) for swa in (True, False)},
        )
    return _STATES[key]


_ARS = {}


def ar_stages(device: torch.device):
    """The device's ``ArStages`` (ar-glue's in-launch all-reduces over the attention TP group, built on first use, on
    every rank together) when the group's ranks are real processes, else None (one GPU standing in for a rank)."""
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().attn_tp_group
    if group.world_size == 1 or dist.get_world_size() < group.world_size:
        return None
    key = str(device)
    if key not in _ARS:
        from sgl_amd_mono.ergo.gfx950.ar_stages import ArStages

        _ARS[key] = ArStages(group.cpu_group, group.rank_in_group, device)
    return _ARS[key]


class ShardAccept:
    """The DSpark fused sampling accept of a target verify of 1 to 8 requests on this rank's vocabulary shard of
    the logits (``sgl_amd_mono.ergo.gfx950.accept``: one launch a rank, the same bits as the fused accept on the
    gathered logits): the model's LM head output is not gathered at those widths (``ROWS``). Built on every rank of
    the TP group together (peer memory), before any graph is captured."""

    ROWS = 56

    def __init__(self, vocab: int, device: torch.device):
        from sgl_amd_mono.ergo.gfx950.accept import AcceptExchange

        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().tp_group
        self.vocab, self.device = vocab, device
        self.exchange = AcceptExchange(vocab, device, group.cpu_group, group.rank_in_group)

    def __call__(self, **kw):
        from sgl_amd_mono.ergo.gfx950.accept import sharded_sampling_accept

        return sharded_sampling_accept(exchange=self.exchange, **kw)

    def warm(self, *, slots: int, draft_vocab: int, draft_dtype: torch.dtype, simulated_correct_len) -> None:
        """Every variant the launch takes (top-p and grammar mask on and off, with the server's simulated length
        buffer or none), built on one request of zero logits with fixed draws; every rank calls it together."""
        from sgl_amd_mono.ergo.gfx950.accept import WORLD

        dev = self.device
        one = torch.ones((1,), dtype=torch.float32, device=dev)
        draft = torch.zeros((1, slots - 1, draft_vocab), dtype=draft_dtype, device=dev)
        sim = simulated_correct_len is not None
        uniforms = torch.full((1, slots + int(sim)), 0.5, device=dev)
        candidates = torch.zeros((1, slots), dtype=torch.int64, device=dev)
        mask = torch.full((slots, -(-self.vocab // 32)), -1, dtype=torch.int32, device=dev)
        for top_p in (True, False):
            for masked in (True, False):
                self(
                    candidates=candidates,
                    target_logits=torch.zeros((slots, self.vocab // WORLD), dtype=torch.float32, device=dev),
                    temperatures=one,
                    top_ps=one * 0.99 if top_p else None,
                    draft_logits=draft,
                    draft_temperatures=one,
                    grammar_mask=mask if masked else None,
                    simulated_correct_len=simulated_correct_len,
                    uniforms=uniforms,
                )


def shard_accept_supported(vocab: int, lm_head) -> bool:
    """Whether ``ShardAccept`` serves this model: gfx950, TP 4 without DP attention or a DP LM head, the
    vocabulary in whole 4096-column chunks a rank and no padding in the LM head's shards."""
    from sgl_amd_mono.ergo.gfx950.accept import CHUNK, WORLD

    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils import is_gfx95_supported, is_hip

    par = get_parallel()
    return (
        is_hip()
        and is_gfx95_supported()
        and par.tp_size == WORLD
        and par.attn_tp_size == WORLD
        and not par.enable_dp_lm_head
        and vocab % (WORLD * CHUNK) == 0
        and lm_head.shard_indices.num_added_elements_padded == 0
    )


_RUNS = {}


def layer_run(blocks, rows: int, device: torch.device) -> Optional[LayerRun]:
    """The window's ``LayerRun`` at ``rows`` (built on first use, before any graph is captured), or None when no block
    of the window is launched or the KV pool is not FP8 E4M3 on the Triton backend (the launches read and store it)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_server_args

    key = (rows, str(device))
    if key not in _RUNS:
        fp8 = str(get_server_args().kv_cache_dtype).startswith("fp8_e4m3")
        ok = fp8 and hasattr(get_attn_backend(), "segment_inputs") and any(launches(b) for b in blocks)
        _RUNS[key] = LayerRun(blocks, rows, device) if ok else None
    return _RUNS[key]
