"""Inkling2 ROCm prefill sequence parallelism (inkling2_sp_hip): a short convolution run on each rank's window
must give, on the rank's block rows, the full-row path's output bitwise, and after the end-of-step sync every
rank's conv cache must equal the full-row cache bitwise; a following full-row chunk from the synced cache must
match too. Covered: a sequence whose last rows straddle a rank boundary, sequences shorter than the halo (fresh and
continuation chunks), a prefix-cache track snapshot straddling a boundary, padding rows (T % W != 0), the residual
epilogue, and the step captured in a CUDA graph with the PyNccl sync.

TestInkling2SpPrefillLayers runs the real modules on 8 GPUs: an Inkling2CausalLLM with a local layer, a global
layer and a second local layer across a block boundary (MXFP8 experts on AITER), SP against the full-row forward,
eager and replayed from a CUDA graph. At ROCM_QUICK_REDUCE_QUANTIZATION NONE, SP equals bitwise the full-row forward
whose cross-rank sums are rounded as its reduce-scatter rounds them; at INT8 its error (output and conv states) is
within twice that of the full-row path's INT8 quick reduce. At top-k 2 a step of 1025 rows per rank (8200 bytes of
top-k weights and of ids per rank, off the MoE gather's 16-byte atoms) keeps the full-row path and its output, and
1026 rows run SP.

TestInkling2SpMoeGatherRows checks on 2, 4 and 8 GPUs that applies() admits a step exactly when gather_rows can move
the MoE parts of its rows per rank."""

import contextlib
import multiprocessing
import os
import socket
import time
import types
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import quick_rs_ag_hip
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=220, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

HIDDEN, WIDTH, SHARD = 4608, 4, 256
# rows per rank of the layers test: T = 8 * 1126 - 3 = 9005, at least MIN_TOKENS as the SP forward requires
LAYERS_SHARD = 1126
# (conv state stream, layers) the layers test's forward writes: K / V full (global layer 1), K / V local (layers 0
# and 2), ATTN and MLP (every layer)
_WRITTEN = ((0, (1,)), (1, (1,)), (2, (0, 2)), (3, (0, 2)), (4, (0, 1, 2)), (5, (0, 1, 2)))  # fmt: skip
# the layers test's experts, 8 per rank; channels [0, _ROUTING) feed their gate, 8 per expert
_EXPERTS, _ROUTING = 64, 512


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _layout(world, shard=SHARD):
    """(lens, prefix lens, track rows per sequence or None): T = W * shard - 3 rows, so the last block pads."""
    tokens = world * shard - 3
    # seq 0 ends at row shard + 1: its last 3 rows straddle the first rank boundary
    lens = [shard + 2, 2, 1, 2, 100, 1, 2]
    lens.append(tokens - sum(lens))
    prefix = [50, 7, 0, 0, 30, 0, 4, 900]
    track = [None] * len(lens)
    track[0] = [shard - 2, shard - 1, shard]  # straddles the boundary
    start7 = sum(lens[:7])
    track[7] = [start7 + 10, start7 + 11, start7 + 12]
    return lens, prefix, track


class _Nccl:
    """Stands in for the group's PyNccl communicator in eager steps (exact sum)."""

    def change_state(self, enable):
        return contextlib.nullcontext()

    def all_reduce(self, t):
        dist.all_reduce(t)


def _run(rank, world, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        _check(rank, world)
    finally:
        dist.destroy_process_group()


def _check(rank, world):
    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        HIS_PREFIX,
        fused_extend_sconv_metadata,
    )
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip
    from sglang.srt.models.inkling_common.inkling2_sconv import ShortConvolution
    from sglang.srt.models.inkling_common.sconv import SconvType

    dev = torch.device("cuda", rank)
    gloo = dist.new_group(backend="gloo")
    # The server makes the GPU torch's default device; QuickRsAg must still build its IPC handles on the host.
    torch.set_default_device(dev)
    try:
        qr = quick_rs_ag_hip.QuickRsAg(gloo, world * 64 * HIDDEN * 2)
        halo = qr.reduce_scatter(
            torch.ones(world * 64, HIDDEN, dtype=torch.bfloat16), halo_rows=sp_hip.HALO
        )
        block = halo[:64] if rank == 0 else halo[sp_hip.HALO :]
        full = qr.all_gather(block.contiguous(), level=quick_rs_ag_hip.RAW)
        torch.cuda.synchronize()
        assert torch.all(full == world), "RS / AG with the GPU as default device"
        qr.close()
    finally:
        torch.set_default_device(None)

    lens, prefix, track = _layout(world)
    tokens, batch = sum(lens), len(lens)
    slots = torch.arange(3, 3 + 2 * batch, 2, device=dev, dtype=torch.int32)
    track_dst = torch.arange(20, 20 + batch, device=dev, dtype=torch.int64)
    track_mask = torch.tensor([t is not None for t in track], device=dev)
    track_rows = torch.tensor(
        [t if t is not None else [0] * (WIDTH - 1) for t in track],
        device=dev,
        dtype=torch.int64,
    )

    def meta_for(lens_, prefix_):
        qsl, his, pre = fused_extend_sconv_metadata(
            B=batch, T=sum(lens_), cache_indices=slots, his_mode=HIS_PREFIX,
            extend_seq_lens=torch.tensor(lens_, device=dev, dtype=torch.int32),
            his_src=torch.tensor(prefix_, device=dev, dtype=torch.int32),
        )  # fmt: skip
        return types.SimpleNamespace(
            precomputed=pre, query_start_loc=qsl, has_initial_state=his, cache_indices=slots,
            track_conv_indices=track_rows, track_cache_indices=track_dst,
        )  # fmt: skip

    def module(meta, cache):
        m = ShortConvolution(
            HIDDEN, WIDTH, SconvType.MLP, layer_id=0, tp_rank=0, tp_size=1
        ).to(dev)
        g = torch.Generator(device=dev).manual_seed(5)
        m.weight.data.copy_(torch.randn(m.weight.shape, generator=g, device=dev) * 0.3)
        m._conv_state = lambda fb: meta
        m._sconv_cache = lambda: cache
        return m

    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, mamba_track_mask=track_mask
    )
    # the same on every rank: the inputs and caches are replicated
    g = torch.Generator(device=dev).manual_seed(11)
    x = torch.randn(tokens, HIDDEN, device=dev, generator=g).bfloat16()
    attn = torch.randn(tokens, HIDDEN, device=dev, generator=g).bfloat16()
    part = torch.randn(tokens, HIDDEN, device=dev, generator=g)
    cache0 = torch.randn(32, WIDTH - 1, HIDDEN, device=dev, generator=g).bfloat16()
    comms = types.SimpleNamespace(
        world=world, rank=rank, pynccl=_Nccl(), max_tokens=world * SHARD
    )
    failures = []

    def report(name, ok):
        bad = torch.tensor([int(not ok)], device=dev)
        dist.all_reduce(bad)
        if bad.item():
            failures.append(f"{name}: {bad.item()} of {world} ranks")

    for residual in (False, True):
        meta = meta_for(lens, prefix)
        c_ref, c_sp = cache0.clone(), cache0.clone()
        ref = module(meta, c_ref)(
            x, None, fb, residual=(attn, part) if residual else None
        )
        step = sp_hip._build_step(comms, tokens, meta, track_dst, track_mask)
        res = (step.window(attn), step.window(part)) if residual else None
        out = module(meta, c_sp)(step.window(x), None, fb, residual=res, sp=step)
        step.sync_conv_states()
        lo, hi = rank * step.shard, min((rank + 1) * step.shard, tokens)
        report(
            f"{residual=} block output",
            torch.equal(step.block(out)[: hi - lo], ref[lo:hi]),
        )
        report(f"{residual=} synced cache", torch.equal(c_sp, c_ref))
        # the next chunk on the full-row path, from each cache
        lens2 = [4] * batch
        meta2 = meta_for(lens2, [p + n for p, n in zip(prefix, lens)])
        x2 = torch.randn(sum(lens2), HIDDEN, device=dev, generator=g).bfloat16()
        fb2 = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            mamba_track_mask=torch.zeros_like(track_mask),
        )
        meta2.track_conv_indices = None
        report(
            f"{residual=} next chunk",
            torch.equal(
                module(meta2, c_sp)(x2, None, fb2), module(meta2, c_ref)(x2, None, fb2)
            ),
        )

    # one SP conv step and the PyNccl sync captured in a CUDA graph, as the prefill graph captures them
    comms.pynccl = PyNcclCommunicator(group=gloo, device=rank)
    meta = meta_for(lens, prefix)
    c_ref, c_sp = cache0.clone(), cache0.clone()
    ref = module(meta, c_ref)(x, None, fb)
    m_sp = module(meta, c_sp)
    xw = x.clone()

    def sp_step():
        step = sp_hip._build_step(comms, tokens, meta, track_dst, track_mask)
        out = m_sp(step.window(xw), None, fb, sp=step)
        step.sync_conv_states()
        return step, out

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        sp_step()  # JIT and autotune outside the capture
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step, out = sp_step()
    c_sp.copy_(cache0)
    graph.replay()
    torch.cuda.synchronize()
    lo, hi = rank * step.shard, min((rank + 1) * step.shard, tokens)
    report("graph block output", torch.equal(step.block(out)[: hi - lo], ref[lo:hi]))
    report("graph synced cache", torch.equal(c_sp, c_ref))
    _check_step_collectives(rank, world, comms.pynccl, gloo, report)
    assert not failures, failures


def _check_step_collectives(rank, world, pynccl, gloo, report):
    """One step's collective sequence (per layer AG RS AG RS on the layers' QuickRsAg, then the final hidden
    gather) repeated across steps, eager and from one captured graph replayed: every step's calls stay legal and
    the final hidden rows come back exact."""
    from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip

    dev = torch.device("cuda", rank)
    shard, tokens = 64, world * 64 - 1
    comms = types.SimpleNamespace(
        world=world, rank=rank, pynccl=pynccl,
        layers=quick_rs_ag_hip.QuickRsAg(gloo, world * shard * 3 * HIDDEN * 2),
    )  # fmt: skip
    step = sp_hip.SpStep(
        comms=comms, tokens=tokens, shard=shard, offset=0, block_start=0 if rank == 0 else sp_hip.HALO,
        conv={}, query_start_loc=torch.zeros(2, dtype=torch.int32, device=dev),
        slots=torch.zeros(1, dtype=torch.int64, device=dev), owned=torch.ones(1, dtype=torch.bool, device=dev),
        track_rows=None, staged=[],
    )  # fmt: skip
    rows = torch.arange(world * shard, device=dev, dtype=torch.float32)
    hidden = (rows[:, None] + torch.arange(HIDDEN, device=dev)[None] % 7).bfloat16()
    block = hidden[rank * shard : (rank + 1) * shard].contiguous()
    partial = torch.ones(tokens, HIDDEN, device=dev, dtype=torch.bfloat16)

    def one_step():
        for _ in range(2):  # two layers
            step.gather(block[None])
            step.reduce_scatter(partial)
            step.gather_rows(block, block[:, :256].contiguous())
            step.reduce_scatter(partial)
        return step.gather_hidden(block)

    for i in range(2):
        report(f"eager step {i} final hidden", torch.equal(one_step(), hidden[:tokens]))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        out = one_step()
    torch.cuda.current_stream().wait_stream(side)
    for i in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        report(f"replay {i} final hidden", torch.equal(out, hidden[:tokens]))
    report("eager step after replays", torch.equal(one_step(), hidden[:tokens]))
    comms.layers.close()


class _LayerBackend:
    """The attention backend of the layers test: relative-bias attention in torch ops over the sequence lengths as
    Python ints (so a CUDA graph can capture it), and the conv state of every layer and stream."""

    prefill_attention_backend_str = "triton"
    decode_attention_backend_str = "triton"
    plans_padded_extend_rows = False

    def __init__(self, lens, meta, pools):
        self.lens, self.meta, self.pools = lens, meta, pools

    def conv_state_metadata(self, layer_id, forward_batch):
        return self.meta

    def sconv_state(self, layer_id, stream):
        return self.pools[stream][layer_id]

    def forward(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, rel_bias=None, **kwargs
    ):
        outputs, lses, start = [], [], 0
        for tokens in self.lens:
            rows, start = slice(start, start + tokens), start + tokens
            positions = torch.arange(tokens, device=q.device)
            distance = positions[:, None] - positions[None]
            masked = distance < 0
            if layer.sliding_window_size > 0:
                masked |= distance > layer.sliding_window_size
            scores = torch.einsum("ihd,jd->hij", q[rows].float(), k[rows, 0].float())
            bias = rel_bias[rows].float().transpose(0, 1)  # (heads, tokens, distances)
            index = distance.clamp(0, bias.shape[-1] - 1).expand_as(scores)
            scores += bias.gather(2, index)
            scores = (scores * layer.scaling).masked_fill(masked, float("-inf"))
            lses.append(scores.logsumexp(-1).T)  # gate_sink reads lse[row, head]
            outputs.append(
                torch.einsum("hij,jd->ihd", scores.softmax(-1), v[rows, 0].float())
            )
        return torch.cat(outputs).to(q.dtype), torch.cat(lses)


def _init_layers(model, rank, world, dev):
    """Random weights: replicated parameters are the same on every rank, sharded ones are the rank's own. Each output
    channel of wo_ud and of every expert's w2 belongs to one rank (zero on the others), so every cross-rank sum is
    one value plus zeros and rounds the same on both paths. Channels [0, _ROUTING) are written only by the inputs, so
    rounding cannot change the routing."""
    shared = torch.Generator(device=dev).manual_seed(3)
    own = torch.Generator(device=dev).manual_seed(100 + rank)
    channels = torch.arange(HIDDEN, device=dev)
    unowned = (channels < _ROUTING) | (channels % world != rank)

    def randn(shape, generator, scale=1.0):
        return torch.randn(shape, generator=generator, device=dev) * scale

    def randint(low, high, shape):
        return torch.randint(low, high, shape, generator=own, device=dev)

    for name, p in model.named_parameters():
        module, _, leaf = name.rpartition(".")
        shape = p.shape
        if name.startswith(("embed_tokens.", "lm_head.")):
            value = torch.zeros(shape, device=dev)
        elif name.startswith("attn_res."):
            value = randn(shape, shared, 0.25)
        elif (module.endswith("norm") and leaf == "weight") or (
            module.endswith("l2_clip") and leaf == "scale"
        ):
            value = torch.ones(shape, device=dev)
        elif name.endswith(".kvqr.weight"):
            value = randn(shape, own, 2 * HIDDEN**-0.5)
        elif name.endswith(".wo_ud.weight"):
            value = randn(shape, own, 0.05)
            value[unowned] = 0
        elif name.endswith(".rel_logits_proj.proj"):
            value = randn(shape, shared, 0.1)
        elif ".k_sconv." in name or ".v_sconv." in name:
            value = randn(shape, own, 0.3 * (HIDDEN**-0.5 if "proj" in leaf else 1))
        elif module.endswith(("attn_sconv", "mlp_sconv")) and leaf == "weight":
            value = randn(shape, shared, 0.3)
        elif name.endswith(".gate.weight"):
            value = torch.zeros(shape, device=dev)
            per_expert = _ROUTING // _EXPERTS
            value[:, :_ROUTING] = torch.eye(_EXPERTS, device=dev).repeat_interleave(per_expert, 1) / per_expert  # fmt: skip
        elif name.endswith(".gate.bias"):
            value = torch.zeros(shape, device=dev)
        elif ".mlp.experts." in name:
            # MXFP8: e4m3 weights and their ue8m0 block scales
            kind, _, field = leaf.partition("_")
            if field == "weight":
                value = randn(shape, own, 8.0)
                if kind == "w2":
                    value[:, unowned] = 0
            elif field == "scale":
                value = randint(119, 121, shape) if kind == "w13" else randint(116, 118, shape)  # fmt: skip
            else:
                raise ValueError(f"unexpected expert parameter {name}")
        else:
            raise ValueError(f"unexpected parameter {name} {tuple(shape)} {p.dtype}")
        p.data.copy_(value.to(p.dtype))


def _layers_model(rank, world, dev, top_k=8):
    """An Inkling2CausalLLM of a local, a global and a second local layer across a block boundary, MXFP8 experts,
    random weights. Not NVFP4: identical calls of AITER's fused MoE for it can differ in a few rows (seen on AITER
    09497204a), and test_inkling2_rocm.py covers its pre-quantized input."""
    from sglang.srt.configs.inkling2 import Inkling2ModelConfig
    from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling2 import Inkling2CausalLLM
    from sglang.test.inkling2_test_utils import precision_group

    def names(*layers):
        return [f"model.llm.layers.{i}.mlp.experts.{w}_weight" for i in layers for w in ("w13", "w2")]  # fmt: skip

    config = Inkling2ModelConfig(
        num_hidden_layers=3, n_layers_per_attn_res_block=2, local_layer_ids=[0, 2], n_routed_experts=_EXPERTS,
        num_experts_per_tok=top_k, vocab_size=64, padded_vocab_size=64, unpadded_vocab_size=64,
    )  # fmt: skip
    groups = [precision_group("mxfp8", names(0, 1, 2))]
    quant = Inkling2QuantConfig({"model": {"parameter_groups": groups}})
    with torch.device(dev), set_default_torch_dtype(torch.bfloat16):
        model = Inkling2CausalLLM(config, quant, prefix="llm")
    _init_layers(model, rank, world, dev)
    return model


def _run_layers(rank, world, port, check=None):
    from sglang.srt.distributed import parallel_state
    from sglang.test.test_utils import publish_build_topology

    torch.cuda.set_device(rank)
    parallel_state.init_distributed_environment(
        world, rank, f"tcp://127.0.0.1:{port}", local_rank=rank, backend="nccl"
    )
    publish_build_topology(
        world_rank=rank, tp_size=world, ep_size=world, chunked_prefill_size=16384
    )
    parallel_state.initialize_model_parallel(backend="nccl")
    try:
        with torch.no_grad():
            (check or _check_layers)(rank, world)
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def _layers_setup(rank, world, shard=LAYERS_SHARD, top_k=8):
    """The layers test's model and one extend step of _layout: run() resets the conv states and returns the
    forward's output and the written conv states."""
    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        HIS_PREFIX,
        fused_extend_sconv_metadata,
    )
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        set_forward_context,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    dev = torch.device("cuda", rank)
    model = _layers_model(rank, world, dev, top_k)
    for layer in model.layers:  # as post_load_weights
        layer.mlp.experts.swizzle_nvfp4_scales()
        layer.mlp.experts.prepare_mxfp8_cutlass_scales()
        layer.mlp.experts.prepare_mega_moe()
        layer.mlp.experts.prepare_routed_exchange()
    model.attn_res.scale_queries()
    assert model.sp_prefill, "SP is not wanted on this setup"
    assert all(layer.mlp.experts.aiter_moe is not None for layer in model.layers)

    lens, prefix, track = _layout(world, shard)
    tokens, batch = sum(lens), len(lens)
    slots = torch.arange(3, 3 + 2 * batch, 2, device=dev, dtype=torch.int32)
    track_dst = torch.arange(20, 20 + batch, device=dev, dtype=torch.int64)
    track_mask = torch.tensor([t is not None for t in track], device=dev)
    track_rows = torch.tensor([t if t is not None else [0] * (WIDTH - 1) for t in track], device=dev, dtype=torch.int64)  # fmt: skip
    qsl, his, pre = fused_extend_sconv_metadata(
        B=batch, T=tokens, cache_indices=slots, his_mode=HIS_PREFIX,
        extend_seq_lens=torch.tensor(lens, device=dev, dtype=torch.int32),
        his_src=torch.tensor(prefix, device=dev, dtype=torch.int32),
    )  # fmt: skip
    meta = types.SimpleNamespace(
        precomputed=pre, query_start_loc=qsl, has_initial_state=his, cache_indices=slots,
        track_conv_indices=track_rows, track_cache_indices=track_dst,
    )  # fmt: skip
    positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefix, lens)]).to(
        dev
    )

    # the same inputs and ATTN / MLP conv states on every rank; K / V conv states are sharded
    g = torch.Generator(device=dev).manual_seed(11)
    own = torch.Generator(device=dev).manual_seed(200 + rank)
    x = torch.randn(tokens, HIDDEN, device=dev, generator=g) * 0.5
    # eight of the experts per token: +4 on the gate's eight channels of each
    chosen = torch.rand(tokens, _EXPERTS, device=dev, generator=g).topk(8).indices
    boost = torch.zeros(tokens, _EXPERTS, device=dev).scatter_(1, chosen, 4.0)
    x[:, :_ROUTING] += boost.repeat_interleave(_ROUTING // _EXPERTS, dim=1)
    x = x.bfloat16()
    pools0 = {}
    for stream in range(6):
        hidden, generator = (HIDDEN, g) if stream >= 4 else (128, own)
        state = torch.randn(3, 32, WIDTH - 1, hidden, device=dev, generator=generator)
        if stream >= 4:
            state[..., :_ROUTING] = 0
        pools0[stream] = state.bfloat16()
    pools = {stream: state.clone() for stream, state in pools0.items()}
    fb = types.SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        mamba_track_mask=track_mask,
        global_num_token_non_padded_cpu=None,
    )
    set_forward_context(ForwardContext(attn_backend=_LayerBackend(lens, meta, pools)))
    written = torch.cat([slots.long(), track_dst[track_mask]])

    def forward():
        return model(None, positions, fb, input_embeds=x)

    def reset():
        for stream, state in pools.items():
            state.copy_(pools0[stream])

    def results(out):
        """[output, written conv states...]"""
        return [out.clone()] + [
            pools[stream][layer][written]
            for stream, layers in _WRITTEN
            for layer in layers
        ]

    def run():
        reset()
        return results(forward())

    return types.SimpleNamespace(
        model=model,
        fb=fb,
        tokens=tokens,
        forward=forward,
        reset=reset,
        results=results,
        run=run,
    )


def _check_layers(rank, world, shard=LAYERS_SHARD, top_k=8):
    """The SP forward of the model, eager and replayed from a CUDA graph, against a reference full-row forward: output
    and written conv states. The reference takes every cross-rank sum in fp32. At NONE it rounds each sum as SP's
    reduce-scatter does (fp16 of x / 16, so magnitudes below about 1e-4 lose bits) and SP must equal it bitwise; the
    full-row path itself equals the unrounded sums bitwise (checked first). At INT8 the reference passes the attention
    input through SP's FP8 rows, and SP's error against it (of the output, and of the worst conv state) is within twice
    the error of the full-row path."""
    from sglang.kernels.ops.quantization import inkling2_fp8_rows
    from sglang.srt.models import inkling2_hip
    from sglang.srt.models.inkling_common.inkling2_attn import AttentionSources
    from sglang.srt.runtime_context import get_parallel

    level = os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"]
    step = _layers_setup(rank, world, shard, top_k)
    model, fb, tokens = step.model, step.fb, step.tokens
    forward, reset, results, run = step.forward, step.reset, step.results, step.run
    dev = torch.device("cuda", rank)

    group = get_parallel().attn_tp_group
    groups = {id(g): g for g in (group, get_parallel().moe_ep_group)}.values()

    @contextlib.contextmanager
    def exact_sums(rounded=False):
        for g_ in groups:

            def all_reduce(t, device_group=g_.device_group):
                total = t.float().contiguous()
                dist.all_reduce(total, group=device_group)
                if rounded:  # as SP's reduce-scatter carries the values at level FP
                    total = (total.to(torch.bfloat16).float() / 16).half().float() * 16
                return total.to(t.dtype)

            g_.all_reduce = all_reduce
        try:
            yield
        finally:
            for g_ in groups:
                del g_.all_reduce

    def fp8_attention_input(layer, state, attention_input=inkling2_hip.attention_input):
        def fp8(t):
            packed = inkling2_fp8_rows.quantize_rows(t.contiguous())
            return inkling2_fp8_rows.dequantize_rows(packed, HIDDEN)

        out = attention_input(layer, state)
        if isinstance(out, torch.Tensor):
            return fp8(out)
        return AttentionSources(*map(fp8, out))

    def error(got, reference):
        """Relative L2 errors (of the output, of the worst conv state), the worst rank's: 0 only where bitwise equal."""
        errors = torch.stack(
            [(a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30) for a, b in zip(got, reference)]
        )  # fmt: skip
        errors = torch.stack([errors[0], errors[1:].max()])
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        return errors

    model.sp_prefill = False
    full = run()
    with exact_sums():
        exact = run()
    full_error = error(full, exact)
    if level == "INT8":
        rows = torch.empty(tokens, HIDDEN, device=dev, dtype=torch.bfloat16)
        assert group.qr_comm is not None and group.qr_comm.should_quick_allreduce(rows)
        with (
            exact_sums(),
            patch.object(inkling2_hip, "attention_input", fp8_attention_input),
        ):
            reference = run()
        # SP quantizes each sum once, the full-row path's quick reduce twice
        bound = 2 * full_error
    else:
        assert not full_error.any(), (
            f"the full-row path is not exact: {full_error.tolist()}"
        )
        with exact_sums(rounded=True):
            reference = run()
        bound = torch.zeros_like(full_error)

    model.sp_prefill = True
    assert model._sp_applies(fb, tokens)
    sp = run()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()  # JIT and autotune outside the capture
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward()
    reset()
    graph.replay()
    torch.cuda.synchronize()
    sp_graph = results(out)

    errors = {"eager": error(sp, reference), "graph": error(sp_graph, reference)}
    if rank == 0:
        for name, e in [("full-row vs exact", full_error), *errors.items()]:
            print(
                f"{level} {name}: output {e[0]:.2e}, conv states {e[1]:.2e}", flush=True
            )
    failures = [
        f"{name}: {e.tolist()} > {bound.tolist()}"
        for name, e in errors.items()
        if not torch.all(e <= bound)
    ]
    assert not failures, failures


def _check_top2_rows(rank, world):
    """Top-k 2: 1025 rows per rank give 8200 bytes of FP32 top-k weights and of INT32 ids per rank, which the MoE
    gather cannot move, so that step keeps the full-row path: the forward with SP on equals the one with SP off
    bitwise (output and written conv states). 1026 rows run SP and pass _check_layers."""
    step = _layers_setup(rank, world, shard=1025, top_k=2)
    step.model.sp_prefill = False
    full = step.run()
    step.model.sp_prefill = True
    got = step.run()
    assert not step.model._sp_applies(step.fb, step.tokens)
    differ = [i for i, (a, b) in enumerate(zip(got, full)) if not torch.equal(a, b)]
    assert not differ, f"rank {rank}: results {differ} differ from the full-row path"
    _check_layers(rank, world, shard=1026, top_k=2)


def _run_top2_rows(rank, world, port):
    _run_layers(rank, world, port, check=_check_top2_rows)


def _run_moe_rows(rank, world, port):
    """sp_moe's gathered parts (MXFP4 input, e8m0 scales, FP32 top-k weights, INT32 top-k ids) at top-k 2 and 8, on
    an odd and an even row count per rank just above MIN_TOKENS: SpStep.gather_rows moves exactly the steps applies()
    admits, and refuses the others before launching."""
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        dev = torch.device("cuda", rank)
        g = torch.Generator(device=dev).manual_seed(300 + rank)
        odd = sp_hip.MIN_TOKENS // world + 1
        row_bytes = HIDDEN // 2 + HIDDEN // 32 + 2 * 4 * 8
        layers = quick_rs_ag_hip.QuickRsAg(
            dist.new_group(backend="gloo"), world * (odd + 1) * row_bytes
        )
        fb = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        for top_k in (2, 8):
            sp_comms = types.SimpleNamespace(
                world=world, max_tokens=world * (odd + 1), rows_multiple=sp_hip._moe_rows_multiple(HIDDEN, top_k),
            )  # fmt: skip
            for shard in (odd, odd + 1):
                tokens = world * shard - 1
                with patch.object(sp_hip, "_COMMS", sp_comms):
                    admitted = sp_hip.applies(fb, tokens)
                parts = (
                    torch.randint(0, 256, (shard, HIDDEN // 2), generator=g, device=dev, dtype=torch.uint8),
                    torch.randint(0, 256, (shard, HIDDEN // 32), generator=g, device=dev, dtype=torch.uint8),
                    torch.rand((shard, top_k), generator=g, device=dev),
                    torch.randint(0, _EXPERTS, (shard, top_k), generator=g, device=dev, dtype=torch.int32),
                )  # fmt: skip
                step = sp_hip.SpStep(
                    comms=types.SimpleNamespace(layers=layers), tokens=tokens, shard=shard, offset=0, block_start=0,
                    conv={}, query_start_loc=torch.zeros(2, dtype=torch.int32, device=dev),
                    slots=torch.zeros(1, dtype=torch.int64, device=dev),
                    owned=torch.ones(1, dtype=torch.bool, device=dev), track_rows=None, staged=[],
                )  # fmt: skip
                try:
                    got = step.gather_rows(*parts)
                except RuntimeError as e:
                    assert not admitted and "multiple of 16 bytes" in str(e), (top_k, shard, admitted, e)  # fmt: skip
                    continue
                assert admitted, (
                    f"top-k {top_k}, {shard} rows: moved, but applies() refused"
                )
                for part, full in zip(parts, got):
                    want = part.new_empty((world * shard, *part.shape[1:]))
                    dist.all_gather_into_tensor(want, part)
                    assert torch.equal(full, want[:tokens]), (top_k, shard)
                # the next gather_rows must follow a reduce-scatter
                layers.reduce_scatter(torch.ones(world * 64, 256, dtype=torch.bfloat16, device=dev))  # fmt: skip
        layers.close()
    finally:
        dist.destroy_process_group()


def _spawn(test_case, world, target=_run):
    port = _get_open_port()
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=target, args=(rank, world, port))
        for rank in range(world)
    ]
    for process in processes:
        process.start()
    deadline = time.monotonic() + 600
    for process in processes:
        process.join(max(0, deadline - time.monotonic()))
    if any(process.is_alive() for process in processes):
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join()
        test_case.fail(f"world size {world} timed out")
    for rank, process in enumerate(processes):
        test_case.assertEqual(
            process.exitcode, 0, f"world size {world}: rank {rank} failed"
        )


class TestInkling2SpPrefillConv(CustomTestCase):
    def _world(self, world):
        if not quick_rs_ag_hip.supported(world) or torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} gfx94x / gfx95x GPUs")
        _spawn(self, world)

    def test_world_size_2(self):
        self._world(2)

    def test_world_size_4(self):
        self._world(4)

    def test_world_size_8(self):
        self._world(8)


class TestInkling2SpPrefillLayers(CustomTestCase):
    def _level(self, level, target=_run_layers):
        if not (is_gfx95_supported() and torch.cuda.device_count() >= 8):
            self.skipTest("needs 8 gfx95x GPUs")
        # AITER_FLYDSL_FORCE_REDUCE: AITER's stage 2 sums a token's experts in top-k order (by default atomically, in
        # an order that can differ from run to run)
        env = {
            "ROCM_QUICK_REDUCE_QUANTIZATION": level,
            "SGLANG_USE_AITER": "1",
            "AITER_FLYDSL_FORCE_REDUCE": "1",
        }
        with patch.dict(os.environ, env):
            _spawn(self, 8, target=target)

    def test_quick_reduce_none(self):
        self._level("NONE")

    def test_quick_reduce_int8(self):
        self._level("INT8")

    def test_top_k_2_odd_rows_per_rank(self):
        self._level("NONE", target=_run_top2_rows)


class TestInkling2SpMoeGatherRows(CustomTestCase):
    def _world(self, world):
        if not quick_rs_ag_hip.supported(world) or torch.cuda.device_count() < world:
            self.skipTest(f"needs {world} gfx94x / gfx95x GPUs")
        _spawn(self, world, target=_run_moe_rows)

    def test_world_size_2(self):
        self._world(2)

    def test_world_size_4(self):
        self._world(4)

    def test_world_size_8(self):
        self._world(8)


if __name__ == "__main__":
    unittest.main()
