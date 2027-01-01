"""gfx1250 GPT-OSS W4A8 MoE behind MORI EP: MORI dispatch -> W4A8 experts ->
MORI combine equals the a2a-none expert-parallel path on the same inputs.

Two ranks, expert parallel 2 (gpt-oss: 128 experts, top-4, hidden 2880,
intermediate 2880), synthetic MXFP4 experts as in
test/registered/amd/test_gpt_oss_w4a8_flydsl_moe_gfx1250.py.

- Reference (a2a none, the production EP path): every rank runs
  ``QuarkW4A8MXFp4MoE.apply_weights`` on ALL tokens from the router logits
  (its expert map drops the other rank's experts), then the partial outputs
  are all-reduced.
- MORI: each rank owns a shard of the tokens, routes it (top-4 of the logits,
  softmax over them: what the a2a-none path computes), dispatches it with a
  MORI EPv1 IntraNode BF16 op configured as sglang's ``init_mori_op`` does,
  runs ``apply_weights`` on the ``MoriEPNormalDispatchOutput`` and combines.

Covered here: the scheme's MORI branch on a real MORI EPv1 IntraNode op, the
configuration the scheme accepts (EPv1, deepep mode normal, BF16 both ways;
SGLang falls back to EPv1 for GptOss unless SGLANG_MORI_EP_V2 is forced, and
the scheme refuses EPv2, low latency, SDMA and non-BF16 wire dtypes at load).
Not covered: MoriEPDispatcher itself and SGLang's TopK (the server gates
exercise those).

Cases: uneven shards (incl. an empty one and a single token), a rank that
receives no row, tokens whose experts all sit on one rank, the dispatcher's
logical receive cap (SGLANG_MORI_RECV_BOUND) incl. near MORI's per-rank limit,
and a CUDA graph capturing dispatch -> experts -> combine replayed on new
inputs (one replay with a rank receiving no row). Pass: every row within a
relative error of 1e-2 and every shard within 2e-3 (rel. L2); bitwise equality
is reported.

Run (2 GPUs):
    MORI_DISABLE_TOPO=1 HIP_VISIBLE_DEVICES=<gpu0>,<gpu1> \
        torchrun --nproc-per-node 2 test/manual/ep/test_gpt_oss_w4a8_mori_gfx1250.py
"""

import os
import sys
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

_HIDDEN = 2880
_INTER = 2880
_NUM_EXPERTS = 128
_TOP_K = 4
_EP = 2
_LOCAL = _NUM_EXPERTS // _EP
_ALPHA = 1.702
_LIMIT = 7.0
_A13_SCALE = 7.0 / 448
_A2_SCALE = 56.0 / 448
_MAX_TOKENS_PER_RANK = 4096


def _log(rank, *a):
    print(f"[rank {rank}]", *a, flush=True)


def _make_layer(rank, gen_seed=0):
    from sglang.srt.layers.moe.fused_moe_triton import aiter_mxfp4_w4a8_moe as moe
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.utils import DeepEPMode, MoeA2ABackend
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a8_mxfp4_moe
    from sglang.srt.runtime_context import get_flags

    gen = torch.Generator(device="cuda").manual_seed(gen_seed)

    def fp4(*shape):
        return torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.uint8)

    def e8m0(*shape):
        return torch.randint(120, 123, shape, generator=gen, device="cuda", dtype=torch.uint8)

    def randn(*shape):
        return torch.randn(shape, generator=gen, device="cuda")

    # The global experts, identical on both ranks; each rank keeps its slice.
    full = dict(
        w13_weight=fp4(_NUM_EXPERTS, 2 * _INTER, _HIDDEN // 2),
        w13_weight_scale=e8m0(_NUM_EXPERTS, 2 * _INTER, _HIDDEN // 32),
        w13_weight_bias=randn(_NUM_EXPERTS, 2 * _INTER),
        w2_weight=fp4(_NUM_EXPERTS, _HIDDEN, _INTER // 2),
        w2_weight_scale=e8m0(_NUM_EXPERTS, _HIDDEN, _INTER // 32),
        w2_weight_bias=2 * randn(_NUM_EXPERTS, _HIDDEN),
    )
    sl = slice(rank * _LOCAL, (rank + 1) * _LOCAL)

    scheme = quark_w4a8_mxfp4_moe.QuarkW4A8MXFp4MoE(
        weight_config=dict(
            dtype="fp4", qscheme="per_group", group_size=32, is_dynamic=False, scale_format="e8m0"
        ),
        input_config=dict(dtype="fp8_e4m3", qscheme="per_tensor", is_dynamic=False),
    )
    layer = torch.nn.Module()
    # What FusedMoE sets before process_weights_after_loading under EP 2.
    layer.moe_ep_size = _EP
    layer.num_experts = _NUM_EXPERTS
    layer._expert_storage_rank = rank
    layer.num_fused_shared_experts = 0
    with torch.device("cuda"):
        scheme.create_weights(
            layer,
            num_experts=_LOCAL,
            hidden_size=_HIDDEN,
            intermediate_size_per_partition=_INTER,
            params_dtype=torch.bfloat16,
            with_bias=True,
        )
    for name, value in full.items():
        getattr(layer, name).data.copy_(value[sl])
    layer.w13_input_scale.data.fill_(_A13_SCALE)
    layer.w2_input_scale.data.fill_(_A2_SCALE)

    # A MORI layer: process_weights_after_loading must settle BF16 wire dtypes.
    calls = []
    layer.dispatcher = SimpleNamespace(set_quant_config=calls.append)
    # What the server's moe_hook resolves for GptOss + --moe-a2a-backend mori.
    flags = get_flags().moe
    saved = flags.a2a_backend, flags.deepep_mode
    flags.a2a_backend, flags.deepep_mode = MoeA2ABackend.MORI, DeepEPMode.NORMAL
    envs.SGLANG_MORI_EP_V2.set(False)
    try:
        scheme.process_weights_after_loading(layer)
        # The load-time refusals of unvalidated MORI configurations.
        for name, value in (
            ("SGLANG_MORI_COMBINE_DTYPE", "fp8"),
            ("SGLANG_MORI_DISPATCH_DTYPE", "mxfp8"),
            ("SGLANG_MORI_EP_V2", True),
            ("MORI_ENABLE_SDMA", "1"),
            ("deepep_mode", DeepEPMode.LOW_LATENCY),
        ):
            if name == "MORI_ENABLE_SDMA":
                ctx = mock.patch.dict(os.environ, {name: value})
            elif name == "deepep_mode":
                ctx = mock.patch.object(flags, "deepep_mode", value)
            else:
                ctx = getattr(envs, name).override(value)
            with ctx:
                try:
                    scheme._check_mori_config(layer)
                except NotImplementedError:
                    continue
            raise AssertionError(f"{name}={value} was accepted")
    finally:
        flags.a2a_backend, flags.deepep_mode = saved
    assert calls == [{}], f"set_quant_config calls: {calls}"
    assert scheme.ep_expert_map is not None and scheme.flydsl_weights is None
    scheme.create_moe_runner(
        layer, MoeRunnerConfig(activation="swiglu", gemm1_alpha=_ALPHA, gemm1_clamp_limit=_LIMIT)
    )
    return scheme, layer, moe


def _route(logits):
    vals, ids = torch.topk(logits, _TOP_K, dim=-1)
    return torch.softmax(vals.float(), dim=-1).contiguous(), ids.to(torch.int32).contiguous()


def _init_mori(rank, world):
    import mori

    cpu_group = dist.new_group(backend="gloo")
    torch._C._distributed_c10d._register_process_group("mori", cpu_group)
    mori.shmem.shmem_torch_process_group_init("mori")
    cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    # As sglang's init_mori_op for EpMode.INTRA_NODE, BF16 dispatch and combine.
    cfg = mori.ops.EpDispatchCombineConfig(
        data_type=torch.bfloat16,
        rank=rank,
        world_size=world,
        hidden_dim=_HIDDEN,
        scale_dim=0,
        scale_type_size=torch.float32.itemsize,
        max_token_type_size=torch.bfloat16.itemsize,
        max_num_inp_token_per_rank=_MAX_TOKENS_PER_RANK,
        num_experts_per_rank=_LOCAL,
        num_experts_per_token=_TOP_K,
        warp_num_per_block=16,
        block_num=min(80, cu),
        max_total_recv_tokens=0,
        use_external_inp_buf=True,
        kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
        gpu_per_node=world,
        rdma_block_num=0,
        num_qp_per_pe=2,
        quant_type="none",
    )
    return mori.ops.EpDispatchCombineOp(cfg)


def _mori_moe(op, scheme, layer, x, weights, ids, recv_cap):
    from sglang.srt.layers.moe.token_dispatcher.moriep import (
        MoriEPNormalCombineInput,
        MoriEPNormalDispatchOutput,
    )

    recv_x, recv_w, recv_s, recv_ids, total = op.dispatch(x, weights, None, ids)
    # Combine zeroes MORI's received-row counter: keep this dispatch's count.
    n_recv = total.clone()
    d = MoriEPNormalDispatchOutput(
        hidden_states=recv_x,
        hidden_states_scale=recv_s,
        topk_ids=recv_ids,
        topk_weights=recv_w,
        num_recv_tokens_per_expert=total,
        origin_topk_ids=ids,
        origin_topk_weights=weights,
        out_dtype=torch.bfloat16,
        recv_cap=recv_cap,
    )
    c = scheme.apply_weights(layer, d)
    assert isinstance(c, MoriEPNormalCombineInput), type(c)
    assert c.topk_ids is ids and c.topk_weights is weights
    out = op.combine(c.hidden_states, None, c.topk_ids)[0]
    return out[: x.shape[0]], n_recv


def _round_recv(rows):
    # sglang's round_logical_recv_rows(bound, pow2_buckets=False).
    return max(32, -(-rows // 32) * 32)


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == _EP
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    scheme, layer, _ = _make_layer(rank)
    op = _init_mori(rank, world)
    gen = torch.Generator(device="cuda").manual_seed(1)

    def inputs(n_total, one_rank_experts=False, expert_rank=None):
        x = torch.randn(n_total, _HIDDEN, generator=gen, device="cuda").clamp(-6, 6).bfloat16()
        # Distinct logits: no ties at the 4th/5th expert.
        logits = torch.stack(
            [torch.randperm(_NUM_EXPERTS, generator=gen, device="cuda") for _ in range(n_total)]
        ).float()
        if one_rank_experts:
            # Every other token picks only rank 0's experts, the rest only rank 1's.
            half = torch.arange(n_total, device="cuda") % 2
            logits[half == 0, _LOCAL:] -= 1000
            logits[half == 1, :_LOCAL] -= 1000
        if expert_rank is not None:
            # Every token picks only expert_rank's experts.
            other = slice(0, _LOCAL) if expert_rank == 1 else slice(_LOCAL, None)
            logits[:, other] -= 1000
        logits = (logits * 0.05).bfloat16()
        # Both ranks must hold the same inputs (same seed): check it.
        sums = torch.stack([x.float().sum(), logits.float().sum()])
        both = [torch.empty_like(sums) for _ in range(world)]
        dist.all_gather(both, sums)
        assert torch.equal(both[0], both[1]), "ranks generated different inputs"
        return x, logits

    def reference(x, logits):
        w, ids = _route(logits)
        d = StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(w, ids, logits),
        )
        part = scheme.apply_weights(layer, d).hidden_states
        dist.all_reduce(part)
        return part

    failures = []

    def compare(tag, got, want):
        same = torch.equal(got, want)
        diff = (got.float() - want.float()).abs()
        rel = (diff.norm() / want.float().norm().clamp_min(1e-30)).item() if want.numel() else 0.0
        # Per row too: one wrong gate in one token of thousands stays below the
        # shard's relative L2 bound.
        row_rel = (
            (diff.norm(dim=1) / want.float().norm(dim=1).clamp_min(1e-30)).max().item()
            if want.numel()
            else 0.0
        )
        ok = bool(torch.isfinite(got).all()) and rel < 2e-3 and row_rel < 1e-2
        _log(
            rank,
            f"{tag}: rows={got.shape[0]} bitwise={same} "
            f"max_abs={diff.max().item() if got.numel() else 0:.4g} rel_l2={rel:.3g} "
            f"max_row_rel={row_rel:.3g} "
            f"ref_abs_mean={want.float().abs().mean().item() if want.numel() else 0:.4g} "
            f"{'OK' if ok else 'FAIL'}",
        )
        if not ok:
            failures.append(tag)
        return same

    # (tag, shards, one_rank_experts, expert_rank, use_cap)
    cases = [
        ("decode-ish 8+8", (8, 8), False, None, False),
        ("uneven 1+63", (1, 63), False, None, False),
        ("empty rank 0+40", (0, 40), False, None, False),
        ("rank 0 receives nothing 0+1", (0, 1), False, 1, True),
        ("prefill 1000+977", (1000, 977), False, None, False),
        ("one-rank experts 64+64", (64, 64), True, None, False),
        ("recv cap 300+300", (300, 300), False, None, True),
        ("near-limit cap 4000+4000", (4000, 4000), False, None, True),
        ("full 4096+4096", (4096, 4096), False, None, True),
    ]
    bitwise_all = True
    for tag, shards, one_rank, expert_rank, use_cap in cases:
        n_total = sum(shards)
        x, logits = inputs(n_total, one_rank, expert_rank)
        ref = reference(x, logits)
        lo = sum(shards[:rank])
        sl = slice(lo, lo + shards[rank])
        w, ids = _route(logits[sl])
        cap = _round_recv(n_total) if use_cap else 0
        got, total = _mori_moe(op, scheme, layer, x[sl].contiguous(), w, ids, cap)
        torch.cuda.synchronize()
        # What this rank should have received: tokens with >= 1 local expert.
        owner = _route(logits)[1] // _LOCAL
        expect_recv = int((owner == rank).any(dim=1).sum())
        if int(total.item()) != expect_recv:
            failures.append(f"{tag} recv count")
            _log(rank, f"{tag}: received {int(total.item())} rows, expected {expect_recv}")
        bitwise_all &= compare(tag, got, ref[sl])

    # CUDA graph: capture dispatch -> experts -> combine at a fixed shape,
    # replay on new inputs, compare with the reference on those inputs.
    n = (32, 32)
    lo = sum(n[:rank])
    sl = slice(lo, lo + n[rank])
    x, logits = inputs(sum(n))
    sx = x[sl].clone()
    sw, sids = _route(logits[sl])
    cap = _round_recv(sum(n))
    for _ in range(2):  # warm up JIT and the allocator outside the capture
        _mori_moe(op, scheme, layer, sx, sw, sids, cap)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout, _ = _mori_moe(op, scheme, layer, sx, sw, sids, cap)
    for i in range(4):
        # Replay 3: every token on rank 1's experts, so rank 0 receives no row.
        x, logits = inputs(sum(n), expert_rank=1 if i == 3 else None)
        ref = reference(x, logits)
        w, ids = _route(logits[sl])
        sx.copy_(x[sl])
        sw.copy_(w)
        sids.copy_(ids)
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        bitwise_all &= compare(f"cuda graph replay {i}", gout.clone(), ref[sl])

    flag = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(flag)
    exact = torch.tensor([int(bitwise_all)], device="cuda")
    dist.all_reduce(exact, op=dist.ReduceOp.MIN)
    _log(rank, f"bitwise equal in every case on every rank: {bool(exact.item())}")
    _log(rank, "RESULT", "PASS" if flag.item() == 0 else f"FAIL {failures}")
    dist.barrier()
    sys.stdout.flush()
    os._exit(0 if flag.item() == 0 else 1)


if __name__ == "__main__":
    main()
