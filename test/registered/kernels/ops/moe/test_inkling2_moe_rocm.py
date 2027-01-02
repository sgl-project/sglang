"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the ROCm kernels and dispatch Inkling2 runs on MI35x
register_amd_ci(est_time=80, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)

E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def _rel(a, b):
    return (
        (a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)
    ).item()


def _dequant(w, s):
    if w.dtype == torch.uint8:
        lut = torch.tensor(
            E2M1 + [-v for v in E2M1], device=w.device, dtype=torch.float64
        )
        v = torch.stack([lut[(w & 0xF).long()], lut[(w >> 4).long()]], -1).flatten(-2)
        return v * s.double().repeat_interleave(16, -1)
    return w.double() * torch.exp2(s.double() - 127).repeat_interleave(32, -1)


def _sum_splits(partials, dtype):
    """expert_gemm's split-K slabs added in split order, as its consumers sum them."""
    total = partials[0].float()
    for part in partials[1:]:
        total = total + part
    return total.to(dtype)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "tokens,nexp,num_experts,n,k",
    [
        (1, 16, 64, 512, 1024),
        (13, 16, 64, 512, 1024),
        (300, 16, 64, 512, 1024),
        (512, 48, 384, 512, 1024),
        # Inkling-2-Mini's w2: K is 9 x 128, which the default 256-wide K tile misses
        (13, 16, 64, 2304, 1152),
    ],
)
def test_expert_gemm(fmt, tokens, nexp, num_experts, n, k):
    """NVFP4: products of e2m1, e4m3 scales and NVFP4-fake-quantized activations are
    exact in FP16, so the FP32 accumulator equals float64 up to summation order, from
    one token to the large-batch tile (4,096 rows over 384 experts, MTP verify above
    c16); it repeats bitwise."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    torch.manual_seed(tokens)
    top_k, start = 8, nexp
    if fmt == "nvfp4":
        w = torch.randint(0, 256, (nexp, n, k // 2), device="cuda", dtype=torch.uint8)
        s = (torch.rand(nexp, n, k // 16, device="cuda") * 2 + 0.25).to(
            torch.float8_e4m3fn
        )
    else:
        w = (torch.randn(nexp, n, k, device="cuda") * 8).to(torch.float8_e4m3fn)
        s = torch.randint(
            120, 130, (nexp, n, k // 32), device="cuda", dtype=torch.uint8
        )
    x = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16) * 2
    xq = (
        experts_sm90.fake_quantize(x, experts_hip.activation_dtype(w.dtype))[0]
        if fmt == "nvfp4"
        else experts_sm90.fake_quantize_mxfp8(x)
    )
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    ids[0, 0] = start  # at least one row for this rank
    rows = ids.numel()
    cfg = experts_hip.default_config(rows, num_experts, fmt == "nvfp4")
    route = experts_hip.route(ids.flatten(), start, nexp, num_experts, block_m=cfg.bm)

    def run():
        partials = experts_hip.expert_gemm(
            xq, w, s, route, n, top_k, torch.float32, rows, num_experts=num_experts
        )
        return _sum_splits(partials, torch.float32)

    out = run()
    flat = ids.flatten().long()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    wd = _dequant(w, s)
    xr = xq.double()[local // top_k]
    ref = torch.stack([xr[i] @ wd[flat[r] - start].T for i, r in enumerate(local)])
    assert _rel(out[local], ref) < (1e-7 if fmt == "nvfp4" else 1e-6)
    assert torch.equal(run()[local], out[local])


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 40])
def test_consumers_sum_split_k_partials(fmt, tokens):
    """The SwiGLU and combine kernels sum expert_gemm's split-K partials in split order:
    bitwise equal to summing them first, with several splits and with one."""
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    torch.manual_seed(tokens)
    nexp, n2, k, top_k, start, caps = 16, 512, 1024, 8, 8, (7.0, 7.0)
    if fmt == "nvfp4":
        w13 = torch.randint(
            0, 256, (nexp, n2, k // 2), device="cuda", dtype=torch.uint8
        )
        s13 = (torch.rand(nexp, n2, k // 16, device="cuda") * 2 + 0.25).to(
            torch.float8_e4m3fn
        )
        w2 = torch.randint(0, 256, (nexp, k, n2 // 4), device="cuda", dtype=torch.uint8)
        s2 = (torch.rand(nexp, k, n2 // 32, device="cuda") * 2 + 0.25).to(
            torch.float8_e4m3fn
        )
    else:
        w13 = (torch.randn(nexp, n2, k, device="cuda") * 8).to(torch.float8_e4m3fn)
        s13 = torch.randint(
            120, 130, (nexp, n2, k // 32), device="cuda", dtype=torch.uint8
        )
        w2 = (torch.randn(nexp, k, n2 // 2, device="cuda") * 8).to(torch.float8_e4m3fn)
        s2 = torch.randint(
            120, 130, (nexp, k, n2 // 64), device="cuda", dtype=torch.uint8
        )
    nvfp4 = fmt == "nvfp4"
    act = experts_hip.activation_dtype(w13.dtype)
    x = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16) * 2
    if nvfp4:
        xq, x_amax = experts_sm90.fake_quantize(x, act)
    else:
        xq = experts_sm90.fake_quantize_mxfp8(x)
    ids = (
        torch.stack(
            [torch.randperm(2 * nexp, device="cuda")[:top_k] for _ in range(tokens)]
        ).int()
        + start // 2
    )  # some rows routed to other ranks
    flat, rows = ids.flatten(), ids.numel()
    gammas = torch.rand(rows, device="cuda")
    route = experts_hip.route(flat, start, nexp, 64)
    out_dtype = torch.float32 if nvfp4 else torch.bfloat16
    w_amax = torch.rand(nexp, device="cuda") + 0.5
    denominator = torch.tensor([3.0], device="cuda")

    def run(reduce):
        def gemm(*args):
            partials = experts_hip.expert_gemm(*args, num_experts=64)
            return _sum_splits(partials, out_dtype) if reduce else partials

        acc = gemm(xq, w13, s13, route, n2, top_k, out_dtype, rows)
        if nvfp4:
            hidden, h_amax = marlin_sm90.swiglu_fake_quantize(
                acc, flat, gammas, (x_amax, w_amax, denominator), start, nexp, top_k,
                caps, act,
            )  # fmt: skip
            scales = (h_amax, w_amax, denominator)
        else:
            hidden = marlin_sm90.swiglu_fake_quantize_mxfp8(
                acc, flat, gammas, start, nexp, caps
            )
            h_amax, scales = None, (None, None, None)
        down = gemm(hidden, w2, s2, route, k, 1, out_dtype, rows)
        sums = marlin_sm90.source_partial(
            down, flat, scales, start, nexp, top_k, round_bf16=not nvfp4
        )
        return hidden, h_amax, sums

    ref, fused = run(True), run(False)
    # Rows routed to other ranks are left unset; compare this rank's rows.
    local = (flat >= start) & (flat < start + nexp)
    bits = torch.int16 if ref[0].element_size() == 2 else torch.int8
    assert torch.equal(ref[0][local].view(bits), fused[0][local].view(bits))
    if nvfp4:
        assert torch.equal(ref[1][local], fused[1][local])
    assert torch.equal(ref[2].view(torch.int32), fused[2].view(torch.int32))


@pytest.mark.parametrize("rank", [0, 7])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("local_heavy", [False, True])
@pytest.mark.parametrize("tokens", [1, 4])
def test_fused_route_matches_separate_kernels(rank, with_bias, local_heavy, tokens):
    """route_topk_metadata (up to four tokens, ROCm decode) is bitwise route_topk
    followed by route_metadata: weights, ids and every routing metadata tensor
    (local_heavy routes all eight ids to this rank's experts, filling the schedule)."""
    from sglang.kernels.ops.moe.inkling2_route import route_metadata, route_topk
    from sglang.kernels.ops.moe.inkling2_route_hip import route_topk_metadata

    experts, num_local, block_m = 384, 48, 16
    one = torch.ones((), device="cuda")
    start = rank * num_local
    for seed in range(2):
        torch.manual_seed(
            1000 * rank + 100 * with_bias + 10 * local_heavy + seed + 7 * tokens
        )
        partials = torch.randn(5, tokens, experts, device="cuda") * 3
        if local_heavy:
            partials[0, :, start : start + num_local] += 30
        bias = torch.randn(experts, device="cuda") * 0.1 if with_bias else None
        _, ids, weights = route_topk(partials, bias, 8, 8.0, one)
        meta = route_metadata(
            ids.flatten(), weights.flatten(), start, num_local, experts, block_m
        )
        f_weights, f_ids, f_meta, quantized = route_topk_metadata(
            partials, bias, 8.0, one, start, num_local, block_m
        )
        assert quantized is None
        assert torch.equal(f_ids, ids)
        assert torch.equal(f_weights.view(torch.int32), weights.view(torch.int32))
        for a, b in zip(f_meta, meta):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize("renorm", [False, True])
@pytest.mark.parametrize("tokens", [1, 300, 8192])
def test_route_topk_counts_routed_rows(renorm, tokens):
    """route_topk with a counts buffer (the expert placement's counting variant) routes
    bitwise as without it, and adds exactly each expert's routed rows, across calls."""
    from sglang.kernels.ops.moe.inkling2_route import route_topk

    experts = 384
    torch.manual_seed(tokens + renorm)
    partials = torch.randn(5, tokens, experts, device="cuda") * 3
    bias = torch.randn(experts, device="cuda") * 0.1
    one = torch.ones((), device="cuda")
    args = (8.0, one) if renorm else (None, None)
    ref = route_topk(partials, bias, 8, *args)
    counts = torch.zeros(experts, dtype=torch.int32, device="cuda")
    for call in range(2):
        out = route_topk(partials, bias, 8, *args, counts=counts)
        for a, b in zip(out, ref):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        expected = torch.bincount(ref[1].flatten().long(), minlength=experts) * (
            call + 1
        )
        assert torch.equal(counts.long(), expected)


@pytest.mark.parametrize("renorm", [False, True])
@pytest.mark.parametrize(
    "tokens,real,minimum",
    [
        (8704, 8704, 8192),  # a full bucket
        (8704, 8300, 8192),  # padding rows past the real ones
        (8704, 8192, 8192),  # exactly the minimum
        (8704, 8191, 8192),  # one row under it: nothing counts
        (300, 150, 0),  # no minimum
        (300, 0, 0),  # no real rows
    ],
)
def test_route_topk_counts_only_real_rows(renorm, tokens, real, minimum):
    """route_topk with count_rows (the step's real rows, a device integer) routes bitwise as without it, counts only
    the rows below it, and counts nothing when it is under count_min_rows: a captured graph's padding rows are no
    traffic."""
    from sglang.kernels.ops.moe.inkling2_route import route_topk

    experts = 384
    torch.manual_seed(tokens + real + renorm)
    partials = torch.randn(5, tokens, experts, device="cuda") * 3
    bias = torch.randn(experts, device="cuda") * 0.1
    one = torch.ones((), device="cuda")
    args = (8.0, one) if renorm else (None, None)
    ref = route_topk(partials, bias, 8, *args)
    counts = torch.zeros(experts, dtype=torch.int32, device="cuda")
    rows = torch.tensor([real], dtype=torch.int32, device="cuda")
    counted = ref[1][: real if real >= minimum else 0]
    for call in range(2):
        out = route_topk(
            partials, bias, 8, *args, counts, count_rows=rows, count_min_rows=minimum
        )
        for a, b in zip(out, ref):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        expected = torch.bincount(counted.flatten().long(), minlength=experts) * (
            call + 1
        )
        assert torch.equal(counts.long(), expected)


@pytest.mark.parametrize("rank,ranks", [(0, 1), (0, 8), (7, 8)])
def test_route_topk_counts_real_rows_under_graph_replay(rank, ranks):
    """Captured once at the bucket's size, a replay counts the real rows its device integer holds at that replay:
    steps of different sizes share one graph, and the ones under the minimum count nothing. Under sequence
    parallelism a rank routes only its block of the bucket, whose rows count by their step row."""
    from sglang.kernels.ops.moe.inkling2_route import route_topk

    experts, bucket, minimum = 384, 8704, 8192
    block = bucket // ranks
    first = rank * block
    torch.manual_seed(bucket)
    partials = torch.randn(5, block, experts, device="cuda") * 3
    bias = torch.randn(experts, device="cuda") * 0.1
    one = torch.ones((), device="cuda")
    counts = torch.zeros(experts, dtype=torch.int32, device="cuda")
    rows = torch.tensor([bucket], dtype=torch.int32, device="cuda")

    def route():
        return route_topk(
            partials,
            bias,
            8,
            8.0,
            one,
            counts,
            count_rows=rows,
            count_min_rows=minimum,
            count_first_row=first,
        )

    route()  # compiles outside the capture
    counts.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids = route()[1]
    expected = torch.zeros(experts, dtype=torch.int64, device="cuda")
    for real in (8704, 8300, 8192, 8191, 7700, 8704):
        rows.fill_(real)
        graph.replay()
        if real >= minimum:
            counted = ids[: max(real - first, 0)]
            expected += torch.bincount(counted.flatten().long(), minlength=experts)
        assert torch.equal(counts.long(), expected), real


def test_eplb_move_keeps_a_tied_winner(monkeypatch):
    """An expert move renumbers the gate's columns. A tie for the eighth place still goes to the same logical expert,
    with the same weights, in eager calls and in a graph captured before the move."""
    from sglang.srt.models.inkling_common import inkling2_eplb as eplb
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    config = SimpleNamespace(
        num_experts_per_tok=8,
        route_scale=2.5,
        n_routed_experts=384,
        hidden_size=4608,
        use_gate_bias=True,
    )
    gate = moe.Inkling2Gate(config).cuda()
    # x is all ones, so expert e's logit is exactly 4608 / 4096 * level[e]
    level = torch.full((384,), -4.0)
    level[1:8] = torch.arange(3.0, 10.0)
    level[[0, 48]] = 2.0  # tied for the eighth place
    gate.weight.data = (level[:, None] / 4096).expand(-1, 4608).bfloat16().cuda()
    gate.bias.data.zero_()
    experts = SimpleNamespace(
        w13_weight=torch.empty(48, 1), num_global_experts=384, expert_slots=None
    )
    layer = SimpleNamespace(gate=gate, experts=experts)
    monkeypatch.setattr(
        eplb.InklingExpertPlacement,
        "_open_transfers",
        lambda self: setattr(self, "staging", torch.empty(0)),
    )
    eplb.InklingExpertPlacement(
        moes=[layer], group=SimpleNamespace(rank_in_group=1, world_size=8)
    )
    x = torch.ones(2, 4608, device="cuda", dtype=torch.bfloat16)

    def logical(weights, ids):
        slots = gate.expert_slots
        ids = ids.cpu().long()
        return (ids if slots is None else slots[ids]).tolist(), weights.cpu()

    ids_before, weights_before = logical(*gate(x))
    assert ids_before == [[7, 6, 5, 4, 3, 2, 1, 0]] * 2
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gate(x)
    src = list(range(384))
    src[0], src[300] = 300, 0  # logical 0 moves past the tied logical 48
    eplb._renumber(moe=layer, src=src, num_experts=384)
    graph.replay()
    for ids, weights in (logical(*gate(x)), logical(*captured)):
        assert ids == ids_before
        assert torch.equal(weights, weights_before)


@pytest.mark.parametrize("tokens", [1, 16, 300, 8192])
def test_route_topk_slot_map_matches_unplaced(tokens):
    """With a slot map, route_topk over permuted gate columns picks the unplaced router's experts, returned as
    columns, with bitwise its weights, ties (small integer logits) and a NaN row included; counts stay per column."""
    from sglang.kernels.ops.moe.inkling2_route import route_topk
    from sglang.srt.models.inkling_common.inkling2_eplb import _slot_map

    g = torch.Generator(device="cuda").manual_seed(tokens)
    partials = torch.randint(
        -2, 3, (5, tokens, 384), device="cuda", generator=g
    ).float()
    bias = torch.randint(0, 2, (384,), device="cuda", generator=g).float() / 4
    if tokens > 1:
        partials[0, 1] = float("nan")  # the row picks experts 0-7
    perm = torch.randperm(384, device="cuda", generator=g)  # column p: expert perm[p]
    one = torch.ones((), device="cuda")
    _, ref_ids, ref_weights = route_topk(partials, bias, 8, 2.5, one)
    for order in (torch.arange(384, device="cuda"), perm):
        counts = torch.zeros(384, dtype=torch.int32, device="cuda")
        _, ids, weights = route_topk(
            partials[:, :, order],
            bias[order],
            8,
            2.5,
            one,
            counts=counts,
            slot_map=_slot_map(order.cpu()).cuda(),
        )
        assert torch.equal(order[ids.long()], ref_ids.long())
        assert torch.equal(weights.view(torch.int32), ref_weights.view(torch.int32))
        expected = torch.bincount(ids.flatten().long(), minlength=384)
        assert torch.equal(counts.long(), expected)


@pytest.mark.parametrize(
    "quant,out_dtype",
    [("nvfp4", torch.bfloat16), ("nvfp4", torch.float16), ("mxfp8", torch.bfloat16)],
)
@pytest.mark.parametrize("width", [4608, 1000])
@pytest.mark.parametrize("tokens", [1, 4])
def test_fused_route_quantizes_activations(quant, out_dtype, width, tokens):
    """route_topk_metadata's extra programs fake-quantize the token's activations
    bitwise as fake_quantize / fake_quantize_mxfp8, with the routing unchanged."""
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling2_route_hip import route_topk_metadata

    one = torch.ones((), device="cuda")
    for seed in range(3):
        torch.manual_seed(seed)
        partials = torch.randn(5, tokens, 384, device="cuda") * 3
        bias = torch.randn(384, device="cuda") * 0.1
        x = (torch.randn(tokens, width, device="cuda") * (seed + 1)).to(torch.bfloat16)
        x[0, seed * 7] = 0.0
        plain = route_topk_metadata(partials, bias, 8.0, one, 48, 48, 16)
        fused = route_topk_metadata(
            partials, bias, 8.0, one, 48, 48, 16, x, quant, out_dtype
        )
        for a, b in zip(
            (plain[0], plain[1], *plain[2]), (fused[0], fused[1], *fused[2])
        ):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        xq, x_amax = fused[3]
        if quant == "nvfp4":
            ref, ref_amax = experts_sm90.fake_quantize(x, out_dtype)
            assert torch.equal(x_amax.view(torch.int32), ref_amax.view(torch.int32))
        else:
            ref = experts_sm90.fake_quantize_mxfp8(x)
            assert x_amax is None
        assert xq.dtype == ref.dtype
        assert torch.equal(xq.view(torch.int16), ref.view(torch.int16))


def test_router_matches_exact_sigmoid_selection():
    """route_topk (the gate's top-k at every row count) selects the experts of torch's
    sigmoid plus bias, with renorm_topk_logits_scaled's weights for them."""
    from sglang.kernels.ops.moe.inkling2_route import route_topk
    from sglang.srt.models.inkling_common.moe import renorm_topk_logits_scaled

    torch.manual_seed(0)
    one = torch.ones((), device="cuda")
    for m in (1, 7, 64, 512):
        logits = torch.randn(m, 384, device="cuda") * 3
        bias = torch.randn(384, device="cuda") * 0.1
        ids_ref = (torch.sigmoid(logits) + bias).topk(8, dim=-1).indices
        _, ids, w = route_topk(logits[None], bias, 8, 8.0, one)
        ids = ids.long()
        assert torch.equal(ids.sort(-1).values, ids_ref.sort(-1).values)
        w_ref, _ = renorm_topk_logits_scaled(logits, ids, 0, 8.0, one)
        assert (w - w_ref).abs().max().item() < 1e-6


@pytest.mark.parametrize("bad", ["neg_nan_row", "inf_minus_inf"])
def test_route_topk_metadata_ids_stay_in_range_on_non_finite_rows(bad):
    """route_topk_metadata (the ROCm decode router's multi-row top-k) keeps expert ids in [0, 384) on a
    negative-NaN row (inf - inf across the split-K partials), and the batch's finite rows keep their
    experts; route_topk's own case is in test_inkling_router_nonfinite.py."""
    from sglang.kernels.ops.moe.inkling2_route_hip import route_topk_metadata

    torch.manual_seed(0)
    one = torch.ones((), device="cuda")
    bias = torch.randn(384, device="cuda") * 0.1
    partials = torch.randn(2, 4, 384, device="cuda")
    if bad == "neg_nan_row":
        neg_nan = torch.tensor(0xFFC00000 - (1 << 32), dtype=torch.int32)
        partials[0, 2] = neg_nan.view(torch.float32).item()
    else:
        partials[0, 2], partials[1, 2] = float("inf"), -float("inf")
    ids = route_topk_metadata(partials, bias, 8.0, one, 48, 48, 16)[1]
    assert ((ids >= 0) & (ids < 384)).all(), ids[2].tolist()
    finite = [0, 1, 3]
    ref = (torch.sigmoid(partials.sum(0)[finite]) + bias).topk(8, dim=-1).indices
    assert torch.equal(ids[finite].long().sort(-1).values, ref.sort(-1).values)


@pytest.mark.skipif(is_gfx1250_supported(), reason="uses_k_groups never takes gfx1250")
def test_dynamic_conv_projection_partials():
    """On ROCm the global layers' dynamic conv projections (4 outputs per rank) take
    the paired split-K partials path, which uses_k_groups otherwise leaves to
    hipBLASLt; the summed partials match a float64 reference."""
    from sglang.kernels.ops.gemm.inkling2_linear import (
        linear_k_group_partials_pair,
        uses_k_groups,
    )

    for m in (1, 7, 64, 128):
        torch.manual_seed(m)
        x, x2 = (torch.randn(2, m, 4608, device="cuda") * 2).bfloat16()
        w, w2 = (torch.randn(2, 4, 4608, device="cuda") * 0.02).bfloat16()
        assert not uses_k_groups(x, w)
        assert uses_k_groups(x, w, partials=True)
        partials = linear_k_group_partials_pair(x, w, x2, w2)
        assert partials.shape == (2, 5, m, 4)
        for p, a, b in zip(partials, (x, x2), (w, w2)):
            ref = a.double() @ b.double().T
            assert (p.double().sum(0) - ref).abs().max().item() < 1e-3
    assert not uses_k_groups(
        torch.randn(129, 4608, device="cuda").bfloat16(), w, partials=True
    )


@pytest.mark.parametrize(
    "quant,out_dtype",
    [("nvfp4", torch.bfloat16), ("nvfp4", torch.float16), ("mxfp8", torch.bfloat16)],
)
@pytest.mark.parametrize("tokens", [2, 128])
def test_route_metadata_quantize_matches_separate(quant, out_dtype, tokens):
    """route_metadata_quantize is bitwise route_metadata followed by the rows' fake
    quantization (fake_quantize / fake_quantize_mxfp8), for 16 to 1024 ids."""
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling2_route import route_metadata
    from sglang.kernels.ops.moe.inkling2_route_hip import route_metadata_quantize

    torch.manual_seed(tokens + len(quant))
    ids = torch.stack(
        [torch.randperm(384, device="cuda")[:8] for _ in range(tokens)]
    ).int()
    weights = torch.rand(tokens, 8, device="cuda")
    x = (torch.randn(tokens, 4608, device="cuda") * 2).bfloat16()
    for start in (0, 144):
        meta = route_metadata(ids.flatten(), weights.flatten(), start, 48, 384, 16)
        f_meta, (xq, x_amax) = route_metadata_quantize(
            ids.flatten(), weights.flatten(), start, 48, 384, 16, x, quant, out_dtype
        )
        for a, b in zip(f_meta, meta):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        if quant == "nvfp4":
            ref, ref_amax = experts_sm90.fake_quantize(x, out_dtype)
            assert torch.equal(x_amax.view(torch.int32), ref_amax.view(torch.int32))
        else:
            ref = experts_sm90.fake_quantize_mxfp8(x)
            assert x_amax is None
        assert torch.equal(xq.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("gather", [8, 1])
@pytest.mark.parametrize("tokens", [1, 32, 256, 1024])
def test_expert_gemm_mfma_order(monkeypatch, fmt, tokens, gather):
    """Weights in MFMA order: 16-row tiles run the Gluon kernel and the others the
    Triton tile on that order, both bitwise the checkpoint layout's partials in
    every default_config band (8-8,192 rows over 64 experts), and run to run."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    if not experts_hip.MFMA_ORDER:
        pytest.skip("MFMA-order experts need gfx950 and Gluon")
    gluon = experts_hip.experts_gluon
    torch.manual_seed(tokens + gather)
    # w2's 2,304-wide K splits into 3-tile loops (the unrolled NVFP4 path) at <= 64 rows.
    k = 1024 if gather == 8 else 2304
    nexp, n, top_k, start, num_experts = 16, 512, 8, 16, 64
    nvfp4 = fmt == "nvfp4"
    if nvfp4:
        w = torch.randint(0, 256, (nexp, n, k // 2), device="cuda", dtype=torch.uint8)
        s = (torch.rand(nexp, n, k // 16, device="cuda") * 2 + 0.25).to(
            torch.float8_e4m3fn
        )
    else:
        w = (torch.randn(nexp, n, k, device="cuda") * 8).to(torch.float8_e4m3fn)
        s = torch.randint(
            120, 130, (nexp, n, k // 32), device="cuda", dtype=torch.uint8
        )
    rows = tokens * top_k
    x = torch.randn(rows // gather, k, device="cuda", dtype=torch.bfloat16) * 2
    xq = (
        experts_sm90.fake_quantize(x, experts_hip.activation_dtype(w.dtype))[0]
        if nvfp4
        else experts_sm90.fake_quantize_mxfp8(x)
    )
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    cfg = experts_hip.default_config(rows, num_experts, nvfp4, mfma_order=True)
    route = experts_hip.route(ids.flatten(), start, nexp, num_experts, block_m=cfg.bm)
    calls = []
    kernel = gluon.grouped_gemm
    monkeypatch.setattr(gluon, "grouped_gemm", lambda *a: calls.append(a) or kernel(*a))
    args = (route, n, gather, torch.float32, rows)
    plain = experts_hip.expert_gemm(xq, w, s, *args, num_experts=num_experts)
    ordered = gluon.mfma_order_weights(w), gluon.mfma_order_scales(s)
    order = [
        experts_hip.expert_gemm(
            xq,
            *ordered,
            *args,
            num_experts=num_experts,
            mfma_order=True,
        )  # fmt: skip
        for _ in range(4)
    ]
    assert len(calls) == 4 * (cfg.bm == 16)
    flat = ids.flatten()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    assert local.numel() > 0
    assert all(torch.equal(plain[:, local], o[:, local]) for o in order)


# Inkling2's fused decode MoE front against the chain it replaces: route_topk, then AITER's moe_sorting and its
# fused MX quant-sort; every buffer AITER's 2-stage MoE reads must match bitwise.
_needs_gfx950_front = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx95" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="Requires a gfx950 GPU",
)
EXPERTS, LOCAL, HIDDEN, TOP_K, BLOCK_M = 384, 48, 4608, 8, 32
ROUTE_SCALE = 2.5


def _shuffle_idx(npad, x, y):
    # mx_scale_shuffle_idx (aiter csrc/include/mx_quant_utils.h): sorted row x, scale column y
    return (
        (x // 32 * npad) * 32
        + (y // 8) * 256
        + (y % 4) * 64
        + (x % 16) * 4
        + (y % 8) // 4 * 2
        + (x % 32) // 16
    )


def _aiter_chain(partials, bias, one, x, start, fp8):
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import (
        fused_dynamic_mxfp4_quant_moe_sort,
        fused_dynamic_mxfp8_quant_moe_sort,
    )

    from sglang.kernels.ops.moe.inkling2_route import route_topk

    _, ids, weights = route_topk(partials, bias, TOP_K, ROUTE_SCALE, one)
    mask = torch.zeros(EXPERTS + 1, dtype=torch.int32, device="cuda")
    mask[start : start + LOCAL] = 1
    sorted_ids, sorted_w, sorted_e, nvalid, moe_buf = moe_sorting(
        ids,
        weights,
        EXPERTS,
        HIDDEN,
        torch.bfloat16,
        BLOCK_M,
        mask,
        None,
        0,
        accumulate=True,
    )[:5]
    quant_sort = (
        fused_dynamic_mxfp8_quant_moe_sort
        if fp8
        else fused_dynamic_mxfp4_quant_moe_sort
    )
    q, scales = quant_sort(
        x,
        sorted_ids=sorted_ids,
        num_valid_ids=nvalid,
        token_num=x.shape[0],
        topk=TOP_K,
        block_size=BLOCK_M,
    )
    return weights, ids, sorted_ids, sorted_w, sorted_e, nvalid, q, scales, moe_buf


def _inputs(tokens, start, case, seed):
    from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials

    g = torch.Generator(device="cuda").manual_seed(seed)
    gate = (torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.01
    if case == "one_expert":
        bias[start + 5] += (
            100.0  # every token routes to the same local expert (bitmask bit T - 1 set)
        )
    if case == "all_local":
        bias[start : start + LOCAL] += (
            100.0  # all T x 8 routes local: the most mask ORs
        )
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    if case == "zero_rows":
        # amax 0, AITER's e8m0 rule on empty blocks: whole rows, and one 32-block inside the other rows
        x[::2] = 0
        x[1::2, 64:96] = 0
    return linear_k_group_partials(x, gate), bias, x


@_needs_gfx950_front
@pytest.mark.parametrize("case", ["random", "one_expert", "zero_rows"])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("start", [0, LOCAL])
@pytest.mark.parametrize("tokens", [1, 4, 16])
def test_fused_front_matches_aiter_chain(tokens, start, fp8, case):
    """Routing, sorted layout, valid counts, the quantized x of routed tokens and the sorted e8m0 scales of real rows
    match bitwise, and the output buffer is zeroed, over two launches with different inputs on the same state (a
    graph replay after the in-kernel reset)."""
    pytest.importorskip("aiter")
    from sglang.kernels.ops.moe.inkling2_aiter_front import FrontState, fused_front

    one = torch.ones((), device="cuda")
    state = FrontState(torch.device("cuda"), LOCAL)
    npad = ((HIDDEN // 32) + 7) // 8 * 8
    for launch in range(2):
        partials, bias, x = _inputs(tokens, start, case, seed=1000 * launch + tokens)
        ref = [t.cpu() for t in _aiter_chain(partials, bias, one, x, start, fp8)]
        r_w, r_ids, r_si, r_sw, r_se, r_nv, r_q, r_s, _ = ref
        n0 = int(r_nv[0])
        real = [row for row in range(n0) if int(r_si[row]) & 0xFFFFFF < tokens]
        idx = torch.tensor(
            [_shuffle_idx(npad, row, c) for row in real for c in range(HIDDEN // 32)],
            dtype=torch.long,
        )
        # AITER quantizes only tokens with a local route; stage 1 reads no other row
        routed = ((r_ids >= start) & (r_ids < start + LOCAL)).any(1)
        out = fused_front(
            state=state, partials=partials, bias=bias, global_scale=one, route_scale=ROUTE_SCALE, x=x,
            start=start, num_experts=EXPERTS, fp8=fp8,
        )  # fmt: skip
        w, ids, si, sw, se, nv, q, s, moe_buf = [t.cpu() for t in out]
        assert torch.equal(w, r_w) and torch.equal(ids, r_ids)
        assert torch.equal(nv, r_nv)
        assert torch.equal(si[:n0], r_si[:n0]) and torch.equal(sw[:n0], r_sw[:n0])
        assert torch.equal(se[: n0 // BLOCK_M], r_se[: n0 // BLOCK_M])
        assert torch.equal(q.view(torch.uint8)[routed], r_q.view(torch.uint8)[routed])
        assert torch.equal(
            s.view(torch.uint8).flatten()[idx], r_s.view(torch.uint8).flatten()[idx]
        )
        assert (moe_buf == 0).all()


@_needs_gfx950_front
@pytest.mark.parametrize("tokens", [1, 16])
def test_fused_front_slot_map_matches_unplaced(tokens):
    """The front's top-8 takes the same slot map: over permuted gate columns, ties included, the experts and weights
    of the unplaced route_topk."""
    from sglang.kernels.ops.moe.inkling2_aiter_front import FrontState, fused_front
    from sglang.kernels.ops.moe.inkling2_route import route_topk
    from sglang.srt.models.inkling_common.inkling2_eplb import _slot_map

    g = torch.Generator(device="cuda").manual_seed(tokens)
    partials = torch.randint(
        -2, 3, (5, tokens, EXPERTS), device="cuda", generator=g
    ).float()
    bias = torch.randint(0, 2, (EXPERTS,), device="cuda", generator=g).float() / 4
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    perm = torch.randperm(EXPERTS, device="cuda", generator=g)
    one = torch.ones((), device="cuda")
    _, ref_ids, ref_weights = route_topk(partials, bias, TOP_K, ROUTE_SCALE, one)
    out = fused_front(
        state=FrontState(torch.device("cuda"), LOCAL), partials=partials[:, :, perm], bias=bias[perm],
        global_scale=one, route_scale=ROUTE_SCALE, x=x, start=LOCAL, num_experts=EXPERTS,
        slot_map=_slot_map(perm.cpu()).cuda(),
    )  # fmt: skip
    weights, ids = out[0], out[1]
    assert torch.equal(perm[ids.long()], ref_ids.long())
    assert torch.equal(weights.view(torch.int32), ref_weights.view(torch.int32))


@_needs_gfx950_front
@pytest.mark.parametrize("case", ["one_expert", "all_local"])
@pytest.mark.parametrize("tokens", [2, 16])
def test_fused_front_graph_replays_keep_the_sorted_layout(tokens, case):
    """Serving replays the front in a CUDA graph on one state, which the front's last program resets after each
    launch: 1,000 back-to-back replays all write AITER's sorted layout bitwise."""
    pytest.importorskip("aiter")
    from sglang.kernels.ops.moe.inkling2_aiter_front import FrontState, fused_front

    one = torch.ones((), device="cuda")
    state = FrontState(torch.device("cuda"), LOCAL)
    partials, bias, x = _inputs(tokens, 0, case, seed=tokens)
    _, _, r_si, r_sw, r_se, r_nv = _aiter_chain(partials, bias, one, x, 0, False)[:6]
    n0 = int(r_nv[0])
    ref = torch.cat(
        [r_si[:n0], r_sw[:n0].view(torch.int32), r_se[: n0 // BLOCK_M], r_nv]
    )

    def layout():
        out = fused_front(
            state=state, partials=partials, bias=bias, global_scale=one, route_scale=ROUTE_SCALE, x=x, start=0,
            num_experts=EXPERTS,
        )  # fmt: skip
        si, sw, se, nv = out[2:6]
        return torch.cat([si[:n0], sw[:n0].view(torch.int32), se[: n0 // BLOCK_M], nv])

    assert torch.equal(layout(), ref)
    mismatches = torch.zeros((), dtype=torch.int64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mismatches += (layout() != ref).sum()
    for _ in range(1000):
        graph.replay()
    assert int(mismatches) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
