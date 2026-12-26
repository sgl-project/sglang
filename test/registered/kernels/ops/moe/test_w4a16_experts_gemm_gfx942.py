"""moe.w4a16_experts_gemm_gfx942 against references that share no code with it.

The kernels read MXFP4 bytes in triton_kernels' strided layout and the routing the
W4A16 fallback computes (the pairs sorted by expert, the experts' pair counts), so the
tests build both from random data and need neither a checkpoint nor triton_kernels.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe.w4a16_experts_gemm_gfx942 import (
    GROUP_WORDS,
    ROWS,
    TAB0,
    plan_words,
    prepare,
    w4a16_experts_gemm_down_gfx942,
    w4a16_experts_gemm_gfx942,
)
from sglang.kernels.ops.moe.w4a16_experts_gfx942 import GATE_ROWS_FIRST
from sglang.kernels.ops.moe.w4a16_experts_gfx942 import prepare as prepare_layer
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=90, stage="base-a-jit-kernel-unit", runner_config="amd")

# The one shape the kernels cover; the expert count is free up to 128.
EXPERTS, HIDDEN, INTER, TOP_K = 8, 6144, 768, 4
ALPHA, LIMIT = 1.702, 7.0
_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Pairs an expert: two full groups and a tile, a group and a row, a full group, and
# short groups of every width (8, 4, 2 and 1 tiles of 16 rows).
PAIR_COUNTS = (320, 300, 257, 130, 128, 65, 50, 30)


@pytest.fixture(autouse=True, scope="module")
def _gfx942_only():
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        pytest.skip("requires gfx942")


# fp4x2 bytes [N, K / 2], the low nibble the even K, and E8M0 codes [N, K / 32],
# as their exact values: f64 [N, K].
def _decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2).long()
    magnitude = torch.tensor(_MAGNITUDES, dtype=torch.float64, device=codes.device)
    value = magnitude[nibbles & 7] * torch.where((nibbles & 8) != 0, -1.0, 1.0)
    return value * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


# A layer of num_experts experts of random weights, and the kernels built for it.
def _layer(num_experts: int, seed: int) -> SimpleNamespace:
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Scales that keep a random activation's products near one.
    choices = torch.arange(116, 122, dtype=torch.uint8, device="cuda")

    def packed(n, k):
        codes = torch.randint(
            0,
            256,
            (num_experts, n, k // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=g,
        )
        picks = torch.randint(
            0, len(choices), (num_experts, n, k // 32), device="cuda", generator=g
        )
        return codes, choices[picks]

    w13, s13 = packed(n=2 * INTER, k=HIDDEN)
    w2, s2 = packed(n=HIDDEN, k=INTER)
    layer = prepare_layer(
        w13=w13.transpose(1, 2),
        s13=s13.transpose(1, 2),
        w2=w2.transpose(1, 2),
        s2=s2.transpose(1, 2),
        w13_rows=GATE_ROWS_FIRST,
        num_experts=num_experts,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        top_k=TOP_K,
        alpha=ALPHA,
        limit=LIMIT,
    )
    assert layer is not None
    gemm = prepare(layer=layer, num_experts=num_experts, alpha=ALPHA, limit=LIMIT)
    assert gemm is not None
    return SimpleNamespace(gemm=gemm, w13=w13, s13=s13, w2=w2, s2=s2)


@pytest.fixture(scope="module")
def experts() -> SimpleNamespace:
    return _layer(num_experts=EXPERTS, seed=0)


# Expert ids [rows, 4], 4 distinct experts a row, expert e in counts[e] rows:
# every row takes the 4 experts with the most rows left.
def _ids_with_counts(counts, rows: int) -> torch.Tensor:
    left = torch.tensor(counts)
    assert int(left.sum()) == TOP_K * rows and int(left.max()) <= rows
    ids = torch.empty((rows, TOP_K), dtype=torch.int64)
    for row in range(rows):
        ids[row] = left.topk(TOP_K).indices
        left[ids[row]] -= 1
    assert int(left.abs().sum()) == 0
    return ids.cuda()


def _random_ids(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(rows, EXPERTS, generator=g).topk(TOP_K, dim=-1).indices.cuda()


# Routing weights [rows, 4], f32.
def _random_weights(rows: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(rows, TOP_K, generator=g) + 0.05).cuda()


# The routing QuarkW4A4MXFp4MoE._apply_triton_w4a16 hands to its grouped GEMMs:
# (combine: the flat slots sorted by expert, gather: their token rows, counts).
def _routing(ids: torch.Tensor, num_experts: int = EXPERTS):
    flat = ids.reshape(-1).to(torch.int64)
    flat = torch.where(flat >= 0, flat, num_experts)
    combine = torch.argsort(flat, stable=True).to(torch.int32)
    gather = torch.div(combine, TOP_K, rounding_mode="trunc")
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device="cuda")
    counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    return combine, gather, counts[:-1].contiguous()


# Both entries on one batch as the fallback calls them: (act, out).
def _both(gemm, x, ids, weights):
    combine, gather, counts = _routing(ids)
    act = w4a16_experts_gemm_gfx942(gemm=gemm, x=x, gather=gather, counts=counts)
    out = w4a16_experts_gemm_down_gfx942(
        gemm=gemm,
        act=act,
        combine=combine,
        gammas=weights.reshape(-1)[combine.long()],
        counts=counts,
    )
    return act, out


def _clamped_swiglu_oai(gate_up: torch.Tensor) -> torch.Tensor:
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        _clamped_swiglu_oai as stock_swiglu,
    )

    swiglu = stock_swiglu(gate_up, intermediate_size=INTER, alpha=ALPHA, limit=LIMIT)
    return swiglu.to(torch.bfloat16)


# The exact f64 product [pairs, N] of every sorted pair with its expert's weight;
# x_rows [pairs, K]: the pairs' activations, ``hot``: the one K a pair's is nonzero at.
def _product_f64(codes, scales, x_rows, counts, hot=None) -> torch.Tensor:
    out, first = [], 0
    for e, pairs in enumerate(counts.tolist()):
        of_e = slice(first, first + pairs)
        weight = _decode(codes=codes[e], scales=scales[e])
        if hot is None:
            out.append(x_rows[of_e].double() @ weight.T)
        else:
            scale = x_rows[of_e].double().gather(1, hot[of_e, None])
            out.append(weight[:, hot[of_e]].T * scale)
        first += pairs
    return torch.cat(out)


def test_a_one_hot_activation_gives_the_swiglu_of_a_weight_column(experts):
    # A one-hot activation makes the gate/up product one weight column, exactly: a
    # wrong K, weight row, tile, part or pair of any group width shows as a mismatch.
    rows = sum(PAIR_COUNTS) // TOP_K
    ids = _ids_with_counts(PAIR_COUNTS, rows)
    combine, gather, counts = _routing(ids)
    g = torch.Generator().manual_seed(1)
    # 64 spreads these weights over the range where SwiGLU tells them apart;
    # 256 puts an eighth of the products past the clamps of the gate and of the up.
    for value in (64.0, 64.0, 256.0):
        hot = torch.randint(0, HIDDEN, (rows,), generator=g).cuda()
        x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        x[torch.arange(rows), hot] = value
        act = w4a16_experts_gemm_gfx942(
            gemm=experts.gemm, x=x, gather=gather, counts=counts
        )
        tokens = gather.long()
        columns = _product_f64(
            experts.w13, experts.s13, x[tokens], counts, hot=hot[tokens]
        )
        want = _clamped_swiglu_oai(columns.to(torch.bfloat16))
        assert torch.equal(act.float(), want.float())


@pytest.mark.parametrize("rows", [200, 1111])
def test_matches_a_float64_reference(experts, rows):
    # The f32 sums differ from the exact ones by reassociation only: an output is the
    # stock SwiGLU of the exact product, or off by one BF16 step of its gate or up.
    ids = _random_ids(rows, seed=rows)
    _, gather, counts = _routing(ids)
    g = torch.Generator().manual_seed(100 + rows)
    x = (torch.randn((rows, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).cuda()
    act = w4a16_experts_gemm_gfx942(
        gemm=experts.gemm, x=x, gather=gather, counts=counts
    )
    exact = _product_f64(experts.w13, experts.s13, x[gather.long()], counts)
    want = _clamped_swiglu_oai(exact.float().to(torch.bfloat16))
    same = act.view(torch.int16) == want.view(torch.int16)
    assert float(same.float().mean()) > 0.999

    def step(v):  # a BF16 step at v
        return torch.exp2(torch.floor(torch.log2(v.abs().clamp_min(1e-30))) - 7)

    gate = exact[:, :INTER].float().to(torch.bfloat16).double().clamp(max=LIMIT)
    up = exact[:, INTER:].float().to(torch.bfloat16).double().clamp(-LIMIT, LIMIT)
    sig = torch.sigmoid(ALPHA * gate)
    slope_gate = (sig * (1 + ALPHA * gate * (1 - sig)) * (up + 1)).abs()
    allowed = slope_gate * step(gate) + (gate * sig).abs() * step(up)
    allowed = 1.5 * allowed + 2 * step(want.double()) + 1e-6
    assert bool(((act.double() - want.double()).abs() <= allowed).all())


def test_down_of_a_one_hot_activation_is_a_weighted_weight_column(experts):
    # One product a sum and one f32 multiply by the weight: exact, so a wrong K, weight
    # row, tile, part, slot or weight of any group width shows as a mismatch.
    rows = sum(PAIR_COUNTS) // TOP_K
    pairs = rows * TOP_K
    ids = _ids_with_counts(PAIR_COUNTS, rows)
    combine, _, counts = _routing(ids)
    g = torch.Generator().manual_seed(11)
    hot = torch.randint(0, INTER, (pairs,), generator=g).cuda()
    values = (torch.rand(pairs, generator=g) + 0.5).to(torch.bfloat16).cuda()
    act = torch.zeros((pairs, INTER), dtype=torch.bfloat16, device="cuda")
    act[torch.arange(pairs), hot] = values
    gammas = _random_weights(rows, seed=12).reshape(-1)
    out = w4a16_experts_gemm_down_gfx942(
        gemm=experts.gemm, act=act, combine=combine, gammas=gammas, counts=counts
    )
    columns = _product_f64(experts.w2, experts.s2, act, counts, hot=hot)
    assert torch.equal(out[combine.long()], columns.float() * gammas[:, None])


def test_down_matches_a_float64_reference(experts):
    # An f32 sum of 768 products: off the exact one by parts in a million of a row.
    rows = 700
    pairs = rows * TOP_K
    combine, _, counts = _routing(_random_ids(rows, seed=13))
    g = torch.Generator().manual_seed(14)
    act = (torch.randn((pairs, INTER), generator=g) * 0.5).to(torch.bfloat16).cuda()
    gammas = _random_weights(rows, seed=15).reshape(-1)
    out = w4a16_experts_gemm_down_gfx942(
        gemm=experts.gemm, act=act, combine=combine, gammas=gammas, counts=counts
    )
    exact = _product_f64(experts.w2, experts.s2, act, counts) * gammas.double()[:, None]
    error = out[combine.long()].double() - exact
    assert float(error.norm() / exact.norm()) < 1e-6
    row_rms = exact.pow(2).mean(dim=-1, keepdim=True).sqrt()
    assert float((error.abs() / row_rms).max()) < 1e-4


def test_experts_past_a_lane_of_plan_give_their_own_weight_columns():
    # The kernels are built for an expert count, and from 64 on an expert is a lane
    # of plan's second: a wrong record or weight offset shows as another's column.
    many = 72
    layer = _layer(num_experts=many, seed=20)
    counts = [0] * many
    for e in (0, 7, 63, 64, 65, 71):
        counts[e] = 20
    rows = sum(counts) // TOP_K
    combine, gather, per_expert = _routing(
        _ids_with_counts(counts, rows), num_experts=many
    )
    g = torch.Generator().manual_seed(21)
    hot = torch.randint(0, HIDDEN, (rows,), generator=g).cuda()
    x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
    x[torch.arange(rows), hot] = 64.0
    act = w4a16_experts_gemm_gfx942(
        gemm=layer.gemm, x=x, gather=gather, counts=per_expert
    )
    tokens = gather.long()
    columns = _product_f64(layer.w13, layer.s13, x[tokens], per_expert, hot=hot[tokens])
    assert torch.equal(
        act.float(), _clamped_swiglu_oai(columns.to(torch.bfloat16)).float()
    )

    pairs = rows * TOP_K
    hot = torch.randint(0, INTER, (pairs,), generator=g).cuda()
    act = torch.zeros((pairs, INTER), dtype=torch.bfloat16, device="cuda")
    act[torch.arange(pairs), hot] = 1.0
    gammas = _random_weights(rows, seed=22).reshape(-1)
    out = w4a16_experts_gemm_down_gfx942(
        gemm=layer.gemm, act=act, combine=combine, gammas=gammas, counts=per_expert
    )
    columns = _product_f64(layer.w2, layer.s2, act, per_expert, hot=hot)
    assert torch.equal(out[combine.long()], columns.float() * gammas[:, None])


def test_down_reaches_the_rows_of_an_output_past_4_gib(experts):
    # 43800 rows make the f32 output 4.3 GB, past what a 32-bit byte offset reaches;
    # outputs are batch-invariant, so rows on either side must equal their own batch.
    rows = 43800
    g = torch.Generator(device="cuda").manual_seed(16)
    x = torch.randn((rows, HIDDEN), device="cuda", generator=g) * 0.5
    x = x.to(torch.bfloat16)
    ids = _random_ids(rows, seed=17)
    weights = _random_weights(rows, seed=18)
    _, out = _both(experts.gemm, x, ids, weights)
    assert out.numel() * out.element_size() > 1 << 32
    picked = torch.cat([torch.arange(16), torch.arange(rows - 128, rows)]).cuda()
    _, alone = _both(experts.gemm, x[picked], ids[picked], weights[picked])
    assert torch.equal(
        out.view(rows, TOP_K, HIDDEN)[picked].view(torch.int32),
        alone.view(len(picked), TOP_K, HIDDEN).view(torch.int32),
    )


def test_a_pair_does_not_depend_on_the_batch(experts):
    # The same (row, expert) pairs in another row order, beside 300 other rows and in
    # groups of other widths give the same bits: an output's sum has its own order.
    rows = sum(PAIR_COUNTS) // TOP_K
    ids = _ids_with_counts(PAIR_COUNTS, rows)
    g = torch.Generator().manual_seed(2)
    x = (torch.randn((rows, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).cuda()
    weights = _random_weights(rows, seed=3)
    combine, _, _ = _routing(ids)
    act, out = _both(experts.gemm, x, ids, weights)

    order = torch.randperm(rows, generator=g).cuda()
    more_x = (torch.randn((300, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).cuda()
    ids2 = torch.cat([ids[order], _random_ids(300, seed=4)])
    weights2 = torch.cat([weights[order], _random_weights(300, seed=5)])
    combine2, _, _ = _routing(ids2)
    act2, out2 = _both(experts.gemm, torch.cat([x[order], more_x]), ids2, weights2)

    # The sorted position of every flat slot of the first batch, in either batch.
    slots = torch.arange(rows * TOP_K, device="cuda")
    position = torch.empty_like(slots)
    position[combine.long()] = slots
    position2 = torch.empty(len(combine2), dtype=torch.long, device="cuda")
    position2[combine2.long()] = torch.arange(len(combine2), device="cuda")
    moved_row = torch.empty(rows, dtype=torch.long, device="cuda")
    moved_row[order] = torch.arange(rows, device="cuda")
    slots2 = moved_row[slots // TOP_K] * TOP_K + slots % TOP_K
    assert torch.equal(
        act[position].view(torch.int16), act2[position2[slots2]].view(torch.int16)
    )
    assert torch.equal(out.view(torch.int32), out2[slots2].view(torch.int32))


def test_no_launch_reads_what_none_has_written(experts):
    # The entries' buffers are uninitialized: over NaN outputs and a table of -1, a
    # routed pair's rows are finite and equal to the entries', and no other is written.
    rows = 257
    pairs = rows * TOP_K
    ids = _random_ids(rows, seed=5)
    ids.view(-1)[::7] = -1  # pairs of another rank's experts
    combine, gather, counts = _routing(ids)
    routed = int(counts.sum())
    g = torch.Generator().manual_seed(6)
    x = (torch.randn((rows, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).cuda()
    weights = _random_weights(rows, seed=7)
    gammas = weights.reshape(-1)[combine.long()]
    grp = torch.full(
        (plan_words(pairs, EXPERTS),), -1, dtype=torch.int32, device="cuda"
    )
    act = torch.full((pairs, INTER), float("nan"), dtype=torch.bfloat16, device="cuda")
    out = torch.full((pairs, HIDDEN), float("nan"), device="cuda")
    stream = torch.cuda.current_stream()
    gemm = experts.gemm
    gemm.kernels.plan(counts.data_ptr(), grp.data_ptr(), EXPERTS, pairs, stream)
    gemm.kernels.gate_up(
        gemm.layer.w13, gemm.layer.s13, x.data_ptr(), gather.data_ptr(), grp.data_ptr(),
        gemm.layer.sigmoid.data_ptr(), act.data_ptr(), rows, pairs, stream,
    )  # fmt: skip
    gemm.kernels.down(
        gemm.layer.w2, gemm.layer.s2, act.data_ptr(), combine.data_ptr(),
        grp.data_ptr(), gammas.data_ptr(), out.data_ptr(), pairs, stream,
    )  # fmt: skip
    torch.cuda.synchronize()
    entry_act, entry_out = _both(gemm, x, ids, weights)
    assert bool(torch.isfinite(act[:routed].float()).all())
    assert torch.equal(
        act[:routed].view(torch.int16), entry_act[:routed].view(torch.int16)
    )
    assert bool(torch.isnan(act[routed:].float()).all())
    written, other = combine[:routed].long(), combine[routed:].long()
    assert bool(torch.isfinite(out[written]).all())
    assert torch.equal(
        out[written].view(torch.int32), entry_out[written].view(torch.int32)
    )
    assert bool(torch.isnan(out[other]).all())


def test_cuda_graph_replays_are_bit_identical_to_eager(experts):
    # Replays whose routing and group count change catch a table baked in at capture
    # and host work that depends on the routing.
    rows = 400
    g = torch.Generator().manual_seed(7)

    def inputs(seed, few_experts):
        ids = _random_ids(rows, seed=seed)
        if few_experts:  # 4 experts of ``rows`` pairs each: 4 groups an expert
            ids = torch.arange(TOP_K, device="cuda").repeat(rows, 1)
        x = (torch.randn((rows, HIDDEN), generator=g) * 0.5).to(torch.bfloat16).cuda()
        return dict(x=x, ids=ids, weights=_random_weights(rows, seed=seed))

    static = {name: value.clone() for name, value in inputs(10, False).items()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        act, out = _both(experts.gemm, **static)
    for step, few_experts in enumerate((False, True, False, True)):
        new = inputs(20 + step, few_experts)
        for name, value in new.items():
            static[name].copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        eager_act, eager_out = _both(experts.gemm, **new)
        assert torch.equal(act.view(torch.int16), eager_act.view(torch.int16)), step
        assert torch.equal(out.view(torch.int32), eager_out.view(torch.int32)), step


def test_plan_cuts_the_pairs_of_128_experts_into_groups(experts):
    # The launch gives a lane two experts and sums over the lanes for where an expert's
    # pairs and groups start; 8 experts leave the second expert of every lane idle.
    count = 128
    g = torch.Generator().manual_seed(8)
    counts = torch.randint(0, 3 * ROWS, (count,), generator=g, dtype=torch.int32)
    # no pairs, one pair, a full group and a pair past it, at both ends of both halves
    counts[[0, 1, 62, 63, 64, 65, 126, 127]] = torch.tensor(
        [0, 1, ROWS, ROWS + 1, 1, 0, ROWS + 1, ROWS], dtype=torch.int32
    )
    counts = counts.cuda()
    want, first = [], 0
    for e, pairs in enumerate(counts.tolist()):
        for done in range(0, pairs, ROWS):
            want.append((e, first + done, min(ROWS, pairs - done)))
        first += pairs
    grp = torch.full((plan_words(first, count),), -1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream()
    experts.gemm.kernels.plan(counts.data_ptr(), grp.data_ptr(), count, first, stream)
    torch.cuda.synchronize()
    assert int(grp[0]) == len(want)
    table = grp[TAB0 : TAB0 + GROUP_WORDS * len(want)].view(-1, GROUP_WORDS)
    assert table[:, :3].tolist() == [list(group) for group in want]


def test_plan_stays_inside_its_table_when_the_counts_exceed_the_pairs(experts):
    # No router gives counts that add up to more than the pairs the table is sized
    # for; if one does, the words behind the table must keep what they held.
    pairs = 4 * ROWS
    counts = torch.full((EXPERTS,), pairs, dtype=torch.int32, device="cuda")
    words = plan_words(pairs, EXPERTS)
    grp = torch.full((words + 4 * pairs,), -1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream()
    experts.gemm.kernels.plan(counts.data_ptr(), grp.data_ptr(), EXPERTS, pairs, stream)
    torch.cuda.synchronize()
    assert 0 < int(grp[0]) <= (words - TAB0) // GROUP_WORDS
    assert bool((grp[words:] == -1).all())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
