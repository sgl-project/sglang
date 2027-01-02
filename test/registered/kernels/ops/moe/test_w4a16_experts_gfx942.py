"""moe.w4a16_experts_gfx942 against references that share no code with it.

The kernel reads MXFP4 bytes in triton_kernels' strided layout, so the tests build
that layout from random bytes and need neither a checkpoint nor triton_kernels.
"""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe.w4a16_experts_gfx942 import (
    GATE_ROWS_FIRST,
    grouped,
    prepare,
    w4a16_experts_gfx942,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=240, stage="base-a-jit-kernel-unit", runner_config="amd")

# The shapes the kernel covers; the expert count is free up to 128.
EXPERTS, MAX_EXPERTS, HIDDEN, TOP_K = 8, 128, 6144, 4
# MiniMax-M3.1 at TP8, TP4 and TP2, Mistral-Large-4 at TP8 (768) and TP4 (1536).
INTERS = (384, 768, 1536)
GROUPED_INTERS = (768, 1536)  # those whose larger batches run in AITER's GEMMs
# (intermediate columns, whether the weights are in AITER's preshuffled layout)
SHAPES = [(inter, False) for inter in INTERS] + [
    (inter, True) for inter in GROUPED_INTERS
]
ALPHA, LIMIT = 1.702, 7.0
_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# The order the kernels keep the 8 K of a weight dword in between their launches.
K_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


@pytest.fixture(autouse=True, scope="module")
def _gfx942_only():
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        pytest.skip("requires gfx942")


# fp4x2 bytes [E, N, K / 2], the low nibble the even K, and E8M0 codes [E, N, K / 32],
# as their exact values: f64 [E, N, K].
def _decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2).long()
    magnitude = torch.tensor(_MAGNITUDES, dtype=torch.float64, device=codes.device)
    value = magnitude[nibbles & 7] * torch.where((nibbles & 8) != 0, -1.0, 1.0)
    return value * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


def _prepare(packed, **changes):
    w13, s13, w2, s2 = packed
    args = dict(
        w13=w13.transpose(1, 2),
        s13=s13.transpose(1, 2),
        w2=w2.transpose(1, 2),
        s2=s2.transpose(1, 2),
        w13_rows=GATE_ROWS_FIRST,
        num_experts=w13.shape[0],
        hidden_size=HIDDEN,
        intermediate_size=2 * w2.shape[2],
        top_k=TOP_K,
        alpha=ALPHA,
        limit=LIMIT,
    )
    return prepare(**(args | changes))


# Random experts with every E2M1 code pair and E8M0 codes drawn from scale_codes;
# identity makes expert 0's gate/up product x[:2 * inter], its weight the identity there.
def _experts(
    seed: int,
    inter: int,
    scale_codes,
    swiglu: str,
    identity=False,
    count=EXPERTS,
    preshuffle=False,
) -> SimpleNamespace:
    g = torch.Generator(device="cuda").manual_seed(seed)
    choices = torch.tensor(scale_codes, dtype=torch.uint8, device="cuda")

    def packed(n, k):
        codes = torch.randint(
            0, 256, (count, n, k // 2), dtype=torch.uint8, device="cuda", generator=g
        )
        picks = torch.randint(
            0, len(scale_codes), (count, n, k // 32), device="cuda", generator=g
        )
        return codes, choices[picks]

    w13, s13 = packed(n=2 * inter, k=HIDDEN)
    w2, s2 = packed(n=HIDDEN, k=inter)
    if identity:
        n = torch.arange(2 * inter, device="cuda")
        w13[0] = 0
        # E2M1 code 2 is 1.0 and E8M0 code 127 is 2^0; the low nibble is the even K.
        w13[0, n, n // 2] = (2 << (4 * (n % 2))).to(torch.uint8)
        s13[0] = 127
    changes = {} if swiglu == "oai" else dict(alpha=None, limit=None)
    layer = _prepare((w13, s13, w2, s2), preshuffle=preshuffle, **changes)
    assert layer is not None
    return SimpleNamespace(
        layer=layer,
        packed=(w13, s13, w2, s2),
        count=count,
        inter=inter,
        swiglu=_SWIGLU[swiglu],
        oai=swiglu == "oai",
    )


# Expert e's exact weights: gate/up f64 [2 I, 6144], down f64 [6144, I].
def _values(experts, e: int):
    w13, s13, w2, s2 = (t[e : e + 1] for t in experts.packed)
    return _decode(codes=w13, scales=s13)[0], _decode(codes=w2, scales=s2)[0]


# SwiGLU-OAI is MiniMax-M3.1's activation, plain SwiGLU is Mistral-Large-4's.
@pytest.fixture(scope="module", params=["oai", "plain"])
def swiglu(request):
    return request.param


@pytest.fixture(scope="module", params=SHAPES, ids=str)
def experts(request, swiglu):
    # Scales that keep a random activation's products near one.
    inter, preshuffle = request.param
    return _experts(
        seed=0,
        inter=inter,
        scale_codes=range(116, 122),
        swiglu=swiglu,
        preshuffle=preshuffle,
    )


@pytest.fixture(scope="module", params=SHAPES, ids=str)
def edge_experts(request, swiglu):
    # Both ends of the range the decode covers (2 .. 252), and both parities.
    inter, preshuffle = request.param
    return _experts(
        seed=1,
        inter=inter,
        preshuffle=preshuffle,
        scale_codes=(2, 3, 120, 121, 251, 252),
        swiglu=swiglu,
        identity=True,
    )


@pytest.fixture(scope="module", params=SHAPES, ids=str)
def all_experts(request, swiglu):
    # As many experts as the model has: the slot table gives a lane two of them.
    inter, preshuffle = request.param
    return _experts(
        seed=2,
        inter=inter,
        preshuffle=preshuffle,
        scale_codes=range(116, 122),
        swiglu=swiglu,
        count=MAX_EXPERTS,
    )


# Experts on both sides of every boundary of the slot table's prefix sum,
# 4, 2, 3 and 5 of them in the four rows of 16 lanes, for either expert of a lane.
_BOUNDARY_ROWS = (
    (0, 16, 32, 48),
    (1, 31, 47, 63),
    (2, 33, 49, 64),
    (15, 50, 65, 80),
    (51, 66, 95, 96),
    (79, 100, 111, 112),
    (113, 114, 115, 127),
    (0, 64, 127, 48),
)


# topk_ids int32 and topk_weights f32, both [rows, 4].
def _route(rows: int, pattern: str, seed: int, count: int = EXPERTS):
    g = torch.Generator().manual_seed(seed)
    if pattern == "same":
        ids = torch.arange(TOP_K).repeat(rows, 1)
    elif pattern == "split":  # every expert once in two rows
        ids = (torch.arange(rows)[:, None] % 2) * TOP_K + torch.arange(TOP_K)
    elif pattern == "boundaries":
        ids = torch.tensor(
            [_BOUNDARY_ROWS[r % len(_BOUNDARY_ROWS)] for r in range(rows)]
        )
    else:
        ids = torch.stack(
            [torch.randperm(count, generator=g)[:TOP_K] for _ in range(rows)]
        )
    weights = torch.rand(rows, TOP_K, generator=g) + 0.05
    return ids.to(torch.int32).cuda(), weights.cuda()


# Routing that sends every row to expert 0 alone, with weight 1.
def _only_expert_0(rows: int):
    ids = torch.arange(TOP_K, dtype=torch.int32).repeat(rows, 1).cuda()
    weights = torch.zeros((rows, TOP_K), device="cuda")
    weights[:, 0] = 1.0
    return ids, weights


def _clamped_swiglu_oai(gate_up: torch.Tensor) -> torch.Tensor:
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        _clamped_swiglu_oai as stock_swiglu,
    )

    swiglu = stock_swiglu(
        gate_up, intermediate_size=gate_up.shape[1] // 2, alpha=ALPHA, limit=LIMIT
    )
    return swiglu.to(torch.bfloat16)


def _plain_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    from sgl_kernel import silu_and_mul

    shape = len(gate_up), gate_up.shape[1] // 2
    out = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    silu_and_mul(gate_up.contiguous(), out)
    return out


# What the triton_kernels path applies to a BF16 gate/up product.
_SWIGLU = {"oai": _clamped_swiglu_oai, "plain": _plain_swiglu}


# The kernel's first two launches alone: the SwiGLU of the gate/up product,
# BF16 [4 S, I] in K order, zeros for a pair without a slot.
def _gate_up(*, layer, x, ids, weights) -> torch.Tensor:
    from sglang.kernels.ops.moe.w4a16_experts_gfx942._isa import tab_words

    rows, pairs = x.shape[0], x.shape[0] * TOP_K
    stream = torch.cuda.current_stream()
    gam = weights.to(torch.float32).contiguous()
    tab = torch.zeros(tab_words(pairs), dtype=torch.int32, device="cuda")
    xp = torch.empty_like(x)
    act = torch.zeros((pairs, layer.inter), dtype=torch.bfloat16, device="cuda")
    k = layer.kernels
    k.prep(
        ids.data_ptr(), gam.data_ptr(), x.data_ptr(), tab.data_ptr(), xp.data_ptr(),
        rows, stream,
    )  # fmt: skip
    k.gate_up(
        layer.w13, layer.s13, xp.data_ptr(), tab.data_ptr(), layer.act_table.data_ptr(),
        act.data_ptr(), stream,
    )  # fmt: skip
    torch.cuda.synchronize()
    natural = [K_ORDER.index(k8) for k8 in range(8)]
    return act.view(pairs, -1, 8)[:, :, natural].reshape(pairs, layer.inter)


@pytest.mark.parametrize("rows,pattern", [(2, "split"), (48, "rand")])
def test_gate_up_of_a_one_hot_activation_is_the_swiglu_of_a_weight_column(
    experts, rows, pattern
):
    # A one-hot activation makes the gate/up product a weight column, exactly;
    # two rows of disjoint experts take the one-pair form, 48 rows the 16-column one.
    g = torch.Generator().manual_seed(rows)
    ids, weights = _route(rows, pattern, seed=rows)
    gate_up_of = [_values(experts, e)[0] for e in range(experts.count)]
    for _ in range(4):
        hot = torch.randint(0, HIDDEN, (rows,), generator=g).cuda()
        x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        # 64 spreads these weights over the range where SwiGLU tells them apart.
        x[torch.arange(rows), hot] = 64.0
        act = _gate_up(layer=experts.layer, x=x, ids=ids, weights=weights)
        columns = torch.stack(
            [gate_up_of[int(e)][:, hot[t]] for t in range(rows) for e in ids[t]]
        )
        want = experts.swiglu((64.0 * columns).to(torch.bfloat16))
        assert torch.equal(act.float(), want.float())


# A BF16 gate whose SwiGLU with this up is exactly 1.
def _unit_gate(swiglu, up: float) -> float:
    gates = torch.arange(1.0, 1.5, 1 / 128, device="cuda").to(torch.bfloat16)
    gate_up = torch.zeros((1, 2 * INTERS[0]), dtype=torch.bfloat16, device="cuda")
    gate_up[0, : len(gates)] = gates
    gate_up[0, INTERS[0] :] = up
    unit = gates[swiglu(gate_up)[0, : len(gates)] == 1.0]
    assert len(unit) > 0
    return float(unit[0])


def test_block_of_a_one_hot_activation_is_a_down_weight_column(edge_experts):
    # Expert 0's gate/up weight is the identity; with one gate that SwiGLU maps to 1,
    # the block's output is one column of its down weight, exactly.
    rows = 64
    g = torch.Generator().manual_seed(7)
    ids, weights = _only_expert_0(rows)
    up = 0.0 if edge_experts.swiglu is _clamped_swiglu_oai else 1.0
    gate = _unit_gate(edge_experts.swiglu, up)
    down = _values(edge_experts, 0)[1]
    for _ in range(4):
        hot = torch.randint(0, edge_experts.inter, (rows,), generator=g).cuda()
        x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
        x[torch.arange(rows), hot] = gate
        x[torch.arange(rows), edge_experts.inter + hot] = up
        out = w4a16_experts_gfx942(
            layer=edge_experts.layer, x=x, topk_ids=ids, topk_weights=weights
        )
        assert torch.equal(out.double(), down[:, hot].T)


@pytest.mark.parametrize("rows", [1, 43])
def test_swiglu_is_identical_to_the_stock_one_on_every_bf16_gate(edge_experts, rows):
    # Expert 0's identity weight makes the gate/up product x itself, on every BF16 gate;
    # 1 row takes the one-pair form of the launch, 43 rows the 16-column form.
    inter = edge_experts.inter
    bits = torch.arange(1 << 16, dtype=torch.int32, device="cuda")
    gates = bits.to(torch.int16).view(torch.bfloat16)
    # An infinite activation would turn every row's sum into NaN.
    gates = gates[torch.isfinite(gates.float())]
    gates = torch.cat([gates, gates.new_zeros((-len(gates)) % inter)]).view(-1, inter)
    ids, weights = _only_expert_0(rows)
    layer = edge_experts.layer
    for up in (0.0, 1.0, 0.37109375, -2.75, 6.5, -9.0, 123.0):
        for first in range(0, len(gates), rows):
            chunk = gates[first : first + rows]
            x = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device="cuda")
            x[: len(chunk), :inter] = chunk
            x[: len(chunk), inter : 2 * inter] = up
            act = _gate_up(layer=layer, x=x, ids=ids, weights=weights)[::TOP_K]
            want = edge_experts.swiglu(x[:, : 2 * inter])
            # By value: the product of a -0 activation is +0.
            assert torch.equal(act.float(), want.float()), (up, first)


# The block in float64 with the kernel's rounding points: BF16 after gate/up,
# the stock SwiGLU, f32 after down, the top-k sum in order, a repeated expert twice.
def _reference(*, experts, x, ids, weights):
    rows = x.shape[0]
    terms = torch.zeros((rows, TOP_K, HIDDEN), dtype=torch.float32, device="cuda")
    routed = (ids >= 0) & (weights != 0)
    for e in ids[routed].unique().tolist():
        gate_up_weight, down_weight = _values(experts, e)
        for token, j in ((ids == e) & routed).nonzero().tolist():
            gate_up = (gate_up_weight @ x[token].double()).to(torch.bfloat16)
            act = experts.swiglu(gate_up[None])[0]
            term = (down_weight @ act.double()) * weights[token, j].double()
            terms[token, j] = term.float()
    out = terms[:, 0]
    for j in range(1, TOP_K):
        out = out + terms[:, j]
    return out.to(torch.bfloat16)


# Every row alone: in the norm of a batch, a lost row of a low routing weight is noise.
# The largest relative error of a row is 1.8e-3 over 96 random batches a width.
def _assert_rows_match(got, want):
    error = (got.double() - want.double()).norm(dim=1)
    limit = 0.01 * want.double().norm(dim=1) + 1e-4  # the floor is for a zero row
    assert bool((error <= limit).all()), "a row is off"


def _assert_block_matches(*, experts, x, ids, weights):
    got = w4a16_experts_gfx942(
        layer=experts.layer, x=x, topk_ids=ids, topk_weights=weights
    )
    want = _reference(experts=experts, x=x, ids=ids, weights=weights)
    assert got.dtype == torch.bfloat16 and got.shape == want.shape
    assert bool(torch.isfinite(got.float()).all())
    routed = ((ids >= 0) & (weights != 0)).any(dim=1)
    # A row with no routed pair is exactly zero, not merely small.
    assert bool((got[~routed] == 0).all())
    _assert_rows_match(got[routed], want[routed])
    if bool(routed.any()):
        g64, w64 = got[routed].double(), want[routed].double()
        # The two products differ by f32 reassociation, which can flip a BF16 rounding
        # before the SwiGLU. Over 48 random batches a width: up to 5.1e-4 (at 384 columns,
        # where the stock triton_kernels path has 2.1e-4) and 2.9% (at 768, as that path).
        # The fixed batches of these tests stay above 99% at 768 columns.
        # One routing weight off by 1% is 1.2e-3; a row routed to other experts 0.4.
        assert float((g64 - w64).norm() / w64.norm()) < 1e-3
        same = (got[routed].view(torch.int16) == want[routed].view(torch.int16)).sum()
        min_same = 0.99 if experts.inter == 768 else 0.96
        # A flipped rounding before the down product moves its token's whole output, and
        # one or two rows do not average that out: 92.4% at the least here.
        min_same = min_same if x.shape[0] > 2 else 0.9
        assert int(same) >= min_same * got[routed].numel()


def _rows_of(pattern: str):
    # 17 rows on the same experts: a slot of 16 pairs and a slot of one.
    return {"split": (1, 2), "same": (16, 17), "rand": (3, 8, 33, 64)}[pattern]


@pytest.mark.parametrize(
    "rows,pattern",
    [(rows, p) for p in ("split", "same", "rand") for rows in _rows_of(p)],
)
@pytest.mark.parametrize("unrouted", ["none", "padded", "other-rank", "repeat"])
def test_block_matches_a_float64_reference(experts, rows, pattern, unrouted):
    ids, weights = _route(rows, pattern, seed=rows)
    g = torch.Generator().manual_seed(100 + rows)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    if unrouted == "padded":  # what a padded batch adds: expert 0, weight 0
        ids[rows // 2 :] = 0
        weights[rows // 2 :] = 0.0
    elif unrouted == "other-rank":  # expert parallelism: experts another rank owns
        ids.view(-1)[::3] = -1
    elif unrouted == "repeat":  # no router does this; both weights must count
        ids[::2, 2] = ids[::2, 0]
    _assert_block_matches(experts=experts, x=x, ids=ids, weights=weights)


def test_a_row_with_one_low_weight_local_expert_is_not_lost(experts):
    # Expert parallelism can leave a row one local expert of a low weight.
    rows = 64
    ids, weights = _route(rows, "rand", seed=rows)
    ids[-1] = torch.tensor([0, -1, -1, -1])
    weights[-1] = 1 / 256
    g = torch.Generator().manual_seed(600)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    _assert_block_matches(experts=experts, x=x, ids=ids, weights=weights)
    # The check that passed above fails when that row's output is lost.
    want = _reference(experts=experts, x=x, ids=ids, weights=weights)
    lost = want.clone()
    lost[-1] = 0
    with pytest.raises(AssertionError, match="a row is off"):
        _assert_rows_match(lost, want)


# The entry's four launches over buffers that start as NaN, the table as -1;
# whatever a launch reads that none has written shows in the output.
def _block_over_nan_buffers(*, layer, x, ids, weights) -> torch.Tensor:
    from sglang.kernels.ops.moe.w4a16_experts_gfx942._isa import tab_words

    rows, pairs = x.shape[0], x.shape[0] * TOP_K
    stream = torch.cuda.current_stream()
    gam = weights.to(torch.float32).contiguous()
    nan = float("nan")
    tab = torch.full((tab_words(pairs),), -1, dtype=torch.int32, device="cuda")
    xp = torch.full_like(x, nan)
    act = torch.full((pairs, layer.inter), nan, dtype=torch.bfloat16, device="cuda")
    down = torch.full((pairs, HIDDEN), nan, dtype=torch.float32, device="cuda")
    out = torch.full((rows, HIDDEN), nan, dtype=torch.bfloat16, device="cuda")
    k = layer.kernels
    k.prep(
        ids.data_ptr(), gam.data_ptr(), x.data_ptr(), tab.data_ptr(), xp.data_ptr(),
        rows, stream,
    )  # fmt: skip
    k.gate_up(
        layer.w13, layer.s13, xp.data_ptr(), tab.data_ptr(), layer.act_table.data_ptr(),
        act.data_ptr(), stream,
    )  # fmt: skip
    k.down(
        layer.w2, layer.s2, act.data_ptr(), tab.data_ptr(), ids.data_ptr(),
        gam.data_ptr(), down.data_ptr(), stream,
    )  # fmt: skip
    k.sum(down.data_ptr(), ids.data_ptr(), gam.data_ptr(), out.data_ptr(), rows, stream)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("unrouted", ["padded", "other-rank", "repeat"])
def test_no_launch_reads_what_none_has_written(experts, unrouted):
    # The entry's buffers are uninitialized and a pair without a slot has no row there;
    # NaN buffers show a read that would otherwise pass or fail by the allocator.
    rows = 8
    ids, weights = _route(rows, "rand", seed=17)
    g = torch.Generator().manual_seed(500)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    if unrouted == "padded":
        ids[rows // 2 :] = 0
        weights[rows // 2 :] = 0.0
    elif unrouted == "other-rank":
        ids.view(-1)[::3] = -1
    elif unrouted == "repeat":
        ids[::2, 2] = ids[::2, 0]
    out = _block_over_nan_buffers(layer=experts.layer, x=x, ids=ids, weights=weights)
    assert bool(torch.isfinite(out.float()).all())
    entry = w4a16_experts_gfx942(
        layer=experts.layer, x=x, topk_ids=ids, topk_weights=weights
    )
    assert torch.equal(out.view(torch.int16), entry.view(torch.int16))


@pytest.mark.parametrize("rows,pattern", [(8, "boundaries"), (8, "rand"), (64, "rand")])
def test_block_matches_a_float64_reference_over_128_experts(all_experts, rows, pattern):
    # Only the slot table's build depends on the expert index; with 8 experts,
    # the second expert of a lane and the prefix sum across rows of lanes stay idle.
    ids, weights = _route(rows, pattern, seed=rows, count=all_experts.count)
    g = torch.Generator().manual_seed(200 + rows)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    _assert_block_matches(experts=all_experts, x=x, ids=ids, weights=weights)


def test_ids_and_weights_of_other_dtypes_and_strides_give_the_same_bits(experts):
    rows = 8
    ids, weights = _route(rows, "rand", seed=5)
    # BF16 values, so that the f32 and the BF16 tensor carry the same weights.
    weights = weights.to(torch.bfloat16)
    g = torch.Generator().manual_seed(400)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    want = w4a16_experts_gfx942(
        layer=experts.layer, x=x, topk_ids=ids, topk_weights=weights.float()
    )

    def strided(t):
        return torch.stack([t, t], dim=-1)[..., 0]

    for these_ids in (ids.to(torch.int64), strided(ids)):
        for these_weights in (weights, weights.float(), strided(weights.float())):
            got = w4a16_experts_gfx942(
                layer=experts.layer,
                x=strided(x),
                topk_ids=these_ids,
                topk_weights=these_weights,
            )
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("rows", [1, 8, 64])
def test_cuda_graph_replays_are_bit_identical_to_eager(experts, rows):
    # Replays whose routing and slot count change catch a table baked in at capture,
    # host work that depends on the routing, and a step that leans on the last one.
    g = torch.Generator().manual_seed(300 + rows)
    ids, weights = _route(rows, "rand", seed=rows)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    static = dict(x=x.clone(), topk_ids=ids.clone(), topk_weights=weights.clone())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = w4a16_experts_gfx942(layer=experts.layer, **static)
    steps = ("rand", "same", "rand", "padded", "split", "rand", "other-rank", "rand")
    for step, pattern in enumerate(steps):
        named = pattern if pattern in ("same", "split") else "rand"
        new_ids, new_weights = _route(rows, named, seed=1000 * (step + 1) + rows)
        if pattern == "padded":
            new_ids[rows // 2 :] = 0
            new_weights[rows // 2 :] = 0.0
        elif pattern == "other-rank":
            new_ids.view(-1)[::3] = -1
        new_x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
        new = dict(x=new_x, topk_ids=new_ids, topk_weights=new_weights)
        for name, value in new.items():
            static[name].copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        eager = w4a16_experts_gfx942(layer=experts.layer, **new)
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16)), step


# The layers whose larger batches run in AITER's grouped GEMMs.
@pytest.fixture(scope="module", params=GROUPED_INTERS)
def grouped_experts(request, swiglu):
    limit = LIMIT if swiglu == "oai" else None
    if not grouped.covers(request.param, ALPHA, limit):
        pytest.skip("this AITER has no BF16 x MXFP4 grouped GEMMs")
    return _experts(
        seed=3,
        inter=request.param,
        scale_codes=range(116, 122),
        swiglu=swiglu,
        preshuffle=True,
    )


def _grouped(experts, x, ids, weights):
    limit = LIMIT if experts.oai else None
    return grouped.grouped_experts_gfx942(
        experts.layer, x, ids, weights, num_experts=experts.count, limit=limit
    )


# The experts in float64 with no rounding on the way: [rows, 6144].
def _exact(*, experts, x, ids, weights):
    out = torch.zeros((x.shape[0], HIDDEN), dtype=torch.float64, device="cuda")
    for e in ids[ids >= 0].unique().tolist():
        gate_up_weight, down_weight = _values(experts, e)
        token, j = (ids == e).nonzero(as_tuple=True)
        gate, up = (x[token].double() @ gate_up_weight.T).chunk(2, dim=1)
        if experts.oai:
            gate, up = gate.clamp(max=LIMIT), up.clamp(min=-LIMIT, max=LIMIT)
            act = gate * torch.sigmoid(ALPHA * gate) * (up + 1)
        else:
            act = torch.nn.functional.silu(gate) * up
        rows = (act @ down_weight.T) * weights[token, j].double()[:, None]
        out.index_add_(0, token, rows)
    return out


# A row count on either side of every tile change.
@pytest.mark.parametrize("rows", [33, 96, 97, 128, 129, 256, 257, 600, 5000])
@pytest.mark.parametrize("pattern", ["rand", "same", "padded", "zeros", "other-rank"])
def test_grouped_batches_match_an_exact_reference(grouped_experts, rows, pattern):
    ids, weights = _route(rows, "same" if pattern == "same" else "rand", seed=rows)
    if pattern == "padded":  # as the router marks the rows of a padded batch
        ids[rows // 2 :] = -1
        weights[rows // 2 :] = 0.0
    elif pattern == "zeros":
        ids[rows // 2 :] = 0
        weights[rows // 2 :] = 0.0
    elif pattern == "other-rank":
        ids.view(-1)[::3] = -1
    g = torch.Generator().manual_seed(600 + rows)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    batch = dict(x=x, ids=ids, weights=weights)
    # What the sort drops is never written: leave NaN where the allocator takes it from.
    stale = torch.full(
        (TOP_K * rows, HIDDEN), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    del stale
    got = _grouped(grouped_experts, **batch)
    want = _exact(experts=grouped_experts, **batch)
    assert got.dtype == torch.bfloat16 and got.shape == want.shape
    # BF16 keeps 8 bits: rounding every element to it alone moves the norm by 1.7e-3.
    # A row routed to other experts moves it by 0.4.
    error = float((got.double() - want).norm() / want.norm())
    assert error < 6e-3
    unrouted = ((ids < 0) | (weights == 0)).all(dim=1)
    assert bool((got[unrouted] == 0).all())


@pytest.mark.parametrize("rows", [65, 300])
def test_grouped_cuda_graph_replays_are_bit_identical_to_eager(grouped_experts, rows):
    g = torch.Generator().manual_seed(700 + rows)

    def batch(seed, pattern="rand"):
        ids, weights = _route(rows, pattern, seed=seed)
        x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
        return dict(x=x, ids=ids, weights=weights)

    static = batch(0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _grouped(grouped_experts, **static)
    for seed, pattern in enumerate(("rand", "same", "split", "rand"), start=1):
        new = batch(seed, pattern)
        for name, value in new.items():
            static[name].copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        eager = _grouped(grouped_experts, **new)
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16)), seed


def test_grouped_batches_past_the_pass_limit_are_cut(grouped_experts, monkeypatch):
    rows = 200
    ids, weights = _route(rows, "rand", seed=9)
    g = torch.Generator().manual_seed(9)
    x = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16).cuda()
    monkeypatch.setattr(grouped, "MAX_PASS_ROWS", 80)
    got = _grouped(grouped_experts, x, ids, weights)
    want = _exact(experts=grouped_experts, x=x, ids=ids, weights=weights)
    assert got.shape == want.shape
    assert float((got.double() - want).norm() / want.norm()) < 6e-3


def test_grouped_batches_at_the_pass_limit(grouped_experts):
    limit = grouped.MAX_PASS_ROWS
    ids, weights = _route(limit + 1, "rand", seed=11)
    g = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn((limit + 1, HIDDEN), generator=g, device="cuda").to(torch.bfloat16)

    def run(rows):
        return _grouped(grouped_experts, x[rows], ids[rows], weights[rows])

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    one_pass = run(slice(0, limit))
    peak = torch.cuda.max_memory_allocated() - before
    # The pairs' rows, their activations, one output; the sort's tables are small.
    slots = limit * TOP_K + (grouped_experts.count + 1) * 64
    buffers = 2 * (limit * TOP_K * HIDDEN + slots * grouped_experts.inter)
    output = 2 * limit * HIDDEN
    assert peak < buffers + output + output // 4

    # One row more is a second pass, and changes nothing in the first.
    two_passes = run(slice(0, limit + 1))
    assert torch.equal(two_passes[:limit], one_pass)
    assert torch.equal(two_passes[limit:], run(slice(limit, limit + 1)))
    want = _exact(experts=grouped_experts, x=x, ids=ids, weights=weights)
    assert float((two_passes.double() - want).norm() / want.norm()) < 6e-3
    _assert_rows_match(two_passes, want)


@pytest.mark.parametrize("swiglu", ["oai"], indirect=True)  # prepares its own
@pytest.mark.parametrize(
    "change",
    [
        "hidden",
        "intermediate",
        "top_k",
        "experts",
        "layout",
        "strides",
        "offset",
        "w13 rows",
        "s13 scale 1",
        "s13 scale 253",
        "s2 scale 1",
        "s2 scale 253",
        "s2 scale 255",
        "limit",
        "limit without alpha",
        "alpha without limit",
    ],
)
def test_prepare_rejects_what_the_kernel_does_not_cover(experts, change):
    w13, s13, w2, s2 = experts.packed
    packed, changes = experts.packed, {}
    if change == "hidden":
        changes["hidden_size"] = 4096
    elif change == "intermediate":  # MiniMax-M3.1 on one GPU, in a valid layout
        packed = tuple(
            torch.full((1, n, k), 120, dtype=torch.uint8, device="cuda")
            for n, k in ((6144, 3072), (6144, 192), (HIDDEN, 1536), (HIDDEN, 96))
        )
    elif change == "top_k":
        changes["top_k"] = 8
    elif change == "experts":  # one more than the slot table's lanes stand for
        more = torch.arange(MAX_EXPERTS + 1, device="cuda") % experts.count
        packed = tuple(t[more] for t in experts.packed)
    elif change == "layout":  # row-major bytes without triton_kernels' transpose
        changes["w13"] = w13
    elif change == "strides":  # the same shape over a copy that is not row-major
        changes["w13"] = w13.transpose(1, 2).contiguous()
    elif change == "offset":  # the same view, not at the start of its storage
        changes["w13"] = torch.cat([w13[:1], w13])[1:].transpose(1, 2)
    elif change == "w13 rows":  # the same bytes, said to hold gate and up rows in turn
        changes["w13_rows"] = "gate and up rows interleaved"
    elif "scale" in change:  # the BF16 decode is exact for 2 .. 252 alone
        which, _, code = change.split()
        scales = {"s13": s13, "s2": s2}[which].clone()
        scales[0, 0, 0] = int(code)
        changes[which] = scales.transpose(1, 2)
    elif change == "limit":  # torch would clamp at the BF16 of 7.3, the kernel at 7.3
        changes["limit"] = 7.3
    elif change == "limit without alpha":  # a clamped SiLU, not SwiGLU-OAI
        changes["alpha"] = None
    elif change == "alpha without limit":
        changes["limit"] = None
    assert _prepare(packed, **changes) is None


@pytest.mark.parametrize("swiglu", ["oai"], indirect=True)  # prepares its own
def test_a_build_that_fails_is_warned_about_once_and_not_retried(
    experts, monkeypatch, caplog
):
    # A compiler that fails must not run again for every layer of the model,
    # and must not fail quietly.
    import sglang.kernels.ops.moe.w4a16_experts_gfx942 as package

    builds = []

    def broken_build(**kwargs):
        builds.append(kwargs)
        raise RuntimeError("no compiler")

    monkeypatch.setattr(package, "_build", broken_build)
    monkeypatch.setattr(package, "_compiled", {})
    with caplog.at_level(logging.WARNING, logger=package.__name__):
        assert _prepare(experts.packed) is None
        assert _prepare(experts.packed) is None
    assert len(builds) == 1
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert caplog.records[0].exc_info is not None


@pytest.mark.parametrize("swiglu", ["oai"], indirect=True)  # prepares its own
def test_a_missing_flydsl_or_aiter_is_a_reason_not_a_failure(
    experts, monkeypatch, caplog
):
    # An environment without FlyDSL keeps the layer on triton_kernels and says why,
    # without the traceback of a build that failed.
    import sglang.kernels.ops.moe.w4a16_experts_gfx942 as package

    monkeypatch.setitem(sys.modules, package.__name__ + "._isa", None)
    monkeypatch.setattr(package, "_compiled", {})
    with caplog.at_level(logging.INFO, logger=package.__name__):
        assert _prepare(experts.packed) is None
        assert _prepare(experts.packed) is None
    assert [r.levelname for r in caplog.records] == ["INFO"]
    assert "missing or too old" in caplog.records[0].getMessage()


@pytest.mark.parametrize("swiglu", ["oai"], indirect=True)  # prepares its own
def test_an_error_in_the_coverage_checks_is_not_swallowed(experts, monkeypatch):
    # A bug in the checks must fail the load, not turn into a quiet fallback.
    import sglang.kernels.ops.moe.w4a16_experts_gfx942 as package

    def broken_check(*args, **kwargs):
        raise TypeError("a bug in the checks")

    monkeypatch.setattr(package, "_row_major_bytes", broken_check)
    with pytest.raises(TypeError, match="a bug in the checks"):
        _prepare(experts.packed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
