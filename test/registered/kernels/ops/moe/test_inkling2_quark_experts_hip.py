"""Quark Inkling-2 on ROCm vs torch references: UINT4 experts on any gfx, MXFP4
experts and FP8 attention on gfx950."""

import collections
import contextlib
import gc
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.inkling_common import inkling2_moe as moe
from sglang.srt.models.inkling_common.inkling2_quark import (
    Inkling2QuarkExperts,
    Inkling2QuarkLayout,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.cpu_test_utils import native_w8a8_per_token_matmul
from sglang.test.kernels.gluon_moe_reference import (
    dequantize_weight,
    quantize_dequantize,
)
from sglang.test.kernels.moe_lora import rel_l2

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

GFX95 = is_gfx95_supported()
pytestmark = pytest.mark.skipif(not is_hip(), reason="needs an AMD GPU")
# MXFP4 (aiter's FP4 MFMA) and the FP8 attention path are gfx950 only; UINT4 runs on any
gfx95_only = pytest.mark.skipif(not GFX95, reason="needs an AMD gfx95x GPU")

H, I, TOP_K = 2304, 1152, 8  # hidden, intermediate, routed experts per token
GATE_CAP, UP_CAP, ROUTE_SCALE = 4.0, 25.0, 8.0  # the values of the model
CONFIG = SimpleNamespace(
    hidden_size=H,
    intermediate_size=I,
    mlp_gate_softcap=GATE_CAP,
    mlp_up_softcap=UP_CAP,
    num_experts_per_tok=TOP_K,
    route_scale=ROUTE_SCALE,
)
UINT4 = SimpleNamespace(expert_format="uint4_awq")
MXFP4 = SimpleNamespace(expert_format="mxfp4")
# UINT4: 16 experts (top-8 routing needs 8); the real 128 experts for the allocation check
E = 16
# relative L2 of the BF16 output / the FP32 sums; RDNA's WMMA sums in another order than
# CDNA's MFMA, which moves the BF16 roundings of the sums to 5.5e-4
CDNA = is_hip() and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx9")
UINT4_TOL, UINT4_TOL_SUMS = 1e-3, 5e-4 if CDNA else 1e-3
# MXFP4: aiter quantizes the activations to MXFP4 inside its kernels with the E8M0 scale
# ceil(log2(amax / 6)); Quark's recipe rounds some blocks one step differently. So aiter
# matches the oracle with the ceil rule (0.022-0.030 on real weights) and the oracle with
# Quark's rule only to 0.125-0.158; a layout error (gate/up order, shuffle) gives about 1.
CEIL_TOL, QUARK_TOL, BF16_ACT_MIN = 0.05, 0.2, 0.1  # BF16 activations are 0.21 away
REPEAT_TOL = 0.01  # two runs differ by BF16 rounding of aiter's output (2**-9)


# --- references and synthetic packed experts ---------------------------------------
def unpack_n8(packed):
    """int32 [..., R, C/8] AutoAWQ words -> [..., R, C] values 0..15 (nibble i holds
    column (0, 2, 4, 6, 1, 3, 5, 7)[i])."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    nibbles = (packed.unsqueeze(-1) >> shifts) & 0xF
    nibbles = nibbles[..., [0, 4, 1, 5, 2, 6, 3, 7]]
    return nibbles.reshape(*packed.shape[:-1], packed.shape[-1] * 8)


def dequant_uint4(weight, scale, zero_point):
    """weight [E, K, N/8], scale [E, K/128, N], zero_point [E, K/128, N/8] -> BF16
    [E, N, K], one expert at a time."""
    out = []
    for w, s, z in zip(weight, scale, zero_point):
        q, zp = unpack_n8(w).float(), unpack_n8(z).float()
        k, n = q.shape
        grouped = q.reshape(k // 128, 128, n) - zp[:, None]
        out.append((grouped * s.float()[:, None]).reshape(k, n).t().bfloat16())
    return torch.stack(out)


def synth_uint4(experts, n, k, seed):
    """Random words and zero points, positive scales with a full mantissa; `expected`
    is the dequantized BF16 [E, N, K]."""
    g = torch.Generator().manual_seed(seed)

    def words(*shape):
        return torch.randint(-(2**31), 2**31, shape, generator=g, dtype=torch.int32)

    scale = torch.rand(experts, k // 128, n, generator=g) * 0.06 + 0.002
    scale *= 1.0 + torch.rand(experts, k // 128, n, generator=g) * 1e-3
    data = {
        "weight": words(experts, k, n // 8),
        "scale": scale,
        "weight_zero_point": words(experts, k // 128, n // 8),
    }
    data = {name: tensor.cuda() for name, tensor in data.items()}
    data["expected"] = dequant_uint4(
        data["weight"], data["scale"], data["weight_zero_point"]
    )
    return data


def synth_mxfp4(experts, n, k, seed):
    """Random codes and E8M0 bytes in the range of the real exports."""
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (experts, n, k // 2), generator=g, dtype=torch.uint8)
    scale = torch.randint(
        118, 125, (experts, n, k // 32), generator=g, dtype=torch.uint8
    )
    weight, scale = weight.cuda(), scale.cuda()
    # E2M1 times a power of two: exact in BF16
    expected = dequantize_weight(weight, scale).bfloat16()
    return {"weight": weight, "scale": scale, "expected": expected}


def make_inputs(tokens, num_experts, seed, x_scale=1.0, outliers=False):
    """BF16 hidden states, FP32 route weights summing to the route scale, int32 ids."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, H, generator=g, device="cuda") * x_scale
    if outliers:
        x = x * torch.exp(torch.randn(H, generator=g, device="cuda"))
    weights = torch.rand(tokens, TOP_K, generator=g, device="cuda") + 0.25
    weights = ROUTE_SCALE * weights / weights.sum(1, keepdim=True)
    scores = torch.rand(tokens, num_experts, generator=g, device="cuda")
    ids = scores.topk(TOP_K, dim=1).indices.to(torch.int32)
    return x.bfloat16().contiguous(), weights.contiguous(), ids


def reference_grouped(x, expected, ids, gather_div, start=0):
    """float64 x[r // gather_div] @ W_e(r)^T for the rows r routed to the experts
    [start, start + E) of `expected` [E, N, K]; returns (y, local mask)."""
    flat = ids.flatten().long()
    local = (flat >= start) & (flat < start + expected.shape[0])
    ref = torch.zeros(
        flat.numel(), expected.shape[1], dtype=torch.float64, device="cuda"
    )
    for e in torch.unique(flat[local]).tolist():
        r = (flat == e).nonzero(as_tuple=True)[0]
        ref[r] = x[r // gather_div].double() @ expected[e - start].double().t()
    return ref, local


@contextlib.contextmanager
def ep_group(ep_size=1, ep_rank=0, all_reduce=None):
    """get_parallel() of one rank of an expert-parallel group."""
    group = SimpleNamespace(
        world_size=ep_size,
        rank_in_group=ep_rank,
        all_reduce=all_reduce or (lambda tensor: tensor),
    )
    with get_parallel().override(
        moe_tp_rank=0,
        moe_tp_size=1,
        moe_ep_rank=ep_rank,
        moe_ep_size=ep_size,
        moe_ep_group=group,
    ):
        yield


def build_experts(layout, num_experts, w13, w2):
    """The loaded Inkling2QuarkExperts of the current ep_group()."""
    experts = Inkling2QuarkExperts(CONFIG, num_experts, "", layout).to("cuda")
    part = slice(
        experts.ep_rank * experts.num_local_experts,
        (experts.ep_rank + 1) * experts.num_local_experts,
    )
    for name, data in (("w13", w13), ("w2", w2)):
        for key in ("weight", "scale", "weight_zero_point"):
            if key in data:
                getattr(experts, f"{name}_{key}").data.copy_(data[key][part])
    experts.finalize_load()
    return experts


def assert_no_weight_sized_allocation(run, experts, share):
    """`run()` peaks below `share` of the packed bytes and frees everything."""
    packed = sum(p.numel() * p.element_size() for p in experts.parameters())
    gc.collect()  # garbage of earlier tests must not be freed inside the window
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del result
    assert peak < share * packed, f"peak {peak} bytes, {peak / packed:.1%} of {packed}"
    assert torch.cuda.memory_allocated() - base == 0


# --- UINT4 experts ------------------------------------------------------------------
@pytest.fixture(scope="module")
def uint4():
    """(w13, w2) of 16 experts with full-mantissa F32 scales."""
    return synth_uint4(E, 2 * I, H, 31), synth_uint4(E, H, I, 37)


def uint4_oracle_sums(uint4, x, weights, ids, part=slice(0, E)):
    """FP32 per-token sums of the BF16 expert pipeline over the experts `part`."""
    w13, w2 = uint4
    gate_up, _ = reference_grouped(x, w13["expected"][part], ids, TOP_K, part.start)
    hidden = moe._capped_swiglu(
        gate_up.bfloat16().float(), weights.flatten(), GATE_CAP, UP_CAP
    )
    down, _ = reference_grouped(
        hidden.bfloat16().float(), w2["expected"][part], ids, 1, part.start
    )
    down = down.bfloat16().float().view(ids.shape[0], TOP_K, H)
    total = down[:, 0]
    for k in range(1, TOP_K):
        total = total + down[:, k]
    return total


@pytest.mark.parametrize("tokens", (1, 8, 48, 130, 513))  # split-K, BF16 out, 8 warps
def test_uint4_forward_equals_the_torch_pipeline(uint4, tokens):
    x, weights, ids = make_inputs(tokens, E, tokens, x_scale=0.25)
    ref_sums = uint4_oracle_sums(uint4, x, weights, ids)
    with ep_group():
        experts = build_experts(UINT4, E, *uint4)
        out = experts(x, weights, ids)
        routed = experts(x, weights, ids, combine=False)
    assert out.dtype == torch.bfloat16 and out.shape == (tokens, H)
    assert rel_l2(out, ref_sums.to(torch.bfloat16)) <= UINT4_TOL
    # combine=False: the FP32 sums in token order, identity src2dst, as the native path
    assert routed.rows.dtype == torch.float32 and routed.top_k == 1
    assert torch.equal(routed.src2dst, torch.arange(tokens, device="cuda").int())
    assert torch.equal(routed.rows.to(torch.bfloat16), out)
    assert rel_l2(routed.rows, ref_sums) <= UINT4_TOL_SUMS


@pytest.mark.parametrize("splits", (1, 3))
def test_uint4_swiglu_sums_the_partials_then_applies_the_route_weight(splits):
    """swiglu_bf16 on the w13 result (interleaved gate/up, source rows): the partials
    summed and rounded to BF16, the capped SwiGLU times the route weight, one BF16
    rounding; rows of other ranks' experts are not read."""
    tokens, start, num_local = 64, 4, 8
    x, gammas, ids = make_inputs(tokens, E, 7)
    rows = ids.numel()
    if splits == 1:
        acc = (torch.randn(1, rows, 2 * I, device="cuda") * 4).bfloat16()
        gate_up = acc[0].float()
    else:
        acc = torch.randn(splits, rows, 2 * I, device="cuda") * 2
        gate_up = acc.sum(0).bfloat16().float()
    flat = ids.flatten()
    local = (flat >= start) & (flat < start + num_local)
    acc[:, ~local] = float("nan")  # must not reach the routed rows
    out = experts_hip.swiglu_bf16(
        acc, flat, gammas.flatten(), start, num_local, (GATE_CAP, UP_CAP)
    )
    ref = moe._capped_swiglu(gate_up, gammas.flatten(), GATE_CAP, UP_CAP).bfloat16()
    assert out.dtype == torch.bfloat16 and out.shape == (rows, I)
    # within one BF16 rounding step: the kernel's exp and tanh are not torch's
    torch.testing.assert_close(out[local], ref[local], rtol=2**-7, atol=1e-5)


# one case per row of the config table (a rank of 16 of 128 experts), the model's w13
# and w2 shapes
GEMM_CASES = [
    (1, 2 * I, H), (8, H, I), (40, 2 * I, H), (130, H, I), (300, 2 * I, H), (513, H, I),
]  # fmt: skip


@pytest.mark.parametrize("tokens,n,k", GEMM_CASES)
def test_uint4_decoder_matches_the_dequant_oracle(tokens, n, k):
    """The tile (q - zp) * scale rounded once to BF16 times BF16 activations with FP32
    accumulation: the split-K partials summed in split order equal float64 on the
    dequantized weights up to summation order, and the result repeats bitwise."""
    data = synth_uint4(16, n, k, tokens)
    x = (torch.randn(tokens, k, device="cuda") * 2).bfloat16()
    ids = make_inputs(tokens, 128, tokens)[2]
    start, rows = 16, ids.numel()
    ids[0, 0] = start  # at least one row for this rank
    cfg = experts_hip.uint4_config(rows, 128)
    route = experts_hip.route(ids.flatten(), start, 16, 128, block_m=cfg.bm)

    def run():
        partials = experts_hip.expert_gemm(
            x, data["weight"], data["scale"], route, n, TOP_K, torch.float32, rows,
            num_experts=128, zero_point=data["weight_zero_point"],
        )  # fmt: skip
        total = partials[0].float()
        for part in partials[1:]:  # split order
            total = total + part
        return total

    out = run()
    ref, local = reference_grouped(x, data["expected"], ids, TOP_K, start)
    assert local.any() and rel_l2(out[local], ref[local]) <= 1e-5
    assert torch.equal(run()[local], out[local])


@pytest.mark.parametrize("tokens", (1, 64, 513))
def test_uint4_expert_parallel_ranks_add_up_to_the_full_result(uint4, tokens):
    x, weights, ids = make_inputs(tokens, E, tokens, x_scale=0.25)
    partial = []
    for rank in range(2):
        with ep_group(2, rank):
            experts = build_experts(UINT4, E, *uint4)
            partial.append(experts(x, weights, ids, combine=False).rows)
        part = slice(rank * E // 2, (rank + 1) * E // 2)
        expected = uint4_oracle_sums(uint4, x, weights, ids, part)
        assert rel_l2(partial[rank], expected) <= UINT4_TOL_SUMS
    full = uint4_oracle_sums(uint4, x, weights, ids)
    assert rel_l2(partial[0] + partial[1], full) <= UINT4_TOL_SUMS


@pytest.mark.parametrize("tokens", (1, 8, 64))
def test_uint4_decode_forward_allocates_no_weight_sized_scratch(tokens):
    """The first forward on the real 128 experts (545 MB) builds and keeps no
    weight-sized temporary: the scratch is at most 5.6 %, a BF16 copy of w2 15.6 %."""
    w13, w2 = synth_uint4(128, 2 * I, H, 1), synth_uint4(128, H, I, 2)
    with ep_group():
        experts = build_experts(UINT4, 128, w13, w2)
        x, weights, ids = make_inputs(tokens, 128, tokens, x_scale=0.25)
        assert_no_weight_sized_allocation(
            lambda: (experts(x, weights, ids), experts(x, weights, ids, combine=False)),
            experts,
            share=0.10,
        )


# --- MXFP4 experts ------------------------------------------------------------------
@pytest.fixture(scope="module")
def mxfp4():
    return synth_mxfp4(128, 2 * I, H, 1), synth_mxfp4(128, H, I, 2)


def mxfp4_oracle_sums(x, ids, gammas, mxfp4, *, rule="ceil", local=None):
    """FP32 sums [tokens, H] of the Quark recipe with the activation rule `rule` ("quark",
    "ceil" as aiter, "bf16" unquantized) over the experts `local` = (start, count)."""
    w13, w2 = (data["expected"] for data in mxfp4)
    local_ids = ids.long()
    if local is not None:
        start, count = local
        local_ids = torch.where(
            (local_ids >= start) & (local_ids < start + count), local_ids, -1
        )

    def quantize(value):
        if rule == "bf16":
            return value
        return quantize_dequantize(value, shared=rule == "quark").to(value.dtype)

    xq = quantize(x)
    down = torch.zeros(x.shape[0], TOP_K, H, dtype=torch.float32, device="cuda")
    for expert in torch.unique(local_ids).tolist():
        if expert < 0:
            continue
        token, k = (local_ids == expert).nonzero(as_tuple=True)
        gate_up = (xq[token].double() @ w13[expert].double().T).float().bfloat16()
        ones = torch.ones_like(gammas[token, k])  # the route weight comes after w2
        hidden = moe._capped_swiglu(gate_up, ones, GATE_CAP, UP_CAP)
        out = quantize(hidden).double() @ w2[expert].double().T
        down[token, k] = out.float().bfloat16().float()
    sums = torch.zeros(x.shape[0], H, dtype=torch.float32, device="cuda")
    for k in range(TOP_K):
        sums += down[:, k] * gammas[:, k : k + 1]
    return sums


@gfx95_only
@pytest.mark.parametrize("tokens", (1, 8, 64, 513, 4096))
def test_mxfp4_forward_equals_the_torch_pipeline(mxfp4, tokens):
    with ep_group():
        experts = build_experts(MXFP4, 128, *mxfp4)
        for seed, outliers in ((0, False), (1, True)):
            x, gammas, ids = make_inputs(
                tokens, 128, 1000 * seed + tokens, outliers=outliers
            )
            expected = mxfp4_oracle_sums(x, ids, gammas, mxfp4)
            sums = experts(x, gammas, ids, combine=False).rows
            assert sums.dtype == torch.float32 and torch.isfinite(sums).all()
            assert rel_l2(sums, expected) < CEIL_TOL
            assert (
                rel_l2(sums, experts(x, gammas, ids, combine=False).rows) < REPEAT_TOL
            )
            combined = experts(x, gammas, ids)  # combine=True: the sums in BF16
            assert combined.dtype == torch.bfloat16
            assert rel_l2(combined, sums) < REPEAT_TOL


@gfx95_only
@pytest.mark.parametrize("tokens", (1, 64))
def test_mxfp4_both_gemms_run_on_mxfp4_activations(mxfp4, tokens):
    """aiter falls back to BF16 activations when quant_dtype_a is not passed per call."""
    x, gammas, ids = make_inputs(tokens, 128, tokens)
    with ep_group():
        sums = build_experts(MXFP4, 128, *mxfp4)(x, gammas, ids, combine=False).rows
    assert (
        rel_l2(sums, mxfp4_oracle_sums(x, ids, gammas, mxfp4, rule="quark")) < QUARK_TOL
    )
    assert (
        rel_l2(sums, mxfp4_oracle_sums(x, ids, gammas, mxfp4, rule="bf16"))
        > BF16_ACT_MIN
    )


@gfx95_only
@pytest.mark.parametrize("tokens", (1, 64, 513))
def test_mxfp4_expert_parallel_ranks_add_up_to_the_full_result(mxfp4, tokens):
    x, gammas, ids = make_inputs(tokens, 128, tokens)
    partial = []
    for rank in range(2):
        with ep_group(2, rank):
            experts = build_experts(MXFP4, 128, *mxfp4)
            partial.append(experts(x, gammas, ids, combine=False).rows)
        expected = mxfp4_oracle_sums(x, ids, gammas, mxfp4, local=(rank * 64, 64))
        assert rel_l2(partial[rank], expected) < CEIL_TOL
    assert (
        rel_l2(partial[0] + partial[1], mxfp4_oracle_sums(x, ids, gammas, mxfp4))
        < CEIL_TOL
    )


@gfx95_only
def test_mxfp4_decode_forward_allocates_no_weight_sized_scratch(mxfp4):
    """No dequantized copy of the weights: one layer's w13 alone would be 1.36 GB."""
    with ep_group():
        experts = build_experts(MXFP4, 128, *mxfp4)
        for tokens in (1, 8, 64):
            x, gammas, ids = make_inputs(tokens, 128, tokens)
            assert_no_weight_sized_allocation(
                lambda: experts(x, gammas, ids, combine=False).rows, experts, 0.05
            )


@pytest.mark.skipif(GFX95, reason="gfx95x runs MXFP4")
def test_mxfp4_is_refused_with_one_clear_error_off_gfx950(mxfp4):
    with (
        ep_group(),
        pytest.raises(ValueError, match="need the FP4 matrix instructions"),
    ):
        build_experts(MXFP4, 128, *mxfp4)


# --- one graph-replay check for both formats ---------------------------------------
@pytest.mark.parametrize("fmt", ("uint4", pytest.param("mxfp4", marks=gfx95_only)))
@pytest.mark.parametrize("tokens", (1, 64))
def test_cuda_graph_replay_follows_new_inputs_and_nothing_syncs(
    fmt, tokens, uint4, mxfp4
):
    layout, data, num_experts = (
        (UINT4, uint4, E) if fmt == "uint4" else (MXFP4, mxfp4, 128)
    )
    static = [t.clone() for t in make_inputs(tokens, num_experts, 1, x_scale=0.25)]
    with ep_group():
        experts = build_experts(layout, num_experts, *data)
        experts(*static)  # compile outside the capture
        torch.cuda.set_sync_debug_mode("error")  # a prototype: not every sync is seen
        try:
            experts(*static)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            experts(*static)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = experts(*static)
        for seed in (1, 2, 3):  # same buffers, new tokens and routing
            for buf, new in zip(
                static, make_inputs(tokens, num_experts, seed, x_scale=0.25)
            ):
                buf.copy_(new)
            graph.replay()
            torch.cuda.synchronize()
            eager = experts(*static)
            if fmt == "uint4":
                assert torch.equal(out, eager)
            else:  # aiter's reduction order is not fixed: BF16 rounding only
                assert rel_l2(out, eager) < REPEAT_TOL


# --- FP8 attention -----------------------------------------------------------------
FP8_SPEC = dict(
    weight=dict(dtype="fp8_e4m3", qscheme="per_channel", ch_axis=0, symmetric=True),
    input_tensors=dict(
        dtype="fp8_e4m3", qscheme="per_channel", per_token=True, is_dynamic=True
    ),
)
# FP8 projections vs the FP8 reference; skipping the activation quantization is 1.9e-2
FP8_RELATIVE_L2, BF16_RELATIVE_L2 = 1e-2, 1e-3
PIECES = ("q", "k", "v", "r", "gate", "sinks")
FP8_PROJECTIONS = {"q": "wq_du", "k": "wk_dv", "v": "wv_dv", "gate": "gate_attn"}
BF16_PROJECTIONS = {"r": "wr_du", "sinks": "attn_sink_proj"}


@pytest.fixture(scope="module", params=(0, 5), ids=lambda layer_id: f"layer{layer_id}")
def attention(request):
    """(the loaded and post-processed AttnFP8 attention of a layer, its checkpoint tensors)."""
    from torch import nn

    from sglang.srt.configs.inkling2 import Inkling2ModelConfig
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling2 import Inkling2ForConditionalGeneration
    from sglang.srt.models.inkling_common.inkling2_attn import Inkling2Attention
    from sglang.srt.runtime_context import reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import parallel_scope, publish

    layer_id = request.param
    config = Inkling2ModelConfig(  # Inkling-2-Mini; the other fields take the defaults
        hidden_size=H, num_hidden_layers=24, num_attention_heads=24,
        intermediate_size=I, n_routed_experts=128, log_scaling_n_floor=8192,
        local_layer_ids=[i for i in range(24) if i % 6 != 5],
    )  # fmt: skip
    publish(ServerArgs(model_path="dummy"), role="test")
    layout = Inkling2QuarkLayout(
        SimpleNamespace(
            quant_config=dict(
                global_quant_config=dict(weight=dict(dtype="fp4")),
                layer_quant_config={"model.llm.layers.*.attn.wq_du": FP8_SPEC},
            ),
            is_prequantized=True,
            pack_method="reorder",
        )
    )
    with (
        parallel_scope(),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        attn = Inkling2Attention(
            config, layer_id, layer_id in config.local_layer_ids,
            prefix=f"llm.layers.{layer_id}.attn", quant_config=layout,
        )  # fmt: skip
    # random checkpoint tensors: FP8 weights with one BF16 scale per row, BF16 others
    sizes = dict(
        zip(
            ("wk_dv", "wv_dv", "wq_du", "wr_du", "gate_attn", "attn_sink_proj"),
            attn.split_sizes,
        )
    )
    sizes["wo_ud"] = None
    generator = torch.Generator().manual_seed(layer_id)
    tensors, base = {}, f"model.llm.layers.{layer_id}.attn."
    for name, rows in sizes.items():
        shape = (H, attn.wo_ud.input_size_per_partition) if rows is None else (rows, H)
        weight = (torch.randn(shape, generator=generator) * 0.02).bfloat16()
        if name in (*FP8_PROJECTIONS.values(), "wo_ud"):
            tensors[base + name + ".weight_scale"] = (
                torch.rand(shape[0], generator=generator) * 1e-3 + 1e-4
            ).bfloat16()
            weight = weight.to(torch.float8_e4m3fn)
        tensors[base + name + ".weight"] = weight
    for name, p in attn.named_parameters():  # everything else is zeros
        if not name.startswith(("kvqr", "wo_ud")):
            tensors[base + name] = torch.zeros(p.shape, dtype=p.dtype)
    target = Inkling2ForConditionalGeneration.__new__(Inkling2ForConditionalGeneration)
    nn.Module.__init__(target)
    target.visual, target.quant_config, target.llm = None, layout, nn.Module()
    layers = [nn.Module() for _ in range(layer_id + 1)]
    layers[layer_id].attn = attn
    target.llm.layers = nn.ModuleList(layers)
    target.load_weights(list(tensors.items()))
    DefaultModelLoader.postprocess_weights(target, torch.device("cuda"))
    yield attn, tensors, base
    reset_context()


@pytest.fixture
def fp8_calls(monkeypatch):
    """Call counts of the FP8 quantizer and GEMM functions."""
    calls = collections.Counter()

    def counted(name, function):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return function(*args, **kwargs)

        return wrapper

    for owner, name in [
        *((fp8_utils, n) for n in ("per_token_group_quant_fp8", "gemm_a8w8_bpreshuffle", "smallm_fp8_gemm", "_apply_fallback_scaled_mm")),
        (torch, "_scaled_mm"),
    ]:  # fmt: skip
        if getattr(owner, name, None) is not None:
            monkeypatch.setattr(owner, name, counted(name, getattr(owner, name)))
    return calls


def one_fp8_linear(calls):
    """One FP8 linear call: one activation quantizer, one FP8 GEMM, nothing else."""
    gemms = calls["gemm_a8w8_bpreshuffle"] + calls["_scaled_mm"]
    assert calls["per_token_group_quant_fp8"] == 1 and gemms == 1, dict(calls)
    assert sum(calls.values()) == 2, dict(calls)


def activations(tokens, columns, seed):
    """Hidden-state-like activations: per-token amplitudes and a few outlier channels."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, columns, generator=g)
    x *= 0.3 + 1.7 * torch.rand(tokens, 1, generator=g)
    x[:, torch.randperm(columns, generator=g)[:6]] *= 25.0
    return x.bfloat16().cuda()


def fp8_reference(x, weight, scale):
    """x [T, K], quantized to FP8 per token, against FP8 weight [N, K] with one scale
    per output channel."""
    x = x.float()
    token_scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    quantized = (x * (1.0 / token_scale)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return native_w8a8_per_token_matmul(
        quantized, weight, token_scale, scale.float(), None, torch.float32
    )


@gfx95_only
@pytest.mark.parametrize("tokens", (1, 8, 64, 513))
def test_fp8_attention_projections_match_the_fp8_reference(
    attention, fp8_calls, tokens
):
    """q, k, v, gate through the FP8 module, r and sinks BF16, from one stacked call;
    wo_ud on its own."""
    from sglang.srt.models.inkling_common.inkling2_attn_hip import apply_wo_ud

    attn, tensors, base = attention
    x = activations(tokens, H, seed=tokens)
    pieces = dict(zip(PIECES, attn._project_qkvr(x)))
    torch.cuda.synchronize()
    one_fp8_linear(fp8_calls)
    # views of one stacked output
    assert len({piece.stride() for piece in pieces.values()}) == 1
    for piece, name in FP8_PROJECTIONS.items():
        reference = fp8_reference(
            x,
            tensors[base + name + ".weight"].cuda(),
            tensors[base + name + ".weight_scale"].cuda(),
        )
        assert rel_l2(pieces[piece], reference) < FP8_RELATIVE_L2, piece
    for piece, name in BF16_PROJECTIONS.items():
        reference = F.linear(x, tensors[base + name + ".weight"].cuda())
        assert rel_l2(pieces[piece], reference) < BF16_RELATIVE_L2, piece
    fp8_calls.clear()
    weight, scale = (
        tensors[base + "wo_ud." + s].cuda() for s in ("weight", "weight_scale")
    )
    xo = activations(tokens, weight.shape[1], seed=100 + tokens)
    out = apply_wo_ud(attn.wo_ud, xo)
    torch.cuda.synchronize()
    one_fp8_linear(fp8_calls)
    assert rel_l2(out, fp8_reference(xo, weight, scale)) < FP8_RELATIVE_L2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
