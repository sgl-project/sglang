"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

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


_GFX942 = (
    torch.cuda.is_available()
    and torch.version.hip is not None
    and torch.cuda.get_device_properties().gcnArchName.startswith("gfx942")
)


@pytest.mark.skipif(not _GFX942, reason="the FNUZ tile is gfx942's path")
def test_mxfp8_fnuz_tile_matches_software_tile():
    """For every non-NaN e4m3fn byte under UE8M0 exponents up to 253, the gfx942
    FNUZ-conversion tile dequantizes to the software tile's value; only 0x80 (-0)
    reads as +0."""
    import triton
    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    @triton.jit
    def dump(W, WS, OUT, N, K: tl.constexpr, BN: tl.constexpr, FNUZ: tl.constexpr):
        cols = tl.program_id(0) * BN + tl.arange(0, BN)
        mask = cols < N
        if FNUZ:
            w = experts_hip._mxfp8_fnuz_tile(W, WS, 0, cols, mask, 0, N, K, BN, K)
        else:
            w = experts_hip._mxfp8_weight_tile(W, WS, 0, cols, mask, 0, N, K, BN, K)
        tl.store(OUT + cols[:, None] * K + tl.arange(0, K)[None, :], w, mask[:, None])

    n, k = 16, 256  # row r: every byte value (NaNs zeroed); scale exponents per row
    w = torch.arange(256, dtype=torch.uint8, device="cuda")
    w = torch.where((w & 0x7F) == 0x7F, 0, w).repeat(n, 1)
    exps = torch.tensor(
        [0, 1, 100, 117, 126, 127, 128, 140, 200, 250, 251, 252, 253, 253, 127, 127]
    )
    s = exps[:, None].repeat(1, k // 32).to(torch.uint8).cuda()
    assert experts_hip.fnuz_compatible(w, "weight")
    assert experts_hip.fnuz_compatible(s, "scale")
    out = [torch.empty(n, k, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    for fnuz, o in zip((False, True), out):
        dump[(1,)](w.view(torch.float8_e4m3fn)[None], s[None], o, n, k, n, fnuz)
    ref, got = out
    assert not ref.isnan().any() and torch.equal(ref, got)  # == treats -0 as +0
    differ = ref.view(torch.int16) != got.view(torch.int16)
    assert torch.equal(differ, w == 0x80)


def test_fnuz_compatible_rejects_nan_bytes_and_top_scales():
    """The load-time check keeps weights with an e4m3fn NaN byte (0x7F, 0xFF) or a
    UE8M0 exponent above 253 (whose doubled scale overflows) off the FNUZ tile."""
    from sglang.kernels.ops.moe.inkling2_experts_hip import fnuz_compatible

    w = torch.zeros(4, 64, dtype=torch.uint8, device="cuda")
    s = torch.full((4, 2), 253, dtype=torch.uint8, device="cuda")
    assert fnuz_compatible(w.view(torch.float8_e4m3fn), "weight")
    assert fnuz_compatible(s, "scale")
    for nan in (0x7F, 0xFF):
        bad = w.clone()
        bad[3, 63] = nan
        assert not fnuz_compatible(bad.view(torch.float8_e4m3fn), "weight")
    s[0, 1] = 254
    assert not fnuz_compatible(s, "scale")


@pytest.mark.skipif(not _GFX942, reason="the FNUZ tile is gfx942's path")
@pytest.mark.parametrize("tokens", [1, 8, 60, 300])
def test_expert_gemm_fnuz_matches_software_bitwise(tokens):
    """On weights fnuz_compatible accepts (with -0 bytes, and a column of only -0), the
    expert GEMM through the FNUZ tile is bitwise the software dequantization's, at
    decode and prefill tiles."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    torch.manual_seed(tokens)
    nexp, num_experts, n, k, top_k, start = 16, 64, 512, 1024, 8, 16
    w = (torch.randn(nexp, n, k, device="cuda") * 8).to(torch.float8_e4m3fn)
    w.view(torch.uint8)[:, :, ::7] = 0x80
    w.view(torch.uint8)[:, 5] = 0x80  # an output column whose every product is -0
    s = torch.randint(100, 150, (nexp, n, k // 32), device="cuda", dtype=torch.uint8)
    assert experts_hip.fnuz_compatible(w, "weight")
    xq = experts_sm90.fake_quantize_mxfp8(
        torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
    )
    ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    ids[0, 0] = start
    rows = ids.numel()
    cfg = experts_hip.default_config(rows, num_experts)
    route = experts_hip.route(ids.flatten(), start, nexp, num_experts, block_m=cfg.bm)
    out = [
        _sum_splits(
            experts_hip.expert_gemm(
                xq,
                w,
                s,
                route,
                n,
                top_k,
                torch.float32,
                rows,
                num_experts=num_experts,
                fnuz=fnuz,
            ),
            torch.float32,
        )
        for fnuz in (False, True)
    ]
    flat = ids.flatten().long()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    assert torch.equal(out[0][local].view(torch.int32), out[1][local].view(torch.int32))


def _fnuz_experts(monkeypatch):
    """MXFP8 experts as gfx942 holds them (no MFMA order), its FNUZ check on, and a
    checkpoint for them."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling_common import inkling2_moe as moe
    from sglang.test.inkling2_test_utils import precision_group

    monkeypatch.setattr(experts_hip, "FNUZ_CVT", True)
    monkeypatch.setattr(experts_hip, "MFMA_ORDER", False)
    monkeypatch.setattr(
        moe,
        "get_parallel",
        lambda: SimpleNamespace(
            moe_tp_rank=0, moe_tp_size=1, moe_ep_rank=0, moe_ep_size=1
        ),
    )
    prefix = "model.llm.layers.0.mlp.experts."
    names = [prefix + name + "_weight" for name in ("w13", "w2")]
    quant = Inkling2QuantConfig(
        {"model": {"parameter_groups": [precision_group("mxfp8", names)]}}
    )
    config = SimpleNamespace(
        hidden_size=64,
        intermediate_size=128,
        mlp_gate_softcap=4,
        mlp_up_softcap=25,
        num_experts_per_tok=2,
        route_scale=8.0,
    )
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        experts = moe.Inkling2Experts(config, 4, prefix, quant)
    checkpoint = {}
    for name, param in experts.named_parameters():
        if param.dtype == torch.uint8:
            value = torch.randint(120, 130, param.shape, device="cuda")
        else:
            value = torch.rand(param.shape, device="cuda") + 0.125
        checkpoint[name] = value.to(param.dtype)
    return experts, checkpoint


def test_fnuz_needs_a_post_load_check(monkeypatch):
    """Experts take the FNUZ tile only for bytes a post-load check has read, whether
    weight loaders or a sharded-state copy wrote them."""
    experts, checkpoint = _fnuz_experts(monkeypatch)
    for name, param in experts.named_parameters():
        param.weight_loader(param, checkpoint[name])
    assert not experts.fnuz_ok("w13") and not experts.fnuz_ok("w2")
    # sharded-state and remote loaders copy into the params, then run post-load
    experts.w13_scale.data[0, 0, 0] = 254
    experts.swizzle_nvfp4_scales()
    assert not experts.fnuz_ok("w13") and experts.fnuz_ok("w2")


@pytest.mark.parametrize("name,byte", [("w13_scale", 254), ("w2_weight", 0x7F)])
def test_fnuz_reload_cannot_break_an_eligible_expert(monkeypatch, name, byte):
    """Captured graphs keep the FNUZ tile, so bytes it cannot read are refused before
    the weight loader or a direct update writes them, and fail post-load otherwise."""
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        WeightUpdater,
    )
    from sglang.srt.runtime_context import get_parallel

    experts, checkpoint = _fnuz_experts(monkeypatch)
    for key, param in experts.named_parameters():
        param.weight_loader(param, checkpoint[key])
    experts.swizzle_nvfp4_scales()
    assert experts.fnuz_ok("w13") and experts.fnuz_ok("w2")

    param, good = experts.get_parameter(name), checkpoint[name].view(torch.uint8)
    bad = checkpoint[name].clone()
    bad.view(torch.uint8)[0, 0, 0] = byte
    with pytest.raises(ValueError, match="FNUZ"):
        param.weight_loader(param, bad)
    assert torch.equal(param.view(torch.uint8), good)

    updater = WeightUpdater(
        tp_rank=0,
        device="cuda",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: experts,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )
    with (
        patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ),
        patch(
            "sglang.srt.model_executor.model_runner_components.weight_updater.monkey_patch_torch_reductions"
        ),
        get_parallel().override(tp_size=1, tp_rank=0, pp_size=1, pp_rank=0),
    ):
        success, message = updater.update_weights_from_tensor(
            [(name, bad)], load_format="direct"
        )
        assert not success and "FNUZ" in message
        assert torch.equal(param.view(torch.uint8), good)
        success, message = updater.update_weights_from_tensor(
            [(name, checkpoint[name])], load_format="direct"
        )
        assert success, message

    param.data.copy_(bad)  # a sharded-state reload writes without a loader
    with pytest.raises(ValueError, match="FNUZ"):
        experts.swizzle_nvfp4_scales()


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
