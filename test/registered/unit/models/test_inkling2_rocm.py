"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism); its experts on
AITER's fused MoE: the load-time MXFP4 requantization and the output against an FP32 reference."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the ROCm kernels and dispatch Inkling2 runs on MI35x
register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)

H, HKV, D, EXT = 6, 1, 128, 1024
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def test_fused_kv_write_declines_translated_locs(monkeypatch):
    """A unified (translating) KV pool hands the batch virtual write locs, which the
    prologue must not scatter into: decode graph capture raised on them."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention import triton_backend

    monkeypatch.setattr(triton_backend, "_is_hip", True)
    k_buffer = torch.zeros(4, 1, 8, dtype=torch.bfloat16)
    v_buffer = torch.zeros(4, 1, 8, dtype=torch.bfloat16)
    kv_layers = SimpleNamespace(
        read=lambda layer_id: SimpleNamespace(kv=lambda: (k_buffer, v_buffer)),
        route=lambda layer_id: SimpleNamespace(sub_pool="full"),
    )
    layer = SimpleNamespace(
        layer_id=0, is_cross_attention=False, k_scale=None,
        tp_k_head_num=1, tp_v_head_num=1, qk_head_dim=8, v_head_dim=8,
    )  # fmt: skip
    batch = SimpleNamespace(
        out_cache_loc=torch.zeros(2, dtype=torch.int64), out_cache_loc_is_physical=True
    )
    for translating in (True, False):
        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(dtype=torch.bfloat16),
            kv_layers=kv_layers,
            use_mla=False,
            window_write_sub_pools=(),
            dcp_size=1,
            runner_ids=SimpleNamespace(is_translating=translating),
            _window_write_locs=lambda: None,
        )
        buffers = triton_backend.TritonAttnBackend.get_fused_kv_write_buffers(
            backend, layer, batch
        )
        if translating:
            assert buffers is None
        else:
            assert buffers[0] is k_buffer and buffers[1] is v_buffer
            assert torch.equal(buffers[2], batch.out_cache_loc)


@pytest.mark.parametrize("rows", [1, 64, 128])
def test_apply_wo_ud_matches_hipblaslt(rows):
    """Attention's wo_ud on ROCm at TP8 (K 768): aiter's Triton GEMM where it routes, up to
    64 rows, is within fp32 summation error of the exact product, as F.linear (hipBLASLt) is;
    larger batches keep the layer's own path."""
    from sglang.srt.models.inkling_common import inkling2_attn_hip

    if inkling2_attn_hip._aiter_a16w16 is None:
        pytest.skip("aiter's Triton GEMM needs gfx95")

    class OutProjection(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight, self.bias, self.calls = weight, None, 0

        def forward(self, x):
            self.calls += 1
            return torch.nn.functional.linear(x, self.weight), None

    torch.manual_seed(rows)
    wo_ud = OutProjection((torch.randn(4608, 768, device="cuda") * 0.03).bfloat16())
    w = wo_ud.weight.double()
    for scale in (1, 3):
        x = (torch.randn(rows, 768, device="cuda") * scale).bfloat16()
        out = inkling2_attn_hip.apply_wo_ud(wo_ud, x)
        if rows > 64:
            assert torch.equal(out, torch.nn.functional.linear(x, wo_ud.weight))
            continue
        # Both GEMMs sum the exact bf16 products in fp32, in an order that depends on the
        # kernel hipBLASLt picks, so they need not be bitwise equal. Bound the error against
        # fp64: twice the worst case of an fp32 sum over K, plus one bf16 ulp.
        ref = x.double() @ w.T
        fp32_sum = (x.double().abs() @ w.abs().T) * (2 * 768 * 2.0**-24)
        assert ((out.double() - ref).abs() <= fp32_sum + ref.abs() * 2.0**-7).all()
    assert wo_ud.calls == (0 if rows <= 64 else 2)


@pytest.mark.parametrize("aiter", [False, True])
@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [3, 40, 600])
def test_experts_load_in_mfma_order(monkeypatch, precision, tokens, aiter):
    """ROCm quantized experts load in MFMA order: their forward (Gluon at 6 and 80
    routed rows, the Triton MFMA-order tile at 1,200) is bitwise the same experts
    written in the checkpoint layout, and a reload rewrites the buffers in place.
    Where AITER's fused MoE applies, they load in checkpoint order instead, and a
    reload requantizes into the same buffers: the output matches experts freshly
    loaded from that checkpoint, up to stage 2's atomic accumulation order."""
    from types import SimpleNamespace

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling_common import inkling2_moe as moe
    from sglang.srt.models.inkling_common import inkling2_moe_aiter
    from sglang.test.inkling2_test_utils import precision_group

    if not experts_hip.MFMA_ORDER:
        pytest.skip("MFMA-order experts need gfx950 and Gluon")
    if aiter:
        pytest.importorskip("aiter")
    monkeypatch.setattr(inkling2_moe_aiter, "applies", lambda **kw: aiter)
    parallel = SimpleNamespace(
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
        moe_ep_group=SimpleNamespace(all_reduce=lambda x: x),
    )
    monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
    prefix = "model.llm.layers.0.mlp.experts."
    names = [prefix + name + "_weight" for name in ("w13", "w2")]
    quant = Inkling2QuantConfig(
        {"model": {"parameter_groups": [precision_group(precision, names)]}}
    )
    config = SimpleNamespace(
        hidden_size=256,
        intermediate_size=256,
        mlp_gate_softcap=4,
        mlp_up_softcap=25,
        num_experts_per_tok=2,
        route_scale=8.0,
    )
    torch.manual_seed(tokens)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        plain = moe.Inkling2Experts(config, 8, prefix, quant)
        loaded = moe.Inkling2Experts(config, 8, prefix, quant)
        assert loaded.aiter_layout == aiter
        x = torch.randn(tokens, 256)
        ids = torch.randint(0, 8, (tokens, 2), dtype=torch.int32)
        gammas = torch.rand(tokens, 2, dtype=torch.float32)
        buffers = [p.data_ptr() for p in loaded.parameters()]
        target = _model_around(monkeypatch, loaded, quant) if aiter else None
        # checkpoint layout, before any preparation rewrites the AITER experts' scales
        shapes = {
            name: torch.empty_like(value) for name, value in plain.named_parameters()
        }
        for load in range(2):
            checkpoint = {}
            for name, value in shapes.items():
                if name.endswith("outer_scale_denominator"):
                    checkpoint[name] = torch.full_like(value, 2688)
                elif value.dtype == torch.uint8:
                    # NVFP4 weights; MXFP8 ue8m0 scales near 1
                    checkpoint[name] = (
                        torch.randint_like(value, 0, 256)
                        if precision == "nvfp4"
                        else torch.randint_like(value, 120, 130)
                    )
                else:
                    checkpoint[name] = (torch.rand(value.shape) + 0.125).to(value.dtype)
            if not aiter:
                for name, value in plain.named_parameters():
                    value.copy_(checkpoint[name])
            if aiter:
                # through the model's load_weights, as a server load and reload run
                if load:
                    _check_failed_reloads_change_nothing(
                        monkeypatch, target, loaded, checkpoint, prefix, x, gammas, ids
                    )
                target.load_weights(_checkpoint_names(prefix, checkpoint))
                for name, value in loaded.named_parameters():
                    assert value.dtype == checkpoint[name].dtype, name
            else:
                for name, value in loaded.named_parameters():
                    value.weight_loader(value, checkpoint[name])
                loaded.swizzle_nvfp4_scales()
            if aiter:
                _check_aiter_reload(
                    moe,
                    config,
                    prefix,
                    quant,
                    loaded,
                    checkpoint,
                    x,
                    gammas,
                    ids,
                    load,
                    buffers,
                )
                buffers = [p.data_ptr() for p in loaded.parameters()]
                continue
            plain.swizzle_nvfp4_scales()
            assert [p.data_ptr() for p in loaded.parameters()] == buffers
            assert loaded.in_mfma_order("w13") and loaded.in_mfma_order("w2")
            assert not plain.in_mfma_order("w13") and not plain.in_mfma_order("w2")
            assert not torch.equal(loaded.w13_weight, plain.w13_weight)
            expected = plain(x, gammas, ids)
            actual = loaded(x, gammas, ids)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def _checkpoint_names(prefix, tensors):
    """(checkpoint name, tensor) pairs: the checkpoint calls an expert's w13_scale w13_weight_scale, and so on."""
    out = []
    for name, tensor in tensors.items():
        stem, _, suffix = name.partition("_")
        if suffix != "weight":
            name = f"{stem}_weight_{suffix}"
        out.append((prefix + name, tensor))
    return out


def _model_around(monkeypatch, experts, quant):
    """An Inkling2ForConditionalGeneration holding only these experts, for its load_weights.

    Built through its constructor: only the runtime context it reads (one process, language model only) and its
    language tower, here a single layer holding the experts, are stood in, and only while it is constructed."""
    from torch import nn

    from sglang.srt.models import inkling2

    llm = nn.Module()
    layer = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.experts = experts
    llm.layers = nn.ModuleList([layer])
    config = SimpleNamespace(
        text_config=SimpleNamespace(num_layer_visits=1), vision_config=None
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            inkling2,
            "get_parallel",
            lambda: SimpleNamespace(
                pp_group=SimpleNamespace(world_size=1), attn_dp_enabled=False
            ),
        )
        patch.setattr(
            inkling2,
            "get_disagg",
            lambda: SimpleNamespace(encoder_only=False, language_only=False),
        )
        patch.setattr(
            inkling2,
            "get_exec",
            lambda: SimpleNamespace(comm=SimpleNamespace(enable_scattered_sconv=False)),
        )
        patch.setattr(
            inkling2, "get_mm", lambda: SimpleNamespace(enable_multimodal=False)
        )
        patch.setattr(inkling2, "Inkling2CausalLLM", lambda *args: llm)
        target = inkling2.Inkling2ForConditionalGeneration(config, quant)
    assert target.llm is llm and target.visual is None
    assert target.quant_config is quant
    return target


def _check_failed_reloads_change_nothing(
    monkeypatch, target, loaded, checkpoint, prefix, x, gammas, ids
):
    """Reloads of prepared AITER experts that fail leave the layer byte for byte as it was and serving: one stopping
    before its last tensor (refused at the end, its staging refused by the post-load check and dropped by the next
    load, which so cannot complete the layer from it), and one whose requantization raises after every tensor
    arrived."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    before = {n: p.detach().clone() for n, p in loaded.named_parameters()}
    expected = loaded(x, gammas, ids).double()

    def unchanged():
        for name, value in loaded.named_parameters():
            assert torch.equal(
                value.view(torch.uint8), before[name].view(torch.uint8)
            ), name
        actual = loaded(x, gammas, ids).double()
        assert ((actual - expected).norm() / expected.norm()).item() < 1e-2

    weights = _checkpoint_names(prefix, checkpoint)
    with pytest.raises(ValueError, match="Missing checkpoint tensors"):
        target.load_weights(weights[:-1])
    unchanged()
    assert loaded.aiter_staged
    with pytest.raises(ValueError, match="incomplete reload"):
        loaded.swizzle_nvfp4_scales()
    # A second reload must not pair with the first one's leftovers: sending the missing tensor first and then failing
    # would otherwise complete the layer from stale tensors.
    name, last = weights[-1]

    def stale_pairing():
        yield name, (last.view(torch.uint8) ^ 1).view(last.dtype)
        raise RuntimeError("injected reload failure")

    with pytest.raises(RuntimeError, match="injected reload failure"):
        target.load_weights(stale_pairing())
    unchanged()

    def fail(*args, **kwargs):
        raise RuntimeError("injected requantization failure")

    with monkeypatch.context() as patch:
        patch.setattr(inkling2_moe_aiter, "_converted", fail)
        with pytest.raises(RuntimeError, match="injected"):
            target.load_weights(weights)
    unchanged()


def _check_aiter_reload(
    moe, config, prefix, quant, loaded, checkpoint, x, gammas, ids, load, buffers
):
    """AITER layout: checkpoint order, buffers kept across the reload, output as freshly loaded experts'."""
    assert not loaded.in_mfma_order("w13") and not loaded.in_mfma_order("w2")
    assert loaded.aiter_moe is not None
    if load:
        assert [p.data_ptr() for p in loaded.parameters()] == buffers
    fresh = moe.Inkling2Experts(config, 8, prefix, quant)
    for name, value in fresh.named_parameters():
        value.weight_loader(value, checkpoint[name])
    fresh.swizzle_nvfp4_scales()
    expected = fresh(x, gammas, ids).double()
    actual = loaded(x, gammas, ids).double()
    assert ((actual - expected).norm() / expected.norm()).item() < 1e-2


# Inkling2's NVFP4 and MXFP8 experts on AITER's fused MoE.
HIDDEN, INTER, GLOBAL_EXPERTS, LOCAL_EXPERTS, TOP_K = 4608, 2304, 384, 8, 8
GATE_CAP, UP_CAP = 4.0, 25.0
# Measured on MI350X at 1 / 16 / 256 tokens (accumulation order): NVFP4 0.0053-0.0058, MXFP8 0.0032-0.0033.
REL_BOUND = 0.01
REL_BOUND_MXFP8 = 0.006
# Fused front vs unfused: stage 2's atomic bf16 accumulation order; measured 0.0024-0.0031.
FRONT_BOUND = 0.005


def _lut(device):
    v = torch.tensor(E2M1, device=device)
    return torch.cat([v, -v])


def _decode_mxfp4(codes, exps):
    """(n, k // 2) packed e2m1 + (n, k // 32) biased e8m0 -> (n, k) FP32."""
    lut = _lut(codes.device)
    v = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], -1).flatten(
        -2
    )
    return v * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)


def _nvfp4_from_mxfp4(experts, n, k, seed):
    """NVFP4 experts whose values are exactly MXFP4: random e2m1 codes, per 32-block one power-of-two scale stored
    as both of the block's e4m3 16-block scales, and a per-expert power-of-two outer scale amax / denominator, which
    the MXFP4 exponents must absorb. Returns the expected biased exponents too."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(
        0, 256, (experts, n, k // 2), device="cuda", dtype=torch.uint8, generator=g
    )
    # no -0 (code 8): requantization writes +0 for zero values
    lo, hi = codes & 0xF, codes >> 4
    codes = torch.where(lo == 8, 0, lo) | (torch.where(hi == 8, 0, hi) << 4)
    # every 32-block holds a 6 (code 7), so the chosen exponent is unambiguous
    codes[..., ::16] = 0x77
    exps = torch.randint(-6, 6, (experts, n, k // 32), device="cuda", generator=g)
    scales = torch.exp2(exps.float()).repeat_interleave(2, -1).to(torch.float8_e4m3fn)
    shift = torch.arange(experts, device="cuda") - 1  # amax / den = 2^shift per expert
    amax = torch.exp2(shift.float() + 3)
    den = torch.full((1,), 8.0, device="cuda")
    return codes, scales, amax, den, (exps + shift[:, None, None] + 127).to(torch.uint8)


@pytest.mark.parametrize("interleaved", [False, True])
def test_requantize_is_lossless_on_mxfp4_values(interleaved):
    """NVFP4 values that MXFP4 represents exactly come back bitwise: codes unchanged, exponents shifted by each
    expert's outer scale; with the w13 regroup, the rows come back as [gate; up]."""
    from sglang.srt.models.inkling_common.inkling2_moe_aiter import requantize

    n, k = 64, 256
    codes, scales, amax, den, exps = _nvfp4_from_mxfp4(3, n, k, seed=0)
    out_codes, out_exps = requantize(
        codes, scales, amax, den, interleaved_gate_up=interleaved
    )
    if interleaved:
        codes = torch.cat((codes[:, 0::2], codes[:, 1::2]), 1)
        exps = torch.cat((exps[:, 0::2], exps[:, 1::2]), 1)
    assert torch.equal(out_codes, codes)
    assert torch.equal(out_exps, exps)


def _brute_mxfp4(blocks):
    """Reference MXFP4 of (b, 32) FP64 blocks by exhaustion: each value's nearest e2m1 magnitude (ties to the even
    code, saturating at 6), for the two candidate exponents (the smallest with max / 2^e <= 6, and one below);
    the candidate with the lower L1 error, the larger on a tie. Returns (codes, exponents, errors)."""
    mags = torch.tensor(E2M1, dtype=torch.float64)
    bmax = blocks.abs().amax(-1)
    grid = torch.arange(-140, 140, dtype=torch.float64)
    fits = bmax[:, None] / torch.exp2(grid) <= 6.0
    e_hi = grid[fits.int().argmax(-1)]  # first (smallest) exponent that fits
    out = []
    for e in (e_hi, e_hi - 1):
        scale = torch.exp2(e)[:, None]
        dist = ((blocks / scale).abs()[..., None] - mags).abs()
        nearest = dist == dist.amin(-1, keepdim=True)
        even = nearest & (torch.arange(8) % 2 == 0)
        mag = torch.where(even.any(-1), even.int().argmax(-1), nearest.int().argmax(-1))
        codes = mag + 8 * ((blocks < 0) & (mag > 0))
        err = (mags[mag] * torch.sign(blocks) * scale - blocks).abs().sum(-1)
        out.append((codes, e, err))
    (c_hi, e_hi, err_hi), (c_lo, e_lo, err_lo) = out
    low = err_lo < err_hi
    return (
        torch.where(low[:, None], c_lo, c_hi),
        torch.where(low, e_lo, e_hi),
        torch.minimum(err_lo, err_hi),
    )


def _tie_blocks(count, gen):
    """Blocks holding a 6 * 2^s and otherwise e2m1 rounding midpoints (+-0.25 .. +-5.0) * 2^s."""
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float64)
    vals = mids[torch.randint(0, 7, (count, 32), generator=gen)]
    vals = vals * (torch.randint(0, 2, (count, 32), generator=gen) * 2 - 1)
    vals[:, 0] = 6.0
    return vals * torch.exp2(torch.randint(-8, 8, (count, 1), generator=gen).double())


def test_mxfp4_rounding_and_exponent_match_brute_force():
    """Codes and exponents on values MXFP4 cannot represent, and on exact rounding midpoints, match exhaustion;
    some Gaussian blocks must pick the lower exponent, so dropping that candidate fails too."""
    from sglang.srt.models.inkling_common.inkling2_moe_aiter import _quantize_mxfp4

    gen = torch.Generator().manual_seed(0)
    gauss = torch.randn(4096, 32, generator=gen, dtype=torch.float64)
    gauss = gauss * torch.exp2(
        torch.randint(-10, 10, (4096, 1), generator=gen).double()
    )
    blocks = torch.cat([gauss.float().double(), _tie_blocks(1024, gen)])
    codes, exps = _quantize_mxfp4(blocks.float().view(1, -1))
    ref_codes, ref_exps, _ = _brute_mxfp4(blocks)
    assert torch.equal(codes.view(-1, 32).long(), ref_codes)
    assert torch.equal(exps.view(-1).long(), ref_exps.long())
    assert (ref_exps[:4096] < torch.ceil(torch.log2(gauss.abs().amax(-1) / 6))).any()


def test_requantize_reaches_the_brute_force_error():
    """NVFP4 with non-power-of-two block and outer scales, requantized with the outer scale folded in: every
    block's L1 error equals exhaustion's minimum (an exponent off by one, a dropped candidate or a wrong fold
    raises it)."""
    from sglang.srt.models.inkling_common.inkling2_moe_aiter import requantize

    gen = torch.Generator().manual_seed(1)
    experts, n, k = 2, 32, 256
    weight = torch.randint(
        0, 256, (experts, n, k // 2), generator=gen, dtype=torch.uint8
    )
    scale = (torch.rand(experts, n, k // 16, generator=gen) * 3 + 0.1).to(
        torch.float8_e4m3fn
    )
    amax = torch.tensor([3.7, 0.29])
    den = torch.tensor([6.0 * 448.0])
    codes, exps = requantize(weight, scale, amax, den, interleaved_gate_up=False)
    lut = _lut("cpu").double()
    values = torch.stack(
        [lut[(weight & 0xF).long()], lut[(weight >> 4).long()]], -1
    ).flatten(-2)
    values = (
        values
        * scale.double().repeat_interleave(16, -1)
        * (amax.double() / den.double())[:, None, None]
    )
    _, _, ref_err = _brute_mxfp4(values.view(-1, 32))
    err = (_decode_mxfp4(codes, exps).double() - values).abs().view(-1, 32).sum(-1)
    torch.testing.assert_close(err, ref_err, rtol=1e-5, atol=1e-30)
    ceiling = torch.ceil(torch.log2(values.view(-1, 32).abs().amax(-1) / 6))
    assert (
        exps.view(-1).double() - 127 < ceiling
    ).any()  # some blocks take the lower exponent


def _nvfp4_experts(seed, num=LOCAL_EXPERTS):
    """Synthetic NVFP4 experts in the checkpoint layout (w13 rows interleaved gate, up)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for name, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        out[name + "_weight"] = torch.randint(
            0,
            256,
            (num, n, k // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        out[name + "_scale"] = (
            torch.rand(num, n, k // 16, device="cuda", generator=g) * 2 + 0.25
        ).to(torch.float8_e4m3fn)
        out[name + "_amax"] = torch.rand(num, device="cuda", generator=g) + 0.5
        out[name + "_outer_scale_denominator"] = torch.full(
            (1,), 6.0 * 448.0 * 40.0, device="cuda"
        )
    return out


def _true_mxfp4(ck):
    """The MXFP4 weights (FP32, w13 rows [gate; up]) that the AITER path requantizes NVFP4 experts into."""
    from sglang.srt.models.inkling_common.inkling2_moe_aiter import requantize

    true = {}
    for name, interleaved in (("w13", True), ("w2", False)):
        codes, exps = requantize(
            ck[name + "_weight"], ck[name + "_scale"], ck[name + "_amax"],
            ck[name + "_outer_scale_denominator"], interleaved,
        )  # fmt: skip
        true[name] = torch.stack(
            [_decode_mxfp4(codes[e], exps[e]) for e in range(codes.shape[0])]
        )
    return true


def _mx_round_trip(rows, fp8):
    """Rows through AITER's own MX activation quantization (per row, 32-wide e8m0 blocks; MXFP8 or MXFP4),
    decoded to FP32."""
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip
    from aiter.utility import fp4_utils

    qdtype = dtypes.fp8 if fp8 else dtypes.fp4x2
    q, s = per_1x32_mx_quant_hip(
        rows.bfloat16().contiguous(), scale=None, quant_dtype=qdtype, scale_type=dtypes.fp8_e8m0, shuffle=False
    )  # fmt: skip
    n, k = rows.shape
    values = (
        q.float().view(n, k)
        if fp8
        else fp4_utils.mxfp4_to_f32(q.view(dtypes.fp4x2)).view(n, k)
    )
    return values * fp4_utils.e8m0_to_f32(s.view(dtypes.fp8_e8m0)).view(
        n, k // 32
    ).repeat_interleave(32, -1)


def _reference(x, weights, ids, w13, w2, fp8=False, start=0):
    """FP32 capped-SwiGLU MoE over this rank's experts (w13 rows [gate; up]), with both GEMM inputs MX-quantized
    as AITER quantizes them and the routing weight applied after the down projection."""
    out = torch.zeros(x.shape[0], HIDDEN, device="cuda")
    xq = _mx_round_trip(x, fp8)
    for e in range(w13.shape[0]):
        tok, slot = (ids == start + e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        gu = xq[tok] @ w13[e].t()
        g, u = gu[:, :INTER], gu[:, INTER:]
        h = (
            GATE_CAP
            * torch.tanh(g / GATE_CAP)
            * torch.sigmoid(g)
            * UP_CAP
            * torch.tanh(u / UP_CAP)
        )
        out.index_add_(
            0, tok, (_mx_round_trip(h, fp8) @ w2[e].t()) * weights[tok, slot, None]
        )
    return out


def _routing(tokens, start=0):
    g = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    # half of each token's routes go to the local experts [start, start + 8), half to experts 16-79 (other ranks)
    ids = torch.cat(
        [start + torch.rand(tokens, LOCAL_EXPERTS, device="cuda", generator=g).argsort(-1)[:, :4],
         2 * LOCAL_EXPERTS + torch.rand(tokens, 64, device="cuda", generator=g).argsort(-1)[:, :4]], 1,
    ).int()  # fmt: skip
    weights = torch.rand(tokens, TOP_K, device="cuda", generator=g) + 0.05
    return x, weights, ids


def _stand_in(ck, num_global=GLOBAL_EXPERTS, ep_rank=0):
    """A stand-in for Inkling2Experts loaded in checkpoint order, prepared for AITER."""
    from sglang.srt.models.inkling_common import inkling2_moe_hip

    experts = SimpleNamespace(
        **{k: torch.nn.Parameter(v.clone(), requires_grad=False) for k, v in ck.items()},
        aiter_layout=True, aiter_moe=None, aiter_staged={},
        in_mfma_order=lambda name: False, gate_cap=GATE_CAP, up_cap=UP_CAP, num_global_experts=num_global,
        ep_rank=ep_rank, ep_size=1, top_k=TOP_K,
    )  # fmt: skip
    inkling2_moe_hip.prepare_experts(experts)
    assert experts.aiter_moe is not None
    return experts


def _run_aiter_experts(ck, x, weights, ids, ep_rank=0):
    """prepare_experts + forward_experts; combine=False returns the same rows as combined (top_k 0)."""
    from sglang.srt.models.inkling_common import inkling2_moe_hip

    experts = _stand_in(ck, ep_rank=ep_rank)
    out = inkling2_moe_hip.forward_experts(experts, x, weights, ids, combine=True)
    assert out.dtype == x.dtype and torch.isfinite(out).all()
    rows = inkling2_moe_hip.forward_experts(experts, x, weights, ids, combine=False)
    assert rows.top_k == 0 and _rel(rows[0], out) < REL_BOUND
    return out


def _rel(out, ref):
    return ((out.double() - ref.double()).norm() / ref.double().norm()).item()


_needs_gfx950 = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or "gfx95" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="AITER's MX MoE kernels need gfx950",
)


@_needs_gfx950
@pytest.mark.parametrize("ep_rank", [0, 1])
@pytest.mark.parametrize("tokens", [1, 16, 256])
def test_aiter_nvfp4_experts_match_fp32_reference(tokens, ep_rank):
    """NVFP4 experts on the AITER path against FP32 on the requantized weights and AITER's MXFP4 activation
    quantization; routes to other ranks' experts contribute nothing."""
    pytest.importorskip("aiter")
    ck = _nvfp4_experts(seed=1)
    true = _true_mxfp4(ck)
    start = ep_rank * LOCAL_EXPERTS
    x, weights, ids = _routing(tokens, start)
    out = _run_aiter_experts(ck, x, weights, ids, ep_rank=ep_rank)
    rel = _rel(out, _reference(x, weights, ids, true["w13"], true["w2"], start=start))
    assert rel < REL_BOUND, rel


STK_LOCAL_EXPERTS = 48  # one EP8 rank of Inkling-2-Small, the shape AITER's EMSORT stack kernel is tuned for


@_needs_gfx950
@pytest.mark.parametrize("tokens", [17, 33, 64])
def test_emsort_stack_kernel_matches_fp32_reference(
    monkeypatch, tmp_path, request, tokens
):
    """Where the installed AITER resolves ROCm/aiter#9625's one-stage EMSORT stack kernel for Inkling-2-Small's MXFP4
    layers at EP8 (48 of 384 experts), bf16 rows of 17-64 tokens run it, with the ids shifted to this rank's experts
    and no expert mask: other ranks' experts (below and above this rank's) contribute nothing, tokens without a local
    expert get zero rows, and against the FP32 reference (both GEMM inputs MX-quantized, as _reference does) the output
    is as accurate as the A4W4 path a server runs (with the in-tree fused-MoE rows installed, as model_runner installs
    them) on the same layer and rows. The synthetic weights keep the activations far below the SiTUv2 caps, so this
    does not check the kernel's fixed caps. Skips on an AITER without that kernel."""
    pytest.importorskip("aiter")
    import aiter.fused_moe as fused_moe
    from aiter import dtypes
    from aiter.jit.core import AITER_CONFIGS

    from sglang.srt.models.inkling_common import inkling2_moe_aiter
    from sglang.srt.utils.aiter_tuned_tables import TABLES, install_intree_table

    table = next(t for t in TABLES if t.env == "AITER_CONFIG_FMOE")
    saved = os.environ.pop(table.env, None)

    def restore_env():  # install_intree_table sets the variable itself, out of monkeypatch's reach
        if saved is None:
            os.environ.pop(table.env, None)
        else:
            os.environ[table.env] = saved

    request.addfinalizer(restore_env)
    monkeypatch.setattr(fused_moe, "cfg_2stages", None)
    fused_moe.get_2stage_cfgs.cache_clear()
    install_intree_table(table, table.csv_paths(), out_dir=str(tmp_path))
    request.addfinalizer(fused_moe.get_2stage_cfgs.cache_clear)
    request.addfinalizer(type(AITER_CONFIGS).get_config_file.cache_clear)
    ep_rank, num = 3, STK_LOCAL_EXPERTS
    ck = _nvfp4_experts(seed=5, num=num)
    experts = _stand_in(ck, ep_rank=ep_rank)
    if experts.aiter_moe.stk is None:
        pytest.skip(
            "this AITER resolves no EMSORT stack kernel for these layers (ROCm/aiter#9625)"
        )
    calls, run = [], fused_moe.fused_moe
    monkeypatch.setattr(
        fused_moe, "fused_moe", lambda **kw: calls.append(kw) or run(**kw)
    )
    start = ep_rank * num
    g = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    others = torch.cat(
        [
            torch.arange(start, device="cuda"),
            torch.arange(start + num, GLOBAL_EXPERTS, device="cuda"),
        ]
    )
    other = others[
        torch.rand(tokens, others.numel(), device="cuda", generator=g).argsort(-1)[
            :, :TOP_K
        ]
    ]
    local = (
        start + torch.rand(tokens, num, device="cuda", generator=g).argsort(-1)[:, :4]
    )
    # the first quarter of the tokens routes to other ranks' experts only
    no_local = torch.arange(tokens, device="cuda") < tokens // 4
    ids = torch.where(
        no_local[:, None], other, torch.cat([local, other[:, :4]], 1)
    ).int()
    weights = torch.rand(tokens, TOP_K, device="cuda", generator=g) + 0.05
    out = inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    (call,) = calls
    assert call["quant_dtype_a"] == dtypes.bf16 and call["expert_mask"] is None
    assert torch.isfinite(out).all() and not out[no_local].any()
    monkeypatch.setattr(experts.aiter_moe, "stk", None)
    a4w4 = inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    assert calls[1]["expert_mask"] is not None
    true = _true_mxfp4(ck)
    ref = _reference(x, weights, ids, true["w13"], true["w2"], start=start)
    # MI350X, on these inputs: the stack kernel's error is 1.00-1.03x the served A4W4 path's at 17, 33 and 64 tokens
    assert _rel(out, ref) < 1.1 * _rel(a4w4, ref), (_rel(out, ref), _rel(a4w4, ref))


def _mxfp8_experts(seed):
    """Synthetic MXFP8 experts in the checkpoint layout (w13 rows interleaved gate, up) and their FP32 values with
    w13 regrouped [gate; up]."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    ck, true = {}, {}
    for name, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        w = (torch.randn(LOCAL_EXPERTS, n, k, device="cuda", generator=g) * 8).to(
            torch.float8_e4m3fn
        )
        s = torch.randint(
            115,
            121,
            (LOCAL_EXPERTS, n, k // 32),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        ck[name + "_weight"], ck[name + "_scale"] = w, s
        v = w.float() * torch.exp2(s.float() - 127).repeat_interleave(32, -1)
        true[name] = torch.cat((v[:, 0::2], v[:, 1::2]), 1) if name == "w13" else v
    return ck, true


@_needs_gfx950
@pytest.mark.parametrize("tokens,ep_rank", [(1, 0), (16, 1), (256, 0)])
def test_aiter_mxfp8_experts_match_fp32_reference(tokens, ep_rank):
    """MXFP8 experts on AITER's a8w8 path (w13 regrouped, a16w4 shuffles) against FP32 on the checkpoint values
    and AITER's MXFP8 activation quantization; routes to other ranks' experts contribute nothing."""
    pytest.importorskip("aiter")
    ck, true = _mxfp8_experts(seed=2)
    start = ep_rank * LOCAL_EXPERTS
    x, weights, ids = _routing(tokens, start)
    out = _run_aiter_experts(ck, x, weights, ids, ep_rank=ep_rank)
    rel = _rel(
        out,
        _reference(x, weights, ids, true["w13"], true["w2"], fp8=True, start=start),
    )
    assert rel < REL_BOUND_MXFP8, rel


@pytest.mark.parametrize("tokens", [512, 513])
def test_aiter_ep_reduce_keeps_the_fake_quantized_paths_dtypes(monkeypatch, tokens):
    """Across EP ranks the outputs are summed in FP32 up to BF16_COMBINE_MIN_TOKENS tokens and in bf16 above,
    as on the fake-quantized path; the combined result comes back in the activation dtype."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter
    from sglang.srt.models.inkling_common.inkling2_moe import BF16_COMBINE_MIN_TOKENS

    assert BF16_COMBINE_MIN_TOKENS == 512
    seen = []
    group = SimpleNamespace(all_reduce=lambda t: seen.append(t.dtype) or t)
    monkeypatch.setattr(
        inkling2_moe_aiter, "get_parallel", lambda: SimpleNamespace(moe_ep_group=group)
    )
    out = torch.ones(tokens, 8, dtype=torch.bfloat16)
    combined = inkling2_moe_aiter._reduce(
        SimpleNamespace(ep_size=2), out, tokens, True, torch.bfloat16
    )
    assert seen == [torch.float32 if tokens <= 512 else torch.bfloat16]
    assert combined.dtype == torch.bfloat16
    rows = inkling2_moe_aiter._reduce(
        SimpleNamespace(ep_size=2), out, tokens, False, torch.bfloat16
    )
    assert rows.top_k == 0 and rows.src2dst is None


@_needs_gfx950
def test_aiter_layout_is_off_under_deterministic_inference():
    """AITER's stage 2 accumulates atomically, so deterministic inference keeps the experts off its path, decided
    before batch-invariant mode is on; the same layer takes it otherwise, but only in the measured layout (EP8, at
    most 64 local experts), with both softcaps positive and not with SGLANG_OPT_USE_INKLING2_AITER_MOE=0."""
    pytest.importorskip("aiter")
    from sglang.srt.environ import envs
    from sglang.srt.models.inkling_common.inkling2_moe_aiter import applies
    from sglang.srt.runtime_context import get_context

    def decide(deterministic, ep_size=8, num_local=48, enabled=True, caps=(4.0, 25.0)):
        override = get_context().override_server_args(
            enable_deterministic_inference=deterministic
        )
        override.install()
        try:
            with (
                envs.SGLANG_USE_AITER.override(True),
                envs.SGLANG_OPT_USE_INKLING2_AITER_MOE.override(enabled),
            ):
                return applies(
                    fmt="nvfp4", hidden=HIDDEN, intermediate=INTER, moe_tp_size=1, ep_size=ep_size,
                    num_local=num_local, gate_cap=caps[0], up_cap=caps[1],
                )  # fmt: skip
        finally:
            override.restore()

    assert decide(False)
    assert not decide(True)
    assert not decide(False, enabled=False)
    # a softcap of 0 (no cap) is valid in the config, but AITER's SiTUv2 rejects it
    for caps in ((0, 25), (4, 0)):
        assert not decide(False, caps=caps), caps
    # only the measured layout: Inkling-2-Small at EP8 (48 local experts); EP16 (24), EP4 / EP2 (96 / 192) keep the
    # existing path, as does EP8 with more local experts than the fused front covers
    assert decide(False, num_local=64)
    assert not decide(False, num_local=96)
    for ep_size in (2, 4, 16):
        assert not decide(False, ep_size=ep_size, num_local=384 // ep_size)


@_needs_gfx950
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 16])
def test_fused_front_forward_matches_unfused(fmt, tokens):
    """Decode batches through the fused front (route + sort + quantization in one launch, then AITER's 2 stages)
    equal the unfused AITER forward on the same routing up to stage 2's atomic accumulation order."""
    pytest.importorskip("aiter")
    from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials
    from sglang.kernels.ops.moe.inkling2_aiter_front import FrontState
    from sglang.kernels.ops.moe.inkling2_route import route_topk
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    ck = _nvfp4_experts(seed=3) if fmt == "nvfp4" else _mxfp8_experts(seed=3)[0]
    experts = _stand_in(ck)
    # this test shape has no tuned rows, so prepare left the front off; force it
    experts.aiter_moe.front = FrontState(torch.device("cuda"), LOCAL_EXPERTS)
    g = torch.Generator(device="cuda").manual_seed(tokens)
    weight = (
        torch.randn(GLOBAL_EXPERTS, HIDDEN, device="cuda", generator=g) * 0.02
    ).bfloat16()
    # bias toward the local experts so most routes are local
    bias = torch.zeros(GLOBAL_EXPERTS, device="cuda")
    bias[:LOCAL_EXPERTS] = 0.5
    one = torch.ones((), device="cuda")
    gate = SimpleNamespace(
        partials=lambda x: linear_k_group_partials(x, weight),
        bias=bias,
        _one=one,
        route_scale=2.5,
        topk=8,
    )
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g).bfloat16()
    fused = inkling2_moe_aiter.forward_fused_front(experts, gate, x, combine=True)
    _, ids, weights = route_topk(gate.partials(x), bias, 8, 2.5, one)
    unfused = inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    assert _rel(fused, unfused) < FRONT_BOUND, _rel(fused, unfused)


@_needs_gfx950
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [7, 2048])
def test_prequantized_input_matches_bf16_input(fmt, tokens):
    """Prefill SP quantizes each rank's rows itself (quantize_input) and hands AITER the gathered MX rows: the
    output equals the bf16-input forward up to stage 2's atomic accumulation order, and reduce=False returns
    the unreduced partial sums in bf16."""
    pytest.importorskip("aiter")
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    if not inkling2_moe_aiter.takes_quantized_input():
        pytest.skip("this AITER's fused_moe takes no pre-quantized input")
    ck = _nvfp4_experts(seed=4) if fmt == "nvfp4" else _mxfp8_experts(seed=4)[0]
    experts = _stand_in(ck)
    x, weights, ids = _routing(tokens)
    ref = inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)
    # quantizing row blocks separately gives the bytes of quantizing all rows
    q, scale = inkling2_moe_aiter.quantize_input(experts, x)
    half = tokens // 2
    q0, s0 = inkling2_moe_aiter.quantize_input(experts, x[:half])
    q1, s1 = inkling2_moe_aiter.quantize_input(experts, x[half:])
    assert torch.equal(torch.cat([q0, q1]).view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(torch.cat([s0, s1]).view(torch.uint8), scale.view(torch.uint8))
    sums = inkling2_moe_aiter.forward(
        experts, None, weights, ids, True, quantized=(q, scale), reduce=False
    )
    assert sums.dtype == torch.bfloat16 and sums.shape == ref.shape
    assert _rel(sums, ref) < FRONT_BOUND, _rel(sums, ref)


_ALL_32 = {1: 32, 2: 32, 4: 32, 8: 32, 16: 32}


def _row(**changed):
    """A resolved two-stage fused-MoE config that reads the front's input (AITER's MOEMetadata fields)."""
    row = dict(
        block_m=32, run_1stage=False, ksplit=0, output_aux=False, full_impl=None, prequant=True
    )  # fmt: skip
    return SimpleNamespace(**{**row, **changed})


@pytest.mark.parametrize(
    "num_local,hidden,bucket16,covered",
    [
        (48, 512, {}, True),
        (64, 512, {}, True),
        (
            96,
            512,
            {},
            False,
        ),  # Inkling-2-Small at EP4: the bitmasks cover 64 local experts
        (48, 768, {}, False),  # not whole quantizing chunks
        (48, 512, dict(block_m=64), False),  # the 32-row layout read with 64-row tiles
        (48, 512, dict(run_1stage=True), False),
        (48, 512, dict(ksplit=2), False),  # stage 1 would read BF16
        (48, 512, dict(output_aux="opus"), False),
        (48, 512, dict(full_impl=object()), False),
        (48, 512, dict(prequant=False), False),
    ],
)
def test_front_state_only_where_the_front_covers_the_layer(
    monkeypatch, num_local, hidden, bucket16, covered
):
    """Layers the fused front cannot serve get no front state (and keep the unfused path) instead of failing at
    load or feeding its sorted, pre-quantized input to a config that reads something else."""
    pytest.importorskip("aiter")
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    configs = {bucket: _row() for bucket in _ALL_32}
    configs[16] = _row(**bucket16)
    monkeypatch.setattr(inkling2_moe_aiter, "decode_configs", lambda **kw: configs)
    experts = SimpleNamespace(
        w13_weight=torch.empty(num_local, 1, 1, device="cuda"),
        w2_weight=torch.empty(num_local, hidden, 1, device="cuda", dtype=torch.uint8),
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    front = inkling2_moe_aiter._front_state(experts, state=None)
    assert (front is not None) == covered


def test_fused_front_takes_decode_batches_with_a_biased_top8_gate():
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    experts = SimpleNamespace(aiter_moe=SimpleNamespace(front=object()))
    gate = SimpleNamespace(topk=8, bias=torch.zeros(1))
    assert inkling2_moe_aiter.uses_fused_front(experts, gate, torch.empty(16, 1))
    assert not inkling2_moe_aiter.uses_fused_front(experts, gate, torch.empty(17, 1))
    assert not inkling2_moe_aiter.uses_fused_front(
        experts, SimpleNamespace(topk=8, bias=None), torch.empty(1, 1)
    )
    assert not inkling2_moe_aiter.uses_fused_front(
        SimpleNamespace(aiter_moe=SimpleNamespace(front=None)), gate, torch.empty(1, 1)
    )


@pytest.mark.parametrize("tokens,fused", [(1, True), (32, False)])
def test_moe_forward_takes_the_aiter_paths(monkeypatch, tokens, fused):
    """With AITER experts prepared, decode batches take the fused front and larger ones the gate's route into
    AITER's fused MoE; the existing ROCm path is not reached."""
    from sglang.srt.models.inkling_common import inkling2_moe_aiter, inkling2_moe_hip

    calls = []
    monkeypatch.setattr(
        inkling2_moe_aiter, "forward_fused_front",
        lambda experts, gate, x, combine: calls.append("front") or "front",
    )  # fmt: skip
    monkeypatch.setattr(
        inkling2_moe_aiter, "forward",
        lambda experts, x, weights, ids, combine: calls.append(("forward", weights, ids)) or "forward",
    )  # fmt: skip
    monkeypatch.setattr(
        inkling2_moe_hip, "gate_and_route", lambda *a: pytest.fail("existing path")
    )

    class Gate:
        topk, bias = 8, torch.zeros(1)

        def __call__(self, x):
            return "weights", "ids"

    moe = SimpleNamespace(
        experts=SimpleNamespace(aiter_moe=SimpleNamespace(front=object())), gate=Gate()
    )
    out = inkling2_moe_hip.moe_forward(moe, torch.empty(tokens, 1), combine=True)
    assert calls == (["front"] if fused else [("forward", "weights", "ids")])
    assert out == ("front" if fused else "forward")


@_needs_gfx950
def test_older_aiter_pins_fall_back_instead_of_failing():
    """Images pin older AITERs: a fused_moe_2stages without the pre-quantized input turns only the fused front off,
    and a fused_moe without one of the path's keywords keeps the layers on the existing path; neither fails a load."""
    pytest.importorskip("aiter")
    import aiter.fused_moe as fused_moe

    from sglang.srt.models.inkling_common import inkling2_moe_aiter as aiter_moe

    probes = (aiter_moe._aiter_moe_available, aiter_moe._front_available)

    def clear():
        for probe in probes:
            probe.cache_clear()

    clear()
    assert all(probe() for probe in probes)
    experts = SimpleNamespace(
        w13_weight=torch.empty(8, 1, 1),
        w2_weight=torch.empty(8, HIDDEN, 1, dtype=torch.uint8),
        gate_cap=GATE_CAP,
        up_cap=UP_CAP,
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                fused_moe, "fused_moe_2stages", lambda hidden_states, w1, w2, topk: None
            )
            clear()
            assert aiter_moe._aiter_moe_available() and not aiter_moe._front_available()
            assert aiter_moe._front_state(experts, state=None) is None
            patch.setattr(fused_moe, "fused_moe", lambda hidden_states, w1, w2: None)
            clear()
            assert not aiter_moe._aiter_moe_available()
    finally:
        clear()


@_needs_gfx950
@pytest.mark.parametrize("takes_block_size", [False, True])
def test_decode_configs_pass_only_the_resolvers_keywords(monkeypatch, takes_block_size):
    """AITER pins differ in get_2stage_cfgs' keywords (a pin without _has_input_activation_scales made every load
    raise); the front's resolver call passes only those the installed resolver takes. One that takes block_size_M
    (AITER main, which discards tuned rows of another block_m) gets the front's 32, as fused_moe_2stages passes it
    in the forward, so the check approves the config the forward runs."""
    pytest.importorskip("aiter")
    import aiter.fused_moe as fused_moe
    from aiter import dtypes

    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    def older_resolver(
        token, model_dim, inter_dim, expert, topk, dtype, q_dtype_a, q_dtype_w, q_type, use_g1u1, activation,
        doweight_stage1, hidden_pad, intermediate_pad, is_shuffled=True, gate_mode="separated", is_ep=False,
        has_stage1_bias=False, has_stage2_bias=False, situ_beta=1.0, situ_linear_beta=1.0, swiglu_limit=None,
        opus_weights_shuffled=None, gate_up_interleave=None, config_file=None, input_dtype=None,
    ):  # fmt: skip
        return _row()

    block_sizes = []

    def newer_resolver(*args, block_size_M=None, **keywords):
        block_sizes.append(block_size_M)
        return older_resolver(*args, **keywords)

    resolver = newer_resolver if takes_block_size else older_resolver
    monkeypatch.setattr(fused_moe, "get_2stage_cfgs", resolver)
    state = SimpleNamespace(
        w13=torch.empty(48, 2 * 2304, 4608 // 2, device="meta"),
        w2=torch.empty(48, 4608, 2304 // 2, device="meta"),
        gate_mode="separated",
        quant_dtype=dtypes.fp4x2,
    )
    configs = inkling2_moe_aiter.decode_configs(
        state=state, gate_cap=GATE_CAP, up_cap=UP_CAP
    )
    assert configs.keys() == _ALL_32.keys()
    assert block_sizes == ([32] * len(_ALL_32) if takes_block_size else [])


@_needs_gfx950
@pytest.mark.parametrize("fp8", [False, True])
def test_intree_table_keeps_block_m_32_for_inkling2_small_decode(
    monkeypatch, tmp_path, fp8
):
    """With the in-tree fused-MoE rows installed, AITER's own resolver picks, for every decode bucket of
    Inkling-2-Small at TP8, a two-stage config that reads the fused front's input (block_m 32, pre-quantized MX);
    a row tuned again with another tile or mode would silently turn the front off."""
    pytest.importorskip("aiter")
    import aiter.fused_moe as fused_moe
    from aiter import dtypes

    from sglang.srt.models.inkling_common import inkling2_moe_aiter
    from sglang.srt.utils.aiter_tuned_tables import TABLES, install_intree_table

    table = next(t for t in TABLES if t.env == "AITER_CONFIG_FMOE")
    if table.env in os.environ:
        monkeypatch.setenv(table.env, os.environ[table.env])
    else:
        monkeypatch.delenv(table.env, raising=False)
    monkeypatch.setattr(fused_moe, "cfg_2stages", None)
    fused_moe.get_2stage_cfgs.cache_clear()
    install_intree_table(table, table.csv_paths(), out_dir=str(tmp_path))
    # one EP8 rank of Inkling-2-Small: 48 local experts, hidden 4608, intermediate 2304 (FP4 packs two per byte)
    pack = 1 if fp8 else 2
    state = SimpleNamespace(
        w13=torch.empty(48, 2 * 2304, 4608 // pack, device="meta"),
        w2=torch.empty(48, 4608, 2304 // pack, device="meta"),
        gate_mode="interleave" if fp8 else "separated",
        quant_dtype=dtypes.fp8 if fp8 else dtypes.fp4x2,
    )
    try:
        configs = inkling2_moe_aiter.decode_configs(
            state=state, gate_cap=GATE_CAP, up_cap=UP_CAP
        )
    finally:
        fused_moe.get_2stage_cfgs.cache_clear()
    assert configs.keys() == _ALL_32.keys()
    for bucket, config in configs.items():
        assert inkling2_moe_aiter._front_fits(config, 32), (bucket, config)


@_needs_gfx950
@pytest.mark.parametrize("fp8", [False, True])
def test_intree_table_keeps_block_m_32_for_inkling2_small_decode(
    monkeypatch, tmp_path, fp8
):
    """With the in-tree fused-MoE rows installed, AITER's own resolver picks, for every decode bucket of
    Inkling-2-Small at TP8, a two-stage config that reads the fused front's input (block_m 32, pre-quantized MX);
    a row tuned again with another tile or mode would silently turn the front off."""
    pytest.importorskip("aiter")
    import aiter.fused_moe as fused_moe
    from aiter import dtypes

    from sglang.srt.models.inkling_common import inkling2_moe_aiter
    from sglang.srt.utils.aiter_tuned_tables import TABLES, install_intree_table

    table = next(t for t in TABLES if t.env == "AITER_CONFIG_FMOE")
    if table.env in os.environ:
        monkeypatch.setenv(table.env, os.environ[table.env])
    else:
        monkeypatch.delenv(table.env, raising=False)
    monkeypatch.setattr(fused_moe, "cfg_2stages", None)
    fused_moe.get_2stage_cfgs.cache_clear()
    install_intree_table(table, table.csv_paths(), out_dir=str(tmp_path))
    # one EP8 rank of Inkling-2-Small: 48 local experts, hidden 4608, intermediate 2304 (FP4 packs two per byte)
    pack = 1 if fp8 else 2
    state = SimpleNamespace(
        w13=torch.empty(48, 2 * 2304, 4608 // pack, device="meta"),
        w2=torch.empty(48, 4608, 2304 // pack, device="meta"),
        gate_mode="interleave" if fp8 else "separated",
        quant_dtype=dtypes.fp8 if fp8 else dtypes.fp4x2,
    )
    try:
        configs = inkling2_moe_aiter.decode_configs(
            state=state, gate_cap=GATE_CAP, up_cap=UP_CAP
        )
    finally:
        fused_moe.get_2stage_cfgs.cache_clear()
    assert configs.keys() == _ALL_32.keys()
    for bucket, config in configs.items():
        assert inkling2_moe_aiter._front_fits(config, 32), (bucket, config)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
