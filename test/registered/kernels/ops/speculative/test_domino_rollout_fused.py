"""The fused Domino corrector rollout must stay within a BF16 rounding of the unfused ops."""

import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.kernels.ops.speculative import domino_rollout_fused
from sglang.kernels.ops.speculative.domino_rollout_fused import (
    MAX_ROWS,
    MAX_WIDTH,
    MIN_WIDTH,
    corrector_head_correction,
    corrector_norm_gemm,
    corrector_residual,
)
from sglang.srt.environ import envs
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.speculative.domino_corrector import TransformerCorrector, _rms_norm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: the fused launches are built for ROCm, where Triton lowers
# tl.dot on BF16 operands with an FP32 accumulator through its own backend.
register_amd_ci(est_time=90, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused launches are GPU kernels"
)

EPS = 1e-5
# Both paths round the same FP32 sums, taken in different orders, to BF16: where
# the sums straddle a rounding boundary the results are one BF16 ulp apart, at
# most 2^-7 of the value. A sum that cancels also keeps the orders' FP32 error.
BF16_ULP = 2.0**-7
# A GEMM also reads inputs that were rounded that way. An input k that is one ulp
# off moves output n by at most 2^-7 * |input[k] * weight[k, n]|; the bound allows
# this many of the largest such terms.
GEMM_INPUT_FLIPS = 4
SHAPES = [(1, MIN_WIDTH), (MAX_ROWS, MIN_WIDTH), (1, MAX_WIDTH), (MAX_ROWS, MAX_WIDTH)]


def _randn(shape, gen, scale=1.0):
    values = torch.randn(shape, device="cuda", generator=gen) * scale
    return values.to(torch.bfloat16)


def _norm(width, gen):
    norm = nn.RMSNorm(width, EPS).to("cuda", torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(0.5 + torch.rand(width, device="cuda", generator=gen))
    return norm


def _streams(rows, width, gen):
    # Rows from far below sqrt(eps) to far above it: eps decides the small rows.
    scale = torch.logspace(-3, 1, rows, device="cuda")[:, None]
    return _randn((rows, width), gen, scale)


def _fp32_sum_atol(lhs, rhs):
    """How far two FP32 summation orders of ``lhs @ rhs`` can be apart."""
    terms = lhs.float().abs() @ rhs.float().abs()
    return 2 * rhs.shape[0] * 2.0**-24 * terms.amax().item()


def _assert_one_rounding(out, ref, lhs, rhs):
    atol = _fp32_sum_atol(lhs, rhs)
    torch.testing.assert_close(out.float(), ref.float(), rtol=BF16_ULP, atol=atol)


def _assert_gemm_close(out, ref, normed, weight):
    largest_term = normed.float().abs().amax() * weight.float().abs().amax()
    atol = GEMM_INPUT_FLIPS * BF16_ULP * largest_term.item()
    atol += _fp32_sum_atol(normed, weight)
    torch.testing.assert_close(out.float(), ref.float(), rtol=BF16_ULP, atol=atol)


@pytest.mark.parametrize("rows,width", SHAPES)
def test_norm_gemm_matches_the_unfused_ops(rows, width):
    gen = torch.Generator(device="cuda").manual_seed(rows * 1000 + width)
    norm = _norm(width, gen)
    x = _streams(rows, width, gen)
    w_qkv = _randn((width, 3 * width), gen, width**-0.5)
    normed = _rms_norm(x, norm)
    out = corrector_norm_gemm(x, norm.weight, EPS, w_qkv)
    _assert_gemm_close(out, torch.matmul(normed, w_qkv), normed, w_qkv)


@pytest.mark.parametrize("act", [False, True], ids=["query", "mlp"])
@pytest.mark.parametrize("rows,width", SHAPES)
def test_residual_norm_gemm_matches_the_unfused_ops(rows, width, act):
    gen = torch.Generator(device="cuda").manual_seed(rows * 1000 + width + act)
    norm = _norm(width, gen)
    x = _streams(rows, width, gen)
    attended = _randn((rows, width), gen)
    w_res = _randn((width, width), gen, width**-0.5)
    w_out = _randn((width, 8 * width if act else width), gen, width**-0.5)
    x_out = torch.full_like(x, float("nan"))
    out = corrector_norm_gemm(
        x, norm.weight, EPS, w_out, res_in=attended, w_res=w_res, x_out=x_out, act=act
    )
    _assert_one_rounding(x_out, x.clone().addmm_(attended, w_res), attended, w_res)
    # From the fused streams, so the GEMM's bound does not stack on the residual's.
    normed = _rms_norm(x_out, norm)
    ref = torch.matmul(normed, w_out)
    if act:
        ref = SiluAndMul()(ref)
    _assert_gemm_close(out, ref, normed, w_out)


@pytest.mark.parametrize("rows,width", SHAPES)
def test_down_projection_residual_matches_addmm(rows, width):
    gen = torch.Generator(device="cuda").manual_seed(rows * 1000 + width + 2)
    x = _streams(rows, width, gen)
    hidden_mlp = _randn((rows, 4 * width), gen)
    w_down = _randn((4 * width, width), gen, (4 * width) ** -0.5)
    ref = x.clone().addmm_(hidden_mlp, w_down)
    corrector_residual(x, hidden_mlp, w_down)
    _assert_one_rounding(x, ref, hidden_mlp, w_down)


@pytest.mark.parametrize("bs", [1, MAX_ROWS // 2])
def test_gathered_streams_are_bitwise_for_strided_tokens_and_slots(bs):
    """The gather must honor the strides of ``previous`` and of the slot's inputs.

    ``propose`` hands it column views: the anchors are every block_size-th input
    id and a slot's inputs are one slot of [batch, slots, 2, width]. Read as
    unit-stride, every request after the first gets another request's token.
    """
    width, vocab, slots, slot = MIN_WIDTH, 97, 5, 3
    gen = torch.Generator(device="cuda").manual_seed(bs)
    norm = _norm(width, gen)
    token_table = _randn((vocab, width), gen)
    slot_inputs = _randn((bs, slots, 2, width), gen)[:, slot]
    previous = torch.randint(0, vocab, (bs, slots), device="cuda", generator=gen)[:, 1]
    w_qkv = _randn((width, 3 * width), gen, width**-0.5)
    x = torch.full((2 * bs, width), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = corrector_norm_gemm(
        x,
        norm.weight,
        EPS,
        w_qkv,
        token_table=token_table,
        previous=previous,
        slot_inputs=slot_inputs,
    )
    streams = token_table[previous][:, None, :] + slot_inputs
    assert torch.equal(x.view(bs, 2, width), streams)
    normed = _rms_norm(streams.view(2 * bs, width), norm)
    _assert_gemm_close(out, torch.matmul(normed, w_qkv), normed, w_qkv)


@pytest.mark.parametrize(
    "bs,width,emb", [(1, MIN_WIDTH, 32), (8, 256, 192), (8, MAX_WIDTH, 256)]
)
def test_head_correction_matches_the_unfused_head(bs, width, emb):
    slots, slot, hidden_size = 3, 1, 40
    gen = torch.Generator(device="cuda").manual_seed(bs * 1000 + width + emb)
    norm = _norm(width, gen)
    streams = _randn((bs, 2, width), gen)
    # As propose passes them: one slot of [batch, slots, emb] and a transposed
    # column block of the head's first weight.
    hidden_part = torch.randn((bs, slots, emb), device="cuda", generator=gen)[:, slot]
    head_weight = torch.randn(
        (emb, hidden_size + width), device="cuda", generator=gen
    ) * (width**-0.5)
    state_t = head_weight[:, hidden_size:].T
    out = corrector_head_correction(streams, norm.weight, EPS, hidden_part, state_t)
    state = _rms_norm(streams[:, 1].float(), norm)
    ref = nn.functional.silu(torch.addmm(hidden_part, state, state_t))
    # FP32 throughout: reordering a sum of width products moves it by about
    # width * 2^-24 of the sum of their magnitudes.
    atol = width * 2.0**-24 * (state.abs() @ state_t.abs()).amax().item()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=atol)


def _propose(bs, width, layers, *, heads=2, emb=64, table_view=False):
    """The last slot's correction of a rollout whose other slots keep unary picks.

    The picks before it are fixed, so the fused and unfused rollouts walk the same
    tokens and the correction carries every slot's and block's streams.
    """
    hidden_size, slots, vocab, window = 48, 4, 97, 5
    dtype = torch.bfloat16
    torch.manual_seed(bs * 1000 + width + layers)
    config = {
        "d_model": width,
        "heads": heads,
        "layers": layers,
        "context_window": window,
        "context_attention": True,
    }
    corrector = TransformerCorrector(hidden_size, config, eps=EPS).to("cuda", dtype)
    embedding = nn.Embedding(vocab, hidden_size).to("cuda", dtype)
    embed_proj = nn.Sequential(
        nn.Linear(hidden_size + width, emb, bias=False),
        nn.SiLU(),
        nn.Linear(emb, vocab, bias=False),
    ).to("cuda", dtype)
    hidden = torch.randn((bs, slots, hidden_size), device="cuda", dtype=dtype)
    context = torch.randn((bs, window, hidden_size), device="cuda", dtype=dtype)
    token_inputs = corrector.token_table(embedding, vocab)
    if table_view:
        token_inputs = token_inputs.T.contiguous().T
    corrections = []
    hook = embed_proj[2].register_forward_pre_hook(
        lambda module, args: corrections.append(args[0].float())
    )
    picks, _ = corrector.propose(
        hidden=hidden,
        anchors=torch.randint(0, vocab, (bs, slots), device="cuda")[:, 0],
        context_kv=corrector.project_context(context),
        context_mask=torch.rand((bs, window), device="cuda") < 0.7,
        token_inputs=token_inputs,
        embed_proj=embed_proj,
        unary_picks=torch.randint(0, vocab, (bs, slots - 1), device="cuda"),
        unary_scores=torch.zeros((bs, 1, vocab), device="cuda", dtype=dtype),
    )
    hook.remove()
    (correction,) = corrections
    return correction, picks, slots


# A slot's streams pass 4 rounded steps a block and each can land one BF16 ulp
# (2^-7) off the unfused one; 8 independent steps of 2 blocks add up to about
# 2^-7 * sqrt(8) = 2.2%. Measured on gfx950 over 72 seeded rollouts: at most 0.8%.
ROLLOUT_ATOL_OF_MAX = 0.04


@pytest.mark.parametrize(
    "bs,width,layers,emb",
    [(1, MIN_WIDTH, 1, 64), (3, 256, 2, 256), (18, 256, 2, 256), (MAX_ROWS // 2, MAX_WIDTH, 2, 96)],
)
def test_fused_rollout_matches_the_unfused_rollout(bs, width, layers, emb):
    """The rollout's wiring: which streams, weights and slot each launch reads."""
    with envs.SGLANG_DOMINO_FUSED_ROLLOUT.override(False):
        ref, _, slots = _propose(bs, width, layers, emb=emb)
    with (
        envs.SGLANG_DOMINO_FUSED_ROLLOUT.override(True),
        patch.object(
            domino_rollout_fused,
            "corrector_norm_gemm",
            wraps=domino_rollout_fused.corrector_norm_gemm,
        ) as norm_gemm,
        patch.object(
            domino_rollout_fused,
            "corrector_head_correction",
            wraps=domino_rollout_fused.corrector_head_correction,
        ) as head_correction,
    ):
        out, _, _ = _propose(bs, width, layers, emb=emb)
    # The (slots - 1) unary slots skip the last block's cross-attn and MLP norm_gemms.
    assert norm_gemm.call_count == 3 * layers * slots - 2 * (slots - 1)
    # An emb that is neither a multiple of 64 nor a power of two keeps the unfused head.
    assert head_correction.call_count == (emb != 96)
    atol = ROLLOUT_ATOL_OF_MAX * ref.abs().amax().item()
    torch.testing.assert_close(out, ref, rtol=0, atol=atol)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(bs=MAX_ROWS // 2 + 1, width=MIN_WIDTH),
        dict(bs=2, width=MIN_WIDTH // 2),
        dict(bs=2, width=2 * MAX_WIDTH),
        dict(bs=2, width=96, heads=3),
        dict(bs=2, width=MIN_WIDTH, table_view=True),
    ],
    ids=[
        "over-max-requests",
        "narrow",
        "wide",
        "width-96",
        "table-view",
    ],
)
def test_rollout_outside_the_fused_coverage_stays_unfused(kwargs):
    """A launch holds MAX_ROWS rows of one tile layout: more requests, another
    width, or a strided table must run the unfused ops, not a truncated
    or misread fused launch."""
    with envs.SGLANG_DOMINO_FUSED_ROLLOUT.override(False):
        ref, ref_picks, _ = _propose(layers=1, **kwargs)
    outside = AssertionError("fused launch outside its coverage")
    with (
        envs.SGLANG_DOMINO_FUSED_ROLLOUT.override(True),
        patch.object(domino_rollout_fused, "corrector_norm_gemm", side_effect=outside),
        patch.object(domino_rollout_fused, "corrector_residual", side_effect=outside),
        patch.object(
            domino_rollout_fused, "corrector_head_correction", side_effect=outside
        ),
    ):
        out, picks, _ = _propose(layers=1, **kwargs)
    assert torch.equal(out, ref) and torch.equal(picks, ref_picks)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
