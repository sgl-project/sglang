import sys

import pytest
import torch
from torch import nn

import sglang.srt.speculative.domino_corrector as dc
from sglang.srt.speculative.domino_corrector import (
    CorrectorSampling,
    TransformerCorrector,
)
from sglang.test.ci.ci_register import register_cuda_ci

# The kernel needs thread-block clusters (SM90+) and ~211 KB of shared memory per CTA at the served shape: a
# Blackwell data-center runner (it was developed and measured on GB300).
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_KERNEL_SERVES = dc._rollout_kernel_serves

# Real requirements of the kernel, not the tested range: clusters (SM90+) for every shape, and for the served
# shape its per-CTA layout (211,216 B dynamic at 16 CTAs plus under 1 KB static, rounded up to 213 KB).
_SERVED_SMEM = 213 * 1024
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="needs thread-block clusters (SM90+)",
)
_served_fits = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_properties(0).shared_memory_per_block_optin < _SERVED_SMEM,
    reason="the served layout needs ~213 KB of shared memory per block",
)

# (target hidden, width, heads, layers, window, vocab, emb_dim, pool, slots, unary slots, batch)
SHAPES = {
    # The served drafter's corrector shape (Preview-v2: width 256, 4 heads, 2 layers, window 256, pool 2048,
    # block 8), with a small target hidden and vocabulary.
    "served": (512, 256, 4, 2, 256, 4096, 256, 2048, 7, 0, 4),
    # Another shape: head dim 32, one layer, a window not divisible by the chunks, emb_dim 40 (the scalar
    # put_span path), an unary slot, batch 5.
    "other": (384, 128, 4, 1, 40, 1000, 40, 100, 3, 1, 5),
    # Width 96 / head dim 32: 3 heads x 5 chunks = 15 window units on 16 CTAs (a CTA without a unit), and 6
    # columns per CTA (the scalar put_rows path).
    "three_heads": (256, 96, 3, 2, 50, 800, 48, 64, 4, 0, 3),
}


def _case(shape, seed):
    (
        hidden_size,
        width,
        heads,
        layers,
        window,
        vocab,
        emb_dim,
        pool,
        slots,
        unary,
        bs,
    ) = shape
    g = torch.Generator(device="cuda").manual_seed(seed)
    torch.manual_seed(seed)
    config = {
        "d_model": width,
        "heads": heads,
        "layers": layers,
        "context_window": window,
    }
    corrector = TransformerCorrector(hidden_size, config, 1e-6)
    embed_proj = nn.Sequential(
        nn.Linear(hidden_size + width, emb_dim, bias=False),
        nn.SiLU(),
        nn.Linear(emb_dim, vocab, bias=False),
    )
    with torch.no_grad():
        for module in (corrector, embed_proj):
            for name, param in module.named_parameters():
                if "norm" in name:
                    param.copy_(1 + 0.1 * torch.randn(param.shape))
                else:
                    param.copy_(torch.randn(param.shape) / param.shape[-1] ** 0.5)
    corrector = corrector.cuda().to(torch.bfloat16).eval()
    embed_proj = embed_proj.cuda().to(torch.bfloat16).eval()
    embedding = nn.Embedding(vocab, hidden_size).cuda().to(torch.bfloat16)

    def randn(*size, scale=1.0):
        return (torch.randn(*size, device="cuda", generator=g) * scale).to(
            torch.bfloat16
        )

    with torch.no_grad():
        context = corrector.project_context(randn(bs, window, hidden_size))
        token_inputs = corrector.token_table(embedding, vocab)
    filled = torch.randint(1, window + 1, (bs,), device="cuda", generator=g)
    filled[0] = 0  # a request with no window row yet (PD decode's first round)
    mask = torch.arange(window, device="cuda")[None, :] >= window - filled[:, None]
    context = context.masked_fill(~mask[:, :, None, None], 0)
    candidate_ids = torch.stack(
        [torch.randperm(vocab, device="cuda", generator=g)[:pool] for _ in range(bs)]
    )
    inputs = dict(
        hidden=randn(bs, slots, hidden_size),
        anchors=torch.randint(0, vocab, (bs,), device="cuda", generator=g),
        context_kv=context,
        context_mask=mask,
        token_inputs=token_inputs,
        unary_picks=torch.randint(0, vocab, (bs, unary), device="cuda", generator=g),
        # Wide score gaps: a greedy pick is decided far above rounding.
        unary_scores=torch.randn(bs, slots - unary, pool, device="cuda", generator=g)
        * 8,
        candidate_ids=candidate_ids,
    )
    # Mixed greedy and sampled rows with per-row temperatures; the noise is a view of a wider buffer, as the
    # captured sampler passes it ([corrected slots, max_bs, K][:, :bs]).
    noise = torch.empty((slots - unary, bs + 3, pool), device="cuda").exponential_(
        generator=g
    )
    sampling = CorrectorSampling(
        temperatures=0.5 + torch.rand(bs, device="cuda", generator=g),
        greedy_mask=torch.arange(bs, device="cuda") % 2 == 1,
        noise=noise[:, :bs],
    )
    return corrector, embed_proj, inputs, sampling


def _propose(corrector, embed_proj, inputs, sampling, *, kernel):
    dc._rollout_kernel_serves = _KERNEL_SERVES if kernel else (lambda *a, **k: False)
    try:
        with torch.no_grad():
            return corrector.propose(embed_proj=embed_proj, sampling=sampling, **inputs)
    finally:
        dc._rollout_kernel_serves = _KERNEL_SERVES


def _q_error_before_divergence(tokens_a, q_a, tokens_b, q_b, unary):
    err = 0.0
    for r in range(tokens_a.shape[0]):
        differ = (tokens_a[r] != tokens_b[r]).nonzero()
        upto = (int(differ[0]) + 1 if len(differ) else tokens_a.shape[1]) - unary
        if upto > 0:
            err = max(err, (q_a[r, :upto] - q_b[r, :upto]).abs().max().item())
    return err


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(name, marks=_served_fits) if name == "served" else name
        for name in SHAPES
    ],
)
def test_rollout_matches_reference(shape):
    corrector, embed_proj, inputs, sampling = _case(SHAPES[shape], seed=11)
    unary = inputs["unary_picks"].shape[1]
    bs = inputs["hidden"].shape[0]
    ref_tokens, ref_q = _propose(corrector, embed_proj, inputs, sampling, kernel=False)
    tokens, q = _propose(corrector, embed_proj, inputs, sampling, kernel=True)
    assert tokens.shape == ref_tokens.shape and q.shape == ref_q.shape

    # The kernel served this shape (it did not fall back).
    assert _KERNEL_SERVES(
        inputs["hidden"],
        corrector,
        num_unary_slots=unary,
        pool=inputs["candidate_ids"].shape[1],
        emb_dim=embed_proj[2].weight.shape[1],
    )
    # Uncorrected slots keep the unary picks.
    assert torch.equal(tokens[:, :unary], inputs["unary_picks"])
    # Same picks, greedy and sampled rows alike (same noise; wide score gaps).
    assert torch.equal(tokens, ref_tokens), (tokens, ref_tokens)
    # Greedy rows carry a point mass on their pick.
    greedy = sampling.greedy_mask
    assert torch.equal(q[greedy].sum(-1), torch.ones_like(q[greedy][..., 0]))

    # q within the reference's own rounding floor: the reference run per request (other GEMM kernels, other
    # rounding) against the batched reference is the null; the kernel may differ from the reference by at most
    # twice that (and 5e-3 absolute, the floor seen on GB300 at batch 1).
    alone = [
        _propose(
            corrector,
            embed_proj,
            {
                k: (v if k == "token_inputs" else v[r : r + 1])
                for k, v in inputs.items()
            },
            CorrectorSampling(
                temperatures=sampling.temperatures[r : r + 1],
                greedy_mask=sampling.greedy_mask[r : r + 1],
                noise=sampling.noise[:, r : r + 1],
            ),
            kernel=False,
        )
        for r in range(bs)
    ]
    alone_tokens = torch.cat([t for t, _ in alone])
    alone_q = torch.cat([qq for _, qq in alone])
    null = _q_error_before_divergence(ref_tokens, ref_q, alone_tokens, alone_q, unary)
    err = _q_error_before_divergence(ref_tokens, ref_q, tokens, q, unary)
    assert err <= max(2 * null, 5e-3), (err, null)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
