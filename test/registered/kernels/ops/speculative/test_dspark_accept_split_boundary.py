"""The ROCm DSpark split accept (``dspark_accept_split``): final-token draws at the
vocabulary chunk boundaries, and agreement with the classic chain kernel on random
draws."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SLOTS = 7  # verify rows a request
GAMMA = SLOTS - 1
VOCAB = 262144
UNWRITTEN = -7  # the predicts sentinel: no chunk wrote the token


def _run_split(logits, temps, candidates, draft_probs, uniforms, final_uniforms):
    """(accept_token_num, final token) of chain_speculative_sampling_split, with the
    output buffers filled with UNWRITTEN first."""
    from sglang.kernels.ops.speculative.dspark.dspark_accept_split import (
        chain_speculative_sampling_split,
    )

    bs = candidates.shape[0]
    predicts = torch.full((bs * SLOTS,), UNWRITTEN, dtype=torch.int32, device="cuda")
    accept_num = torch.full((bs,), UNWRITTEN, dtype=torch.int32, device="cuda")
    chain_speculative_sampling_split(
        predicts=predicts,
        accept_index=torch.full(
            (bs, SLOTS), UNWRITTEN, dtype=torch.int32, device="cuda"
        ),
        accept_token_num=accept_num,
        candidates=candidates,
        retrive_index=torch.arange(bs * SLOTS, device="cuda").view(bs, SLOTS),
        uniform_samples=uniforms,
        uniform_samples_for_final_sampling=final_uniforms,
        target_logits=logits,
        temperatures=temps,
        draft_probs=draft_probs,
    )
    rows = torch.arange(bs, device="cuda")
    final = predicts.view(bs, SLOTS)[rows, accept_num.long().clamp(0, GAMMA)]
    return accept_num.long(), final.long()


def _boundary_draws(seed):
    """Batches of 16 final draws whose target coin x mass lies within 32 fp32 ulps of
    one of the 63 inner chunk boundaries (the kernel's 64 chunks of 4096 columns),
    where separately rounded chunk prefix sums can overlap or leave a gap. Every
    draft is accepted (coins 0, q = 1 on a token of positive p), so the final token
    is drawn from p of the last row. Each chunk's first and last 16 tokens are
    banned, so a token at a chunk's edge has probability 0. Yields (first draw,
    draws, args of _run_split, allowed tokens)."""
    bs, chunk, window = 16, 4096, 32
    nt = VOCAB // chunk
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # chunk masses over many orders of magnitude
    level = torch.rand(nt, device="cuda", generator=gen) * 24.0 - 12.0
    noise = torch.randn(VOCAB, device="cuda", generator=gen)
    row = level.repeat_interleave(chunk) + noise
    edge = torch.arange(VOCAB, device="cuda") % chunk
    row[(edge < 16) | (edge >= chunk - 16)] = float("-inf")
    allowed = torch.isfinite(row)
    p = torch.softmax(row.double(), dim=0)
    bounds = torch.cumsum(p.view(nt, chunk).sum(1), 0)[:-1].float()
    eps = torch.finfo(torch.float32).eps
    steps = torch.arange(-window, window + 1, device="cuda", dtype=torch.float32)
    coins = (bounds[:, None] * (1.0 + steps[None, :] * eps)).flatten()
    coins = coins.clamp(0.0, 1.0 - 2**-24)
    logits = row.expand(bs * SLOTS, VOCAB).contiguous()
    tok = int(row.argmax())
    candidates = torch.full((bs, SLOTS), tok, dtype=torch.int64, device="cuda")
    draft_probs = torch.zeros(bs, GAMMA, VOCAB, device="cuda")
    draft_probs[:, :, tok] = 1.0
    temps = torch.ones(bs, device="cuda")
    uniforms = torch.zeros(bs, GAMMA, device="cuda")
    for i in range(0, coins.numel(), bs):
        c = coins[i : i + bs]
        final_uniforms = torch.zeros(bs, device="cuda")
        final_uniforms[: c.numel()] = c
        args = (logits, temps, candidates, draft_probs, uniforms, final_uniforms)
        yield i, c.numel(), args, allowed


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draw_at_chunk_boundaries(seed):
    """3 seeds x 63 boundaries x 65 ulp steps = 12,285 draws: every draw writes one
    token, of positive probability, the same on every run."""
    draws = unwritten = zero_prob = nondeterministic = 0
    for _, n, args, allowed in _boundary_draws(seed):
        runs = []
        for _ in range(3):
            accept_num, final = _run_split(*args)
            assert bool((accept_num == GAMMA).all())
            runs.append(final[:n])
        first = runs[0]
        missing = first == UNWRITTEN
        draws += n
        unwritten += int(missing.sum())
        zero_prob += int((~missing & ~allowed[first.clamp(0, VOCAB - 1)]).sum())
        differ = torch.zeros_like(missing)
        for other in runs[1:]:
            differ |= other != first
        nondeterministic += int(differ.sum())
    print(
        f"seed {seed}: {draws} draws, {unwritten} unwritten, {zero_prob} of "
        f"probability 0, {nondeterministic} differ across runs"
    )
    assert (unwritten, zero_prob, nondeterministic) == (0, 0, 0)


def _classic(logits, temps, candidates, draft_probs, uniforms, final_uniforms):
    """(accept_token_num, final token) of the classic chain kernel on the softmax of
    the same logits."""
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )

    bs = candidates.shape[0]
    target_probs = torch.softmax(logits / temps.repeat_interleave(SLOTS)[:, None], -1)
    next_token = torch.arange(1, SLOTS + 1, device="cuda").repeat(bs, 1)
    next_token[:, -1] = -1
    predicts = torch.full((bs * SLOTS,), UNWRITTEN, dtype=torch.int32, device="cuda")
    accept_num = torch.full((bs,), UNWRITTEN, dtype=torch.int32, device="cuda")
    chain_speculative_sampling_triton(
        predicts=predicts,
        accept_index=torch.full(
            (bs, SLOTS), UNWRITTEN, dtype=torch.int32, device="cuda"
        ),
        accept_token_num=accept_num,
        candidates=candidates,
        retrive_index=torch.arange(bs * SLOTS, device="cuda").view(bs, SLOTS),
        retrive_next_token=next_token,
        retrive_next_sibling=torch.full((bs, SLOTS), -1, device="cuda"),
        uniform_samples=uniforms,
        uniform_samples_for_final_sampling=final_uniforms,
        target_probs=target_probs.view(bs, SLOTS, VOCAB),
        draft_probs=draft_probs,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    rows = torch.arange(bs, device="cuda")
    final = predicts.view(bs, SLOTS)[rows, accept_num.long().clamp(0, GAMMA)]
    return accept_num.long(), final.long()


def test_matches_classic_kernel():
    """Random served-like draws (a broad tail plus a few strong tokens, drafts drawn
    from a draft close to the target): the accept lengths equal the classic kernel's,
    and the final tokens too, but for draws within rounding of a token boundary (the
    two kernels sum the probabilities in different orders)."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    draws = len_differ = token_differ = 0
    for bs in (1, 4, 16, 64):
        for _ in range(10):
            rows = bs * SLOTS
            x = torch.randn(rows, VOCAB, device="cuda", generator=gen) * 4.0
            hot = torch.randint(0, VOCAB, (rows, 16), device="cuda", generator=gen)
            boost = torch.rand(rows, 16, device="cuda", generator=gen) * 20
            x.scatter_add_(1, hot, boost)
            temps = torch.rand(bs, device="cuda", generator=gen) * 0.8 + 0.6
            d = x.view(bs, SLOTS, VOCAB)[:, :GAMMA]
            d = d + torch.randn(bs, GAMMA, VOCAB, device="cuda", generator=gen)
            q = torch.softmax(d / temps.view(bs, 1, 1), dim=-1).contiguous()
            candidates = torch.randint(
                0, VOCAB, (bs, SLOTS), device="cuda", generator=gen
            )
            drafted = torch.multinomial(q.view(-1, VOCAB), 1, generator=gen)
            candidates[:, 1:] = drafted.view(bs, GAMMA)
            uniforms = torch.rand(bs, GAMMA, device="cuda", generator=gen)
            final_uniforms = torch.rand(bs, device="cuda", generator=gen)
            args = (x.contiguous(), temps, candidates, q, uniforms, final_uniforms)
            split_len, split_tok = _run_split(*args)
            ref_len, ref_tok = _classic(*args)
            assert bool((split_tok >= 0).all())
            draws += bs
            len_differ += int((split_len != ref_len).sum())
            token_differ += int(((split_len == ref_len) & (split_tok != ref_tok)).sum())
    print(
        f"{draws} draws: {len_differ} accept lengths and {token_differ} final tokens "
        f"differ from the classic kernel"
    )
    assert len_differ == 0
    assert token_differ <= draws // 100


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
