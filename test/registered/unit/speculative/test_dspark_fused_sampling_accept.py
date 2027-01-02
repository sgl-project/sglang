"""The fused DSpark sampling accept against the eager one (softmax, top-p renorm,
chain rejection kernel, multinomial bonus): the same top-p kept set, probabilities
within fp32 rounding, the accept's output distribution, and run-to-run determinism."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, stage="base-b", runner_config="1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SLOTS = 7  # block 6: 7 verify rows a request
GAMMA = SLOTS - 1
VOCAB = 262144
TOP_PS = [0.99, 0.9, 1.0]
BATCHES = [1, 2, 4]


def _fused():
    from sglang.kernels.ops.speculative.dspark import fused_sampling_accept

    return fused_sampling_accept


def _grammar_mask(rows, gen, *, banned_frac=0.05):
    """An xgrammar-layout bitmask [rows, VOCAB / 32] int32 (bit set = allowed)."""
    allowed = torch.rand(rows, VOCAB, device="cuda", generator=gen) >= banned_frac
    bits = allowed.view(rows, VOCAB // 32, 32).to(torch.int64)
    words = (bits << torch.arange(32, device="cuda")).sum(-1)
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32).contiguous(), allowed


def _apply_mask(logits, allowed):
    """What ``apply_token_bitmask`` does: the disallowed logits to -inf, in place."""
    logits.masked_fill_(~allowed, float("-inf"))


def _eager_top_p(logits, temps, top_ps, *, with_softmax=False):
    """The eager accept's target probabilities (build_speculative_verify_target_probs
    without top-k): softmax(logits / T), then the Triton top-p renorm."""
    from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton

    rows = logits.shape[0]
    t = temps.repeat_interleave(SLOTS).view(rows, 1)
    probs = torch.softmax(logits / t, dim=-1)
    out = probs
    if top_ps is not None:
        out = top_p_renorm_probs_triton(probs, top_ps.repeat_interleave(SLOTS))
    return (out, probs) if with_softmax else out


def _broad_logits(bs, gen):
    """Served-like rows: a broad tail plus a few strong tokens, several sharpnesses."""
    rows = bs * SLOTS
    x = torch.randn(rows, VOCAB, device="cuda", generator=gen)
    scale = torch.tensor([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0], device="cuda")
    x = x * scale.repeat(bs)[:rows, None]
    hot = torch.randint(0, VOCAB, (rows, 16), device="cuda", generator=gen)
    x.scatter_add_(1, hot, torch.rand(rows, 16, device="cuda", generator=gen) * 20)
    return x.contiguous()


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "grammar"])
@pytest.mark.parametrize("top_p", [0.99, 0.9, 0.5, 1.0])
def test_top_p_kept_set_and_probs_match_eager(top_p, masked):
    """Check 1 and 2: on the same logits, the kept set equals the eager renorm's and
    the probabilities agree to fp32 rounding (12 batches of 4 requests, 336 rows).
    The two softmaxes sum in different orders, so a token whose probability ties the
    pivot to within rounding may fall on either side: such boundary flips are
    counted and must be ties; any other difference fails."""
    fused = _fused()
    gen = torch.Generator(device="cuda").manual_seed(int(top_p * 1000) + masked)
    mismatched = flipped = rows = 0
    max_rel = 0.0
    for _ in range(12):
        bs = 4
        logits = _broad_logits(bs, gen)
        temps = torch.ones(bs, device="cuda")
        top_ps = None if top_p == 1.0 else torch.full((bs,), top_p, device="cuda")
        bitmask = None
        if masked:
            bitmask, allowed = _grammar_mask(bs * SLOTS, gen)
        want_logits = logits.clone()
        if masked:
            _apply_mask(want_logits, allowed)
        want, soft = _eager_top_p(want_logits, temps, top_ps, with_softmax=True)
        got_logits = logits.clone()
        got = fused.fused_top_p_probs(
            target_logits=got_logits,
            temperatures=temps,
            top_ps=top_ps,
            slots=SLOTS,
            grammar_mask=bitmask,
        )
        # The mask is applied in place, as apply_token_bitmask does.
        assert torch.equal(got_logits, want_logits)
        # Below 1e-30 the two exps may flush to zero differently: not a kept-set matter.
        differ = ((got > 0) != (want > 0)) & ((got > 1e-30) | (want > 1e-30))
        rows += got.shape[0]
        for r in differ.any(dim=1).nonzero().flatten().tolist():
            pivot = soft[r][want[r] > 0].min()
            ties = (soft[r][differ[r]] - pivot).abs() <= 1e-4 * pivot
            flipped += int(differ[r].sum())
            mismatched += int((~ties).sum())
        kept = (want > 1e-30) & ~differ
        rel = ((got - want).abs() / want.clamp_min(1e-30))[kept]
        max_rel = max(max_rel, float(rel.max()))
        ones = torch.ones(got.shape[0], device="cuda")
        assert torch.allclose(got.sum(-1), ones, atol=1e-4)
    print(
        f"top_p={top_p} masked={masked}: {rows} rows, {flipped} boundary-tie tokens "
        f"flipped, {mismatched} other differences, max rel {max_rel:.2e}"
    )
    assert mismatched == 0
    assert max_rel < 1e-4


def _concentrated_case(bs, gen, *, top_p, masked):
    """Requests whose target and draft mass sits on 48 live tokens (the rest at -30),
    so the accept's output distribution can be binned: candidates drawn from the
    draft distribution, as the served draft samples them."""
    rows = bs * SLOTS
    live = torch.randperm(VOCAB, device="cuda", generator=gen)[:48]
    logits = torch.full((rows, VOCAB), -30.0, device="cuda")
    vals = torch.randn(rows, 48, device="cuda", generator=gen) * 1.5
    logits[:, live] = vals
    draft = torch.full((bs, GAMMA, VOCAB), -30.0, device="cuda")
    noise = torch.randn(bs, GAMMA, 48, device="cuda", generator=gen) * 0.8
    draft[:, :, live] = vals.view(bs, SLOTS, 48)[:, :GAMMA] + noise
    draft = draft.to(torch.bfloat16)
    q = torch.softmax(draft.float(), dim=-1)
    drafted = torch.multinomial(q.view(-1, VOCAB), 1, generator=gen).view(bs, GAMMA)
    candidates = torch.cat(
        [torch.randint(0, VOCAB, (bs, 1), device="cuda", generator=gen), drafted], 1
    )
    bitmask = allowed = None
    if masked:
        allowed = torch.ones(rows, VOCAB, dtype=torch.bool, device="cuda")
        # Ban a third of the live tokens per row, the drafted token of row 1 included.
        ban = live[torch.randperm(48, device="cuda", generator=gen)[:16]]
        allowed[:, ban] = False
        for b in range(bs):
            allowed[b * SLOTS + 1, candidates[b, 2]] = False
        bits = allowed.view(rows, VOCAB // 32, 32).to(torch.int64)
        words = (bits << torch.arange(32, device="cuda")).sum(-1)
        words = torch.where(words >= 2**31, words - 2**32, words)
        bitmask = words.to(torch.int32).contiguous()
    temps = torch.ones(bs, device="cuda")
    top_ps = None if top_p == 1.0 else torch.full((bs,), top_p, device="cuda")
    return SimpleNamespace(
        logits=logits.contiguous(), draft=draft, candidates=candidates,
        temps=temps, top_ps=top_ps, bitmask=bitmask, allowed=allowed,
    )  # fmt: skip


def _expected(case, bs, sim_len=None):
    """[bs, GAMMA + 1, VOCAB] float64 law of (correct_len, bonus) of the chain accept
    on the eager probabilities (or of the bonus at ``sim_len``: [bs, 1, VOCAB])."""
    logits = case.logits.clone()
    if case.allowed is not None:
        _apply_mask(logits, case.allowed)
    p = _eager_top_p(logits, case.temps, case.top_ps).double().view(bs, SLOTS, VOCAB)
    if sim_len is not None:
        return p[:, sim_len : sim_len + 1]
    q = torch.softmax(case.draft.float(), dim=-1).double()
    law = torch.zeros(bs, SLOTS, VOCAB, dtype=torch.float64, device="cuda")
    for b in range(bs):
        reach = 1.0
        for i in range(GAMMA):
            tok = int(case.candidates[b, i + 1])
            qi, pi = q[b, i, tok], p[b, i, tok]
            a = 0.0 if qi <= 0 else min(1.0, float(pi / qi))
            res = (p[b, i] - q[b, i]).clamp_min(0)
            if res.sum() > 0:
                law[b, i] = reach * (1 - a) * res / res.sum()
            reach *= a
        law[b, GAMMA] = reach * p[b, GAMMA]
    return law


def _chi_square_p(counts, expected_probs, n):
    """p-value of Pearson's chi-square, bins with expected count < 5 merged."""
    from scipy.stats import chi2

    exp = expected_probs.flatten() * n
    obs = counts.flatten().double()
    big = exp >= 5
    e = torch.cat([exp[big], exp[~big].sum().view(1)])
    o = torch.cat([obs[big], obs[~big].sum().view(1)])
    keep = e > 0
    stat = float((((o - e) ** 2) / e)[keep].sum())
    dof = int(keep.sum()) - 1
    return float(chi2.sf(stat, dof)), dof


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "grammar"])
@pytest.mark.parametrize("top_p", TOP_PS)
@pytest.mark.parametrize("bs", BATCHES)
def test_accept_distribution(bs, top_p, masked):
    """Check 3: the fused accept's (correct_len, bonus) and simulated bonus follow the
    chain rule's law on the eager probabilities (chi-square, 6000 draws a request)."""
    fused = _fused()
    seed = bs * 100 + int(top_p * 10) + masked
    gen = torch.Generator(device="cuda").manual_seed(seed)
    case = _concentrated_case(bs, gen, top_p=top_p, masked=masked)
    n = 6000
    sim_len = torch.tensor([3], dtype=torch.int64, device="cuda")
    counts = torch.zeros(bs, SLOTS, VOCAB, dtype=torch.int64, device="cuda")
    sim_counts = torch.zeros(bs, 1, VOCAB, dtype=torch.int64, device="cuda")
    rows = torch.arange(bs, device="cuda")
    torch.cuda.manual_seed(7)
    for _ in range(n):
        logits = case.logits.clone()
        correct_len, bonus, _ = fused.fused_sampling_accept(
            candidates=case.candidates, target_logits=logits, temperatures=case.temps,
            top_ps=case.top_ps, draft_logits=case.draft, draft_temperatures=case.temps,
            grammar_mask=case.bitmask,
        )  # fmt: skip
        counts[rows, correct_len.long(), bonus] += 1
        _, sim_bonus, _ = fused.fused_sampling_accept(
            candidates=case.candidates, target_logits=logits, temperatures=case.temps,
            top_ps=case.top_ps, draft_logits=case.draft, draft_temperatures=case.temps,
            grammar_mask=case.bitmask, simulated_correct_len=sim_len,
        )  # fmt: skip
        sim_counts[rows, 0, sim_bonus] += 1
    law = _expected(case, bs)
    sim_law = _expected(case, bs, sim_len=3)
    for b in range(bs):
        p_val, dof = _chi_square_p(counts[b], law[b], n)
        sim_p, sim_dof = _chi_square_p(sim_counts[b], sim_law[b], n)
        print(
            f"bs={bs} top_p={top_p} masked={masked} req={b}: accept p={p_val:.3f} "
            f"(dof {dof}), sim bonus p={sim_p:.3f} (dof {sim_dof})"
        )
        assert p_val > 1e-3 and sim_p > 1e-3
        # A banned token is never emitted.
        if case.allowed is not None:
            banned = ~case.allowed.view(bs, SLOTS, VOCAB)[b]
            assert int(counts[b][banned].sum()) == 0


@pytest.mark.parametrize("sim", [False, True], ids=["real", "sim"])
@pytest.mark.parametrize("top_p", TOP_PS)
@pytest.mark.parametrize("bs", BATCHES)
def test_run_to_run_bitwise(bs, top_p, sim):
    """Check 4: from one generator state, 20 steps give the same outputs bitwise, and
    the generator ends in the same state."""
    fused = _fused()
    gen = torch.Generator(device="cuda").manual_seed(bs + int(top_p * 100))
    logits = _broad_logits(bs, gen)
    bitmask, _ = _grammar_mask(bs * SLOTS, gen)
    draft = (
        logits.view(bs, SLOTS, VOCAB)[:, :GAMMA]
        + torch.randn(bs, GAMMA, VOCAB, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    candidates = torch.randint(0, VOCAB, (bs, SLOTS), device="cuda", generator=gen)
    candidates[:, 1:] = draft.float().argmax(-1)
    temps = torch.ones(bs, device="cuda")
    top_ps = None if top_p == 1.0 else torch.full((bs,), top_p, device="cuda")
    sim_len = torch.tensor([2], dtype=torch.int64, device="cuda") if sim else None

    def run():
        torch.cuda.manual_seed(99)
        outs = []
        for _ in range(20):
            res = fused.fused_sampling_accept(
                candidates=candidates, target_logits=logits.clone(), temperatures=temps,
                top_ps=top_ps, draft_logits=draft, draft_temperatures=temps,
                grammar_mask=bitmask, simulated_correct_len=sim_len,
            )  # fmt: skip
            outs.append(torch.cat([r.to(torch.int64) for r in res]))
        return torch.stack(outs), torch.cuda.get_rng_state()

    first, state1 = run()
    second, state2 = run()
    assert torch.equal(first, second)
    assert torch.equal(state1, state2)


def test_warm_builds_every_variant():
    """Check 5: after warm_fused_sampling_accept, no batch size, mode or per-request
    vector alignment builds another Triton variant (Triton's JIT cache hook counts
    every in-process build or cache load)."""
    import triton

    fsa = _fused()
    # the module's kernels drop the variants earlier tests of this process built, so
    # the warm-up builds (or loads) every variant again
    for kernel in vars(fsa).values():
        if isinstance(kernel, triton.runtime.jit.JITFunction):
            kernel.device_caches.clear()
    built = []

    def hook(*, fn=None, **_):
        built.append(getattr(fn, "name", "?"))

    sim_len = torch.zeros((1,), dtype=torch.int64, device="cuda")
    old = triton.knobs.runtime.jit_cache_hook
    triton.knobs.runtime.jit_cache_hook = hook
    try:
        for sim in (sim_len, None):
            fsa.warm_fused_sampling_accept(
                device=torch.device("cuda"), vocab=VOCAB, slots=SLOTS, draft_vocab=VOCAB,
                draft_dtype=torch.bfloat16, simulated_correct_len=sim,
            )  # fmt: skip
        warm = len(built)
        gen = torch.Generator(device="cuda").manual_seed(5)
        for bs in (1, 2, 3, 5, 8, 16, 17, 32, 48):
            for odd in (False, True):
                logits = _broad_logits(bs, gen)
                bitmask, _ = _grammar_mask(bs * SLOTS, gen)
                draft = torch.randn(bs, GAMMA, VOCAB, device="cuda", generator=gen)
                draft = draft.to(torch.bfloat16)
                cands = torch.randint(
                    0, VOCAB, (bs + 1, SLOTS), device="cuda", generator=gen
                )
                vec = torch.rand(bs + 1, device="cuda", generator=gen) + 0.5
                # odd: per-request vectors one element into their buffers (4 or 8 B aligned)
                k = int(odd)
                for top_p in (True, False):
                    for masked in (True, False):
                        for sim in (sim_len, None):
                            fsa.fused_sampling_accept(
                                candidates=cands[k : k + bs], target_logits=logits.clone(),
                                temperatures=vec[k : k + bs],
                                top_ps=vec[k : k + bs].clamp(max=0.99) if top_p else None,
                                draft_logits=draft, draft_temperatures=vec[k : k + bs],
                                grammar_mask=bitmask if masked else None,
                                simulated_correct_len=sim,
                            )  # fmt: skip
        torch.cuda.synchronize()
    finally:
        triton.knobs.runtime.jit_cache_hook = old
    assert warm > 0
    assert built[warm:] == [], built[warm:]


def _split_call(fsa, world, kwargs, logits, draft_on_split=False):
    """fused_sampling_accept on ``world`` ranks run as threads on one GPU, each on
    its column share of ``logits`` (and of the draft logits with ``draft_on_split``;
    the all-gather: concatenation in rank order, on the shared default stream);
    returns each rank's outputs."""
    import threading

    slots, barrier = [None] * world, threading.Barrier(world)
    width = logits.shape[1] // world
    outs, errors = [None] * world, []

    def gather_of(rank):
        def gather(out, inp):
            slots[rank] = inp
            barrier.wait()
            torch.cat(slots, out=out)
            barrier.wait()

        return gather

    def run(rank):
        try:
            split = fsa.VocabSplit(rank=rank, world=world, gather=gather_of(rank))
            share = logits[:, rank * width : (rank + 1) * width].contiguous()
            args = dict(kwargs)
            if draft_on_split:
                draft = kwargs["draft_logits"]
                args["draft_logits"] = draft[
                    ..., rank * width : (rank + 1) * width
                ].contiguous()
            res = fsa.fused_sampling_accept(
                **args, target_logits=share, vocab_split=split
            )
            outs[rank] = torch.cat([r.to(torch.int64) for r in res])
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return outs


@pytest.mark.parametrize(
    "draft_split", [False, True], ids=["draft-whole", "draft-split"]
)
@pytest.mark.parametrize("sim", [False, True], ids=["real", "sim"])
@pytest.mark.parametrize("top_p", [0.99, 1.0])
@pytest.mark.parametrize("bs", [9, 25])
def test_vocab_split_matches_whole(bs, top_p, sim, draft_split):
    """Check 6: split over 4 ranks' vocabulary shares, every rank returns what the
    unsplit accept returns for the same uniforms, bitwise (grammar mask on); with
    ``draft_split`` each rank also holds only its columns of the draft logits."""
    fsa = _fused()
    gen = torch.Generator(device="cuda").manual_seed(bs * 7 + int(top_p * 100) + sim)
    logits = _broad_logits(bs, gen)
    bitmask, _ = _grammar_mask(bs * SLOTS, gen)
    draft = (
        logits.view(bs, SLOTS, VOCAB)[:, :GAMMA]
        + torch.randn(bs, GAMMA, VOCAB, device="cuda", generator=gen)
    ).to(torch.bfloat16)
    q = torch.softmax(draft.float(), dim=-1).view(-1, VOCAB)
    candidates = torch.randint(0, VOCAB, (bs, SLOTS), device="cuda", generator=gen)
    candidates[:, 1:] = torch.multinomial(q, 1, generator=gen).view(bs, GAMMA)
    temps = torch.ones(bs, device="cuda")
    sim_len = torch.tensor([2], dtype=torch.int64, device="cuda") if sim else None
    for _ in range(4):
        uniforms = torch.rand((bs, SLOTS + sim), device="cuda", generator=gen)
        kwargs = dict(
            candidates=candidates, temperatures=temps,
            top_ps=None if top_p == 1.0 else torch.full((bs,), top_p, device="cuda"),
            draft_logits=draft, draft_temperatures=temps, grammar_mask=bitmask,
            simulated_correct_len=sim_len, uniforms=uniforms,
        )  # fmt: skip
        whole = torch.cat(
            [
                r.to(torch.int64)
                for r in fsa.fused_sampling_accept(
                    **kwargs, target_logits=logits.clone()
                )
            ]
        )
        for rank_out in _split_call(fsa, 4, kwargs, logits.clone(), draft_split):
            assert torch.equal(rank_out, whole)


class _PoisonedTorch:
    """``torch`` with ``empty`` filled with a sentinel (-7, or NaN), so an output the
    kernels leave unwritten shows."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def empty(*shape, dtype=None, device=None, **kw):
        t = torch.empty(*shape, dtype=dtype, device=device, **kw)
        return t.fill_(float("nan") if t.dtype.is_floating_point else -7)


def _boundary_draws(seed):
    """Batches of draws whose target coin x mass lies within a few ulps of a
    vocabulary chunk boundary, where the chunks' separately rounded prefix sums can
    overlap or leave a gap: (first draw, draws, accept kwargs, target logits, allowed
    tokens) a batch of 16 requests."""
    bs, chunk, nt, window = 16, 4096, VOCAB // 4096, 32
    gen = torch.Generator(device="cuda").manual_seed(seed)
    # chunk masses over many orders of magnitude, and each chunk's first and last 16
    # tokens banned, so a token at a chunk's edge has probability 0
    level = torch.rand(nt, device="cuda", generator=gen) * 24.0 - 12.0
    row = level.repeat_interleave(chunk) + torch.randn(
        VOCAB, device="cuda", generator=gen
    )
    edge = torch.arange(VOCAB, device="cuda") % chunk
    row[(edge < 16) | (edge >= chunk - 16)] = float("-inf")
    p = torch.softmax(row.double(), dim=0)
    bounds = torch.cumsum(p.view(nt, chunk).sum(1), 0)[:-1]  # the 63 inner boundaries
    logits = row.expand(bs * SLOTS, VOCAB).contiguous()
    draft = torch.zeros(bs, GAMMA, VOCAB, dtype=torch.bfloat16, device="cuda")
    candidates = torch.zeros(bs, SLOTS, dtype=torch.int64, device="cuda")
    temps = torch.ones(bs, device="cuda")
    sim_len = torch.tensor(
        [GAMMA], dtype=torch.int64, device="cuda"
    )  # p of the last row
    # coins stepping by fp32 ulps across each boundary
    steps = torch.arange(-window, window + 1, device="cuda", dtype=torch.float32)
    base = bounds.float()
    coins = (
        base[:, None] + steps[None, :] * torch.finfo(torch.float32).eps * base[:, None]
    ).flatten()
    coins = coins.clamp(0.0, 1.0 - 2**-24)
    allowed = torch.isfinite(row)
    for i in range(0, coins.numel(), bs):
        c = coins[i : i + bs]
        uni = torch.ones(bs, SLOTS + 1, device="cuda")
        uni[: c.numel(), SLOTS] = c
        kwargs = dict(
            candidates=candidates, temperatures=temps, top_ps=None, draft_logits=draft,
            draft_temperatures=temps, simulated_correct_len=sim_len, uniforms=uni,
        )  # fmt: skip
        yield i, c.numel(), kwargs, logits, allowed


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draw_at_chunk_boundaries(seed, monkeypatch):
    """Check 7: draws at the vocabulary chunk boundaries (``_boundary_draws``). Every
    draw writes exactly one token, of positive probability, the same on every run."""
    fused = _fused()
    monkeypatch.setattr(fused, "torch", _PoisonedTorch())
    for i, n, kwargs, logits, allowed in _boundary_draws(seed):
        outs = []
        for _ in range(3):
            _, bonus, _ = fused.fused_sampling_accept(
                **kwargs, target_logits=logits.clone()
            )
            outs.append(bonus.clone())
        for o in outs[1:]:
            assert torch.equal(o, outs[0]), f"draws {i}..{i + n}: runs differ"
        tok = outs[0][:n]
        assert bool(((tok >= 0) & (tok < VOCAB)).all()), (
            f"draws {i}..{i + n}: {tok.tolist()}"
        )
        assert bool(allowed[tok].all()), f"draws {i}..{i + n}: a token of probability 0"


@pytest.mark.parametrize(
    "draft_split", [False, True], ids=["draft-whole", "draft-split"]
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_draw_at_chunk_boundaries(seed, draft_split, monkeypatch):
    """Check 8: the same boundary draws split over 4 ranks' vocabulary shares (with
    ``draft_split`` the draft logits too): every rank returns what the unsplit accept
    returns, bitwise, and the token has positive probability."""
    fused = _fused()
    monkeypatch.setattr(fused, "torch", _PoisonedTorch())
    for i, n, kwargs, logits, allowed in _boundary_draws(seed):
        whole = torch.cat(
            [
                r.to(torch.int64)
                for r in fused.fused_sampling_accept(
                    **kwargs, target_logits=logits.clone()
                )
            ]
        )
        for rank, rank_out in enumerate(
            _split_call(fused, 4, kwargs, logits.clone(), draft_split)
        ):
            assert torch.equal(rank_out, whole), (
                f"draws {i}..{i + n}: rank {rank} differs"
            )
        bs = kwargs["candidates"].shape[0]
        tok = whole[bs : bs + n]
        assert bool(allowed[tok].all()), f"draws {i}..{i + n}: a token of probability 0"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
