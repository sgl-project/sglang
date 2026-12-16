# SPDX-License-Identifier: Apache-2.0
"""Fused int8 DSpark markov walk (ops.speculative.dspark.markov_walk), synthetic W.

References replay the int8 planes of quantize_markov (the walker's own quantization)
in float64, emulating the kernel's fp32 op order and its bf16 rounding of the logits;
ties go to the smallest row, as in torch.argmax.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dspark import markov_walk as mw
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in mw.SUPPORTED_SM_CAPS,
    reason="the DSpark markov-walk kernel requires sm_90, sm_100, or sm_103",
)

DEV = "cuda"
SENTINEL = -777.0  # exact in bf16
# case -> (wgmma tiles per CTA, gamma, batch sizes): 1, 2, and 4 request-block regimes.
CASES = {
    "std": (18, 16, (1, 3, 16, 17, 33, 64, 65, 96, 128)),
    "big": (30, 15, (1, 5, 16, 17, 33, 64, 65, 96, 128)),
}


def _vocab_for(tiles: int) -> int:
    """Qwen3 / Qwen3.6 vocabularies on 132 SMs, else one with the same tile count."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if sms == 132:
        return {18: 151936, 30: 248320}[tiles]
    return sms * mw.WGMMA_TILE_ROWS * tiles - 5120


class Reference:
    """Exact replays of the kernel's arithmetic on the walker's int8 planes."""

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor):
        planes = mw.quantize_markov(w1, w2)
        self.vocab = w2.shape[0]
        self.q_hi, self.q_lo = planes["q_hi"], planes["q_lo"]
        self.s_hi, self.s_lo = planes["s_hi"].double(), planes["s_lo"].double()
        self.row_scale = planes["row_scale"].double()
        self.qw2_t = planes["q_w2"].float().t().contiguous()  # [256, V], integer-valued

    def logits(self, base_k: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """fp32 logits [n, V] in the kernel's op order, fma(sr, fmul(s_lo, 256 d_hi +
        d_lo), base), before its bf16 rounding (the int8 dots are exact in fp32)."""
        d_hi = (self.q_hi[prev].float() @ self.qw2_t).double()
        d_lo = (self.q_lo[prev].float() @ self.qw2_t).double()
        s_lo = self.s_lo[prev][:, None]
        bias = (s_lo * (256.0 * d_hi + d_lo).float().double()).float().double()
        return (self.row_scale * bias + base_k.double()).float()

    def greedy(self, base: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        prev, toks = anchor.clone(), []
        for k in range(base.shape[1]):
            prev = _first_argmax(self.logits(base[:, k], prev).bfloat16().float())
            toks.append(prev)
        return torch.stack(toks, 1)

    def path_logits(self, base: torch.Tensor, anchor: torch.Tensor, toks: torch.Tensor):
        """bf16 logits [n, K, V] along a given token path."""
        out = torch.empty(base.shape, dtype=torch.bfloat16, device=base.device)
        prev = anchor.clone()
        for k in range(base.shape[1]):
            out[:, k] = self.logits(base[:, k], prev).bfloat16()
            prev = toks[:, k]
        return out


def _first_argmax(x: torch.Tensor) -> torch.Tensor:
    m = x.max(-1, keepdim=True).values
    idx = torch.arange(x.shape[-1], device=x.device)
    return torch.where(x == m, idx, x.shape[-1]).min(-1).values


def _synthetic_weights(vocab: int):
    gen = torch.Generator(device=DEV).manual_seed(vocab)
    row_norm = torch.exp(0.3 * torch.randn(vocab, 1, device=DEV, generator=gen))
    w2 = 0.05 * row_norm * torch.randn(vocab, mw.MARKOV_RANK, device=DEV, generator=gen)
    w1 = torch.randn(vocab, mw.MARKOV_RANK, device=DEV, generator=gen)
    return w1.bfloat16(), w2.bfloat16()


def _batch(walker: mw.MarkovWalker, bs: int, seed: int):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    base = 2 * torch.randn(bs, walker.gamma, walker.vocab, device=DEV, generator=gen)
    anchor = torch.randint(0, walker.vocab, (bs,), device=DEV, generator=gen)
    anchor[-1] = walker.vocab - 1  # the last W1 row: the last CTA's tail tile
    return base.bfloat16(), anchor


@pytest.fixture(scope="module", autouse=True)
def _precompile_walk_variants():
    from sglang.kernels.jit.utils.compile.parallel import parallel_compile

    cap = torch.cuda.get_device_capability()
    builders = []
    for tiles in (18, 30):
        if cap == (9, 0):
            w_mask = 0x4A96 if tiles == 18 else 0x1BCB78F6
            builders.append(
                lambda t=tiles, m=w_mask: mw._jit_walk_module(
                    t, m, False, mw.WGMMA_RES, mw.WGMMA_RING
                )
            )
        m_mask = mw._wgmma_stream_mask(
            tiles, res=mw.MMA_SYNC_RES, ring=mw.MMA_SYNC_RING
        )
        builders.append(
            lambda t=tiles, m=m_mask: mw._jit_walk_module(
                t, m, True, mw.MMA_SYNC_RES, mw.MMA_SYNC_RING
            )
        )
    if cap == (10, 0):
        builders.append(mw._jit_walk_sm100_module)
    parallel_compile(builders)


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    tiles, gamma, batch_sizes = CASES[request.param]
    w1, w2 = _synthetic_weights(_vocab_for(tiles))
    walker = mw.MarkovWalker(
        w1, w2, gamma=gamma, max_bs=mw.MAX_WALK_BS, device=torch.device(DEV), seed=1234
    )
    assert walker.weights.tiles == tiles
    expected_mask = (
        mw._wgmma_stream_mask(tiles, res=mw.MMA_SYNC_RES, ring=mw.MMA_SYNC_RING)
        if walker._use_mma_sync
        else (0x4A96 if tiles == 18 else 0x1BCB78F6)
    )
    assert walker.weights.stream_mask == expected_mask
    walker.warmup()
    yield walker, Reference(w1, w2), w1, w2, batch_sizes
    del walker
    torch.cuda.empty_cache()


def test_greedy_matches_int8_replay(case):
    """Greedy tokens equal an exact replay of the kernel's int8 arithmetic and an
    all-greedy round leaves corrected_out untouched: a wrong tile / W1 byte order,
    fp32 op order or tie-break moves tokens. The anchor is a strided
    column view, as the DSpark draft hands it over."""
    walker, ref, _, _, batch_sizes = case
    for bs in batch_sizes:
        base, anchor = _batch(walker, bs, seed=bs)
        ids = torch.zeros(bs, walker.gamma + 1, dtype=torch.int64, device=DEV)
        ids[:, 0] = anchor
        tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
        corrected = torch.full(
            (bs * walker.gamma, walker.vocab),
            SENTINEL,
            dtype=torch.bfloat16,
            device=DEV,
        )
        out = walker.walk(base, ids[:, 0], None, tokens, corrected)
        assert torch.equal(out, ref.greedy(base, anchor)), bs
        assert bool((corrected == SENTINEL).all()), bs


def test_walk_beyond_16_steps():
    """The exchange state is sized by gamma, not by a fixed step count: at
    gamma = 40, three consecutive rounds (both round-parity sets) with one and two
    request blocks replay the int8 arithmetic exactly."""
    w1, w2 = _synthetic_weights(_vocab_for(18))
    walker = mw.MarkovWalker(w1, w2, gamma=40, device=torch.device(DEV), seed=1234)
    walker.warmup()
    ref = Reference(w1, w2)
    for bs in (1, 64):
        for rnd in range(3):
            base, anchor = _batch(walker, bs, seed=1000 * bs + rnd)
            tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
            out = walker.walk(base, anchor, None, tokens)
            assert torch.equal(out, ref.greedy(base, anchor)), (bs, rnd)
    del walker
    torch.cuda.empty_cache()


def test_greedy_near_fp64_dequant_reference(case):
    """On the kernel's own path, a greedy token may differ from the fp64 argmax of
    base + W2 W1[prev] on the dequantized weights only at a near-tie (bf16 rounding
    of the logits); a layout or stride bug shows as gaps of whole logits. The
    dequantized weights stay within 2 % of the bf16 originals."""
    walker, ref, w1, w2, batch_sizes = case
    w2_deq = (ref.qw2_t.double() * ref.row_scale[None]).t()
    w1_deq = (
        ref.s_hi[:, None] * ref.q_hi.double() + ref.s_lo[:, None] * ref.q_lo.double()
    )
    for w, w_deq in ((w1, w1_deq), (w2, w2_deq)):
        assert float((w_deq - w.double()).norm() / w.double().norm()) < 0.02
    max_gap, n_diff = 0.0, 0
    for bs in (batch_sizes[0], batch_sizes[1], batch_sizes[-1]):
        base, anchor = _batch(walker, bs, seed=7 + bs)
        tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
        out = walker.walk(base, anchor, None, tokens)
        prev = anchor
        for k in range(walker.gamma):
            lg = base[:, k].double() + w1_deq[prev] @ w2_deq.t()
            best = lg.argmax(-1)
            gap = lg.gather(1, best[:, None]) - lg.gather(1, out[:, k : k + 1])
            n_diff += int((best != out[:, k]).sum())
            max_gap = max(max_gap, float(gap.max()))
            prev = out[:, k]
    assert max_gap < 0.25, (n_diff, max_gap)


def test_sampling_writes_exact_corrected_logits(case):
    """In a mixed batch, T > 0 requests' corrected_out rows are bit-equal to the
    bf16 logits along the kernel's own path (the verifier rebuilds q from them);
    T <= 0 / NaN requests walk greedily and leave their rows untouched (stale rows
    reach the mixed-batch verifier's softmax). +inf, 1e30 and a denormal clamp."""
    walker, ref, _, _, batch_sizes = case
    temps_cycle = [1.0, 0.0, 0.6, float("nan"), float("inf"), -1.0, 1e30, 1e-40]
    for bs in batch_sizes[:3]:
        base, anchor = _batch(walker, bs, seed=100 + bs)
        sel = [temps_cycle[(i + bs) % len(temps_cycle)] for i in range(bs)]
        temps = torch.tensor(sel, dtype=torch.float32, device=DEV)
        tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
        corrected = torch.full(
            (bs * walker.gamma, walker.vocab),
            SENTINEL,
            dtype=torch.bfloat16,
            device=DEV,
        )
        out = walker.walk(base, anchor, temps, tokens, corrected)
        cv = corrected.view(bs, walker.gamma, walker.vocab)
        assert bool(((out >= 0) & (out < walker.vocab)).all())
        for i, t in enumerate(sel):
            if t > 0:
                expect = ref.path_logits(
                    base[i : i + 1], anchor[i : i + 1], out[i : i + 1]
                )
                assert torch.equal(
                    cv[i : i + 1].view(torch.int16), expect.view(torch.int16)
                ), (bs, t)
            else:
                assert torch.equal(
                    out[i : i + 1], ref.greedy(base[i : i + 1], anchor[i : i + 1])
                ), t
                assert bool((cv[i] == SENTINEL).all()), (bs, t)


def _chi2_pvalue(samples: torch.Tensor, prob: torch.Tensor) -> float:
    """Pearson chi-square p-value of samples against prob: head tokens with an
    expected count >= 20 one category each (<= 64), the tail in <= 16 bins."""
    from scipy.stats import chi2

    n = samples.numel()
    order = prob.argsort(descending=True)
    ps = prob[order]
    head = int(min(64, int((ps * n >= 20).sum())))
    tail_mass = float(ps[head:].sum())
    n_tail = max(1, min(16, int(tail_mass * n / 20)))
    cat = torch.empty(prob.numel(), dtype=torch.int64, device=prob.device)
    cat[order[:head]] = torch.arange(head, device=prob.device)
    before = torch.cumsum(ps[head:], 0) - ps[head:]
    cat[order[head:]] = head + (
        before / max(tail_mass, 1e-300) * n_tail
    ).floor().long().clamp(0, n_tail - 1)
    expected = (
        torch.zeros(head + n_tail, dtype=torch.float64, device=prob.device).index_add_(
            0, cat, prob
        )
        * n
    )
    counts = torch.bincount(cat[samples], minlength=head + n_tail).double()
    keep = expected >= 5
    stat = float(((counts[keep] - expected[keep]) ** 2 / expected[keep]).sum())
    return float(chi2.sf(stat, int(keep.sum()) - 1))


def _launch_one_step(walker, base, anchor, temps, tokens):
    mw.markov_walk(
        weights=walker.weights,
        state=walker.state,
        base_logits=base,
        anchor=anchor,
        temps=temps,
        tokens_out=tokens,
        corrected_out=None,
        seed=walker.seed,
    )


def test_sampling_distribution(case):
    """Single-step samples follow softmax(bf16 logits / T) (chi-square p > 1e-4)
    for a flat and a peaked row at T in {0.6, 1, 2}: guards the Gumbel and
    inverse-CDF transforms and the per-request, per-launch noise counters."""
    walker, ref, _, _, _ = case
    n_samples = 8000
    cand_base, cand_anchor = _batch(walker, 16, seed=211)
    top1 = torch.softmax(
        ref.logits(cand_base[:, 0], cand_anchor).bfloat16().float(), -1
    ).amax(-1)
    flat, peaked = int(top1.argmin()), int((top1 - 0.6).abs().argmin())
    cases = [(row, t) for row in (flat, peaked) for t in (0.6, 1.0, 2.0)]
    rows = torch.tensor([c[0] for c in cases], device=DEV)
    base6 = cand_base[rows, :1].contiguous()
    anchor6 = cand_anchor[rows].contiguous()
    temps6 = torch.tensor([c[1] for c in cases], dtype=torch.float32, device=DEV)
    # per launch: the 6 cases x 8 (two 32-request blocks)
    grp = list(range(6)) * 8
    idx = torch.tensor(grp, device=DEV)
    n_launch = -(-n_samples // 8)
    out = torch.empty(n_launch, len(grp), dtype=torch.int64, device=DEV)
    base, anchor, temps = (
        base6[idx].contiguous(),
        anchor6[idx].contiguous(),
        temps6[idx].contiguous(),
    )
    for i in range(n_launch):
        _launch_one_step(walker, base, anchor, temps, out[i])
    samples = [[] for _ in cases]
    for j, c in enumerate(grp):
        samples[c].append(out[:, j])
    for c, (row, t) in enumerate(cases):
        lg = ref.logits(base6[c : c + 1, 0], anchor6[c : c + 1]).bfloat16().double()[0]
        p_value = _chi2_pvalue(torch.cat(samples[c]), torch.softmax(lg / t, 0))
        assert p_value > 1e-4, ("flat" if row == flat else "peaked", t, p_value)


def test_nan_and_inf_rows_stay_in_range(case):
    """A padded graph row of all NaN / -inf (or half NaN) logits still yields
    tokens in [0, V) on every step, greedy and sampled: the next step gathers
    W1[token], and an out-of-range token is an illegal address. The kernel answers
    0, as torch.argmax would; the finite rows are unaffected."""
    walker, ref, _, _, _ = case
    for bs in (1, 2, 5, 33):
        base, anchor = _batch(walker, bs, seed=31 + bs)
        base[0] = float("nan")
        if bs > 1:
            base[1] = float("-inf")
        if bs > 2:
            base[2, :, ::2] = float("nan")
        tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
        corrected = torch.zeros(
            bs * walker.gamma, walker.vocab, dtype=torch.bfloat16, device=DEV
        )
        for temps in (None, torch.ones(bs, dtype=torch.float32, device=DEV)):
            out = walker.walk(base, anchor, temps, tokens, corrected)
            assert bool(((out >= 0) & (out < walker.vocab)).all()), bs
            assert bool((out[: min(bs, 2)] == 0).all()), bs
            if temps is None and bs > 3:
                assert torch.equal(out[3:], ref.greedy(base[3:], anchor[3:])), bs


@pytest.mark.parametrize("bs", [1, 5, 33])
def test_graph_replay_draws_fresh_noise(case, bs):
    """Each replay of one captured graph advances the in-kernel round counter, so
    sampled proposals change every round while greedy replays stay exact; temps
    are staged in-graph from (greedy_mask, temperatures), as the draft does."""
    walker, ref, _, _, _ = case
    base, anchor = _batch(walker, bs, seed=5)
    greedy_mask = torch.zeros(bs, dtype=torch.bool, device=DEV)
    if bs == 33:
        greedy_mask[::7] = True
    temperatures = torch.full((bs,), 2.0, dtype=torch.float32, device=DEV)
    zero = torch.zeros((), dtype=torch.float32, device=DEV)
    temps = torch.empty(bs, dtype=torch.float32, device=DEV)
    tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
    corrected = torch.zeros(
        bs * walker.gamma, walker.vocab, dtype=torch.bfloat16, device=DEV
    )

    def body():
        torch.where(greedy_mask, zero, temperatures, out=temps)
        walker.walk(base, anchor, temps, tokens, corrected)

    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    state = walker.state.buffer
    seen = []
    for _ in range(3):
        round_before = int(state[0])
        graph.replay()
        torch.cuda.synchronize()
        assert int(state[0]) == round_before + 1
        seen.append(tokens.clone())
    assert not torch.equal(seen[0], seen[1]) and not torch.equal(seen[1], seen[2])
    greedy_mask.fill_(True)
    graph.replay()
    assert torch.equal(tokens.view(bs, -1), ref.greedy(base, anchor))


def test_host_rejects_bad_arguments(case):
    """Bad shapes, dtypes, strides, step counts and batch sizes fail on the host
    with an exception, never as a device fault that poisons the CUDA context (a
    valid walk after them still matches the exact replay)."""
    walker, ref, _, _, _ = case
    w = walker.weights
    bs = 5
    base, anchor = _batch(walker, bs, seed=9)
    temps = torch.zeros(bs, dtype=torch.float32, device=DEV)
    tokens = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)

    def launch(**over):
        args = dict(
            w2_res=w.w2_res,
            w2_str=w.w2_str,
            row_scale=w.row_scale,
            w1f=w.w1f,
            base_logits=base,
            anchor=anchor,
            tokens_out=tokens,
            corrected_out=None,
            corrected_slots=None,
            q_stats=None,
            q_part=None,
            state=walker.state.buffer,
            temps=temps,
            num_steps=walker.gamma,
            valid_rows=walker.vocab,
            seed=1,
            corr_step_offset=0,
            state_batch=walker.state.max_bs,
        )
        args.update(over)
        mw._jit_walk_module(
            w.tiles, w.stream_mask, walker._use_mma_sync, w.res, w.ring
        ).walk(*args.values())

    big = torch.zeros(
        mw.MAX_WALK_BS + 1, walker.gamma, walker.vocab, dtype=torch.bfloat16, device=DEV
    )
    bad_calls = [
        dict(num_steps=mw.MAX_STEPS + 1),
        dict(num_steps=walker.gamma + 1),
        dict(valid_rows=walker.vocab + 8),
        dict(
            base_logits=big,
            anchor=torch.zeros(mw.MAX_WALK_BS + 1, dtype=torch.int64, device=DEV),
            temps=torch.ones(mw.MAX_WALK_BS + 1, device=DEV),
            tokens_out=torch.empty(
                (mw.MAX_WALK_BS + 1) * walker.gamma, dtype=torch.int64, device=DEV
            ),
        ),
    ]
    for over in bad_calls:
        with pytest.raises(RuntimeError):
            launch(**over)
    corr_pool = torch.zeros(
        (bs + 2, walker.gamma, walker.vocab), dtype=torch.bfloat16, device=DEV
    )
    for bad_slots in (
        torch.arange(bs, dtype=torch.int32, device=DEV),
        torch.arange(bs + 1, dtype=torch.int64, device=DEV),
    ):
        with pytest.raises(ValueError, match="corrected_slots"):
            walker.walk(
                base, anchor, temps, tokens, corr_pool, corrected_slots=bad_slots
            )
    launch()
    assert torch.equal(tokens.view(bs, -1), ref.greedy(base, anchor))


@pytest.mark.parametrize("force_mma_sync", [False, True])
def test_four_block_sampling_qstats_and_mma_sync(force_mma_sync):
    """bs in (65, 96, 128) exercises 4-block ring consumption, q_stats, and mma.sync."""
    vocab = _vocab_for(18)
    w1, w2 = _synthetic_weights(vocab)
    gamma = 7
    walker = mw.MarkovWalker(
        w1,
        w2,
        gamma=gamma,
        max_bs=128,
        device=torch.device(DEV),
        seed=777,
        shape_derived=True,
        force_mma_sync=force_mma_sync,
    )
    walker.warmup()
    ref = Reference(w1, w2)
    for bs in (65, 96, 128):
        base, anchor = _batch(walker, bs, seed=500 + bs)
        temps = torch.full((bs,), 0.8, dtype=torch.float32, device=DEV)
        temps[::7] = 0.0
        slots = torch.randperm(bs, dtype=torch.int64, device=DEV)
        tokens = torch.empty(bs * gamma, dtype=torch.int64, device=DEV)
        corrected = torch.full(
            (bs, gamma, vocab), SENTINEL, dtype=torch.bfloat16, device=DEV
        )
        q_stats = torch.zeros((bs, gamma, 2), dtype=torch.float32, device=DEV)
        out = walker.walk(
            base,
            anchor,
            temps,
            tokens,
            corrected,
            corrected_slots=slots,
            q_stats_out=q_stats,
        )
        assert bool(((out >= 0) & (out < vocab)).all()), (force_mma_sync, bs)
        for i in (0, 31, 32, 63, 64, bs - 1):
            dst = int(slots[i].item())
            if float(temps[i].item()) > 0.0:
                expect = ref.path_logits(
                    base[i : i + 1], anchor[i : i + 1], out[i : i + 1]
                )[0]
                assert torch.equal(
                    corrected[dst].view(torch.int16), expect.view(torch.int16)
                ), (force_mma_sync, bs, i)
                scaled = expect.float() / float(temps[i].item())
                ref_lse = torch.logsumexp(scaled, dim=-1)
                got_lse = q_stats[dst, :, 0] + torch.log(q_stats[dst, :, 1])
                torch.testing.assert_close(got_lse, ref_lse, atol=2e-2, rtol=1e-3)
            else:
                assert torch.equal(
                    out[i : i + 1], ref.greedy(base[i : i + 1], anchor[i : i + 1])
                ), (force_mma_sync, bs, i)
                assert bool((corrected[dst] == SENTINEL).all())
    del walker
    torch.cuda.empty_cache()


@pytest.mark.parametrize("force_mma_sync", [False, True])
def test_corr_step_offset_writes_tail_and_preserves_root(force_mma_sync):
    """corr_step_offset=1 writes tail steps into slab[:, 1:] leaving slot 0 untouched."""
    vocab = _vocab_for(18)
    w1, w2 = _synthetic_weights(vocab)
    tail_steps = 4
    gamma = tail_steps + 1
    walker = mw.MarkovWalker(
        w1,
        w2,
        gamma=tail_steps,
        max_bs=64,
        device=torch.device(DEV),
        seed=901,
        shape_derived=True,
        force_mma_sync=force_mma_sync,
    )
    walker.warmup()
    ref = Reference(w1, w2)
    bs = 33
    base, anchor = _batch(walker, bs, seed=601)
    temps = torch.full((bs,), 0.8, dtype=torch.float32, device=DEV)
    temps[0] = 0.0
    tokens = torch.empty(bs * tail_steps, dtype=torch.int64, device=DEV)
    corrected = torch.full(
        (bs, gamma, vocab), SENTINEL, dtype=torch.bfloat16, device=DEV
    )
    q_stats = torch.full((bs, gamma, 2), -7.0, dtype=torch.float32, device=DEV)
    out = walker.walk(
        base,
        anchor,
        temps,
        tokens,
        corrected,
        q_stats_out=q_stats,
        corr_step_offset=1,
    )
    assert bool((corrected[:, 0, :] == SENTINEL).all())
    assert bool((q_stats[:, 0, :] == -7.0).all())
    assert bool((corrected[0] == SENTINEL).all())
    for i in (1, 5, bs - 1):
        expect = ref.path_logits(base[i : i + 1], anchor[i : i + 1], out[i : i + 1])[0]
        assert torch.equal(
            corrected[i, 1:].view(torch.int16), expect.view(torch.int16)
        ), (force_mma_sync, i)
        ref_lse = torch.logsumexp(expect.float() / 0.8, dim=-1)
        got_lse = q_stats[i, 1:, 0] + torch.log(q_stats[i, 1:, 1])
        torch.testing.assert_close(got_lse, ref_lse, atol=2e-2, rtol=1e-3)
    del walker
    torch.cuda.empty_cache()


def test_zero_canvas_base_none_matches_zeros(case):
    """Passing base_logits=None matches explicit zero base_logits on greedy walk and step-0 stats."""
    walker, _, _, _, _ = case
    for bs in (4, 33):
        _, anchor = _batch(walker, bs, seed=709 + bs)
        zeros = torch.zeros(
            (bs, walker.gamma, walker.vocab), dtype=torch.bfloat16, device=DEV
        )
        tok_ref = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
        tok_none = torch.empty(bs * walker.gamma, dtype=torch.int64, device=DEV)
        out_ref = walker.walk(zeros, anchor, None, tok_ref, None)
        out_none = walker.walk(
            None, anchor, None, tok_none, None, num_steps=walker.gamma
        )
        assert torch.equal(out_none, out_ref)

        temps = torch.full((bs,), 0.8, dtype=torch.float32, device=DEV)
        corr_ref = torch.empty(
            (bs, walker.gamma, walker.vocab), dtype=torch.bfloat16, device=DEV
        )
        corr_none = torch.empty_like(corr_ref)
        qs_ref = torch.empty((bs, walker.gamma, 2), dtype=torch.float32, device=DEV)
        qs_none = torch.empty_like(qs_ref)
        walker.walk(zeros, anchor, temps, tok_ref, corr_ref, q_stats_out=qs_ref)
        walker.walk(
            None,
            anchor,
            temps,
            tok_none,
            corr_none,
            num_steps=walker.gamma,
            q_stats_out=qs_none,
        )
        assert torch.equal(corr_none[:, 0], corr_ref[:, 0])
        torch.testing.assert_close(qs_none[:, 0], qs_ref[:, 0], atol=1e-4, rtol=1e-4)


def test_memory_bytes_and_lazy_q_stats_storage(monkeypatch):
    """Default walker preserves MAX_BS=64, handles SM100/SM103/SM120 gating, and counts backing storage."""
    assert mw.MAX_BS == 64
    assert mw.MAX_WALK_BS == 128

    def _fake_arch(cap):
        cuda_obj = None if cap is None else type("_Cuda", (), {"capability": cap})()
        return type("_Arch", (), {"cuda": cuda_obj})()

    monkeypatch.setattr(mw, "current_arch", lambda: _fake_arch((12, 0)))
    with pytest.raises(RuntimeError, match="SM120"):
        mw._require_supported_arch()
    monkeypatch.undo()

    w1_s, w2_s = _synthetic_weights(512)
    sm100_jit_calls = []
    monkeypatch.setattr(mw, "_jit_walk_module", lambda *a, **k: None)
    monkeypatch.setattr(mw, "_jit_walk_sm100_module", lambda: sm100_jit_calls.append(1))
    monkeypatch.setattr(mw, "current_arch", lambda: _fake_arch((10, 3)))
    w_103 = mw.MarkovWalker(
        w1_s, w2_s, gamma=4, max_bs=32, device=torch.device(DEV), shape_derived=True
    )
    assert w_103._use_mma_sync and not w_103._use_tcgen05
    assert w_103.weights.w2_sm100 is None
    assert not sm100_jit_calls

    monkeypatch.setattr(mw, "current_arch", lambda: _fake_arch((10, 0)))
    w_small = mw.MarkovWalker(
        w1_s, w2_s, gamma=4, max_bs=15, device=torch.device(DEV), shape_derived=True
    )
    assert not w_small._use_tcgen05
    assert w_small.weights.w2_sm100 is None
    assert not sm100_jit_calls

    w_samp_small = mw.MarkovWalker(
        w1_s,
        w2_s,
        gamma=4,
        max_bs=32,
        device=torch.device(DEV),
        shape_derived=True,
        sampling_only=True,
    )
    assert not w_samp_small._use_tcgen05
    assert w_samp_small.weights.w2_sm100 is None
    assert not sm100_jit_calls

    w_big = mw.MarkovWalker(
        w1_s, w2_s, gamma=4, max_bs=16, device=torch.device(DEV), shape_derived=True
    )
    assert w_big._use_tcgen05
    assert w_big.weights.w2_sm100 is not None
    assert len(sm100_jit_calls) == 1
    del w_103, w_small, w_samp_small, w_big
    monkeypatch.undo()

    monkeypatch.setattr(mw, "current_arch", lambda: _fake_arch((10, 3)))
    with pytest.raises(RuntimeError, match="sm_100"):
        mw._jit_walk_sm100_module.__wrapped__()
    recorded_policies = []
    monkeypatch.setattr(mw, "current_arch", lambda: _fake_arch((10, 0)))
    monkeypatch.setattr(
        mw,
        "load_jit",
        lambda *a, **kw: recorded_policies.append(kw.get("cuda_arch_policy")),
    )
    mw._jit_walk_sm100_module.__wrapped__()
    assert recorded_policies == ["specific"]
    monkeypatch.undo()

    vocab = _vocab_for(18)
    w1, w2 = _synthetic_weights(vocab)
    walker = mw.MarkovWalker(
        w1, w2, gamma=16, max_bs=64, device=torch.device(DEV), seed=17
    )
    assert walker.state.q_part is None
    assert walker.state.max_bs == 64
    assert walker.state.buffer.numel() == mw.MarkovWalkState.words(16, max_bs=64)
    assert walker.anchor_buf.numel() == 64
    assert walker._greedy_temps.numel() == 64

    def _live_bytes(obj) -> int:
        seen: set[int] = set()
        total = 0
        for t in (
            obj.weights.row_scale,
            obj.weights.w2_res,
            obj.weights.w2_str,
            obj.weights.w1f,
            obj.weights.w2_sm100,
            obj.anchor_buf,
            obj._greedy_temps,
            obj.state.buffer,
            obj.state.q_part,
        ):
            if t is None:
                continue
            ptr = t.untyped_storage().data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += t.untyped_storage().nbytes()
        return total

    before = walker.memory_bytes()
    assert before == _live_bytes(walker)

    base, anchor = _batch(walker, 4, seed=41)
    tokens_full = torch.empty(4 * walker.gamma, dtype=torch.int64, device=DEV)
    out_full = walker.walk(base, anchor, None, tokens_full, None)
    tokens_short = torch.empty(4 * 3, dtype=torch.int64, device=DEV)
    out_short = walker.walk(base, anchor, None, tokens_short, None, num_steps=3)
    assert out_short.shape == (4, 3)
    assert torch.equal(out_short, out_full[:, :3])

    walker.reserve_q_stats()
    assert walker.state.q_part is not None
    after = walker.memory_bytes()
    assert after == _live_bytes(walker)
    assert after == before + walker.state.q_part.numel() * 4
    del walker

    # Odd-tile vocab creates a padded SM100 weight view whose backing storage
    # strictly exceeds logical numel * element_size and must be counted uniquely.
    odd_vocab = 64 * 148 + 19
    w1_odd, w2_odd = _synthetic_weights(odd_vocab)
    monkeypatch.setattr(mw, "_jit_walk_module", lambda *a, **k: None)
    monkeypatch.setattr(mw, "_jit_walk_sm100_module", lambda: None)
    monkeypatch.setattr(mw, "current_arch", lambda: _fake_arch((10, 0)))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: type("_Props", (), {"multi_processor_count": 148})(),
    )
    padded = mw.MarkovWalker(
        w1_odd, w2_odd, gamma=1, max_bs=16, device=torch.device(DEV), shape_derived=True
    )
    assert padded.weights.w2_sm100 is not None
    assert padded.memory_bytes() == _live_bytes(padded)
    del padded
    monkeypatch.undo()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
