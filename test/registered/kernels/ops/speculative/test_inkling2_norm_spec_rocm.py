"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the ROCm kernels and dispatch Inkling2 runs on MI35x
register_amd_ci(est_time=75, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def _rel(a, b):
    return (
        (a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)
    ).item()


def _attn_res_reference(sources, addend, queries, normalize):
    values = torch.stack(sources).double()
    if addend is not None:
        values[-1] += addend.double()
    inv = torch.rsqrt(values.square().mean(-1) + 1e-6)
    p = torch.softmax(torch.einsum("ntd,qd,nt->qtn", values, queries.double(), inv), -1)
    if normalize:
        values = values * inv.unsqueeze(-1)
    return torch.einsum("qtn,ntd->qtd", p, values)


@pytest.mark.parametrize("split", [False, 512, 1024])
@pytest.mark.parametrize("tokens", [1, 64, 300])
@pytest.mark.parametrize("n,nq", [(12, 1), (10, 3), (1, 4), (5, 4)])
def test_block_attention_residual(tokens, n, nq, split):
    """One-CTA kernel and the split kernel at both chunk widths, on the calls the
    single-read kernel leaves (10+ sources, or more than 3 queries; 300 rows take the
    one-CTA kernel either way)."""
    from functools import partial

    from sglang.kernels.ops.layernorm import inkling2_norm_hip as norm_hip

    attn_res = partial(norm_hip.attn_res, split=bool(split), split_chunk=split or None)

    torch.manual_seed(n * 7 + nq)
    srcs = [
        torch.randn(tokens, 4608, device="cuda", dtype=torch.bfloat16) * (i + 1)
        for i in range(n)
    ]
    addend = (
        torch.randn(tokens, 4608, device="cuda", dtype=torch.bfloat16)
        if n % 2
        else None
    )
    q = torch.randn(nq, 4608, device="cuda") * 4608**-0.5 * 3
    ref = _attn_res_reference(srcs, addend, q, True)
    first = [y.clone() for y in attn_res(srcs, addend, q, normalize_values=True)]
    for y, r in zip(first, ref):
        assert y.dtype == torch.float32 and _rel(y, r) < 1e-5
    norms = [
        (
            torch.randn(4608, device="cuda", dtype=torch.bfloat16),
            torch.rand(4608, device="cuda", dtype=torch.bfloat16) + 0.5,
            1e-6,
            torch.bfloat16,
        )
        for _ in range(nq)
    ]
    normed = attn_res(srcs, addend, q, normalize_values=True, norms=norms)
    for y, r, (w, pw, eps, _) in zip(normed, ref, norms):
        u = r * pw.double()
        want = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + eps) * w.double()
        assert y.dtype == torch.bfloat16 and _rel(y, want) < 4e-3
    for _ in range(10):
        assert all(
            torch.equal(a, b)
            for a, b in zip(attn_res(srcs, addend, q, normalize_values=True), first)
        )


def test_block_attention_residual_batch_invariant(monkeypatch):
    """Under deterministic inference the kernel and chunk width no longer follow the
    batch size: a row is bitwise the same alone and among 299 others."""
    from sglang.kernels.ops.layernorm import inkling2_norm_hip as norm_hip

    monkeypatch.setattr(norm_hip, "is_batch_invariant_mode_enabled", lambda: True)
    torch.manual_seed(0)
    srcs = [
        torch.randn(300, 4608, device="cuda", dtype=torch.bfloat16) * (i + 1)
        for i in range(5)
    ]
    q = torch.randn(1, 4608, device="cuda") * 4608**-0.5 * 3

    def run(tokens):
        out = norm_hip.attn_res(
            [s[:tokens].contiguous() for s in srcs],
            None,
            q,
            normalize_values=True,
            split=True,
        )
        return [y[:1].clone() for y in out]

    assert all(torch.equal(a, b) for a, b in zip(run(1), run(300)))


def test_split_attention_residual_graph_replay_is_deterministic():
    """The split kernel's row counters persist across launches and graph replays. A
    graph mixing rows, sources, queries, chunk widths and one or two barriers per launch
    (without and with the fused norm) replays bitwise equal to its eager run. Sources
    (10-16) or queries (4) beyond the single-read kernel keep every call on it."""
    from sglang.kernels.ops.layernorm import inkling2_norm_hip as norm_hip

    torch.manual_seed(0)
    calls = []
    for i in range(24):
        tokens, nq = (1, 2, 8, 16, 64)[i % 5], (1, 3, 4)[i % 3]
        n = 2 + i % 4 if nq == 4 else 10 + i % 7
        srcs = [
            torch.randn(tokens, 4608, device="cuda", dtype=torch.bfloat16)
            for _ in range(n)
        ]
        addend = torch.randn(tokens, 4608, device="cuda", dtype=torch.bfloat16)
        q = torch.randn(nq, 4608, device="cuda") * 4608**-0.5
        norms = [
            (
                torch.randn(4608, device="cuda", dtype=torch.bfloat16),
                None,
                1e-6,
                torch.bfloat16,
            )
        ] * nq
        calls.append(
            (srcs, addend, q, norms if i % 2 else None, (512, 1024)[i % 3 == 0])
        )

    def run():
        return [
            torch.stack(
                norm_hip.attn_res(
                    s, a, q, normalize_values=True, norms=nm, split=True, split_chunk=c
                )
            )
            for s, a, q, nm, c in calls
        ]

    eager = [o.clone() for o in run()]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = run()
    for _ in range(20):
        graph.replay()
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip(outs, eager))


@pytest.mark.parametrize("seqs", [1, 32])
@pytest.mark.parametrize("mode", ["decode", "verify"])
@pytest.mark.parametrize("with_partial", [False, True])
def test_conv_epilogue_takes_fp32_expert_sums(seqs, mode, with_partial):
    """ROCm decode and small verify pass the FP32 expert sums to the conv epilogue
    as Hopper does (identity src2dst, top_k 1, rounded to BF16 on load): equal to
    rounding them to BF16 values first and convolving those FP32 rows."""
    from sglang.kernels.ops.mamba.inkling2_sconv import routed_sconv_epilogue

    torch.manual_seed(seqs)
    hidden, width, rows_per_seq = 4608, 4, 1 if mode == "decode" else 8
    slots, tokens = 2 * seqs + 5, seqs * rows_per_seq
    idx = (torch.randperm(slots - 1, device="cuda") + 1)[:seqs]
    meta = {
        "safe_idx": idx,
        "cache_mask": torch.ones(seqs, 1, 1, device="cuda", dtype=torch.bool),
        "cu": torch.arange(0, tokens + 1, rows_per_seq, device="cuda"),
        "si": torch.arange(seqs, device="cuda", dtype=torch.int32).repeat_interleave(
            rows_per_seq
        ),
    }
    sums = torch.randn(tokens, hidden, device="cuda") * 3
    sums[::5] = -0.0
    identity = torch.arange(tokens, device="cuda", dtype=torch.int32)
    weight = torch.randn(hidden, width, device="cuda")
    attention = torch.randn(tokens, hidden, device="cuda").bfloat16()
    partial = torch.randn(tokens, hidden, device="cuda").bfloat16()
    cache = torch.randn(slots, width - 1, hidden, device="cuda").bfloat16()
    window = torch.randn(seqs, 8, width - 1, hidden, device="cuda").bfloat16()
    decode = mode == "decode"

    def run(rows, src2dst, top_k, state):
        return routed_sconv_epilogue(
            rows,
            src2dst,
            top_k,
            weight,
            state[0],
            meta,
            attention,
            partial if with_partial else None,
            window=None if decode else state[1],
            round_bf16=top_k > 0,
        )

    routed, rounded = [cache.clone(), window.clone()], [cache, window]
    actual = run(sums, identity, 1, routed)
    expected = run(sums.bfloat16().float(), None, 0, rounded)
    # Values, not bits: the top-k gather sums from +0, so -0 rows come out +0.
    assert torch.equal(actual, expected)
    for a, b in zip(routed, rounded):
        assert torch.equal(a, b)


def test_rms_norm_and_l2_clip():
    """norm_hip's RMSNorm with a pre-weight and its scaled L2 clip match float64."""
    from sglang.kernels.ops.layernorm import inkling2_norm_hip as norm_hip

    torch.manual_seed(0)
    x = torch.randn(37, 4608, device="cuda", dtype=torch.bfloat16) * 3
    w, pw = (
        torch.randn(4608, device="cuda", dtype=torch.bfloat16),
        torch.rand(4608, device="cuda", dtype=torch.bfloat16) + 0.5,
    )
    u = x.double() * pw.double()
    want = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-6) * w.double()
    assert (
        _rel(
            norm_hip.rms_norm(x, w, 1e-6, pre_weight=pw, output_dtype=torch.float32),
            want,
        )
        < 1e-6
    )
    xs = (torch.randn(37, 3 * 6 * 128, device="cuda", dtype=torch.bfloat16) * 4)[
        :, : 6 * 128
    ].view(37, 6, 128)
    scale = torch.rand(6, 128, device="cuda") + 0.5
    v = xs.double() * scale.double()
    clip = v * (
        22.627 / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-6)
    ).clamp(max=1.0)
    assert _rel(norm_hip.l2_clip(xs, 22.627, 1e-6, scale=scale), clip) < 4e-3


@pytest.mark.parametrize("reqs", [1, 16])
def test_mix_rmsnorm_last_matches_gather_and_copy(reqs):
    """mix_rmsnorm_last equals gathering each request's last committed row,
    mix_rmsnorm and index_copy_ into the f_rnn buffer (Inkling2 MTP's
    store_f_rnn after verify), bitwise."""
    from sglang.kernels.ops.speculative.inkling2_mtp import mix_rmsnorm
    from sglang.kernels.ops.speculative.inkling2_mtp_hip import mix_rmsnorm_last

    torch.manual_seed(reqs)
    width, taps, hidden, slots = 8, 8, 4608, 64
    targets = torch.randn(reqs * width, taps, hidden, device="cuda").bfloat16()
    commit_lens = torch.randint(1, width + 1, (reqs,), device="cuda").int()
    req_slots = torch.randperm(slots, device="cuda")[:reqs]
    alpha = torch.softmax(torch.randn(taps, device="cuda"), 0).bfloat16()
    weight = (torch.rand(hidden, device="cuda") + 0.5).bfloat16()
    buf = torch.randn(slots, hidden, device="cuda").bfloat16()
    expected = buf.clone()
    rows = torch.arange(reqs, device="cuda")
    last = targets.view(reqs, width, taps, hidden)[rows, commit_lens.long() - 1]
    expected.index_copy_(0, req_slots, mix_rmsnorm(last, alpha, weight, 1e-6))
    mix_rmsnorm_last(targets, width, commit_lens, req_slots, alpha, weight, 1e-6, buf)
    assert torch.equal(buf.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows", [1, 4])
def test_rnn_step_matches_gemm_path(rows):
    """rnn_step (Inkling2 MTP's Markov RNN step for a few rows, in two launches) equals
    rnn_inputs, the rnn_proj GEMM and rnn_gates up to one BF16 step where the split-K
    sum rounds differently, and repeats bitwise."""
    import torch.nn.functional as F

    from sglang.kernels.ops.speculative.inkling2_mtp import rnn_gates, rnn_inputs
    from sglang.kernels.ops.speculative.inkling2_mtp_hip import rnn_step, rnn_step_fits

    torch.manual_seed(rows)
    rank, hidden, vocab = 256, 4608, 4096
    embedding = (torch.randn(vocab, rank, device="cuda") * 0.05).bfloat16()
    weight = (
        torch.randn(3 * rank, 2 * rank + 2 * hidden, device="cuda") * 0.01
    ).bfloat16()
    bias = (torch.randn(3 * rank, device="cuda") * 0.1).bfloat16()
    state = (torch.randn(rows, rank, device="cuda") * 0.5).bfloat16()
    tokens = torch.randint(0, vocab, (rows,), device="cuda")
    hidden_states = torch.randn(rows, 2 * hidden, device="cuda").bfloat16()[:, :hidden]
    f_rnn = torch.randn(rows, hidden, device="cuda").bfloat16()
    assert rnn_step_fits(state, hidden_states, weight, bias)
    inputs = rnn_inputs(state, tokens, embedding, hidden_states, f_rnn)
    ref_state, ref_latent = rnn_gates(F.linear(inputs, weight, bias), state)
    new_state, latent = rnn_step(
        state, tokens, embedding, hidden_states, f_rnn, weight, bias
    )
    for out, ref in ((new_state, ref_state), (latent, ref_latent)):
        assert out.dtype == ref.dtype and out.shape == ref.shape
        # A projection one BF16 step off moves the gates by a few BF16 steps.
        assert (out.float() - ref.float()).abs().max() <= 0.02
        assert (out != ref).float().mean() < 0.01
    again = rnn_step(state, tokens, embedding, hidden_states, f_rnn, weight, bias)
    assert torch.equal(again[0], new_state) and torch.equal(again[1], latent)


@pytest.mark.parametrize("rows", [1, 4])
def test_markov_step_fold_matches_addmm_bias(rows):
    """A sharded DSpark Markov step with the folded bias computed in its sampling kernel
    (fold) picks the tokens of the step given torch.addmm's bias, and keeps the same
    step logits up to rare one-step BF16 roundings of the bias; it repeats bitwise."""
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep

    torch.manual_seed(rows)
    padded, rank = 25128, 256
    base = torch.randn(rows, padded, device="cuda").bfloat16() * 4
    latents = torch.tanh(torch.randn(rows, rank, device="cuda")).bfloat16()
    weight = (torch.randn(padded, rank, device="cuda") * 0.1).bfloat16()
    fold_bias = torch.randn(padded, device="cuda").bfloat16()
    temperatures = torch.tensor([0.0, 0.7, 1.3, 0.0][:rows], device="cuda")
    common = dict(
        base_logits=base, temperatures=temperatures, key=99,
        offset=torch.tensor([3], device="cuda", dtype=torch.int64), step=1,
        step_dtype=torch.bfloat16, vocab_start=2 * padded, gather=lambda p: p,
        softcap=30.0, vocab_limit=3 * padded - 7,
    )  # fmt: skip
    expected_logits = torch.empty_like(base)
    expected = MarkovSampleStep.triton(
        bias=torch.addmm(fold_bias, latents, weight.T), logits_out=expected_logits,
        **common,
    )  # fmt: skip
    outs = []
    for _ in range(2):
        logits = torch.empty_like(base)
        tokens = MarkovSampleStep.triton(
            bias=latents, fold=(weight, fold_bias), logits_out=logits, **common
        )
        outs.append((tokens, logits))
    tokens, logits = outs[0]
    assert torch.equal(tokens, expected)
    assert torch.equal(outs[1][0], tokens) and torch.equal(outs[1][1], logits)
    finite = expected_logits.isfinite()
    assert torch.equal(finite, logits.isfinite())
    assert (logits != expected_logits).float().mean() < 0.01
    diff = (logits.float() - expected_logits.float())[finite].abs().max()
    assert diff <= 0.25  # one BF16 step at |logit| < 30


def _normed_reference(ref, norms):
    """RMS-normalize the float64 attention residual per query as inkling2_norm_hip's
    norm epilogue does: (x * pre_weight) * rsqrt(mean(.^2) + eps) * weight."""
    out = []
    for q, (w, pw, eps, _) in enumerate(norms):
        u = ref[q] * (pw.double() if pw is not None else 1)
        y = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + eps)
        out.append(y * (w.double() if w is not None else 1))
    return out


def _attn_res_problem(tokens, n, n_queries, addend, norm, seed):
    torch.manual_seed(seed)
    hidden = 4608
    sources = [
        torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * (1 + i)
        for i in range(n)
    ]
    add = (
        torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        if addend
        else None
    )
    queries = torch.randn(n_queries, hidden, device="cuda") * 4 * hidden**-0.5
    norms = None
    if norm != "none":
        norms = [
            (
                torch.rand(hidden, device="cuda", dtype=torch.bfloat16) + 0.5,
                torch.rand(hidden, device="cuda", dtype=torch.bfloat16) + 0.5
                if norm == "w_pw"
                else None,
                1e-6,
                torch.bfloat16,
            )
            for _ in range(n_queries)
        ]
    return sources, add, queries, norms


@pytest.mark.parametrize("tokens", [1, 64, 203])
@pytest.mark.parametrize(
    "n, n_queries", [(1, 1), (2, 1), (5, 1), (9, 1), (2, 3), (5, 3), (9, 3)]
)
@pytest.mark.parametrize("addend", [False, True])
@pytest.mark.parametrize("norm", ["w", "w_pw"])
def test_attn_res_normed_matches_reference(tokens, n, n_queries, addend, norm):
    """The normalized outputs (the single-read kernel on both grid layouts: one
    program per row, or per query and row) match float64 to one BF16 rounding."""
    from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res

    sources, add, queries, norms = _attn_res_problem(
        tokens, n, n_queries, addend, norm, seed=tokens + n * 10 + n_queries
    )
    got = attn_res(sources, add, queries, normalize_values=True, norms=norms)
    ref = _normed_reference(_attn_res_reference(sources, add, queries, True), norms)
    for a, b in zip(got, ref):
        assert a.dtype == torch.bfloat16 and not a.isnan().any()
        assert _rel(a, b) < 4e-3, _rel(a, b)


def test_attn_res_beyond_three_queries():
    """More queries than the single-read kernel holds (3) take the chunked kernel;
    every query's output is computed."""
    from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res

    sources, add, queries, _ = _attn_res_problem(64, 5, 4, True, "none", seed=4)
    got = attn_res(sources, add, queries, normalize_values=True)
    ref = _attn_res_reference(sources, add, queries, True)
    assert len(got) == 4
    for q in range(4):
        assert _rel(got[q], ref[q]) < 1e-5, (q, _rel(got[q], ref[q]))


def test_stacked_norms_view_follows_reloads():
    """Norm weights that are rows of one tensor (as Inkling2 stacks its q / k / v norms)
    are read through a view: a reload into the rows (param.data.copy_) reaches the
    3-query kernel. Separate weights are stacked per call."""
    from sglang.kernels.ops.layernorm.inkling2_attn_res_1pass_hip import _stacked_norms
    from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res

    hidden = 4608
    stacked = torch.rand(3, hidden, device="cuda", dtype=torch.bfloat16) + 0.5
    rows = tuple(stacked)
    view = _stacked_norms(rows)
    assert view.data_ptr() == stacked.data_ptr() and torch.equal(view, stacked)
    separate = tuple(r.clone() for r in rows)
    assert torch.equal(_stacked_norms(separate), stacked)

    sources, add, queries, _ = _attn_res_problem(64, 8, 3, True, "none", seed=11)

    def normed():
        norms = [(w, None, 1e-6, torch.bfloat16) for w in rows]
        return attn_res(sources, add, queries, normalize_values=True, norms=norms)

    before = [x.clone() for x in normed()]
    rows[1].data.copy_(torch.full_like(rows[1], 5.0))
    after = normed()
    want = _normed_reference(
        _attn_res_reference(sources, add, queries, True),
        [(w, None, 1e-6, torch.bfloat16) for w in rows],
    )
    assert torch.equal(after[0], before[0]) and not torch.equal(after[1], before[1])
    assert _rel(after[1], want[1]) < 4e-3


@pytest.mark.parametrize(
    "n, n_queries, invariant, single_read",
    [
        (9, 3, False, True),
        (10, 3, False, False),
        (5, 4, False, False),
        (5, 3, True, False),
    ],
)
def test_attn_res_single_read_dispatch(
    n, n_queries, invariant, single_read, monkeypatch
):
    """The single-read kernel serves up to 3 queries and 9 sources outside batch-
    invariant mode; the chunked / split kernels serve the rest, matching float64."""
    from sglang.kernels.ops.layernorm import inkling2_attn_res_1pass_hip as one_pass
    from sglang.kernels.ops.layernorm import inkling2_norm_hip as norm_hip

    calls = []
    real = one_pass.attn_res_1pass
    monkeypatch.setattr(
        one_pass, "attn_res_1pass", lambda **kw: calls.append(1) or real(**kw)
    )
    monkeypatch.setattr(norm_hip, "is_batch_invariant_mode_enabled", lambda: invariant)
    sources, add, queries, _ = _attn_res_problem(16, n, n_queries, True, "none", seed=n)
    got = norm_hip.attn_res(sources, add, queries, normalize_values=True)
    ref = _attn_res_reference(sources, add, queries, True)
    assert bool(calls) is single_read
    for q in range(n_queries):
        assert _rel(got[q], ref[q]) < 1e-5


@pytest.mark.parametrize(
    "n, tokens, addend, norm",
    [(3, 1, False, "w"), (9, 64, True, "w_pw"), (5, 64, True, "none")],
)
def test_attn_res_one_query_decode_dispatch(n, tokens, addend, norm, monkeypatch):
    """A one-query call of up to 64 rows at hidden 4608 runs the HIP kernel on gfx950,
    not the Triton row kernel (which serves other arches); the output matches float64
    and repeats bitwise. Rows: 3 sources, 9 sources with the addend and both norm
    weights, and the FP32 output."""
    from sglang.kernels.arch import current_arch
    from sglang.kernels.ops.layernorm import inkling2_attn_res_1pass_hip as one_pass
    from sglang.kernels.ops.layernorm import inkling2_norm_hip as norm_hip

    launches = []
    real = one_pass._row_kernel
    monkeypatch.setattr(
        one_pass, "_row_kernel", lambda count: launches.append(count) or real(count)
    )
    sources, add, queries, norms = _attn_res_problem(
        tokens, n, 1, addend, norm, seed=n + tokens
    )
    ref = _attn_res_reference(sources, add, queries, True)
    want = ref[0] if norms is None else _normed_reference(ref, norms)[0]

    def run():
        out = None
        if norms is not None:
            # NaN, so that a kernel that writes nothing fails
            out = torch.full(
                (1, tokens, 4608), float("nan"), device="cuda", dtype=torch.bfloat16
            )
        return norm_hip.attn_res(
            sources, add, queries, normalize_values=True, norms=norms, out=out
        )[0]

    first = run()
    on_gfx950 = current_arch().hip.gcn_arch == "gfx950"
    assert bool(launches) is not on_gfx950
    dtype, bound = (torch.float32, 1e-5) if norms is None else (torch.bfloat16, 4e-3)
    assert first.dtype == dtype and not first.isnan().any()
    assert _rel(first, want) < bound, _rel(first, want)
    assert torch.equal(run(), first)


@pytest.mark.parametrize(
    "tokens, n, n_queries", [(1, 8, 3), (64, 8, 3), (128, 3, 3), (64, 8, 1)]
)
def test_attn_res_normed_graph_replay_follows_row_norms(tokens, n, n_queries):
    """The normalized 3-query path, on both layouts (one program per query and row at
    8 sources, per row at 3), and the one-query path (the HIP kernel on gfx950), with
    the norm weights as rows of one tensor (as Inkling2 stacks them): a captured graph
    replays bit for bit, and after a reload into a row (.data.copy_) it replays the new
    weights, like an eager run."""
    from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res

    sources, add, queries, _ = _attn_res_problem(
        tokens, n, n_queries, True, "none", seed=5
    )
    stacked = torch.rand(n_queries, 4608, device="cuda", dtype=torch.bfloat16) + 0.5
    norms = [(w, None, 1e-6, torch.bfloat16) for w in stacked]
    out = torch.empty(n_queries, tokens, 4608, device="cuda", dtype=torch.bfloat16)

    def run(o):
        return attn_res(
            sources, add, queries, normalize_values=True, norms=norms, out=o
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    row = n_queries // 2
    for reload in (False, True):
        if reload:
            norms[row][0].data.copy_(torch.full((4608,), 3.0, device="cuda"))
        eager = torch.stack(run(torch.empty_like(out)))
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager)
    want = _normed_reference(_attn_res_reference(sources, add, queries, True), norms)
    assert _rel(out[row], want[row]) < 4e-3


@pytest.mark.parametrize("hidden", [2048, 4608])
@pytest.mark.parametrize("n, n_queries, tokens", [(5, 1, 64), (8, 3, 64), (3, 3, 128)])
def test_attn_res_raw_values_and_widths(hidden, n, n_queries, tokens):
    """normalize_values=False (the sources weighted as they are), and another hidden
    width, on the single-read layouts against float64."""
    from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res

    torch.manual_seed(hidden + n)
    sources = [
        torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * (1 + i)
        for i in range(n)
    ]
    add = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    queries = torch.randn(n_queries, hidden, device="cuda") * 4 * hidden**-0.5
    norms = [
        (
            torch.rand(hidden, device="cuda", dtype=torch.bfloat16) + 0.5,
            None,
            1e-6,
            torch.bfloat16,
        )
        for _ in range(n_queries)
    ]
    for normalize in (False, True):
        ref = _attn_res_reference(sources, add, queries, normalize)
        got = attn_res(sources, add, queries, normalize_values=normalize)
        for q in range(n_queries):
            assert _rel(got[q], ref[q]) < 1e-5
        normed = attn_res(
            sources, add, queries, normalize_values=normalize, norms=norms
        )
        for a, b in zip(normed, _normed_reference(ref, norms)):
            assert _rel(a, b) < 4e-3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
