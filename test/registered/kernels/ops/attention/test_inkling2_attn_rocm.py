"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the ROCm kernels and dispatch Inkling2 runs on MI35x
register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)

H, HKV, D, EXT = 6, 1, 128, 1024


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


def _rel(a, b):
    return (
        (a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)
    ).item()


def _attention_reference(q, k, v, bias, q_pos, window=None, causal=True):
    """q (Lq, H, D) at positions q_pos over keys 0..len(k)-1; bias (Lq, H, EXT) by
    query-key distance, added for distances 0..EXT-1."""
    kk = k.double().repeat_interleave(H // HKV, 1)
    vv = v.double().repeat_interleave(H // HKV, 1)
    s = torch.einsum("qhd,khd->hqk", q.double(), kk) * D**-0.5
    dist = q_pos[:, None] - torch.arange(k.shape[0], device=q.device)[None, :]
    rel = torch.where(
        (dist >= 0) & (dist < EXT),
        bias.double()
        .permute(1, 0, 2)
        .gather(2, dist.clamp(0, EXT - 1)[None].expand(H, -1, -1)),
        0.0,
    )
    keep = dist >= 0 if causal else torch.ones_like(dist, dtype=torch.bool)
    if window is not None:
        keep &= dist <= window
    s = torch.where(keep[None], s + rel, float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vv), torch.logsumexp(
        s, -1
    ).T


def _paged_problem(prefix, ext, window, page=128, seed=0):
    torch.manual_seed(seed)
    seq = [p + e for p, e in zip(prefix, ext)]
    pages = [-(-s // page) for s in seq]
    perm = torch.randperm(sum(pages), device="cuda")
    k_cache = torch.randn(
        sum(pages) * page, HKV, D, device="cuda", dtype=torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    slots, base = [], 0
    for b, n in enumerate(pages):
        pg = perm[base : base + n]
        base += n
        slots.append(
            (pg[:, None] * page + torch.arange(page, device="cuda")).flatten()[: seq[b]]
        )
    q = torch.randn(sum(ext), H, D, device="cuda", dtype=torch.bfloat16) * 2
    bias = torch.randn(sum(ext), H, EXT, device="cuda", dtype=torch.bfloat16)
    qo_indptr = torch.tensor(
        [0, *torch.tensor(ext).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    k_ext = torch.cat([k_cache[slots[b][p:]] for b, p in enumerate(prefix)])
    v_ext = torch.cat([v_cache[slots[b][p:]] for b, p in enumerate(prefix)])
    kv_lens = [p if window is None else min(p, window) for p in prefix]
    kv_indptr = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    kv_indices = torch.cat(
        [slots[b][p - n : p] for b, (p, n) in enumerate(zip(prefix, kv_lens))]
    ).long()
    return (
        q,
        k_ext,
        v_ext,
        k_cache,
        v_cache,
        bias,
        qo_indptr,
        kv_indptr,
        kv_indices,
        slots,
        seq,
    )


@pytest.mark.parametrize("window", [None, 1023])
@pytest.mark.parametrize("kernel", ["rel_extend", "rel_verify", "rel_verify_int64"])
def test_relative_bias_attention(kernel, window):
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    if kernel == "rel_extend":
        prefix, ext, fn = (
            (0, 300, 2000, 5000),
            (7, 129, 600, 1100),
            attention_hip.rel_extend_attention,
        )
    else:
        prefix, ext, fn = (
            (0, 37, 300, 1100, 70000),
            (1, 5, 8, 8, 2),
            attention_hip.rel_verify_attention,
        )
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    if kernel == "rel_verify_int64":
        qo, kvp = qo.long(), kvp.long()
    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    args = (q, k_ext, v_ext, kc, vc, bias, o, lse, qo, kvp, kvi, max(ext), D**-0.5)
    fn(*args, window=-1 if window is None else window, page_size=128)
    first = o.clone()
    for b in range(len(prefix)):
        rows = slice(qo[b].item(), qo[b + 1].item())
        q_pos = torch.arange(prefix[b], seq[b], device="cuda")
        ro, rl = _attention_reference(
            q[rows], kc[slots[b]], vc[slots[b]], bias[rows], q_pos, window
        )
        assert _rel(o[rows], ro) < 2e-3
        assert (lse[rows].double() - rl).abs().max().item() < 1e-4
    for _ in range(10):
        o.fill_(1e3)
        fn(*args, window=-1 if window is None else window, page_size=128)
        assert torch.equal(o, first)


@pytest.mark.parametrize("window", [None, 1023])
@pytest.mark.parametrize(
    "prefix, ext, pad", [((0, 300, 2000), (7, 129, 600), 37), ((300,), (100,), 12)]
)
def test_rel_extend_padded_request_slots(prefix, ext, pad, window):
    """Full-graph prefill replays rel_extend_attention on a bucket: padded token rows,
    empty request slots and the bucket's token count as max_extend_len leave the real
    rows bitwise unchanged while the block height stays (a single request and its
    bucket never straddle the 128-token switch)."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    slots = 16
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, _, _ = _paged_problem(
        prefix, ext, window
    )
    w = -1 if window is None else window
    rows = q.shape[0]
    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    attention_hip.rel_extend_attention(
        q, k_ext, v_ext, kc, vc, bias, o, lse, qo, kvp, kvi, max(ext), D**-0.5,
        window=w, page_size=128,
    )  # fmt: skip
    padded = lambda t: torch.cat([t, torch.randn_like(t[:pad])])  # noqa: E731
    empty = lambda t: torch.cat([t, t[-1:].expand(slots - len(ext))])  # noqa: E731
    qp, kp, vp, bp = padded(q), padded(k_ext), padded(v_ext), padded(bias)
    op = torch.full(qp.shape, 1e3, device="cuda", dtype=torch.float32)
    lsep = torch.full(qp.shape[:2], 1e3, device="cuda", dtype=torch.float32)
    attention_hip.rel_extend_attention(
        qp, kp, vp, kc, vc, bp, op, lsep, empty(qo), empty(kvp), kvi, qp.shape[0],
        D**-0.5, window=w, page_size=128,
    )  # fmt: skip
    assert torch.equal(op[:rows], o)
    assert torch.equal(lsep[:rows], lse)


def test_decode_gate_sink_epilogue():
    """Decode with gate_sink applies the gate and sink in its reduction bitwise as
    gate_sink() does after the LSE-returning launch."""
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    torch.manual_seed(3)
    seq_lens, splits = (5, 700, 3000), 8
    batch, total = len(seq_lens), sum(seq_lens)
    k_buf = torch.randn(total, HKV, D, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn_like(k_buf)
    kvp = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    kvi = torch.randperm(total, device="cuda").long()
    q = torch.randn(batch, H, D, device="cuda", dtype=torch.bfloat16) * 2
    bias = torch.randn(batch, H, EXT, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(batch, 3 * H * D, device="cuda", dtype=torch.bfloat16)[
        :, H * D : 2 * H * D
    ]
    sinks = torch.randn(batch, 2 * H, device="cuda", dtype=torch.bfloat16)[:, :H]
    nsplit = torch.tensor([1, 4, splits], device="cuda", dtype=torch.int32)
    logits, lse_buf = (
        torch.empty(batch, H, splits, D, device="cuda"),
        torch.empty(batch, H, splits, device="cuda"),
    )
    o32, lse = (
        torch.empty(batch, H, D, device="cuda"),
        torch.empty(batch, H, device="cuda"),
    )
    common = dict(score_mod=relative_bias_score_mod, aux_tensors=[bias])
    decode_attention_fwd(
        q,
        k_buf,
        v_buf,
        o32,
        kvp,
        kvi,
        logits,
        lse_buf,
        nsplit,
        splits,
        D**-0.5,
        1.0,
        1.0,
        lse_out=lse,
        **common,
    )
    ref = gate_sink(o32.view(batch, -1), gate, lse, sinks, output_dtype=torch.bfloat16)
    o16 = torch.empty(batch, H, D, device="cuda", dtype=torch.bfloat16)
    decode_attention_fwd(
        q,
        k_buf,
        v_buf,
        o16,
        kvp,
        kvi,
        logits,
        lse_buf,
        nsplit,
        splits,
        D**-0.5,
        1.0,
        1.0,
        gate_sink=(gate, sinks),
        **common,
    )
    assert torch.equal(o16.view(batch, -1), ref)


@pytest.mark.parametrize("bound,min_tokens", [(4, 64), (128, 32)])
def test_length_based_decode_splits_through_buffer_views(bound, min_tokens):
    """Check the ROCm backend's per-request KV splits on slices of a 128-split buffer.

    The output must match contiguous buffers bitwise and the float64 attention
    reference to BF16 accuracy.
    """
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.kernels.ops.attention.metadata_hip import (
        get_num_kv_splits_by_length_triton,
    )

    torch.manual_seed(bound)
    seq_lens = (1, 63, 64, 65, 700, 3000, 9000)
    batch, total = len(seq_lens), sum(seq_lens)
    k_buf = torch.randn(total, HKV, D, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn_like(k_buf)
    lens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    kvp = torch.cat([lens.new_zeros(1), lens.cumsum(0)]).int()
    kvi = torch.randperm(total, device="cuda").long()
    q = torch.randn(batch, H, D, device="cuda", dtype=torch.bfloat16)
    nsplit = torch.empty(batch, device="cuda", dtype=torch.int32)
    get_num_kv_splits_by_length_triton[(1,)](
        nsplit, lens, batch, 1, bound, MIN_TOKENS=min_tokens, MAX_NUM_SEQ=256
    )
    want = [max(1, min(-(-n // min_tokens), bound)) for n in seq_lens]
    assert nsplit.tolist() == want
    logits = torch.empty(batch, H, 128, D, device="cuda")
    lse_buf = torch.empty(batch, H, 128, device="cuda")
    o = torch.empty(batch, H, D, device="cuda")
    decode_attention_fwd(
        q, k_buf, v_buf, o, kvp, kvi, logits[:, :, :bound], lse_buf[:, :, :bound],
        nsplit, bound, D**-0.5, 1.0, 1.0,
    )  # fmt: skip
    contiguous = torch.empty_like(o)
    decode_attention_fwd(
        q, k_buf, v_buf, contiguous, kvp, kvi,
        torch.empty(batch, H, bound, D, device="cuda"),
        torch.empty(batch, H, bound, device="cuda"),
        nsplit, bound, D**-0.5, 1.0, 1.0,
    )  # fmt: skip
    assert torch.equal(o, contiguous)
    for b, n in enumerate(seq_lens):
        idx = kvi[kvp[b] : kvp[b] + n]
        k, v = k_buf[idx, 0].double(), v_buf[idx, 0].double()
        p = torch.softmax(q[b].double() @ k.T * D**-0.5, -1)
        assert _rel(o[b], p @ v) < 5e-3, (b, n)


@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("local", [False, True])
def test_prologue_stores_kv_pool(m, local):
    """The ROCm decode prologue with kv_pool writes each row's K and V into the KV
    cache pool at its loc: bitwise what the attention backend's save stores (the
    same rows, padding rows included), with its other outputs unchanged."""
    from sglang.kernels.ops.attention.inkling2_attn_prologue import attention_prologue

    torch.manual_seed(m + local)
    H, KVH, D, DR, W = 6, 1, 128, 16, 4
    sizes = [H * D, KVH * D, KVH * D, H * DR]
    proj = (torch.randn(m, sum(sizes) + 8, device="cuda") * 3).bfloat16()
    q, k, v, r = proj[:, : sum(sizes)].split(sizes, dim=1)
    slots = 3 * m + 5
    idx = (torch.randperm(slots - 1, device="cuda") + 1)[:m]
    meta = {
        "safe_idx": idx,
        "cache_mask": torch.ones(m, 1, 1, device="cuda", dtype=torch.bool),
        "cu": torch.arange(0, m + 1, device="cuda"),
        "si": torch.arange(m, device="cuda", dtype=torch.int32),
    }
    if local:
        kw, vw = (
            torch.randn(KVH * D, W, device="cuda"),
            torch.randn(KVH * D, W, device="cuda"),
        )
        dyn = {}
    else:
        kw, vw = (
            torch.randn(W, KVH * D, device="cuda"),
            torch.randn(W, KVH * D, device="cuda"),
        )
        dyn = dict(
            k_dynamic=torch.randn(m, KVH * W, device="cuda").bfloat16(),
            v_dynamic=torch.randn(m, KVH * W, device="cuda").bfloat16(),
        )
    q_scale = torch.rand(H, D, device="cuda") * 2
    r_scale = torch.rand(H, DR, device="cuda") * 2
    rel_proj = (torch.randn(DR, 1024, device="cuda") * 3).bfloat16()
    seq_lens = torch.full((m,), 5000, device="cuda", dtype=torch.int32)
    pool_slots = 4 * m + 16
    loc = (torch.randperm(pool_slots - 1, device="cuda") + 1)[:m].long()
    if m > 1:
        loc[-1] = 0  # a CUDA-graph padding row writes the reserved slot like the save

    def run(fused):
        kc = torch.ones(slots, W - 1, KVH * D, device="cuda").bfloat16()
        vc = kc.clone() * 2
        k_pool = torch.zeros(pool_slots, KVH, D, device="cuda", dtype=torch.bfloat16)
        v_pool = torch.zeros_like(k_pool)
        out = attention_prologue(
            q, k, v, r, H, KVH, DR, H // KVH, kw, vw, kc, vc, meta, q_scale, r_scale,
            rel_proj, seq_lens, local, 22.627416997969522, 8.0, 1e-6, 1e-6,
            kv_pool=(k_pool, v_pool, loc) if fused else None, **dyn,
        )  # fmt: skip
        if not fused:
            k_pool[loc], v_pool[loc] = out[1], out[2]
        return (*out, kc, vc, k_pool, v_pool)

    for a, b in zip(run(True), run(False)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("inkling", [True, False])
@pytest.mark.parametrize(
    "batch,seq,splits,bound",
    [
        (1, 2560, 80, 128),
        (3, 100, 2, 64),
        (2, 9000, 64, 64),
    ],
)
def test_decode_stage2_tree_merge_matches_loop(
    monkeypatch, inkling, batch, seq, splits, bound
):
    """ROCm's stage 2 tree merge of the splits matches the online-softmax loop to
    within one BF16 ulp (it reassociates the FP32 merge), and almost all outputs are
    bitwise equal: Inkling2's relative bias with the gate / sink epilogue, and plain
    GQA with sinks and the LSE output, including splits past the sequence end."""
    from sglang.kernels.ops.attention import decode_attention as da
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    torch.manual_seed(batch * 1000 + seq)
    H, HKV, D = (6, 1, 128) if inkling else (32, 8, 128)
    total = batch * seq
    k = torch.randn(total, HKV, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kvp = torch.arange(0, total + 1, seq, device="cuda", dtype=torch.int32)
    kvi = torch.randperm(total, device="cuda").long()
    q = torch.randn(batch, H, D, device="cuda", dtype=torch.bfloat16)
    extra = (
        dict(
            score_mod=relative_bias_score_mod,
            aux_tensors=[torch.randn(batch, H, 1024, device="cuda").bfloat16()],
            gate_sink=(
                torch.randn(batch, H * D, device="cuda").bfloat16(),
                torch.randn(batch, H, device="cuda").bfloat16(),
            ),
        )
        if inkling
        else dict(
            sinks=torch.randn(H, device="cuda"),
            lse_out=torch.empty(batch, H, device="cuda"),
        )
    )
    nsplit = torch.full((batch,), splits, device="cuda", dtype=torch.int32)

    def run():
        o = torch.empty(batch, H, D, device="cuda", dtype=torch.bfloat16)
        logits = torch.empty(batch, H, bound, D, device="cuda")
        lse = torch.empty(batch, H, bound, device="cuda")
        da.decode_attention_fwd(
            q, k, v, o, kvp, kvi, logits, lse, nsplit, bound, D**-0.5, 1.0, 1.0,
            **extra,
        )  # fmt: skip
        return o

    tree = run()
    monkeypatch.setattr(da, "STAGE2_TREE_MAX_ELEMENTS", 0)
    loop = run()
    torch.testing.assert_close(tree.float(), loop.float(), rtol=2**-7, atol=1e-6)
    assert (tree != loop).sum().item() <= max(1, tree.numel() // 500)


def test_rel_verify_attention_bidirectional_without_bias():
    """The DSpark draft's short blocks on ROCm: rel_verify_attention with a
    zero-extent bias and causal=False is plain attention over the cached prefix plus
    all of the block's own keys, against a float64 reference."""
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention

    torch.manual_seed(0)
    ext = 8
    prefixes = (0, 63, 700, 3000)
    batch = len(prefixes)
    pool = sum(prefixes) + 7
    k_buf = torch.randn(pool, HKV, D, device="cuda").bfloat16()
    v_buf = torch.randn_like(k_buf)
    kv_indices = torch.randperm(pool, device="cuda")[: sum(prefixes)].long()
    kv_indptr = torch.tensor(
        [0, *torch.tensor(prefixes).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    qo_indptr = torch.arange(0, batch * ext + 1, ext, device="cuda", dtype=torch.int32)
    q = torch.randn(batch * ext, H, D, device="cuda").bfloat16()
    k_ext = torch.randn(batch * ext, HKV, D, device="cuda").bfloat16()
    v_ext = torch.randn_like(k_ext)
    o = torch.empty_like(q)
    lse = torch.empty(batch * ext, H, device="cuda")
    rel_verify_attention(
        q, k_ext, v_ext, k_buf, v_buf, q.new_zeros((1, 1, 1))[:, :, :0], o, lse,
        qo_indptr, kv_indptr, kv_indices, ext, D**-0.5, causal=False,
    )  # fmt: skip
    for b, p in enumerate(prefixes):
        idx = kv_indices[kv_indptr[b] : kv_indptr[b] + p]
        keys = torch.cat([k_buf[idx, 0], k_ext[b * ext : (b + 1) * ext, 0]]).double()
        vals = torch.cat([v_buf[idx, 0], v_ext[b * ext : (b + 1) * ext, 0]]).double()
        logits = q[b * ext : (b + 1) * ext].double() @ keys.T * D**-0.5
        ref = torch.softmax(logits, -1) @ vals
        assert _rel(o[b * ext : (b + 1) * ext], ref) < 5e-3, (b, p)


# Prefixes around the long-KV verify split's doubling thresholds (32 * 8192 = 262,144 and
# 64 * 8192 = 524,288 keys), with an empty and short ones, and the extend tokens of each
# request.
LONG_KV_PREFIXES = (262_145, 0, 37, 524_289, 3000, 262_144, 524_288, 1100)
LONG_KV_EXT = (8, 1, 5, 8, 2, 8, 3, 8)


def _long_kv_verify(problem, max_extend_len, long_kv, context_len=None, gate_sink=None):
    """rel_verify_attention on a _paged_problem with the long-KV split on or off:
    o, lse and the peak bytes the launch allocated."""
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention
    from sglang.srt.environ import envs

    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, _, _ = problem
    o = torch.full(q.shape, 1e3, device="cuda", dtype=torch.float32)
    lse = torch.full(q.shape[:2], 1e3, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with envs.SGLANG_OPT_INKLING2_ROCM_VERIFY_LONG_KV.override(long_kv):
        rel_verify_attention(
            q, k_ext, v_ext, kc, vc, bias, o, lse, qo, kvp, kvi, max_extend_len,
            D**-0.5, page_size=128, context_len=context_len, gate_sink=gate_sink,
        )  # fmt: skip
    torch.cuda.synchronize()
    return o, lse, torch.cuda.max_memory_allocated() - allocated


@pytest.mark.parametrize(
    "batch, variants",
    [
        # An even graph batch rotates its requests across the splits, an odd one not.
        (8, [(False, None), (True, None), (True, 524_288), (True, 262_144)]),
        (7, [(True, None)]),
    ],
)
def test_long_kv_verify_matches_float64_reference(batch, variants):
    """The long-KV verify split on a ragged batch with prefixes on both sides of its
    262,144- and 524,288-key doubling thresholds (32, 64 and 128 splits per request)
    next to an empty and short ones, against float64: off, uncapped, and capped by a
    context length below the longest prefixes, whose splits then hold more keys. The
    launches are repeatable."""
    from sglang.srt.utils import is_gfx95_supported

    if not is_gfx95_supported():
        pytest.skip("the long-KV verify split is gfx950's")
    prefixes, ext = LONG_KV_PREFIXES[:batch], LONG_KV_EXT[:batch]
    problem = _paged_problem(prefixes, ext, None)
    q, _, _, kc, vc, bias, qo, _, _, slots, seq = problem
    refs = []
    for b, p in enumerate(prefixes):
        rows = slice(qo[b].item(), qo[b + 1].item())
        q_pos = torch.arange(p, seq[b], device="cuda")
        refs.append(
            _attention_reference(q[rows], kc[slots[b]], vc[slots[b]], bias[rows], q_pos)
        )
    for long_kv, context_len in variants:
        o, lse, _ = _long_kv_verify(problem, max(ext), long_kv, context_len)
        for b, (ro, rl) in enumerate(refs):
            rows = slice(qo[b].item(), qo[b + 1].item())
            where = (long_kv, context_len, b, prefixes[b])
            assert _rel(o[rows], ro) < 5e-3, where
            assert (lse[rows].double() - rl).abs().max().item() < 1e-4, where
        for _ in range(5):
            again = _long_kv_verify(problem, max(ext), long_kv, context_len)
            assert torch.equal(again[0], o) and torch.equal(again[1], lse)


@pytest.mark.parametrize(
    "prefixes",
    [
        (262_144, 0, 37, 100_000, 3000, 262_000, 5000, 262_143),
        (524_288, 262_145, 0, 37, 3000, 70_000, 524_000, 262_144),
    ],
)
def test_long_kv_verify_context_cap_only_shrinks_the_workspace(prefixes):
    """Capping the long-KV verify's splits at what the longest prefix needs (32 splits
    up to 262,144 keys, 64 up to 524,288) leaves o and lse bitwise those of the
    128-split launch, and allocates the partial buffers for the capped count."""
    from sglang.kernels.ops.attention.inkling2_attn_hip import long_kv_verify_splits
    from sglang.srt.utils import is_gfx95_supported

    if not is_gfx95_supported():
        pytest.skip("the long-KV verify split is gfx950's")
    context_len, ext = max(prefixes), LONG_KV_EXT[: len(prefixes)]
    cap = long_kv_verify_splits(context_len, 32)
    assert cap == {262_144: 32, 524_288: 64}[context_len]
    problem = _paged_problem(prefixes, ext, None)
    for length in (None, context_len):  # compile both launches before measuring
        _long_kv_verify(problem, max(ext), True, length)
    full = _long_kv_verify(problem, max(ext), True)
    capped = _long_kv_verify(problem, max(ext), True, context_len)
    assert torch.equal(capped[0], full[0]) and torch.equal(capped[1], full[1])
    # mid_o and mid_l: a 64-row tile (6 heads x 8 tokens) per request and split, FP32
    for (_, _, peak), splits in ((full, 128), (capped, cap)):
        workspace = len(prefixes) * HKV * splits * 64 * (D + 1) * 4
        assert workspace <= peak < workspace + (1 << 20), (splits, peak, workspace)


# An even graph batch rotates its requests across the splits, an odd one not.
@pytest.mark.parametrize("batch", [6, 7])
def test_long_kv_verify_gate_sink_in_combine(batch):
    """The fused target verify on the long-KV split: gate_sink in its combine writes
    bitwise what gate_sink(o, gate, lse, sinks) gives after the unfused launch, with o
    and lse unchanged, for prefixes on both sides of the split's doubling thresholds."""
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.srt.utils import is_gfx95_supported

    if not is_gfx95_supported():
        pytest.skip("the long-KV verify split is gfx950's")
    prefixes, ext = LONG_KV_PREFIXES[:batch], LONG_KV_EXT[:batch]
    problem = _paged_problem(prefixes, ext, None)
    q = problem[0]
    tokens = q.shape[0]
    proj = torch.randn(tokens, H * D + H + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, : H * D], proj[:, H * D : H * D + H]
    y = torch.full((tokens, H * D), 1e3, device="cuda", dtype=q.dtype)
    fused_o, fused_lse, peak = _long_kv_verify(
        problem, max(ext), True, gate_sink=(gate, sinks, y)
    )
    # It took the long-KV split, whose partials span 128 splits instead of 32.
    assert peak > _long_kv_verify(problem, max(ext), False)[2]
    o, lse, _ = _long_kv_verify(problem, max(ext), True)
    assert torch.equal(fused_o, o) and torch.equal(fused_lse, lse)
    ref = gate_sink(o.view(tokens, -1), gate, lse, sinks, output_dtype=q.dtype)
    assert torch.equal(y, ref)


@pytest.mark.parametrize("batch,ext", [(3, 8), (2, 5)])
def test_rel_verify_gate_sink_in_combine(batch, ext):
    """rel_verify_attention(gate_sink=...) writes, from its own reduction, bitwise
    what gate_sink(o, gate, lse, sinks) gives after it (the ROCm MTP verify path),
    with o and lse unchanged."""
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention

    torch.manual_seed(batch * 10 + ext)
    prefixes = [700 + 1000 * i for i in range(batch)]
    pool = sum(prefixes) + 7
    k_buf = torch.randn(pool, HKV, D, device="cuda").bfloat16()
    v_buf = torch.randn_like(k_buf)
    kv_indices = torch.randperm(pool, device="cuda")[: sum(prefixes)].long()
    kv_indptr = torch.tensor(
        [0, *torch.tensor(prefixes).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    qo_indptr = torch.arange(0, batch * ext + 1, ext, device="cuda", dtype=torch.int32)
    tokens = batch * ext
    q = torch.randn(tokens, H, D, device="cuda").bfloat16()
    k_ext = torch.randn(tokens, HKV, D, device="cuda").bfloat16()
    v_ext = torch.randn_like(k_ext)
    bias = torch.randn(tokens, H, 1024, device="cuda").bfloat16()
    proj = torch.randn(tokens, H * D + H + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, : H * D], proj[:, H * D : H * D + H]

    def run(fused):
        o = torch.empty_like(q)
        lse = torch.empty(tokens, H, device="cuda")
        y = torch.empty(tokens, H * D, device="cuda", dtype=q.dtype)
        rel_verify_attention(
            q, k_ext, v_ext, k_buf, v_buf, bias, o, lse, qo_indptr, kv_indptr,
            kv_indices, ext, D**-0.5, gate_sink=(gate, sinks, y) if fused else None,
        )  # fmt: skip
        if not fused:
            y = gate_sink(o.view(tokens, -1), gate, lse, sinks, output_dtype=q.dtype)
        return o, lse, y

    for a, b in zip(run(True), run(False)):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    "prefixes, context_len",
    [
        ([140000, 3000, 70000, 140000, 5000, 90000], None),
        ([140000, 3000, 70000, 140000, 5000, 90000], 140000),  # 32 splits
        ([524_289, 3000, 262_145, 0, 37, 140000], None),  # up to 128 splits
        ([524_288, 3000, 262_145, 0, 37, 140000], 524_288),  # 64 splits
    ],
    ids=["uncapped", "capped-32", "uncapped-long", "capped-64"],
)
def test_long_kv_verify_deep_pipeline_is_bitwise_equal(prefixes, context_len):
    """With the long-KV split on, the deeper load pipeline for long split programs
    changes the load schedule only: o and lse equal the default loop's, bitwise, at
    every split count the context length allows, and so does y when the combine also
    applies gate_sink (the fused target verify)."""
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx95_supported

    if not is_gfx95_supported():
        pytest.skip("the long-KV verify split is gfx950's")
    torch.manual_seed(0)
    ext = 8
    batch = len(prefixes)
    pool = sum(prefixes) + 7
    k_buf = torch.randn(pool, HKV, D, device="cuda").bfloat16()
    v_buf = torch.randn_like(k_buf)
    kv_indices = torch.randperm(pool, device="cuda")[: sum(prefixes)].long()
    kv_indptr = torch.tensor(
        [0, *torch.tensor(prefixes).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    qo_indptr = torch.arange(0, batch * ext + 1, ext, device="cuda", dtype=torch.int32)
    tokens = batch * ext
    q = torch.randn(tokens, H, D, device="cuda").bfloat16()
    k_ext = torch.randn(tokens, HKV, D, device="cuda").bfloat16()
    v_ext = torch.randn_like(k_ext)
    bias = torch.randn(tokens, H, 1024, device="cuda").bfloat16()
    proj = torch.randn(tokens, H * D + H + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, : H * D], proj[:, H * D : H * D + H]

    def run(lstages, fused):
        o = torch.empty_like(q)
        lse = torch.empty(tokens, H, device="cuda")
        y = torch.empty(tokens, H * D, device="cuda", dtype=q.dtype)
        with (
            envs.SGLANG_OPT_INKLING2_ROCM_VERIFY_LONG_KV.override(True),
            envs.SGLANG_OPT_INKLING2_ROCM_VERIFY_LONG_KV_LSTAGES.override(lstages),
        ):
            rel_verify_attention(
                q, k_ext, v_ext, k_buf, v_buf, bias, o, lse, qo_indptr, kv_indptr,
                kv_indices, ext, D**-0.5, context_len=context_len,
                gate_sink=(gate, sinks, y) if fused else None,
            )  # fmt: skip
        return (o, lse, y) if fused else (o, lse)

    for fused in (False, True):
        for a, b in zip(run(4, fused), run(0, fused)):
            assert torch.equal(a, b), fused


@pytest.mark.parametrize("bs", [1, 64])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("window", [None, 4096])
def test_verify_indptrs_matches_torch(bs, dtype, window):
    """verify_indptrs (target-verify metadata in one launch) writes the integers the
    triton backend's separate torch ops computed, into the same buffers."""
    from sglang.kernels.ops.attention.metadata_hip import verify_indptrs

    torch.manual_seed(bs)
    tokens = 8
    seq_lens = torch.randint(1, 3 * 4096, (bs,), device="cuda", dtype=dtype)
    bufs = [
        torch.zeros(bs + 9, device="cuda", dtype=d)
        for d in (torch.int64, torch.int32, torch.int64, torch.int32, torch.int32)
    ]
    qo, kv, mask, win, offsets = (b.clone() for b in bufs)
    ref_qo, ref_kv, ref_mask, ref_win, ref_offsets = bufs
    lens, start = verify_indptrs(
        seq_lens, tokens, qo[: bs + 1], kv[: bs + 1], mask[: bs + 1], window, win,
        offsets,
    )  # fmt: skip
    ref_qo[: bs + 1] = torch.arange(
        0, (1 + bs) * tokens, step=tokens, dtype=torch.int32, device="cuda"
    )
    ref_kv[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
    ref_mask[1 : bs + 1] = torch.cumsum(tokens * (seq_lens + tokens), dim=0)
    for out, ref in ((qo, ref_qo), (kv, ref_kv), (mask, ref_mask)):
        assert torch.equal(out, ref)
    if window is None:
        assert lens is None and start is None
        return
    ref_lens = torch.minimum(seq_lens, torch.tensor(window))
    ref_win[1 : bs + 1] = torch.cumsum(ref_lens, dim=0)
    ref_start = seq_lens - ref_lens
    ref_offsets[:bs] = ref_start
    assert lens.dtype == ref_lens.dtype and torch.equal(lens, ref_lens)
    assert start.dtype == ref_start.dtype and torch.equal(start, ref_start)
    assert torch.equal(win, ref_win) and torch.equal(offsets, ref_offsets)


@pytest.mark.parametrize("window", [None, 1023])
def test_rel_extend_int32_indptr_is_bitwise(window):
    """The extend kernel gives bitwise the same output and LSE from an int32 qo_indptr
    (the Triton backend's dtype for Inkling2 on ROCm) as from an int64 one."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    prefix, ext = ((0, 300, 0), (2000, 600, 3000))
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    outs = []
    for indptr in (qo.long(), qo.int()):
        o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
        lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
        attention_hip.rel_extend_attention(
            q, k_ext, v_ext, kc, vc, bias, o, lse, indptr, kvp, kvi, max(ext), D**-0.5,
            window=-1 if window is None else window, page_size=128,
        )  # fmt: skip
        outs.append((o, lse))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def _is_gfx950():
    return (
        torch.cuda.is_available()
        and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName
    )


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize(
    "prefix, ext",
    [
        ((0, 300, 2000, 5000), (7, 129, 600, 1100)),
        ((0, 0), (4096, 4096)),
        ((1029, 5003), (300, 17)),
    ],
)
def test_ua_local_extend_matches_reference(prefix, ext):
    """The UA-Gluon local fork, its prefix reached through
    the window rail: o and LSE no farther from float64 than the extend kernel, the gated
    output gate_sink's of its own o and LSE, run-to-run identical; the sheared producer
    bitwise equal to the einsum."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink
    from sglang.test.kernels.inkling2_ua_reference import rel_bias_sheared

    window = 1023
    q, k_ext, v_ext, kc, vc, _, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    tokens = q.shape[0]
    r = torch.randn(tokens, H, 16, device="cuda", dtype=torch.bfloat16)
    proj = (torch.randn(16, EXT, device="cuda") * 0.5).to(torch.bfloat16)
    bias = torch.einsum("thd,de->the", r, proj)
    positions = torch.cat(
        [torch.arange(p, p + e, device="cuda") for p, e in zip(prefix, ext)]
    )
    seq_lens = torch.tensor(seq, device="cuda", dtype=torch.int64)
    gate = torch.randn(tokens, 3 * H * D, device="cuda", dtype=torch.bfloat16)[
        :, H * D : 2 * H * D
    ]
    sinks = torch.randn(tokens, 2 * H, device="cuda", dtype=torch.bfloat16)[:, :H]

    sheared = rel_bias_sheared(r, proj, positions)
    col = (positions % 8 + ua.E_PAD - 8)[:, None] - torch.arange(EXT, device="cuda")[
        None, :
    ]
    assert torch.equal(sheared.gather(2, col[:, None, :].expand(tokens, H, EXT)), bias)

    def fork(o=None, lse=None):
        return ua.ua_local_extend(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo,
                                  kv_indptr=kvp, kv_indices=kvi, seq_lens=seq_lens,
                                  rel_bias=sheared, gate=gate, sinks=sinks, scale=D**-0.5,
                                  window=window, o=o, lse=lse)  # fmt: skip

    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    y = fork(o, lse)
    assert torch.equal(fork(), y) and torch.equal(fork(), y)
    # the bias computed in the kernel (FOLD) is bitwise the producer's
    y_fold = ua.ua_local_extend(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo,
                                kv_indptr=kvp, kv_indices=kvi, seq_lens=seq_lens, r=r,
                                proj_t=proj.t().contiguous(), gate=gate, sinks=sinks, scale=D**-0.5,
                                window=window)  # fmt: skip
    assert torch.equal(y_fold, y)
    # written into the caller's buffer (a prefill graph's attention output): same bits
    y_buf = torch.empty_like(y)
    y_into = ua.ua_local_extend(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo,
                                kv_indptr=kvp, kv_indices=kvi, seq_lens=seq_lens, r=r,
                                proj_t=proj.t().contiguous(), gate=gate, sinks=sinks,
                                scale=D**-0.5, window=window, y=y_buf)  # fmt: skip
    assert y_into.data_ptr() == y_buf.data_ptr() and torch.equal(y_buf, y)
    o_cur = torch.empty_like(o)
    lse_cur = torch.empty_like(lse)
    attention_hip.rel_extend_attention(q, k_ext, v_ext, kc, vc, bias, o_cur, lse_cur, qo, kvp,
                                       kvi, max(ext), D**-0.5, window=window, page_size=128)  # fmt: skip
    errs = {"fork": [], "cur": []}
    for b, (p, e) in enumerate(zip(prefix, ext)):
        s0 = qo[b].item()
        want_o, want_lse = _attention_reference(
            q[s0 : s0 + e], kc[slots[b]], vc[slots[b]], bias[s0 : s0 + e],
            torch.arange(p, p + e, device="cuda"), window=window,
        )  # fmt: skip
        for name, (oo, ll) in (("fork", (o, lse)), ("cur", (o_cur, lse_cur))):
            errs[name].append((_rel(oo[s0 : s0 + e], want_o),
                               (ll[s0 : s0 + e].double() - want_lse).abs().max().item()))  # fmt: skip
    for (fo, fl), (co, cl) in zip(errs["fork"], errs["cur"]):
        assert fo <= 1.1 * co + 1e-5 and fl <= 1.1 * cl + 1e-6, errs
    want_y = gate_sink(
        o.view(tokens, -1), gate, lse, sinks, output_dtype=torch.bfloat16
    )
    assert _rel(y, want_y) < 4e-3


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize(
    "prefix, ext",
    [
        ((0, 300, 2000, 5000), (7, 129, 600, 1100)),
        ((0, 0), (2048, 2048)),
        ((3000,), (1500,)),
    ],
)
def test_ua_global_extend_matches_reference(prefix, ext):
    """The UA-Gluon fork on full-attention layers: the full
    paged pool through a block table, the bias only on near key tiles; o and LSE no farther
    from float64 than the extend kernel, the gated output gate_sink's, run-to-run identical."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua
    from sglang.kernels.ops.attention.inkling2_attn import gate_sink

    q, k_ext, v_ext, kc, vc, _, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, None
    )
    tokens = q.shape[0]
    r = torch.randn(tokens, H, 16, device="cuda", dtype=torch.bfloat16)
    proj = (torch.randn(16, EXT, device="cuda") * 0.5).to(torch.bfloat16)
    bias = torch.einsum("thd,de->the", r, proj)
    gate = torch.randn(tokens, 3 * H * D, device="cuda", dtype=torch.bfloat16)[
        :, H * D : 2 * H * D
    ]
    sinks = torch.randn(tokens, 2 * H, device="cuda", dtype=torch.bfloat16)[:, :H]
    pages = max(-(-s // 128) for s in seq)
    block_table = torch.zeros(len(seq), pages + 2, device="cuda", dtype=torch.int32)
    for b, sl in enumerate(slots):
        pg = sl[::128] // 128
        block_table[b, : pg.numel()] = pg.int()

    def fork(o=None, lse=None):
        return ua.ua_global_extend(q=q, k_pool=kc, v_pool=vc, block_table=block_table, qo_indptr=qo,
                                   seq_lens=torch.tensor(seq, device="cuda"), r=r, proj_t=proj.t().contiguous(),
                                   gate=gate, sinks=sinks, scale=D**-0.5, o=o, lse=lse)  # fmt: skip

    o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    y = fork(o, lse)
    assert torch.equal(fork(), y) and torch.equal(fork(), y)
    o_cur = torch.empty_like(o)
    lse_cur = torch.empty_like(lse)
    attention_hip.rel_extend_attention(q, k_ext, v_ext, kc, vc, bias, o_cur, lse_cur, qo, kvp, kvi,
                                       max(ext), D**-0.5, window=-1, page_size=128)  # fmt: skip
    for b, (p, e) in enumerate(zip(prefix, ext)):
        s0 = qo[b].item()
        want_o, want_lse = _attention_reference(
            q[s0 : s0 + e], kc[slots[b]], vc[slots[b]], bias[s0 : s0 + e],
            torch.arange(p, p + e, device="cuda"),
        )  # fmt: skip
        errs = [
            (
                _rel(oo[s0 : s0 + e], want_o),
                (ll[s0 : s0 + e].double() - want_lse).abs().max().item(),
            )
            for oo, ll in ((o, lse), (o_cur, lse_cur))
        ]
        (fo, fl), (co, cl) = errs
        assert fo <= 1.1 * co + 1e-5 and fl <= 1.1 * cl + 1e-6, errs
    want_y = gate_sink(
        o.view(tokens, -1), gate, lse, sinks, output_dtype=torch.bfloat16
    )
    assert _rel(y, want_y) < 4e-3


def _ua_problem(prefix, ext, window):
    """A UA prefill's inputs over _paged_problem: r, the transposed projection, gate, sinks and
    the global layers' block table."""
    q, k_ext, v_ext, kc, vc, _, qo, kvp, kvi, slots, seq = _paged_problem(
        prefix, ext, window
    )
    tokens = q.shape[0]
    r = torch.randn(tokens, H, 16, device="cuda", dtype=torch.bfloat16)
    proj_t = (torch.randn(EXT, 16, device="cuda") * 0.5).to(torch.bfloat16)
    gate = torch.randn(tokens, H * D, device="cuda", dtype=torch.bfloat16)
    sinks = torch.randn(tokens, H, device="cuda", dtype=torch.bfloat16)
    pages = max(-(-s // 128) for s in seq)
    block_table = torch.zeros(len(seq), pages + 2, device="cuda", dtype=torch.int32)
    for b, sl in enumerate(slots):
        pg = sl[::128] // 128
        block_table[b, : pg.numel()] = pg.int()
    seq_lens = torch.tensor(seq, device="cuda", dtype=torch.int64)
    return (
        q,
        k_ext,
        v_ext,
        kc,
        vc,
        qo,
        kvp,
        kvi,
        seq_lens,
        r,
        proj_t,
        gate,
        sinks,
        block_table,
    )


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize(
    "prefix, ext, pad", [((0, 300, 2000), (7, 129, 600), 37), ((1500,), (300,), 12)]
)
def test_ua_padded_request_slots(prefix, ext, pad, local):
    """A full-graph prefill replays the UA fork on a bucket: padded token rows and empty request
    slots (no queries, no keys, seq_len 0) leave the real rows' gated output bitwise unchanged,
    and the padded rows come back zero even from a buffer holding NaN (stale graph-pool memory)."""
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua

    slots = 16
    window = 1023 if local else None
    (q, k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens, r, proj_t, gate, sinks,
     block_table) = _ua_problem(prefix, ext, window)  # fmt: skip

    def run(q, k, v, r, gate, sinks, qo, kvp, seq_lens, block_table, y=None):
        common = dict(q=q, qo_indptr=qo, seq_lens=seq_lens, r=r, proj_t=proj_t, gate=gate,
                      sinks=sinks, scale=D**-0.5, y=y)  # fmt: skip
        if local:
            return ua.ua_local_extend(k=k, v=v, k_pool=kc, v_pool=vc, kv_indptr=kvp,
                                      kv_indices=kvi, window=window, **common)  # fmt: skip
        return ua.ua_global_extend(
            k_pool=kc, v_pool=vc, block_table=block_table, **common
        )

    rows = q.shape[0]
    y = run(q, k_ext, v_ext, r, gate, sinks, qo, kvp, seq_lens, block_table)
    padded = lambda t: torch.cat([t, torch.randn_like(t[:pad])])  # noqa: E731
    empty = (
        lambda t, fill: torch.cat(  # noqa: E731
            [
                t,
                torch.full(
                    (slots - len(ext), *t.shape[1:]),
                    fill,
                    dtype=t.dtype,
                    device=t.device,
                ),
            ]
        )
    )
    stale = torch.full((rows + pad, H * D), float("nan"), device="cuda", dtype=y.dtype)
    y_padded = run(
        padded(q), padded(k_ext), padded(v_ext), padded(r), padded(gate), padded(sinks),
        empty(qo, qo[-1].item()), empty(kvp, kvp[-1].item()), empty(seq_lens, 0),
        empty(block_table, 0), y=stale,
    )  # fmt: skip
    assert torch.equal(y_padded[:rows], y)
    assert torch.equal(y_padded[rows:], torch.zeros_like(y_padded[rows:]))


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize("poison", [float("nan"), float("inf"), float("-inf")])
def test_ua_global_extend_ignores_stale_rows_past_the_sequence(poison):
    """Global layers read whole pages of the pool, and a recycled page keeps stale rows past a
    request's end, possibly non-finite. The last 64-key tile reads them: with those K and V rows
    poisoned, the gated output, o and LSE are finite and bitwise the clean run's. Last tiles of
    17 real rows (in the first and the second half of a page), 1, 63 and 64 (a full tile)."""
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua

    page = ua.PAGE_GLOBAL
    prefix, ext = (0, 1500, 3000, 600, 300, 0), (17, 565, 1177, 425, 83, 704)
    (q, _, _, kc, vc, qo, _, _, seq_lens, r, proj_t, gate, sinks,
     block_table) = _ua_problem(prefix, ext, None)  # fmt: skip
    stale = torch.zeros(kc.shape[0], dtype=torch.bool, device="cuda")
    for b, n in enumerate(seq_lens.tolist()):
        last = block_table[b, (n - 1) // page].item() * page
        stale[last + (n - 1) % page + 1 : last + page] = True
    k_poisoned, v_poisoned = kc.clone(), vc.clone()
    k_poisoned[stale] = poison
    v_poisoned[stale] = poison

    def run(k_pool, v_pool, write_o):
        o = torch.empty(q.shape, device="cuda", dtype=torch.float32)
        lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
        y = ua.ua_global_extend(q=q, k_pool=k_pool, v_pool=v_pool, block_table=block_table,
                                qo_indptr=qo, seq_lens=seq_lens, r=r, proj_t=proj_t, gate=gate,
                                sinks=sinks, scale=D**-0.5, o=o if write_o else None,
                                lse=lse if write_o else None)  # fmt: skip
        return (y, o, lse) if write_o else (y,)

    for write_o in (False, True):
        clean = run(kc, vc, write_o)
        poisoned = run(k_poisoned, v_poisoned, write_o)
        for want, got in zip(clean, poisoned):
            bad = (~torch.isfinite(got)).flatten(1).any(1).sum().item()
            assert bad == 0, f"{bad} of {got.shape[0]} tokens not finite"
            assert torch.equal(got, want)


def _ua_backend(**values):
    from types import SimpleNamespace

    backend = SimpleNamespace(
        page_size=values.pop("page_size"),
        enable_deterministic=values.pop("enable_deterministic"),
        forward_metadata=SimpleNamespace(
            max_extend_len=values.pop("max_extend_len"),
            custom_mask=values.pop("custom_mask", None),
            block_boundaries=values.pop("block_boundaries", None),
        ),
        dllm_attention=values.pop("dllm_attention", None),
        runner_ids=SimpleNamespace(is_translating=values.pop("is_translating")),
        token_to_kv_pool=SimpleNamespace(dtype=values.pop("kv_dtype")),
    )
    # a leaf backend resolves to itself (AttentionBackend.resolve)
    backend.resolve = lambda forward_mode: backend
    return backend


@pytest.mark.parametrize(
    "change, takes",
    [
        ({}, True),
        ({"mode": "MIXED"}, True),
        ({"is_local": False}, True),
        # Inkling-2-Small's config: sliding_window_size 1024, a 1023-key window
        ({"sliding_window_size": 512}, True),
        ({"gfx95": False}, False),
        ({"mode": "DECODE"}, False),
        ({"mode": "TARGET_VERIFY"}, False),
        ({"mode": "DRAFT_EXTEND_V2"}, False),
        # the window staging rows are one KV head wide: more crashed the first long prefill
        ({"num_tp_kv_heads": 2, "num_tp_heads": 12}, False),
        ({"num_tp_heads": 8}, False),
        ({"head_dim": 64}, False),
        ({"d_rel": 8}, False),
        ({"sliding_window_size": 1025}, False),
        ({"is_local": False, "page_size": 64}, False),
        ({"kv_dtype": torch.float8_e4m3fn}, False),
        ({"ua_proj_t": None}, False),
        ({"max_extend_len": 16}, False),
        ({"enable_deterministic": True}, False),
        # the global block table reads req_to_token, untranslated under unified memory
        ({"is_translating": True}, False),
        ({"available": False}, False),
        # layers the relative-bias extend kernel does not take go to other kernels
        ({"custom_mask": object()}, False),
        ({"block_boundaries": object()}, False),
        ({"dllm_attention": object()}, False),
        ({"k_scale": object()}, False),
        ({"window_anchor_at_start": True}, False),
    ],
)
@pytest.mark.parametrize("hybrid", [False, True])
def test_takes_ua_only_at_tested_geometry(monkeypatch, change, takes, hybrid):
    """A layer's prefill takes the UA fork only on gfx950, for plain or mixed extends past the
    verify kernel's limit, after loading, outside deterministic mode and id translation, at the
    geometry it is tested at (one KV head and 6 query heads per rank, head dim 128, d_rel 16, a
    bf16 KV cache, a window of at most 1023 keys behind the query, which a config
    sliding_window_size of 1024 gives, 128-token pages on global layers), and when its kernel
    imports; also through a hybrid backend's full-attention backend."""
    from types import MethodType, SimpleNamespace

    from sglang.srt.layers.attention import triton_backend_hip
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.inkling_common import inkling2_attn_hip

    values = dict(is_local=True, num_tp_heads=6, num_tp_kv_heads=1, head_dim=128, d_rel=16,
                  sliding_window_size=1024, ua_proj_t=torch.empty(0), page_size=128,
                  kv_dtype=torch.bfloat16, max_extend_len=4096, enable_deterministic=False,
                  is_translating=False, gfx95=True, available=True, mode="EXTEND",
                  custom_mask=None, block_boundaries=None, dllm_attention=None,
                  k_scale=None, window_anchor_at_start=False)  # fmt: skip
    values.update(change)
    mode = getattr(ForwardMode, values.pop("mode"))
    monkeypatch.setattr(inkling2_attn_hip, "_IS_GFX95", values.pop("gfx95"))
    available = values.pop("available")
    monkeypatch.setattr(triton_backend_hip, "ua_available", lambda: available)
    backend = _ua_backend(
        **{k: values.pop(k) for k in ("page_size", "kv_dtype", "max_extend_len",
                                      "enable_deterministic", "is_translating",
                                      "custom_mask", "block_boundaries", "dllm_attention")}
    )  # fmt: skip
    if hybrid:
        # the hybrid backend's own resolve, which hands takes_ua its full-attention side
        wrapper = SimpleNamespace(full_attn_backend=backend)
        wrapper.resolve = MethodType(HybridLinearAttnBackend.resolve, wrapper)
        backend = wrapper
    monkeypatch.setattr(inkling2_attn_hip, "get_attn_backend", lambda: backend)
    sliding_window_size = values.pop("sliding_window_size")
    # as Inkling2Attention builds it: the window excludes the query's own key
    attn = RadixAttention(
        values["num_tp_heads"], values["head_dim"], 1.0, values["num_tp_kv_heads"], 0,
        sliding_window_size=sliding_window_size - 1 if values["is_local"] else -1,
    )  # fmt: skip
    attn.k_scale = values.pop("k_scale")
    attn.window_anchor_at_start = values.pop("window_anchor_at_start")
    attention = SimpleNamespace(**values)
    assert inkling2_attn_hip.takes_ua(attention, attn, mode, object()) is takes


@pytest.mark.skipif(not _is_gfx950(), reason="the UA projection is filled on gfx950")
@pytest.mark.parametrize("eligible", [True, False])
def test_prepare_loop_refills_ua_proj_t_in_place(monkeypatch, eligible):
    """A weight reload copies into the projection's storage without rebinding it; prepare_loop
    then refreshes the transposed projection the UA fork reads in place, so a captured graph's
    pointer sees the new weights instead of a stale transpose. A direct weight update, which
    skips prepare_loop, is refused only once a layer that can take the fork has a transpose;
    layers that cannot (deterministic mode, other geometry, no compiling Gluon) keep it."""
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _direct_weight_update_error,
    )
    from sglang.srt.models.inkling2 import Inkling2CausalLLM

    monkeypatch.setattr(
        Inkling2CausalLLM, "_takes_ua_prefill", staticmethod(lambda attention: eligible)
    )
    proj = torch.nn.Parameter(torch.randn(16, EXT, device="cuda").bfloat16())
    attn = torch.nn.Module()
    attn.rel_logits_proj = SimpleNamespace(proj=proj)
    attn.ua_proj_t = None
    attn._direct_weight_update_error = None
    layer = torch.nn.Module()
    layer.attn = attn
    # its q / k / v norms count as stacked, so prepare_loop's ROCm norm stacking skips it
    layer.is_local, layer._qkv_norm_weight = False, torch.empty(0)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    model.config = SimpleNamespace(loop_config=None)
    assert _direct_weight_update_error(model) is None
    Inkling2CausalLLM.prepare_loop(model)
    if not eligible:
        assert attn.ua_proj_t is None
        assert _direct_weight_update_error(model) is None
        return
    first = attn.ua_proj_t
    assert first.is_contiguous() and torch.equal(first, proj.data.t())
    assert "load_format='direct'" in _direct_weight_update_error(model)
    proj.data.copy_(torch.randn_like(proj.data))
    Inkling2CausalLLM.prepare_loop(model)
    assert attn.ua_proj_t.data_ptr() == first.data_ptr()
    assert torch.equal(attn.ua_proj_t, proj.data.t())


@pytest.mark.parametrize("unified_memory", [False, True])
@pytest.mark.parametrize(
    "kv_cache_dtype, model_dtype, takes",
    [
        ("bf16", torch.bfloat16, True),
        ("bfloat16", torch.bfloat16, True),
        ("fp8_e4m3", torch.bfloat16, False),
        ("auto", torch.bfloat16, True),
        ("auto", torch.float16, False),
    ],
)
def test_ua_eligibility_follows_the_resolved_kv_dtype(
    monkeypatch, kv_cache_dtype, model_dtype, takes, unified_memory
):
    """At load, --kv-cache-dtype counts as the runner will resolve it: bf16 is bfloat16 and
    auto is the model's dtype. Only a layer on a bf16 KV cache gets the transposed
    projection, and with it the refusal of direct weight updates. Under
    --enable-unified-memory the runner translates its KV ids, so the forward never takes
    the fork, and no layer gets either."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention import triton_backend_hip
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _direct_weight_update_error,
    )
    from sglang.srt.models import inkling2
    from sglang.srt.runtime_context import get_context

    monkeypatch.setattr(inkling2, "is_gfx95_supported", lambda: True)
    monkeypatch.setattr(triton_backend_hip, "ua_available", lambda: True)
    # a global layer at Inkling2-Small's TP8 geometry
    attn = torch.nn.Module()
    attn.attn = SimpleNamespace(sliding_window_size=-1)
    attn.is_local, attn.num_tp_heads, attn.num_tp_kv_heads = False, H, HKV
    attn.head_dim, attn.d_rel = D, 16
    attn.rel_logits_proj = SimpleNamespace(
        proj=torch.nn.Parameter(torch.empty(16, EXT, dtype=model_dtype))
    )
    attn.ua_proj_t = None
    attn._direct_weight_update_error = None
    layer = torch.nn.Module()
    layer.attn = attn
    # its q / k / v norms count as stacked, so prepare_loop's ROCm norm stacking skips it
    layer.is_local, layer._qkv_norm_weight = False, torch.empty(0)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([layer])
    model.config = SimpleNamespace(loop_config=None)
    eligible = takes and not unified_memory
    # published as the server does at startup; the loader reads them from there
    with get_context().override_server_args(
        kv_cache_dtype=kv_cache_dtype,
        page_size=128,
        enable_unified_memory=unified_memory,
    ):
        assert inkling2.Inkling2CausalLLM._takes_ua_prefill(attn) is eligible
        inkling2.Inkling2CausalLLM.prepare_loop(model)
    assert (attn.ua_proj_t is not None) is eligible
    assert (_direct_weight_update_error(model) is not None) is eligible


def test_ua_available_falls_back_when_the_fork_fails_to_compile(monkeypatch):
    """A Gluon that imports but cannot compile the fork is caught at load (the probe), so
    every layer keeps the relative-bias extend kernel instead of failing the first prefill."""
    from sglang.kernels.ops.attention import inkling2_ua_hip
    from sglang.srt.layers.attention import triton_backend_hip

    def fail():
        raise RuntimeError("gluon compile failed")

    monkeypatch.setattr(inkling2_ua_hip, "compile_probe", fail)
    triton_backend_hip.ua_available.cache_clear()
    try:
        assert triton_backend_hip.ua_available() is False
    finally:
        triton_backend_hip.ua_available.cache_clear()


def _fp32_out_layer():
    from sglang.srt.layers.radix_attention import RadixAttention

    return RadixAttention(num_heads=H, head_dim=D, scaling=D**-0.5, num_kv_heads=HKV,
                          layer_id=0, out_dtype=torch.float32)  # fmt: skip


@pytest.mark.parametrize("gated", [True, False])
def test_prefill_graph_attention_buffer_follows_q_when_gated(monkeypatch, gated):
    """A gated (gate_sink) attention returns its output in q's dtype, so RadixAttention's
    eager prefill-graph region allocates its buffer in q's dtype even where the layer
    declares an FP32 out_dtype; without the gate, out_dtype wins."""
    from types import SimpleNamespace

    from sglang.srt.layers import radix_attention
    from sglang.srt.model_executor.forward_mode import ForwardMode

    for name in ("is_in_prefill_graph_scope", "is_in_breakable_cuda_graph"):
        monkeypatch.setattr(radix_attention, name, lambda: True)
    monkeypatch.setattr(radix_attention, "is_in_full_prefill_graph", lambda: False)
    seen = {}

    def eager(self, q, k, v, output, *args, **kwargs):
        seen["dtype"] = output.dtype

    monkeypatch.setattr(radix_attention.RadixAttention, "_eager_attention", eager)
    layer = _fp32_out_layer()
    q = torch.zeros(4, H, D, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(4, HKV, D, device="cuda", dtype=torch.bfloat16)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, mha_return_lse=False)
    extra = {"gate_sink": (None, None)} if gated else {}
    layer.forward(q, kv, kv, batch, **extra)
    assert seen["dtype"] == (torch.bfloat16 if gated else torch.float32)


@pytest.mark.parametrize("gated", [True, False])
def test_padded_rows_attention_buffer_follows_q_when_gated(monkeypatch, gated):
    """On a padded batch's real rows, the output buffer handed to the backend follows q's
    dtype for a gated attention and the layer's FP32 out_dtype otherwise."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention import graph_utils

    seen = {}

    class Backend:
        def forward(self, q, k, v, layer, forward_batch, save_kv_cache, **kwargs):
            seen["dtype"] = forward_batch._attn_output.dtype
            return forward_batch._attn_output

    monkeypatch.setattr(graph_utils, "get_attn_backend", lambda: Backend())
    layer = _fp32_out_layer()
    q = torch.zeros(6, H, D, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(6, HKV, D, device="cuda", dtype=torch.bfloat16)
    batch = SimpleNamespace(mha_return_lse=False, _attn_output=None,
                            out_cache_loc=torch.zeros(6, dtype=torch.int64, device="cuda"),
                            positions=None)  # fmt: skip
    extra = {"gate_sink": (None, None)} if gated else {}
    graph_utils._attention_on_real_rows(layer, 4, q, kv, kv, batch, True, **extra)
    assert seen["dtype"] == (torch.bfloat16 if gated else torch.float32)


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
@pytest.mark.parametrize("local", [True, False])
def test_forward_ua_builds_inputs_from_the_backend(local):
    """The backend's UA call: the global layers' block table from req_to_token at the batch's
    request pool slots (in any order), the local layers' window rail from kv_indptr and
    kv_indices; the result is bitwise the launcher's on hand-built inputs."""
    from types import SimpleNamespace

    from sglang.kernels.ops.attention import inkling2_ua_hip as ua
    from sglang.srt.layers.attention import triton_backend_hip

    prefix, ext = (300, 2000, 0), (129, 600, 700)
    window = 1023 if local else None
    (q, k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens, r, proj_t, gate, sinks,
     block_table) = _ua_problem(prefix, ext, window)  # fmt: skip
    _, _, _, _, _, _, _, _, _, slots, seq = _paged_problem(prefix, ext, window)
    pool_slots = torch.tensor([5, 1, 3], device="cuda")
    req_to_token = torch.zeros(8, 4096, dtype=torch.int64, device="cuda")
    for b, sl in enumerate(slots):
        req_to_token[pool_slots[b], : sl.numel()] = sl
    kv_layer = SimpleNamespace(key=lambda: kc, value=lambda: vc)
    backend = SimpleNamespace(
        kv_layers=SimpleNamespace(read=lambda layer_id: kv_layer),
        forward_metadata=SimpleNamespace(qo_indptr=qo),
        page_size=128,
        req_to_token=req_to_token,
    )
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=H, tp_k_head_num=HKV,
                            tp_v_head_num=HKV, qk_head_dim=D, v_head_dim=D, scaling=D**-0.5)  # fmt: skip
    batch = SimpleNamespace(req_pool_indices=pool_slots, seq_lens=seq_lens)
    got = triton_backend_hip._forward_ua(
        backend=backend, q=q, k=k_ext, v=v_ext, layer=layer, kv_indptr=kvp,
        kv_indices=kvi, window=window if local else -1, causal=True, r=r, proj_t=proj_t,
        gate_sink=(gate, sinks), forward_batch=batch, o=None,
    )  # fmt: skip
    common = dict(q=q, qo_indptr=qo, seq_lens=seq_lens, r=r, proj_t=proj_t, gate=gate,
                  sinks=sinks, scale=D**-0.5)  # fmt: skip
    if local:
        want = ua.ua_local_extend(k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, kv_indptr=kvp,
                                  kv_indices=kvi, window=window, **common)  # fmt: skip
    else:
        want = ua.ua_global_extend(
            k_pool=kc, v_pool=vc, block_table=block_table, **common
        )
    assert torch.equal(got, want)


@pytest.mark.skipif(not _is_gfx950(), reason="the UA-Gluon fork is gfx950-only")
def test_ua_local_extend_ignores_rail_keys_beyond_the_window():
    """The backend's window rail for an extend holds window + 1 keys, the oldest of which no
    query attends to and the window sub-pool may already have released (its id then reads back
    as the -1 tombstone). The local fork must not stage it: same output as the window-long rail,
    and staged lengths without it."""
    from sglang.kernels.ops.attention import inkling2_ua_hip as ua

    window = 1023
    prefix, ext = (2047, 5000, 1500), (300, 129, 7)
    (q, k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens, r, proj_t, gate, sinks,
     _) = _ua_problem(prefix, ext, window)  # fmt: skip
    _, _, _, _, _, _, _, _, _, slots, _ = _paged_problem(prefix, ext, window)
    # the backend's rail: window + 1 keys, the oldest released (-1)
    long_kvp = torch.tensor([0, *torch.tensor([window + 1] * len(prefix)).cumsum(0).tolist()],
                            device="cuda", dtype=torch.int32)  # fmt: skip
    long_kvi = torch.cat([
        torch.cat([torch.full((1,), -1, device="cuda"), sl[p - window : p]])
        for sl, p in zip(slots, prefix)
    ]).long()  # fmt: skip
    common = dict(q=q, k=k_ext, v=v_ext, k_pool=kc, v_pool=vc, qo_indptr=qo, seq_lens=seq_lens,
                  r=r, proj_t=proj_t, gate=gate, sinks=sinks, scale=D**-0.5, window=window)  # fmt: skip
    want = ua.ua_local_extend(kv_indptr=kvp, kv_indices=kvi, **common)
    got = ua.ua_local_extend(kv_indptr=long_kvp, kv_indices=long_kvi, **common)
    assert torch.equal(got, want)
    _, _, _, staged = ua._stage_window_kv(k_ext, v_ext, kc, vc, qo, long_kvp, long_kvi,
                                         seq_lens, window)  # fmt: skip
    _, _, _, want_staged = ua._stage_window_kv(k_ext, v_ext, kc, vc, qo, kvp, kvi, seq_lens,
                                               window)  # fmt: skip
    assert torch.equal(staged, want_staged)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
