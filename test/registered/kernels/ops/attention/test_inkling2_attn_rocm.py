"""Inkling2's ROCm kernels against float64 / torch references, and their run-to-run
determinism (two ROCm Triton miscompilations showed up only as nondeterminism)."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the ROCm kernels and dispatch Inkling2 runs on MI35x
register_amd_ci(est_time=50, suite="base-b-test-1-gpu-small-amd-mi35x")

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


# ===== split-KV decode (inkling2_decode_split_hip) =====


def _split_decode_problem(kv_lens, seed, heads=H, kv_heads=HKV):
    torch.manual_seed(seed)
    batch, total = len(kv_lens), sum(kv_lens)
    k_buf = torch.randn(total + 7, kv_heads, D, device="cuda", dtype=torch.bfloat16)
    v_buf = torch.randn_like(k_buf)
    kvp = torch.tensor(
        [0, *torch.tensor(kv_lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    kvi = torch.randperm(total + 7, device="cuda")[:total].long()
    q = torch.randn(batch, heads, D, device="cuda", dtype=torch.bfloat16) * 2
    bias = torch.randn(batch, heads, EXT, device="cuda", dtype=torch.bfloat16)
    # strided gate and sinks, as the qkvr split hands them over
    gate = torch.randn(batch, 3 * heads * D, device="cuda", dtype=torch.bfloat16)[
        :, heads * D : 2 * heads * D
    ]
    sinks = torch.randn(batch, 2 * heads, device="cuda", dtype=torch.bfloat16)[
        :, :heads
    ]
    return q, k_buf, v_buf, kvp, kvi, bias, gate, sinks


def _split_decode_reference(q, k_buf, v_buf, kvp, kvi, bias, gate, sinks):
    out = []
    heads, group = q.shape[1], q.shape[1] // k_buf.shape[1]
    for b in range(q.shape[0]):
        idx = kvi[kvp[b] : kvp[b + 1]]
        k = k_buf[idx].double().repeat_interleave(group, 1)
        v = v_buf[idx].double().repeat_interleave(group, 1)
        n = k.shape[0]
        dist = torch.arange(n - 1, -1, -1, device=q.device)
        bb = torch.where(dist < EXT, bias[b].double()[:, dist.clamp(max=EXT - 1)], 0.0)
        s = torch.einsum("hd,nhd->hn", q[b].double(), k) * D**-0.5 + bb
        lse = torch.logsumexp(s, -1)
        o = torch.einsum("hn,nhd->hd", torch.softmax(s, -1), v)
        g = (
            torch.sigmoid(gate[b].double().view(heads, D))
            * torch.sigmoid(lse - sinks[b].double())[:, None]
        )
        out.append(o * g)
    return torch.stack(out)


def _split_decode(
    q, k_buf, v_buf, kvp, kvi, bias, gate, sinks, num_splits, num_stages=1, **launch
):
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import (
        split_decode_attention,
    )

    o = torch.empty(q.shape, device="cuda", dtype=torch.bfloat16)
    return split_decode_attention(
        q=q,
        k_buf=k_buf,
        v_buf=v_buf,
        o=o,
        kv_indptr=kvp,
        kv_indices=kvi,
        rel_bias=bias,
        gate=gate,
        sinks=sinks,
        sm_scale=D**-0.5,
        num_splits=num_splits,
        num_stages=num_stages,
        **launch,
    )


def _gated_decode_attention_fwd(q, k_buf, v_buf, kvp, kvi, bias, gate, sinks, splits=8):
    from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod

    batch, heads = q.shape[:2]
    o = torch.empty(q.shape, device="cuda", dtype=torch.bfloat16)
    decode_attention_fwd(
        q,
        k_buf,
        v_buf,
        o,
        kvp,
        kvi,
        torch.empty(batch, heads, splits, D, device="cuda"),
        torch.empty(batch, heads, splits, device="cuda"),
        torch.full((batch,), splits, device="cuda", dtype=torch.int32),
        splits,
        D**-0.5,
        1.0,
        1.0,
        score_mod=relative_bias_score_mod,
        aux_tensors=[bias],
        gate_sink=(gate, sinks),
    )
    return o


# key counts below, at and across one 64-key block, the window, and beyond the extent
SPLIT_DECODE_KV_LENS = [
    (1,),
    (5, 63, 64, 65),
    (1024, 700, 3, 1024),
    (3000, 1, 2048, 9000),
]


@pytest.mark.parametrize("kv_lens", SPLIT_DECODE_KV_LENS)
@pytest.mark.parametrize("num_splits", [1, 4, 17, 128])
def test_split_decode_matches_reference(kv_lens, num_splits):
    args = _split_decode_problem(kv_lens, seed=len(kv_lens) + num_splits)
    ref = _split_decode_reference(*args)
    out = _split_decode(*args, num_splits=num_splits)
    assert not out.isnan().any()
    # bf16 output: one rounding of an O(1) value
    assert _rel(out, ref) < 5e-3
    # the path it replaces lands within the same bound of it
    assert _rel(out, _gated_decode_attention_fwd(*args)) < 5e-3


@pytest.mark.parametrize("heads, kv_heads", [(16, 4), (64, 8)])
@pytest.mark.parametrize("batch", [16, 17])
def test_split_decode_gqa_groups(heads, kv_heads, batch):
    """Several KV heads (query groups of 4 and 8) at 16 and 17 requests, with key
    counts mixing short window-style lists and long ones."""
    kv_lens = [(5, 64, 300, 1500)[i % 4] for i in range(batch)]
    args = _split_decode_problem(kv_lens, seed=batch, heads=heads, kv_heads=kv_heads)
    ref = _split_decode_reference(*args)
    for num_splits in (1, 13):
        for num_stages in (1, 2):
            out = _split_decode(*args, num_splits=num_splits, num_stages=num_stages)
            assert _rel(out, ref) < 5e-3, (num_splits, num_stages, _rel(out, ref))
    assert _rel(_gated_decode_attention_fwd(*args), ref) < 5e-3


def test_plan_splits():
    """Three programs per CU over the batch on global layers, at most 128 splits; two
    on window layers, at most one 64-key block of the window per split; at least one
    split."""
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import plan_splits

    def plan(batch, is_window=False, extent=1024, kv_heads=1):
        return plan_splits(
            is_window=is_window,
            batch=batch,
            kv_heads=kv_heads,
            extent=extent,
            num_cus=256,
        )

    assert [plan(b) for b in (1, 4, 16, 64, 512, 4096)] == [128, 128, 48, 12, 1, 1]
    assert plan(1, is_window=True, extent=1024) == 17
    assert plan(1, is_window=True, extent=128) == 3
    assert plan(64, is_window=True) == 8
    # the work is requests x KV heads
    assert plan(16, kv_heads=4) == plan(64) == 12


@pytest.mark.parametrize("kv_lens", SPLIT_DECODE_KV_LENS + [(31, 32, 33)])
@pytest.mark.parametrize("num_splits", [1, 17, 128])
def test_split_decode_global_launch_matches(kv_lens, num_splits):
    """The global layers' launch (32-key blocks, 4 stages, waves_per_eu 3) against the
    float64 reference, with key counts around its 32-key block too, and run to run."""
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import (
        GLOBAL_BLOCK_N,
        GLOBAL_NUM_STAGES,
        GLOBAL_WAVES_PER_EU,
    )

    launch = dict(
        num_stages=GLOBAL_NUM_STAGES,
        block_n=GLOBAL_BLOCK_N,
        waves_per_eu=GLOBAL_WAVES_PER_EU,
    )
    args = _split_decode_problem(kv_lens, seed=len(kv_lens) + num_splits)
    ref = _split_decode_reference(*args)
    out = _split_decode(*args, num_splits=num_splits, **launch)
    assert not out.isnan().any()
    assert _rel(out, ref) < 5e-3
    assert torch.equal(out, _split_decode(*args, num_splits=num_splits, **launch))


@pytest.mark.parametrize("window", [None, 512])
def test_forward_split_decode_graph_replay(window):
    """The backend entry, captured once at 16 requests, replays new KV lengths, key
    slots and queries like an eager call: the split count depends only on the batch,
    and the FP32 partials it allocates during capture come from the graph's pool."""
    from types import SimpleNamespace

    from sglang.srt.layers.attention.triton_backend_hip import forward_split_decode

    bs, pool, heads, kv_heads = 16, 40_000, 16, 4
    g = torch.Generator(device="cuda").manual_seed(0)
    k_buf = torch.randn(
        pool, kv_heads, D, device="cuda", dtype=torch.bfloat16, generator=g
    )
    v_buf = torch.randn(
        pool, kv_heads, D, device="cuda", dtype=torch.bfloat16, generator=g
    )
    kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
    backend = SimpleNamespace(
        kv_layers=SimpleNamespace(read=lambda layer_id: kv),
        device_core_count=torch.cuda.get_device_properties(0).multi_processor_count,
    )
    layer = SimpleNamespace(
        layer_id=0,
        sliding_window_size=window,
        tp_q_head_num=heads,
        tp_k_head_num=kv_heads,
        qk_head_dim=D,
        v_head_dim=D,
        scaling=D**-0.5,
    )
    q = torch.empty(bs, heads * D, device="cuda", dtype=torch.bfloat16)
    o = torch.empty_like(q)
    kv_indptr = torch.zeros(bs + 1, device="cuda", dtype=torch.int32)
    kv_indices = torch.zeros(pool, device="cuda", dtype=torch.int64)
    bias = torch.empty(bs, heads, EXT, device="cuda", dtype=torch.bfloat16)
    gate = torch.empty(bs, heads * D, device="cuda", dtype=torch.bfloat16)
    sinks = torch.empty(bs, heads, device="cuda", dtype=torch.bfloat16)

    def fill(lens):
        q.copy_(torch.randn(q.shape, device="cuda", generator=g))
        bias.copy_(torch.randn(bias.shape, device="cuda", generator=g))
        gate.copy_(torch.randn(gate.shape, device="cuda", generator=g))
        sinks.copy_(torch.randn(sinks.shape, device="cuda", generator=g))
        kv_indptr[1:] = torch.tensor(lens, device="cuda").cumsum(0)
        kv_indices[: sum(lens)] = torch.randperm(pool, device="cuda", generator=g)[
            : sum(lens)
        ]

    def run(out):
        return forward_split_decode(
            backend,
            q=q,
            o=out,
            layer=layer,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            rel_bias=bias,
            gate_sink=(gate, sinks),
        )

    fill([64] * bs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(o)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(o)
    mixed = [(1, 63, 64, 65, 1500)[i % 5] for i in range(bs)]
    for lens in ([1] * bs, [2000] * bs, mixed, [0] + mixed[1:]):
        fill(lens)
        graph.replay()
        torch.cuda.synchronize()
        eager = run(torch.empty_like(o))
        assert torch.equal(o, eager) and not o.isnan().any()
        # a row without keys (never a real decode request) only needs to stay finite
        rows = [i for i, n in enumerate(lens) if n]
        ref = _split_decode_reference(
            q.view(bs, heads, D), k_buf, v_buf, kv_indptr, kv_indices, bias, gate, sinks
        )
        assert _rel(o.view(bs, heads, D)[rows], ref[rows]) < 5e-3


def test_split_decode_deterministic():
    args = _split_decode_problem((3000, 1, 2048, 9000, 64), seed=7)
    a = _split_decode(*args, num_splits=32)
    b = _split_decode(*args, num_splits=32)
    assert torch.equal(a, b)


@pytest.mark.parametrize("kv_lens", SPLIT_DECODE_KV_LENS)
@pytest.mark.parametrize("num_splits", [1, 17, 128])
def test_split_decode_pipelined_matches(kv_lens, num_splits):
    """The pipelined key loop (num_stages 2, the backend's setting on window layers)
    changes only the schedule of the key loop: same reference bound, and within one
    bf16 ulp of the unpipelined kernel at the output's scale."""
    args = _split_decode_problem(kv_lens, seed=len(kv_lens) + num_splits)
    ref = _split_decode_reference(*args)
    one = _split_decode(*args, num_splits=num_splits, num_stages=1)
    two = _split_decode(*args, num_splits=num_splits, num_stages=2)
    assert not two.isnan().any()
    assert _rel(two, ref) < 5e-3
    # Within 1 bf16 ulp at the output's scale; elementwise, outputs near zero can
    # differ by more ulps (even in sign) after the different FP32 accumulation order.
    assert (two.float() - one.float()).abs().max() <= 2**-7 * one.float().abs().max()
    # measured rel <= 9e-5 (the FP32 accumulation order only)
    assert _rel(two, one) < 2e-4, _rel(two, one)
    assert torch.equal(two, _split_decode(*args, num_splits=num_splits, num_stages=2))


# ===== gfx950 HIP partials (inkling2_decode_split_gfx950) =====

HIP_PARTIALS = [
    "inkling2_split_partials_w8",
    "inkling2_split_partials_w4",
    "inkling2_split_partials_w2",
]
# (kv_lens, heads, kv_heads, num_splits): Inkling-2's per-rank shape over the global
# launch's key counts, with 1 split (a request's blocks in one program) and 17 (a few
# blocks each, the rest empty); 128 only for a request of more than 128 key blocks, and
# the one-key list with 1 only: more splits only add empty ones. Then query groups of
# 3, 8 and 16 over several KV heads.
HIP_PARTIALS_CASES = [
    (kv_lens, H, HKV, num_splits)
    for kv_lens, splits in (
        ((1,), (1,)),
        ((5, 63, 64, 65), (1, 17)),
        ((1024, 700, 3, 1024), (1, 17)),
        ((3000, 1, 2048, 9000), (1, 17, 128)),
        ((31, 32, 33), (1, 17)),
    )
    for num_splits in splits
]
GQA_KV_LENS = [(5, 64, 300, 1500)[i % 4] for i in range(16)]
HIP_PARTIALS_CASES += [
    (GQA_KV_LENS, heads, kv_heads, num_splits)
    for heads, kv_heads in ((12, 4), (64, 8), (16, 1))
    for num_splits in (1, 13)
]


@pytest.fixture
def gfx950():
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950":
        pytest.skip("Requires gfx950")


def _forward_split_decode_launches(kv_lens, window, dtype, heads=H, kv_heads=HKV):
    """Two profiled eager calls of the backend entry on one layer (Inkling-2's per-rank
    shape unless heads and kv_heads say otherwise): the count of GPU launches whose
    name holds a string, and the output's rel error against the float64 reference."""
    from types import SimpleNamespace

    from torch.profiler import ProfilerActivity, profile

    from sglang.srt.layers.attention.triton_backend_hip import forward_split_decode

    q, k_buf, v_buf, kvp, kvi, bias, gate, sinks = (
        t.to(dtype) if t.is_floating_point() else t
        for t in _split_decode_problem(
            kv_lens, seed=len(kv_lens), heads=heads, kv_heads=kv_heads
        )
    )
    kv = SimpleNamespace(key=lambda: k_buf, value=lambda: v_buf)
    backend = SimpleNamespace(
        kv_layers=SimpleNamespace(read=lambda layer_id: kv),
        device_core_count=torch.cuda.get_device_properties(0).multi_processor_count,
    )
    layer = SimpleNamespace(
        layer_id=0,
        sliding_window_size=window,
        tp_q_head_num=heads,
        tp_k_head_num=kv_heads,
        qk_head_dim=D,
        v_head_dim=D,
        scaling=D**-0.5,
    )
    o = torch.empty(len(kv_lens), heads * D, device="cuda", dtype=dtype)

    def run():
        return forward_split_decode(
            backend,
            q=q.view(-1, heads * D),
            o=o,
            layer=layer,
            kv_indptr=kvp,
            kv_indices=kvi,
            rel_bias=bias,
            gate_sink=(gate, sinks),
        )

    run()  # builds the HIP kernels and compiles the Triton launches
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
        run()
        torch.cuda.synchronize()
    events = prof.key_averages()
    ref = _split_decode_reference(q, k_buf, v_buf, kvp, kvi, bias, gate, sinks)

    def launches(name):
        return sum(e.count for e in events if name in e.key)

    return launches, _rel(o.view(-1, heads, D), ref)


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize(
    "bs, heads, kv_heads", [(2, H, HKV), (3, H, HKV), (5, H, HKV), (2, 12, 2)]
)
def test_forward_split_decode_global_layers_take_hip_partials(bs, heads, kv_heads):
    """A global layer's partials run in the HIP entry point that its launch's programs
    (splits x KV heads x requests) pick on the device's CUs; the combine runs once per
    call and every output matches the float64 reference."""
    kv_lens = [(1, 1500, 64, 9000, 63)[i % 5] for i in range(bs)]
    launches, err = _forward_split_decode_launches(
        kv_lens, None, torch.bfloat16, heads=heads, kv_heads=kv_heads
    )
    # one launch of each kernel per call, over two calls
    assert launches("inkling2_split_partials") == 2
    assert launches("_split_decode_kernel") == 0
    assert launches("_split_combine_kernel") == 2
    assert err < 5e-3
    # imported only now, so that at the base the launch counts above fail first
    from sglang.kernels.ops.attention.inkling2_decode_split_gfx950 import (
        partials_kernel,
    )
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import plan_splits

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    splits = plan_splits(
        is_window=False, batch=bs, kv_heads=kv_heads, extent=EXT, num_cus=cus
    )
    pick = partials_kernel(num_programs=splits * kv_heads * bs, num_cus=cus)
    assert launches(pick) == 2


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize(
    "window, dtype", [(512, torch.bfloat16), (None, torch.float16)]
)
def test_forward_split_decode_other_layers_keep_triton_partials(window, dtype):
    """A window layer and an fp16 global layer keep the Triton partials: no HIP launch,
    the combine once per call, and the output within the float64 bound."""
    launches, err = _forward_split_decode_launches([1, 1500], window, dtype)
    assert launches("inkling2_split_partials") == 0
    assert launches("_split_decode_kernel") == 2
    assert launches("_split_combine_kernel") == 2
    assert err < 5e-3


@pytest.mark.usefixtures("gfx950")
@pytest.mark.parametrize("kernel", HIP_PARTIALS)
@pytest.mark.parametrize("kv_lens, heads, kv_heads, num_splits", HIP_PARTIALS_CASES)
def test_split_decode_hip_partials_matches(
    kernel, kv_lens, heads, kv_heads, num_splits
):
    """Each HIP entry point's partials, merged by the Triton combine, against the
    float64 reference and the global launch on the Triton partials, over key counts
    around the 32-key block and the bias extent, empty splits and query groups of
    3, 8 and 16; run to run."""
    from sglang.kernels.ops.attention.inkling2_decode_split_gfx950 import supports
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import (
        GLOBAL_BLOCK_N,
        GLOBAL_NUM_STAGES,
        GLOBAL_WAVES_PER_EU,
    )

    launch = dict(
        num_stages=GLOBAL_NUM_STAGES,
        block_n=GLOBAL_BLOCK_N,
        waves_per_eu=GLOBAL_WAVES_PER_EU,
    )
    args = _split_decode_problem(
        kv_lens, seed=len(kv_lens) + num_splits, heads=heads, kv_heads=kv_heads
    )
    # q, k_buf, v_buf, kv_indptr, kv_indices, rel_bias: a build failure or a fallback
    # to Triton cannot pass this test
    assert supports(*args[:6])

    def run(**extra):
        return _split_decode(*args, num_splits=num_splits, **launch, **extra)

    out = run(hip_partials=kernel)
    tri = run()
    assert not out.isnan().any()
    assert _rel(out, _split_decode_reference(*args)) < 5e-3
    # within 1 bf16 ulp at the output's scale of the Triton partials, which round P
    # to bf16 in another order
    assert (out.float() - tri.float()).abs().max() <= 2**-7 * tri.float().abs().max()
    assert torch.equal(out, run(hip_partials=kernel))


def test_hip_partials_kernel_rule():
    """The entry point has the most waves per program whose programs all fit on the
    CUs at once, else the fewest: at 256 CUs and one KV head per rank, batches 1-2
    take 8 waves, 3-4 take 4 and 5-8 take 2."""
    from sglang.kernels.ops.attention.inkling2_decode_split_gfx950 import (
        partials_kernel,
    )
    from sglang.kernels.ops.attention.inkling2_decode_split_hip import plan_splits

    w8, w4, w2 = HIP_PARTIALS
    programs = (256, 257, 512, 513, 5000)
    picks = [partials_kernel(num_programs=p, num_cus=256) for p in programs]
    assert picks == [w8, w4, w4, w2, w2]

    def pick(batch, kv_heads):
        splits = plan_splits(
            is_window=False, batch=batch, kv_heads=kv_heads, extent=EXT, num_cus=256
        )
        return partials_kernel(num_programs=splits * kv_heads * batch, num_cus=256)

    expected = [w8, w8, w4, w4, w2, w2]
    assert [pick(b, kv_heads=1) for b in (1, 2, 3, 4, 5, 8)] == expected
    # the programs are splits x KV heads x requests
    assert [pick(b, kv_heads=2) for b in (1, 2)] == [w8, w4]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
