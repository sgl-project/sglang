"""SM90 NVFP4 paged decode (sglang.kernels.ops.attention.sm90_nvfp4_decode) and its page layout.

- layout: the page-local position tables are permutations, and the reference packer inverts the unpacker (CPU);
- decode: caches written by the reference packer, against an FP32 reference over the dequantized cache, with ragged
  lengths, shuffled pages, poisoned (0xFF = NaN-scale) bytes past every sequence end, 1 to 8 query heads per KV head,
  several split counts; LSE in base 2; zero-length requests;
- CUDA graph capture and replay with new lengths;
- rejected inputs.
"""

import math
import sys

import pytest
import torch

from sglang.kernels.ops.kvcache import sm90_nvfp4_pages as layout
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Requires an SM90 (sm_90a) GPU",
)

PAGE = layout.PAGE_SIZE
D = layout.HEAD_DIM


def _pool(num_pages, num_kv_heads, device, fill=0xFF):
    return torch.full(
        (num_pages, num_kv_heads, layout.PAGE_BYTES),
        fill,
        dtype=torch.uint8,
        device=device,
    )


def _ragged(lens, num_pages_extra=5, seed=0, device="cuda"):
    """Shuffled page assignment: page_table [B, max_pages] int32, slot of every token (request-major)."""
    g = torch.Generator().manual_seed(seed)
    npg = [(L + PAGE - 1) // PAGE for L in lens]
    total = sum(npg)
    num_pages = total + num_pages_extra
    perm = torch.randperm(num_pages, generator=g)[:total]
    pt = torch.zeros(len(lens), max(npg), dtype=torch.int32)
    slots, k = [], 0
    for b, (n, L) in enumerate(zip(npg, lens)):
        ids = perm[k : k + n]
        k += n
        pt[b, :n] = ids.to(torch.int32)
        pos = torch.arange(L)
        slots.append(ids[pos // PAGE] * PAGE + pos % PAGE)
    return num_pages, pt.to(device), torch.cat(slots).to(device)


def _global_scale(x):
    """A calibrated global scale: amax / (448 * 6)."""
    return float(x.abs().amax().float().item()) / (448.0 * 6.0)


def _write_cache(num_pages, num_kv_heads, slots, key, value, k_scale, v_scale):
    """Reference write path: ``layout.quantize`` per token, placed by slot, ``layout.pack_pages``. Slots never written
    get codes 15 and scale bytes 0xFF, the bytes of a 0xFF-filled pool (NaN scales)."""
    dev = key.device
    kc = torch.full(
        (num_pages, num_kv_heads, PAGE, D), 15, dtype=torch.uint8, device=dev
    )
    vc = kc.clone()
    ks = torch.full(
        (num_pages, num_kv_heads, PAGE, D // 16), 0xFF, dtype=torch.uint8, device=dev
    )
    vs = ks.clone()
    p, o = slots.long() // PAGE, slots.long() % PAGE
    kc[p, :, o], ks[p, :, o] = layout.quantize(key, k_scale)
    vc[p, :, o], vs[p, :, o] = layout.quantize(value, v_scale)
    return layout.pack_pages(kc, ks, vc, vs)


def _reference(q, kv_cache, page_table, seq_lens, k_scale, v_scale, sm_scale):
    """FP32 attention over the dequantized cache, q rounded to fp16 as the kernel uses it. Returns out [B, HQ, 128]
    fp32 and lse [B, HQ] (base 2)."""
    kc, ks, vc, vs = layout.unpack_pages(kv_cache)
    K = layout.dequantize(kc, ks, k_scale)  # [P, H, 64, 128]
    V = layout.dequantize(vc, vs, v_scale)
    B, HQ, _ = q.shape
    H = kv_cache.shape[1]
    G = HQ // H
    outs, lses = [], []
    for b in range(B):
        L = int(seq_lens[b])
        pages = page_table[b, : (L + PAGE - 1) // PAGE].long()
        k = K[pages].permute(1, 0, 2, 3).reshape(H, -1, D)[:, :L]
        v = V[pages].permute(1, 0, 2, 3).reshape(H, -1, D)[:, :L]
        qb = q[b].half().float().view(H, G, D)
        s = torch.einsum("hgd,hsd->hgs", qb, k) * sm_scale
        outs.append(
            torch.einsum("hgs,hsd->hgd", torch.softmax(s, -1), v).reshape(HQ, D)
        )
        lses.append((torch.logsumexp(s, -1) / math.log(2.0)).reshape(HQ))
    return torch.stack(outs), torch.stack(lses)


# ---- layout (CPU)


def test_page_tables_are_permutations():
    tab = layout.page_tables("cpu").long()
    assert tab.numel() == layout.TABLE_SIZE
    kword, kbits, vword, vbits, kspos, vspos = layout._split_tables(tab)
    # K: the 128 dims x 4 bits of one token cover the 16 words x 32 bits of its row exactly once
    kpos = torch.stack(
        [kword * 32 + ((kbits >> (5 * i)) & 31) for i in range(4)], -1
    ).flatten()
    assert torch.equal(kpos.sort().values, torch.arange(16 * 32))
    # V: the 64 tokens x 128 dims x 4 bits of a page cover its 1024 words x 32 bits exactly once
    vpos = torch.stack(
        [vword * 32 + ((vbits >> (5 * i)) & 31) for i in range(4)], -1
    ).flatten()
    assert torch.equal(vpos.sort().values, torch.arange(1024 * 32))
    for pos in (kspos, vspos):
        assert torch.equal(pos.sort().values, torch.arange(PAGE * 8))


def test_pack_pages_inverts_unpack_pages():
    g = torch.Generator().manual_seed(4)
    P, H = 3, 2
    kc, vc = (
        torch.randint(0, 16, (P, H, PAGE, D), generator=g, dtype=torch.uint8)
        for _ in range(2)
    )
    ks, vs = (
        torch.randint(0, 256, (P, H, PAGE, D // 16), generator=g, dtype=torch.uint8)
        for _ in range(2)
    )
    pages = layout.pack_pages(kc, ks, vc, vs)
    for got, want in zip(layout.unpack_pages(pages), (kc, ks, vc, vs)):
        assert torch.equal(got, want)
    # all-15 codes and 0xFF scales are exactly the bytes of an unwritten 0xFF pool
    full = torch.full_like(kc, 15), torch.full_like(ks, 0xFF)
    assert torch.equal(
        layout.pack_pages(full[0], full[1], full[0], full[1]), _pool(P, H, "cpu")
    )


def test_quantize_matches_the_nvfp4_rule():
    # global scale 1 and group amax 6 give sf = e4m3(6 / 6) = 1, so the codes round x itself; ties go to even codes
    x = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            0.26,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            5.1,
            6.0,
            -6.0,
            -0.5,
            0.74,
            1.0,
        ]
    )
    x = torch.cat([x, torch.zeros(D - 16)]).view(1, D)
    codes, sf = layout.quantize(x, 1.0)
    assert (
        sf[0, 0].item()
        == torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
    )
    vals = layout.dequantize(codes, sf, 1.0)[0, :16]
    want = torch.tensor([0, -0.0, 0, 0.5, 1, 1, 2, 2, 4, 4, 6, 6, -6, -0.5, 0.5, 1])
    assert torch.equal(vals, want), vals
    assert (
        codes[0, 1].item() == 0
    )  # -0.0 * inv is not < 0: code +0, as the SGLang reference
    assert (
        int(sf[0, 1]) == 0 and codes[0, 16:].eq(0).all()
    )  # all-zero group: sf = 0, codes 0


# ---- decode


@requires_sm90
@pytest.mark.parametrize("G", [1, 4, 7, 8])
@pytest.mark.parametrize(
    "lens", [[1], [17], [300], [64, 65, 1000], [4096, 1, 257, 63], [16384]]
)
@pytest.mark.parametrize("num_splits", [None, 1, 3])
def test_decode_vs_reference(G, lens, num_splits):
    from sglang.kernels.ops.attention.sm90_nvfp4_decode import sm90_nvfp4_paged_decode

    torch.manual_seed(2)
    dev, H = "cuda", 2
    B = len(lens)
    num_pages, pt, slots = _ragged(lens, device=dev)
    N = slots.numel()
    key = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    k_scale, v_scale = _global_scale(key), _global_scale(value)
    cache = _write_cache(
        num_pages, H, slots, key, value, k_scale, v_scale
    )  # bytes past each end stay 0xFF
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(B, H * G, D, device=dev, dtype=torch.bfloat16)
    sm_scale = 1.0 / math.sqrt(D)

    out, lse = sm90_nvfp4_paged_decode(
        q,
        cache,
        pt,
        seq_lens,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        num_splits=num_splits,
        return_lse=True,
    )
    ref, ref_lse = _reference(q, cache, pt, seq_lens, k_scale, v_scale, sm_scale)
    assert out.shape == q.shape and lse.shape == (B, H * G)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    for b in range(B):
        err = ((out[b].float() - ref[b]).abs().max() / ref[b].abs().max()).item()
        assert err < 1e-2, f"request {b} (len {lens[b]}): max err {err:.3e}"
    torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=1e-3)


@requires_sm90
@pytest.mark.parametrize("num_splits", [None, 1, 3])
def test_decode_zero_length(num_splits):
    """A zero-length request gets a zero output and LSE -inf (the softmax over no keys), with or without a merge."""
    from sglang.kernels.ops.attention.sm90_nvfp4_decode import sm90_nvfp4_paged_decode

    torch.manual_seed(3)
    dev, H, G = "cuda", 2, 4
    lens = [0, 300, 0]
    num_pages, pt, slots = _ragged(lens, device=dev)
    key = torch.randn(slots.numel(), H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    k_scale, v_scale = _global_scale(key), _global_scale(value)
    cache = _write_cache(num_pages, H, slots, key, value, k_scale, v_scale)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(len(lens), H * G, D, device=dev, dtype=torch.bfloat16)
    out = torch.full_like(q, float("nan"))
    out, lse = sm90_nvfp4_paged_decode(
        q,
        cache,
        pt,
        seq_lens,
        sm_scale=D**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
        num_splits=num_splits,
        out=out,
        return_lse=True,
    )
    ref, ref_lse = _reference(q, cache, pt, seq_lens, k_scale, v_scale, D**-0.5)
    for b in (0, 2):
        assert (out[b] == 0).all() and torch.isneginf(lse[b]).all()
    err = ((out[1].float() - ref[1]).abs().max() / ref[1].abs().max()).item()
    assert err < 1e-2
    torch.testing.assert_close(lse[1], ref_lse[1], atol=2e-3, rtol=1e-3)


@requires_sm90
def test_decode_cuda_graph_replay():
    from sglang.kernels.ops.attention.sm90_nvfp4_decode import sm90_nvfp4_paged_decode

    torch.manual_seed(3)
    dev, H, G = "cuda", 8, 4
    lens = [500, 2000, 64, 1]
    num_pages, pt, slots = _ragged(lens, device=dev)
    key = torch.randn(slots.numel(), H, D, device=dev, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    cache = _write_cache(num_pages, H, slots, key, value, 0.003, 0.003)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(len(lens), H * G, D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)

    def run():
        sm90_nvfp4_paged_decode(
            q,
            cache,
            pt,
            seq_lens,
            sm_scale=sm_scale,
            k_scale=0.003,
            v_scale=0.003,
            num_splits=4,
            out=out,
        )

    run()  # JIT build and warm-up outside capture
    expected = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    seq_lens.copy_(
        torch.tensor([1, 1000, 64, 1], dtype=torch.int32)
    )  # new lengths, same graph
    graph.replay()
    ref, _ = _reference(q, cache, pt, seq_lens, 0.003, 0.003, sm_scale)
    assert ((out.float() - ref).abs().max() / ref.abs().max()).item() < 1e-2


# ---- rejected inputs


@requires_sm90
@pytest.mark.parametrize(
    "case",
    [
        "group_16",
        "fp16_query",
        "head_dim_64",
        "cache_bytes",
        "page_table_int64",
        "cache_misaligned",
        "bad_scale",
    ],
)
def test_decode_rejects_unsupported(case):
    from sglang.kernels.ops.attention.sm90_nvfp4_decode import sm90_nvfp4_paged_decode

    dev, H = "cuda", 2
    G = 16 if case == "group_16" else 4
    d = 64 if case == "head_dim_64" else D
    dtype = torch.float16 if case == "fp16_query" else torch.bfloat16
    q = torch.randn(1, H * G, d, device=dev, dtype=dtype)
    cache = _pool(1, H, dev)
    if case == "cache_bytes":
        cache = cache[..., :8704].contiguous()
    if (
        case == "cache_misaligned"
    ):  # a contiguous view that starts one byte into its storage
        buf = torch.empty(cache.numel() + 16, dtype=torch.uint8, device=dev)
        cache = buf[1 : 1 + cache.numel()].view(cache.shape)
    pt = torch.zeros(
        1,
        1,
        dtype=torch.int64 if case == "page_table_int64" else torch.int32,
        device=dev,
    )
    seq_lens = torch.ones(1, dtype=torch.int32, device=dev)
    k_scale = float("nan") if case == "bad_scale" else 1.0
    with pytest.raises(Exception):
        sm90_nvfp4_paged_decode(
            q, cache, pt, seq_lens, sm_scale=D**-0.5, k_scale=k_scale
        )
        torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
