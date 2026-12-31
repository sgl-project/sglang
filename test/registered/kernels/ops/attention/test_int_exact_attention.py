"""Exactness of the int_exact attention, KV store and RoPE kernels: bit-equal to the same
definition in torch ops, and a query's output independent of its batch and of the
decode / extend path that computes it."""

import unittest

import torch

from sglang.kernels.ops.attention.int_exact_attention import int_exact_paged_attention
from sglang.kernels.ops.attention.int_exact_rope import (
    int_exact_qk_norm_rope,
    int_exact_rope,
    int_exact_rope_torch,
)
from sglang.kernels.ops.kvcache.int_exact_store import int_exact_store_kv
from sglang.kernels.ops.layernorm.int_exact_rmsnorm import int_exact_rmsnorm
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, stage="base-a-jit-kernel-unit", runner_config="amd")

TINY = torch.finfo(torch.float32).tiny
C = 12582912.0


def _div(a, c):
    # torch divides by a Python scalar as a multiply by its reciprocal (not correctly
    # rounded); the kernels divide correctly rounded, so the reference divides by a tensor.
    return torch.div(a, torch.full_like(a, float(c)))


def _codes(x, qmax):
    """Per-row codes in [-qmax, qmax] (as float) and scales of x [..., D], the kernels'
    rounding."""
    x = torch.where(x.abs() < TINY, torch.zeros_like(x), x)
    amax = x.abs().amax(-1)
    s = torch.where(amax > 0, _div(amax, qmax), torch.ones_like(amax)).clamp(min=TINY)
    q = torch.clamp((x / s.unsqueeze(-1) + C) - C, -qmax, qmax)
    return q, s


def _exp(v):
    t = v * 1.4426950408889634
    n = (t + C) - C
    f = t - n
    p = f * 0.0 + 1.525273380405984e-05
    for c in (
        0.00015403530393381606,
        0.0013333558146428443,
        0.009618129107628477,
        0.05550410866482158,
        0.2402265069591007,
        0.6931471805599453,
        1.0,
    ):
        p = p * f + c
    return p * ((n.to(torch.int32) + 127) << 23).view(torch.float32)


def _reference(q, k, v, scale, window):
    """Exact attention of one request: q [T, H, D] are its last T positions, k / v
    [S, KV, D] all its keys (bf16)."""
    T, H, D = q.shape
    S, KV, _ = k.shape
    G = H // KV
    kc, ks = _codes(k.float(), 2047.0)
    v8, vs = _codes(v.float(), 127.0)
    q8, sq = _codes(q.float(), 127.0)
    out = torch.empty(T, H, D, dtype=q.dtype, device=q.device)
    pos_k = torch.arange(S, device=q.device)
    for t in range(T):
        qpos = S - T + t
        vis = pos_k <= qpos
        if window > 0:
            vis = vis & (qpos - pos_k < window)
        for h in range(H):
            kvh = h // G
            s = (kc[:, kvh].double() @ q8[t, h].double()).float()  # exact integer dot
            l = ((s * sq[t, h]) * ks[:, kvh]) * scale
            m = l[vis].max()
            p = torch.where(
                vis, _exp(torch.clamp(l - m, min=-30.0)), torch.zeros_like(l)
            )
            P = (p * 16383.0 + C) - C
            smax = vs[:, kvh][vis].max()
            w = ((p * (vs[:, kvh] / smax)) * 16383.0 + C) - C
            num = (w.double() @ v8[:, kvh].double()).float()
            out[t, h] = ((num * smax) / P.double().sum().float()).to(q.dtype)
    return out


class _Cache:
    def __init__(self, slots, KV, D):
        # Int8 views of a two-byte pool, as the attention backend makes them.
        kb, vb = torch.zeros(2, slots, KV, D, dtype=torch.bfloat16, device="cuda")
        self.k8, self.v8 = kb.view(torch.int8), vb.view(torch.int8)[..., :D]
        self.ks = torch.ones(slots, KV, device="cuda")
        self.vs = torch.ones(slots, KV, device="cuda")


def _store(cache, k, v, loc):
    KV, D = k.shape[1], k.shape[2]
    int_exact_store_kv(
        k.reshape(-1, KV * D),
        v.reshape(-1, KV * D),
        loc,
        cache.k8,
        cache.ks,
        cache.v8,
        cache.vs,
        num_kv_heads=KV,
        head_dim=D,
    )


def _attend(
    cache,
    q_rows,
    req_to_token,
    reqs,
    seq_lens,
    q_lens,
    H,
    KV,
    D,
    scale,
    window,
):
    """q_rows [sum(q_lens), H * D]; reqs, seq_lens, q_lens per request."""
    q_lens_t = torch.tensor(q_lens, dtype=torch.int32, device="cuda")
    q_start = torch.cumsum(q_lens_t, 0, dtype=torch.int32) - q_lens_t
    o = torch.empty_like(q_rows)
    return int_exact_paged_attention(
        q_rows,
        cache.k8,
        cache.v8,
        cache.ks,
        cache.vs,
        o,
        req_to_token,
        torch.tensor(reqs, dtype=torch.int32, device="cuda"),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        q_start,
        q_lens_t,
        max(q_lens),
        num_heads=H,
        num_kv_heads=KV,
        head_dim=D,
        scale=scale,
        window=window,
    )


class TestIntExactAttention(CustomTestCase):
    def _setup(self, H, KV, D, lens):
        torch.manual_seed(0)
        slots = sum(lens) + 8
        cache = _Cache(slots, KV, D)
        req_to_token = torch.zeros(
            len(lens), max(lens), dtype=torch.int32, device="cuda"
        )
        perm = torch.randperm(slots - 1, device="cuda")[: sum(lens)] + 1
        keys, vals, off = [], [], 0
        for r, n in enumerate(lens):
            loc = perm[off : off + n].to(torch.int32)
            off += n
            req_to_token[r, :n] = loc
            k = torch.randn(n, KV, D, device="cuda").bfloat16()
            v = torch.randn(n, KV, D, device="cuda").bfloat16()
            _store(cache, k, v, loc)
            keys.append(k)
            vals.append(v)
        return cache, req_to_token, keys, vals

    def test_matches_reference_decode_and_extend(self):
        for H, KV, D, window in ((8, 2, 64, 0), (4, 4, 128, 0), (8, 2, 64, 24)):
            lens = [37, 130, 5]
            cache, r2t, keys, vals = self._setup(H, KV, D, lens)
            scale = D**-0.5
            for T in (1, 4):  # decode, then the last 4 positions as an extend
                qs = [torch.randn(T, H, D, device="cuda").bfloat16() for _ in lens]
                out = _attend(
                    cache,
                    torch.cat(qs).reshape(-1, H * D),
                    r2t,
                    list(range(len(lens))),
                    lens,
                    [T] * len(lens),
                    H,
                    KV,
                    D,
                    scale,
                    window,
                )
                off = 0
                for r, n in enumerate(lens):
                    ref = _reference(qs[r], keys[r], vals[r], scale, window)
                    got = out[off : off + T].reshape(T, H, D)
                    off += T
                    self.assertTrue(
                        torch.equal(got.view(torch.int16), ref.view(torch.int16)),
                        f"H={H} KV={KV} D={D} window={window} T={T} request={r}",
                    )

    def test_output_does_not_depend_on_batch(self):
        H, KV, D = 16, 4, 128
        lens = [900, 17, 300, 2048]
        cache, r2t, _, _ = self._setup(H, KV, D, lens)
        q = torch.randn(len(lens), H * D, device="cuda").bfloat16()
        batched = _attend(cache, q, r2t, [0, 1, 2, 3], lens, [1] * 4, H, KV, D, 0.1, 0)
        for r in range(len(lens)):
            alone = _attend(
                cache, q[r : r + 1], r2t, [r], [lens[r]], [1], H, KV, D, 0.1, 0
            )
            self.assertTrue(
                torch.equal(
                    alone.view(torch.int16), batched[r : r + 1].view(torch.int16)
                )
            )

    def test_long_prefill_equals_decode(self):
        """Long prefills and decode run differently compiled tiles; every row must agree, on
        every launch. Some prefill tiles compile to wrong sums on gfx950 at this size, mostly
        with peaked scores, where the kernel skips the blocks without weight."""
        T = 4096
        for H, KV, D in ((32, 8, 128), (40, 10, 128), (16, 8, 64)):
            cache, r2t, keys, _ = self._setup(H, KV, D, [T])
            flat = torch.randn(T, H, D, device="cuda")
            # Each query matches one earlier key of its own.
            match = (
                torch.rand(T, H, device="cuda")
                * torch.arange(T, device="cuda")[:, None]
            ).long()
            kv_head = torch.arange(H, device="cuda") // (H // KV)
            peaked = 4 * keys[0][match, kv_head].float() + flat
            rows = torch.arange(0, T, 8, device="cuda")
            n = len(rows)
            for name, q in (("flat", flat), ("peaked", peaked)):
                q = q.bfloat16().view(T, H * D)
                decoded = _attend(
                    cache,
                    q[rows],
                    r2t,
                    [0] * n,
                    (rows + 1).tolist(),
                    [1] * n,
                    H,
                    KV,
                    D,
                    D**-0.5,
                    0,
                )
                for _ in range(3):
                    out = _attend(cache, q, r2t, [0], [T], [T], H, KV, D, D**-0.5, 0)
                    with self.subTest(H=H, KV=KV, D=D, scores=name):
                        self.assertTrue(
                            torch.equal(
                                out[rows].view(torch.int16), decoded.view(torch.int16)
                            )
                        )

    def test_sums_over_many_keys_do_not_overflow(self):
        """Uniform attention over equal values returns the value, at a length whose value
        sum exceeds int32 (16383 * 127 per key: from 1,033 keys on)."""
        H, KV, D, n = 4, 2, 64, 5000
        cache = _Cache(n, KV, D)
        loc = torch.arange(n, dtype=torch.int32, device="cuda")
        k = torch.zeros(n, KV, D, dtype=torch.bfloat16, device="cuda")
        v = torch.full((n, KV, D), 1.5, dtype=torch.bfloat16, device="cuda")
        _store(cache, k, v, loc)
        for T in (1, 40):  # decode and extend
            q = torch.ones(T, H * D, dtype=torch.bfloat16, device="cuda")
            out = _attend(cache, q, loc[None], [0], [n], [T], H, KV, D, 0.1, 0)
            self.assertTrue(torch.equal(out, torch.full_like(out, 1.5)))


class TestIntExactRope(CustomTestCase):
    def test_kernel_matches_torch_definition(self):
        torch.manual_seed(0)
        for hs, rd, neox in ((128, 128, True), (128, 64, True), (64, 64, False)):
            n, hq, hk = 33, 8, 2
            table = torch.randn(4096, rd, device="cuda")
            pos = torch.randint(0, 4096, (n,), device="cuda")
            q = torch.randn(n, hq * hs, device="cuda").bfloat16()
            k = torch.randn(n, hk * hs, device="cuda").bfloat16()
            q[0, 0] = -0.0
            shape = dict(head_size=hs, rotary_dim=rd, is_neox_style=neox)
            qy, ky = int_exact_rope(pos, q, k, table, **shape)
            qr, kr = int_exact_rope_torch(pos, q, k, table, **shape)
            self.assertTrue(torch.equal(qy.view(torch.int16), qr.view(torch.int16)))
            self.assertTrue(torch.equal(ky.view(torch.int16), kr.view(torch.int16)))

    def test_qk_norm_rope_equals_norm_then_rope(self):
        torch.manual_seed(0)
        n, nh, d = 21, 8, 128
        x = torch.randn(n, nh * d, device="cuda").bfloat16()
        w = (torch.rand(d, device="cuda") + 0.5).bfloat16()
        table = torch.randn(1024, d, device="cuda")
        pos = torch.randint(0, 1024, (n,), device="cuda")
        fused = int_exact_qk_norm_rope(x, w, 1e-6, table, pos, d)
        normed = int_exact_rmsnorm(x.view(n * nh, d), w, 1e-6)[0].view(n, nh * d)
        apart, _ = int_exact_rope_torch(
            pos,
            normed,
            normed[:, :d],
            table,
            head_size=d,
            rotary_dim=d,
            is_neox_style=True,
        )
        self.assertTrue(torch.equal(fused.view(torch.int16), apart.view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
