"""DFlash draft sliding-window verify attention.

``draft_swa_verify_fwd`` reads the new draft K/V in place and splits long
windows across programs. It must match an fp32 torch reference for every tile
shape ``can_handle`` accepts, with and without a window, both on the window
rail (P <= W) and on a full prefix (P > W, where only the last W keys are
split), and must match ``extend_attention_fwd``, the path it replaces.
"""

import unittest

import torch

from sglang.kernels.ops.attention.dflash_draft_swa_verify import (
    can_handle,
    draft_swa_verify_fwd,
)
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

WINDOW, PAGE = 4096, 64
TOL = 2e-2
# (hq, hkv, d, dv, L): G = hq / hkv and R = G * next_pow2(L) span 16..128.
SHAPES = [
    (4, 1, 128, 128, 8),
    (8, 2, 128, 128, 8),
    (2, 1, 64, 64, 16),
    (16, 1, 256, 256, 1),
    (8, 1, 256, 128, 5),
    (16, 2, 128, 128, 16),
    (16, 1, 256, 256, 8),
]
SEQS = [1, 100, WINDOW - 1, WINDOW, WINDOW + 1, 3 * WINDOW + 77]
BATCHES = [
    [4096],
    [90000],
    [100],
    [4100],
    [5000, 64, 4096],
    [9000] * 4,
    [3000, 9000, 4096, 4095, 1, 70000, 4097, 20000],
    [6000] * 16,
]


def _case(seqs, hq, hkv, d, dv, l, window, full_prefix):
    """Strided q/k/v slices of one qkv projection, a KV pool and the prefix
    rail: the last min(seq, W) keys, or every key when ``full_prefix``."""
    bs, t = len(seqs), len(seqs) * l
    qkv = torch.randn(t, hq * d + hkv * (d + dv), device="cuda", dtype=torch.bfloat16)
    q, k, v = qkv.split([hq * d, hkv * d, hkv * dv], dim=-1)
    prefix = [s if full_prefix or window <= 0 else min(s, window) for s in seqs]
    slots = sum(prefix) + 1
    kbuf = torch.randn(slots, hkv, d, device="cuda", dtype=torch.bfloat16)
    vbuf = torch.randn(slots, hkv, dv, device="cuda", dtype=torch.bfloat16)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix, device="cuda"), 0)
    kv_indices = torch.randperm(slots, device="cuda")[: sum(prefix)]
    qo_indptr = torch.arange(0, (bs + 1) * l, l, dtype=torch.int32, device="cuda")
    return dict(
        q=q.view(t, hq, d),
        k=k.view(t, hkv, d),
        v=v.view(t, hkv, dv),
        k_buffer=kbuf,
        v_buffer=vbuf,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
    )


def _torch_ref(c, window, sm_scale):
    """Row l of a request with P prefix keys sees prefix key n iff
    P + l <= n + W and block key j iff j <= l and l <= j + W (index P + j)."""
    q, k, v = c["q"], c["k"], c["v"]
    g = q.shape[1] // k.shape[1]
    out = torch.empty(*q.shape[:2], v.shape[-1], device="cuda")
    qo, kvp = c["qo_indptr"].tolist(), c["kv_indptr"].tolist()
    for b in range(len(qo) - 1):
        loc = c["kv_indices"][kvp[b] : kvp[b + 1]]
        rows = slice(qo[b], qo[b + 1])
        keys = torch.cat([c["k_buffer"][loc], k[rows]]).float()
        vals = torch.cat([c["v_buffer"][loc], v[rows]]).float()
        p, l = loc.numel(), rows.stop - rows.start
        row = torch.arange(l, device="cuda")[:, None]
        col = torch.arange(p + l, device="cuda")[None, :]
        vis = col <= p + row
        if window > 0:
            vis &= p + row <= col + window
        scores = torch.einsum(
            "lhd,nhd->hln", q[rows].float(), keys.repeat_interleave(g, 1)
        )
        probs = (scores * sm_scale).masked_fill(~vis, float("-inf")).softmax(-1)
        out[rows] = torch.einsum("hln,nhd->lhd", probs, vals.repeat_interleave(g, 1))
    return out


def _accepts(c, l, scale=1.0):
    return can_handle(
        c["q"], c["k"], c["v"], c["k_buffer"], c["v_buffer"], c["qo_indptr"], l,
        causal=True, sinks=None, logit_cap=0.0, xai_temperature_len=-1,
        score_mod=None, k_scale=scale, v_scale=scale,
    )  # fmt: skip


def _fused(c, l, window, n_splits=None, k_scale=1.0):
    o = c["q"].new_empty(*c["q"].shape[:2], c["v"].shape[-1])
    draft_swa_verify_fwd(
        c["q"], c["k"], c["v"], o, c["k_buffer"], c["v_buffer"], c["qo_indptr"],
        c["kv_indptr"], c["kv_indices"], l, c["q"].shape[-1] ** -0.5, window,
        n_splits=n_splits, k_scale=k_scale, v_scale=k_scale,
    )  # fmt: skip
    return o.float()


@unittest.skipIf(is_gfx1250_supported(), "the kernel does not serve gfx1250")
class TestDFlashDraftSwaVerify(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)

    def _check(self, out, ref, msg):
        self.assertLess((out - ref).abs().max().item(), TOL, msg)

    def test_matches_torch_reference(self):
        for hq, hkv, d, dv, l in SHAPES:
            for window, full_prefix in ((WINDOW, False), (WINDOW, True), (0, True)):
                msg = (hq, hkv, d, dv, l, window, full_prefix)
                c = _case(SEQS, hq, hkv, d, dv, l, window, full_prefix)
                self.assertTrue(_accepts(c, l), msg)
                ref = _torch_ref(c, window, d**-0.5)
                self._check(_fused(c, l, window), ref, msg)

    def test_full_prefix_split_matches_window_rail(self):
        # P > W: only the last W keys are split, so every split count over the
        # full prefix must give the rail's output.
        seqs = [WINDOW + 1, 2 * WINDOW + 63, 9000, 70000]
        torch.manual_seed(1)
        full = _case(seqs, 4, 1, 128, 128, 8, WINDOW, True)
        ref = _torch_ref(full, WINDOW, 128**-0.5)
        for n_splits in (1, 3, 8, 16, 64):
            self._check(_fused(full, 8, WINDOW, n_splits), ref, n_splits)

    def test_matches_extend_attention(self):
        hq, hkv, d, l = 4, 1, 128, 8
        for seqs in BATCHES:
            c = _case(seqs, hq, hkv, d, d, l, WINDOW, False)
            self.assertTrue(_accepts(c, l))
            ref = torch.empty_like(c["q"])
            extend_attention_fwd(
                c["q"], c["k"].contiguous(), c["v"].contiguous(), ref,
                c["k_buffer"], c["v_buffer"], c["qo_indptr"], c["kv_indptr"],
                c["kv_indices"], None, True, None, l, 1.0, 1.0, d**-0.5,
                sliding_window_size=WINDOW, page_size=PAGE,
            )  # fmt: skip
            out = _fused(c, l, WINDOW)
            self._check(out, ref.float(), seqs[:4])
            for n_splits in (8, 32):
                self._check(_fused(c, l, WINDOW, n_splits), out, (seqs[:4], n_splits))

    def test_window_smaller_than_block(self):
        # W < L: late block rows lose early block keys, as in extend_attention_fwd.
        hq, hkv, d, l = 4, 1, 128, 8
        for window in (1, 4, 7):
            c = _case([1, 5, 100, 4097], hq, hkv, d, d, l, window, False)
            self.assertTrue(_accepts(c, l), window)
            self._check(_fused(c, l, window), _torch_ref(c, window, d**-0.5), window)
            ref = torch.empty_like(c["q"])
            extend_attention_fwd(
                c["q"], c["k"].contiguous(), c["v"].contiguous(), ref,
                c["k_buffer"], c["v_buffer"], c["qo_indptr"], c["kv_indptr"],
                c["kv_indices"], None, True, None, l, 1.0, 1.0, d**-0.5,
                sliding_window_size=window, page_size=PAGE,
            )  # fmt: skip
            self._check(_fused(c, l, window), ref.float(), ("extend", window))

    def test_mla_draft_shape(self):
        hq, d, dv, window = 12, 576, 512, 1024
        torch.manual_seed(2)
        for cache_dtype, scale, l in (
            (torch.bfloat16, 1.0, 8),
            (torch.float8_e4m3fn, 1.0, 8),
            (torch.float8_e4m3fn, 1.25, 8),
            (torch.float8_e4m3fn, 1.0, 1),  # 16 head slots, 12 used
        ):
            for seqs in ([1, 100, 1023, 1024, 1025, 5000], [70000] * 8):
                msg = (cache_dtype, scale, l, seqs[:2])
                c = _mla_case(
                    seqs,
                    hq=hq,
                    d=d,
                    dv=dv,
                    l=l,
                    window=window,
                    cache_dtype=cache_dtype,
                    scale=scale,
                )
                self.assertTrue(_accepts(c, l, scale), msg)
                ref = _torch_ref(_dequantized(c, scale), window, d**-0.5)
                out = _fused(c, l, window, k_scale=scale)
                self._check(out, ref, msg)
                if cache_dtype != torch.bfloat16:
                    continue  # extend_attention_fwd rounds fp8 more loosely
                ext = torch.empty(
                    *c["q"].shape[:2], dv, device="cuda", dtype=torch.bfloat16
                )
                extend_attention_fwd(
                    c["q"], c["k"].contiguous(), c["v"].contiguous(), ext,
                    c["k_buffer"], c["v_buffer"], c["qo_indptr"], c["kv_indptr"],
                    c["kv_indices"], None, True, None, l, scale, scale, d**-0.5,
                    sliding_window_size=window, page_size=PAGE,
                )  # fmt: skip
                self._check(out, ext.float(), ("extend",) + msg)


def _mla_case(seqs, *, hq, d, dv, l, window, cache_dtype, scale):
    bs, t = len(seqs), len(seqs) * l
    qk = torch.randn(t, (hq + 1) * d, device="cuda", dtype=torch.bfloat16)
    q, k = qk.split([hq * d, d], dim=-1)
    k = k.view(t, 1, d)
    prefix = [min(s, window) for s in seqs]
    slots = sum(prefix) + 1
    kbuf = torch.randn(slots, 1, d, device="cuda", dtype=torch.bfloat16)
    if cache_dtype != torch.bfloat16:
        kbuf = (kbuf / scale).to(cache_dtype)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix, device="cuda"), 0)
    return dict(
        q=q.view(t, hq, d),
        k=k,
        v=k[..., :dv],
        k_buffer=kbuf,
        v_buffer=kbuf[..., :dv],
        qo_indptr=torch.arange(0, (bs + 1) * l, l, dtype=torch.int32, device="cuda"),
        kv_indptr=kv_indptr,
        kv_indices=torch.randperm(slots, device="cuda")[: sum(prefix)],
    )


def _dequantized(c, scale):
    if c["k_buffer"].dtype == torch.bfloat16:
        return c
    return dict(
        c,
        k_buffer=c["k_buffer"].float() * scale,
        v_buffer=c["v_buffer"].float() * scale,
    )


if __name__ == "__main__":
    unittest.main()
