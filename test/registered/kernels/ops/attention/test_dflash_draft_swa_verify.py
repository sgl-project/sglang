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


def _torch_ref(c, window, sm_scale, causal=True):
    """Apply the window and optional causal mask to absolute positions."""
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
        distance = p + row - col
        vis = torch.ones_like(distance, dtype=torch.bool)
        if causal:
            vis &= distance >= 0
        if window > 0:
            vis &= distance.abs() <= window
        scores = torch.einsum(
            "lhd,nhd->hln", q[rows].float(), keys.repeat_interleave(g, 1)
        )
        probs = (scores * sm_scale).masked_fill(~vis, float("-inf")).softmax(-1)
        out[rows] = torch.einsum("hln,nhd->lhd", probs, vals.repeat_interleave(g, 1))
    return out


def _accepts(c, l):
    return can_handle(
        c["q"], c["k"], c["v"], c["k_buffer"], c["v_buffer"], c["qo_indptr"], l,
        sinks=None, logit_cap=0.0, xai_temperature_len=-1,
        score_mod=None,
    )  # fmt: skip


def _fused(c, l, window, n_splits=None, causal=True):
    o = c["q"].new_empty(*c["q"].shape[:2], c["v"].shape[-1])
    draft_swa_verify_fwd(
        c["q"], c["k"], c["v"], o, c["k_buffer"], c["v_buffer"], c["qo_indptr"],
        c["kv_indptr"], c["kv_indices"], l, c["q"].shape[-1] ** -0.5, window,
        n_splits=n_splits, causal=causal,
    )  # fmt: skip
    return o.float()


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

    def test_bidirectional_draft(self):
        # Glimmer 1.5 assistant, including a window shorter than the draft block.
        for window, full_prefix in ((2047, False), (4, True), (0, True)):
            c = _case([1, 2047, 2050], 32, 8, 128, 128, 16, window, full_prefix)
            self.assertTrue(_accepts(c, 16))
            ref = _torch_ref(c, window, 128**-0.5, causal=False)
            self._check(_fused(c, 16, window, causal=False), ref, window)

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


if __name__ == "__main__":
    unittest.main()
