"""Muse Spark full-attention FP8 prefill extend on gfx950 (muse_extend_flydsl.muse_extend_attention_fly).

The 64-column waves (cg=2: two 32-column groups per wave sharing every K / V fragment read from LDS, Q^T in LDS) run
each group exactly as one wave of the 32-column kernel (cg=1) runs (same columns, tiles, masks and rescale ballot), so
both must give bitwise-identical output. Checked on peaky data (frequent running-max rescales), page sizes 16..128,
2 and 4 KV heads, request counts 1..5 and lengths off the 16 / 32-token query blocks and 128-key tiles; the grid-size
rule that picks cg; and the output against a float64 reference over the same FP8 bytes.
"""

import importlib.util
import itertools
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

SCALE = 0.125

# (cached, new) per request
CASES = (
    ([0], [1000]),
    ([7], [1]),
    ([0, 5000, 129], [17, 1, 300]),
    ([127, 128], [33, 100]),
    ([0, 1, 255, 256, 1000], [16, 15, 31, 47, 64]),
    ([30001, 3, 6000], [129, 2000, 7]),
)


def _case(ctxs, qlens, hk, page, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq_lens = [c + q for c, q in zip(ctxs, qlens)]
    n = sum(qlens)
    # logits of std ~5 plus a shared offset and a few loud keys: the running max moves often
    q = (torch.randn(n, 8 * hk, 64, generator=g, device="cuda") * 2.5 + 0.5).to(
        torch.float8_e4m3fn
    )
    pages = [(s + page - 1) // page for s in seq_lens]
    npages = sum(pages) + 4
    k = torch.randn(npages, page, hk, 64, generator=g, device="cuda") * 0.5
    loud = torch.rand(npages, page, hk, 1, generator=g, device="cuda") < 0.003
    k = (k + loud * 3.0).to(torch.float8_e4m3fn)
    v = torch.randn(npages, page, hk, 64, generator=g, device="cuda").to(
        torch.float8_e4m3fn
    )
    perm = torch.randperm(npages, generator=g, device="cuda")[: sum(pages)].int()
    bt = torch.zeros(len(qlens), max(pages), dtype=torch.int32, device="cuda")
    for i, (o, p) in enumerate(zip(itertools.accumulate([0] + pages), pages)):
        bt[i, :p] = perm[o : o + p]
    cu = torch.tensor(
        [0] + list(itertools.accumulate(qlens)), dtype=torch.int32, device="cuda"
    )
    sl = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    descs = [
        torch.tensor([d], dtype=torch.float32, device="cuda") for d in (0.05, 0.9, 1.1)
    ]
    return dict(q=q, k=k, v=v, cu=cu, sl=sl, bt=bt, descs=descs, ctxs=ctxs, page=page)


def _run(c, **kw):
    from sglang.kernels.ops.attention.muse_extend_flydsl import (
        muse_extend_attention_fly,
    )

    out = torch.full(c["q"].shape, float("nan"), dtype=torch.bfloat16, device="cuda")
    muse_extend_attention_fly(
        c["q"], c["k"], c["v"], out, c["cu"], c["sl"], c["bt"], *c["descs"], SCALE, **kw
    )  # fmt: skip
    return out


def _reference(c, tokens):
    """float64 causal attention of the given query tokens over the same FP8 bytes."""
    cu = c["cu"].tolist()
    qd, kd, vd = (float(d) for d in c["descs"])
    hk = c["k"].shape[2]
    outs = []
    for tok in tokens:
        s = max(i for i in range(len(cu) - 1) if cu[i] <= tok)
        pos = c["ctxs"][s] + tok - cu[s]
        keys = torch.arange(0, pos + 1, device="cuda")
        pages = c["bt"][s, keys // c["page"]].long()
        kk = c["k"][pages, keys % c["page"]].double() * kd
        vv = c["v"][pages, keys % c["page"]].double() * vd
        qt = c["q"][tok].double().view(hk, 8, 64) * qd
        p = torch.softmax(torch.einsum("hgd,khd->hgk", qt, kk) * SCALE, dim=-1)
        outs.append(torch.einsum("hgk,khd->hgd", p, vv).reshape(8 * hk, 64))
    return torch.stack(outs)


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_gfx95_supported()
    and importlib.util.find_spec("flydsl") is not None,
    "gfx950 with FlyDSL only",
)
class TestMuseExtendFlydslGfx950(CustomTestCase):
    def test_column_groups_bitwise(self):
        for (ctxs, qlens), hk, page in itertools.product(
            CASES, (4, 2), (128, 64, 32, 16)
        ):
            if hk == 2 and page in (32, 16):
                continue
            with self.subTest(ctxs=ctxs, qlens=qlens, hk=hk, page=page):
                c = _case(ctxs, qlens, hk, page)
                ref = _run(c, cg=1)
                self.assertFalse(bool(torch.isnan(ref).any()))
                out = _run(c, cg=2)
                self.assertTrue(
                    torch.equal(out.view(torch.int16), ref.view(torch.int16)),
                    f"cg=2: {int((out.view(torch.int16) != ref.view(torch.int16)).sum())} elements differ",
                )
                self.assertTrue(
                    torch.equal(_run(c).view(torch.int16), ref.view(torch.int16))
                )

    def test_auto_cg(self):
        from sglang.kernels.ops.attention import muse_extend_flydsl as m

        dev = torch.device("cuda")
        cus = m._num_cus(dev)
        # 64-column waves only once their grid (2 workgroups / CU) fills the GPU CG2_MIN_ROUNDS times
        bs, hk = 1, 4
        n_hi = int(m.CG2_MIN_ROUNDS * 2 * cus / hk) * 2 * m.BQ
        self.assertEqual(m._auto_cg(n_hi, bs, hk, dev), 2)
        self.assertEqual(m._auto_cg(n_hi // 3, bs, hk, dev), 1)
        self.assertEqual(m._auto_cg(4611, 2, 4, dev), 1)

    def test_reference(self):
        for ctxs, qlens in CASES[2:]:
            with self.subTest(ctxs=ctxs, qlens=qlens):
                c = _case(ctxs, qlens, 4, 128, seed=1)
                cu = c["cu"].tolist()
                toks = sorted(
                    {t for s in range(len(cu) - 1) for t in (cu[s], cu[s + 1] - 1)}
                )
                ref = _reference(c, toks)
                idx = torch.tensor(toks, device="cuda")
                for cg in (1, 2):
                    out = _run(c, cg=cg)[idx].double()
                    rel = float((out - ref).norm() / ref.norm())
                    self.assertLess(rel, 3e-2, f"cg={cg}")


if __name__ == "__main__":
    unittest.main()
