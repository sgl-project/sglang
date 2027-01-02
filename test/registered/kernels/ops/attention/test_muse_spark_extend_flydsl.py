"""The Muse Spark FP8 prefill extend on gfx950: the FlyDSL kernel's sliding-window variant against the Gluon window
kernel it replaces and a float64 reference (also with the pages below the window freed and their table entries
pointing at a page of NaN bytes), the eager precompile against the variants a launch selects, and the backend's
precompile gate (no FlyDSL compile for a page size or KV dtype the runtime check rejects).

The FlyDSL and Gluon kernels round P to FP8 at different points, so neither is bitwise the other: both are held to
the reference with the same bound, and the FlyDSL error to at most 1.25x Gluon's."""

import importlib.util
import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

HK, PAGE, SCALE, WINDOW = 4, 128, 0.125, 2047


def _case(ctxs, qlens, seed=0, page=PAGE):
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq_lens_l = [c + q for c, q in zip(ctxs, qlens)]
    n = sum(qlens)
    # logits of std ~2 with unit descales
    q = (torch.randn(n, 8 * HK, 64, generator=g, device="cuda") * 4.0).to(
        torch.float8_e4m3fn
    )
    pages = [(s + page - 1) // page for s in seq_lens_l]
    npages = sum(pages) + 8
    k = (torch.randn(npages, page, HK, 64, generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    v = (torch.randn(npages, page, HK, 64, generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    # page 0 is never a sequence's page
    perm = (
        torch.randperm(npages - 1, generator=g, device="cuda")[: sum(pages)].int() + 1
    )
    bt = torch.zeros(len(qlens), max(pages), dtype=torch.int32, device="cuda")
    for i, (o, p) in enumerate(zip(itertools.accumulate([0] + pages), pages)):
        bt[i, :p] = perm[o : o + p]
    return dict(
        q=q,
        k=k,
        v=v,
        bt=bt,
        cu=torch.tensor(
            [0] + list(itertools.accumulate(qlens)), dtype=torch.int32, device="cuda"
        ),
        seq_lens=torch.tensor(seq_lens_l, dtype=torch.int32, device="cuda"),
        ctxs=ctxs,
        qlens=qlens,
        page=page,
    )


def _run(fn, c, window):
    out = torch.empty(c["q"].shape, dtype=torch.bfloat16, device="cuda")
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    fn(c["q"], c["k"], c["v"], out, c["cu"], c["seq_lens"], c["bt"], one, one, one, SCALE, window=window)  # fmt: skip
    return out


def _tokens(c):
    """Every sequence's first and last query token, the tokens next to the window edge, and 24 random ones."""
    g = torch.Generator().manual_seed(1)
    cu = c["cu"].tolist()
    toks = set(torch.randint(0, cu[-1], (24,), generator=g).tolist())
    for s in range(len(cu) - 1):
        toks.update({cu[s], cu[s + 1] - 1, min(cu[s] + WINDOW, cu[s + 1] - 1)})
    return sorted(toks)


def _reference(c, tokens, window):
    """float64 attention of the given query tokens over the same FP8 bytes: [len(tokens), 8 * HK, 64]."""
    cu = c["cu"].tolist()
    outs = []
    for tok in tokens:
        s = max(i for i in range(len(cu) - 1) if cu[i] <= tok)
        pos = c["ctxs"][s] + tok - cu[s]
        lo = max(pos - window + 1, 0) if window else 0
        keys = torch.arange(lo, pos + 1, device="cuda")
        pages = c["bt"][s, keys // c["page"]].long()
        kk = c["k"][pages, keys % c["page"]].double()
        vv = c["v"][pages, keys % c["page"]].double()
        qt = c["q"][tok].double().view(HK, 8, 64)
        p = torch.softmax(torch.einsum("hgd,khd->hgk", qt, kk) * SCALE, dim=-1)
        outs.append(torch.einsum("hgk,khd->hgd", p, vv).reshape(8 * HK, 64))
    return torch.stack(outs)


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_gfx95_supported()
    and importlib.util.find_spec("flydsl") is not None,
    "gfx950 with FlyDSL only",
)
class TestMuseExtendFlydsl(CustomTestCase):
    def test_window_matches_gluon_and_reference(self):
        from sglang.kernels.ops.attention.muse_extend_flydsl import (
            muse_extend_attention_fly as fly,
        )
        from sglang.kernels.ops.attention.muse_extend_gluon import muse_extend_attention

        # (cached, new) per sequence: no prefix, a prefix past the window, sequences shorter than the window and
        # new-token counts off the 16-token query blocks / 128-key tiles
        for ctxs, qlens in (
            ([0], [4096]),
            ([6000, 0, 130], [3000, 37, 2100]),
            ([200, 9000], [1, 515]),
        ):
            with self.subTest(ctxs=ctxs, qlens=qlens):
                c = _case(ctxs, qlens)
                out_fly = _run(fly, c, WINDOW)
                out_gluon = _run(muse_extend_attention, c, WINDOW)
                self.assertFalse(bool(torch.isnan(out_fly).any()))
                toks = _tokens(c)
                ref = _reference(c, toks, WINDOW)
                idx = torch.tensor(toks, device="cuda")
                err_fly = float((out_fly[idx].double() - ref).abs().max())
                err_gluon = float((out_gluon[idx].double() - ref).abs().max())
                self.assertLessEqual(err_fly, max(1.25 * err_gluon, 2e-3))
                torch.testing.assert_close(
                    out_fly, _run(fly, c, WINDOW), rtol=0, atol=0
                )

    def test_window_skips_freed_pages(self):
        # the pages wholly below every query's window are freed: their table entries are 0 and page 0 holds FP8
        # NaN bytes (K 0x7f, V 0xff); no NaN may reach the output (P = 0 times a NaN V is NaN)
        from sglang.kernels.ops.attention.muse_extend_flydsl import (
            muse_extend_attention_fly as fly,
        )
        from sglang.kernels.ops.attention.muse_extend_gluon import muse_extend_attention

        for page in (16, 128):
            for ctxs, qlens in (([6000], [3000]), ([9000, 2100], [515, 300])):
                with self.subTest(page=page, ctxs=ctxs, qlens=qlens):
                    c = _case(ctxs, qlens, page=page)
                    c["k"][0].view(torch.uint8).fill_(0x7F)
                    c["v"][0].view(torch.uint8).fill_(0xFF)
                    for s, ctx in enumerate(ctxs):
                        c["bt"][s, : max(ctx - WINDOW + 1, 0) // page] = 0
                    out_fly = _run(fly, c, WINDOW)
                    self.assertFalse(bool(torch.isnan(out_fly).any()))
                    out_gluon = _run(muse_extend_attention, c, WINDOW)
                    toks = _tokens(c)
                    ref = _reference(c, toks, WINDOW)
                    idx = torch.tensor(toks, device="cuda")
                    err_fly = float((out_fly[idx].double() - ref).abs().max())
                    err_gluon = float((out_gluon[idx].double() - ref).abs().max())
                    self.assertLessEqual(err_fly, max(1.25 * err_gluon, 2e-3))

    def test_precompile_covers_runtime_variants(self):
        # a launch after the precompile must not compile: the dummy launches select the variants that batches of
        # up to max_bs sequences do (cache strides, batch-size class, scale, window)
        from sglang.kernels.ops.attention import muse_extend_flydsl as mod

        mod.precompile_muse_extend_variants(
            page=PAGE,
            variants=[(HK, SCALE, 0), (HK, SCALE, WINDOW)],
            max_bs=3,
            device=torch.device("cuda"),
        )
        misses = mod._launcher.cache_info().misses
        for ctxs, qlens in (([300], [700]), ([0, 2500, 20], [64, 900, 1])):
            c = _case(ctxs, qlens)
            for window in (0, WINDOW):
                _run(mod.muse_extend_attention_fly, c, window)
        self.assertEqual(mod._launcher.cache_info().misses, misses)


@unittest.skipUnless(
    importlib.util.find_spec("aiter") is not None, "the aiter backend needs aiter"
)
class TestMuseExtendPrecompileGate(CustomTestCase):
    def _precompiled(self, page_size, kv_cache_dtype, *, tlx=False, swa_fly=True):
        """The variants AiterAttnBackend._precompile_muse_extend hands the FlyDSL precompile for a model of one full
        and one sliding Muse Spark layer at a TP4 rank's shapes, or None when it compiles nothing."""
        from sglang.srt.layers.attention import aiter_backend
        from sglang.srt.layers.radix_attention import RadixAttention

        model = torch.nn.ModuleList(
            RadixAttention(8 * HK, 64, SCALE, HK, layer_id=i, sliding_window_size=w)
            for i, w in enumerate((-1, WINDOW))
        )
        backend = SimpleNamespace(
            page_size=page_size,
            kv_cache_dtype=kv_cache_dtype,
            muse_extend_tlx=tlx,
            muse_extend_swa_fly=swa_fly,
            device=torch.device("cpu"),
        )
        calls = []
        with mock.patch.object(
            aiter_backend,
            "precompile_muse_extend_variants",
            lambda **kw: calls.append(kw["variants"]),
        ):
            aiter_backend.AiterAttnBackend._precompile_muse_extend(
                backend, model, max_bs=8
            )
        return calls[0] if calls else None

    def test_precompile_only_what_runtime_routes(self):
        self.assertEqual(
            self._precompiled(128, torch.float8_e4m3fn),
            [(HK, SCALE, 0), (HK, SCALE, WINDOW)],
        )
        self.assertEqual(
            self._precompiled(128, torch.float8_e4m3fn, tlx=True),
            [(HK, SCALE, WINDOW)],
        )
        self.assertEqual(
            self._precompiled(128, torch.float8_e4m3fn, swa_fly=False),
            [(HK, SCALE, 0)],
        )
        self.assertIsNone(
            self._precompiled(128, torch.float8_e4m3fn, tlx=True, swa_fly=False)
        )
        for page_size, kv_cache_dtype in (
            (256, torch.float8_e4m3fn),
            (1, torch.float8_e4m3fn),
            (128, torch.bfloat16),
        ):
            with self.subTest(page_size=page_size, kv_cache_dtype=kv_cache_dtype):
                self.assertIsNone(self._precompiled(page_size, kv_cache_dtype))


if __name__ == "__main__":
    unittest.main()
