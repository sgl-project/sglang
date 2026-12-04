"""MiniMax-M3.1 extend sparse attention on gfx950: the route onto AITER's FlyDSL NVFP4 sparse prefill kernel
(aiter.ops.flydsl.sparse_pa_nvfp4_prefill, SGLANG_PREFILL_ATTN_AMD_KERNELS) against the Gluon route it replaces
and a float64 reference, at served extend shapes (1k-16k new tokens over 32k-200k context, and a mixed
four-request extend over 20k-400k).

Without a GPU: the switch is typed and off by default (garbage raises ValueError).
On gfx950 with flydsl >= 0.5 and an AITER that has sparse_pa_nvfp4_prefill (skipped with the reason when
either is missing, since the route is then inert and the Gluon path runs): the route calls AITER's kernel, the
page repack against the kernel's documented page layout (every code and scale, computed independently in
torch), the repack of only the selected pages against the repack of every page, the attention against the
Gluon route and a float64 reference, a negative control (wrong V scales must fall below the SNR floor), q 16x
larger with K/V scales over most of the e4m3 range staying finite and no worse than the Gluon route, the served
entry point minimax_sparse_prefill taking the route and falling back to the Gluon route past the scratch cap or
when the scratch is out of device memory, the switch off, an empty or mismatched batch or a scratch limit
exceeded falling back (None / not eligible), a garbage-filled scratch giving the same output bit for bit over
repeated runs, the per-forward metadata following a change of the requests' lengths, a second stream getting
its own scratch and metadata with the same output, and reset_state() giving them back."""

import math
import os
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE, ROW_MAIN, ROW_IDX = 128, 18432, 9216
HQ, D, TOPK, INIT, LOCAL = (
    16,
    128,
    16,
    0,
    1,
)  # per TP4 rank: 16 q heads, 1 KV head, 1 index head
SM = D**-0.5

# (name, [(prefix tokens, new tokens), ...])
CASES = [
    ("n1k_p32k", [(32768, 1024)]),
    ("n1k_p200k", [(200704, 1024)]),
    ("n4k_p32k", [(32768, 4096)]),
    ("n16k_p200k", [(200704, 16384)]),  # the largest chunk of the kernel table
    ("mixed_4req", [(20000, 1500), (61000, 1400), (150300, 1300), (400100, 1200)]),
]


def _gfx950():
    return (
        torch.version.hip
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


def _missing_deps():
    """Why the route cannot run here, or None when flydsl >= 0.5 and AITER's
    sparse_pa_nvfp4_prefill are importable."""
    try:
        import flydsl
        from packaging.version import Version

        ver = Version(Version(flydsl.__version__).base_version)
    except (ImportError, AttributeError, ValueError) as e:
        return f"flydsl not importable: {e!r}"
    if ver < Version("0.5.0"):
        return f"flydsl {ver} < 0.5.0"
    try:
        from aiter.ops.flydsl import sparse_pa_nvfp4_prefill  # noqa: F401
    except (ImportError, AttributeError) as e:
        return f"this AITER has no sparse_pa_nvfp4_prefill: {e!r}"
    return None


# e2m1 code -> value (sign bit 3)
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1 = _E2M1 + [-x for x in _E2M1]


def _e2m1_to_float(codes):
    return torch.tensor(_E2M1, dtype=torch.float32, device=codes.device)[codes.long()]


def _kernel_page(k_pay, k_sc, v_pay, v_sc):
    """One page in the layout of aiter/ops/flydsl/kernels/sparse_pa_nvfp4_common.py, from the pool's
    token-major rows (codes [128, 64], scales [128, 8]); written from the documented formulas."""
    dev = k_pay.device
    out = torch.zeros(ROW_MAIN, dtype=torch.uint8, device=dev)
    t = torch.arange(PAGE, device=dev)[:, None]
    j = torch.arange(D // 16, device=dev)[None, :]
    r = t % 32
    n = 4 * (r // 8) + r % 4
    out[: PAGE * D // 2] = k_pay.reshape(-1)  # K data t * 64 + d // 2
    k_sc_off = ((((t // 32) * 4 + j // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + j % 2
    out[8192 + k_sc_off.reshape(-1)] = k_sc.reshape(-1)
    d = torch.arange(D, device=dev)
    code = (v_pay[:, d // 2].long() >> (4 * (d % 2))) & 0xF  # [t, d]
    v_off = ((t // 8) * 128 + d[None, :]) * 4 + (t % 8) // 2  # nibble t % 2
    v = torch.zeros(PAGE * D // 2, dtype=torch.int32, device=dev)
    v.index_put_(
        (v_off[0::2].reshape(-1),), code[0::2].reshape(-1).int(), accumulate=True
    )
    v.index_put_(
        (v_off[1::2].reshape(-1),), (code[1::2].reshape(-1).int() << 4), accumulate=True
    )
    out[9216 : 9216 + 8192] = v.to(torch.uint8)
    out[9216 + 8192 + (j * 128 + t).reshape(-1)] = v_sc.reshape(-1)
    return out


def _cdiv(a, b):
    return -(-a // b)


def _rand_rows(n_pages, row_bytes, scale_offsets, gen, exp_range=(-4, 0)):
    rows = torch.randint(0, 256, (n_pages, row_bytes), generator=gen, dtype=torch.uint8)
    lo, hi = exp_range
    for off in scale_offsets:  # e4m3 block scales 2^U(lo, hi)
        e = torch.rand((n_pages, 1024), generator=gen) * (hi - lo) + lo
        rows[:, off : off + 1024] = (
            torch.exp2(e).to(torch.float8_e4m3fn).view(torch.uint8)
        )
    return rows


def _snr_db(a, ref):
    d = a.double() - ref.double()
    return 10 * math.log10(
        float((ref.double() ** 2).sum()) / max(float((d**2).sum()), 1e-300)
    )


class TestSwitch(CustomTestCase):
    """No GPU needed."""

    def test_typed_and_off_by_default(self):
        self.assertFalse(envs.SGLANG_PREFILL_ATTN_AMD_KERNELS.default)
        with patch.dict(os.environ, {"SGLANG_PREFILL_ATTN_AMD_KERNELS": "maybe"}):
            with self.assertRaises(ValueError):
                envs.SGLANG_PREFILL_ATTN_AMD_KERNELS.get()


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMiniMaxM3ExtendSparseAttention(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        missing = _missing_deps()
        if missing:
            raise unittest.SkipTest(
                f"needs flydsl >= 0.5 and AITER's sparse_pa_nvfp4_prefill ({missing}); "
                "without them the route is inert"
            )
        from sglang.srt.layers.attention.minimax_sparse_ops import flydsl_prefill

        flydsl_prefill.prefill_attn_kernel.cache_clear()
        cls.envs = [
            envs.SGLANG_USE_AITER.override(True),
            envs.SGLANG_PREFILL_ATTN_AMD_KERNELS.override(True),
        ]
        for e in cls.envs:
            e.__enter__()
        if flydsl_prefill.prefill_attn_kernel() is None:
            for e in reversed(cls.envs):
                e.__exit__(None, None, None)
            raise AssertionError(
                "flydsl >= 0.5 and AITER's sparse_pa_nvfp4_prefill are importable but the route "
                "stayed off (see the warning)"
            )
        cls.fp = flydsl_prefill
        cls.dev = torch.device("cuda", 0)

    @classmethod
    def tearDownClass(cls):
        for e in reversed(cls.envs):
            e.__exit__(None, None, None)
        cls.fp.prefill_attn_kernel.cache_clear()

    def _build(self, reqs, seed=0, q_mag=1.0, kv_exp_range=(-4, 0)):
        from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

        dev = self.dev
        gen = torch.Generator().manual_seed(seed)
        seq = [p + n for p, n in reqs]
        pages_needed = sum(_cdiv(s, PAGE) for s in seq)
        n_pages = pages_needed + 64
        main = _rand_rows(n_pages, ROW_MAIN, (8192, 17408), gen, kv_exp_range).to(dev)
        idx = _rand_rows(n_pages, ROW_IDX, (8192,), gen).to(dev)
        k = Nvfp4Cache(
            payload=main[:, 0:8192].view(n_pages, 1, PAGE, 64),
            scales=main[:, 8192:9216].view(n_pages, 1, PAGE, 8),
        )
        v = Nvfp4Cache(
            payload=main[:, 9216:17408].view(n_pages, 1, PAGE, 64),
            scales=main[:, 17408:18432].view(n_pages, 1, PAGE, 8),
        )
        ik = Nvfp4Cache(
            payload=idx[:, 0:8192].view(n_pages, PAGE, 64),
            scales=idx[:, 8192:9216].view(n_pages, PAGE, 8),
        )
        perm = (
            torch.randperm(n_pages - 1, generator=gen)[:pages_needed] + 1
        )  # page 0 = padding
        r2t = torch.zeros(
            len(reqs) + 1, _cdiv(max(seq), PAGE) * PAGE + PAGE, dtype=torch.int32
        )
        o = 0
        for r, s in enumerate(seq):
            np_ = _cdiv(s, PAGE)
            pg = perm[o : o + np_]
            o += np_
            r2t[r + 1, : np_ * PAGE] = (
                (pg[:, None] * PAGE + torch.arange(PAGE)[None, :]).reshape(-1).int()
            )
        q_lens = [n for _, n in reqs]
        total = sum(q_lens)
        cu = torch.tensor(
            [0] + torch.tensor(q_lens).cumsum(0).tolist(), dtype=torch.int32, device=dev
        )
        return dict(
            k=k,
            v=v,
            ik=ik,
            r2t=r2t.to(dev),
            pool_idx=torch.arange(1, len(reqs) + 1, dtype=torch.int64, device=dev),
            cu=cu,
            seq_lens=torch.tensor(seq, dtype=torch.int32, device=dev),
            prefix=torch.tensor([p for p, _ in reqs], dtype=torch.int32, device=dev),
            seq_cpu=torch.tensor(seq, dtype=torch.int32),
            q_lens=q_lens,
            total=total,
            max_q=max(q_lens),
            max_k=max(seq),
            q=(torch.randn(total, HQ, D, generator=gen) * q_mag)
            .to(torch.bfloat16)
            .to(dev),
            iq=torch.randn(total, 1, D, generator=gen).to(torch.bfloat16).to(dev),
        )

    def _topk(self, inp):
        from sglang.kernels.ops.attention.minimax_sparse.prefill.index_topk_gfx950 import (
            fused_index_topk,
        )

        return fused_index_topk(
            inp["iq"],
            inp["ik"],
            inp["r2t"],
            inp["pool_idx"],
            inp["cu"],
            inp["prefix"],
            inp["max_q"],
            inp["max_k"],
            TOPK,
            INIT,
            LOCAL,
            PAGE,
        )

    def _served(self, inp, topk):
        from sglang.kernels.ops.attention.minimax_sparse.prefill.gluon_prefill import (
            gluon_sparse_prefill,
        )

        return gluon_sparse_prefill(
            q=inp["q"],
            k_cache=inp["k"],
            v_cache=inp["v"],
            topk_idx=topk,
            req_to_token=inp["r2t"],
            req_pool_indices=inp["pool_idx"],
            cu_seqlens=inp["cu"],
            seq_lens=inp["seq_lens"],
            prefix_lens=inp["prefix"],
            seq_lens_cpu=inp["seq_cpu"],
            block_size_k=PAGE,
            sm_scale=SM,
            q_lens_cpu=inp["q_lens"],
        )

    def _route(self, inp, topk, **kw):
        return self.fp.flydsl_sparse_prefill(
            inp["q"],
            inp["k"],
            inp["v"],
            topk,
            inp["r2t"],
            inp["pool_idx"],
            inp["cu"],
            inp["prefix"],
            inp["seq_cpu"],
            inp["q_lens"],
            sm_scale=SM,
            **kw,
        )

    def _dispatch(self, inp, topk):
        """The served entry point, minimax_sparse_prefill, with the index top-k given."""
        from sglang.srt.layers.attention.minimax_sparse_ops import minimax_sparse

        with (
            patch.object(minimax_sparse, "_use_aiter_gfx95", True),
            envs.SGLANG_OPT_USE_MINIMAX_GLUON_PREFILL.override(True),
        ):
            _, out = minimax_sparse.minimax_sparse_prefill(
                inp["q"], inp["k"], inp["v"], None, inp["iq"], None, None, None,
                inp["r2t"], inp["pool_idx"], inp["cu"], inp["seq_lens"], inp["prefix"],
                inp["max_q"], inp["max_k"], 1, PAGE, TOPK, INIT, LOCAL, sm_scale=SM,
                disable_index_value=True, seqlens_cpu=inp["q_lens"], cached_topk_idx=topk,
                page_size=PAGE, seq_lens_cpu=inp["seq_cpu"],
            )  # fmt: skip
        return out

    def _reference_rows(self, inp, topk, rows):
        def dequant(pay, sc):
            codes = torch.stack(
                [_e2m1_to_float(pay & 0xF), _e2m1_to_float(pay >> 4)], -1
            )
            codes = codes.reshape(*pay.shape[:-1], D)
            s = sc.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
            return (codes * s).double()

        cu = inp["cu"].tolist()
        out = torch.empty(len(rows), HQ, D, dtype=torch.float64, device=self.dev)
        for n, t in enumerate(rows):
            r = max(i for i in range(len(cu) - 1) if cu[i] <= t)
            pos = int(inp["prefix"][r]) + t - cu[r]
            blks = [int(b) for b in topk[0, t].tolist() if b >= 0]
            bt = torch.tensor(blks, device=self.dev)
            pages = inp["r2t"][inp["pool_idx"][r], bt * PAGE].long() // PAGE
            kk = dequant(inp["k"].payload[pages, 0], inp["k"].scales[pages, 0]).reshape(
                -1, D
            )
            vv = dequant(inp["v"].payload[pages, 0], inp["v"].scales[pages, 0]).reshape(
                -1, D
            )
            kpos = (bt[:, None] * PAGE + torch.arange(PAGE, device=self.dev)).reshape(
                -1
            )
            s = (inp["q"][t].double() @ kk.T) * SM
            s = s.masked_fill((kpos > pos)[None, :], float("-inf"))
            out[n] = torch.softmax(s, -1) @ vv
        return out

    def test_route_calls_aiters_kernel(self):
        from aiter.ops.flydsl import sparse_pa_nvfp4_prefill

        self.assertIs(self.fp.prefill_attn_kernel(), sparse_pa_nvfp4_prefill)

    def test_repack_is_exact(self):
        inp = self._build([(20000, 1500), (61000, 1400)], seed=5)
        self.fp.reset_state()
        meta = self.fp._get_meta(
            inp["cu"], inp["prefix"], inp["q_lens"], inp["seq_cpu"].tolist()
        )
        out = self.fp.repack_pages(
            inp["k"], inp["v"], meta, inp["r2t"], inp["pool_idx"], None
        )
        src = (
            inp["r2t"][
                inp["pool_idx"][meta.page_req.long()], meta.page_pos.long() * PAGE
            ].long()
            // PAGE
        )
        g = torch.Generator().manual_seed(0)
        pages = sorted(
            {
                0,
                meta.total_pages - 1,
                *torch.randint(0, meta.total_pages, (30,), generator=g).tolist(),
            }
        )
        for p in pages:
            s = int(src[p])
            want = _kernel_page(
                inp["k"].payload[s, 0], inp["k"].scales[s, 0],
                inp["v"].payload[s, 0], inp["v"].scales[s, 0],
            )  # fmt: skip
            self.assertTrue(torch.equal(out[p].reshape(-1), want), p)

    def test_attention_matches_gluon_route_and_reference(self):
        for name, reqs in CASES:
            with self.subTest(case=name):
                self.fp.reset_state()
                inp = self._build(reqs, seed=len(name))
                topk = self._topk(inp)
                served = self._served(inp, topk)
                new = self._route(inp, topk)
                torch.cuda.synchronize()
                self.assertFalse(bool(torch.isnan(new).any()))
                total = inp["total"]
                g = torch.Generator().manual_seed(1)
                rows = sorted(
                    {
                        0,
                        total - 1,
                        *torch.randint(0, total, (46,), generator=g).tolist(),
                    }
                )
                ref = self._reference_rows(inp, topk, rows)
                snr_new = _snr_db(new[rows], ref)
                snr_old = _snr_db(served[rows], ref)
                self.assertGreater(
                    snr_new, 45.0, f"new route SNR {snr_new:.1f} dB vs float64"
                )
                self.assertGreater(
                    snr_new,
                    snr_old - 3.0,
                    f"new {snr_new:.1f} dB, Gluon {snr_old:.1f} dB",
                )
                self.assertLess(float((new[rows].double() - ref).abs().max()), 0.05)
                self.assertGreater(_snr_db(new, served), 45.0)

    def test_large_q_and_full_range_kv_scales_stay_finite(self):
        # fp16 compute has a smaller range than the Gluon route's bf16: q 16x larger and K/V
        # block scales over most of the e4m3 range (2^-6 to 2^8) must stay finite and no worse
        # than the Gluon route against the float64 reference
        inp = self._build([(61000, 1400)], seed=11, q_mag=16.0, kv_exp_range=(-6, 8))
        self.fp.reset_state()
        topk = self._topk(inp)
        served = self._served(inp, topk)
        new = self._route(inp, topk)
        torch.cuda.synchronize()
        self.assertTrue(bool(torch.isfinite(new).all()))
        rows = [0, 1, 350, 700, 1050, 1399]
        ref = self._reference_rows(inp, topk, rows)
        snr_new = _snr_db(new[rows], ref)
        snr_old = _snr_db(served[rows], ref)
        self.assertGreater(
            snr_new, snr_old - 3.0, f"new {snr_new:.1f} dB, Gluon {snr_old:.1f} dB"
        )

    def test_dispatcher_takes_the_route_and_falls_back_past_the_cap(self):
        # minimax_sparse_prefill: the route's output when eligible, and the Gluon route's
        # output when flydsl_sparse_prefill returns None past the scratch cap
        inp = self._build([(32768, 1024)], seed=10)
        self.fp.reset_state()
        topk = self._topk(inp)
        direct = self._route(inp, topk)
        routed = self._dispatch(inp, topk)
        with patch.object(self.fp, "_MAX_SCRATCH_BYTES", 1 << 20):
            fell_back = self._dispatch(inp, topk)
        served = self._served(inp, topk)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(routed.view(torch.int16), direct.view(torch.int16)))
        self.assertTrue(
            torch.equal(fell_back.view(torch.int16), served.view(torch.int16))
        )

    def test_selected_pages_only_matches_every_page(self):
        inp = self._build([(61000, 1400)], seed=9)
        self.fp.reset_state()
        topk = self._topk(inp)
        all_pages = self._route(inp, topk, selected_only=False)
        selected = self._route(inp, topk, selected_only=True)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(all_pages.view(torch.int16), selected.view(torch.int16))
        )

    def test_flags_stay_inside_each_requests_pages(self):
        # topk ids at and past a request's last page must not flag a neighbour's page
        inp = self._build([(1000, 200), (3000, 100)], seed=4)
        self.fp.reset_state()
        meta = self.fp._get_meta(
            inp["cu"], inp["prefix"], inp["q_lens"], inp["seq_cpu"].tolist()
        )
        total = inp["total"]
        topk = torch.full((1, total, TOPK), -1, dtype=torch.int32, device=self.dev)
        first_span = meta.pages_per_req[0]
        topk[0, :200, 0] = first_span - 1  # last page of request 0
        topk[0, :200, 1] = (
            first_span  # one past request 0: must be dropped, not flag request 1's page 0
        )
        flags = self.fp.selected_page_flags(topk, meta)
        torch.cuda.synchronize()
        self.assertEqual(int(flags[first_span - 1]), 1)
        self.assertEqual(int(flags[first_span]), 0)
        self.assertEqual(int(flags.sum()), 1)

    def test_negative_control_wrong_v_scales_fail_the_floor(self):
        inp = self._build([(32768, 1024)], seed=2)
        self.fp.reset_state()
        topk = self._topk(inp)
        rows = [0, 100, 511, 1023]
        ref = self._reference_rows(inp, topk, rows)
        good = self._route(inp, topk)
        inp["v"].scales.view(torch.uint8).add_(
            8
        )  # +8 on an e4m3 byte raises its exponent by one: every V block scale doubles
        self.fp.reset_state()
        bad = self._route(inp, topk)
        torch.cuda.synchronize()
        self.assertGreater(_snr_db(good[rows], ref), 45.0)
        self.assertLess(_snr_db(bad[rows], ref), 45.0)

    def test_scratch_limit_returns_none(self):
        inp = self._build([(32768, 1024)], seed=3)
        self.fp.reset_state()
        topk = self._topk(inp)
        with patch.object(self.fp, "_MAX_SCRATCH_BYTES", 1 << 20):
            self.assertIsNone(self._route(inp, topk))

    def test_scratch_out_of_memory_falls_back(self):
        # the scratch grows after the KV pool took its budget: out of memory there must give None
        # and the served entry point must run the Gluon route instead of raising
        inp = self._build([(32768, 1024)], seed=11)
        self.fp.reset_state()
        topk = self._topk(inp)
        oom = torch.cuda.OutOfMemoryError("scratch")
        with patch.object(self.fp.torch, "empty", side_effect=oom):
            self.assertIsNone(self.fp._scratch(self.dev, 1))
        self.assertEqual(len(self.fp._SCRATCH), 0)
        with patch.object(self.fp, "_scratch", return_value=None):
            self.assertIsNone(self._route(inp, topk))
            fell_back = self._dispatch(inp, topk)
        served = self._served(inp, topk)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(fell_back.view(torch.int16), served.view(torch.int16))
        )

    def test_eligibility_needs_the_switch(self):
        inp = self._build([(32768, 1024)], seed=6)
        args = (
            inp["q"],
            inp["k"],
            inp["v"],
            None,
            self._topk(inp),
            PAGE,
            inp["seq_cpu"],
            inp["q_lens"],
            None,
            None,
            None,
            None,
        )
        self.assertTrue(self.fp.can_use_flydsl_prefill_attn(*args))
        with envs.SGLANG_PREFILL_ATTN_AMD_KERNELS.override(False):
            self.fp.prefill_attn_kernel.cache_clear()
            try:
                self.assertFalse(self.fp.can_use_flydsl_prefill_attn(*args))
            finally:
                self.fp.prefill_attn_kernel.cache_clear()

    def test_scratch_is_per_stream_and_reset_releases_it(self):
        inp = self._build([(32768, 1024)], seed=7)
        self.fp.reset_state()
        topk = self._topk(inp)
        first = self._route(inp, topk)
        self.assertIsNotNone(first)
        self.assertEqual(len(self.fp._SCRATCH), 1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # another stream: its own scratch, no error
            second = self._route(inp, topk)
        torch.cuda.synchronize()
        self.assertEqual(len(self.fp._SCRATCH), 2)
        self.assertEqual(len(self.fp._META), 2)
        self.assertTrue(torch.equal(first.view(torch.int16), second.view(torch.int16)))
        self.fp.reset_state()
        self.assertEqual(len(self.fp._SCRATCH), 0)
        self.assertEqual(len(self.fp._META), 0)

    def test_garbage_scratch_gives_the_same_output(self):
        # unflagged scratch pages keep whatever an earlier layer or forward left there; they are
        # never read, so the output must not depend on them
        inp = self._build([(61000, 1400), (20000, 1500)], seed=8)
        self.fp.reset_state()
        topk = self._topk(inp)
        clean = None
        for fill in (0x00, 0xFF, 0x7F, 0x00, 0xFF):
            for buf in self.fp._SCRATCH.values():
                buf.fill_(fill)  # 0xFF / 0x7F: NaN e4m3 scales and maximal codes
            out = self._route(inp, topk)
            torch.cuda.synchronize()
            self.assertFalse(bool(torch.isnan(out).any()))
            if clean is None:
                clean = out.clone()
            else:
                self.assertTrue(
                    torch.equal(clean.view(torch.int16), out.view(torch.int16)), fill
                )
        self.fp.reset_state()

    def test_empty_or_mismatched_batch_is_not_eligible(self):
        inp = self._build([(32768, 1024)], seed=6)
        topk = self._topk(inp)
        # empty, request count mismatch, rows != sum(q_lens)
        for seq_cpu, q_lens in (
            ([], []),
            (inp["seq_cpu"], [512, 512]),
            (inp["seq_cpu"], [512]),
        ):
            self.assertFalse(
                self.fp.can_use_flydsl_prefill_attn(
                    inp["q"],
                    inp["k"],
                    inp["v"],
                    None,
                    topk,
                    PAGE,
                    seq_cpu,
                    q_lens,
                    None,
                    None,
                    None,
                    None,
                )  # fmt: skip
            )

    def test_metadata_follows_the_requests(self):
        a = self._build([(2000, 100)], seed=1)
        b = self._build([(2000, 100), (3000, 50)], seed=1)
        self.fp.reset_state()
        ma = self.fp._get_meta(a["cu"], a["prefix"], a["q_lens"], a["seq_cpu"].tolist())
        self.assertIs(
            ma,
            self.fp._get_meta(a["cu"], a["prefix"], a["q_lens"], a["seq_cpu"].tolist()),
        )
        mb = self.fp._get_meta(b["cu"], b["prefix"], b["q_lens"], b["seq_cpu"].tolist())
        self.assertIsNot(ma, mb)
        self.assertEqual(len(mb.pages_per_req), 2)


if __name__ == "__main__":
    unittest.main()
