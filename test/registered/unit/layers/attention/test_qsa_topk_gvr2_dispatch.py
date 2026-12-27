"""CPU unit tests for QSA Top-K Blackwell FlashInfer gvr_2 dispatch & fallbacks."""

from __future__ import annotations

import sys
import unittest
from contextlib import ExitStack
from types import ModuleType
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.qsa import kernel as qk  # noqa: E402
from sglang.srt.layers.attention.qsa import qsa_indexer as qi  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
I32 = torch.int32


class _Fake:
    def __init__(self, shape, *, dtype=torch.float32, strides=None, ptr=0x1000):
        self.shape, self.dtype, self.ndim = shape, dtype, len(shape)
        self.is_cuda, self.device = True, torch.device("cpu")
        self._s = strides or ((shape[1], 1) if len(shape) == 2 else (1,))
        self._p = ptr

    def stride(self, dim: int) -> int:
        return self._s[dim]

    def data_ptr(self) -> int:
        return self._p

    def to(self, *a, **kw):
        return self

    def __getitem__(self, _):
        return self


class TestQsaTopkGvr2Dispatch(CustomTestCase):
    def _env(self, *, cc=(10, 3), hip=False, bi=False, gvr2=None, err=None, mods=None):
        st = ExitStack()
        if mods:
            st.enter_context(mock.patch.dict(sys.modules, mods))
        for m in (qk, qi):
            st.enter_context(mock.patch.object(m, "_is_npu", False))
            st.enter_context(
                mock.patch.object(m, "is_batch_invariant_mode_enabled", return_value=bi)
            )
        st.enter_context(mock.patch.object(qk, "is_hip", return_value=hip))
        st.enter_context(
            mock.patch.object(torch.cuda, "get_device_capability", return_value=cc)
        )
        if err is not None:
            st.enter_context(
                mock.patch.object(qk, "_get_flashinfer_gvr2_topk", side_effect=err)
            )
        elif gvr2 is not None:
            st.enter_context(
                mock.patch.object(qk, "_get_flashinfer_gvr2_topk", return_value=gvr2)
            )
        return st

    def _run_decode(self, logits, lens, max_len, *, env_kw, fake_mqa):
        idx = NS(block_topk=512, index_n_heads=4)
        with self._env(**env_kw), mock.patch.object(qi, "qsa_mqa_decode", fake_mqa):
            return qi.QSAIndexer.select_decode_tokens(
                idx,
                q=logits,
                compressed_cache=logits,
                compressed_page_table=lens,
                compressed_lengths=lens,
                max_model_len=max_len,
                query_positions=lens,
                sequence_lengths=lens,
                defer_expansion=True,
            )

    def test_blackwell_regular_mode_uses_flashinfer_gvr2(self):
        lg, ln = _Fake((8, 1024)), torch.full((8,), 1024, dtype=I32)
        exp, calls = torch.zeros((8, 512), dtype=I32), []

        def fake(*a, **kw):
            calls.append((a, kw))
            return exp, None

        for cc in ((10, 0), (10, 3), (10, 7)):
            calls.clear()
            with self.subTest(cc=cc), self._env(cc=cc, gvr2=(fake, lambda *a, **k: 1)):
                out = qk.qsa_fast_topk_zero_start(lg, ln, topk=512)
            self.assertIs(out, exp)
            a, kw = calls[0]
            self.assertEqual(
                (len(calls), a[2], kw["compress_ratio"], kw["backend"]),
                (1, 512, 1, "gvr_2"),
            )

    def test_decode_batch_invariant_vs_regular_min_scored_len(self):
        # Batch-invariant mode: ragged deterministic + min_scored_len=0.
        lg, ln = _Fake((4, 1024)), torch.full((4,), 1024, dtype=I32)
        exp, ragged, mins = torch.zeros((4, 512), dtype=I32), [], []
        fi = ModuleType("flashinfer")
        fi.TopKTieBreak = NS(SMALL="small")
        fi.top_k_ragged_transform = lambda *a, **k: ragged.append(k) or exp

        def mqa(*_a, min_scored_len: int, **_k):
            mins.append(min_scored_len)
            return lg

        out = self._run_decode(
            lg,
            ln,
            1024,
            env_kw=dict(
                bi=True, err=AssertionError("no gvr_2"), mods={"flashinfer": fi}
            ),
            fake_mqa=mqa,
        )
        self.assertIs(out, exp)
        self.assertEqual(
            (mins, len(ragged), ragged[0]["deterministic"]), ([0], 1, True)
        )

        # Regular Blackwell mode: gvr_2 + min_scored_len=512.
        lg, ln = _Fake((8, 2048)), torch.full((8,), 2048, dtype=I32)
        exp, mins, gcalls = torch.zeros((8, 512), dtype=I32), [], []
        out = self._run_decode(
            lg,
            ln,
            2048,
            env_kw=dict(
                gvr2=(
                    lambda *a, **k: gcalls.append(k) or (exp, None),
                    lambda *a, **k: 1,
                )
            ),
            fake_mqa=mqa,
        )
        self.assertIs(out, exp)
        self.assertEqual((mins, gcalls[0]["backend"]), ([512], "gvr_2"))

    def test_fallbacks_to_topk_v2_when_gvr2_ineligible(self):
        ln, exp, jcalls = (
            torch.full((4,), 1024, dtype=I32),
            torch.full((4, 512), 7, dtype=I32),
            [],
        )

        def fake_v2(_logits, _lens, topk, *, row_starts=None):
            jcalls.append({"topk": topk, "row_starts": row_starts})
            return exp

        def forbid(*a, **k):
            raise AssertionError("gvr_2 unexpected")

        ok = lambda *a, **k: True  # noqa: E731
        cases = [
            ("sm90", _Fake((4, 1024)), (9, 0), False, ok),
            ("hip", _Fake((4, 1024)), (10, 0), True, ok),
            ("bf16", _Fake((4, 1024), dtype=torch.bfloat16), (10, 3), False, ok),
            ("stride", _Fake((4, 1026), strides=(1026, 1)), (10, 3), False, ok),
            ("ptr", _Fake((4, 1024), ptr=0x1004), (10, 3), False, ok),
            ("chk_false", _Fake((4, 1024)), (10, 3), False, lambda *a, **k: False),
            ("no_chk", _Fake((4, 1024)), (10, 3), False, None),
        ]
        for name, lg, cc, hip, chk in cases:
            jcalls.clear()
            with (
                self.subTest(case=name),
                self._env(cc=cc, hip=hip, gvr2=(forbid, chk)),
                mock.patch.object(qk, "topk_unfused_v2", fake_v2),
            ):
                self.assertFalse(qk.can_use_flashinfer_gvr2_topk(lg, ln, 512))
                out = qk.qsa_fast_topk_zero_start(lg, ln, topk=512)
            self.assertIs(out, exp)
            self.assertEqual(jcalls, [{"topk": 512, "row_starts": None}])

    def test_empty_logits_and_noncontiguous_lengths(self):
        for name, lg, ln in (
            ("zero_rows", _Fake((0, 1024)), torch.empty(0, dtype=I32)),
            ("zero_cols", _Fake((4, 0)), torch.zeros(4, dtype=I32)),
        ):
            with self.subTest(case=name), self._env(err=AssertionError("no probe")):
                self.assertFalse(qk.can_use_flashinfer_gvr2_topk(lg, ln, 512))
                out = qk.qsa_fast_topk_zero_start(lg, ln, topk=512)
                self.assertEqual((out.shape, out.dtype), ((lg.shape[0], 512), I32))
                self.assertTrue((out == -1).all().item())

        lg = _Fake((4, 1024))
        nc = torch.tensor([1024, 0] * 4, dtype=I32)[::2]
        exp, seen = torch.zeros((4, 512), dtype=I32), []
        gvr2 = (
            lambda _l, lens, _k, **_kw: seen.append(lens) or (exp, None),
            lambda *a, **k: 1,
        )
        with self._env(gvr2=gvr2):
            for bad in (
                nc,
                torch.full((4, 1), 1024, dtype=I32),
                torch.full((3,), 1024, dtype=I32),
                torch.full((4,), 1024, dtype=torch.int64),
            ):
                self.assertFalse(qk.can_use_flashinfer_gvr2_topk(lg, bad, 512))
            out = qk.qsa_fast_topk_zero_start(lg, nc, topk=512)
        self.assertIs(out, exp)
        self.assertTrue(seen[0].is_contiguous() and seen[0].dtype == I32)

    def test_select_prefill_tokens_aligns_relative_width_to_4(self):
        rows = 4
        q, ck = (
            _Fake((rows, 4, 128), dtype=torch.bfloat16),
            _Fake((2048, 1, 128), dtype=torch.bfloat16),
        )
        rs, pos, sl = (
            torch.zeros(rows, dtype=I32),
            torch.arange(rows, dtype=I32),
            torch.full((rows,), 2048, dtype=I32),
        )
        sw, gw = [], []

        def fake_rel(_q, _ck, _s, _e, w: int, _sc=None, _min: int = 0):
            sw.append(w)
            return _Fake((rows, w))

        def fake_var(lg, _ln, k, **_kw):
            gw.append(lg.shape[1])
            return torch.full((rows, k), 5, dtype=I32), None

        idx = NS(block_topk=512, token_topk=2048, compress_ratio=4)
        with (
            self._env(gvr2=(fake_var, lambda *a, **k: 1)),
            mock.patch.object(qi, "HAS_TILELANG", True),
            mock.patch.object(qi, "qsa_mqa_prefill_relative", fake_rel),
        ):
            for mk in (1, 513, 1025, 1026, 1027, 1028):
                out = qi.QSAIndexer.select_prefill_tokens(
                    idx,
                    q=q,
                    compressed_keys=ck,
                    row_starts=rs,
                    row_ends=torch.full((rows,), mk, dtype=I32),
                    query_positions=pos,
                    sequence_lengths_for_rows=sl,
                    max_row_keys=mk,
                    defer_expansion=True,
                )
                self.assertEqual(out.shape, (rows, 512))
                self.assertTrue((out == 5).all().item())
        self.assertEqual(sw, [4, 516, 1028, 1028, 1028, 1028])
        self.assertEqual(gw, sw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
