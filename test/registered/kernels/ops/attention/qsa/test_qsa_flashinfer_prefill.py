"""Unit & numerical parity tests for FlashInfer 0.7.4+ QSA block-sparse prefill."""

from __future__ import annotations

import math
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod
from sglang.srt.layers.attention.qsa import flashinfer_prefill as fp
from sglang.srt.layers.attention.qsa import kernel as qk
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton_ck,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    UnquantizedKVCacheMethod,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
I32, BF16, FP8 = torch.int32, torch.bfloat16, torch.float8_e4m3fn


def _i32(vals, dev=None):
    return torch.tensor(vals, dtype=I32, device=dev)


def _cu(lens, dev=None):
    return _i32([0] + lens, dev).cumsum(0, dtype=I32)


class TestQSAFlashInferPrefillGating(CustomTestCase):
    _GEOM = dict(
        kv_dtype=BF16,
        block_size=4,
        block_topk=512,
        head_dim=256,
        num_q_heads=16,
        num_kv_heads=2,
        page_size=64,
    )

    def _env(self, *, ts=(object(),) * 3, bi=False, cap=False, cc=(10, 3)):
        st = ExitStack()
        for k, v in (
            ("is_npu", False),
            ("is_hip", False),
            ("is_sm100_supported", True),
            ("is_batch_invariant_mode_enabled", bi),
            ("_is_cuda_stream_capturing", cap),
            ("_get_flashinfer_prims_ts", ts),
        ):
            st.enter_context(patch.object(fp, k, return_value=v))
        st.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
        st.enter_context(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=cap)
        )
        st.enter_context(
            patch.object(torch.cuda, "get_device_capability", return_value=cc)
        )
        return st

    def test_gating_geometry_and_env_guards(self):
        ok = fp.is_flashinfer_qsa_prefill_supported
        with self._env():
            for ov in (
                dict(kv_dtype=BF16, q_dtype=BF16),
                dict(kv_dtype=FP8, q_dtype=BF16),
                dict(kv_dtype=FP8, q_dtype=FP8),
            ):
                self.assertTrue(ok(**{**self._GEOM, **ov}))
            for name, ov in (
                ("fp16_q", dict(q_dtype=torch.float16)),
                ("fp8_q_bf16_kv", dict(q_dtype=FP8)),
                ("bad_page", dict(page_size=62)),
                ("tile_gt_128", dict(num_q_heads=64)),
                ("topk_gt_512", dict(block_topk=1024)),
            ):
                with self.subTest(case=name):
                    self.assertFalse(ok(**{**self._GEOM, **ov}))
        for name, kw in (
            ("no_ts", dict(ts=None)),
            ("bi", dict(bi=True)),
            ("cap", dict(cap=True)),
            ("sm109", dict(cc=(10, 9))),
        ):
            with self.subTest(case=name), self._env(**kw):
                self.assertFalse(ok(**self._GEOM))

    def test_input_validation_and_contiguous_bf16_output_allocation(self):
        seen_qo = []

        class _W:
            def plan(self, *a, **kw):
                pass

            def run(self, *a, **kw):
                seen_qo.append(kw["qo_indptr"])
                kw["out"].zero_()

        bt = torch.zeros((1, 1), dtype=I32)
        sl, bi = _i32([8]), torch.zeros((8, 4), dtype=I32)
        t2r, pos = torch.zeros(8, dtype=I32), torch.arange(8, dtype=I32)
        kw = dict(page_size=64, block_size=4, scale=0.125, skip_zero_partial_tail=True)

        def call(q, kv, qo):
            return fp.qsa_sparse_paged_prefill_flashinfer(
                q, kv, kv, bt, sl, bi, t2r, pos, qo_indptr=qo, **kw
            )

        api = (_W, lambda *a, **k: 0, None)
        with patch.object(fp, "_get_flashinfer_prims_ts", return_value=api):
            q_nc = torch.zeros((8, 64, 4), dtype=FP8).transpose(1, 2)
            qo_nc = torch.tensor([0, 99, 8], dtype=torch.int64)[::2]
            out = call(q_nc, torch.zeros((64, 2, 64), dtype=FP8), qo_nc)
            self.assertEqual(
                (out.dtype, out.shape, out.is_contiguous()), (BF16, q_nc.shape, True)
            )
            self.assertTrue(seen_qo[0].dtype == I32 and seen_qo[0].is_contiguous())

            q_ok, qo_ok = torch.zeros((8, 4, 64), dtype=BF16), _i32([0, 8])
            for kv_b, qo_b in (
                (torch.zeros((1, 2, 64, 64), dtype=BF16), qo_ok),
                (torch.zeros((32, 2, 64), dtype=BF16), qo_ok),
                (torch.zeros((64, 2, 64), dtype=BF16), _i32([0])),
            ):
                with self.assertRaises(ValueError):
                    call(q_ok, kv_b, qo_b)

    def test_backend_vlm_kv_replication_hnd_zero_rows_and_cpu_len_fallbacks(self):
        tc = NS(
            num_attention_heads=32,
            num_key_value_heads=2,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
        )
        st = MHATokenToKVPool.__new__(MHATokenToKVPool)
        st.dtype, st.quant_method = BF16, UnquantizedKVCacheMethod()
        st.head_dim, st.head_num, st.page_size, st.use_hnd = 256, 1, 64, False
        pool = QSATokenToKVPool.__new__(QSATokenToKVPool)
        pool.full_kv_pool, pool.page_size = st, 64
        pool.qsa_compress_ratio, pool.qsa_block_topk = 4, 512
        pool.qsa_compressed_page_size = 16
        mc = NS(
            hf_config=NS(text_config=tc),
            num_attention_heads=32,
            get_num_attention_heads=lambda tp: max(1, 32 // tp),
        )
        runner = NS(
            token_to_kv_pool=pool,
            model_config=mc,
            dtype=BF16,
            req_to_token_pool=NS(req_to_token=torch.zeros((2, 64), dtype=I32)),
        )
        with patch.object(qsa_mod, "get_parallel", return_value=NS(attn_tp_size=8)):
            be = QwenSparseAttnBackend(runner)
        self.assertEqual(be._flashinfer_prefill_tp_q_heads, 4)

        eb = NS(forward_mode=ForwardMode.EXTEND, attn_cp_metadata=None)
        with patch.object(qsa_mod, "_is_npu", False), self._env():
            self.assertTrue(be._can_defer_extend_block_expansion(eb))
            st.use_hnd = True
            self.assertFalse(be._can_defer_extend_block_expansion(eb))
            st.use_hnd, runner.dtype = False, torch.float16
            self.assertFalse(be._can_defer_extend_block_expansion(eb))
            runner.dtype = BF16

        fb_g = NS(
            extend_seq_lens_cpu=None,
            seq_lens_cpu=None,
            extend_seq_lens=_i32([8, 12]),
            seq_lens=_i32([8, 16, 99]),
        )
        got = be._resolve_extend_seq_lens_cpu(fb_g, NS(sequence_lengths=_i32([8, 16])))
        self.assertEqual(got, ([8, 12], [8, 16]))
        with self.assertRaises(ValueError):
            be._resolve_extend_seq_lens_cpu(fb_g, NS(sequence_lengths=_i32([8])))

        ly = NS(layer_id=0, tp_q_head_num=4, head_dim=256, scaling=1.0 / 16.0)
        e0 = torch.empty((0, 1, 256), dtype=BF16)
        out = be.forward_extend(
            torch.randn((3, 4, 256), dtype=BF16),
            e0,
            e0,
            ly,
            eb,
            save_kv_cache=False,
            topk_indices=torch.empty((0, 512), dtype=I32),
        )
        self.assertEqual((out.shape, out.dtype), ((3, 1024), BF16))
        self.assertTrue((out == 0).all().item())


def _poison(k, v, dt):
    if dt == FP8:
        k.view(torch.uint8).fill_(0x7F)
        v.view(torch.uint8).fill_(0x7F)
    else:
        k.fill_(float("nan"))
        v.fill_(float("inf"))


class TestQSAFlashInferPrefillCuda(CustomTestCase):
    def _need_fi(self, dt=BF16):
        g = dict(TestQSAFlashInferPrefillGating._GEOM, kv_dtype=dt)
        if not torch.cuda.is_available() or not fp.is_flashinfer_qsa_prefill_supported(
            **g
        ):
            self.skipTest("FlashInfer >= 0.7.4 prims_ts on SM100+ required")

    def test_zero_partial_tail_kv_bf16_and_fp8(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        dev, ps, bs, sls = torch.device("cuda"), 64, 4, [17, 64, 131]
        bt = _i32([[5, 0, 0], [3, 0, 0], [1, 6, 2]], dev)
        for dt in (BF16, FP8):
            with self.subTest(dtype=dt):
                k = torch.empty((8, ps, 2, 256), dtype=dt, device=dev)
                v = torch.empty_like(k)
                _poison(k, v, dt)
                one = torch.ones((1, 2, 256), dtype=BF16, device=dev).to(dt)
                two = (torch.ones((1, 2, 256), dtype=BF16, device=dev) * 2).to(dt)
                for r, sl in enumerate(sls):
                    for pi in range((sl + ps - 1) // ps):
                        pg, n = int(bt[r, pi]), min(ps, sl - pi * ps)
                        k[pg, :n], v[pg, :n] = one, two
                fp.zero_partial_tail_kv(k, v, bt, _i32(sls, dev), bs)
                for r, sl in enumerate(sls):
                    bend = ((sl + bs - 1) // bs) * bs
                    for pi in range((sl + ps - 1) // ps):
                        pg, n = int(bt[r, pi]), min(ps, sl - pi * ps)
                        self.assertTrue((k[pg, :n].float() == 1.0).all().item())
                        self.assertTrue((v[pg, :n].float() == 2.0).all().item())
                    if bend > sl:
                        pg = int(bt[r, sl // ps])
                        self.assertTrue(
                            (k[pg, sl % ps : (bend - 1) % ps + 1].float() == 0)
                            .all()
                            .item()
                        )
                        self.assertTrue(
                            (v[pg, sl % ps : (bend - 1) % ps + 1].float() == 0)
                            .all()
                            .item()
                        )
                    if dt == FP8 and bend % ps != 0:
                        pg = int(bt[r, bend // ps])
                        self.assertTrue(
                            (k.view(torch.uint8)[pg, bend % ps] == 0x7F).all().item()
                        )

    def _build_batch(self, sls, pls, dt, kp, vp, max_pg):
        dev, ps, bs, k_blk = kp.device, 64, 4, 512
        ext = [s - p for s, p in zip(sls, pls)]
        tq = sum(ext)
        _poison(kp, vp, dt)
        perm = torch.randperm(kp.shape[0] // ps, device=dev, dtype=I32)
        bt = torch.zeros((len(sls), max_pg), dtype=I32, device=dev)
        pk, pv, pcur = [], [], 0
        for r, sl in enumerate(sls):
            n_pg = (sl + ps - 1) // ps
            rpg = perm[pcur : pcur + n_pg]
            pcur += n_pg
            bt[r, :n_pg] = rpg
            kr = (torch.randn((sl, 2, 256), dtype=BF16, device=dev) * 0.5).to(dt)
            vr = (torch.randn((sl, 2, 256), dtype=BF16, device=dev) * 0.5).to(dt)
            pk.append(kr.to(BF16))
            pv.append(vr.to(BF16))
            for i in range(n_pg):
                s0, s1, base = i * ps, min((i + 1) * ps, sl), int(rpg[i]) * ps
                kp[base : base + s1 - s0] = kr[s0:s1]
                vp[base : base + s1 - s0] = vr[s0:s1]
        q = torch.randn((tq, 16, 256), dtype=BF16, device=dev) * 0.5
        bi = torch.full((tq, k_blk), -1, dtype=I32, device=dev)
        t2r = torch.empty(tq, dtype=I32, device=dev)
        pos = torch.empty(tq, dtype=I32, device=dev)
        rsl = torch.empty(tq, dtype=I32, device=dev)
        cur = 0
        for r, (sl, pl, el) in enumerate(zip(sls, pls, ext)):
            for i in range(el):
                row, p = cur + i, pl + i
                t2r[row], pos[row], rsl[row] = r, p, sl
                nf = (p + 1) // bs
                if nf > 0:
                    kt = min(nf, k_blk)
                    bi[row, :kt] = (
                        torch.arange(nf, dtype=I32, device=dev)
                        if nf <= k_blk
                        else torch.randperm(nf, device=dev)[:kt].to(I32)
                    )
            cur += el
        return (
            q,
            bt,
            _i32(sls, dev),
            bi,
            t2r,
            pos,
            rsl,
            _cu(ext),
            _cu(sls, dev),
            torch.cat(pk),
            torch.cat(pv),
            ext,
        )

    def _assert_parity(self, q, kp, vp, batch, dt, *, qo=None, cache=None):
        _, bt, sl_t, bi, t2r, pos, rsl, cu_q, cu_k, pk, pv, ext = batch
        sc = 1.0 / math.sqrt(256)
        cu_arg = None if qo is not None else cu_q
        kw = dict(
            page_size=64, block_size=4, scale=sc, qo_indptr=qo, prefill_cache=cache
        )
        out = fp.qsa_sparse_paged_prefill_flashinfer(
            q, kp, vp, bt, sl_t, bi, t2r, pos, cu_arg, **kw
        )
        self.assertTrue(torch.isfinite(out).all().item())
        exp = expand_qsa_block_indices(bi, pos, rsl, 4, 2048)
        q_r = q.to(FP8).to(BF16) if dt == FP8 else q
        ref = sparse_gqa_fwd_interface_triton_ck(
            q_r, pk, pv, exp, cu_q.to(q.device), cu_k, sl_t, sc, max_q=max(ext)
        )
        d = (out.float() - ref.float()).abs()
        self.assertLess(d.max().item(), 0.08 if dt == FP8 else 0.03)
        self.assertLess(d.mean().item(), 0.01 if dt == FP8 else 0.005)
        return out

    def test_parity_varlen_bf16_and_fp8_with_partial_tails(self):
        for dt, sls, pls in (
            (BF16, [17, 131, 2500], [0, 0, 0]),
            (FP8, [17, 259, 4101], [0, 128, 2048]),
        ):
            with self.subTest(kv_dtype=dt):
                self._need_fi(dt)
                torch.manual_seed(42)
                mp = max((s + 63) // 64 for s in sls)
                tp = sum((s + 63) // 64 for s in sls) + 8
                kp = torch.empty((tp * 64, 2, 256), dtype=dt, device="cuda")
                vp = torch.empty_like(kp)
                b = self._build_batch(sls, pls, dt, kp, vp, mp)
                self._assert_parity(b[0], kp, vp, b, dt)

    def test_gpu_cached_wrapper_reuse_different_splits_and_multilayer(self):
        self._need_fi(BF16)
        torch.manual_seed(123)
        mk = lambda: torch.empty((512, 2, 256), dtype=BF16, device="cuda")  # noqa: E731
        pools = [(mk(), mk()) for _ in range(2)]
        cache, saved, outs = fp.QSAFlashInferPrefillCache(), None, []
        for sp in ([12, 12], [10, 14], [11, 13], [9, 15], [12, 12]):
            qo = cache.prepare_qo_indptr(_cu(sp), sum(sp), device=torch.device("cuda"))
            lo = []
            for kp, vp in pools:
                b = self._build_batch(sp, [0, 0], BF16, kp, vp, 1)
                lo.append(
                    self._assert_parity(b[0], kp, vp, b, BF16, qo=qo, cache=cache)
                )
            ids = {id(w) for w in cache._wrappers.values()}
            self.assertEqual(len(ids), 2)
            saved = saved or ids
            self.assertEqual(ids, saved)
            outs.append(lo)
        self.assertEqual(len(cache._qo_pin_events), fp._PIN_RING_SLOTS)
        diff = (outs[0][0].float() - outs[1][0].float()).abs().max().item()
        self.assertGreater(diff, 1e-3)

    def test_qo_indptr_matches_flashinfer_reference(self):
        api = fp._get_flashinfer_prims_ts()
        if api is None:
            self.skipTest("FlashInfer >= 0.7.4 prims_ts not installed")
        gs = fp.FLASHINFER_QSA_PREFILL_GROUP_SIZE
        for ext, ntok in (
            ([8244], 8244),
            ([100, 8244, 8016], 16360),
            ([16, 0, 7, 24], 60),
        ):
            cu = _cu(ext)
            got = fp.build_qsa_prefill_qo_indptr_cpu(cu, ntok)
            torch.testing.assert_close(
                got, api[2](cu, ntok, group_size=gs, device="cpu")
            )


class TestQSAFlashInferGvr2TopKCuda(CustomTestCase):
    def _assert_row(self, row_out, row_lg, ln, k=512):
        vals = row_out.tolist()
        if ln == 0:
            self.assertTrue(all(v == -1 for v in vals))
        elif ln <= k:
            self.assertEqual(set(vals[:ln]), set(range(ln)))
            self.assertTrue(all(v == -1 for v in vals[ln:]))
        else:
            exp = set(torch.topk(row_lg[:ln], k).indices.tolist())
            self.assertEqual(set(vals), exp)

    def test_gvr2_varlen_edge_cases_and_cuda_graph_replay(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        dev = torch.device("cuda")
        z2 = torch.zeros((2, 1024), device=dev)
        if not qk.can_use_flashinfer_gvr2_topk(z2, _i32([1024, 1024], dev), 512):
            self.skipTest("FlashInfer gvr_2 top-K on SM100+ required")

        def fill(t, lens):
            t.fill_(float("nan"))
            for r, l in enumerate(lens):
                if l > 512:
                    t[r, :l] = torch.randperm(l, device=dev).float()

        rls = [0, 1, 17, 512, 513, 1025, 1537]
        lg = torch.empty((len(rls), ((max(rls) + 3) // 4) * 4), device=dev)
        torch.manual_seed(7)
        fill(lg, rls)
        out = qk.qsa_fast_topk_zero_start(lg, _i32(rls, dev), topk=512)
        for r, l in enumerate(rls):
            self._assert_row(out[r], lg[r], l)
        out_r = qk.qsa_fast_topk_zero_start(
            torch.empty((0, 1024), device=dev),
            torch.empty(0, dtype=I32, device=dev),
            512,
        )
        out_c = qk.qsa_fast_topk_zero_start(
            torch.empty((4, 0), device=dev), torch.zeros(4, dtype=I32, device=dev), 512
        )
        self.assertEqual((out_r.shape, out_c.shape), ((0, 512), (4, 512)))
        self.assertTrue((out_c == -1).all().item())

        cg_lg = torch.empty((4, 1024), device=dev)
        cg_ln = _i32([0, 64, 512, 1024], dev)
        fill(cg_lg, [0, 64, 512, 1024])
        ws = torch.cuda.Stream()
        ws.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(ws):
            qk.qsa_fast_topk_zero_start(cg_lg, cg_ln, topk=512)
        torch.cuda.current_stream().wait_stream(ws)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sout = qk.qsa_fast_topk_zero_start(cg_lg, cg_ln, topk=512)
        for rl in ([0, 33, 512, 900], [700, 0, 12, 1024]):
            fill(cg_lg, rl)
            cg_ln.copy_(_i32(rl, dev))
            g.replay()
            torch.cuda.synchronize()
            for r, l in enumerate(rl):
                self._assert_row(sout[r], cg_lg[r], l)

    def test_non_cp_paged_prefill_gated_to_sm100(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        dev = torch.device("cuda")
        kv = torch.zeros((8, 2, 16), dtype=BF16, device=dev)
        r2t = torch.zeros((2, 8), dtype=I32, device=dev)
        router = NS(
            read=lambda _i: NS(key=lambda: kv, value=lambda: kv),
            layer=lambda _i: NS(store=lambda *a, **kw: None),
        )
        be = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        be.__dict__.update(
            _fused_kv_pool_eligible=False,
            _kv_shard_pool=None,
            qsa_profile=None,
            req_to_token_pool=NS(req_to_token=r2t),
            _token_to_kv_pool=NS(layer_router=router),
            forward_metadata=NS(
                sequence_lengths=_i32([6], dev),
                token_slot_table=torch.arange(8, dtype=I32, device=dev)[None],
                indexer_metadata=NS(prefill_tp_layout=None),
            ),
        )
        layer = NS(layer_id=0, tp_q_head_num=4, head_dim=16, scaling=1.0)
        q, k = torch.zeros((2, 64), dtype=BF16, device=dev), kv[:2]
        fb = NS(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=_i32([2], dev),
            extend_seq_lens_cpu=[2],
            seq_lens_cpu=[6],
            req_pool_indices=_i32([0], dev),
            out_cache_loc=_i32([4, 5], dev),
        )
        idx = torch.zeros((2, 4), dtype=I32, device=dev)
        fake = torch.zeros((2, 4, 16), dtype=BF16, device=dev)
        for sm100 in (True, False):
            calls = []
            with patch.multiple(
                qsa_mod,
                is_sm100_supported=lambda: sm100,
                sparse_gqa_paged_prefill_triton=lambda *a, **kw: (
                    calls.append("paged") or fake
                ),
                pack_qsa_prefill_kv=lambda *a, **kw: calls.append("pack") or (kv, kv),
                sparse_gqa_fwd_interface_triton_ck=lambda *a, **kw: (
                    calls.append("ck") or fake
                ),
            ):
                out = be.forward_extend(q, k, k, layer, fb, topk_indices=idx)
            self.assertEqual(
                (out.shape, calls), ((2, 64), ["paged"] if sm100 else ["pack", "ck"])
            )


class TestQSAFlashInferPrefillCacheCPU(CustomTestCase):
    def test_qo_indptr_and_wrapper_cache_lru_growth_eviction(self):
        got = fp.build_qsa_prefill_qo_indptr_cpu(_i32([0, 8, 11, 11, 27]), 35, 8)
        self.assertEqual((got.dtype, got.tolist()), (I32, [0, 8, 11, 19, 27, 35]))

        plans = []

        class _W:
            def plan(self, *a, **kw):
                plans.append(len(a))

        c = fp.QSAFlashInferPrefillCache(max_wrappers=2, max_ws_size_entries=3)
        dev = torch.device("cpu")
        w0 = c.get_wrapper(_W, ("k0",), 10, device=dev)
        self.assertIs(c.get_wrapper(_W, ("k0",), 10, device=dev), w0)
        w1 = c.get_wrapper(_W, ("k1",), 10, device=dev)
        self.assertIs(c.get_wrapper(_W, ("k0",), 10, device=dev), w0)
        w2 = c.get_wrapper(_W, ("k2",), 10, device=dev)
        self.assertEqual((len(plans), len(c._wrappers)), (3, 2))
        self.assertIs(c.get_wrapper(_W, ("k2",), 10, device=dev), w2)
        self.assertIsNot(c.get_wrapper(_W, ("k1",), 10, device=dev), w1)

        ws0 = c.get_workspace(("ws", 8), lambda: 0, dev)
        self.assertEqual((ws0.numel(), len(c._wrappers)), (1 << 20, 0))
        c.get_wrapper(_W, ("k0",), 10, device=dev)
        ws1 = c.get_workspace(("ws", 16), lambda: 5 << 20, dev)
        self.assertEqual((ws1.numel(), len(c._wrappers)), (8 << 20, 0))
        for tok in (24, 32, 40, 48):
            c.get_workspace(("ws", tok), lambda: 1024, dev)
        self.assertEqual(len(c._ws_size_cache), 3)

        c.prepare_qo_indptr(_i32([0, 16]), 16, device=dev)
        c.get_wrapper(_W, ("k0",), 10, device=dev)
        large = 4096 * fp.FLASHINFER_QSA_PREFILL_GROUP_SIZE + 8
        qo_l = c.prepare_qo_indptr(_i32([0, large]), large, device=dev)
        self.assertTrue(qo_l.numel() > 4096 and len(c._wrappers) == 0)


if __name__ == "__main__":
    unittest.main()
