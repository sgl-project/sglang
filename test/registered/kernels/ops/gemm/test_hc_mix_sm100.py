"""Unit, parity, CUDA-graph, and live-reload tests for SM100 tcgen05 HC kernels."""

from __future__ import annotations

import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import hc_mix_sm100 as hc_sm100
from sglang.srt.layers import hyperconnection as hc_mod
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
BF16 = torch.bfloat16


def _arch(is_sm10=True, minor=3, num_sms=148):
    return NS(
        is_sm=lambda maj, m=None: is_sm10 and maj == 10 and (m is None or m == minor),
        num_sms=num_sms,
    )


def _ref_mix(xn, wd, wu, wi, hc=4, hs=2560):
    g = torch.sigmoid(F.linear(F.silu(F.linear(xn, wd) / hc), wu))
    out = (g.unflatten(-1, (hc, hs)) * xn.unflatten(-1, (hc, hs))).mean(dim=-2)
    return out, (F.linear(xn.float(), wi.float()) if wi is not None else None)


def _ref_comb(y, r, inj, nw, eps=1e-6, hc=4, hs=2560):
    a = 2.0 * torch.sigmoid(inj.float() / hc)
    r3 = r.unflatten(-1, (hc, hs)).float()
    out_r = (r3 + y.float().unsqueeze(-2) * a.unsqueeze(-1)).to(BF16).flatten(-2)
    if nw is None:
        return out_r, None
    xg = out_r.float().unflatten(-1, (hc, hs))
    xn = (xg * torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)).flatten(-2)
    return out_r, (xn * (1.0 + nw.float())).to(BF16)


def _make_gr(dev, *, hc=4, hs=2560, lr=320, comb=True, pbn=True, mtp=False, role=None):
    cfg = HyperConnectionConfig(
        hc_count=hc,
        hidden_size=hs,
        params_dtype=BF16,
        mtp_hc=mtp,
        hc_lowrank=lr,
        rms_norm_eps=1e-6,
        hc_per_branch_norm=pbn,
    )
    gr = GatedResidual(cfg, use_mix=True, use_combine=comb, role=role).to(dev, BF16)
    with torch.no_grad():
        for w, std in (
            (gr.hc_norm.weight, 0.1),
            (gr.input_mix_weight_down.weight, 0.02),
            (gr.input_mix_weight_up.weight, 0.05),
        ):
            w.normal_(0, std)
        if gr.block_inject_weight is not None:
            gr.block_inject_weight.weight.normal_(0, 0.02)
    return gr


def _make_norm(dev, k=10240, hs=2560):
    nm = GroupedGemmaRMSNorm(k, eps=1e-6, group_size=hs).to(dev, BF16)
    with torch.no_grad():
        nm.weight.normal_(0, 0.1)
    return nm


def _r(shape, std, dev):
    return (torch.randn(shape, dtype=BF16, device=dev) * std).contiguous()


def _ptrs(gr):
    return tuple(
        t.data_ptr() if t is not None else 0
        for t in (
            gr._sm100_w_down_packed,
            gr._sm100_w_up_interleaved,
            gr._mix_up_weight_padded,
        )
    )


def _patch_sm100(arch, bi=False):
    st = ExitStack()
    st.enter_context(patch.object(hc_sm100, "current_arch", return_value=arch))
    st.enter_context(
        patch.object(hc_sm100, "is_batch_invariant_mode_enabled", return_value=bi)
    )
    return st


class TestHcMixSm100Gating(CustomTestCase):
    def test_gating_arch_shapes_smem_cap_and_deterministic_skip(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        dev, ok = torch.device("cuda"), hc_sm100.hc_mix_sm100_supported
        x = _r((64, 10240), 1, dev)
        wd, wu, wi = (
            _r((320, 10240), 1, dev),
            _r((10240, 320), 1, dev),
            _r((4, 10240), 1, dev),
        )
        with _patch_sm100(_arch(), bi=True):
            self.assertFalse(ok(x, wd, wu, 4, 2560))
        with _patch_sm100(_arch()):
            self.assertTrue(ok(x, wd, wu, 4, 2560, wi))
            xm = _r((64, 12800), 1, dev)
            for args in (
                (xm, _r((320, 12800), 1, dev), _r((12800, 320), 1, dev), 5, 2560),
                (x, _r((384, 10240), 1, dev), _r((10240, 384), 1, dev), 4, 2560),
                (x, wd, wu[:5120], 4, 2560),
                (x, wd, wu, 4, 2560, wi[:2]),
            ):
                self.assertFalse(ok(*args))
        for bad in (_arch(False), _arch(True, minor=7)):
            with _patch_sm100(bad):
                self.assertFalse(ok(x, wd, wu, 4, 2560))

        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _direct_weight_update_error,
        )

        gr = _make_gr(dev, hs=512, lr=64)
        det = NS(deterministic=NS(enable_deterministic_inference=True))
        with (
            patch.object(hc_mod, "is_batch_invariant_mode_enabled", return_value=False),
            patch.object(hc_mod, "get_exec", return_value=det),
        ):
            gr.prepare_fused_weights()
        self.assertEqual(_ptrs(gr), (0, 0, 0))
        self.assertIsNone(_direct_weight_update_error(gr))

    def test_pack_weights_in_place_preserves_data_ptr(self):
        torch.manual_seed(0)
        hc, hs, lr, k = 4, 512, 64, 2048
        wd, wu, wi = (
            torch.randn((lr, k), dtype=BF16),
            torch.randn((k, lr), dtype=BF16),
            torch.randn((hc, k), dtype=BF16),
        )
        pd = hc_sm100.pack_hc_down_inject_weight(wd, wi)
        pu = hc_sm100.pack_hc_up_interleaved_weight(wu, hc)
        ptrs = (pd.data_ptr(), pu.data_ptr())
        wd2, wi2, wu2 = torch.randn_like(wd), torch.randn_like(wi), torch.randn_like(wu)
        pd2 = hc_sm100.pack_hc_down_inject_weight(wd2, wi2, out=pd)
        pu2 = hc_sm100.pack_hc_up_interleaved_weight(wu2, hc, out=pu)
        self.assertEqual((pd2.data_ptr(), pu2.data_ptr()), ptrs)
        self.assertTrue(
            torch.equal(pd2[:lr], wd2) and torch.equal(pd2[lr : lr + hc], wi2)
        )
        self.assertEqual(pd2[lr + hc :].abs().sum().item(), 0.0)
        ref_u = wu2.view(hc, hs, lr).transpose(0, 1).contiguous().view(k, -1)
        self.assertTrue(torch.equal(pu2, ref_u))
        pd3 = hc_sm100.pack_hc_down_inject_weight(wd2, None, out=pd)
        self.assertEqual((pd3.data_ptr(), pd3[lr:].abs().sum().item()), (ptrs[0], 0.0))


class TestHcMixSm100Cuda(CustomTestCase):
    def _need_sm100(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
            (10, 0),
            (10, 3),
        ):
            self.skipTest("Blackwell SM100/SM103 required")

    def _diff(self, a, b):
        return (a.float() - b.float()).abs().max().item()

    def _gr_ref(self, gr, x, y=None, nm=None):
        hc, hs = gr.hc_count, gr.hidden_size
        xn = (
            gr.hc_norm(x)
            if gr.config.hc_per_branch_norm
            else gr.hc_norm(x.unflatten(-1, (hc, hs))).flatten(-2)
        )
        wi = gr.block_inject_weight.weight if gr.block_inject_weight else None
        rm, ri = _ref_mix(
            xn,
            gr.input_mix_weight_down.weight,
            gr.input_mix_weight_up.weight,
            wi,
            hc,
            hs,
        )
        if y is None:
            return rm, ri, None, None
        rr, rn = _ref_comb(y, x, ri, nm.weight if nm else None, hc=hc, hs=hs)
        return rm, ri, rr, rn

    def test_parity_across_decode_and_prefill_shapes(self):
        self._need_sm100()
        torch.manual_seed(42)
        dev, hc, hs, lr, k = torch.device("cuda"), 4, 2560, 320, 10240
        wd, wu, wi = (
            _r((lr, k), 0.02, dev),
            _r((k, lr), 0.05, dev),
            _r((hc, k), 0.02, dev),
        )
        wd_p = hc_sm100.pack_hc_down_inject_weight(wd, wi)
        wu_p = hc_sm100.pack_hc_up_interleaved_weight(wu, hc)
        # fmt: off
        shapes = (0, 1, 9, 16, 25, 32, 48, 63, 64, 65, 128, 192, 193, 240, 256, 512, 1024, 4096, 4097, 8243, 9472, 9473, 16640)
        # fmt: on
        for m in shapes:
            with self.subTest(m=m):
                x = _r((m, k), 0.5, dev)
                out, inj = hc_sm100.hc_mix_sm100(x, wd_p, wu_p, lowrank=lr)
                self.assertEqual(
                    (out.shape, out.dtype, inj.shape, inj.dtype),
                    ((m, hs), BF16, (m, hc), torch.float32),
                )
                if m == 0:
                    continue
                ro, ri = _ref_mix(x, wd, wu, wi, hc, hs)
                self.assertTrue(torch.isfinite(out).all() and torch.isfinite(inj).all())
                self.assertLess(self._diff(out, ro), 0.03)
                self.assertLess((out.float() - ro.float()).abs().mean().item(), 0.002)
                self.assertLess(self._diff(inj, ri), 0.08)

    def test_no_inject_shared_norm_and_mtp_fallback(self):
        self._need_sm100()
        torch.manual_seed(19)
        dev, hc, hs, lr, k = torch.device("cuda"), 4, 2560, 320, 10240
        wd, wu = _r((lr, k), 0.02, dev), _r((k, lr), 0.05, dev)
        wd_p = hc_sm100.pack_hc_down_inject_weight(wd, None)
        wu_p = hc_sm100.pack_hc_up_interleaved_weight(wu, hc)
        for m in (0, 1, 63, 65, 192, 193, 4097):
            x = _r((m, k), 0.5, dev)
            out, inj = hc_sm100.hc_mix_sm100(
                x, wd_p, wu_p, lowrank=lr, compute_inject_logits=False
            )
            self.assertEqual((out.shape, inj), ((m, hs), None))
            if m > 0:
                self.assertLess(self._diff(out, _ref_mix(x, wd, wu, None)[0]), 0.03)

        x, y = _r((193, k), 0.5, dev), _r((193, hs), 0.5, dev)
        gr = _make_gr(dev, comb=False)
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        m_nc, r_nc = gr.mix(x)
        self.assertIsNone(r_nc[2])
        self.assertLess(self._diff(m_nc, self._gr_ref(gr, x)[0]), 0.03)

        gr_s = _make_gr(dev, pbn=False)
        m_s, r_s = gr_s.mix(x)
        self.assertIsNotNone(r_s[2])
        or_s, on_s = gr_s.combine_and_normalize(y, r_s, gr_s.hc_norm)
        self.assertIsNone(on_s)
        rm_s, _, rr_s, _ = self._gr_ref(gr_s, x, y)
        self.assertLess(self._diff(m_s, rm_s), 0.03)
        self.assertLess(self._diff(or_s, rr_s), 0.03)

        gr_m = _make_gr(dev, mtp=True, role="mtp")
        self.assertEqual(
            (gr_m.hc_count, gr_m.prepare_sm100_hc_weights(force=True)), (5, False)
        )
        x5, y5 = _r((64, 5 * hs), 0.5, dev), _r((64, hs), 0.5, dev)
        m5, r5 = gr_m.mix(x5)
        self.assertIsNone(r5[2])
        rm5, _, rr5, _ = self._gr_ref(gr_m, x5, y5)
        self.assertLess(self._diff(m5, rm5), 0.03)
        self.assertLess(self._diff(gr_m.combine(y5, r5), rr5), 0.03)

    def test_inference_mode_no_alloc_in_capture_and_target_reload(self):
        self._need_sm100()
        torch.manual_seed(43)
        dev = torch.device("cuda")
        gr, nm = _make_gr(dev), _make_norm(dev)
        with torch.inference_mode():
            specs = (
                ("input_mix_weight_down", (320, 10240), 0.02),
                ("input_mix_weight_up", (10240, 320), 0.05),
                ("block_inject_weight", (4, 10240), 0.02),
            )
            for attr, sh, std in specs:
                getattr(gr, attr).weight = torch.nn.Parameter(
                    _r(sh, std, dev), requires_grad=False
                )
            self.assertTrue(gr.input_mix_weight_down.weight.is_inference())
            x, y = _r((193, 10240), 0.5, dev), _r((193, 2560), 0.5, dev)
            mixed, res = gr.mix(x)
            out_r, out_n = gr.combine_and_normalize(y, res, nm)
            rm, _, rr, rn = self._gr_ref(gr, x, y, nm)
        for a, b, tol in zip((mixed, out_r, out_n), (rm, rr, rn), (0.03, 0.03, 0.04)):
            self.assertLess(self._diff(a, b), tol)

        self.assertFalse(
            gr._sm100_w_down_packed.is_inference()
            or gr._sm100_w_up_interleaved.is_inference()
        )
        p0 = _ptrs(gr)
        self.assertTrue(gr.prepare_sm100_hc_weights(force=True))
        self.assertEqual(_ptrs(gr), p0)

        gr_f, xc = _make_gr(dev), _r((64, 10240), 0.5, dev)
        wd_f, wu_f = gr_f.input_mix_weight_down.weight, gr_f.input_mix_weight_up.weight
        gr_f._mix_compute(gr_f.hc_norm(xc), wd_f, wu_f, 4, 2560)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertFalse(gr_f.prepare_sm100_hc_weights())
            m_fb, _ = gr_f.mix(xc)
            self.assertEqual(_ptrs(gr_f)[:2], (0, 0))
        self.assertLess(self._diff(m_fb, self._gr_ref(gr_f, xc)[0]), 0.03)

        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

        tgt = torch.nn.Module()
        tgt.hc = _make_gr(dev)
        Qwen4ExpForConditionalGeneration.post_load_weights(tgt)
        g2 = tgt.hc
        # Daemon / initial post_load_weights must not allocate packed HC buffers.
        self.assertEqual(_ptrs(g2), (0, 0, 0))
        Qwen4ExpForConditionalGeneration.prepare_serving_weights(tgt)
        p2 = _ptrs(g2)
        self.assertTrue(all(p2))
        m1, _ = g2.mix(xc)
        with torch.no_grad():
            g2.input_mix_weight_down.weight.mul_(-1.0)
            g2.input_mix_weight_up.weight.mul_(0.5)
            g2.block_inject_weight.weight.mul_(-1.0)
        m2, _ = g2.mix(xc)
        self.assertEqual(_ptrs(g2)[:2], p2[:2])
        self.assertGreater(self._diff(m2, m1), 0.01)

    def test_mtp_draft_weight_reload_replays_existing_cuda_graph(self):
        self._need_sm100()
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _direct_weight_update_error,
        )
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        torch.manual_seed(41)
        dev, k, hs = torch.device("cuda"), 10240, 2560

        class _DummyMTP(Qwen4ExpForCausalLMMTP):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.hc, self.next_norm = _make_gr(dev), _make_norm(dev)

        mtp = _DummyMTP()
        mtp.post_load_weights()
        gr, nm = mtp.hc, mtp.next_norm
        self.assertEqual(_ptrs(gr), (0, 0, 0))
        mtp.prepare_serving_weights()
        ptrs = _ptrs(gr)
        self.assertTrue(all(ptrs))
        self.assertFalse(gr._mix_up_weight_padded.is_inference())
        self.assertIsNotNone(_direct_weight_update_error(mtp))

        # Cover M=256 (split-K + up-prefill + combine-norm) and M=8 (hc_mix_splitk).
        x256, y256 = _r((256, k), 0.5, dev), _r((256, hs), 0.5, dev)
        x8 = _r((8, k), 0.5, dev)
        with torch.no_grad():
            gr.combine_and_normalize(y256, gr.mix(x256)[1], nm)
            gr.mix(x8)
        g_sm100, g_sk = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sm100), torch.no_grad():
            cg_m, cg_res = gr.mix(x256)
            cg_r, cg_n = gr.combine_and_normalize(y256, cg_res, nm)
        cg_i = cg_res[2]
        with torch.cuda.graph(g_sk), torch.no_grad():
            cg_m8, _ = gr.mix(x8)
        torch.cuda.synchronize()
        for seed in (101, 202):
            torch.manual_seed(seed)
            x256.normal_(0, 0.5)
            y256.normal_(0, 0.5)
            g_sm100.replay()
            torch.cuda.synchronize()
            em, eres = gr.mix(x256)
            er, en = gr.combine_and_normalize(y256, eres, nm)
            for a, b in ((cg_m, em), (cg_i, eres[2]), (cg_r, er), (cg_n, en)):
                self.assertTrue(torch.equal(a, b))
        g_sk.replay()
        torch.cuda.synchronize()
        cur = (cg_m, cg_i, cg_r, cg_n, cg_m8)
        before = tuple(t.clone() for t in cur)

        def _fake_load(self, weights, is_mtp=False):
            mp = {
                "down": self.hc.input_mix_weight_down.weight,
                "up": self.hc.input_mix_weight_up.weight,
                "inject": self.hc.block_inject_weight.weight,
            }
            with torch.inference_mode():
                for name, t in weights:
                    mp[name].data.copy_(t)
            return {name for name, _ in weights}

        def _verify_reloaded(prev_m, prev_8, prev_all=None):
            self.assertEqual(_ptrs(gr), ptrs)
            g_sm100.replay()
            g_sk.replay()
            torch.cuda.synchronize()
            with torch.no_grad():
                rm, ri, rr, rn = self._gr_ref(gr, x256, y256, nm)
                rm8 = self._gr_ref(gr, x8)[0]
                if prev_all is not None:
                    em, eres = gr.mix(x256)
                    er, en = gr.combine_and_normalize(y256, eres, nm)
                    for a, b in zip(cur, (em, eres[2], er, en, gr.mix(x8)[0])):
                        self.assertTrue(torch.equal(a, b))
                    for a, b, thr in zip(cur, prev_all, (0.01, 0.05, 0.01, 0.01, 0.01)):
                        self.assertGreater(self._diff(a, b), thr)
            for a, b, tol in zip(
                cur, (rm, ri, rr, rn, rm8), (0.03, 0.08, 0.03, 0.04, 0.03)
            ):
                self.assertLess(self._diff(a, b), tol)
            self.assertGreater(self._diff(cg_m, prev_m), 0.01)
            self.assertGreater(self._diff(cg_m8, prev_8), 0.01)

        # 1) Draft reload via Qwen4ExpForCausalLMMTP.load_weights() in inference_mode.
        torch.manual_seed(142)
        nd = _r(gr.input_mix_weight_down.weight.shape, 0.02, dev)
        nu = _r(gr.input_mix_weight_up.weight.shape, 0.05, dev)
        ni = _r(gr.block_inject_weight.weight.shape, 0.02, dev)
        with (
            patch.object(Qwen3_5ForCausalLMMTP, "load_weights", _fake_load),
            torch.inference_mode(),
        ):
            loaded = mtp.load_weights([("down", nd), ("up", nu), ("inject", ni)])
        self.assertEqual(loaded, {"down", "up", "inject"})
        _verify_reloaded(before[0], before[4], before)

        # 2) Post-load-only refresh path (peer/RDMA copy + post_load_weights).
        mid_m, mid_8 = cg_m.clone(), cg_m8.clone()
        torch.manual_seed(243)
        with torch.inference_mode():
            for w, sh, std in (
                (gr.input_mix_weight_down.weight, nd.shape, 0.02),
                (gr.input_mix_weight_up.weight, nu.shape, 0.05),
                (gr.block_inject_weight.weight, ni.shape, 0.02),
            ):
                w.data.copy_(_r(sh, std, dev))
            mtp.post_load_weights()
        _verify_reloaded(mid_m, mid_8)


if __name__ == "__main__":
    unittest.main()
