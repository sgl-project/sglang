# SPDX-License-Identifier: Apache-2.0
"""CUDA parity tests for TiDAR rejection sampling and canvas prep kernels."""

import math
import unittest

import torch

from sglang.kernels.ops.speculative.tidar_reject import (
    _tidar_reject_sample_torch,
    markov_bf16_sample_step,
    tidar_gather_canvas,
    tidar_prepare_sf_step,
    tidar_prepare_tf_step,
    tidar_reject_sample,
    tidar_seeded_uniform,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestTidarRejectOps(CustomTestCase):
    def test_tidar_reject_sample_greedy_and_stochastic_parity(self):
        torch.manual_seed(17)
        device = torch.device("cuda")
        bs, verify_len, vocab = 4, 8, 2048
        gamma = verify_len - 1
        verify_ids = torch.randint(0, vocab, (bs, verify_len), device=device)
        target_logits = torch.randn(
            bs * verify_len, vocab, dtype=torch.bfloat16, device=device
        )
        draft_logits = torch.randn(
            bs, gamma, vocab, dtype=torch.bfloat16, device=device
        )
        # Force exact agreement on the first 2 draft tokens for row 0.
        for j in range(2):
            tok = int(verify_ids[0, j + 1].item())
            target_logits[j, tok] = 12.0
            draft_logits[0, j, tok] = 12.0

        got_g = tidar_reject_sample(
            verify_ids=verify_ids, target_logits=target_logits, all_greedy=True
        )
        ref_g = _tidar_reject_sample_torch(
            verify_ids=verify_ids,
            target_logits=target_logits,
            draft_logits=None,
            temperatures=None,
            all_greedy=True,
            uniform_accept=None,
            uniform_final=None,
        )
        for g, r in zip(got_g, ref_g):
            self.assertTrue(torch.equal(g, r))

        temps = torch.tensor([0.0, 0.7, 1.0, 1.2], dtype=torch.float32, device=device)
        u_acc = torch.full((bs, gamma), 0.25, dtype=torch.float32, device=device)
        u_fin = torch.full((bs,), 0.4, dtype=torch.float32, device=device)
        slots = torch.tensor([3, 1, 0, 2], dtype=torch.int64, device=device)
        slotted_draft = torch.empty_like(draft_logits)
        slotted_draft[slots] = draft_logits

        for use_bv in (False, True):
            s_kw = dict(
                verify_ids=verify_ids,
                target_logits=target_logits,
                temperatures=temps,
                all_greedy=False,
                uniform_accept=u_acc,
                uniform_final=u_fin,
                draft_temperature_scale=0.8,
                use_block_verification=use_bv,
            )
            got_s = tidar_reject_sample(
                draft_logits=slotted_draft, draft_logit_slots=slots, **s_kw
            )
            ref_s = _tidar_reject_sample_torch(draft_logits=draft_logits, **s_kw)
            for g, r in zip(got_s, ref_s):
                self.assertTrue(torch.equal(g, r), f"use_bv={use_bv}")

            # Support sampled row 1 solely on token 17 so zeroing bonus output fails.
            t_def = target_logits.clone()
            t_def[verify_len : 2 * verify_len] = -float("inf")
            t_def[verify_len : 2 * verify_len, 17] = 20.0
            got_def = tidar_reject_sample(
                verify_ids=verify_ids,
                target_logits=t_def,
                draft_logits=slotted_draft,
                draft_logit_slots=slots,
                temperatures=temps,
                all_greedy=False,
                use_block_verification=use_bv,
            )
            self.assertTrue(bool(((got_def[1] >= 0) & (got_def[1] < vocab)).all()))
            self.assertEqual(int(got_def[1][0]), int(ref_s[1][0]))
            self.assertEqual(int(got_def[1][1]), 17, f"use_bv={use_bv}")

        bs_u, vlen_u, vocab_u = 2, 4, 2048
        v_ids_u = torch.zeros((bs_u, vlen_u), dtype=torch.int64, device=device)
        t_log_u = torch.zeros(
            (bs_u * vlen_u, vocab_u), dtype=torch.bfloat16, device=device
        )
        d_log_u = torch.zeros(
            (bs_u, vlen_u - 1, vocab_u), dtype=torch.bfloat16, device=device
        )
        temps_u = torch.ones((bs_u,), dtype=torch.float32, device=device)
        u_acc_u = torch.zeros((bs_u, vlen_u - 1), dtype=torch.float32, device=device)
        draws = torch.tensor(
            [[0.10, 0.20, 0.25], [0.80, 0.90, 0.75]], dtype=torch.float32, device=device
        )
        strided_uf = draws[:, -1]
        self.assertEqual(strided_uf.stride(0), 3)
        packed_uf = strided_uf.contiguous()
        u_base = dict(
            verify_ids=v_ids_u,
            target_logits=t_log_u,
            draft_logits=d_log_u,
            temperatures=temps_u,
            all_greedy=False,
            uniform_accept=u_acc_u,
        )
        for use_bv in (False, True):
            got_strided = tidar_reject_sample(
                uniform_final=strided_uf, use_block_verification=use_bv, **u_base
            )
            got_packed = tidar_reject_sample(
                uniform_final=packed_uf, use_block_verification=use_bv, **u_base
            )
            ref_u = _tidar_reject_sample_torch(
                uniform_final=strided_uf, use_block_verification=use_bv, **u_base
            )
            self.assertEqual(got_strided[1].tolist(), [512, 1536], f"use_bv={use_bv}")
            self.assertTrue(torch.equal(got_strided[1], got_packed[1]))
            self.assertTrue(torch.equal(got_strided[1], ref_u[1]))

        # Fully masked splits must preserve zero mass without NaN acceptance.
        for m_dtype in (torch.float32, torch.bfloat16):
            t_mask = torch.full((4, 2048), -float("inf"), dtype=m_dtype, device=device)
            d_mask = torch.full((1, 3, 2048), -20.0, dtype=m_dtype, device=device)
            t_mask[:, 1500:1502] = 0.0
            d_mask[0, :, 1500] = 0.0
            v_mask = torch.full((1, 4), 1500, dtype=torch.int64, device=device)
            for use_bv in (False, True):
                got_m = tidar_reject_sample(
                    verify_ids=v_mask,
                    target_logits=t_mask,
                    draft_logits=d_mask,
                    temperatures=torch.ones((1,), dtype=torch.float32, device=device),
                    uniform_accept=torch.full(
                        (1, 3), 0.75, dtype=torch.float32, device=device
                    ),
                    uniform_final=torch.full(
                        (1,), 0.5, dtype=torch.float32, device=device
                    ),
                    use_block_verification=use_bv,
                )
                self.assertEqual((got_m[0].tolist(), got_m[1].tolist()), ([0], [1501]))

        # Supplying uniform_final alone must still advance prng_counter.
        ctr = torch.zeros((1,), dtype=torch.int64, device=device)
        tidar_reject_sample(
            verify_ids=v_ids_u,
            target_logits=t_log_u,
            draft_logits=d_log_u,
            temperatures=temps_u,
            uniform_final=packed_uf,
            prng_counter=ctr,
        )
        self.assertEqual(int(ctr.item()), 1)

        # Seeded uniforms must stay strictly inside (0, 1), including the
        # algebraic upper-endpoint seed whose raw fraction rounds to 1.0 in fp32.
        u_open = tidar_seeded_uniform(
            torch.tensor(
                [-2558182284307624147, 0, 1], dtype=torch.int64, device=device
            ),
            torch.zeros(3, dtype=torch.int64, device=device),
            1,
            salt=0x369DEA0F31A53F85,
        )
        self.assertTrue(bool(((u_open > 0.0) & (u_open < 1.0)).all()))

        for bad_kw in (
            dict(
                verify_ids=torch.zeros((1, 1), dtype=torch.int64, device=device),
                target_logits=torch.zeros(
                    (1, 2048), dtype=torch.bfloat16, device=device
                ),
                draft_logits=torch.zeros(
                    (1, 0, 2048), dtype=torch.bfloat16, device=device
                ),
            ),
            dict(
                verify_ids=torch.zeros((1, 2), dtype=torch.int64, device=device),
                target_logits=torch.zeros(
                    (2, 2048), dtype=torch.bfloat16, device=device
                ),
                draft_logits=torch.zeros(
                    (1, 1, 2048), dtype=torch.bfloat16, device=device
                ),
                draft_temperature_scale=0.0,
            ),
        ):
            with self.assertRaises(ValueError):
                tidar_reject_sample(
                    temperatures=torch.ones((1,), dtype=torch.float32, device=device),
                    all_greedy=False,
                    **bad_kw,
                )

    def test_tidar_prepare_and_gather_canvas(self):
        torch.manual_seed(23)
        device = torch.device("cuda")
        bs, verify_len, forward_width = 4, 4, 16
        mask_id = 999
        anchor = torch.randint(0, 500, (bs,), dtype=torch.int64, device=device)
        pool = torch.randint(
            0, 500, (8, verify_len - 1), dtype=torch.int64, device=device
        )
        req_idx = torch.tensor([5, 1, 7, 2], dtype=torch.int64, device=device)
        seq_lens = torch.tensor([10, 0, 18, 4], dtype=torch.int64, device=device)
        req_to_token = torch.arange(8 * 64, dtype=torch.int32, device=device).view(
            8, 64
        )
        sf_offs = torch.arange(forward_width, dtype=torch.int64, device=device)

        def _to_cpu(kw):
            return {
                k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in kw.items()
            }

        prep_common = dict(
            anchor_tokens=anchor,
            req_pool_indices=req_idx,
            committed_seq_lens=seq_lens,
            req_to_token=req_to_token,
            mask_token_id=mask_id,
            verify_len=verify_len,
        )
        for skip_mask in (False, True):
            sf_kw = dict(
                draft_tokens_pool=pool,
                sf_pos_offsets=sf_offs,
                forward_width=forward_width,
                skip_mask_kv_locs=skip_mask,
                **prep_common,
            )
            tf_kw = dict(draft_width=8, skip_mask_kv_locs=skip_mask, **prep_common)
            for fn, kw in (
                (tidar_prepare_sf_step, sf_kw),
                (tidar_prepare_tf_step, tf_kw),
            ):
                for g, r in zip(fn(**kw), fn(**_to_cpu(kw))):
                    self.assertTrue(torch.equal(g.cpu(), r))

        canvas = torch.randn(bs, 2 * 4, 64, dtype=torch.bfloat16, device=device)
        acc = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
        c_kw = dict(
            canvas_hs=canvas, accept_drafts=acc, levels=2, block_size=4, gamma=3
        )
        ref_c = tidar_gather_canvas(**_to_cpu(c_kw))
        self.assertTrue(torch.equal(tidar_gather_canvas(**c_kw).cpu(), ref_c))

        acc_buf = torch.stack([acc, acc + 7], dim=1)
        out_pad = torch.full((bs * 3, 128), -9.0, dtype=torch.bfloat16, device=device)
        out_view = out_pad[:, ::2]
        tidar_gather_canvas(**{**c_kw, "accept_drafts": acc_buf[:, 0], "out": out_view})
        self.assertTrue(torch.equal(out_view.cpu(), ref_c))
        self.assertTrue(bool((out_pad[:, 1::2] == -9.0).all()))

    def test_markov_bf16_sample_step_greedy_and_stats(self):
        torch.manual_seed(31)
        device = torch.device("cuda")
        bs, vocab = 4, 2048
        base = torch.randn(bs, vocab, dtype=torch.bfloat16, device=device)
        bias = torch.randn(bs, vocab, dtype=torch.bfloat16, device=device)
        sentinel = torch.full((bs, vocab), -7.0, dtype=torch.bfloat16, device=device)
        corr = torch.full((bs, 2, vocab), -7.0, dtype=torch.bfloat16, device=device)
        q_stats = torch.empty(bs, 2, 2, dtype=torch.float32, device=device)

        toks_g = markov_bf16_sample_step(
            base_step=base,
            bias_step=bias,
            step_idx=0,
            temps=None,
            all_greedy=True,
            corrected_out=corr,
        )
        expected = (base.float() + bias.float()).to(torch.bfloat16)
        self.assertTrue(torch.equal(toks_g, expected.argmax(dim=-1)))
        self.assertTrue(torch.equal(corr[:, 0], sentinel))

        temps = torch.full((bs,), 0.8, dtype=torch.float32, device=device)
        toks_s = markov_bf16_sample_step(
            base_step=base,
            bias_step=bias,
            step_idx=1,
            temps=temps,
            all_greedy=False,
            corrected_out=corr,
            q_stats_out=q_stats,
        )
        self.assertTrue(bool(((toks_s >= 0) & (toks_s < vocab)).all()))
        self.assertTrue(torch.equal(corr[:, 1], expected))
        ref_lse = torch.logsumexp(expected.float() / 0.8, dim=-1)
        got_lse = q_stats[:, 1, 0] + torch.log(q_stats[:, 1, 1])
        torch.testing.assert_close(got_lse, ref_lse, atol=2e-2, rtol=1e-3)

        markov_bf16_sample_step(
            base_step=None,
            bias_step=bias,
            step_idx=0,
            temps=temps,
            all_greedy=False,
            corrected_out=corr,
            bias_scale=0.5,
        )
        self.assertTrue(
            torch.equal(corr[:, 0], (bias.float() * 0.5).to(torch.bfloat16))
        )

        # Strided Triton fallback must honor input/output strides and keep finite stats on masked splits.
        bias_pad = torch.full(
            (bs, vocab * 2), -5.0, dtype=torch.bfloat16, device=device
        )
        bias_pad[:, ::2] = bias
        bias_pad[:, 1::2] = 20.0
        bias_strided = bias_pad[:, ::2]
        corr_pad = torch.full(
            (bs, 2, vocab * 2), -11.0, dtype=torch.bfloat16, device=device
        )
        qs_pad = torch.full((bs, 2, 4), -13.0, dtype=torch.float32, device=device)
        toks_strided = markov_bf16_sample_step(
            base_step=None,
            bias_step=bias_strided,
            step_idx=0,
            temps=None,
            all_greedy=True,
        )
        self.assertTrue(torch.equal(toks_strided, bias.argmax(dim=-1)))
        bias_masked = torch.full(
            (bs, vocab), -float("inf"), dtype=torch.bfloat16, device=device
        )
        bias_masked[:, 1500] = 2.0
        bias_m_pad = torch.full(
            (bs, vocab * 2), -3.0, dtype=torch.bfloat16, device=device
        )
        bias_m_pad[:, ::2] = bias_masked
        markov_bf16_sample_step(
            base_step=None,
            bias_step=bias_m_pad[:, ::2],
            step_idx=0,
            temps=temps,
            all_greedy=False,
            corrected_out=corr_pad[:, :, ::2],
            q_stats_out=qs_pad[:, :, ::2],
        )
        self.assertTrue(bool(torch.isfinite(qs_pad[:, 0, ::2]).all()))
        self.assertTrue(bool((corr_pad[:, 0, 1::2] == -11.0).all()))
        self.assertTrue(bool((qs_pad[:, 0, 1::2] == -13.0).all()))
        # Direct handoff of strided q_stats_out into tidar_reject_sample must succeed.
        z_v = torch.zeros((bs, 2), dtype=torch.int64, device=device)
        z_tl = torch.zeros((bs * 2, vocab), dtype=torch.bfloat16, device=device)
        u_a1 = torch.full((bs, 1), 0.5, dtype=torch.float32, device=device)
        u_f1 = torch.full((bs,), 0.25, dtype=torch.float32, device=device)
        res_handoff = tidar_reject_sample(
            verify_ids=z_v,
            target_logits=z_tl,
            draft_logits=corr_pad[:, :1, ::2].contiguous(),
            draft_q_stats=qs_pad[:, :1, ::2],
            temperatures=temps,
            all_greedy=False,
            uniform_accept=u_a1,
            uniform_final=u_f1,
        )
        self.assertEqual(res_handoff[0].shape, (bs,))

        # Row-vector [1, bs] temps must match 1D [bs] temps in Markov q_stats and rejection handoff.
        t_row = torch.stack([temps, torch.zeros_like(temps)], dim=0)[:1]
        qs_1d = torch.full((bs, 1, 2), -9.0, dtype=torch.float32, device=device)
        qs_2d = torch.full_like(qs_1d, -9.0)
        eq_bias = torch.zeros((bs, vocab), dtype=torch.bfloat16, device=device)
        for t_arg, qs_buf in ((temps, qs_1d), (t_row, qs_2d)):
            markov_bf16_sample_step(
                base_step=None,
                bias_step=eq_bias,
                step_idx=0,
                temps=t_arg,
                all_greedy=False,
                q_stats_out=qs_buf,
            )
        torch.testing.assert_close(qs_2d, qs_1d, atol=1e-4, rtol=1e-4)
        for use_blk in (False, True):
            acc_kw = dict(
                verify_ids=z_v,
                target_logits=z_tl,
                draft_logits=eq_bias[:, None, :].contiguous(),
                temperatures=temps,
                all_greedy=False,
                uniform_accept=u_a1,
                uniform_final=u_f1,
                use_block_verification=use_blk,
            )
            acc_cached = tidar_reject_sample(draft_q_stats=qs_2d, **acc_kw)[0]
            acc_rescan = tidar_reject_sample(**acc_kw)[0]
            self.assertTrue(torch.equal(acc_cached, acc_rescan))

        with self.assertRaises(ValueError):
            markov_bf16_sample_step(
                base_step=None,
                bias_step=bias,
                step_idx=2,
                temps=temps,
                all_greedy=False,
                corrected_out=corr_pad[:, :, ::2],
            )
        rng_before = torch.cuda.get_rng_state()
        corr_guard = torch.full(
            (bs, 1, vocab), -7.0, dtype=torch.bfloat16, device=device
        )
        for bad_t in (
            None,
            torch.tensor(0.5, device=device, dtype=torch.float32),
            torch.ones((1,), device=device, dtype=torch.float32),
            torch.ones((2, 2), device=device, dtype=torch.float32),
        ):
            with self.assertRaises(ValueError):
                markov_bf16_sample_step(
                    base_step=None,
                    bias_step=bias,
                    step_idx=0,
                    temps=bad_t,
                    all_greedy=False,
                    corrected_out=corr_guard,
                )
        self.assertTrue(torch.equal(rng_before, torch.cuda.get_rng_state()))
        self.assertTrue(bool((corr_guard == -7.0).all()))
        with self.assertRaises(ValueError):
            tidar_reject_sample(
                verify_ids=z_v,
                target_logits=z_tl,
                draft_logits=eq_bias[:, None, :].contiguous(),
                draft_q_stats=qs_1d[:1],
                temperatures=temps,
                all_greedy=False,
            )

    def test_low_temp_stability_and_rng_domain_separation(self):
        # Low-temp shifted logits keep exact block log_rho, residual mass, and non-unit scale parity.
        for dtype in (torch.float32, torch.bfloat16):
            for temp_val, d_scale in ((2.0**-19, 1.0), (3e-7, 1.0), (3e-7, 0.8)):
                t_log = torch.full((2, 16), -1e4, device="cuda", dtype=dtype)
                t_log[:, :2] = 64.0
                d_log = torch.full((1, 1, 16), -1e4, device="cuda", dtype=dtype)
                d_log[:, :, 0] = 64.0
                lt_kw = dict(
                    verify_ids=torch.zeros((1, 2), device="cuda", dtype=torch.int64),
                    target_logits=t_log,
                    temperatures=torch.tensor(
                        [temp_val], device="cuda", dtype=torch.float32
                    ),
                    all_greedy=False,
                    uniform_accept=torch.tensor(
                        [[0.75]], device="cuda", dtype=torch.float32
                    ),
                    uniform_final=torch.tensor(
                        [0.5], device="cuda", dtype=torch.float32
                    ),
                    draft_temperature_scale=d_scale,
                )
                ref = _tidar_reject_sample_torch(
                    draft_logits=d_log, use_block_verification=True, **lt_kw
                )
                got = tidar_reject_sample(
                    draft_logits=d_log, use_block_verification=True, **lt_kw
                )
                self.assertEqual(int(got[0][0].item()), int(ref[0][0].item()))
                self.assertEqual(int(got[1][0].item()), int(ref[1][0].item()))
                eq_got = tidar_reject_sample(
                    draft_logits=t_log[:1].unsqueeze(0),
                    use_block_verification=False,
                    **lt_kw,
                )
                self.assertEqual(int(eq_got[0][0].item()), 1)
        # Low-temp tied logits stay balanced for both CUDA and Triton Markov samplers.
        for aligned in (True, False):
            cols = 16 if aligned else 15
            bias = torch.full((256, cols), -1e4, device="cuda", dtype=torch.bfloat16)
            bias[:, :2] = 1024.0
            tv_m = torch.full((256,), 2.0**-19, device="cuda", dtype=torch.float32)
            ctr_m = torch.zeros((1,), device="cuda", dtype=torch.int64)
            toks = markov_bf16_sample_step(
                base_step=None,
                bias_step=bias,
                step_idx=0,
                temps=tv_m,
                all_greedy=False,
                prng_counter=ctr_m,
            )
            c0 = int((toks == 0).sum().item())
            c1 = int((toks == 1).sum().item())
            self.assertEqual(c0 + c1, 256)
            self.assertGreater(min(c0, c1), 80)
        # Triton verifier bonus exp-race and Markov draft step use distinct RNG streams.
        n_b = 256
        v_rng = torch.zeros((n_b, 2), device="cuda", dtype=torch.int64)
        t_rng = torch.zeros((n_b * 2, 8), device="cuda", dtype=torch.float32)
        d_rng = torch.zeros((n_b, 1, 8), device="cuda", dtype=torch.float32)
        tv_r = torch.ones((n_b,), device="cuda", dtype=torch.float32)
        c_v = torch.zeros((1,), device="cuda", dtype=torch.int64)
        c_m = torch.zeros((1,), device="cuda", dtype=torch.int64)
        _, bonus_r, _, _ = tidar_reject_sample(
            verify_ids=v_rng,
            target_logits=t_rng,
            draft_logits=d_rng,
            temperatures=tv_r,
            all_greedy=False,
            prng_counter=c_v,
            use_block_verification=False,
        )
        bias_r = torch.zeros((n_b, 9), device="cuda", dtype=torch.bfloat16)
        bias_r[:, 8] = -1e4
        draft_r = markov_bf16_sample_step(
            base_step=None,
            bias_step=bias_r,
            step_idx=0,
            temps=tv_r,
            all_greedy=False,
            prng_counter=c_m,
        )
        self.assertLess(int((bonus_r == draft_r).sum().item()), 80)


class TestTidarRejectCpuFallback(CustomTestCase):
    def test_cpu_fallback_upper_tail_and_validation(self):
        # CPU fallback CDF upper-tail rounding must never select a masked token.
        t_tail = torch.full((2, 2048), -float("inf"), dtype=torch.float32)
        t_tail[:, :10] = 0.0
        d_tail = torch.zeros((1, 1, 2048), dtype=torch.float32)
        for u_draw in (
            torch.tensor([math.nextafter(1.0, 0.0)], dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float16),
        ):
            got_tail = tidar_reject_sample(
                verify_ids=torch.zeros((1, 2), dtype=torch.int64),
                target_logits=t_tail,
                draft_logits=d_tail,
                temperatures=torch.ones((1,), dtype=torch.float32),
                all_greedy=False,
                uniform_accept=torch.zeros((1, 1), dtype=torch.float32),
                uniform_final=u_draw,
            )
            self.assertEqual(int(got_tail[1][0].item()), 9)
        cpu_rng = torch.get_rng_state()
        z12 = torch.zeros((1, 2), dtype=torch.int64)
        z22 = torch.zeros((2, 2), dtype=torch.int64)
        o1, o2 = torch.ones((1,)), torch.ones((2,))
        t44, d214 = torch.zeros((4, 4)), torch.zeros((2, 1, 4))
        b1 = dict(
            verify_ids=z12, target_logits=t_tail, draft_logits=d_tail, all_greedy=False
        )
        b2 = dict(
            verify_ids=z22,
            target_logits=t44,
            draft_logits=d214,
            temperatures=o2,
            all_greedy=False,
        )
        for kwargs in (
            dict(verify_ids=z12, target_logits=t_tail, all_greedy=False),
            dict(verify_ids=z22, target_logits=torch.zeros((2, 4)), all_greedy=True),
            {**b2, "temperatures": o1},
            {**b1, "temperatures": torch.tensor([float("nan")])},
            {**b1, "temperatures": torch.tensor([float("inf")])},
            {**b1, "temperatures": o1, "draft_temperature_scale": 0.0},
            {
                **b2,
                "target_logits": torch.zeros((4, 0)),
                "draft_logits": torch.zeros((2, 1, 0)),
            },
            {**b2, "uniform_accept": torch.zeros((1, 1))},
            {**b2, "uniform_final": torch.zeros((1,))},
        ):
            with self.assertRaises(ValueError):
                tidar_reject_sample(**kwargs)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
