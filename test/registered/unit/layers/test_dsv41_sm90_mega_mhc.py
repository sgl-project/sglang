"""SM90 dispatch, CP/tail state ownership, and CUDA graph replay of shifted mHC.

Run on H200 with the SM90 DeepGEMM build on PYTHONPATH:
  python -m unittest discover -s test/registered/unit/layers -p test_dsv41_sm90_mega_mhc.py -v
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSM90MegaMHC(unittest.TestCase):
    def setUp(self):
        self.cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, True)
        self.platform = SimpleNamespace(
            is_sm90=True, is_sm100=False, is_blackwell=False
        )
        for name in ("PREFILL", "DECODE"):
            ctx = getattr(envs, "SGLANG_OPT_DSV41_MEGA_MHC_SM90_" + name).override(
                False
            )
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)
        ctx = patch.object(mhc, "get_platform", return_value=self.platform)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        ctx = patch(
            "sglang.srt.models.deepseek_v4_mhc.is_batch_invariant_mode_enabled",
            return_value=False,
        )
        self.invariant = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_speculative_modes_are_decode_even_when_rows_look_like_prefill(self):
        self.assertIsNone(mhc.mega_mhc_is_decode(None))
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            self.assertIs(
                mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=mode)), True
            )
        self.assertIs(
            mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=ForwardMode.EXTEND)),
            False,
        )
        for mode in (ForwardMode.IDLE, ForwardMode.PREBUILT):
            self.assertIsNone(
                mhc.mega_mhc_is_decode(SimpleNamespace(forward_mode=mode))
            )

    def test_mlp_sync_relabel_does_not_enable_prefill_on_decode(self):
        # MAX_LEN MLP sync pads decode/verify ranks as one-token EXTENDs.
        # The prefill-only switch must not enable those ranks' MegaMHC path.
        fn = SimpleNamespace(supported_architectures=(9, 10))
        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True),
            patch.dict(sys.modules, {"deep_gemm": SimpleNamespace(mega_mhc=fn)}),
        ):
            for original in (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
            ):
                with self.subTest(original=original):
                    batch = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        _original_forward_mode=original,
                    )
                    is_decode = mhc.mega_mhc_is_decode(batch)
                    self.assertIs(is_decode, True)
                    self.assertFalse(mhc._can_use_mega_mhc(self.cfg, is_decode))
                    with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE.override(True):
                        self.assertTrue(mhc._can_use_mega_mhc(self.cfg, is_decode))
            prefill = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND, _original_forward_mode=None
            )
            self.assertTrue(
                mhc._can_use_mega_mhc(self.cfg, mhc.mega_mhc_is_decode(prefill))
            )

    def test_idle_rank_ignores_stale_saved_mode(self):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            _original_forward_mode=ForwardMode.DECODE,
        )
        self.assertIsNone(mhc.mega_mhc_is_decode(batch))

    def test_cp_is_local_and_phase_switches_are_independent(self):
        fn = SimpleNamespace(supported_architectures=(9, 10))
        with patch.dict(sys.modules, {"deep_gemm": SimpleNamespace(mega_mhc=fn)}):
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg, False))
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg, True))
            with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True):
                self.assertTrue(mhc._can_use_mega_mhc(self.cfg, False))
                self.assertFalse(mhc._can_use_mega_mhc(self.cfg, True))
            with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE.override(True):
                self.assertTrue(mhc._can_use_mega_mhc(self.cfg, True))
                self.invariant.return_value = True
                self.assertFalse(mhc._can_use_mega_mhc(self.cfg, True))

    def test_unsupported_shapes_and_unshifted_mhc_fall_back(self):
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True):
            for cfg in (
                self.cfg._replace(hidden=4096),
                self.cfg._replace(mult=2),
                self.cfg._replace(pre_from_prev=False),
            ):
                with self.subTest(cfg=cfg):
                    self.assertFalse(mhc._can_use_mega_mhc(cfg, False))
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg, None))

    def test_sm100_prefill_retains_its_existing_cp_guard(self):
        self.platform.is_sm90, self.platform.is_sm100 = False, True
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True):
            self.assertTrue(
                mhc._can_use_mega_mhc(self.cfg._replace(cp_prefill=False), False)
            )
            self.assertFalse(mhc._can_use_mega_mhc(self.cfg, False))
            self.assertFalse(
                mhc._can_use_mega_mhc(self.cfg._replace(cp_prefill=False), True)
            )

    def test_disabled_boundary_skips_phase_platform_and_flag_checks(self):
        from sglang.srt.models import deepseek_v4_boundary as boundary

        norm = SimpleNamespace(
            cast_x_before_out_mul=False,
            variance_size_override=None,
            weight=torch.ones(5120, dtype=torch.bfloat16),
        )
        layer = SimpleNamespace(
            boundary_mhc_fusions=True,
            engram=None,
            attn_hc=SimpleNamespace(cfg=self.cfg),
            input_layernorm=norm,
            self_attn=SimpleNamespace(
                accepts_mxfp8_swizzled_input=lambda: False,
                accepts_deepgemm_mxfp8_input=lambda: False,
            ),
            mega_mhc_enabled_phases=(False, False),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        r = torch.empty(2, 4, 5120, dtype=torch.bfloat16)
        y = torch.empty(2, 5120, dtype=torch.bfloat16)
        coeff = (torch.empty(2, 4), torch.empty(2, 4), torch.empty(2, 4, 4))
        with (
            patch.object(
                mhc,
                "mega_mhc_is_decode",
                side_effect=AssertionError("phase check in disabled layer loop"),
            ),
            patch.object(
                mhc,
                "_can_use_mega_mhc",
                side_effect=AssertionError("capability check in disabled layer loop"),
            ),
            patch.object(mhc, "_can_use_decode_post_combine", return_value=False),
            patch.object(mhc, "post", return_value=r),
        ):
            read = boundary.HcRead(layer, True).bind(batch, boundary.LayerCall())
            for _ in range(3):
                nxt = read.next_boundary
                self.assertIs(nxt.mega_mhc_enabled, False)
                state = mhc._post_fusion(layer.attn_hc, y, r, coeff, nxt)
                self.assertIs(state.residual, r)

    def test_zero_rows_do_not_enter_megamhc(self):
        r = torch.empty(0, 4, 5120, dtype=torch.bfloat16)
        y = torch.empty(0, 5120, dtype=torch.bfloat16)
        coeff = (torch.empty(0, 4), torch.empty(0, 4), torch.empty(0, 4, 4))
        hc = SimpleNamespace(cfg=self.cfg)
        boundary = mhc.HcNextBoundary(None, False, True, hc=hc, is_decode=False)
        with (
            patch.object(mhc, "_can_use_mega_mhc") as dispatch,
            patch.object(mhc, "_can_use_decode_post_combine", return_value=False),
            patch.object(mhc, "post", return_value=r),
        ):
            state = mhc._post_fusion(hc, y, r, coeff, boundary)
        dispatch.assert_not_called()
        self.assertIs(state.residual, r)

    def test_requested_unsupported_build_fails_clearly(self):
        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True),
            patch.dict(sys.modules, {"deep_gemm": SimpleNamespace()}),
            self.assertRaisesRegex(RuntimeError, "does not advertise SM90"),
        ):
            mhc._can_use_mega_mhc(self.cfg, False)

    def test_tail_selection_and_engram_invalidate_the_right_state(self):
        r = torch.arange(6 * 4 * 8).reshape(6, 4, 8)
        pre = torch.randn(6, 4)
        normed = torch.randn(6, 8)
        stats = (torch.randn(6, 4), torch.randn(6, 4), torch.randn(6, 4, 4))
        state = mhc.HcState(r, pre, mhc.HcNormed(normed), stats)
        ids = torch.tensor([1, 3, 5])
        tail = state.take_rows(lambda t: t.index_select(0, ids))
        for actual, expected in zip(
            (tail.residual, tail.pre, tail.input.rows, *tail.stats),
            (r, pre, normed, *stats),
        ):
            torch.testing.assert_close(actual, expected[ids])
        rewritten = tail.with_residual(tail.residual + 1)
        self.assertIsNone(rewritten.input)
        self.assertIsNone(rewritten.stats)
        self.assertIs(rewritten.pre, tail.pre)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
        "requires SM90",
    )
    def test_real_boundary_graph_replays_and_tail_stats(self):
        import deep_gemm

        if 9 not in getattr(deep_gemm.mega_mhc, "supported_architectures", ()):
            self.skipTest("requires a DeepGEMM build containing SM90 MegaMHC (#172)")
        torch.manual_seed(123)
        norm = mhc.RMSNorm(5120, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
        hc = mhc.HcSubLayer(
            self.cfg,
            torch.randn(24, 20480, device="cuda") * 0.01,
            torch.ones(3, device="cuda"),
            torch.zeros(24, device="cuda"),
            norm,
        )
        boundary = mhc.HcNextBoundary(norm, False, True, hc, is_decode=False)
        with (
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL.override(True),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE.override(True),
        ):
            for mode, rows in (
                (ForwardMode.EXTEND, 32),
                (ForwardMode.EXTEND, 4096),
                (ForwardMode.TARGET_VERIFY, 16),
                (ForwardMode.DRAFT_EXTEND_V2, 5),
                (ForwardMode.DRAFT_EXTEND_V2, 16),
                (ForwardMode.DRAFT_EXTEND_V2, 80),
            ):
                boundary = boundary._replace(
                    is_decode=mhc.mega_mhc_is_decode(
                        SimpleNamespace(forward_mode=mode)
                    ),
                    mega_mhc_enabled=True,
                )
                y = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)
                r = torch.randn(rows, 4, 5120, device="cuda", dtype=torch.bfloat16)
                coeff = (
                    torch.rand(rows, 4, device="cuda"),
                    torch.rand(rows, 4, device="cuda"),
                    torch.rand(rows, 4, 4, device="cuda").softmax(-1),
                )

                def run():
                    return mhc._post_fusion(hc, y, r, coeff, boundary)

                # DeepGEMM owns barriers per stream. Warm the exact capture
                # stream, then replay this graph in order on that stream.
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    run()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        state = run()
                torch.cuda.current_stream().wait_stream(stream)
                for replay in range(3):
                    y.fill_(0.1 * (replay + 1))
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        graph.replay()
                    torch.cuda.current_stream().wait_stream(stream)
                    updated = y.float()[:, None, :] * coeff[1][:, :, None]
                    for j in range(4):
                        updated = (
                            updated + r[:, j : j + 1].float() * coeff[2][:, j, :, None]
                        )
                    updated = updated.bfloat16()
                    collapsed = (
                        (updated.float() * coeff[0][:, :, None])
                        .sum(1)
                        .bfloat16()
                        .float()
                    )
                    normalized = (
                        collapsed
                        * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + 1e-6)
                    ).bfloat16()
                    for actual, expected in (
                        (state.residual, updated),
                        (state.input.rows, normalized),
                    ):
                        diff = (
                            actual.float() - expected.float()
                        ).square().sum() / expected.float().square().sum()
                        self.assertLess(diff.item(), 5e-5)
                        self.assertTrue(torch.isfinite(actual).all())
                    expected_stats = mhc.mix_stats(hc, state.residual)
                    for actual, expected in zip(state.stats, expected_stats):
                        torch.testing.assert_close(
                            actual, expected, rtol=2e-3, atol=2e-3
                        )
                ids = torch.arange(min(rows, 17), device="cuda")
                tail = state.take_rows(lambda t: t.index_select(0, ids))
                self.assertEqual(tail.input.rows.shape[0], len(ids))
                for actual, expected in zip(tail.stats, state.stats):
                    torch.testing.assert_close(actual, expected[ids])


if __name__ == "__main__":
    unittest.main()
