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


def require_sm90_mega_mhc(deep_gemm):
    mega_mhc = getattr(deep_gemm, "mega_mhc", None)
    if 9 not in getattr(mega_mhc, "supported_architectures", ()):
        raise unittest.SkipTest(
            "requires a DeepGEMM build containing SM90 MegaMHC (#172)"
        )


class TestSM90MegaMHC(unittest.TestCase):
    def setUp(self):
        self.cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, True)
        self.platform = SimpleNamespace(
            is_sm90=True, is_sm100=False, is_blackwell=False
        )
        ctx = envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90.override(False)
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

    def test_single_switch_covers_cp_prefill_and_decode(self):
        fn = SimpleNamespace(supported_architectures=(9, 10))
        with patch.dict(sys.modules, {"deep_gemm": SimpleNamespace(mega_mhc=fn)}):
            for decode in (False, True):
                self.assertFalse(mhc._can_use_mega_mhc(self.cfg, decode))
            with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90.override(True):
                for cp in (False, True):
                    for decode in (False, True):
                        self.assertTrue(
                            mhc._can_use_mega_mhc(
                                self.cfg._replace(cp_prefill=cp), decode
                            )
                        )
                self.invariant.return_value = True
                for decode in (False, True):
                    self.assertFalse(mhc._can_use_mega_mhc(self.cfg, decode))

    def test_boundary_policy_is_cached_and_sm100_remains_prefill_only(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayerBase
        from sglang.srt.models.deepseek_v4_boundary import HcRead, LayerCall

        class BoundaryLayer(torch.nn.Module):
            mega_mhc_enabled_phases = DeepseekV4DecoderLayerBase.mega_mhc_enabled_phases

        norm = SimpleNamespace(
            cast_x_before_out_mul=False,
            variance_size_override=None,
            weight=torch.ones(5120, dtype=torch.bfloat16),
        )
        fn = SimpleNamespace(supported_architectures=(9, 10))
        for sm90 in (False, True):
            for enabled in (False, True):
                self.platform.is_sm90, self.platform.is_sm100 = sm90, not sm90
                layer = BoundaryLayer()
                layer.hc_cfg = self.cfg._replace(cp_prefill=False)
                layer.boundary_mhc_fusions, layer.engram = True, None
                layer.attn_hc = SimpleNamespace(cfg=layer.hc_cfg)
                layer.input_layernorm = norm
                layer.self_attn = SimpleNamespace(
                    accepts_mxfp8_swizzled_input=lambda: False,
                    accepts_deepgemm_mxfp8_input=lambda: False,
                )
                with (
                    self.subTest(sm90=sm90, enabled=enabled),
                    envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90.override(enabled),
                    envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(enabled),
                    patch.dict(
                        sys.modules, {"deep_gemm": SimpleNamespace(mega_mhc=fn)}
                    ),
                ):
                    self.assertEqual(
                        layer.mega_mhc_enabled_phases, (enabled, enabled and sm90)
                    )
                    with patch.object(
                        mhc,
                        "_can_use_mega_mhc",
                        side_effect=AssertionError("uncached eligibility"),
                    ):
                        for mode in (
                            ForwardMode.EXTEND,
                            ForwardMode.DECODE,
                            ForwardMode.TARGET_VERIFY,
                            ForwardMode.DRAFT_EXTEND_V2,
                        ):
                            batch = SimpleNamespace(forward_mode=mode)
                            nxt = (
                                HcRead(layer, True)
                                .bind(batch, LayerCall())
                                .next_boundary
                            )
                            self.assertEqual(
                                nxt.mega_mhc_enabled,
                                enabled and (sm90 or mhc.is_local_extend(batch)),
                            )

    def test_unsupported_shapes_and_unshifted_mhc_fall_back(self):
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90.override(True):
            for cfg in (
                self.cfg._replace(hidden=4096),
                self.cfg._replace(mult=2),
                self.cfg._replace(pre_from_prev=False),
            ):
                with self.subTest(cfg=cfg):
                    self.assertFalse(mhc._can_use_mega_mhc(cfg, False))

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

    def test_zero_rows_do_not_enter_megamhc(self):
        r = torch.empty(0, 4, 5120, dtype=torch.bfloat16)
        y = torch.empty(0, 5120, dtype=torch.bfloat16)
        coeff = (torch.empty(0, 4), torch.empty(0, 4), torch.empty(0, 4, 4))
        hc = SimpleNamespace(cfg=self.cfg)
        boundary = mhc.HcNextBoundary(None, False, True, hc=hc)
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
            envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90.override(True),
            patch.dict(sys.modules, {"deep_gemm": SimpleNamespace()}),
            self.assertRaisesRegex(RuntimeError, "does not advertise SM90"),
        ):
            mhc._can_use_mega_mhc(self.cfg, False)

    def test_replay_skips_unsupported_builds(self):
        """Unsupported builds skip before CUDA replay initialization."""
        for name, build in (
            ("missing_operator", SimpleNamespace()),
            ("missing_metadata", SimpleNamespace(mega_mhc=SimpleNamespace())),
            (
                "sm100_only",
                SimpleNamespace(
                    mega_mhc=SimpleNamespace(supported_architectures=(10,))
                ),
            ),
        ):
            with (
                self.subTest(build=name),
                self.assertRaisesRegex(unittest.SkipTest, "requires a DeepGEMM build"),
            ):
                require_sm90_mega_mhc(build)
        supported = SimpleNamespace(
            mega_mhc=SimpleNamespace(supported_architectures=(9, 10))
        )
        try:
            require_sm90_mega_mhc(supported)
        except unittest.SkipTest as exc:
            self.fail(f"an SM90-capable build must not skip: {exc}")

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
        "requires SM90",
    )
    def test_real_boundary_graph_replays_and_tail_stats(self):
        import deep_gemm

        require_sm90_mega_mhc(deep_gemm)
        torch.manual_seed(123)
        norm = mhc.RMSNorm(5120, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
        hc = mhc.HcSubLayer(
            self.cfg,
            torch.randn(24, 20480, device="cuda") * 0.01,
            torch.ones(3, device="cuda"),
            torch.zeros(24, device="cuda"),
            norm,
        )
        boundary = mhc.HcNextBoundary(norm, False, True, hc)
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_SM90.override(True):
            for rows in (4096, 32, 16):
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
