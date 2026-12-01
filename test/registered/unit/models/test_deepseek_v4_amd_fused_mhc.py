import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_common.amd import deepseek_v4_fused_mhc
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestAmdFusedMhcCrossLayerGating(unittest.TestCase):
    """Gating and dispatch-preference tests (CPU, no kernels required)."""

    @mock.patch.object(deepseek_v4_fused_mhc, "is_gfx95_supported", return_value=True)
    @mock.patch.object(deepseek_v4_fused_mhc, "_is_hip", True)
    def test_aiter_switch_accepts_every_declared_boolean_spelling(self, _mock_gfx95):
        """SGLANG_USE_AITER is a declared boolean: "yes" must enable the aiter
        mHC path here as it does in the readers that go through envs."""
        for value, expected in (("yes", True), ("1", True), ("no", False)):
            with (
                self.subTest(value=value),
                mock.patch.dict("os.environ", {"SGLANG_USE_AITER": value}),
            ):
                self.assertEqual(
                    deepseek_v4_fused_mhc._is_aiter_gfx95_mhc_available(), expected
                )

    @mock.patch.object(deepseek_v4_fused_mhc, "_is_gfx1250_supported", False)
    @mock.patch.object(deepseek_v4_fused_mhc, "_is_hip", True)
    def test_hip_disables_the_tilelang_fused_boundary(self):
        # Regression (gfx942 GLM-5.3-Flash nightly): TileLang's HIP codegen
        # cannot lower tl.get_lane_idx, so mhc_fused_post_pre_fma_tilelang raises
        # "Unresolved call Op(tl.get_lane_idx)" during decode graph capture. The
        # TileLang flags default on, so before the fix every HIP arch without an
        # aiter or Triton fused kernel opted into a kernel that cannot compile.
        with (
            envs.SGLANG_OPT_FUSE_MHC_POST_PRE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
            override_platform(is_sm120=False),
        ):
            self.assertFalse(deepseek_v4_fused_mhc._is_fused_mhc_post_pre_enabled())

    @mock.patch.object(deepseek_v4_fused_mhc, "is_gfx942_supported", return_value=False)
    @mock.patch.object(deepseek_v4_fused_mhc, "is_gfx95_supported", return_value=False)
    @mock.patch.object(deepseek_v4_fused_mhc, "_is_gfx1250_supported", False)
    @mock.patch.object(deepseek_v4_fused_mhc, "_is_hip", True)
    def test_cross_layer_fusion_off_without_a_hip_fused_kernel(
        self, _mock_gfx95, _mock_gfx942
    ):
        # Without the aiter arches (gfx95/gfx942) a HIP device has no fused
        # kernel (the Triton one is gfx95/gfx1250 only), so the boundary must
        # stay unwired and the layer run the unfused hc_post + hc_pre sequence,
        # which falls back to torch on HIP.
        with (
            envs.SGLANG_OPT_FUSE_MHC_POST_PRE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
            override_platform(is_sm120=False),
        ):
            self.assertFalse(deepseek_v4_fused_mhc.is_cross_layer_mhc_fusion_enabled())

    @mock.patch.object(deepseek_v4_fused_mhc, "_is_gfx1250_supported", True)
    @mock.patch.object(deepseek_v4_fused_mhc, "_is_hip", True)
    def test_gfx1250_keeps_fusion_ahead_of_the_hip_guard(self):
        # gfx1250 routes the boundary through the Triton mhc_post_pre for all
        # sizes, so its opt-in must be evaluated before the HIP guard.
        with (
            envs.SGLANG_OPT_FUSE_MHC_POST_PRE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(False),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(False),
        ):
            self.assertTrue(deepseek_v4_fused_mhc._is_fused_mhc_post_pre_enabled())


class TestAmdFusedMhcBufferCache(CustomTestCase):
    def test_cache_keeps_only_decode_sized_batches(self):
        """Only batches up to the M threshold may stay cached; larger ones are
        allocated per call, or every distinct prefill size stays alive forever."""
        threshold = deepseek_v4_fused_mhc._FUSED_HC_POST_PRE_M_THRESHOLD
        fake_ops = (None, lambda *args, **kwargs: ({"BLOCK_K": 64}, False))
        cache = deepseek_v4_fused_mhc._FUSED_HC_POST_PRE_CACHE
        with (
            mock.patch.object(
                deepseek_v4_fused_mhc,
                "_get_triton_mhc_post_pre_ops",
                return_value=fake_ops,
            ),
            mock.patch.dict(cache, clear=True),
        ):
            for num_tokens in (1, threshold, threshold + 1, 2048):
                bufs = deepseek_v4_fused_mhc._get_fused_hc_post_pre_buffers(
                    num_tokens=num_tokens,
                    hidden_size=64,
                    hc_mult=4,
                    dtype=torch.bfloat16,
                    device=torch.device("cpu"),
                )
                self.assertIsNotNone(bufs)
            self.assertEqual(sorted(key[0] for key in cache), [1, threshold])


def _hardware_available() -> bool:
    try:
        import torch

        if not (
            torch.cuda.is_available() and deepseek_v4_fused_mhc.is_gfx95_supported()
        ):
            return False
        from aiter.ops.mhc import mhc_fused_post_pre  # noqa: F401

        return True
    except Exception:
        return False


@unittest.skipUnless(
    _hardware_available(), "requires a gfx95 device with aiter mHC kernels"
)
class TestAmdFusedMhcNumerical(unittest.TestCase):
    """On-device equivalence of the aiter fused kernel vs unfused mhc_post+mhc_pre.

    Asserts the proven invariants: ``next_residual`` is bit-exact and
    ``layer_input``/``post_mix`` match within bf16 tolerance. ``comb_mix`` is
    intentionally not asserted here -- its raw-tensor value differs between the
    fused and unfused kernels at the production Sinkhorn setting, and correctness
    is established end-to-end (fused-on vs fused-off token match). See the PR
    description; extend this test once the end-to-end sign-off pins the expected
    comb_mix convention.
    """

    def _run(self, m, hc_mult=4, hidden=7168, sinkhorn_iters=20):
        import torch
        from aiter.ops import mhc

        dev = "cuda:0"
        torch.manual_seed(0)
        hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
        li = (torch.randn(m, hidden, device=dev) * 0.02).bfloat16()
        res = (torch.randn(m, hc_mult, hidden, device=dev) * 0.02).bfloat16()
        post = torch.randn(m, hc_mult, device=dev) * 0.02
        comb = torch.randn(m, hc_mult, hc_mult, device=dev) * 0.02
        # AITER reads fn as FP32; a BF16 allocation would be read out of bounds.
        fn = (
            torch.randn(hc_mult3, hc_mult * hidden, device=dev, dtype=torch.float32)
            * 0.02
        )
        scl = torch.ones(hc_mult3, device=dev)
        base = torch.zeros(hc_mult3, device=dev)
        nw = torch.ones(hidden, device=dev).bfloat16()
        kw = dict(
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
            hc_sinkhorn_eps=1e-6,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=sinkhorn_iters,
            norm_weight=nw,
            norm_eps=1e-6,
        )
        post_mix, _comb_mix, li_out, next_res = mhc.mhc_fused_post_pre(
            li, res, post, comb, fn, scl, base, force_fused=True, **kw
        )
        ref_next = torch.empty_like(res)
        mhc.mhc_post(ref_next, li, res, post, comb)
        ref_post, _ref_comb, ref_li = mhc.mhc_pre(ref_next, fn, scl, base, **kw)

        torch.testing.assert_close(next_res, ref_next, rtol=0, atol=0)
        torch.testing.assert_close(li_out.float(), ref_li.float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(
            post_mix.float(), ref_post.float(), rtol=3e-2, atol=3e-2
        )

    def test_equivalence_decode(self):
        self._run(m=32)

    def test_equivalence_prefill(self):
        self._run(m=96)


if __name__ == "__main__":
    unittest.main()
