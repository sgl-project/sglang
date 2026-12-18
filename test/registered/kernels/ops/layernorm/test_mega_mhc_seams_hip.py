"""gfx950 Mega-mHC seams match the unfused combine, RMSNorm and Sinkhorn mixes they replace."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

HC, H = 4, 5120
MIX = (2 + HC) * HC


def _sublayer(seed):
    """A DeepSeek-V4.1 hyper-connection (hc_mult 4, hidden 5120) with random weights."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    norm = RMSNorm(H, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    norm.weight.data.copy_(torch.rand(H, generator=g) + 0.5)
    cfg = mhc.HcConfig(
        mult=HC,
        sinkhorn_iters=20,
        eps=1e-6,
        rms_eps=1e-6,
        hidden=H,
        pre_from_prev=True,
        cp_prefill=False,
    )
    return mhc.HcSubLayer(
        cfg=cfg,
        fn=(torch.randn(MIX, HC * H, generator=g) * 0.02).to(device="cuda"),
        scale=torch.tensor([0.7, 1.3, 0.9], device="cuda"),
        base=(torch.randn(MIX, generator=g) * 0.3).to(device="cuda"),
        norm=norm,
    )


def _assert_seam_close(actual, expected):
    """The normalized rows within bf16 rounding of the unfused path, the mixes within
    the fp32 noise of the two projections."""
    (rows, stats), (expected_rows, expected_stats) = actual, expected
    torch.testing.assert_close(
        rows.float(), expected_rows.float(), atol=3e-2, rtol=3e-2
    )
    for name, value, expected_value in zip(
        ("pre", "post", "comb"), stats, expected_stats
    ):
        torch.testing.assert_close(
            value, expected_value, atol=1e-4, rtol=1e-3, msg=name
        )


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "Mega-mHC is the gfx950 path")
class TestMegaMhcSeams(CustomTestCase):
    def test_closed_seam_matches_combine_norm_and_mixes(self):
        """Layer 0 (identity pre) and the Engram layers (carried pre) run one no-post
        launch instead of the combine, the RMSNorm and the Sinkhorn mixes."""
        hc = _sublayer(seed=0)
        for rows in (7, 2048):
            g = torch.Generator(device="cpu").manual_seed(rows)
            residual = torch.randn(rows, HC, H, generator=g).to(
                device="cuda", dtype=torch.bfloat16
            )
            carried_pre = torch.rand(rows, HC, generator=g).to(device="cuda")
            for name, pre in (("identity", None), ("carried", carried_pre)):
                with self.subTest(rows=rows, pre=name):
                    expected = (
                        mhc.combine(
                            hc=hc, state=mhc.HcState(streams=residual, pre=pre)
                        ),
                        mhc.mix_stats(hc=hc, x=residual),
                    )
                    out = mhc.mega_closed_seam(
                        hc=hc,
                        state=mhc.HcState(streams=residual, pre=pre),
                        extend=True,
                    )
                    _assert_seam_close((out.input.rows, out.stats), expected)

    def _assert_passes_through(self, hc, state, extend=True):
        streams = state.streams
        out = mhc.mega_closed_seam(hc=hc, state=state, extend=extend)
        self.assertIs(out, state)
        self.assertIs(out.streams, streams)

    def test_closed_seam_passes_a_pending_post_through(self):
        """A post the fused HIP boundary left outstanding is not a residual to open."""
        residual = torch.zeros(7, HC, H, device="cuda", dtype=torch.bfloat16)
        pending = mhc.HcPending(
            rows=residual[:, 0],
            residual=residual,
            post=torch.zeros(7, HC, device="cuda"),
            comb=torch.zeros(7, HC, HC, device="cuda"),
        )
        self._assert_passes_through(
            hc=_sublayer(seed=0), state=mhc.HcState(streams=pending)
        )

    def test_closed_seam_passes_states_it_cannot_open_through(self):
        """Decode and verify steps, an input or a triplet a previous post already
        built, and an empty batch keep the unfused path."""
        residual = torch.zeros(7, HC, H, device="cuda", dtype=torch.bfloat16)
        stats = (
            torch.zeros(7, HC, device="cuda"),
            torch.zeros(7, HC, device="cuda"),
            torch.zeros(7, HC, HC, device="cuda"),
        )
        cases = {
            "not extend": (mhc.HcState(streams=residual), False),
            "input set": (
                mhc.HcState(streams=residual, input=mhc.HcNormed(residual[:, 0])),
                True,
            ),
            "stats set": (mhc.HcState(streams=residual, stats=stats), True),
            "zero rows": (mhc.HcState(streams=residual[:0]), True),
        }
        hc = _sublayer(seed=0)
        for name, (state, extend) in cases.items():
            with self.subTest(name):
                self._assert_passes_through(hc=hc, state=state, extend=extend)

    def test_closed_seam_gate_needs_the_switch_and_a_fusable_norm(self):
        hc = _sublayer(seed=0)
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(False):
            self.assertFalse(mhc.can_use_mega_closed_seam(hc))
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True):
            self.assertTrue(mhc.can_use_mega_closed_seam(hc))
            hc.norm.weight.data = hc.norm.weight.data.float()
            self.assertFalse(mhc.can_use_mega_closed_seam(hc))


if __name__ == "__main__":
    unittest.main()
