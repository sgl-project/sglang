"""Tests for the VibeCUDA mHC statistics + Sinkhorn boundary on SM100/SM103.

``hc_stats_sinkhorn`` replaces ``hc_mix_stats`` followed by the split/Sinkhorn
coefficient stage of ``mhc.py`` across all row counts, so the references here
are the fp64 mixing statistics plus the in-tree ``hc_split_sinkhorn_torch``, and
the serving-path ``deepseek_v4_mhc.mix_stats`` switch-off baseline.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mhc import hc_split_sinkhorn_torch

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

HC, HID = 4, 5120
MIX = (2 + HC) * HC
ITERS, RMS_EPS, HC_EPS = 20, 1e-20, 1e-6
RTOL = ATOL = 5e-6

# The dispatch has four regimes: the decode-tier single-wave form (M <= 32), the
# cp.async split-K projection, the persistent projection whose completion pool
# closes rows in the same launch, and the persistent projection with a separate
# statistics epilogue. These row counts straddle every regime boundary and
# include shapes outside the primary serving tiers (e.g. M=3, 64, 20000).
_ROWS = [
    1,
    3,
    5,
    16,
    17,
    32,
    33,
    64,
    127,
    128,
    216,
    511,
    512,
    513,
    1024,
    1025,
    4096,
    20000,
]

_SM10X_SUPPORTED = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
    (10, 0),
    (10, 3),
)

pytestmark = pytest.mark.skipif(
    not _SM10X_SUPPORTED,
    reason="hc_stats_sinkhorn targets NVIDIA SM100/SM103 only",
)


def _params(device, seed=0):
    # Same parameter regime as the in-tree mHC baseline tests
    # (test_mhc_kernels.py `_mhc_mix_inputs`): weight * 0.01, scale [0.5, 0.25,
    # 0.25], base randn(24).
    g = torch.Generator(device="cpu").manual_seed(seed)
    hc_fn = (torch.randn(MIX, HC * HID, generator=g) * 0.01).to(device)
    hc_scale = torch.tensor([0.5, 0.25, 0.25]).to(device)
    hc_base = torch.randn(MIX, generator=g).to(device)
    return hc_fn, hc_scale, hc_base


def _residual(m, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((m, HC, HID), generator=g) * 0.5
    return x.to("cuda", torch.bfloat16)


def _ref_fp64(residual, hc_fn, hc_scale, hc_base):
    """fp64 mixing statistics, then the in-tree torch Sinkhorn."""
    x = residual.flatten(1).double()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = ((x @ hc_fn.double().T) * rsqrt).float().unsqueeze(1)
    pre, post, comb = hc_split_sinkhorn_torch(
        mixes, hc_scale, hc_base, HC, ITERS, HC_EPS
    )
    return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)


class TestHcStatsSinkhorn:
    @pytest.fixture(autouse=True)
    def _setup(self):
        from sglang.kernels.ops.layernorm.mhc_stats_sinkhorn import (
            hc_stats_sinkhorn,
        )

        self.op = hc_stats_sinkhorn
        self.hc_fn, self.hc_scale, self.hc_base = _params("cuda", seed=0)

    def _run(self, residual, hc_fn=None, hc_scale=None, hc_base=None):
        return self.op(
            residual,
            self.hc_fn if hc_fn is None else hc_fn,
            self.hc_scale if hc_scale is None else hc_scale,
            self.hc_base if hc_base is None else hc_base,
            RMS_EPS,
            HC_EPS,
            ITERS,
        )

    @pytest.mark.parametrize("m", _ROWS)
    def test_matches_fp64_reference(self, m):
        residual = _residual(m, m)
        got = self._run(residual)
        want = _ref_fp64(residual, self.hc_fn, self.hc_scale, self.hc_base)
        for name, g, w in zip(("pre", "post", "comb"), got, want):
            assert g.dtype == torch.float32, name
            assert g.shape == w.shape, name
            torch.testing.assert_close(g, w, rtol=RTOL, atol=ATOL)

    def test_weight_rewritten_in_place_is_reprojected(self):
        """Rewriting ``hc_fn`` at the same address must change every output."""
        residual = _residual(216, 216)
        before = self._run(residual)
        self.hc_fn.mul_(1.5).add_(0.01)
        after = self._run(residual)
        want = _ref_fp64(residual, self.hc_fn, self.hc_scale, self.hc_base)
        for name, g, w, b in zip(("pre", "post", "comb"), after, want, before):
            assert (g - b).abs().max().item() > 1e-4, f"{name} did not move"
            torch.testing.assert_close(g, w, rtol=RTOL, atol=ATOL)

    def test_multiple_weights_and_multilayer_graph_replay(self):
        """Distinct layer weights must keep independent weight planes in eager
        execution and inside a single multi-layer CUDA Graph capture/replay."""
        w1, s1, b1 = _params("cuda", seed=11)
        w2, s2, b2 = _params("cuda", seed=22)
        residual = _residual(24, 99)

        want1 = _ref_fp64(residual, w1, s1, b1)
        want2 = _ref_fp64(residual, w2, s2, b2)

        # Warmup both layers on a side stream so weight planes are populated
        # before capture (matching production CUDA Graph warmup).
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._run(residual, w1, s1, b1)
                self._run(residual, w2, s2, b2)
        torch.cuda.current_stream().wait_stream(side)

        eager1 = self._run(residual, w1, s1, b1)
        eager2 = self._run(residual, w2, s2, b2)
        for g, w in zip(eager1, want1):
            torch.testing.assert_close(g, w, rtol=RTOL, atol=ATOL)
        for g, w in zip(eager2, want2):
            torch.testing.assert_close(g, w, rtol=RTOL, atol=ATOL)
        assert (eager1[2] - eager2[2]).abs().max().item() > 1e-3

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out1 = self._run(residual, w1, s1, b1)
            g_out2 = self._run(residual, w2, s2, b2)
        graph.replay()
        torch.cuda.synchronize()
        for g, e in zip(g_out1, eager1):
            torch.testing.assert_close(g, e, rtol=0, atol=0)
        for g, e in zip(g_out2, eager2):
            torch.testing.assert_close(g, e, rtol=0, atol=0)

    def test_rejects_inputs_outside_the_contract(self):
        """A non-fast-path input must raise, not silently take another backend."""
        residual = _residual(64, 64)
        with pytest.raises(TypeError):
            self._run(residual.float())
        with pytest.raises(ValueError):
            self._run(residual.flatten(1))
        with pytest.raises(ValueError):
            self._run(residual.transpose(0, 1).contiguous())
        with pytest.raises(ValueError):
            self.op(
                residual,
                self.hc_fn.half(),
                self.hc_scale,
                self.hc_base,
                RMS_EPS,
                HC_EPS,
                ITERS,
            )

    def test_empty_batch_returns_empty_outputs(self):
        residual = torch.empty((0, HC, HID), device="cuda", dtype=torch.bfloat16)
        pre, post, comb = self._run(residual)
        assert tuple(pre.shape) == (0, HC)
        assert tuple(post.shape) == (0, HC)
        assert tuple(comb.shape) == (0, HC, HC)

    @pytest.mark.parametrize("m", [24, 512, 2048])
    def test_outputs_are_fp32_and_distinct_buffers(self, m):
        residual = _residual(m, m)
        pre, post, comb = self._run(residual)
        ptrs = {pre.data_ptr(), post.data_ptr(), comb.data_ptr()}
        assert len(ptrs) == 3, "the three outputs must not alias"
        assert all(t.dtype == torch.float32 for t in (pre, post, comb))
        # Every element is written: pre/post are bounded by the sigmoid gates and
        # comb is a normalized doubly-stochastic block, so none can carry an
        # uninitialized value.
        assert bool(((pre > HC_EPS) & (pre < 1 + HC_EPS)).all())
        assert bool(((post > 0) & (post < 2)).all())
        assert bool((comb > HC_EPS).all())

    @pytest.mark.parametrize("m", [24, 512])
    def test_stream_and_graph_replay_match_eager(self, m):
        """Two distinct graph pools with different M values are captured back to
        back and replayed in reverse order to catch leaked dispatch or scratch
        state."""
        residual = _residual(m, m)
        eager = self._run(residual)

        graphed = {}
        for rows in (m, 2 * m):
            r = _residual(rows, rows)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._run(r)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._run(r)
            graphed[rows] = (graph, out, r)

        for rows in (2 * m, m):
            graph, out, r = graphed[rows]
            graph.replay()
            want = self._run(r)
            for g, w in zip(out, want):
                torch.testing.assert_close(g, w, rtol=0, atol=0)
        torch.cuda.synchronize()
        for g, w in zip(graphed[m][1], eager):
            torch.testing.assert_close(g, w, rtol=0, atol=0)

    @pytest.mark.parametrize("m", [24, 216, 1024, 4096])
    def test_mix_stats_serving_switch_matches_baseline(self, m):
        """Production ``deepseek_v4_mhc.mix_stats`` matches the compensated
        default path when ``SGLANG_OPT_VIBECUDA_HC_STATS_SINKHORN`` is toggled."""
        from sglang.kernels.ops.layernorm import mhc as mhc_kernels
        from sglang.srt.environ import envs
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models import deepseek_v4_mhc as model_mhc

        cfg = model_mhc.HcConfig(
            mult=HC,
            sinkhorn_iters=ITERS,
            eps=HC_EPS,
            rms_eps=RMS_EPS,
            hidden=HID,
            pre_from_prev=True,
            cp_prefill=False,
        )
        hc = model_mhc.HcSubLayer(
            cfg=cfg,
            fn=self.hc_fn,
            scale=self.hc_scale,
            base=self.hc_base,
            norm=RMSNorm(HID).cuda(),
            tf32_parts=mhc_kernels.split_tf32_hc_weight(self.hc_fn),
            bf16_parts=mhc_kernels.split_bf16_hc_weight(self.hc_fn),
        )
        residual = _residual(m, 3000 + m)
        with envs.SGLANG_OPT_VIBECUDA_HC_STATS_SINKHORN.override(False):
            off = model_mhc.mix_stats(hc, residual)
        with envs.SGLANG_OPT_VIBECUDA_HC_STATS_SINKHORN.override(True):
            on = model_mhc.mix_stats(hc, residual)
        for name, a, b in zip(("pre", "post", "comb"), on, off):
            torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL, msg=name)
