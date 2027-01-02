"""The ROCm mHC boundary, its gfx950 prefill regime and the norm hosting its sinkhorn match the unfused forms."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn, mhc_combine
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.mhc import hc_split_sinkhorn_torch
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")
# gfx942 takes the boundary with SGLANG_HIP_GFX942_MHC_BOUNDARY
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


HC, H = 4, 5120
MIX = (2 + HC) * HC
ITERS, RMS_EPS, HC_EPS = 20, 1e-20, 1e-6
_IS_HIP = is_hip()


def _params(device):
    g = torch.Generator(device="cpu").manual_seed(0)
    hc_fn = (torch.randn(MIX, HC * H, generator=g) * 0.02).to(device)
    hc_scale = torch.tensor([0.7, 1.3, 0.9]).to(device)
    hc_base = (torch.randn(MIX, generator=g) * 0.3).to(device)
    return hc_fn, hc_scale, hc_base


def _ref_coefficients(residual, hc_fn, hc_scale, hc_base):
    """fp64 mixing statistics, then the in-tree torch sinkhorn."""
    x = residual.flatten(1).double()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = ((x @ hc_fn.double().T) * rsqrt).float().unsqueeze(1)
    pre, post, comb = hc_split_sinkhorn_torch(
        mixes, hc_scale, hc_base, HC, ITERS, HC_EPS
    )
    return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)


def _ref_post(x, residual, post, comb):
    out = post.unsqueeze(-1) * x.float().unsqueeze(1) + (
        comb.unsqueeze(-1) * residual.float().unsqueeze(2)
    ).sum(dim=1)
    return out.to(residual.dtype)


def _boundary(*args, **kwargs):
    """The boundary with its reduce + sinkhorn materialized: (residual_out, y, pre, post, comb)."""
    from sglang.kernels.ops.layernorm.mhc_boundary_hip import hc_boundary_fused_deferred

    residual_out, y, coefficients = hc_boundary_fused_deferred(*args, **kwargs)
    return (residual_out, y, *coefficients.tensors())


def _all_equal(a, b):
    return all((u is None and v is None) or torch.equal(u, v) for u, v in zip(a, b))


def _assert_collapse(test, y, y_ref):
    """y against mhc_combine: bitwise on gfx950. Elsewhere mhc_combine's `acc += pk * xv`
    contracts into an FMA while the boundary keeps FMA contraction off, so an element may
    land one bf16 ulp away."""
    if is_gfx95_supported():
        test.assertTrue(torch.equal(y, y_ref))
        return
    ulp = (y.view(torch.int16).int() - y_ref.view(torch.int16).int()).abs()
    test.assertLessEqual(int(ulp.max()), 1)


def _boundary_inputs(m, seed, hc_fn, hc_scale, hc_base):
    """A sublayer's x and residual with the coefficients the previous sinkhorn produced."""
    torch.manual_seed(seed)
    residual = torch.randn(m, HC, H, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
    pre_prev, post_in, comb_in = hc_mix_stats_sinkhorn(
        residual.flatten(1), hc_fn, hc_scale, hc_base, HC, ITERS, RMS_EPS, HC_EPS
    )
    return x, residual, post_in, comb_in, pre_prev


@unittest.skipUnless(_IS_HIP, "hc_boundary_fused is the ROCm path")
class TestHcBoundaryFused(CustomTestCase):
    def setUp(self):
        self.fused = _boundary
        self.hc_fn, self.hc_scale, self.hc_base = _params("cuda")

    def _run(self, x, residual, post_in, comb_in, pre_prev):
        return self.fused(
            x,
            residual,
            post_in,
            comb_in,
            pre_prev,
            self.hc_fn,
            self.hc_scale,
            self.hc_base,
            HC,
            ITERS,
            RMS_EPS,
            HC_EPS,
        )

    def _inputs(self, m, seed):
        return _boundary_inputs(m, seed, self.hc_fn, self.hc_scale, self.hc_base)

    def test_matches_torch_forms(self):
        for m in (1, 33):
            x, residual, post_in, comb_in, pre_prev = self._inputs(m, m)
            res_out, y, pre, post, comb = self._run(
                x, residual, post_in, comb_in, pre_prev
            )
            # a differently contracted fp32 chain rounded to bf16: one bf16 ulp, with an
            # absolute floor where the sum cancelled to near zero
            ref_res = _ref_post(x, residual, post_in, comb_in)
            self.assertEqual(res_out.dtype, ref_res.dtype)
            ulp = (
                res_out.view(torch.int16).int() - ref_res.view(torch.int16).int()
            ).abs()
            near_zero = (res_out.float() - ref_res.float()).abs() <= 2.0**-18
            self.assertTrue(
                bool(((ulp <= 1) | near_zero).all()),
                f"m={m}: {int(((ulp > 1) & ~near_zero).sum())} elements beyond one bf16 ulp",
            )
            # The collapse of the stored residual, as mhc_combine computes it.
            y_ref = mhc_combine(res_out.flatten(1), pre_prev, HC, torch.bfloat16)
            _assert_collapse(self, y, y_ref)
            # Coefficients of the stored residual against fp64.
            ref = _ref_coefficients(res_out, self.hc_fn, self.hc_scale, self.hc_base)
            for got, want in zip((pre, post, comb), ref):
                self.assertLess((got - want).abs().max().item(), 1e-4)

    def test_without_pending_post_reads_the_residual(self):
        """With no pending hc_post the kernel reads the copies from residual, not from x."""
        _, residual, _, _, pre_prev = self._inputs(33, 5)
        res_out, y, pre, post, comb = self._run(None, residual, None, None, pre_prev)
        self.assertIsNone(res_out)
        y_ref = mhc_combine(residual.flatten(1), pre_prev, HC, torch.bfloat16)
        _assert_collapse(self, y, y_ref)
        ref = _ref_coefficients(residual, self.hc_fn, self.hc_scale, self.hc_base)
        for got, want in zip((pre, post, comb), ref):
            self.assertLess((got - want).abs().max().item(), 1e-4)

    def test_repeatable_and_batch_invariant(self):
        x, residual, post_in, comb_in, pre_prev = self._inputs(300, 7)
        full = self._run(x, residual, post_in, comb_in, pre_prev)
        for rows in ([0], [299], list(range(0, 300, 7))):
            idx = torch.tensor(rows, device="cuda")
            sub = self._run(
                x[idx].contiguous(),
                residual[idx].contiguous(),
                post_in[idx].contiguous(),
                comb_in[idx].contiguous(),
                pre_prev[idx].contiguous(),
            )
            self.assertTrue(_all_equal(sub, [t[idx] for t in full]), rows)

    def test_mix_stats_sinkhorn_is_batch_invariant(self):
        """HIP hc_mix_stats_sinkhorn keeps one row tile at every M, so a row's result is batch invariant."""
        residual = self._inputs(300, 1)[1].flatten(1)
        args = (self.hc_fn, self.hc_scale, self.hc_base, HC, ITERS, RMS_EPS, HC_EPS)
        full = hc_mix_stats_sinkhorn(residual, *args)
        for rows in ([0], list(range(0, 300, 7))):
            idx = torch.tensor(rows, device="cuda")
            sub = hc_mix_stats_sinkhorn(residual[idx].contiguous(), *args)
            self.assertTrue(_all_equal(sub, [t[idx] for t in full]), rows)


@unittest.skipUnless(_IS_HIP, "hc_boundary_fused is the ROCm path")
class TestHcBoundaryEligibility(CustomTestCase):
    """init_decoder_layer offers the boundary only at the widths its kernel takes."""

    def _offered(self, hidden_size):
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip

        layer = SimpleNamespace(
            hidden_size=hidden_size, hc_mult=HC, hc_pre_from_prev_sublayer=True
        )
        # gfx950 always offers the boundary; gfx942 with SGLANG_HIP_GFX942_MHC_BOUNDARY
        with patch.object(deepseek_v4_hip, "GFX942_MHC_BOUNDARY", True):
            deepseek_v4_hip.init_decoder_layer(layer, None)
        return layer.hc_boundary_fused

    def test_partial_last_tile_stays_unfused(self):
        """A hidden size with a partial last tile (5152 is 80 tiles and 32 columns) keeps
        the unfused path; the boundary kernel asserts whole tiles."""
        self.assertTrue(self._offered(H))
        self.assertFalse(self._offered(H + 32))


@unittest.skipUnless(_IS_HIP, "rmsnorm_with_sinkhorn is the ROCm path")
class TestRmsnormWithSinkhorn(CustomTestCase):
    """The norm launch hosting the boundary's reduce + sinkhorn."""

    def setUp(self):
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
            hc_boundary_fused_deferred,
            rmsnorm_with_sinkhorn,
        )
        from sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95 import (
            rmsnorm_fake_quant_fp8,
        )

        self.fused = _boundary
        self.deferred = hc_boundary_fused_deferred
        self.hosted = rmsnorm_with_sinkhorn
        self.norm = rmsnorm_fake_quant_fp8
        self.hc_fn, self.hc_scale, self.hc_base = _params("cuda")
        self.weight = (torch.rand(H, device="cuda") + 0.5).to(torch.bfloat16)

    def _boundary(self, fn, m, seed):
        x, residual, post_in, comb_in, pre_prev = _boundary_inputs(
            m, seed, self.hc_fn, self.hc_scale, self.hc_base
        )
        return fn(
            x,
            residual,
            post_in,
            comb_in,
            pre_prev,
            self.hc_fn,
            self.hc_scale,
            self.hc_base,
            HC,
            ITERS,
            RMS_EPS,
            HC_EPS,
        )

    def test_matches_standalone_launches(self):
        for emit_fp8, fake_quant in ((False, True), (True, True), (False, False)):
            res, y, pre, post, comb = self._boundary(self.fused, 1, 1)
            quant, norm = self.norm(y, self.weight, 1e-6, emit_fp8=emit_fp8)
            res2, y2, coefficients = self._boundary(self.deferred, 1, 1)
            self.assertFalse(coefficients.materialized)
            quant2, norm2 = self.hosted(
                y2,
                self.weight,
                1e-6,
                coefficients,
                emit_fp8=emit_fp8,
                fake_quant=fake_quant,
            )
            self.assertTrue(coefficients.materialized)
            self.assertTrue(_all_equal((res, y, norm), (res2, y2, norm2)))
            self.assertTrue(_all_equal((pre, post, comb), coefficients.tensors()))
            if not fake_quant:
                self.assertIsNone(quant2)
            elif emit_fp8:
                self.assertTrue(torch.equal(quant.q, quant2.q))
                self.assertTrue(torch.equal(quant.scale, quant2.scale))
            else:
                self.assertTrue(torch.equal(quant.x, quant2.x))


def _prefill_available():
    if not is_hip() or not torch.cuda.is_available():
        return False
    from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
        _hc_boundary_prefill_available,
    )

    return _hc_boundary_prefill_available()


@unittest.skipUnless(_prefill_available(), "the prefill boundary kernel needs gfx950")
class TestHcBoundaryPrefill(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
            _hc_boundary_partials,
        )

        self.partials = _hc_boundary_partials
        self.hc_fn, self.hc_scale, self.hc_base = _params("cuda")

    def _inputs(self, m, seed):
        return _boundary_inputs(m, seed, self.hc_fn, self.hc_scale, self.hc_base)

    def _raw(self, x, residual, post_in, comb_in, pre_prev, prefill):
        """Both launches' raw outputs: (residual_out, y, part_mix, part_sq)."""
        has_post = x is not None
        residual_out = torch.empty_like(residual) if has_post else None
        y = (
            torch.empty((residual.shape[0], H), dtype=residual.dtype, device="cuda")
            if pre_prev is not None
            else None
        )
        part_mix, part_sq = self.partials(
            x,
            residual,
            post_in,
            comb_in,
            pre_prev,
            self.hc_fn,
            residual_out,
            y,
            hc_mult=HC,
            prefill=prefill,
        )
        return residual_out, y, part_mix, part_sq

    def test_matches_decode_kernel_bitwise(self):
        # a single row, full row blocks (4096) and a partial last block (4101)
        for m in (1, 4096, 4101):
            x, residual, post_in, comb_in, pre_prev = self._inputs(m, m)
            decode = self._raw(x, residual, post_in, comb_in, pre_prev, False)
            prefill = self._raw(x, residual, post_in, comb_in, pre_prev, True)
            self.assertTrue(_all_equal(prefill, decode), f"post+combine M={m}")
            decode = self._raw(None, residual, None, None, None, False)
            prefill = self._raw(None, residual, None, None, None, True)
            self.assertTrue(_all_equal(prefill, decode), f"stats-only M={m}")


if __name__ == "__main__":
    unittest.main()
