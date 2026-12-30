"""The gfx950 one-launch mHC boundary against AITER's chain (hc_post, then hc_pre with
the fused norm)."""

import functools
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.layernorm import mhc
from sglang.kernels.ops.layernorm import mhc_post_pre_norm_gfx950 as kernel
from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

HC, HIDDEN = 4, 4096
MIX = (2 + HC) * HC
SETTINGS = dict(
    rms_eps=1e-5,
    hc_eps=1e-6,
    sinkhorn_iters=20,
    post_mult_value=2.0,
    out_norm_eps=1e-5,
)


def _operands(rows, seed):
    """hc_fn, and the kernel's operands with it packed: a sublayer output, the streams
    and coefficients of its read, and the parameters of the next read."""
    torch.manual_seed(seed)
    randn = functools.partial(torch.randn, device="cuda")
    hc_fn = (randn(MIX, HC * HIDDEN) * 0.01).to(torch.bfloat16).float()
    return hc_fn, SimpleNamespace(
        x=randn(rows, HIDDEN, dtype=torch.bfloat16),
        residual=randn(rows, HC * HIDDEN, dtype=torch.bfloat16),
        h_post=2.0 * torch.sigmoid(randn(rows, HC)),
        h_res=torch.softmax(randn(rows, HC, HC), dim=-1).flatten(1),
        hc_fn_packed=kernel.pack_hc_fn(hc_fn),
        hc_scale=torch.tensor([0.5, 0.25, 0.25], device="cuda"),
        hc_base=randn(MIX) * 0.5,
        out_norm_weight=torch.linspace(
            0.75, 1.25, HIDDEN, device="cuda", dtype=torch.bfloat16
        ),
    )


def _boundary(ops):
    return kernel.mhc_post_pre_norm(**vars(ops), **SETTINGS)


def _two_boundaries(ops):
    """A boundary, and the next one with the first read for its sublayer output."""
    first = _boundary(ops)
    read = dict(zip(("x", "residual", "h_res", "h_post"), first, strict=True))
    return *first, *_boundary(SimpleNamespace(**{**vars(ops), **read}))


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "requires one gfx950 GPU",
)
class TestMhcPostPreNormGfx950(CustomTestCase):
    def setUp(self):
        mhc._AITER_MHC_RUNTIME_DISABLED = False
        aiter = envs.SGLANG_USE_AITER.override(True)
        aiter.__enter__()
        self.addCleanup(aiter.__exit__, None, None, None)
        # A kernel that does not build would silently leave a model on the chain.
        self.assertTrue(
            kernel.supported(hc_mult=HC, hidden_size=HIDDEN, dtype=torch.bfloat16)
        )

    def test_matches_the_chain(self):
        """The streams must be the chain's bit for bit, since the two write them in
        turn; the read differs in fp32 summation order and in the sinkhorn's eps."""
        # Every team shape of the kernel, with a last set of 4 rows that is not full
        for rows in (1, 54, 121, 246, 325, 490, 650, 2050):
            with self.subTest(rows=rows):
                hc_fn, ops = _operands(rows, seed=rows)
                want_streams = mhc.hc_post(
                    ops.x, ops.residual, ops.h_post, ops.h_res, HC
                )
                *want_read, norm_fused = mhc.hc_pre(
                    want_streams,
                    hc_fn,
                    ops.hc_scale,
                    ops.hc_base,
                    HC,
                    out_norm_weight=ops.out_norm_weight,
                    **SETTINGS,
                )
                self.assertTrue(norm_fused, "the chain did not run in AITER")
                layer_input, streams, *coefficients = _boundary(ops)
                self.assertTrue(torch.equal(streams, want_streams))
                want_input, *want_coefficients = want_read
                torch.testing.assert_close(
                    layer_input, want_input, atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    coefficients, want_coefficients, atol=1e-3, rtol=1e-3
                )

    def test_equal_rows_get_equal_results(self):
        """The teams of a launch start with different columns. Their sums must not follow
        that order, or equal requests of a batch drift apart."""
        for rows in (54, 246, 384, 1024):
            with self.subTest(rows=rows):
                _, ops = _operands(1, seed=3)
                for name in ("x", "residual", "h_post", "h_res"):
                    setattr(ops, name, getattr(ops, name).repeat(rows, 1))
                for got in _boundary(ops):
                    self.assertTrue(torch.equal(got, got[:1].expand_as(got)))

    def test_graph_replay_reads_the_current_operands_and_weights(self):
        """A launch geometry, operand or message key fixed at capture would repeat the
        captured batch, and a weight load rewrites the packed hc_fn a graph holds."""
        for rows in (54, 246):
            with self.subTest(rows=rows):
                (_, live), (_, new) = _operands(rows, seed=1), _operands(rows, seed=2)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    got = _two_boundaries(live)
                for name, value in vars(new).items():
                    getattr(live, name).copy_(value)
                # Each boundary finds the messages of the one before it in its scratch.
                for _ in range(2):
                    graph.replay()
                for got_value, want in zip(got, _two_boundaries(new), strict=True):
                    self.assertTrue(torch.equal(got_value, want))

    def test_prefill_2l_matches_the_chain(self):
        """Two-launch register-resident hc_fn prefill (M=2048..16384) matches AITER."""
        self.assertTrue(
            kernel.prefill_2l_supported(
                hc_mult=HC, hidden_size=HIDDEN, dtype=torch.bfloat16
            )
        )
        for rows in (2048, 4097):
            with self.subTest(rows=rows):
                hc_fn, ops = _operands(rows, seed=rows)
                ops.hc_fn_prefill_2l = kernel.pack_hc_fn_prefill_2l(hc_fn)
                want_streams = mhc.hc_post(
                    ops.x, ops.residual, ops.h_post, ops.h_res, HC
                )
                *want_read, norm_fused = mhc.hc_pre(
                    want_streams,
                    hc_fn,
                    ops.hc_scale,
                    ops.hc_base,
                    HC,
                    out_norm_weight=ops.out_norm_weight,
                    **SETTINGS,
                )
                self.assertTrue(norm_fused)
                layer_input, streams, *coefficients = _boundary(ops)
                self.assertTrue(torch.equal(streams, want_streams))
                want_input, *want_coefficients = want_read
                torch.testing.assert_close(
                    layer_input, want_input, atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    coefficients, want_coefficients, atol=1e-3, rtol=1e-3
                )

    def test_lamport_ar_kernels_build_without_spill(self):
        """Fused TP8 Lamport AR + mHC kernels compile on gfx950 with zero spills."""
        import ctypes

        from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
        from sglang.kernels.ops.layernorm.mhc_post_pre_norm_gfx950 import (
            lamport_ar,
        )

        ks = lamport_ar._kernels()
        self.assertIsNotNone(ks)
        for name, k in ks.items():
            spill = ctypes.c_int()
            check_hip(
                hip_lib().hipFuncGetAttribute(ctypes.byref(spill), 3, k.fn),
                "hipFuncGetAttribute",
            )
            self.assertEqual(spill.value, 0, f"{name} spilled {spill.value} bytes")
        hc_fn, _ = _operands(1, seed=1)
        packed = lamport_ar.pack_hc_fn_lamport(hc_fn)
        self.assertEqual(tuple(packed.shape), (256, 3, 64, 8))
        self.assertEqual(packed.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
