"""Producer-level validation of the bpreshuffle fp8-scale no-copy path (gfx95, gfx942).

The CPU tests in ``test_fp8_bpreshuffle_scale.py`` only prove that the stride
reinterpret recovers a *fabricated* ``transpose_scale=True`` layout. They cannot
catch the real AITER producers ignoring or mis-implementing ``transpose_scale``.
These tests invoke the two producers the optimization actually routes through --
``fused_clamp_act_mul`` (MoE down) and ``fused_flatten_fp8_group_quant`` (MLA
o_proj) -- and prove, on real kernels, that the two producer paths are
equivalent:

    transpose_scale=True  + view_aiter_fused_rms_transposed_fp8_scale   (the optimized path)
    transpose_scale=False + materialize_bpreshuffle_fp8_scale   (the row-major path)

For M(tokens) >= 2 they must agree bit-for-bit on the quantized output and on the
scale *values* after relayout, with the no-copy path landing on the bpreshuffle
``(1, M)`` column-major stride and sharing the producer's storage. M == 1 is the
materialize-only fallback (``emit_transposed_bpreshuffle_scale`` gates the
transposed emit on M >= 2); we pin that its materialized scale is well-formed.

What each architecture guards:

- gfx95 (MI35X): both producers, as above.
- gfx942 (MI300X): the ``fused_clamp_act_mul`` producer, as above. The same no-copy
  scale feeds a ``down_proj`` whose weight was preshuffled for the CK GEMM, so two
  more cases run there: the GEMM output through
  ``aiter_w8a8_block_fp8_linear(bpreshuffled=True)`` must be the same for both
  scale layouts, and a real ``DeepseekV2MLP`` must hand a preshuffled and a
  plain-layout ``down_proj`` each the scale layout its GEMM reads.

Requires a gfx95 (MI35X) or gfx942 (MI300X) GPU with aiter; skips otherwise.
"""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8_utils import (
    emit_transposed_bpreshuffle_scale,
    materialize_bpreshuffle_fp8_scale,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.srt.utils.device import is_gfx95_supported, is_gfx942_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_GROUP_SIZE = 128


@unittest.skipUnless(
    is_hip() and (is_gfx95_supported() or is_gfx942_supported()),
    "bpreshuffle fp8-scale no-copy is a gfx95 (MI35X) / gfx942 (MI300X) + aiter "
    "optimization",
)
class TestBpreshuffleProducerScaleNoCopy(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from aiter import dtypes  # noqa: F401
            from aiter.ops.triton.fused_fp8_quant import (  # noqa: F401
                fused_flatten_fp8_group_quant,
            )
            from aiter.ops.triton.fusions.fused_clamp_act_mul import (  # noqa: F401
                fused_clamp_act_mul,
            )
        except Exception as err:  # pragma: no cover - env-dependent
            raise unittest.SkipTest(f"aiter producers unavailable: {err}")
        cls.device = "cuda"  # torch maps "cuda" onto the ROCm HIP device

    def setUp(self):
        torch.manual_seed(0)

    # --- producer adapters: run the producer and normalize to (q, scale) ------

    def _run_fused_clamp_act_mul(self, m, transpose_scale):
        from aiter import dtypes
        from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul

        inter = 4 * _GROUP_SIZE  # G = 4 groups
        gate_up = torch.randn(m, 2 * inter, device=self.device, dtype=torch.bfloat16)
        q, scale = fused_clamp_act_mul(
            gate_up,
            swiglu_limit=7.0,
            activation="silu",
            dtype_quant=dtypes.fp8,
            transpose_scale=transpose_scale,
        )
        return q, scale, gate_up

    def _run_fused_flatten_fp8_group_quant(self, m, transpose_scale):
        from aiter.ops.triton.fused_fp8_quant import fused_flatten_fp8_group_quant

        heads, dim = 8, _GROUP_SIZE  # heads*dim = 1024 -> G = 8 groups
        buf = torch.randn(m, heads, dim, device=self.device, dtype=torch.bfloat16)
        out = fused_flatten_fp8_group_quant(
            buf,
            group_size=_GROUP_SIZE,
            dtype_quant=torch.float8_e4m3fn,
            transpose_scale=transpose_scale,
        )
        return out[0], out[1], buf

    def _gfx942_mlp(self, plain_down_proj):
        """A real ``DeepseekV2MLP`` on 128x128 block-FP8 linears, processed as at load;
        ``plain_down_proj`` keeps ``down_proj`` out of the load-time preshuffle."""
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.deepseek_v2 import DeepseekV2MLP
        from sglang.test.layer_ut_utils import init_single_process_dist

        init_single_process_dist()
        quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[_GROUP_SIZE, _GROUP_SIZE],
        )
        with set_default_torch_dtype(torch.bfloat16):
            mlp = DeepseekV2MLP(
                4 * _GROUP_SIZE,
                4 * _GROUP_SIZE,
                "silu",
                quant_config=quant_config,
                reduce_results=False,
                swiglu_limit=7.0,
                allow_fused_down=False,
            ).cuda()
        mlp.down_proj.keep_plain_weight_layout = plain_down_proj
        with torch.no_grad():
            for layer in (mlp.gate_up_proj, mlp.down_proj):
                weight = torch.randn(layer.weight.shape, device=self.device) * 20
                layer.weight.copy_(weight.to(torch.float8_e4m3fn))
                layer.weight_scale_inv.fill_(1e-3)
                layer.quant_method.process_weights_after_loading(layer)
        return mlp

    def _assert_producer_paths_equivalent(self, run_producer, name):
        for m in (1, 2, 8, 16):
            with self.subTest(producer=name, m=m):
                # Row-major path (transpose_scale=False) + materialize. This is
                # the path M == 1 takes in production, so it must always be valid.
                torch.manual_seed(m)
                q_f, s_f, _ = run_producer(m, transpose_scale=False)
                mat = materialize_bpreshuffle_fp8_scale(s_f)
                self.assertEqual(mat.dim(), 2)
                self.assertEqual(mat.shape[0], m)

                if not emit_transposed_bpreshuffle_scale(m, on_bpreshuffle_gfx95=True):
                    # M == 1: the transposed emit is skipped by design. At M == 1 the
                    # [1, G] row-major and [G, 1] column-major byte orders coincide,
                    # so materialize is a no-op that keeps the natural (G, 1) stride
                    # (NOT the (1, M) column-major stride taken for M >= 2) while
                    # sharing storage; the scale values must survive intact.
                    self.assertEqual(m, 1)
                    self.assertEqual(mat.stride(), (s_f.shape[1], 1))  # (G, 1)
                    self.assertTrue(torch.equal(mat, s_f))
                    continue

                # M >= 2: materialize lands on the bpreshuffle (1, M) column-major
                # stride.
                self.assertEqual(mat.stride(), (1, m))

                # Optimized path: same input, transpose_scale=True + no-copy view.
                torch.manual_seed(m)
                q_t, s_t, _ = run_producer(m, transpose_scale=True)
                nocopy = view_aiter_fused_rms_transposed_fp8_scale(s_t)

                # Quantized output is layout-independent: transpose_scale only
                # changes the *scale* storage, never the quantized bytes.
                self.assertEqual(
                    q_t.dtype, q_f.dtype, "quant dtype differs between paths"
                )
                self.assertTrue(
                    torch.equal(q_t.view(torch.uint8), q_f.view(torch.uint8)),
                    "quantized output differs between transpose_scale paths",
                )

                # Scale values match the row-major + materialize path exactly...
                self.assertEqual(nocopy.shape, mat.shape)
                self.assertTrue(
                    torch.equal(nocopy, mat),
                    "no-copy scale values differ from materialized",
                )
                # ...on the bpreshuffle (1, M) stride, with no allocation.
                self.assertEqual(nocopy.stride(), (1, m))
                self.assertEqual(nocopy.data_ptr(), s_t.data_ptr())

    def test_fused_clamp_act_mul_producer_paths_equivalent(self):
        self._assert_producer_paths_equivalent(
            self._run_fused_clamp_act_mul, "fused_clamp_act_mul"
        )

    @unittest.skipUnless(is_gfx95_supported(), "gfx95 (MI35X) producer only")
    def test_fused_flatten_fp8_group_quant_producer_paths_equivalent(self):
        self._assert_producer_paths_equivalent(
            self._run_fused_flatten_fp8_group_quant, "fused_flatten_fp8_group_quant"
        )

    @unittest.skipUnless(is_gfx942_supported(), "gfx942 preshuffled CK GEMM")
    def test_gfx942_preshuffled_linear_reads_the_no_copy_scale(self):
        """Red if the transposed no-copy scale view stops being the layout the
        preshuffled CK GEMM reads (the output then differs from the row-major path),
        or if this linear stops reaching ``gemm_a8w8_blockscale_bpreshuffle``."""
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight

        n, k = 512, 4 * _GROUP_SIZE
        # Magnitudes below 200 fit both e4m3fn and the e4m3fnuz gfx942 quantizes to.
        w = (torch.rand(n, k, device=self.device) - 0.5) * 400
        weight = shuffle_weight(w.to(dtypes.fp8), (16, 16))
        weight_scale = (
            torch.rand(n // _GROUP_SIZE, k // _GROUP_SIZE, device=self.device) * 1e-2
            + 1e-3
        )

        def linear(q, scale):
            return fp8_utils.aiter_w8a8_block_fp8_linear(
                q,
                weight,
                [_GROUP_SIZE, _GROUP_SIZE],
                weight_scale,
                input_scale=scale,
                bpreshuffled=True,
            )

        for m in (2, 6, 24, 300):
            with self.subTest(m=m):
                torch.manual_seed(m)
                q_f, s_f, _ = self._run_fused_clamp_act_mul(m, transpose_scale=False)
                torch.manual_seed(m)
                q_t, s_t, _ = self._run_fused_clamp_act_mul(m, transpose_scale=True)
                # Pin the CK GEMM: on Triton the scale takes no relayout at all.
                with mock.patch.object(
                    fp8_utils,
                    "gemm_a8w8_blockscale_bpreshuffle",
                    wraps=fp8_utils.gemm_a8w8_blockscale_bpreshuffle,
                ) as spy_bpreshuffle:
                    out_copy = linear(q_f, s_f)
                    out_no_copy = linear(
                        q_t, view_aiter_fused_rms_transposed_fp8_scale(s_t)
                    )
                self.assertEqual(spy_bpreshuffle.call_count, 2)
                self.assertTrue(
                    torch.equal(out_no_copy, out_copy),
                    f"down_proj output differs between scale-layout paths (M={m})",
                )

    @unittest.skipUnless(is_gfx942_supported(), "gfx942 fused clamp scale route")
    def test_gfx942_mlp_hands_down_proj_the_scale_layout_it_reads(self):
        """Red if ``resolve_fused_clamp_route`` sets the transposed-scale flag for a
        ``down_proj`` that was not preshuffled, if ``DeepseekV2MLP.forward`` asks for
        the transposed scale without that flag, or if it passes the transposed scale
        on without the stride view."""
        from aiter import dtypes
        from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul

        for plain_down_proj in (False, True):
            mlp = self._gfx942_mlp(plain_down_proj)
            self.assertEqual(
                getattr(mlp.down_proj, "aiter_bpreshuffled", False),
                not plain_down_proj,
                "down_proj is not in the weight layout this configuration tests: the "
                "load-time preshuffle changed or the CK GEMM is switched off",
            )
            for m in (2, 6, 24, 300):
                with self.subTest(plain_down_proj=plain_down_proj, m=m):
                    x = torch.randn(
                        m, 4 * _GROUP_SIZE, device=self.device, dtype=torch.bfloat16
                    )
                    with torch.inference_mode():
                        out = mlp(x)
                        # The row-major path: what forward runs when the flag is unset.
                        gate_up, _ = mlp.gate_up_proj(x)
                        q, scale = fused_clamp_act_mul(
                            gate_up,
                            swiglu_limit=mlp.swiglu_limit,
                            activation="silu",
                            dtype_quant=dtypes.fp8,
                            transpose_scale=False,
                        )
                        expected, _ = mlp.down_proj((q, scale))
                    self.assertTrue(
                        torch.equal(out, expected),
                        f"MLP output differs from the row-major path (M={m})",
                    )


if __name__ == "__main__":
    unittest.main()
