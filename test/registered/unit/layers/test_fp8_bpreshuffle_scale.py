import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    emit_transposed_bpreshuffle_scale,
    materialize_bpreshuffle_fp8_scale,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_act
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _simulate_transpose_scale_emit(values: torch.Tensor) -> torch.Tensor:
    """Model the scale a quant kernel returns when called with
    ``transpose_scale=True``: the per-group scale is written directly in
    column-major (``[num_groups, tokens]``) byte order, exposed as a ``[M, G]``
    tensor. We reproduce that by laying the column-major bytes into contiguous
    storage and reinterpreting it as ``[M, G]`` -- the logical row-major view is
    scrambled, but the *storage* holds exactly the bytes the no-copy stride
    reinterpret is meant to recover."""
    m, g = values.shape
    colmajor_bytes = values.t().contiguous()  # [G, M], storage == col-major of values
    return colmajor_bytes.view(m, g)  # [M, G] over the same (unchanged) storage


class TestBpreshuffleScaleMaterialization(CustomTestCase):
    def test_materialization_is_idempotent_for_bpreshuffle_layout(self):
        scale = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        materialized = materialize_bpreshuffle_fp8_scale(scale)

        rematerialized = materialize_bpreshuffle_fp8_scale(materialized)

        self.assertTrue(torch.equal(rematerialized, scale))
        self.assertEqual(rematerialized.stride(), materialized.stride())
        self.assertEqual(rematerialized.data_ptr(), materialized.data_ptr())

    def test_repairs_aiter_scale_before_downstream_layout_handling(self):
        """AITER-transposed scale bytes must retain their logical indexing.

        AITER ``transpose_scale=True`` returns transposed physical storage with
        row-major-looking metadata. Treating that metadata as logical layout
        permutes the scales during CK materialization.
        """
        logical_scale = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        aiter_scale = logical_scale.t().contiguous().view(logical_scale.shape)

        repaired = view_aiter_fused_rms_transposed_fp8_scale(aiter_scale)
        materialized = materialize_bpreshuffle_fp8_scale(repaired)
        renormalized = view_aiter_fused_rms_transposed_fp8_scale(repaired)

        self.assertTrue(torch.equal(repaired, logical_scale))
        self.assertTrue(torch.equal(materialized, logical_scale))
        self.assertTrue(torch.equal(renormalized, logical_scale))
        self.assertEqual(repaired.stride(), (1, logical_scale.shape[0]))
        self.assertEqual(repaired.data_ptr(), aiter_scale.data_ptr())
        self.assertEqual(materialized.data_ptr(), aiter_scale.data_ptr())
        self.assertEqual(renormalized.stride(), repaired.stride())
        self.assertEqual(renormalized.data_ptr(), aiter_scale.data_ptr())


class TestBpreshuffleScaleFreshQuantNoCopy(CustomTestCase):
    """The dense w8a8 fresh-quant path asks the quant kernel for the scale in
    bpreshuffle byte-order (``transpose_scale=True``) and reinterprets its strides
    via ``view_aiter_fused_rms_transposed_fp8_scale`` (the shared #31727 helper)
    instead of relaying it out with ``materialize_bpreshuffle_fp8_scale`` (a
    ``.t().contiguous().t()`` copy). These pin the PR's core claim: the reinterpret
    is bit-identical to the copy path for M>=2, and allocates nothing. The real
    quant/GEMM equivalence is validated on gfx95 in
    ``test_fp8_bpreshuffle_dense_linear_mi35x.py``."""

    def test_nocopy_matches_materialize(self):
        for m, g in ((3, 4), (2, 2), (8, 5), (16, 128)):
            with self.subTest(m=m, g=g):
                values = torch.arange(m * g, dtype=torch.float32).reshape(m, g)
                emitted = _simulate_transpose_scale_emit(values)

                nocopy = view_aiter_fused_rms_transposed_fp8_scale(emitted)
                materialized = materialize_bpreshuffle_fp8_scale(values)

                self.assertTrue(torch.equal(nocopy, materialized))
                self.assertEqual(nocopy.shape, values.shape)
                self.assertEqual(nocopy.stride(), (1, m))
                self.assertEqual(nocopy.stride(), materialized.stride())
                self.assertTrue(nocopy.t().is_contiguous())

    def test_m1_uses_materialize_path_values_and_layout(self):
        """Production gates the no-copy emit on ``input_2d.shape[0] >= 2``
        (`emit_bpreshuffle_scale`), so a single row (M == 1) keeps the materialize
        path. At M == 1 the ``[1, G]`` row-major and ``[G, 1]`` column-major byte
        orders coincide, so ``materialize_bpreshuffle_fp8_scale`` is a no-op: the
        ``[G, 1]`` transpose is already contiguous for the singleton dim, so
        ``.contiguous()`` copies nothing and the result keeps the natural
        ``(G, 1)`` stride (NOT the ``(1, M)`` column-major stride it produces for
        M >= 2) while sharing the input's storage. Values must survive intact; the
        downstream bpreshuffle GEMM consumes the same bytes either way. The actual
        M==1 gating through aiter_w8a8_block_fp8_linear is exercised on gfx95 in
        test_fp8_bpreshuffle_dense_linear_mi35x.py."""
        scale = torch.arange(4, dtype=torch.float32).reshape(1, 4)  # [M=1, G=4]

        materialized = materialize_bpreshuffle_fp8_scale(scale)

        self.assertTrue(torch.equal(materialized, scale))
        self.assertEqual(materialized.shape, (1, 4))
        self.assertEqual(materialized.stride(), (scale.shape[1], 1))  # (G, 1)
        self.assertEqual(materialized.data_ptr(), scale.data_ptr())  # no-op share
        self.assertTrue(materialized.t().is_contiguous())


class TestTransposedScaleEmitGfx942(CustomTestCase):
    """On gfx942 the fused clamp activation emits its scale transposed only for a
    ``down_proj`` that runs the preshuffled CK GEMM. Any other consumer reads the
    scale row-major and would compute from a transposed one without an error."""

    def test_producer_gate_takes_the_gfx942_opt_in_from_two_rows(self):
        def emit(m, **kwargs):
            return emit_transposed_bpreshuffle_scale(
                m, on_bpreshuffle_gfx95=False, **kwargs
            )

        for m in (2, 6, 300):
            self.assertTrue(emit(m, bpreshuffled_gfx942=True), f"{m=}")
        # [1, G] and [G, 1] hold the same bytes: a single row keeps the plain emit.
        self.assertFalse(emit(1, bpreshuffled_gfx942=True))
        for m in (1, 2, 6):
            self.assertFalse(emit(m, bpreshuffled_gfx942=False), f"{m=}")
            self.assertFalse(emit(m), f"{m=}")

    @staticmethod
    def _route_flag(
        *, aiter_gfx942=True, ck_gemm=True, preshuffled=True, method="block_128"
    ):
        if method == "not_fp8":
            quant_method = SimpleNamespace()
        else:
            block_size = {"block_128": [128, 128], "block_32": [32, 32]}.get(method)
            quant_method = mock.Mock(
                spec=Fp8LinearMethod,
                block_quant=block_size is not None,
                weight_block_size=block_size,
                block_fp8_as_mxfp8=False,
            )
        down_proj = SimpleNamespace(
            quant_method=quant_method, block_fp8_mxfp8_ready=False
        )
        if preshuffled is not None:  # the tag only exists on layers shuffled at load
            down_proj.aiter_bpreshuffled = preshuffled
        mlp = SimpleNamespace(down_proj=down_proj)
        # Deliberate single-value stubs: the platform probe and the CK switch are
        # pinned so that only the route decision is under test.
        with (
            mock.patch.object(deepseek_v2_hip_act, "_use_aiter_gfx942", aiter_gfx942),
            envs.SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK.override(ck_gemm),
        ):
            deepseek_v2_hip_act.resolve_fused_clamp_route(mlp, 512)
        return mlp._fused_clamp_bpreshuffle_gfx942

    def test_route_asks_for_the_transposed_scale_only_for_the_ck_consumer(self):
        self.assertIs(self._route_flag(), True)
        self.assertIs(self._route_flag(aiter_gfx942=False), False)
        self.assertIs(self._route_flag(ck_gemm=False), False)
        self.assertIs(self._route_flag(preshuffled=False), False)
        self.assertIs(self._route_flag(preshuffled=None), False)
        # The CK GEMM this serves is the 128x128 block one.
        self.assertIs(self._route_flag(method="block_32"), False)
        self.assertIs(self._route_flag(method="per_channel"), False)
        self.assertIs(self._route_flag(method="not_fp8"), False)

    @staticmethod
    def _forward_emit(rows, *, bpreshuffled_gfx942):
        """What ``DeepseekV2MLP.forward`` asks the activation kernel for, and the
        scale it hands to ``down_proj``, for a stand-in MLP on the FP8 clamp route."""
        asked = []

        def fused_clamp_act_mul(gate_up, *, transpose_scale, **kwargs):
            asked.append(transpose_scale)
            scale = torch.arange(gate_up.shape[0] * 4, dtype=torch.float32)
            return gate_up[:, :128], scale.view(gate_up.shape[0], 4)

        mlp = SimpleNamespace(
            is_replicated=False,
            allow_fused_down=False,
            swiglu_limit=10.0,
            use_fused_clamp_act_mul=True,
            _enable_silu_fp8_down_fusion=False,
            _fused_clamp_fp8_checked=True,
            _fused_clamp_use_fp8=True,
            _hip_act_fp8_grid=False,
            _fused_clamp_bpreshuffle_gfx942=bpreshuffled_gfx942,
            gate_up_proj=lambda x: (torch.zeros(x.shape[0], 256), None),
            down_proj=lambda x: (x, None),
        )
        stubs = {
            "aiter": SimpleNamespace(dtypes=SimpleNamespace(fp8=None)),
            "aiter.ops.triton.fusions.fused_clamp_act_mul": SimpleNamespace(
                fused_clamp_act_mul=fused_clamp_act_mul
            ),
        }
        # Deliberate stubs: AITER's kernel is replaced and the gfx95 switch pinned off;
        # only the route flag's wiring to transpose_scale is under test, on any host.
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(deepseek_v2, "_use_aiter_bpreshuffle_gfx95", False),
        ):
            _, scale = deepseek_v2.DeepseekV2MLP.forward(mlp, torch.zeros(rows, 8))
        return asked, scale

    def test_forward_hands_the_route_flag_to_the_activation_kernel(self):
        asked, scale = self._forward_emit(6, bpreshuffled_gfx942=True)
        self.assertEqual(asked, [True])
        self.assertEqual(scale.stride(), (1, 6))  # the no-copy bpreshuffle view
        asked, scale = self._forward_emit(6, bpreshuffled_gfx942=False)
        self.assertEqual(asked, [False])
        self.assertEqual(scale.stride(), (4, 1))  # row-major, as emitted
        asked, _ = self._forward_emit(1, bpreshuffled_gfx942=True)
        self.assertEqual(asked, [False])


if __name__ == "__main__":
    unittest.main()
