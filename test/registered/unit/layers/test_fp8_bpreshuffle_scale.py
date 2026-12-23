import unittest

import torch

from sglang.srt.layers.quantization.fp8_utils import (
    materialize_bpreshuffle_fp8_scale,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=10, stage="nightly", runner_config="cpu-intel-ut")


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


if __name__ == "__main__":
    unittest.main()
