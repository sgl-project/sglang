"""Qwen4-Exp BF16 packed GDN in_proj + gfx950 row-major shape registration."""

import unittest
from unittest.mock import MagicMock

from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as gemm
from sglang.srt.models import qwen3_5 as q35
from sglang.srt.models.qwen4_exp import (
    _GFX950_ROWMAJOR_WEIGHTS,
    Qwen4ExpForConditionalGeneration,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


class TestQwen4ExpPackedInProjGfx950(CustomTestCase):
    def test_qwen4_exp_text_is_in_rocm_packed_fp8_types(self):
        # The early ROCm gate in finalize_fused_in_proj uses this allowlist for
        # both Quark FP8 and BF16 packed in_proj.
        self.assertIn("qwen4_exp_text", q35._QWEN3_5_ROCM_PACKED_FP8_MODEL_TYPES)
        self.assertNotIn("qwen4_exp_text", q35._QWEN3_5_ROCM_PACKED_MODEL_TYPES)

    def test_rowmajor_table_covers_qwen4_35b_shapes(self):
        keys = {(n, k) for n, k, _ in gemm.ROW_MAJOR}
        for n, k in ((12352, 2048), (12288, 2048), (9216, 2048), (256, 2048)):
            self.assertIn((n, k), keys)
        self.assertEqual(
            _GFX950_ROWMAJOR_WEIGHTS, ((9216, 2048), (256, 2048), (12288, 2048))
        )

    def test_conditional_generation_forwards_prepare_before_cuda_graph_capture(self):
        called = []

        class _Text:
            def prepare_before_cuda_graph_capture(self, model_runner):
                called.append(model_runner)

        wrapper = Qwen4ExpForConditionalGeneration.__new__(
            Qwen4ExpForConditionalGeneration
        )
        wrapper.model = _Text()
        runner = MagicMock()
        wrapper.prepare_before_cuda_graph_capture(runner)
        self.assertEqual(called, [runner])


if __name__ == "__main__":
    unittest.main()
