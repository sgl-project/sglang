"""Transformers backend: map tp_plan style names onto the SGLang linear classes.

transformers>=5 names two plan styles that older releases spelled differently
(``colwise_gather_output`` for lm_head and ``rowwise_split_input``). Without an
alias, models served through the Transformers backend at TP>1 (for example
``zai-org/glm-4-9b-chat-hf``) fail at load with "Unsupported TP style".
"""

import unittest

from sglang.srt.models.transformers import _normalize_tp_style
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestNormalizeTpStyle(CustomTestCase):
    def test_transformers_v5_styles_map_to_replicated_io_variants(self):
        # ColwiseParallel(output_layouts=Replicate()) -> gather_output=True
        self.assertEqual(_normalize_tp_style("colwise_gather_output"), "colwise_rep")
        # RowwiseParallel(input_layouts=Replicate()) -> input_is_parallel=False
        self.assertEqual(_normalize_tp_style("rowwise_split_input"), "rowwise_rep")

    def test_existing_styles_unchanged(self):
        self.assertEqual(_normalize_tp_style("colwise"), "colwise")
        self.assertEqual(_normalize_tp_style("rowwise"), "rowwise")
        self.assertEqual(_normalize_tp_style("colwise_rep"), "colwise_rep")
        self.assertEqual(_normalize_tp_style("rowwise_rep"), "rowwise_rep")

    def test_unknown_style_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported TP style"):
            _normalize_tp_style("not_a_style")


if __name__ == "__main__":
    unittest.main()
