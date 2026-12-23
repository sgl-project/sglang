"""The q-LoRA norm's FP8 path stays off in batch-invariant mode and below its row
threshold: q_a_layernorm keeps those rows."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization.fp8_utils import take_g128_input
from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mla,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_q_a_norm = forward_mla.DeepseekMLAForwardMixin._q_a_norm


def _attn(min_rows=8, mxfp8=False):
    plain = torch.zeros(1)
    return (
        SimpleNamespace(
            q_a_norm_fp8_min_rows=min_rows,
            q_a_norm_mxfp8=mxfp8,
            q_a_layernorm=Mock(return_value=plain),
        ),
        plain,
    )


class TestQANormFp8Guard(CustomTestCase):
    def _q(self, rows):
        return torch.zeros(rows, 2048, dtype=torch.bfloat16)

    def test_batch_invariant_mode_keeps_the_norm(self):
        attn, plain = _attn()
        with (
            patch.object(
                forward_mla, "is_batch_invariant_mode_enabled", return_value=True
            ),
            patch.object(forward_mla, "rmsnorm_g128") as fused,
        ):
            self.assertIs(_q_a_norm(attn, self._q(16)), plain)
        fused.assert_not_called()

    def test_small_rows_and_opt_out_keep_the_norm(self):
        for attn_rows, min_rows in ((8, 8), (16, None)):
            attn, plain = _attn(min_rows)
            with patch.object(forward_mla, "rmsnorm_g128") as fused:
                self.assertIs(_q_a_norm(attn, self._q(attn_rows)), plain)
            fused.assert_not_called()

    def test_large_rows_take_the_fused_quant(self):
        attn, plain = _attn()
        attn.q_a_layernorm.weight = torch.ones(2048, dtype=torch.bfloat16)
        attn.q_a_layernorm.variance_epsilon = 1e-6
        quant = (torch.zeros(1), torch.zeros(1))
        with (
            patch.object(
                forward_mla, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(forward_mla, "rmsnorm_g128", return_value=quant) as fused,
        ):
            out = _q_a_norm(attn, self._q(16))
        fused.assert_called_once()
        self.assertIsNot(out, plain)
        self.assertIs(take_g128_input(out, _scaled_layer()), quant)


def _scaled_layer():
    return SimpleNamespace(weight_scale_inv=torch.zeros(1, dtype=torch.int32))


if __name__ == "__main__":
    import unittest

    unittest.main()
