import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.models.dflash import DFlashDraftModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _config(use_gemma_norm=False):
    return SimpleNamespace(
        num_hidden_layers=2,
        num_target_layers=4,
        block_size=16,
        hidden_size=8,
        vocab_size=31,
        use_gemma_norm=use_gemma_norm,
        dflash_config={"target_layer_ids": [1, 3]},
    )


def _model(dtype, use_gemma_norm=False):
    with patch.object(DFlashDraftModel, "decoder_layer_cls") as layer_cls:
        layer_cls.return_value = nn.Module()
        layer_cls.return_value.self_attn = nn.Identity()
        model = DFlashDraftModel(_config(use_gemma_norm=use_gemma_norm))
    with torch.no_grad():
        model.hidden_norm.weight.fill_(0.5 if use_gemma_norm else 1.0)
    return model.to(dtype)


class TestDFlashProjectTargetHiddenFp16(CustomTestCase):
    """fp16 target hidden states through the wide fc + hidden_norm must stay
    finite and match an fp32 reference; before the fix, fc overflow turned the
    normalized draft context into NaN."""

    def test_fp16_wide_fc_overflow_stays_finite(self):
        for use_gemma_norm in (False, True):
            with self.subTest(use_gemma_norm=use_gemma_norm):
                model = _model(torch.float16, use_gemma_norm=use_gemma_norm)
                with torch.no_grad():
                    # fc output is 1024 * 64 * 16 = 1048576, which overflows
                    # fp16 before the fix.
                    model.fc.weight.fill_(64.0)
                target_hidden = torch.full((4, 16), 1024.0, dtype=torch.float16)

                out = model.project_target_hidden(target_hidden)

                self.assertEqual(out.dtype, torch.float16)
                self.assertTrue(
                    torch.isfinite(out).all(),
                    f"project_target_hidden produced non-finite values: {out}",
                )
                expected = torch.full_like(out, 1.0 + (0.5 if use_gemma_norm else 0.0))
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    def test_fp16_matches_fp32_reference(self):
        for use_gemma_norm in (False, True):
            with self.subTest(use_gemma_norm=use_gemma_norm):
                torch.manual_seed(0)
                model_fp32 = _model(torch.float32, use_gemma_norm=use_gemma_norm)
                with torch.no_grad():
                    model_fp32.fc.weight.normal_(0.0, 0.5)
                target_hidden = torch.randn((4, 16)) * 4.0
                ref = model_fp32.hidden_norm.forward_native(
                    model_fp32.fc(target_hidden)
                )

                model_fp16 = _model(torch.float16, use_gemma_norm=use_gemma_norm)
                with torch.no_grad():
                    model_fp16.fc.weight.copy_(model_fp32.fc.weight.to(torch.float16))
                    model_fp16.hidden_norm.weight.copy_(
                        model_fp32.hidden_norm.weight.to(torch.float16)
                    )
                out = model_fp16.project_target_hidden(target_hidden.to(torch.float16))

                self.assertEqual(out.dtype, torch.float16)
                torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
