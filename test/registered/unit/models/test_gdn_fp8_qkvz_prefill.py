import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.models import qwen3_5
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet as GDN
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGDNFP8Prefill(unittest.TestCase):
    def test_channel_scales(self):
        weight = torch.tensor([[0, 0], [-2, 1], [16, -32]], dtype=torch.bfloat16)
        packed, scale = GDN._quantize_prefill_qkvz(weight)
        self.assertEqual(packed.dtype, torch.float8_e4m3fn)
        self.assertEqual(scale.shape, (1, 3))
        self.assertTrue(torch.all(scale > 0))
        torch.testing.assert_close(packed.float() * scale, weight.float().t())

    def test_nonfinite_channel_is_not_saturated(self):
        weight = torch.tensor([[float("nan"), 1], [1, -1]], dtype=torch.bfloat16)
        packed, scale = GDN._quantize_prefill_qkvz(weight)
        self.assertTrue(torch.isnan(packed.float()[0, 0]))
        self.assertTrue(torch.isnan(scale[0, 0]))
        torch.testing.assert_close(
            packed.float()[:, 1] * scale[0, 1], weight[1].float()
        )

    def test_real_projection_layout(self):
        # Qwen3.8 Flash TP2, [local QKVZ width, hidden size].
        weight = torch.ones(8192, 2560, dtype=torch.bfloat16)
        weight[1].fill_(-2)
        packed, scale = GDN._quantize_prefill_qkvz(weight)
        self.assertEqual(packed.shape, (2560, 8192))
        self.assertTrue(packed.t().is_contiguous())
        self.assertEqual(scale.shape, (1, 8192))
        self.assertEqual(scale.dtype, torch.float32)
        self.assertTrue(scale.is_contiguous())
        torch.testing.assert_close(
            packed[:2].float() * scale, weight[:, :2].t().float()
        )

    def test_flash_checkpoint_selection(self):
        config = SimpleNamespace(
            model_type="qwen4_exp_text",
            hidden_size=2560,
            num_hidden_layers=48,
            num_experts=512,
            linear_num_key_heads=16,
            linear_num_value_heads=48,
        )
        fp8 = Fp8Config(is_checkpoint_fp8_serialized=True)
        check = GDN._is_flash_fp8_checkpoint
        self.assertTrue(check(config, fp8))
        for other in (None, object(), Fp8Config(is_checkpoint_fp8_serialized=False)):
            self.assertFalse(check(config, other))
        for key, value in vars(config).items():
            other = SimpleNamespace(
                **{
                    **vars(config),
                    key: "other" if isinstance(value, str) else value + 1,
                }
            )
            self.assertFalse(check(other, fp8))

    def test_finalize_selects_supported_weights(self):
        # Meta tensors exercise weight preparation without allocating a CUDA model.
        def projection(width):
            return SimpleNamespace(
                weight=torch.nn.Parameter(
                    torch.empty(width, 2560, device="meta", dtype=torch.bfloat16)
                ),
                bias=None,
                quant_method=qwen3_5.UnquantizedLinearMethod(),
            )

        for enabled, sm, width, lora, expected in (
            (False, (9, 0), 8192, False, False),
            (True, (9, 0), 8192, False, True),
            (True, (8, 0), 8192, False, False),
            (True, (9, 0), 8191, False, False),
            (True, (9, 0), 8192, True, False),
        ):
            layer = SimpleNamespace(
                in_proj_qkvz=projection(width),
                in_proj_ba=projection(16),
                _fused_in_proj_weight=None,
                _fp8_prefill_qkvz=None,
                _fp8_prefill_checkpoint=enabled,
                _derived_weight_cache_error=None,
                _quantize_prefill_qkvz=GDN._quantize_prefill_qkvz,
            )
            with (
                self.subTest(enabled=enabled, sm=sm, width=width, lora=lora),
                patch.object(qwen3_5, "_is_cuda", True),
                patch.object(qwen3_5, "_use_aiter", False),
                patch.object(
                    qwen3_5,
                    "get_lora",
                    return_value=SimpleNamespace(enable_lora=lora, lora_paths=None),
                ),
                patch.object(torch.cuda, "get_device_capability", return_value=sm),
            ):
                GDN.finalize_fused_in_proj(layer)
                self.assertEqual(layer._fp8_prefill_qkvz is not None, expected)
                self.assertEqual(
                    layer._derived_weight_cache_error is not None, expected
                )
                self.assertEqual(layer.in_proj_ba.weight.dtype, torch.bfloat16)

    def test_dispatch(self):
        layer = SimpleNamespace(_fp8_prefill_qkvz=object())
        mode = Mock()
        batch = SimpleNamespace(logical_forward_mode=mode)
        mode.is_extend_without_speculative.return_value = True
        x = torch.zeros(2048, 16, dtype=torch.bfloat16)
        use = GDN._use_fp8_prefill_qkvz
        self.assertTrue(use(layer, x, batch))
        for unsupported in (x[:2047], x.float(), x[:, ::2], x[None], (x, x)):
            self.assertFalse(use(layer, unsupported, batch))
        mode.is_extend_without_speculative.return_value = False
        self.assertFalse(use(layer, x, batch))
        mode.is_extend_without_speculative.return_value = True
        layer._fp8_prefill_qkvz = None
        self.assertFalse(use(layer, x, batch))


if __name__ == "__main__":
    unittest.main()
