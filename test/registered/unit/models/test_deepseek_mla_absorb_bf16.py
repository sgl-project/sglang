"""SGLANG_USE_MLA_ABSORB_BF16 in the DeepSeek loader's kv_b_proj absorb split.

On gfx95 AITER a quark DeepseekV3 checkpoint has its MLA-absorb weights
(w_kc / w_vc) re-quantized to mxfp4. The flag keeps them in BF16, which is only
possible when the checkpoint stores kv_b_proj in BF16.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_common import deepseek_weight_loader as loader
from sglang.test.test_utils import CustomTestCase

_HEADS, _NOPE, _V, _RANK = 2, 4, 3, 8
_ROWS = _HEADS * (_NOPE + _V)


def _fake_requant(self_attn, w, quant_format):
    """Stand-in for quark_post_load_weights: uint8 weights plus their scales."""
    w_kc = torch.zeros(_HEADS, _NOPE, _RANK // 2, dtype=torch.uint8)
    w_vc = torch.zeros(_HEADS, _V, _RANK // 2, dtype=torch.uint8)
    return w_kc, torch.ones(1), w_vc, torch.ones(1)


def _model(kv_b_weights, quant_name="quark", arch="DeepseekV3ForCausalLM"):
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                kv_b_proj=SimpleNamespace(weight=w, quant_method=None, scheme=None),
                qk_nope_head_dim=_NOPE,
                v_head_dim=_V,
                w_kc=None,
                w_vc=None,
                w_scale=1.0,
                w_scale_k=None,
                w_scale_v=None,
                use_deep_gemm_bmm=False,
            )
        )
        for w in kv_b_weights
    ]
    quant_config = (
        None if quant_name is None else SimpleNamespace(get_name=lambda: quant_name)
    )
    return SimpleNamespace(
        config=SimpleNamespace(architectures=[arch], num_hidden_layers=len(layers)),
        model=SimpleNamespace(start_layer=0, end_layer=len(layers), layers=layers),
        quant_config=quant_config,
    )


def _bf16_weight():
    return torch.randn(_ROWS, _RANK).to(torch.bfloat16)


def _packed_weight():
    # Static mxfp4: two 4-bit values per byte, so half the logical width.
    return torch.randint(0, 255, (_ROWS, _RANK // 2), dtype=torch.uint8)


def _attns(model):
    return [layer.self_attn for layer in model.model.layers]


class TestMlaAbsorbBf16Flag(CustomTestCase):
    def setUp(self):
        patches = [
            patch.object(loader, "_use_aiter_gfx95", True),
            patch.object(loader, "quark_post_load_weights", _fake_requant, create=True),
            patch.object(loader, "_mla_absorb_bf16_logged", set()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _load(self, model, flag):
        with envs.SGLANG_USE_MLA_ABSORB_BF16.override(flag):
            loader.DeepseekV2WeightLoaderMixin.post_load_weights(model)
        return model

    def test_flag_keeps_bf16_kv_b_proj_unquantized(self):
        model = _model([_bf16_weight(), _bf16_weight()])
        with self.assertNoLogs(loader.logger, "WARNING"):
            self._load(model, True)
        for attn in _attns(model):
            w_kc, w_vc = attn.kv_b_proj.weight.unflatten(0, (-1, _NOPE + _V)).split(
                [_NOPE, _V], dim=1
            )
            self.assertEqual(attn.w_kc.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(attn.w_kc, w_kc))
            self.assertTrue(torch.equal(attn.w_vc, w_vc.transpose(1, 2)))
            # The ROCm absorb reads w_scale as the BF16 dequant factor.
            self.assertEqual(attn.w_scale, 1.0)
            self.assertIsNone(attn.w_scale_k)

    def test_flag_off_still_requantizes_to_mxfp4(self):
        model = self._load(_model([_bf16_weight()]), False)
        (attn,) = _attns(model)
        self.assertEqual(attn.w_kc.dtype, torch.uint8)
        self.assertIsNotNone(attn.w_scale_k)
        self.assertIsNotNone(attn.w_scale_v)

    def test_flag_is_ignored_for_packed_mxfp4_kv_b_proj(self):
        """A packed kv_b_proj must still be unpacked by the mxfp4 re-quant.

        The flag used to skip that call whenever it was set. With a checkpoint
        that stores kv_b_proj as packed mxfp4 (amd/DeepSeek-R1-MXFP4-Preview),
        that left w_kc as raw packed bytes with no scales, and the mxfp4 absorb
        branch then dereferenced the missing scale on the first forward.
        """
        model = _model([_packed_weight()])
        with self.assertLogs(loader.logger, "WARNING") as logs:
            self._load(model, True)
        (attn,) = _attns(model)
        self.assertEqual(attn.w_kc.dtype, torch.uint8)
        self.assertIsNotNone(attn.w_scale_k)
        self.assertIsNotNone(attn.w_scale_v)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("has no effect", logs.output[0])
        self.assertIn("torch.uint8", logs.output[0])

    def test_flag_is_decided_per_layer(self):
        model = _model([_bf16_weight(), _packed_weight()])
        with self.assertLogs(loader.logger, "WARNING"):
            self._load(model, True)
        bf16_attn, packed_attn = _attns(model)
        self.assertEqual(bf16_attn.w_kc.dtype, torch.bfloat16)
        self.assertIsNone(bf16_attn.w_scale_k)
        self.assertEqual(packed_attn.w_kc.dtype, torch.uint8)
        self.assertIsNotNone(packed_attn.w_scale_k)

    def test_flag_warns_once_where_the_mxfp4_requant_does_not_run(self):
        cases = {
            "unquantized": dict(quant_name=None),
            "other quant method": dict(quant_name="fp8"),
            "other architecture": dict(arch="GlmMoeDsaForCausalLM"),
        }
        for name, kwargs in cases.items():
            with (
                self.subTest(name),
                patch.object(loader, "_mla_absorb_bf16_logged", set()),
            ):
                # GLM on gfx95 quantizes its BF16 kv_b_proj to FP8 first; that
                # path needs a GPU kernel and is not what this case is about.
                with patch.object(loader, "input_to_float8", lambda w, dtype: (w, 1.0)):
                    model = _model([_bf16_weight(), _bf16_weight()], **kwargs)
                    with self.assertLogs(loader.logger, "WARNING") as logs:
                        self._load(model, True)
                self.assertEqual(len(logs.output), 1)
                self.assertIn("has no effect", logs.output[0])
                for attn in _attns(model):
                    self.assertEqual(attn.w_kc.dtype, torch.bfloat16)
                    self.assertIsNone(attn.w_scale_k)


if __name__ == "__main__":
    unittest.main()
