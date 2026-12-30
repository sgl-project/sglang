"""SGLANG_USE_MLA_ABSORB_BF16 in quark_post_load_weights.

On gfx95 AITER a quark DeepseekV3 checkpoint has its MLA-absorb weights
(w_kc / w_vc) re-quantized to mxfp4 by quark_post_load_weights. The flag keeps
them in BF16, which is only possible when the checkpoint stores kv_b_proj in
BF16.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.quark import utils as quark_utils
from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4
from sglang.srt.models.deepseek_common import deepseek_weight_loader as loader
from sglang.test.test_utils import CustomTestCase

_HEADS, _NOPE, _V, _RANK = 2, 32, 32, 64
_ROWS = _HEADS * (_NOPE + _V)


def _fake_mxfp4_quant(x):
    """Stand-in for the aiter Triton quant kernel: uint8 values plus scales."""
    return x.to(torch.uint8), torch.ones_like(x[..., :1], dtype=torch.uint8)


def _fake_mxfp4_unpack(x, is_3d):
    """Stand-in for mxfp4_to_f32, which builds its lookup table on the GPU."""
    return torch.zeros(*x.shape[:-1], x.shape[-1] * 2)


def _attn(kv_b_weight):
    kv_b_proj = SimpleNamespace(weight=kv_b_weight, quant_method=None, scheme=None)
    if kv_b_weight.dtype == torch.uint8:
        # e8m0 exponent 127 is a scale of 1.0; one scale per 32 values.
        kv_b_proj.weight_scale = torch.full(
            (_ROWS, _RANK // 32), 127, dtype=torch.uint8
        )
    return SimpleNamespace(
        kv_b_proj=kv_b_proj,
        qk_nope_head_dim=_NOPE,
        v_head_dim=_V,
        w_kc=None,
        w_vc=None,
        w_scale=1.0,
        w_scale_k=None,
        w_scale_v=None,
        use_deep_gemm_bmm=False,
    )


def _bf16_weight():
    return torch.randn(_ROWS, _RANK).to(torch.bfloat16)


def _stored_mxfp4_weight():
    # Two 4-bit values per byte, so half the logical width.
    return torch.randint(0, 255, (_ROWS, _RANK // 2), dtype=torch.uint8)


def _split(w):
    return w.unflatten(0, (-1, _NOPE + _V)).split([_NOPE, _V], dim=1)


class TestQuarkMlaAbsorbBf16Flag(CustomTestCase):
    def setUp(self):
        patches = [
            patch.object(quark_utils, "b_dynamic_mxfp4_quant", _fake_mxfp4_quant),
            patch.object(quark_utils, "mxfp4_to_f32", _fake_mxfp4_unpack),
            patch.object(quark_utils, "_mla_absorb_bf16_logged", set()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _post_load(self, w, flag):
        with envs.SGLANG_USE_MLA_ABSORB_BF16.override(flag):
            return quark_utils.quark_post_load_weights(_attn(w), w, "mxfp4")

    def test_flag_keeps_bf16_kv_b_proj_unquantized(self):
        w = _bf16_weight()
        with self.assertNoLogs(quark_utils.logger, "WARNING"):
            w_kc, w_s_kc, w_vc, w_s_vc = self._post_load(w, True)
        ref_kc, ref_vc = _split(w)
        self.assertEqual(w_kc.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(w_kc, ref_kc))
        self.assertTrue(torch.equal(w_vc, ref_vc))
        # No mxfp4 scales: the ROCm absorb picks its kernel from these.
        self.assertIsNone(w_s_kc)
        self.assertIsNone(w_s_vc)

    def test_flag_off_still_requantizes_to_mxfp4(self):
        w_kc, w_s_kc, w_vc, w_s_vc = self._post_load(_bf16_weight(), False)
        self.assertEqual(w_kc.dtype, torch.uint8)
        self.assertEqual(w_vc.dtype, torch.uint8)
        self.assertIsNotNone(w_s_kc)
        self.assertIsNotNone(w_s_vc)

    def test_flag_is_ignored_for_kv_b_proj_stored_as_mxfp4(self):
        """A kv_b_proj stored as mxfp4 must still go through the mxfp4 path.

        It arrives as packed uint8 at half the logical width. Returning it
        as-is under the flag would hand the absorb packed bytes with no scales,
        so the flag only applies to a BF16 kv_b_proj and warns otherwise.
        """
        w = _stored_mxfp4_weight()
        with self.assertLogs(quark_utils.logger, "WARNING") as logs:
            w_kc, w_s_kc, w_vc, w_s_vc = self._post_load(w, True)
            self._post_load(w, True)
        self.assertEqual(w_kc.dtype, torch.uint8)
        self.assertEqual(w_kc.shape[-1], _RANK)
        self.assertIsNotNone(w_s_kc)
        self.assertIsNotNone(w_s_vc)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("has no effect", logs.output[0])
        self.assertIn("torch.uint8", logs.output[0])

    def test_loader_accepts_the_bf16_absorb_per_layer(self):
        """DeepseekV2WeightLoaderMixin must take the scale-less BF16 result.

        Runs the real loader on a BF16 layer and a stored-mxfp4 layer: the
        first keeps its exact BF16 weights and DeepseekV2AttentionMLA's
        w_scale of 1.0, the second is still quantized.
        """
        bf16_attn, mxfp4_attn = _attn(_bf16_weight()), _attn(_stored_mxfp4_weight())
        model = SimpleNamespace(
            config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=2
            ),
            model=SimpleNamespace(
                start_layer=0,
                end_layer=2,
                layers=[
                    SimpleNamespace(self_attn=bf16_attn),
                    SimpleNamespace(self_attn=mxfp4_attn),
                ],
            ),
            quant_config=SimpleNamespace(get_name=lambda: "quark"),
        )
        with (
            patch.object(loader, "_use_aiter_gfx95", True),
            patch.object(
                loader,
                "quark_post_load_weights",
                quark_utils.quark_post_load_weights,
                create=True,
            ),
            envs.SGLANG_USE_MLA_ABSORB_BF16.override(True),
        ):
            loader.DeepseekV2WeightLoaderMixin.post_load_weights(model)

        ref_kc, ref_vc = _split(bf16_attn.kv_b_proj.weight)
        self.assertTrue(torch.equal(bf16_attn.w_kc, ref_kc))
        self.assertTrue(torch.equal(bf16_attn.w_vc, ref_vc.transpose(1, 2)))
        self.assertEqual(bf16_attn.w_kc.dtype, torch.bfloat16)
        self.assertIsNone(bf16_attn.w_scale_k)
        self.assertEqual(bf16_attn.w_scale, 1.0)
        self.assertEqual(mxfp4_attn.w_kc.dtype, torch.uint8)
        self.assertIsNotNone(mxfp4_attn.w_scale_k)


class TestPackedKvBProjWithoutFp4Hardware(CustomTestCase):
    def test_packed_kv_b_proj_is_unpacked_before_the_split(self):
        """GPUs without FP4 kernels absorb in BF16, from a still packed kv_b_proj.

        post_load_weights runs before the linear is dequantized. Splitting the
        packed bytes gave w_kc and w_vc half the KV rank.
        """
        codes = torch.randint(0, 16, (_ROWS, _RANK))
        scales = torch.randint(120, 130, (_ROWS, _RANK // 32), dtype=torch.uint8)
        attn = _attn((codes[:, 0::2] | codes[:, 1::2] << 4).to(torch.uint8))
        attn.kv_b_proj.weight_scale = scales
        attn.kv_b_proj.scheme = quark_w4a4_mxfp4.QuarkW4A4MXFP4(
            weight_quant_spec={"qscheme": "per_group"},
            input_quant_spec={"qscheme": "per_group", "is_dynamic": True},
        )
        model = SimpleNamespace(
            config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"], num_hidden_layers=1
            ),
            model=SimpleNamespace(
                start_layer=0, end_layer=1, layers=[SimpleNamespace(self_attn=attn)]
            ),
            quant_config=SimpleNamespace(get_name=lambda: "quark"),
        )
        with (
            patch.object(loader, "_is_hip", True),
            patch.object(loader, "_use_aiter_gfx95", False),
            patch.object(loader, "_dequant_linear_to_bf16", True, create=True),
            patch.object(
                loader,
                "_dequant_mxfp4_to_bf16",
                quark_w4a4_mxfp4._dequant_mxfp4_to_bf16,
                create=True,
            ),
            patch.object(
                loader, "QuarkW4A4MXFP4", quark_w4a4_mxfp4.QuarkW4A4MXFP4, create=True
            ),
        ):
            loader.DeepseekV2WeightLoaderMixin.post_load_weights(model)

        values = torch.tensor(quark_w4a4_mxfp4._MXFP4_VALUES)[codes]
        values *= torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
        ref_kc, ref_vc = _split(values.to(torch.bfloat16))
        self.assertTrue(torch.equal(attn.w_kc, ref_kc))
        self.assertTrue(torch.equal(attn.w_vc, ref_vc.transpose(1, 2)))
        self.assertEqual(attn.w_scale, 1.0)


if __name__ == "__main__":
    unittest.main()
