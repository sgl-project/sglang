"""Loading the AMD Quark PTPC-FP8 Muse Spark checkpoint on ROCm (srt/rocm_muse_spark/ptpc_fp8.py).

CPU only: config detection on the published quantization config, the attention weight / scale pairing and
its BF16 dequantization, and the e4m3fn -> e4m3fnuz conversion of the expert weights (pinned to the gfx942
format)."""

import copy
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.rocm_muse_spark import ptpc_fp8

# global_quant_config of amd/Muse-Spark-Open-816B-A42B-Quark-PTPC-FP8 (fields the detection reads)
_PTPC = {
    "quant_method": "quark",
    "global_quant_config": {
        "input_tensors": {
            "dtype": "fp8_e4m3",
            "is_dynamic": True,
            "qscheme": "per_channel",
            "ch_axis": 1,
            "group_size": None,
            "symmetric": True,
            "scale_format": None,
        },
        "weight": {
            "dtype": "fp8_e4m3",
            "is_dynamic": False,
            "qscheme": "per_channel",
            "ch_axis": 0,
            "group_size": None,
            "symmetric": True,
            "scale_format": None,
        },
        "output_tensors": None,
        "bias": None,
    },
    "exclude": [
        "lm_head",
        "model.language_model.layers.5.mlp.gate",
        "model.language_model.layers.5.mlp.pre_expert_proj",
        "model.language_model.layers.5.mlp.post_expert_proj",
    ],
    "layer_type_quant_config": {},
    "layer_quant_config": {},
    "kv_cache_quant_config": {},
    "export": {"kv_cache_group": [], "pack_method": "reorder"},
    "packed_modules_mapping": {},
}


def _mxfp4():
    cfg = copy.deepcopy(_PTPC)
    for key in ("input_tensors", "weight"):
        cfg["global_quant_config"][key].update(
            dtype="fp4",
            qscheme="per_group",
            ch_axis=-1,
            group_size=32,
            scale_format="e8m0",
        )
    return cfg


class TestMuseSparkPtpcFp8(CustomTestCase):
    def test_detects_ptpc_fp8_only(self):
        ptpc = QuarkConfig.from_config(copy.deepcopy(_PTPC))
        self.assertTrue(ptpc_fp8.is_quark_ptpc_fp8(ptpc))
        self.assertTrue(
            ptpc_fp8.uses_ptpc_fp8_experts(ptpc, "model.language_model.layers.5.mlp")
        )
        self.assertFalse(ptpc_fp8.is_quark_ptpc_fp8(QuarkConfig.from_config(_mxfp4())))
        self.assertFalse(ptpc_fp8.is_quark_ptpc_fp8(None))
        # per-tensor weights or static activations are a different format
        for key, field, value in (
            ("weight", "qscheme", "per_tensor"),
            ("input_tensors", "is_dynamic", False),
            ("weight", "ch_axis", 1),
        ):
            cfg = copy.deepcopy(_PTPC)
            cfg["global_quant_config"][key][field] = value
            with self.subTest(key=key, field=field):
                self.assertFalse(
                    ptpc_fp8.is_quark_ptpc_fp8(QuarkConfig.from_config(cfg))
                )

    def test_excluded_experts_stay_bf16(self):
        cfg = copy.deepcopy(_PTPC)
        cfg["exclude"].append("model.language_model.layers.7.mlp.experts")
        quant = QuarkConfig.from_config(cfg)
        self.assertFalse(
            ptpc_fp8.uses_ptpc_fp8_experts(quant, "model.language_model.layers.7.mlp")
        )
        self.assertTrue(
            ptpc_fp8.uses_ptpc_fp8_experts(quant, "model.language_model.layers.8.mlp")
        )

    def test_attention_weight_scale_pairing(self):
        torch.manual_seed(0)
        ref = torch.randn(64, 32) * 0.05
        scale = ref.abs().amax(1) / 448.0
        wq = (ref / scale[:, None]).to(torch.float8_e4m3fn)
        prefix = "model.language_model.layers.3.self_attn.q_proj"
        for order in (
            (("weight", wq), ("weight_scale", scale)),
            (("weight_scale", scale), ("weight", wq)),
        ):
            pending = {}
            first, second = order
            self.assertIsNone(
                ptpc_fp8.take_attention_tensor(
                    pending, f"{prefix}.{first[0]}", first[1]
                )
            )
            self.assertIn(prefix, pending)
            name, bf16 = ptpc_fp8.take_attention_tensor(
                pending, f"{prefix}.{second[0]}", second[1]
            )
            self.assertEqual(name, f"{prefix}.weight")
            self.assertEqual(pending, {})
            self.assertIs(bf16.dtype, torch.bfloat16)
            torch.testing.assert_close(
                bf16, (wq.float() * scale[:, None]).to(torch.bfloat16)
            )
            self.assertLess(((bf16.float() - ref).norm() / ref.norm()).item(), 0.05)

    def test_other_tensors_pass_through(self):
        pending = {}
        for name, tensor in (
            (
                "model.language_model.layers.3.self_attn.o_proj.weight",
                torch.ones(4, 4, dtype=torch.bfloat16),
            ),
            (
                "model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale",
                torch.ones(4),
            ),
            (
                "model.language_model.layers.3.mlp.pre_expert_proj.weight",
                torch.ones(4, 4),
            ),
        ):
            out_name, out = ptpc_fp8.take_attention_tensor(pending, name, tensor)
            self.assertEqual(out_name, name)
            self.assertIs(out, tensor)
        self.assertEqual(pending, {})

    def test_rejects_non_channel_scale(self):
        prefix = "model.language_model.layers.3.self_attn.k_proj"
        pending = {}
        ptpc_fp8.take_attention_tensor(
            pending, f"{prefix}.weight", torch.zeros(8, 4, dtype=torch.float8_e4m3fn)
        )
        with self.assertRaises(RuntimeError):
            ptpc_fp8.take_attention_tensor(
                pending, f"{prefix}.weight_scale", torch.ones(1)
            )

    def test_expert_weights_to_fnuz(self):
        torch.manual_seed(1)
        ref = torch.randn(2, 16, 32) * 0.02
        scale = ref.abs().amax(-1) / 448.0
        weight = torch.nn.Parameter(
            (ref / scale[..., None]).to(torch.float8_e4m3fn), requires_grad=False
        )
        weight.data.view(torch.int8)[0, 0, 0] = -128  # e4m3fn -0.0
        before = weight.data.float() * scale[..., None]
        scale_p = torch.nn.Parameter(scale.clone(), requires_grad=False)
        with patch.object(ptpc_fp8, "F8", torch.float8_e4m3fnuz):
            ptpc_fp8.to_arch_fp8(weight, scale_p)
            self.assertIs(weight.dtype, torch.float8_e4m3fnuz)
            after = weight.data.float() * scale_p.data[..., None]
            self.assertFalse(torch.isnan(after).any())
            torch.testing.assert_close(after, before)
            ptpc_fp8.to_arch_fp8(weight, scale_p)  # idempotent
            torch.testing.assert_close(
                weight.data.float() * scale_p.data[..., None], before
            )

    def test_ocp_arch_keeps_e4m3fn(self):
        weight = torch.nn.Parameter(
            torch.zeros(2, 4, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        scale = torch.nn.Parameter(torch.ones(2), requires_grad=False)
        with patch.object(ptpc_fp8, "F8", torch.float8_e4m3fn):
            ptpc_fp8.to_arch_fp8(weight, scale)
        self.assertIs(weight.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(scale.data, torch.ones(2)))


if __name__ == "__main__":
    unittest.main()
