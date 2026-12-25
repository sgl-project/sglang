import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.awq import AWQXPUConfig
from sglang.srt.layers.quantization.gptq import GPTQXPUConfig
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Method
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=5, suite="extra-test-1-gpu-xpu")

PREFIX = "model.layers.0.mlp.experts"
GPTQ_CONFIG = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
}
AWQ_CONFIG = {
    "quant_method": "awq",
    "bits": 4,
    "group_size": 128,
    "zero_point": True,
}


def _moe_method(config_cls, config, prefix=PREFIX, num_experts=1, tensors=None):
    quant_config = config_cls.from_config(config)
    if tensors is not None:
        quant_config.set_checkpoint_tensor_names(tensors)
    layer = mock.MagicMock(spec=FusedMoE)
    layer.num_experts = num_experts
    layer.moe_runner_config = SimpleNamespace(
        num_experts=num_experts, num_fused_shared_experts=None
    )
    return quant_config.get_quant_method(layer, prefix)


def _expert_tensors(experts, suffix_for=lambda expert: "qweight"):
    return [
        f"{PREFIX}.{e}.{proj}.{suffix_for(e)}"
        for e in experts
        for proj in ("gate_proj", "up_proj", "down_proj")
    ]


class TestXPUGPTQAWQMoEConfig(CustomTestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(moe_wna16, "is_xpu", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_moe_wna16(self, method, bits, group_size, has_zp):
        self.assertIsInstance(method, MoeWNA16Method)
        config = method.quant_config
        self.assertEqual(
            (config.weight_bits, config.group_size, config.has_zp),
            (bits, group_size, has_zp),
        )

    def test_autoawq_key_aliases(self):
        method = _moe_method(
            AWQXPUConfig,
            {
                "quant_method": "awq",
                "w_bit": 4,
                "q_group_size": 64,
                "zero_point": True,
                "version": "gemm",
            },
        )
        self.assert_moe_wna16(method, 4, 64, True)

    def test_awq_modules_to_not_convert(self):
        config = {**AWQ_CONFIG, "modules_to_not_convert": ["layers.1.mlp"]}
        self.assert_moe_wna16(_moe_method(AWQXPUConfig, config), 4, 128, True)
        self.assertIsInstance(
            _moe_method(AWQXPUConfig, config, "model.layers.1.mlp.experts"),
            UnquantizedFusedMoEMethod,
        )

    def test_awq_rejects_partially_unconverted_experts(self):
        config = {**AWQ_CONFIG, "modules_to_not_convert": [f"{PREFIX}.3"]}
        with self.assertRaises(NotImplementedError):
            _moe_method(AWQXPUConfig, config, num_experts=16)
        self.assert_moe_wna16(
            _moe_method(AWQXPUConfig, config, "model.layers.1.mlp.experts", 16),
            4,
            128,
            True,
        )

    def test_awq_rejects_per_channel_group_size(self):
        with self.assertRaises(NotImplementedError):
            _moe_method(AWQXPUConfig, {**AWQ_CONFIG, "group_size": -1})

    def test_gptq_without_sym_matches_dense_default(self):
        config = {k: v for k, v in GPTQ_CONFIG.items() if k != "sym"}
        self.assert_moe_wna16(_moe_method(GPTQXPUConfig, config), 4, 128, True)

    def test_gptq_dynamic_overrides(self):
        excluded = {**GPTQ_CONFIG, "dynamic": {r"-:.*mlp\.experts.*": {}}}
        self.assertIsInstance(
            _moe_method(GPTQXPUConfig, excluded), UnquantizedFusedMoEMethod
        )
        for rule in (r"+:.*mlp\.experts.*", r"+:.*\.experts\..*"):
            with self.subTest(rule=rule):
                overridden = {**GPTQ_CONFIG, "dynamic": {rule: {"group_size": 64}}}
                self.assert_moe_wna16(
                    _moe_method(GPTQXPUConfig, overridden), 4, 64, False
                )

    def test_gptq_rejects_mixed_expert_settings(self):
        for dynamic in (
            {r"-:.*\.experts\.12\..*": {}},
            {r"+:.*down_proj": {"group_size": 64}},
        ):
            with self.subTest(dynamic=dynamic), self.assertRaises(NotImplementedError):
                _moe_method(
                    GPTQXPUConfig, {**GPTQ_CONFIG, "dynamic": dynamic}, num_experts=16
                )

    def test_gptq_rejects_8bit_moe(self):
        for config in (
            {**GPTQ_CONFIG, "bits": 8},
            {**GPTQ_CONFIG, "dynamic": {r"+:.*\.experts\..*": {"bits": 8}}},
        ):
            with self.subTest(config=config), self.assertRaises(NotImplementedError):
                _moe_method(GPTQXPUConfig, config)

    def test_gptq_rejects_desc_act(self):
        with self.assertRaises(NotImplementedError):
            _moe_method(GPTQXPUConfig, {**GPTQ_CONFIG, "desc_act": True})

    def test_gptq_manifest_resolves_expert_precision(self):
        experts = range(4)
        dense = _expert_tensors(experts, lambda e: "weight")
        self.assertIsInstance(
            _moe_method(GPTQXPUConfig, GPTQ_CONFIG, tensors=dense),
            UnquantizedFusedMoEMethod,
        )
        quantized = _expert_tensors(experts)
        self.assert_moe_wna16(
            _moe_method(GPTQXPUConfig, GPTQ_CONFIG, tensors=quantized), 4, 128, False
        )
        mixed = _expert_tensors(experts, lambda e: "weight" if e == 2 else "qweight")
        with self.assertRaises(NotImplementedError):
            _moe_method(GPTQXPUConfig, GPTQ_CONFIG, tensors=mixed)


if __name__ == "__main__":
    unittest.main()
