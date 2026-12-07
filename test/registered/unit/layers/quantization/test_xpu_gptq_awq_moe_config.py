import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.awq import AWQXPUConfig
from sglang.srt.layers.quantization.gptq import GPTQXPUConfig
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Method
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

PREFIX = "model.layers.0.mlp.experts"
GPTQ_CONFIG = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
}


def _moe_method(config_cls, config, prefix=PREFIX):
    return config_cls.from_config(config).get_quant_method(
        FusedMoE.__new__(FusedMoE), prefix
    )


@unittest.skipUnless(torch.xpu.is_available(), "needs an Intel GPU")
class TestXPUGPTQAWQMoEConfig(CustomTestCase):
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
        config = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "modules_to_not_convert": ["layers.1.mlp"],
        }
        self.assert_moe_wna16(_moe_method(AWQXPUConfig, config), 4, 128, True)
        self.assertIsInstance(
            _moe_method(AWQXPUConfig, config, "model.layers.1.mlp.experts"),
            UnquantizedFusedMoEMethod,
        )

    def test_gptq_without_sym_matches_dense_default(self):
        config = {k: v for k, v in GPTQ_CONFIG.items() if k != "sym"}
        self.assert_moe_wna16(_moe_method(GPTQXPUConfig, config), 4, 128, True)

    def test_gptq_dynamic_overrides(self):
        excluded = {**GPTQ_CONFIG, "dynamic": {r"-:.*mlp\.experts.*": {}}}
        self.assertIsInstance(
            _moe_method(GPTQXPUConfig, excluded), UnquantizedFusedMoEMethod
        )
        overridden = {
            **GPTQ_CONFIG,
            "dynamic": {r"+:.*mlp\.experts.*": {"bits": 8, "group_size": 64}},
        }
        self.assert_moe_wna16(_moe_method(GPTQXPUConfig, overridden), 8, 64, False)

    def test_gptq_rejects_desc_act(self):
        with self.assertRaises(NotImplementedError):
            _moe_method(GPTQXPUConfig, {**GPTQ_CONFIG, "desc_act": True})

    def test_gptq_v2_zero_points_keep_their_value(self):
        experts, hidden, intermediate, group_size = 2, 64, 256, 128
        stored = torch.randint(
            0, 15, (intermediate // group_size, hidden), dtype=torch.uint8
        )
        packed = (stored[:, 0::2] | (stored[:, 1::2] << 4)).view(torch.int32)
        for checkpoint_format, offset in (("", 1), ("gptq_v2", 0)):
            with self.subTest(checkpoint_format=checkpoint_format):
                config = {
                    **GPTQ_CONFIG,
                    "sym": False,
                    "checkpoint_format": checkpoint_format,
                }
                method = _moe_method(GPTQXPUConfig, config)
                layer = SimpleNamespace(
                    quant_config=method.quant_config,
                    moe_tp_rank=0,
                    moe_tp_size=1,
                    intermediate_size_per_partition=intermediate,
                    group_size_div_factor=1,
                )
                param = torch.nn.Parameter(
                    torch.zeros(
                        experts,
                        hidden // 2,
                        intermediate // group_size,
                        dtype=torch.uint8,
                    ),
                    requires_grad=False,
                )
                parallel = SimpleNamespace(tp_group=SimpleNamespace(device="cpu"))
                with (
                    mock.patch.object(moe_wna16, "get_parallel", return_value=parallel),
                    mock.patch.object(
                        moe_wna16,
                        "_local_expert_ids",
                        side_effect=lambda layer, expert_id: [expert_id],
                    ),
                ):
                    loader = MoeWNA16Method.get_weight_loader(layer, None)
                    loader(param, packed, "w2_qzeros", "w2", 1)
                loaded = torch.stack([param[1] & 0xF, param[1] >> 4], dim=1)
                loaded = loaded.reshape(hidden, -1).T
                self.assertTrue(torch.equal(loaded, stored + offset))


if __name__ == "__main__":
    unittest.main()
