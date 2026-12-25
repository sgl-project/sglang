import unittest

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# MXFP4 weights and activations, as in amd/Qwen3.8-27B-Quark-AWQ-MXFP4.
_MXFP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "group_size": 32,
    "scale_format": "e8m0",
}
_FUSED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}
_MTP_LINEARS = [
    "mtp.fc",
    "mtp.layers.0.self_attn.qkv_proj",
    "mtp.layers.0.self_attn.o_proj",
    "mtp.layers.0.mlp.gate_up_proj",
    "mtp.layers.0.mlp.down_proj",
]


def _config(exclude):
    return QuarkConfig(
        quant_config={
            "global_quant_config": {
                "weight": {**_MXFP4, "is_dynamic": False},
                "input_tensors": {**_MXFP4, "is_dynamic": True},
                "output_tensors": None,
                "bias": None,
            },
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "packed_modules_mapping": _FUSED,
            "exclude": exclude,
        },
        is_prequantized=True,
    )


def _linear_method(config, name):
    # Built like the model builds it: the constructor asks for the quant method.
    return ReplicatedLinear(
        64, 64, bias=False, quant_config=config, prefix=name
    ).quant_method


class TestQuarkExcludeParamNames(CustomTestCase):
    def test_weight_suffixed_exclude_matches_its_module(self):
        # Exports that list the bf16 MTP layer by parameter name, not module name.
        leaves = ["fc"] + [
            f"layers.0.{m}"
            for m in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        ]
        config = _config(
            [f"mtp.{leaf}.weight" for leaf in leaves] + ["re:.*lm_head.weight"]
        )

        for name in _MTP_LINEARS:
            self.assertIsInstance(
                _linear_method(config, name), UnquantizedLinearMethod, msg=name
            )
        # The target model's projection is not listed and stays quantized.
        self.assertFalse(
            config.is_linear_unquantized("model.layers.0.self_attn.qkv_proj")
        )
        self.assertIn("re:.*lm_head.weight", config.exclude_layers)


if __name__ == "__main__":
    unittest.main()
