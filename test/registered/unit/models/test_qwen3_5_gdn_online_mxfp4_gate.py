"""Online MXFP4 on the Qwen3.5 GDN projections applies only to quantized checkpoints."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
    AiterMxfp4OnlineLinearMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import qwen3_5
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# A Quark checkpoint that excludes the GDN projections, like Qwen3.8 MXFP4.
GDN_EXCLUDED = SimpleNamespace(
    get_quant_method=lambda layer, prefix: UnquantizedLinearMethod()
)


def _build_gdn(model_type, quant_config):
    config = SimpleNamespace(
        model_type=model_type,
        hidden_size=256,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_num_value_heads_cpu=2,
        linear_num_key_heads_cpu=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=3,
        hidden_act="silu",
        output_gate_type=None,
        rms_norm_eps=1e-6,
        torch_dtype=torch.bfloat16,
    )
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with patch(
            "torch.get_device_module",
            return_value=SimpleNamespace(current_device=lambda: "cpu"),
        ):
            return qwen3_5.Qwen3_5GatedDeltaNet(config, 0, quant_config)
    finally:
        torch.set_default_dtype(prev_dtype)


class TestQwen35GdnOnlineMxfp4Gate(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        server = ServerArgs(model_path="dummy", device="cpu", tp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0))
        initialize_dp_attention_flags(server)
        enabled = patch.object(
            qwen3_5, "_gdn_online_mxfp4", ("in_proj_qkvz", "out_proj")
        )
        enabled.start()
        self.addCleanup(enabled.stop)

    def _methods(self, gdn):
        return [type(p.quant_method) for p in (gdn.in_proj_qkvz, gdn.out_proj)]

    def test_bf16_checkpoint_stays_bf16(self):
        for model_type in qwen3_5._QWEN3_5_ROCM_PACKED_MODEL_TYPES:
            with self.subTest(model_type=model_type):
                gdn = _build_gdn(model_type, quant_config=None)
                self.assertEqual(self._methods(gdn), [UnquantizedLinearMethod] * 2)

    def test_quantized_checkpoint_gets_online_mxfp4(self):
        for model_type in qwen3_5._QWEN3_5_ROCM_PACKED_MODEL_TYPES:
            with self.subTest(model_type=model_type):
                gdn = _build_gdn(model_type, quant_config=GDN_EXCLUDED)
                self.assertEqual(self._methods(gdn), [AiterMxfp4OnlineLinearMethod] * 2)
                self.assertIsInstance(
                    gdn.in_proj_ba.quant_method, UnquantizedLinearMethod
                )


if __name__ == "__main__":
    unittest.main()
