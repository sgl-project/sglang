import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang.srt.configs.quant_utils import has_fp8_weights_in_checkpoint
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestCheckpointExpertDtype(CustomTestCase):
    def test_fp32_scales_do_not_hide_fp8_weights(self):
        """FP32 scales serialize before FP8 weights, including in an indexed shard."""
        prefix = "model.layers.3.mlp.experts.0.gate_proj."
        tensors = {
            prefix + "weight": torch.zeros((2, 2), dtype=torch.float8_e4m3fn),
            prefix + "weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
        }
        for sharded in (False, True):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                filename = (
                    "model-00001-of-00001.safetensors"
                    if sharded
                    else "model.safetensors"
                )
                save_file(tensors, root / filename)
                if sharded:
                    (root / "model.safetensors.index.json").write_text(
                        json.dumps({"weight_map": {key: filename for key in tensors}})
                    )
                self.assertTrue(has_fp8_weights_in_checkpoint(tmp))

    def test_scale_only_shard_is_not_used_to_classify_weights(self):
        """The first shard containing 'weight' may contain only FP32 scales."""
        prefix = "model.layers.3.mlp.experts.0.gate_proj."
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scale_name = "model-00001-of-00002.safetensors"
            weight_name = "model-00002-of-00002.safetensors"
            save_file(
                {prefix + "weight_scale_inv": torch.ones((1, 1))}, root / scale_name
            )
            save_file(
                {prefix + "weight": torch.zeros((2, 2), dtype=torch.float8_e4m3fn)},
                root / weight_name,
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            prefix + "weight_scale_inv": scale_name,
                            prefix + "weight": weight_name,
                        }
                    }
                )
            )
            self.assertTrue(has_fp8_weights_in_checkpoint(tmp))

    def test_bf16_experts_remain_unquantized(self):
        """Do not infer FP8 from a dense layer when the experts are BF16."""
        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                {
                    "model.layers.0.self_attn.q_proj.weight": torch.zeros(
                        (2, 2), dtype=torch.float8_e4m3fn
                    ),
                    "model.layers.3.mlp.experts.0.gate_proj.weight": torch.zeros(
                        (2, 2), dtype=torch.bfloat16
                    ),
                },
                Path(tmp) / "model.safetensors",
            )
            self.assertFalse(has_fp8_weights_in_checkpoint(tmp))


if __name__ == "__main__":
    unittest.main()
