# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""An all-linear adapter only wraps the DSA indexer when it has indexer weights."""

import json
import os
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from sglang.srt.lora.lora_config import LoRAConfig
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PREFIX = "base_model.model.model.layers.0"
TARGETS = {"qkv_proj", "o_proj", "indexer.wq_b", "indexer.wk", "indexer.weights_proj"}


def _adapter(tmp: str, modules) -> LoRAConfig:
    tensors = {}
    for module in modules:
        tensors[f"{PREFIX}.{module}.lora_A.weight"] = torch.zeros(4, 8)
        tensors[f"{PREFIX}.{module}.lora_B.weight"] = torch.zeros(8, 4)
    save_file(tensors, os.path.join(tmp, "adapter_model.safetensors"))
    with open(os.path.join(tmp, "adapter_config.json"), "w") as f:
        json.dump({"target_modules": "all-linear", "r": 4, "lora_alpha": 4}, f)
    return LoRAConfig(tmp)


class TestAllLinearIndexerTargets(CustomTestCase):
    def test_drops_indexer_without_indexer_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _adapter(tmp, ["self_attn.q_proj", "self_attn.o_proj"])
            self.assertEqual(
                LoRAManager._untrained_indexer_targets(config, TARGETS),
                {"indexer.wq_b", "indexer.wk", "indexer.weights_proj"},
            )

    def test_keeps_indexer_with_indexer_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _adapter(tmp, ["self_attn.q_proj", "self_attn.indexer.wk"])
            self.assertEqual(
                LoRAManager._untrained_indexer_targets(config, TARGETS), set()
            )

    def test_keeps_targets_when_weights_are_not_local(self):
        config = LoRAConfig(
            config_dict={"target_modules": "all-linear", "r": 4, "lora_alpha": 4}
        )
        self.assertEqual(LoRAManager._untrained_indexer_targets(config, TARGETS), set())


if __name__ == "__main__":
    unittest.main()
