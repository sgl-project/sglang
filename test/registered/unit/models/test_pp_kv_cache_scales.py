"""External KV scales belong to the layers on this pipeline stage only."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from torch import nn
from transformers import Qwen2Config

from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.models.apertus import ApertusModel
from sglang.srt.models.arcee import ArceeModel
from sglang.srt.models.glm4 import Glm4Model
from sglang.srt.models.hunyuan import HunYuanMoEV1ForCausalLM
from sglang.srt.models.llama import LlamaModel
from sglang.srt.models.mimo_v2 import MiMoV2Model
from sglang.srt.models.opt import OPTModel
from sglang.srt.models.qwen2 import Qwen2Model
from sglang.srt.models.solar import SolarModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


MODELS = (
    ApertusModel,
    ArceeModel,
    Glm4Model,
    HunYuanMoEV1ForCausalLM,
    LlamaModel,
    MiMoV2Model,
    OPTModel,
    Qwen2Model,
    SolarModel,
)


def make_stage(cls, local_idx):
    # The loaders only need the model type and global layer count from config.
    model = SimpleNamespace(
        config=Qwen2Config(num_hidden_layers=2), _kv_cache_parallel_layout=(0, 1)
    )
    attn = nn.Module()
    attn.k_scale = attn.v_scale = 1.0
    local = nn.Module()
    local.self_attn = nn.Module()
    local.self_attn.attn = attn
    layers = [PPMissingLayer(), PPMissingLayer()]
    layers[local_idx] = local
    if cls is OPTModel:
        model.decoder = SimpleNamespace(layers=layers)
    elif cls is HunYuanMoEV1ForCausalLM:
        model.model = SimpleNamespace(layers=layers)
    else:
        model.layers = layers
    return model, attn


class TestPipelineKVCacheScales(CustomTestCase):
    def test_only_local_layers_receive_scales(self):
        scales = [0.125, 0.25]
        data = {
            "model_type": "qwen2",
            "kv_cache": {
                "dtype": "float8_e4m3fn",
                "scaling_factor": {0: dict(enumerate(scales))},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scales.json"
            path.write_text(json.dumps(data))
            for cls in MODELS:
                for local_idx, expected in enumerate(scales):
                    with self.subTest(model=cls.__name__, local_idx=local_idx):
                        model, attn = make_stage(cls, local_idx)
                        cls.load_kv_cache_scales(model, str(path))
                        self.assertEqual(
                            (attn.k_scale, attn.v_scale), (expected, expected)
                        )


if __name__ == "__main__":
    unittest.main()
