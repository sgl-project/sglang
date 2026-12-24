"""ModelOpt KV-cache scales (self_attn.{k,v}_proj.{k,v}_scale) of GLM-4.7-Flash and its
MTP draft must reach the MLA skip: attn_mqa keeps 1.0 and one warning is logged."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp8Config,
    ModelOptFp8KVCacheMethod,
)
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.glm4_moe_lite import Glm4MoeLiteForCausalLM
from sglang.srt.models.glm4_moe_lite_nextn import Glm4MoeLiteForCausalLMNextN
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase, published_topology

CONFIG = dict(
    model_type="glm4_moe_lite",
    vocab_size=64,
    hidden_size=32,
    intermediate_size=32,
    moe_intermediate_size=32,
    num_hidden_layers=2,
    num_nextn_predict_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_routed_experts=2,
    n_shared_experts=1,
    num_experts_per_tok=1,
    first_k_dense_replace=1,
    q_lora_rank=16,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=8,
    max_position_embeddings=64,
)


def _build_model(model_cls):
    with tempfile.TemporaryDirectory() as path:
        (Path(path) / "config.json").write_text(json.dumps(CONFIG))
        config = get_config(path, trust_remote_code=False)
    # Only the KV cache is quantized.
    quant_config = ModelOptFp8Config(
        is_checkpoint_fp8_serialized=True,
        kv_cache_quant_method="FP8",
        exclude_modules=["model*", "lm_head*"],
    )
    return model_cls(config=config, quant_config=quant_config)


class TestGlm4MoeLiteModelOptKvScales(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(published_topology(device="cpu"))
        self.enterContext(
            get_parallel().override(
                pp_group=SimpleNamespace(
                    rank_in_group=0, world_size=1, is_first_rank=True, is_last_rank=True
                )
            )
        )
        initialize_moe_config()
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )

    def test_modelopt_kv_scales_are_skipped_with_one_warning(self):
        cases = [
            (Glm4MoeLiteForCausalLM, "model.layers.0", "model.layers.0"),
            (Glm4MoeLiteForCausalLMNextN, "model.layers.2", "model.decoder"),
        ]
        logger = deepseek_weight_loader.logger
        for model_cls, ckpt_prefix, module_prefix in cases:
            with self.subTest(model=model_cls.__name__):
                model = _build_model(model_cls)
                attn_mqa = model.get_submodule(f"{module_prefix}.self_attn.attn_mqa")
                self.assertIsInstance(attn_mqa.quant_method, ModelOptFp8KVCacheMethod)
                weights = [
                    (f"{ckpt_prefix}.self_attn.k_proj.k_scale", torch.tensor(0.5)),
                    (f"{ckpt_prefix}.self_attn.v_proj.v_scale", torch.tensor(0.25)),
                ]

                with patch.object(logger, "warning_once") as warning_once:
                    model.load_weights(weights)
                attn_mqa.quant_method.process_weights_after_loading(attn_mqa)

                self.assertEqual(attn_mqa.k_scale_float, 1.0)
                self.assertEqual(attn_mqa.v_scale_float, 1.0)
                messages = {call.args[0] for call in warning_once.call_args_list}
                self.assertEqual(len(messages), 1)
                self.assertIn("KV-cache scales", messages.pop())


if __name__ == "__main__":
    unittest.main()
