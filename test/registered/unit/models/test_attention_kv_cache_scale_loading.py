"""Checkpoint FP8 KV-cache scales reach the attention layers of these models.

An attention built without the quantization config has no k_scale/v_scale, and a
loader without a rule for KV-scale names skips them. Either way an FP8 KV cache
runs with a scale of 1.0 whatever the checkpoint stores.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.layers.attention import fused_set_kv_buffer
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.kv_cache import BaseKVCacheMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.models.cosmos3 import Cosmos3ForConditionalGeneration
from sglang.srt.models.exaone_moe import ExaoneMoEForCausalLM
from sglang.srt.models.exaone_moe_mtp import ExaoneMoEForCausalLMMTP
from sglang.srt.models.glm4_moe import Glm4MoeForCausalLM
from sglang.srt.models.glm4_moe_nextn import Glm4MoeForCausalLMNextN
from sglang.srt.models.glm4v_moe import Glm4vMoeForConditionalGeneration
from sglang.srt.models.hunyuan import HunYuanMoEV1ForCausalLM
from sglang.srt.models.hunyuan_v3 import HYV3ForCausalLM
from sglang.srt.models.hunyuan_v3_nextn import HYV3ForCausalLMNextN
from sglang.srt.models.lfm2 import Lfm2BidirectionalModel, Lfm2ForCausalLM
from sglang.srt.models.lfm2_moe import Lfm2MoeForCausalLM
from sglang.srt.models.lightonocr import LightOnOCRForConditionalGeneration
from sglang.srt.models.llama4 import Llama4ForCausalLM
from sglang.srt.models.mellum import MellumForCausalLM
from sglang.srt.models.mllama4 import Llama4ForConditionalGeneration
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.models.qwen3_asr import Qwen3ASRForConditionalGeneration
from sglang.srt.models.qwen3_classification import Qwen3ForSequenceClassification
from sglang.srt.models.qwen3_embedding import Qwen3Model
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration
from sglang.srt.models.qwen3_rm import Qwen3ForRewardModel
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

K_SCALE, V_SCALE = 0.25, 0.0625

# A compressed-tensors checkpoint that only declares a static FP8 KV cache.
KV_CACHE_ONLY = {
    "quant_method": "compressed-tensors",
    "config_groups": {},
    "kv_cache_scheme": {
        "num_bits": 8,
        "type": "float",
        "strategy": "tensor",
        "dynamic": False,
        "symmetric": True,
    },
}

TINY = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=8,
    max_position_embeddings=64,
    tie_word_embeddings=False,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    layer_types=["full_attention"],
)
TINY_MOE = dict(
    TINY,
    num_experts=2,
    num_local_experts=2,
    n_routed_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    first_k_dense_replace=0,
)
# A target with two layers and one draft layer, stored after them as layer 2.
TINY_DRAFT = dict(
    TINY_MOE,
    num_hidden_layers=2,
    num_nextn_predict_layers=1,
    layer_types=["full_attention"] * 2,
)
HUNYUAN = dict(
    TINY_MOE, model_type="hunyuan_v1_moe", moe_topk=1, use_mixed_mlp_moe=False
)
HY_V3 = dict(model_type="hy_v3", route_norm=True, num_shared_experts=1)
EXAONE = dict(
    TINY_MOE,
    model_type="exaone_moe",
    is_moe_layer=[False],
    num_nextn_predict_layers=1,
)
# The modality flags ModelConfig sets on a multimodal model's config.
TEXT_ONLY = dict(language_model_only=True, encoder_only=False, language_only=False)

LAYER_0 = "model.layers.0.self_attn"
VLM_LAYER_0 = "model.language_model.layers.0.self_attn"

# model class: (config.json, module path of the attention, its checkpoint path)
CASES = {
    Glm4MoeForCausalLM: (dict(TINY_MOE, model_type="glm4_moe"), LAYER_0, LAYER_0),
    Glm4MoeForCausalLMNextN: (
        dict(TINY_DRAFT, model_type="glm4_moe"),
        "model.decoder.self_attn",
        "model.layers.2.self_attn",
    ),
    Glm4vMoeForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="glm4v_moe", text_config=TINY_MOE),
        LAYER_0,
        VLM_LAYER_0,
    ),
    HunYuanMoEV1ForCausalLM: (HUNYUAN, LAYER_0, LAYER_0),
    HYV3ForCausalLM: (dict(TINY_MOE, **HY_V3), LAYER_0, LAYER_0),
    HYV3ForCausalLMNextN: (
        dict(TINY_DRAFT, **HY_V3),
        "model.decoder.self_attn",
        "model.layers.2.self_attn",
    ),
    ExaoneMoEForCausalLM: (EXAONE, LAYER_0, LAYER_0),
    ExaoneMoEForCausalLMMTP: (EXAONE, LAYER_0, "mtp.layers.0.self_attn"),
    Lfm2ForCausalLM: (dict(TINY, model_type="lfm2"), LAYER_0, LAYER_0),
    Lfm2BidirectionalModel: (
        dict(TINY, model_type="lfm2"),
        "layers.0.self_attn",
        "layers.0.self_attn",
    ),
    Lfm2MoeForCausalLM: (dict(TINY_MOE, model_type="lfm2_moe"), LAYER_0, LAYER_0),
    Llama4ForCausalLM: (dict(TINY_MOE, model_type="llama4_text"), LAYER_0, LAYER_0),
    Llama4ForConditionalGeneration: (
        dict(model_type="llama4", text_config=TINY_MOE),
        f"language_model.{LAYER_0}",
        f"language_model.{LAYER_0}",
    ),
    Qwen3ForCausalLM: (dict(TINY, model_type="qwen3"), LAYER_0, LAYER_0),
    Qwen3Model: (dict(TINY, model_type="qwen3"), LAYER_0, LAYER_0),
    Qwen3ForSequenceClassification: (
        dict(TINY, model_type="qwen3"),
        LAYER_0,
        LAYER_0,
    ),
    Qwen3ForRewardModel: (dict(TINY, model_type="qwen3"), LAYER_0, LAYER_0),
    Qwen3VLForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="qwen3_vl", text_config=TINY),
        LAYER_0,
        VLM_LAYER_0,
    ),
    # diffusers layout, which its WeightsMapper rewrites to the Qwen3-VL names
    Cosmos3ForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="cosmos3_omni", text_config=TINY),
        LAYER_0,
        "layers.0.self_attn",
    ),
    LightOnOCRForConditionalGeneration: (
        dict(model_type="lighton_ocr", text_config=dict(TINY, model_type="qwen3")),
        f"language_model.{LAYER_0}",
        VLM_LAYER_0,
    ),
    Qwen3ASRForConditionalGeneration: (
        dict(model_type="qwen3_asr", thinker_config=dict(text_config=TINY)),
        f"language_model.{LAYER_0}",
        f"thinker.{LAYER_0}",
    ),
    Qwen3VLMoeForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="qwen3_vl_moe", text_config=TINY_MOE),
        LAYER_0,
        VLM_LAYER_0,
    ),
    Qwen3OmniMoeForConditionalGeneration: (
        dict(
            model_type="qwen3_omni_moe",
            enable_audio_output=False,
            thinker_config=dict(text_config=TINY_MOE),
        ),
        f"thinker.{LAYER_0}",
        f"thinker.{LAYER_0}",
    ),
}
# Their attention takes the scales, but their loader has no rule for the names.
NO_LOADER_RULE = {
    Qwen3MoeForCausalLM: dict(TINY_MOE, model_type="qwen3_moe"),
    MellumForCausalLM: dict(TINY_MOE, model_type="mellum"),
}

# compressed-tensors (LLM Compressor) and ModelOpt names of the same scales.
NAMINGS = {
    "compressed-tensors": ("k_scale", "v_scale"),
    "modelopt": ("k_proj.k_scale", "v_proj.v_scale"),
}
# HunYuan V1 still raises on the ModelOpt names, before its remap is reached.
SKIP = {(HunYuanMoEV1ForCausalLM, "modelopt")}


def build_model(cls, config):
    with tempfile.TemporaryDirectory() as path:
        (Path(path) / "config.json").write_text(json.dumps(config))
        hf_config = get_config(path, trust_remote_code=False)
    quant_config = CompressedTensorsConfig.from_config(KV_CACHE_ONLY)
    return cls(config=hf_config, quant_config=quant_config)


class TestAttentionKvCacheScaleLoading(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(published_topology(device="cpu"))
        group = SimpleNamespace(
            rank=0,
            rank_in_group=0,
            world_size=1,
            is_first_rank=True,
            is_last_rank=True,
            device_group=None,
        )
        self.enterContext(get_parallel().override(pp_group=group, tp_group=group))
        initialize_moe_config()
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )

    def attention(self, model, path):
        attention = model.get_submodule(f"{path}.attn")
        self.assertIsInstance(attention, RadixAttention)
        self.assertIsInstance(attention.quant_method, BaseKVCacheMethod)
        self.assertIsInstance(attention.k_scale, nn.Parameter)
        self.assertIsInstance(attention.v_scale, nn.Parameter)
        return attention

    def test_attention_gets_kv_cache_scales(self):
        for cls, config in NO_LOADER_RULE.items():
            with self.subTest(model=cls.__name__):
                self.attention(build_model(cls, config), LAYER_0)

    def test_checkpoint_scales_reach_attention(self):
        for cls, (config, attn_path, ckpt_path) in CASES.items():
            for naming, (k_name, v_name) in NAMINGS.items():
                if (cls, naming) in SKIP:
                    continue
                with self.subTest(model=cls.__name__, naming=naming):
                    model = build_model(cls, config)
                    attn = self.attention(model, attn_path)
                    model.load_weights(
                        [
                            (f"{ckpt_path}.{k_name}", torch.tensor(K_SCALE)),
                            (f"{ckpt_path}.{v_name}", torch.tensor(V_SCALE)),
                        ]
                    )
                    attn.quant_method.process_weights_after_loading(attn)
                    self.assertEqual(
                        (attn.k_scale_float, attn.v_scale_float), (K_SCALE, V_SCALE)
                    )


class TestFusedKvCacheWriteWithScales(CustomTestCase):
    """A layer with KV-cache scales may take the CUDA fused RoPE + KV write,
    which only runs on a bf16 pool, where the scales do not apply."""

    def fused_arg(self, pool_dtype):
        buffer = torch.zeros(4, 2, 16)
        kv = SimpleNamespace(key=lambda: buffer, value=lambda: buffer)
        layer = SimpleNamespace(
            layer_id=0, k_scale=torch.tensor(K_SCALE), v_scale=torch.tensor(V_SCALE)
        )
        with (
            patch.object(fused_set_kv_buffer, "_is_hip", False),
            patch.object(
                fused_set_kv_buffer,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(dtype=pool_dtype),
            ),
            patch.object(
                fused_set_kv_buffer,
                "get_kv_layers",
                return_value=SimpleNamespace(read=lambda layer_id: kv),
            ),
        ):
            return fused_set_kv_buffer.create_fused_set_kv_buffer_arg(
                torch.zeros(2, 32),
                layer,
                SimpleNamespace(out_cache_loc=torch.arange(2)),
            )

    def test_bf16_pool_accepts_kv_scales(self):
        self.assertIsNotNone(self.fused_arg(torch.bfloat16))

    def test_quantized_pool_rejects_kv_scales(self):
        with self.assertRaises(AssertionError):
            self.fused_arg(torch.float8_e4m3fn)


if __name__ == "__main__":
    unittest.main()
