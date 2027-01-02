"""Checkpoint FP8 KV-cache scales reach the attention layers of these models.

A loader that does not map a checkpoint's KV-scale names to the attention's
k_scale and v_scale skips them, and an FP8 KV cache then runs with a scale of
1.0 whatever the checkpoint stores.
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
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_loader.weight_utils import maybe_remap_kv_scale_name
from sglang.srt.models import dbrx, gemma3n_mm, locate_anything
from sglang.srt.models.afmoe import AfmoeForCausalLM
from sglang.srt.models.bailing_moe_linear import BailingMoeV2_5ForCausalLM
from sglang.srt.models.cohere2_moe import Cohere2MoeForCausalLM
from sglang.srt.models.embedding_gemma2 import EmbeddingGemma2Model
from sglang.srt.models.gemma3n_causal import Gemma3nForCausalLM
from sglang.srt.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration
from sglang.srt.models.glm4 import Glm4ForCausalLM
from sglang.srt.models.glm4v import Glm4vForConditionalGeneration
from sglang.srt.models.glm_ocr import GlmOcrForConditionalGeneration
from sglang.srt.models.glm_ocr_nextn import GlmOcrForConditionalGenerationNextN
from sglang.srt.models.grok import Grok1ForCausalLM
from sglang.srt.models.hrm_text import HrmTextForCausalLM
from sglang.srt.models.mixtral_quant import QuantMixtralForCausalLM
from sglang.srt.models.nanbeige import (
    NanbeigeForCausalLM,
    NanbeigeForSequenceClassification,
)
from sglang.srt.models.opt import OPTForCausalLM
from sglang.srt.models.persimmon import PersimmonForCausalLM
from sglang.srt.models.phi import PhiForCausalLM
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from sglang.srt.models.qwen2_moe import Qwen2MoeForCausalLM
from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM
from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.models.spark2_5 import Spark2_5ForCausalLM
from sglang.srt.models.starcoder2 import Starcoder2ForCausalLM
from sglang.srt.models.zaya import ZayaForCausalLM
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
)
TINY_MOE = dict(
    TINY,
    num_experts=2,
    num_local_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
)
# The modality flags ModelConfig sets on a multimodal model's config.
TEXT_ONLY = dict(language_model_only=True, encoder_only=False, language_only=False)

LAYER_0 = "model.layers.0.self_attn"
VLM_LAYER_0 = "model.language_model.layers.0.self_attn"

# model class: (config.json, module path of the attention, its checkpoint path)
CASES = {
    AfmoeForCausalLM: (dict(TINY_MOE, model_type="afmoe"), LAYER_0, LAYER_0),
    BailingMoeV2_5ForCausalLM: (
        dict(
            TINY_MOE,
            model_type="bailing_hybrid",
            full_attention_type="gqa",
            # The only RoPE this model builds on CPU.
            rope_scaling=dict(
                rope_type="deepseek_yarn",
                factor=1.0,
                original_max_position_embeddings=64,
            ),
        ),
        "model.layers.0.attention",
        "model.layers.0.attention",
    ),
    Cohere2MoeForCausalLM: (
        dict(TINY_MOE, model_type="cohere2_moe"),
        LAYER_0,
        LAYER_0,
    ),
    dbrx.DbrxForCausalLM: (
        dict(
            model_type="dbrx",
            vocab_size=64,
            d_model=32,
            n_heads=4,
            n_layers=1,
            max_seq_len=64,
        ),
        "transformer.blocks.0.norm_attn_norm.attn",
        "transformer.blocks.0.norm_attn_norm.attn",
    ),
    EmbeddingGemma2Model: (
        dict(model_type="embedding_gemma2", text_config=TINY),
        "language_model.layers.0.self_attn",
        "language_model.layers.0.self_attn",
    ),
    Gemma3nForCausalLM: (
        dict(TINY, model_type="gemma3n_text"),
        LAYER_0,
        VLM_LAYER_0,
    ),
    gemma3n_mm.Gemma3nForConditionalGeneration: (
        dict(model_type="gemma3n", text_config=TINY),
        "language_model.layers.0.self_attn",
        VLM_LAYER_0,
    ),
    Gemma4UnifiedForConditionalGeneration: (
        dict(model_type="gemma4_unified", text_config=TINY),
        "language_model.layers.0.self_attn",
        VLM_LAYER_0,
    ),
    Glm4ForCausalLM: (dict(TINY, model_type="glm4"), LAYER_0, LAYER_0),
    Glm4vForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="glm4v", text_config=TINY),
        LAYER_0,
        VLM_LAYER_0,
    ),
    GlmOcrForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="glm_ocr", text_config=TINY),
        LAYER_0,
        VLM_LAYER_0,
    ),
    GlmOcrForConditionalGenerationNextN: (
        dict(
            TEXT_ONLY,
            model_type="glm_ocr",
            text_config=dict(TINY, num_hidden_layers=2, num_nextn_predict_layers=1),
        ),
        "model.decoder.self_attn",
        "model.language_model.layers.2.self_attn",
    ),
    Grok1ForCausalLM: (
        dict(
            TINY_MOE,
            model_type="git",
            rms_norm_eps=1e-5,
            embedding_multiplier_scale=1.0,
            output_multiplier_scale=1.0,
        ),
        LAYER_0,
        LAYER_0,
    ),
    # One RadixAttention per recurrence step shares the layer's checkpoint scale.
    HrmTextForCausalLM: (
        dict(TINY, model_type="hrm_text", num_hidden_layers=3, H_cycles=1, L_cycles=2),
        "model.L_module.layers.0.self_attn",
        "model.L_module.layers.0.attn",
    ),
    locate_anything.LocateAnythingForConditionalGeneration: (
        dict(model_type="locateanything", text_config=TINY),
        "language_model.model.layers.0.self_attn",
        "language_model.model.layers.0.self_attn",
    ),
    # One RadixAttention per loop shares the layer's checkpoint scale.
    NanbeigeForCausalLM: (dict(TINY, model_type="nanbeige"), LAYER_0, LAYER_0),
    NanbeigeForSequenceClassification: (
        dict(TINY, model_type="nanbeige"),
        LAYER_0,
        LAYER_0,
    ),
    OPTForCausalLM: (
        dict(TINY, model_type="opt", ffn_dim=32, word_embed_proj_dim=32),
        "model.decoder.layers.0.self_attn",
        "model.decoder.layers.0.self_attn",
    ),
    PersimmonForCausalLM: (dict(TINY, model_type="persimmon"), LAYER_0, LAYER_0),
    PhiForCausalLM: (dict(TINY, model_type="phi"), LAYER_0, LAYER_0),
    QuantMixtralForCausalLM: (
        dict(TINY_MOE, model_type="mixtral"),
        LAYER_0,
        LAYER_0,
    ),
    Qwen2MoeForCausalLM: (dict(TINY_MOE, model_type="qwen2_moe"), LAYER_0, LAYER_0),
    Qwen2_5_VLForConditionalGeneration: (
        dict(TEXT_ONLY, model_type="qwen2_5_vl", text_config=TINY),
        LAYER_0,
        LAYER_0,
    ),
    Qwen3NextForCausalLM: (
        dict(TINY_MOE, model_type="qwen3_next", full_attention_interval=1),
        "model.layers.0",
        LAYER_0,
    ),
    Qwen3NextForCausalLMMTP: (
        dict(TINY_MOE, model_type="qwen3_next", full_attention_interval=1),
        "model.layers.0",
        "mtp.layers.0.self_attn",
    ),
    Qwen4ExpForConditionalGeneration: (
        dict(
            TEXT_ONLY,
            model_type="qwen4_exp",
            text_config=dict(
                TINY_MOE, layer_types=["full_attention"], full_attention_interval=1
            ),
        ),
        "model.layers.0",
        VLM_LAYER_0,
    ),
    Spark2_5ForCausalLM: (dict(TINY, model_type="spark2_5"), LAYER_0, LAYER_0),
    Starcoder2ForCausalLM: (dict(TINY, model_type="starcoder2"), LAYER_0, LAYER_0),
    ZayaForCausalLM: (
        dict(
            TINY,
            model_type="zaya",
            num_hidden_layers=2,
            num_experts=2,
            num_query_groups=4,
            ffn_hidden_size=32,
        ),
        LAYER_0,
        LAYER_0,
    ),
}

# compressed-tensors (LLM Compressor) and ModelOpt names of the same scales.
NAMINGS = {
    "compressed-tensors": ("k_scale", "v_scale"),
    "modelopt": ("k_proj.k_scale", "v_proj.v_scale"),
}


class PartWithoutKvCache(nn.Module):
    """Stands in for a vision tower or expert block that needs a GPU, or takes
    seconds, to build."""

    def __init__(self, *args, **kwargs):
        super().__init__()


def build_model(cls, config, quant_config):
    with tempfile.TemporaryDirectory() as path:
        (Path(path) / "config.json").write_text(json.dumps(config))
        hf_config = get_config(path, trust_remote_code=False)
    return cls(config=hf_config, quant_config=quant_config)


class TestKvCacheScaleNameRules(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(published_topology(device="cpu"))
        self.enterContext(
            get_parallel().override(
                pp_group=SimpleNamespace(
                    rank=0,
                    rank_in_group=0,
                    world_size=1,
                    is_first_rank=True,
                    is_last_rank=True,
                )
            )
        )
        initialize_moe_config()
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        for owner, name in (
            (dbrx, "DbrxExperts"),
            (locate_anything, "MoonVitPretrainedModel"),
            (gemma3n_mm.AutoModel, "from_config"),
        ):
            self.enterContext(patch.object(owner, name, PartWithoutKvCache))

    def test_checkpoint_scales_reach_attention(self):
        for cls, (config, attn_path, ckpt_path) in CASES.items():
            for naming, (k_name, v_name) in NAMINGS.items():
                with self.subTest(model=cls.__name__, naming=naming):
                    model = build_model(
                        cls, config, CompressedTensorsConfig.from_config(KV_CACHE_ONLY)
                    )
                    attns = [
                        module
                        for name, module in model.named_modules()
                        if name.startswith(f"{attn_path}.")
                        and isinstance(module, RadixAttention)
                    ]
                    self.assertTrue(attns)
                    model.load_weights(
                        [
                            (f"{ckpt_path}.{k_name}", torch.tensor(K_SCALE)),
                            (f"{ckpt_path}.{v_name}", torch.tensor(V_SCALE)),
                        ]
                    )
                    for attn in attns:
                        attn.quant_method.process_weights_after_loading(attn)
                        self.assertEqual(
                            (attn.k_scale_float, attn.v_scale_float),
                            (K_SCALE, V_SCALE),
                        )


class TestRemapKvScaleName(CustomTestCase):
    PARAMS = {
        "model.layers.0.self_attn.attn.k_scale": None,
        "model.layers.0.attention.attn.k_scale": None,
        "blocks.0.norm_attn_norm.attn.attn.v_scale": None,
    }

    def test_modelopt_names_under_any_attention_module(self):
        for name, expected in [
            (
                "model.layers.0.self_attn.k_proj.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.attention.k_proj.k_scale",
                "model.layers.0.attention.attn.k_scale",
            ),
            (
                "blocks.0.norm_attn_norm.attn.v_proj.v_scale",
                "blocks.0.norm_attn_norm.attn.attn.v_scale",
            ),
        ]:
            with self.subTest(name=name):
                self.assertEqual(maybe_remap_kv_scale_name(name, self.PARAMS), expected)

    def test_compressed_tensors_and_own_names(self):
        for name in (
            "model.layers.0.self_attn.k_scale",
            "model.layers.0.self_attn.attn.k_scale",
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    maybe_remap_kv_scale_name(name, self.PARAMS),
                    "model.layers.0.self_attn.attn.k_scale",
                )

    def test_unknown_target_is_skipped(self):
        self.assertIsNone(
            maybe_remap_kv_scale_name("model.layers.0.mlp.k_proj.k_scale", self.PARAMS)
        )


if __name__ == "__main__":
    unittest.main()
